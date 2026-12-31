"""Tests for the OpenRGB binary SDK client and RGB state manager.

These tests use a local fake OpenRGB TCP server that implements the real
``ORGB`` binary protocol (protocol v3). They verify framing, device
metadata, per-LED writes and read-back verification. They do not use HTTP
and do not claim hardware testing.
"""
from __future__ import annotations

import contextlib
import json
import socket
import struct
import threading
import time
from unittest.mock import MagicMock, patch

import pytest

from jarvis.rgb import (
    JarvisRGBState,
    OpenRGBClient,
    RGBColor,
    RGBConfig,
    RGBStateManager,
    WLEDConfig,
)
from jarvis.rgb.audio_visualizer import RGBAudioVisualizer
from jarvis.rgb.rgb_effects import get_effect_for_state
from jarvis.rgb.tts_audio import level_at, rms_envelope


def _pack_string(value: str) -> bytes:
    data = value.encode("utf-8") + b"\x00"
    return struct.pack("<H", len(data)) + data


def _pack_color(color: RGBColor) -> bytes:
    return bytes((color.r, color.g, color.b, 0))


def _recv_exact(conn: socket.socket, size: int) -> bytes:
    chunks = []
    remaining = size
    while remaining > 0:
        chunk = conn.recv(remaining)
        if not chunk:
            raise ConnectionError("server connection closed")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def _encode_controller(name: str, vendor: str, colors: list[RGBColor],
                      device_type: int = 5, active_mode: int = 0) -> bytes:
    """Build a protocol-v3 controller data block."""
    rest = struct.pack("<i", device_type)
    rest += _pack_string(name)
    rest += _pack_string(vendor)
    rest += _pack_string("Test device")
    rest += _pack_string("1.0")
    rest += _pack_string("SN123")
    rest += _pack_string("usb")

    # One mode: Direct.
    rest += struct.pack("<H", 1)
    rest += struct.pack("<i", active_mode)  # active mode
    rest += _pack_string("Direct\x00")
    rest += struct.pack("<i", 0)  # mode value (v3)
    rest += struct.pack("<I", 0)  # flags
    rest += struct.pack("<II", 0, 0)  # speed min/max
    rest += struct.pack("<II", 0, 0)  # brightness min/max
    rest += struct.pack("<II", 0, 0)  # colors min/max
    rest += struct.pack("<II", 0, 0)  # speed/brightness
    rest += struct.pack("<II", 0, 0)  # direction/color mode
    rest += struct.pack("<H", 0)  # mode colors

    # One linear zone covering all LEDs.
    rest += struct.pack("<H", 1)
    rest += _pack_string("Keyboard\x00")
    rest += struct.pack("<i", 1)  # linear
    rest += struct.pack("<III", 0, max(0, len(colors) - 1), len(colors))
    rest += struct.pack("<H", 0)  # no matrix

    # LEDs (protocol v3: name + u32 RGB value).
    rest += struct.pack("<H", len(colors))
    for index, color in enumerate(colors):
        rest += _pack_string(f"LED{index}\x00")
        rest += _pack_color(color)

    # Current colors.
    rest += struct.pack("<H", len(colors))
    for color in colors:
        rest += _pack_color(color)

    return struct.pack("<I", len(rest)) + rest


class FakeOpenRGB:
    """Minimal OpenRGB SDK server for integration tests."""

    def __init__(self, devices: list[dict]):
        self.devices = devices
        self.writes: list[tuple[int, list[RGBColor]]] = []
        self.ignore_writes = False
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self.connections = 0
        self._server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._server.bind(("127.0.0.1", 0))
        self._server.listen(5)
        self.port = self._server.getsockname()[1]
        self._thread = threading.Thread(target=self._accept_loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        try:
            self._server.close()
        except OSError:
            pass

    def add_device(self, device: dict) -> None:
        """Add a controller after the client has already connected."""
        with self._lock:
            self.devices.append(device)

    def _accept_loop(self) -> None:
        while not self._stop.is_set():
            try:
                conn, _ = self._server.accept()
            except OSError:
                return
            with self._lock:
                self.connections += 1
            threading.Thread(target=self._handle, args=(conn,), daemon=True).start()

    def _send(self, conn: socket.socket, device_id: int, command: int,
              body: bytes = b"") -> None:
        conn.sendall(b"ORGB" + struct.pack("<III", device_id, command, len(body)) + body)

    def _handle(self, conn: socket.socket) -> None:
        with conn:
            while not self._stop.is_set():
                try:
                    header = _recv_exact(conn, 16)
                except (ConnectionError, OSError):
                    return
                magic, device_id, command, size = struct.unpack("<4sIII", header)
                if magic != b"ORGB":
                    return
                body = _recv_exact(conn, size) if size else b""
                if command == 40:
                    self._send(conn, 0, 40, struct.pack("<I", 3))
                elif command == 0:
                    with self._lock:
                        count = len(self.devices)
                    self._send(conn, 0, 0, struct.pack("<I", count))
                elif command == 1:
                    with self._lock:
                        data = _encode_controller(
                            self.devices[device_id]["name"],
                            self.devices[device_id]["vendor"],
                            self.devices[device_id]["colors"],
                            self.devices[device_id].get("type", 5),
                            self.devices[device_id].get("active_mode", 0),
                        )
                    self._send(conn, device_id, 1, data)
                elif command == 1100:
                    # SetCustomMode: no response in v3.
                    pass
                elif command == 1101:
                    # UpdateMode: data_size + mode_idx + mode data.
                    mode_idx = struct.unpack_from("<i", body, 4)[0]
                    with self._lock:
                        self.devices[device_id]["active_mode"] = mode_idx
                elif command == 1050:
                    # data_size(u32) + num_colors(u16) + RGBx3
                    count = struct.unpack_from("<H", body, 4)[0]
                    colors = [
                        RGBColor(*body[6 + index * 4: 9 + index * 4])
                        for index in range(count)
                    ]
                    with self._lock:
                        if not self.ignore_writes:
                            self.devices[device_id]["colors"] = colors
                        self.writes.append((device_id, list(colors)))
                elif command == 1051:
                    # zone data: data_size + zone_idx + num_colors + colors
                    count = struct.unpack_from("<H", body, 8)[0]
                    colors = [
                        RGBColor(*body[12 + index * 4: 15 + index * 4])
                        for index in range(count)
                    ]
                    with self._lock:
                        if not self.ignore_writes:
                            self.devices[device_id]["colors"] = colors
                        self.writes.append((device_id, list(colors)))
                else:
                    # Unknown/unhandled command: no response.
                    pass


class FakeWLEDUDP:
    """Minimal WLED DDP UDP receiver for integration tests."""

    def __init__(self, led_count: int = 8):
        self.led_count = led_count
        self.packets: list[bytes] = []
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._sock.bind(("127.0.0.1", 0))
        self._sock.settimeout(0.05)
        self.port = self._sock.getsockname()[1]
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        try:
            self._sock.close()
        except OSError:
            pass

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                data, _ = self._sock.recvfrom(65535)
            except socket.timeout:
                continue
            except OSError:
                return
            with self._lock:
                self.packets.append(data)

    def latest_frame(self):
        """Reconstruct the latest full strip from all DDP packets."""
        with self._lock:
            packets = list(self.packets)
        leds: dict[int, tuple[int, int, int]] = {}
        for packet in packets:
            if len(packet) < 10:
                continue
            offset_channels = int.from_bytes(packet[4:8], "big")
            length = int.from_bytes(packet[8:10], "big")
            start = offset_channels // 3
            payload = packet[10:10 + length]
            for index in range(0, len(payload) - 2, 3):
                leds[start + index // 3] = tuple(
                    payload[index:index + 3]  # type: ignore[arg-type]
                )
        if not leds:
            return None
        return [leds[index] for index in sorted(leds)]

    def packet_count(self) -> int:
        with self._lock:
            return len(self.packets)


def _wait_for(predicate, timeout: float = 4.0, interval: float = 0.02):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(interval)
    return predicate()


def _make_manager(fake: FakeOpenRGB, **overrides) -> RGBStateManager:
    config = RGBConfig(
        enabled=True,
        host="127.0.0.1",
        port=fake.port,
        devices=["HyperX"],
        base_color_hex="#ffa500",
        global_brightness=100,
        animation_speed=1.0,
        audio_reaction=True,
    )
    config.__dict__.update(overrides)
    return RGBStateManager(config)


class TestRGBColor:
    def test_from_hex(self):
        assert RGBColor.from_hex("#ff0000") == RGBColor(255, 0, 0)

    def test_from_hex_no_hash(self):
        assert RGBColor.from_hex("00ff00") == RGBColor(0, 255, 0)

    def test_to_hex(self):
        assert RGBColor(1, 2, 3).to_hex() == "#010203"

    def test_clamp(self):
        color = RGBColor(-1, 300, 128)
        assert (color.r, color.g, color.b) == (0, 255, 128)

    def test_eq(self):
        assert RGBColor(1, 2, 3) == RGBColor(1, 2, 3)
        assert RGBColor(1, 2, 3) != RGBColor(1, 2, 4)


class TestOpenRGBClient:
    def test_connect_reads_devices_and_metadata(self):
        fake = FakeOpenRGB([{
            "name": "HyperX Alloy Elite RGB",
            "vendor": "HyperX",
            "colors": [RGBColor(0, 0, 0)] * 3,
            "type": 5,
        }])
        try:
            client = OpenRGBClient(port=fake.port)
            assert client.connect() is True
            assert client.connected is True
            assert client.protocol_version == 3
            devices = client.get_devices()
            assert len(devices) == 1
            device = devices[0]
            assert device.name == "HyperX Alloy Elite RGB"
            assert device.vendor == "HyperX"
            assert device.type == "keyboard"
            assert device.total_leds == 3
            assert len(device.zones) == 1
            assert device.zones[0].leds_count == 3
            assert [mode.name for mode in device.modes] == ["Direct"]
        finally:
            fake.stop()

    def test_set_leds_writes_and_verifies_readback(self):
        fake = FakeOpenRGB([{
            "name": "HyperX Keyboard",
            "vendor": "HyperX",
            "colors": [RGBColor(0, 0, 0)] * 3,
            "type": 5,
        }])
        try:
            client = OpenRGBClient(port=fake.port)
            assert client.connect()
            device = client.get_device_by_name("hyperx")
            assert device is not None
            orange = RGBColor(255, 165, 0)
            assert client.set_leds(device, [orange, orange, orange]) is True
            assert fake.writes and fake.writes[-1][0] == device.id
            assert fake.writes[-1][1] == [orange, orange, orange]
            refreshed = client.get_device_by_name("hyperx")
            assert refreshed is not None
            assert all(color == orange for color in refreshed.colors)
        finally:
            fake.stop()

    def test_set_device_color_rejects_wrong_led_count(self):
        fake = FakeOpenRGB([{
            "name": "Test Keyboard",
            "vendor": "Test",
            "colors": [RGBColor(0, 0, 0)] * 3,
            "type": 5,
        }])
        try:
            client = OpenRGBClient(port=fake.port)
            assert client.connect()
            device = client.get_devices()[0]
            with pytest.raises(Exception):
                client.set_leds(device, [RGBColor(255, 0, 0)])
        finally:
            fake.stop()

    def test_set_device_color_reports_failure_when_readback_mismatches(self):
        fake = FakeOpenRGB([{
            "name": "Test Keyboard",
            "vendor": "Test",
            "colors": [RGBColor(0, 0, 0)] * 3,
            "type": 5,
        }])
        fake.ignore_writes = True
        try:
            client = OpenRGBClient(port=fake.port)
            assert client.connect()
            device = client.get_devices()[0]
            assert client.set_device_color(device, RGBColor(255, 0, 0)) is False
            assert client.last_error is not None
            assert "did not apply" in client.last_error or "mismatch" in client.last_error
        finally:
            fake.stop()

    def test_connect_failure_reports_last_error(self):
        # Bind and close a port to get a closed endpoint.
        probe = socket.socket()
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
        probe.close()
        client = OpenRGBClient(port=port, timeout=1.0)
        assert client.connect() is False
        assert client.connected is False
        assert client.last_error is not None

    def test_old_protocol_is_rejected(self):
        fake = FakeOpenRGB([{
            "name": "Old Keyboard",
            "vendor": "Test",
            "colors": [RGBColor(0, 0, 0)] * 2,
            "type": 5,
        }])
        # Replace the version response with protocol 2.
        original_send = fake._send

        def send_version(conn, device_id, command, body=b""):
            if command == 40:
                conn.sendall(b"ORGB" + struct.pack("<III", 0, 40, 4) + struct.pack("<I", 2))
            else:
                original_send(conn, device_id, command, body)

        fake._send = send_version
        try:
            client = OpenRGBClient(port=fake.port, timeout=2.0)
            assert client.connect() is False
            assert "too old" in (client.last_error or "")
        finally:
            fake.stop()

    def test_get_device_by_id_and_missing(self):
        fake = FakeOpenRGB([{
            "name": "Keyboard",
            "vendor": "Test",
            "colors": [RGBColor(0, 0, 0)] * 2,
            "type": 5,
        }, {
            "name": "Mouse",
            "vendor": "Test",
            "colors": [RGBColor(0, 0, 0)] * 2,
            "type": 6,
        }])
        try:
            client = OpenRGBClient(port=fake.port)
            assert client.connect()
            assert client.get_device_by_id(1) is not None
            assert client.get_device_by_name("mouse") is not None
            assert client.get_device_by_name("does-not-exist") is None
        finally:
            fake.stop()



class TestOpenRGBDeviceDiscovery:
    @staticmethod
    def _device(name: str, vendor: str, count: int = 2,
                device_type: int = 5) -> dict:
        return {
            "name": name,
            "vendor": vendor,
            "colors": [RGBColor(0, 0, 0)] * count,
            "type": device_type,
        }

    def test_refresh_picks_up_late_controllers_without_reconnect(self):
        fake = FakeOpenRGB([])
        try:
            client = OpenRGBClient(port=fake.port, timeout=2.0)
            assert client.connect() is True
            assert client.get_devices() == []
            # Zero controllers is a retryable enumeration condition, not a
            # dropped connection.
            assert client.refresh_devices() is False
            assert client.connected is True
            fake.add_device(self._device("HyperX Alloy Elite RGB", "HyperX"))
            assert client.refresh_devices() is True
            assert [d.name for d in client.get_devices()] == [
                "HyperX Alloy Elite RGB"
            ]
            assert fake.connections == 1
        finally:
            fake.stop()

    def test_manager_recovers_when_server_enumerates_after_start(self):
        fake = FakeOpenRGB([])
        manager = None
        try:
            manager = _make_manager(fake, devices=["HyperX"])
            manager.start()
            assert _wait_for(lambda: fake.connections == 1, 2.0)
            time.sleep(0.4)
            assert manager.connected is False

            fake.add_device(self._device("HyperX Alloy Elite RGB", "HyperX"))
            assert _wait_for(
                lambda: manager.connected
                and manager.selected_device_names
                == ["HyperX Alloy Elite RGB"],
                5.0,
            )
            # Recovery happened through an in-place refresh, not a new
            # handshake or a reinitialized device session.
            assert fake.connections == 1
            status = manager.get_status()
            assert status["openrgb_server_reachable"] is True
            assert status["openrgb_devices_found"] == 1
            assert status["openrgb_devices_selected"] == 1
            assert status["device_selection_error"] is None
        finally:
            if manager is not None:
                manager.stop()
            fake.stop()

    def test_mismatch_keeps_session_and_reports_clearly(self):
        fake = FakeOpenRGB([
            self._device("HyperX Alloy Elite RGB", "HyperX"),
            self._device("ROCCAT Kone Aimo 16K", "ROCCAT", device_type=6),
        ])
        manager = None
        try:
            manager = _make_manager(fake, devices=["DoesNotExist"])
            manager.start()
            assert _wait_for(
                lambda: manager.get_status()["openrgb_devices_found"] == 2,
                3.0,
            )
            # Repeated retries must not reconnect/reinitialize the session.
            time.sleep(2.5)
            status = manager.get_status()
            assert status["openrgb_devices_selected"] == 0
            assert "No selected RGB devices matched" in (
                status["device_selection_error"] or ""
            )
            assert status["openrgb_server_reachable"] is True
            assert fake.connections == 1
        finally:
            if manager is not None:
                manager.stop()
            fake.stop()

    def test_case_insensitive_and_vendor_matching_selects_only_configured(self):
        fake = FakeOpenRGB([
            self._device("Alloy Elite RGB", "HyperX"),
            self._device("Kone Aimo 16K", "ROCCAT", device_type=6),
        ])
        manager = None
        try:
            manager = _make_manager(
                fake, devices=["roccat", "HYPERX"]
            )
            manager.start()
            assert _wait_for(
                lambda: manager.connected
                and len(manager.selected_device_names) == 2,
                3.0,
            )
            assert set(manager.selected_device_names) == {
                "Kone Aimo 16K",
                "Alloy Elite RGB",
            }
            assert _wait_for(lambda: bool(fake.writes), 3.0)
            selected_ids = {d.id for d in manager._selected_devices}
            written_ids = {device_id for device_id, _ in fake.writes}
            assert written_ids <= selected_ids
        finally:
            if manager is not None:
                manager.stop()
            fake.stop()


class TestRGBStateManager:
    def test_initial_state_and_status(self):
        manager = RGBStateManager(RGBConfig(enabled=True, devices=["HyperX"]))
        assert manager.state == JarvisRGBState.IDLE
        assert manager.connected is False
        status = manager.get_status()
        assert status["enabled"] is True
        assert status["state"] == "idle"
        assert "base_color" in status
        assert "protocol_version" in status
        assert "device_details" in status
        manager.stop()

    def test_set_state_and_base_color(self):
        manager = RGBStateManager(RGBConfig(enabled=True))
        manager.set_state(JarvisRGBState.THINKING)
        assert manager.state == JarvisRGBState.THINKING
        manager.set_base_color("#00ff00")
        assert manager.get_status()["base_color"] == "#00ff00"
        manager.stop()

    def test_selects_only_matching_devices(self):
        fake = FakeOpenRGB([
            {"name": "HyperX Alloy Elite RGB", "vendor": "HyperX",
             "colors": [RGBColor(0, 0, 0)] * 2, "type": 5},
            {"name": "ROCCAT Kone AIMO 16K", "vendor": "ROCCAT",
             "colors": [RGBColor(0, 0, 0)] * 2, "type": 6},
        ])
        manager = None
        try:
            manager = _make_manager(fake, devices=["HyperX"])
            manager.start()
            assert _wait_for(lambda: manager.connected and len(manager.selected_device_names) == 1)
            assert manager.selected_device_names == ["HyperX Alloy Elite RGB"]
            status = manager.get_status()
            assert status["device_count"] == 1
            assert status["device_details"][0]["name"] == "HyperX Alloy Elite RGB"
            assert status["device_details"][0]["type"] == "keyboard"
        finally:
            if manager is not None:
                manager.stop()
            fake.stop()

    def test_error_is_solid_red(self):
        fake = FakeOpenRGB([{
            "name": "HyperX Keyboard", "vendor": "HyperX",
            "colors": [RGBColor(0, 0, 0)] * 3, "type": 5,
        }])
        manager = None
        try:
            manager = _make_manager(fake)
            manager.start()
            assert _wait_for(lambda: manager.connected and manager.selected_device_names)
            manager.set_state(JarvisRGBState.ERROR)
            assert _wait_for(lambda: any(
                all(color.r == 255 and color.g == 0 and color.b == 0
                    for color in colors)
                for _dev, colors in fake.writes[-3:]
            ))
            last_colors = fake.writes[-1][1]
            assert all(color == RGBColor(255, 0, 0) for color in last_colors)
        finally:
            if manager is not None:
                manager.stop()
            fake.stop()

    def test_thinking_wave_uses_base_color(self):
        fake = FakeOpenRGB([{
            "name": "HyperX Keyboard", "vendor": "HyperX",
            "colors": [RGBColor(0, 0, 0)] * 4, "type": 5,
        }])
        manager = None
        try:
            manager = _make_manager(fake)
            manager.start()
            assert _wait_for(lambda: manager.connected and manager.selected_device_names)
            manager.set_base_color("#0000ff")
            manager.set_state(JarvisRGBState.THINKING)
            assert _wait_for(lambda: len(fake.writes) >= 2)
            last = fake.writes[-1][1]
            assert len(last) == 4
            # Neural thinking produces spatial variation, not a flat color.
            assert len({color.to_hex() for color in last}) > 1
        finally:
            if manager is not None:
                manager.stop()
            fake.stop()

    def test_speaking_follows_audio_level(self):
        fake = FakeOpenRGB([{
            "name": "HyperX Keyboard", "vendor": "HyperX",
            "colors": [RGBColor(0, 0, 0)] * 3, "type": 5,
        }])
        manager = None
        try:
            manager = _make_manager(fake)
            manager.start()
            assert _wait_for(lambda: manager.connected and manager.selected_device_names)
            manager.set_state(JarvisRGBState.SPEAKING)
            manager.update_audio_level(1.0)
            assert _wait_for(lambda: fake.writes and max(
                color.r + color.g + color.b for color in fake.writes[-1][1]
            ) > 400)
            manager.update_audio_level(0.0)
            assert _wait_for(lambda: min(
                color.r + color.g + color.b for color in fake.writes[-1][1]
            ) < 150)
        finally:
            if manager is not None:
                manager.stop()
            fake.stop()

    def test_test_effect_non_blocking_and_restores(self):
        fake = FakeOpenRGB([{
            "name": "HyperX Keyboard", "vendor": "HyperX",
            "colors": [RGBColor(0, 0, 0)] * 3, "type": 5,
        }])
        manager = None
        try:
            manager = _make_manager(fake)
            manager.start()
            assert _wait_for(lambda: manager.connected and manager.selected_device_names)
            manager.set_state(JarvisRGBState.IDLE)
            start = time.monotonic()
            assert manager.test_effect(JarvisRGBState.ERROR) is True
            assert time.monotonic() - start < 1.0, "test_effect blocked"
            assert _wait_for(lambda: fake.writes and all(
                color.r == 255 and color.g == 0 and color.b == 0
                for color in fake.writes[-1][1]
            ), 3.0)
            time.sleep(2.4)
            # The 2-second test expired; the manager returned to IDLE.
            assert not all(
                color.r == 255 and color.g == 0 and color.b == 0
                for color in fake.writes[-1][1]
            )
        finally:
            if manager is not None:
                manager.stop()
            fake.stop()

    def test_stop_restores_original_mode_and_colors(self):
        fake = FakeOpenRGB([{
            "name": "HyperX Keyboard", "vendor": "HyperX",
            "colors": [RGBColor(0, 255, 255)] * 3, "type": 5,
            "active_mode": 0,
        }])
        original_colors = list(fake.devices[0]["colors"])
        original_mode = fake.devices[0]["active_mode"]
        manager = None
        try:
            manager = _make_manager(fake, base_color_hex="#ffa500")
            manager.start()
            assert _wait_for(lambda: manager.connected and manager.selected_device_names)
            manager.set_state(JarvisRGBState.ERROR)
            assert _wait_for(lambda: fake.writes and all(
                color.r == 255 and color.g == 0 and color.b == 0
                for color in fake.writes[-1][1]
            ), 3.0)
            manager.stop()
            assert fake.devices[0]["active_mode"] == original_mode
            assert fake.devices[0]["colors"] == original_colors
        finally:
            if manager is not None:
                manager.stop()
            fake.stop()

    def test_disabled_does_not_connect(self):
        fake = FakeOpenRGB([{
            "name": "HyperX Keyboard", "vendor": "HyperX",
            "colors": [RGBColor(0, 0, 0)] * 2, "type": 5,
        }])
        manager = RGBStateManager(RGBConfig(
            enabled=False, host="127.0.0.1", port=fake.port, devices=["HyperX"],
        ))
        manager.start()
        try:
            time.sleep(0.5)
            assert manager.connected is False
            assert fake.writes == []
        finally:
            manager.stop()
            fake.stop()

    def test_write_failure_is_isolated(self):
        fake = FakeOpenRGB([{
            "name": "HyperX Keyboard", "vendor": "HyperX",
            "colors": [RGBColor(0, 0, 0)] * 3, "type": 5,
        }])
        fake.ignore_writes = True
        manager = None
        try:
            manager = _make_manager(fake)
            manager.start()
            assert _wait_for(lambda: manager.connected and manager.selected_device_names)
            manager.set_state(JarvisRGBState.LISTENING)
            time.sleep(0.5)
            assert manager.get_status()["last_error"] is not None
            # The manager remains connected and keeps running.
            assert manager.connected is True
        finally:
            if manager is not None:
                manager.stop()
            fake.stop()


class TestRGBAudioVisualizer:
    class _Manager:
        def __init__(self):
            self.levels = []

        def update_audio_level(self, level: float) -> None:
            self.levels.append(level)

    def test_polls_tts_provider_and_smooths(self):
        manager = self._Manager()
        values = iter([0.0, 1.0, 1.0, 0.0])
        visualizer = RGBAudioVisualizer(
            manager, audio_provider=lambda: next(values, 0.0)
        )
        visualizer.start()
        try:
            assert _wait_for(lambda: len(manager.levels) >= 5)
            assert max(manager.levels) > 0.5
            assert visualizer.last_error is None
        finally:
            visualizer.stop()

    def test_missing_provider_is_explicit_not_fake(self):
        manager = self._Manager()
        visualizer = RGBAudioVisualizer(manager)
        visualizer.start()
        try:
            assert _wait_for(lambda: visualizer.last_error is not None)
            assert "No TTS audio provider" in visualizer.last_error
            assert manager.levels == [] or all(level == 0.0 for level in manager.levels)
        finally:
            visualizer.stop()


class TestTTSAudio:
    def test_rms_envelope_int16(self):
        envelope = rms_envelope([0, 0, 16000, -16000], 16000, frame_ms=50)
        assert len(envelope) == 1
        assert 0.3 < envelope[0] < 0.7

    def test_rms_envelope_silence(self):
        assert rms_envelope([0, 0, 0], 16000, frame_ms=50) == [0.0]

    def test_level_at_clamps(self):
        assert level_at([0.0, 1.0, 0.0], 2.0, 1.0) == 1.0
        assert level_at([0.0, 1.0, 0.0], 2.0, 99.0) == 0.0
        assert level_at([], 1.0, 0.0) == 0.0

    def test_tts_queued_speech_publishes_audio_level(self):
        from jarvis.output.tts import _QueuedSpeech

        speech = _QueuedSpeech()
        levels = []
        speech.set_audio_level_provider(levels.append)
        speech._update_audio_from_envelope([0.0, 1.0, 0.0], 2.0, 1.0)
        assert levels[-1] == 1.0
        speech._publish_audio_level(0.25)
        assert speech.get_audio_level() == 0.25


class TestRGBStatus:
    def test_status_file_and_reconnect(self, tmp_path):
        fake = FakeOpenRGB([{
            "name": "HyperX Keyboard", "vendor": "HyperX",
            "colors": [RGBColor(0, 0, 0)] * 3, "type": 5,
        }])
        status_path = tmp_path / "rgb_status.json"
        manager = RGBStateManager(RGBConfig(
            enabled=True,
            host="127.0.0.1",
            port=fake.port,
            devices=["HyperX"],
            base_color_hex="#ffa500",
            status_path=str(status_path),
        ))
        manager.start()
        try:
            assert _wait_for(lambda: manager.connected and manager.selected_device_names)
            manager._write_status()
            data = json.loads(status_path.read_text())
            assert data["connected"] is True
            assert data["devices"] == ["HyperX Keyboard"]
            assert data["base_color"] == "#ffa500"
            assert data["protocol_version"] == 3
            assert manager.reconnect() is True
            assert manager.connected
            manager._write_status()
            assert json.loads(status_path.read_text())["connected"] is True
        finally:
            manager.stop()
            fake.stop()

    def test_status_formatting(self, tmp_path):
        from jarvis.rgb.status import (
            format_status,
            read_status,
            write_status,
        )

        path = tmp_path / "status.json"
        assert "disabled" in format_status(None)
        assert "not connected" in format_status(
            {"enabled": True, "connected": False, "last_error": "timeout"}
        )
        assert write_status({
            "enabled": True,
            "connected": True,
            "devices": ["HyperX Keyboard"],
            "base_color": "#ff0000",
            "state": "idle",
            "protocol_version": 3,
            "audio_level": 0.1,
            "last_error": None,
        }, path)
        status = read_status(path)
        assert status is not None and status["connected"] is True
        assert "HyperX Keyboard" in format_status(status)
        assert "Connected" in format_status(status)
        assert get_effect_for_state(JarvisRGBState.IDLE.value).name == "Breathe"
        assert get_effect_for_state(JarvisRGBState.LISTENING.value).name == "Pulse"
        assert get_effect_for_state(JarvisRGBState.THINKING.value).name == "Rainbow"
        assert get_effect_for_state(JarvisRGBState.SPEAKING.value).name == "Spectrum"
        assert get_effect_for_state(JarvisRGBState.ERROR.value).name == "Solid"


class TestRGBEffects:
    def test_get_effect_for_state(self):
        assert get_effect_for_state(JarvisRGBState.IDLE.value).name == "Breathe"
        assert get_effect_for_state(JarvisRGBState.LISTENING.value).name == "Pulse"
        assert get_effect_for_state(JarvisRGBState.THINKING.value).name == "Rainbow"
        assert get_effect_for_state(JarvisRGBState.SPEAKING.value).name == "Spectrum"
        assert get_effect_for_state(JarvisRGBState.ERROR.value).name == "Solid"


class TestRGBIntegration:
    def test_ptt_engine_rgb_callback(self):
        from jarvis.listening.ptt_engine import PTTState, PushToTalkEngine

        cfg = MagicMock()
        cfg.voice_control_mode = "push_to_talk"
        cfg.ptt_activation_sound_s = 0.16
        cfg.ptt_deactivation_sound_s = 0.14
        cfg.sample_rate = 16000
        cfg.voice_device = None
        stt_manager = MagicMock()
        tts = MagicMock()
        tts.enabled = False
        states = []

        engine = PushToTalkEngine(
            cfg, stt_manager, None,
            emit=lambda _type, _data: None,
            tts=tts,
            rgb_callback=states.append,
        )
        engine._set_state(PTTState.RECORDING)
        engine._set_state(PTTState.TRANSCRIBING)
        engine._set_state(PTTState.SPEAKING)
        engine._set_state(PTTState.ERROR)
        engine._set_state(PTTState.IDLE)
        assert states == ["listening", "thinking", "speaking", "error", "idle"]


class TestRGBStateManagerWLED:
    def _make_manager(self, fake: FakeOpenRGB, wled: WLEDConfig,
                     **overrides):
        config = RGBConfig(
            enabled=True,
            host="127.0.0.1",
            port=fake.port,
            devices=["HyperX"],
            base_color_hex="#ffa500",
            global_brightness=100,
            animation_speed=1.0,
            audio_reaction=True,
            wled=wled,
        )
        config.__dict__.update(overrides)
        return RGBStateManager(config)

    def test_wled_uses_own_profile_while_openrgb_keeps_shared_engine(self):
        fake = FakeOpenRGB([{
            "name": "HyperX Keyboard", "vendor": "HyperX",
            "colors": [RGBColor(0, 0, 0)] * 8, "type": 5,
        }])
        wled = FakeWLEDUDP(8)
        manager = None
        try:
            manager = self._make_manager(
                fake,
                WLEDConfig(
                    enabled=True, host="127.0.0.1", port=wled.port,
                    led_count=8, fps=20, timeout_ms=500,
                ),
            )
            manager.start()
            assert _wait_for(
                lambda: manager.connected and wled.packet_count() > 0
            )

            # WLED ERROR is a deliberate controlled red warning scan, not
            # the old solid-red shared profile; OpenRGB keeps solid red.
            manager.set_state(JarvisRGBState.ERROR)
            assert _wait_for(
                lambda: (wled.latest_frame() is not None
                         and sum(c[0] for c in wled.latest_frame())
                         / len(wled.latest_frame()) > 100
                         and max(c[1] for c in wled.latest_frame()) < 100
                         and max(c[2] for c in wled.latest_frame()) < 100),
                3.0,
            )
            assert _wait_for(
                lambda: fake.writes and all(
                    c == RGBColor(255, 0, 0) for c in fake.writes[-1][1]
                ),
                3.0,
            )

            manager.set_state(JarvisRGBState.THINKING)
            assert _wait_for(
                lambda: (wled.latest_frame() is not None
                         and len(set(wled.latest_frame())) > 1),
                3.0,
            )
            assert _wait_for(
                lambda: fake.writes and len({
                    c.to_hex() for c in fake.writes[-1][1]
                }) > 1,
                3.0,
            )

            # The shared OpenRGB engine and the WLED-only profile must stay
            # independently reproducible from the same state/phase/audio/base.
            device = manager._client.get_device_by_name("hyperx")
            assert device is not None
            manager._phase = 2.5
            manager._audio_level_smooth = 0.4
            assert manager.build_frame(8, JarvisRGBState.THINKING) == \
                manager._device_colors(device, JarvisRGBState.THINKING)
            wled_thinking = manager.build_wled_frame(
                8, JarvisRGBState.THINKING, force=True
            )
            assert len({(c.r, c.g, c.b) for c in wled_thinking}) > 1
            assert wled_thinking != manager.build_frame(
                8, JarvisRGBState.THINKING
            )

            manager.set_base_color("#0000ff")
            assert manager.build_frame(8, JarvisRGBState.THINKING) == \
                manager._device_colors(device, JarvisRGBState.THINKING)
            assert manager.build_wled_frame(
                8, JarvisRGBState.THINKING, force=True
            ) != manager.build_frame(8, JarvisRGBState.THINKING)

            manager.set_state(JarvisRGBState.SPEAKING)
            manager._phase = 3.25
            manager._audio_level_smooth = 0.7
            assert manager.build_frame(8, JarvisRGBState.SPEAKING) == \
                manager._device_colors(device, JarvisRGBState.SPEAKING)
            assert manager.build_wled_frame(
                8, JarvisRGBState.SPEAKING, force=True
            ) != manager.build_frame(8, JarvisRGBState.SPEAKING)

            manager.set_state(JarvisRGBState.IDLE)
            assert manager.build_frame(8, JarvisRGBState.IDLE) == \
                manager._device_colors(device, JarvisRGBState.IDLE)
            assert manager.build_wled_frame(
                8, JarvisRGBState.IDLE, force=True
            ) != manager.build_frame(8, JarvisRGBState.IDLE)
        finally:
            if manager is not None:
                manager.stop()
            wled.stop()
            fake.stop()

    def test_wled_runs_when_openrgb_is_unreachable(self):
        probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        probe.bind(("127.0.0.1", 0))
        closed_port = probe.getsockname()[1]
        probe.close()

        wled = FakeWLEDUDP(6)
        manager = None
        try:
            # Build directly: the OpenRGB endpoint is intentionally closed.
            config = RGBConfig(
                enabled=True,
                host="127.0.0.1",
                port=closed_port,
                devices=["HyperX"],
                base_color_hex="#ffa500",
                global_brightness=100,
                animation_speed=1.0,
                audio_reaction=True,
                wled=WLEDConfig(
                    enabled=True, host="127.0.0.1", port=wled.port,
                    led_count=6, fps=20, timeout_ms=500,
                ),
            )
            manager = RGBStateManager(config)
            manager.start()
            assert _wait_for(lambda: wled.packet_count() > 0, 5.0)
            status = manager.get_status()
            assert status["connected"] is False
            assert status["wled"]["connected"] is True
            assert status["wled"]["frames_sent"] > 0
        finally:
            if manager is not None:
                manager.stop()
            wled.stop()

    def test_openrgb_continues_when_wled_send_fails(self):
        fake = FakeOpenRGB([{
            "name": "HyperX Keyboard", "vendor": "HyperX",
            "colors": [RGBColor(0, 0, 0)] * 8, "type": 5,
        }])

        class AlwaysFailingSocket:
            def connect(self, address):
                raise OSError("WLED unreachable (test)")

            def setblocking(self, flag):
                pass

            def close(self):
                pass

        manager = None
        try:
            manager = self._make_manager(
                fake,
                WLEDConfig(
                    enabled=True, host="127.0.0.1", port=65533,
                    led_count=8, fps=20,
                    socket_factory=AlwaysFailingSocket,  # type: ignore[arg-type]
                ),
            )
            manager.start()
            assert _wait_for(lambda: manager.connected and len(fake.writes) > 0)
            baseline = len(fake.writes)
            assert _wait_for(lambda: len(fake.writes) > baseline + 5, 3.0)
            assert manager.connected is True
            wled_status = manager.get_status()["wled"]
            assert wled_status["connected"] is False
            assert wled_status["send_errors"] > 0
            assert wled_status["fps"] < 20
        finally:
            if manager is not None:
                manager.stop()
            fake.stop()

    def test_wled_identical_frames_are_deduplicated(self):
        fake = FakeOpenRGB([{
            "name": "HyperX Keyboard", "vendor": "HyperX",
            "colors": [RGBColor(0, 0, 0)] * 8, "type": 5,
        }])
        wled = FakeWLEDUDP(8)
        manager = None
        try:
            manager = self._make_manager(
                fake,
                WLEDConfig(
                    enabled=True, host="127.0.0.1", port=wled.port,
                    led_count=8, fps=20, timeout_ms=500,
                ),
            )
            manager.start()
            assert _wait_for(lambda: manager.connected and wled.packet_count() > 0)
            manager.set_state(JarvisRGBState.ERROR)
            assert _wait_for(
                lambda: (wled.latest_frame() is not None
                         and sum(c[0] for c in wled.latest_frame())
                         / len(wled.latest_frame()) > 100
                         and max(c[1] for c in wled.latest_frame()) < 100
                         and max(c[2] for c in wled.latest_frame()) < 100),
                3.0,
            )
            # Freeze the animation phase so the WLED-only profile is static;
            # the driver must then deduplicate identical frames instead of
            # flooding UDP.  The state machine keeps ticking.
            manager._advance_phase = lambda: None  # type: ignore[method-assign]
            manager._phase = 2.0
            manager._audio_level_smooth = 0.0
            assert _wait_for(
                lambda: manager.get_status()["wled"]["deduped"] > 0,
                3.0,
            )
            status = manager.get_status()["wled"]
            assert status["packets_sent"] == status["frames_sent"]
            assert wled.packet_count() == status["packets_sent"]
        finally:
            if manager is not None:
                manager.stop()
            wled.stop()
            fake.stop()

    def test_wled_segment_mapping_uses_full_configured_strip(self):
        fake = FakeOpenRGB([{
            "name": "HyperX Keyboard", "vendor": "HyperX",
            "colors": [RGBColor(0, 0, 0)] * 8, "type": 5,
        }])
        wled = FakeWLEDUDP(12)
        manager = None
        try:
            manager = self._make_manager(
                fake,
                WLEDConfig(
                    enabled=True, host="127.0.0.1", port=wled.port,
                    led_count=12, fps=20,
                    segments=({"start": 0, "stop": 5},
                              {"start": 5, "stop": 12}),
                ),
            )
            manager.start()
            assert _wait_for(lambda: manager.connected and wled.packet_count() > 0)
            assert _wait_for(lambda: wled.latest_frame() is not None, 3.0)
            assert len(wled.latest_frame()) == 12
            # Segments tile the strip; one full DDP frame is sent, not an
            # invented per-segment offset.
            assert all(color != (0, 0, 0) for color in wled.latest_frame())
        finally:
            if manager is not None:
                manager.stop()
            wled.stop()
            fake.stop()


    def _full_wled_payload(self, manager: RGBStateManager, **overrides):
        status = manager.get_status()["wled"]
        data = {
            "enabled": manager.get_status()["wled_enabled"],
            "host": status["host"],
            "port": status["port"],
            "led_count": status["led_count"],
            "segments": status["segments"],
            "fps": status["configured_fps"],
            "timeout_ms": status["timeout_ms"],
            "connect_on_start": True,
            "auto_reconnect": True,
            "power_enabled": manager.get_status()["wled_power"],
        }
        data.update(overrides)
        return data

    def test_wled_power_off_darkens_strip_only(self):
        fake = FakeOpenRGB([{
            "name": "HyperX Keyboard", "vendor": "HyperX",
            "colors": [RGBColor(0, 0, 0)] * 8, "type": 5,
        }])
        wled = FakeWLEDUDP(8)
        manager = None
        try:
            manager = self._make_manager(
                fake,
                WLEDConfig(
                    enabled=True, host="127.0.0.1", port=wled.port,
                    led_count=8, fps=20, timeout_ms=500,
                ),
            )
            manager.start()
            assert _wait_for(
                lambda: manager.connected and wled.packet_count() > 0
            )
            manager.set_state(JarvisRGBState.THINKING)
            assert _wait_for(
                lambda: wled.latest_frame() is not None
                and any(c != (0, 0, 0) for c in wled.latest_frame()),
                3.0,
            )
            openrgb_baseline = len(fake.writes)

            assert manager.set_wled_power(False)["ok"] is True
            assert _wait_for(
                lambda: wled.latest_frame() == [(0, 0, 0)] * 8,
                3.0,
            )
            status = manager.get_status()
            assert status["wled_power"] is False
            assert status["wled"]["power_enabled"] is False
            assert status["connected"] is True

            # OpenRGB keeps running with its own non-black animation.
            time.sleep(0.3)
            assert len(fake.writes) > openrgb_baseline
            assert any(
                any(channel.r or channel.g or channel.b
                    for channel in colors)
                for _, colors in fake.writes[openrgb_baseline:]
            )

            assert manager.set_wled_power(True)["ok"] is True
            assert _wait_for(
                lambda: wled.latest_frame() is not None
                and any(c != (0, 0, 0) for c in wled.latest_frame()),
                3.0,
            )
            first = wled.latest_frame()
            time.sleep(0.3)
            assert wled.latest_frame() != first
        finally:
            if manager is not None:
                manager.stop()
            wled.stop()
            fake.stop()

    def test_wled_master_disable_stops_output_and_reenable_restores(self):
        fake = FakeOpenRGB([{
            "name": "HyperX Keyboard", "vendor": "HyperX",
            "colors": [RGBColor(0, 0, 0)] * 8, "type": 5,
        }])
        wled = FakeWLEDUDP(8)
        manager = None
        try:
            manager = self._make_manager(
                fake,
                WLEDConfig(
                    enabled=True, host="127.0.0.1", port=wled.port,
                    led_count=8, fps=20, timeout_ms=500,
                ),
            )
            manager.start()
            assert _wait_for(
                lambda: manager.connected and wled.packet_count() > 0
            )
            openrgb_baseline = len(fake.writes)
            packets_baseline = wled.packet_count()

            assert manager.set_wled_enabled(False)["ok"] is True
            time.sleep(0.6)
            assert wled.packet_count() == packets_baseline
            status = manager.get_status()
            assert status["wled_enabled"] is False
            assert status["wled"]["enabled"] is False
            assert status["connected"] is True
            assert len(fake.writes) > openrgb_baseline

            assert manager.set_wled_enabled(True)["ok"] is True
            assert _wait_for(
                lambda: wled.packet_count() > packets_baseline, 3.0
            )
            assert _wait_for(
                lambda: wled.latest_frame() is not None
                and any(c != (0, 0, 0) for c in wled.latest_frame()),
                3.0,
            )
            assert manager.get_status()["wled_enabled"] is True
        finally:
            if manager is not None:
                manager.stop()
            wled.stop()
            fake.stop()

    def test_wled_apply_config_updates_live_and_rejects_invalid(self):
        fake = FakeOpenRGB([{
            "name": "HyperX Keyboard", "vendor": "HyperX",
            "colors": [RGBColor(0, 0, 0)] * 8, "type": 5,
        }])
        wled = FakeWLEDUDP(12)
        manager = None
        try:
            manager = self._make_manager(
                fake,
                WLEDConfig(
                    enabled=True, host="127.0.0.1", port=wled.port,
                    led_count=8, fps=20, timeout_ms=500,
                ),
            )
            manager.start()
            assert _wait_for(
                lambda: manager.connected and wled.packet_count() > 0
            )

            result = manager.apply_wled_config(self._full_wled_payload(
                manager, led_count=12, fps=60,
                segments=[{"start": 0, "stop": 5},
                          {"start": 5, "stop": 12}],
            ))
            assert result["ok"] is True, result.get("error")
            assert _wait_for(
                lambda: (wled.latest_frame() is not None
                         and len(wled.latest_frame()) == 12),
                3.0,
            )
            status = manager.get_status()["wled"]
            assert status["led_count"] == 12
            assert status["configured_fps"] == 60
            assert status["segments"] == [
                {"start": 0, "stop": 5},
                {"start": 5, "stop": 12},
            ]

            # Invalid geometry must be rejected without replacing the
            # working live configuration.
            invalid = self._full_wled_payload(
                manager, led_count=0, segments=[],
            )
            rejected = manager.apply_wled_config(invalid)
            assert rejected["ok"] is False
            assert "error" in rejected
            status = manager.get_status()["wled"]
            assert status["led_count"] == 12
            assert status["configured_fps"] == 60

            # A valid FPS-only change applies live without a restart.
            assert manager.apply_wled_config(self._full_wled_payload(
                manager, fps=30,
            ))["ok"] is True
            assert _wait_for(
                lambda: manager.get_status()["wled"]["configured_fps"] == 30,
                2.0,
            )
        finally:
            if manager is not None:
                manager.stop()
            wled.stop()
            fake.stop()

    def test_wled_apply_accepts_settings_wled_prefixed_keys(self):
        fake = FakeOpenRGB([{
            "name": "HyperX Keyboard", "vendor": "HyperX",
            "colors": [RGBColor(0, 0, 0)] * 8, "type": 5,
        }])
        wled = FakeWLEDUDP(12)
        manager = None
        try:
            manager = self._make_manager(
                fake,
                WLEDConfig(
                    enabled=True, host="127.0.0.1", port=wled.port,
                    led_count=8, fps=20, timeout_ms=500,
                ),
            )
            manager.start()
            assert _wait_for(
                lambda: manager.connected and wled.packet_count() > 0
            )
            # Exactly the mapping produced by the settings page.
            payload = {
                "wled_enabled": True,
                "wled_power_enabled": True,
                "wled_host": "127.0.0.1",
                "wled_port": wled.port,
                "wled_led_count": 12,
                "wled_segments": [
                    {"start": 0, "stop": 5},
                    {"start": 5, "stop": 12},
                ],
                "wled_fps": 60,
                "wled_timeout_ms": 500,
                "wled_connect_on_start": True,
                "wled_auto_reconnect": True,
            }
            result = manager.apply_wled_config(payload)
            assert result["ok"] is True, result.get("error")
            assert _wait_for(
                lambda: (wled.latest_frame() is not None
                         and len(wled.latest_frame()) == 12),
                3.0,
            )
            status = manager.get_status()["wled"]
            assert status["led_count"] == 12
            assert status["configured_fps"] == 60
            assert status["segments"] == [
                {"start": 0, "stop": 5},
                {"start": 5, "stop": 12},
            ]
        finally:
            if manager is not None:
                manager.stop()
            wled.stop()
            fake.stop()

    def test_wled_test_pattern_sends_and_then_resumes(self):
        fake = FakeOpenRGB([{
            "name": "HyperX Keyboard", "vendor": "HyperX",
            "colors": [RGBColor(0, 0, 0)] * 8, "type": 5,
        }])
        wled = FakeWLEDUDP(8)
        manager = None
        try:
            manager = self._make_manager(
                fake,
                WLEDConfig(
                    enabled=True, host="127.0.0.1", port=wled.port,
                    led_count=8, fps=20, timeout_ms=500,
                ),
            )
            manager.start()
            assert _wait_for(
                lambda: manager.connected and wled.packet_count() > 0
            )
            assert manager.test_wled()["ok"] is True
            assert _wait_for(
                lambda: manager.get_status()["wled"]["test_active"] is True,
                2.0,
            )
            # The status flag flips before the packet is on the wire; wait
            # for the diagnostic pattern itself, not just the flag.
            assert _wait_for(
                lambda: (wled.latest_frame() is not None
                         and (255, 255, 255) in wled.latest_frame()
                         and (0, 180, 255) in wled.latest_frame()),
                3.0,
            )

            time.sleep(2.2)
            assert _wait_for(
                lambda: manager.get_status()["wled"]["test_active"] is False,
                2.0,
            )
            assert _wait_for(
                lambda: (wled.latest_frame() is not None
                         and (255, 255, 255) not in wled.latest_frame()),
                3.0,
            )
            first = wled.latest_frame()
            time.sleep(0.3)
            assert wled.latest_frame() != first
        finally:
            if manager is not None:
                manager.stop()
            wled.stop()
            fake.stop()

    def test_wled_startup_with_power_off_sends_black(self):
        fake = FakeOpenRGB([{
            "name": "HyperX Keyboard", "vendor": "HyperX",
            "colors": [RGBColor(0, 0, 0)] * 8, "type": 5,
        }])
        wled = FakeWLEDUDP(8)
        manager = None
        try:
            manager = self._make_manager(
                fake,
                WLEDConfig(
                    enabled=True, host="127.0.0.1", port=wled.port,
                    led_count=8, fps=20, timeout_ms=500,
                    power_enabled=False,
                ),
            )
            manager.start()
            assert _wait_for(
                lambda: wled.packet_count() > 0, 3.0
            )
            assert _wait_for(
                lambda: wled.latest_frame() == [(0, 0, 0)] * 8, 3.0
            )
            status = manager.get_status()
            assert status["wled_enabled"] is True
            assert status["wled_power"] is False
            # OpenRGB is independent and still animates.
            assert _wait_for(lambda: len(fake.writes) > 0, 3.0)
        finally:
            if manager is not None:
                manager.stop()
            wled.stop()
            fake.stop()


    def test_wled_reconnect_forces_resend(self):
        fake = FakeOpenRGB([{
            "name": "HyperX Keyboard", "vendor": "HyperX",
            "colors": [RGBColor(0, 0, 0)] * 8, "type": 5,
        }])
        wled = FakeWLEDUDP(8)
        manager = None
        try:
            manager = self._make_manager(
                fake,
                WLEDConfig(
                    enabled=True, host="127.0.0.1", port=wled.port,
                    led_count=8, fps=20, timeout_ms=500,
                ),
            )
            manager.start()
            assert _wait_for(
                lambda: manager.connected and wled.packet_count() > 0
            )
            baseline = wled.packet_count()
            assert manager.reconnect_wled()["ok"] is True
            assert _wait_for(lambda: wled.packet_count() > baseline, 3.0)
            assert manager.get_status()["wled"]["connected"] is True
        finally:
            if manager is not None:
                manager.stop()
            wled.stop()
            fake.stop()


class TestDaemonWLEDIPC:
    class _FakeManager:
        def __init__(self):
            self.calls = []

        def set_wled_enabled(self, enabled):
            self.calls.append(("enable", enabled))
            return {"ok": True, "status": {"wled": {}}}

        def set_wled_power(self, power_on):
            self.calls.append(("power", power_on))
            return {"ok": True, "status": {"wled": {}}}

        def test_wled(self):
            self.calls.append(("test", True))
            return {"ok": True, "status": {"wled": {}}}

        def reconnect_wled(self):
            self.calls.append(("reconnect", True))
            return {"ok": True, "status": {"wled": {}}}

        def apply_wled_config(self, values):
            self.calls.append(("apply", values))
            return {"ok": True, "status": {"wled": {}}}

        def get_status(self):
            return {
                "wled_enabled": True,
                "wled_power": True,
                "wled": {"enabled": True, "connected": True},
            }

    def test_wled_ipc_commands_call_manager_and_write_status(
        self, monkeypatch, tmp_path, capsys
    ):
        import jarvis.daemon as daemon

        fake = self._FakeManager()
        monkeypatch.setattr(daemon, "_global_rgb_manager", fake)
        monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path))

        assert daemon.handle_rgb_wled_stdin_line("__RGB_WLED_ENABLE__:1") is True
        assert fake.calls[-1] == ("enable", True)
        assert daemon.handle_rgb_wled_stdin_line("__RGB_WLED_POWER__:0") is True
        assert fake.calls[-1] == ("power", False)
        assert daemon.handle_rgb_wled_stdin_line("__RGB_WLED_TEST__") is True
        assert fake.calls[-1] == ("test", True)
        assert daemon.handle_rgb_wled_stdin_line(
            "__RGB_WLED_RECONNECT__"
        ) is True
        assert fake.calls[-1] == ("reconnect", True)
        assert daemon.handle_rgb_wled_stdin_line(
            "__RGB_WLED_APPLY__:" + json.dumps({
                "wled_enabled": True,
                "wled_host": "127.0.0.1",
                "wled_port": 4048,
                "wled_led_count": 8,
                "wled_segments": [],
                "wled_fps": 60,
            })
        ) is True
        assert fake.calls[-1][0] == "apply"
        assert fake.calls[-1][1]["wled_host"] == "127.0.0.1"
        status_file = tmp_path / "jarvis" / "rgb_status.json"
        assert status_file.exists(), "live WLED control should write status"
        status = json.loads(status_file.read_text(encoding="utf-8"))
        assert status["wled_enabled"] is True
        assert status["wled_power"] is True
        assert capsys.readouterr().out.count(
            daemon.RGB_WLED_STATUS_PREFIX
        ) == 5

    def test_wled_ipc_reports_missing_manager(self, monkeypatch, capsys):
        import jarvis.daemon as daemon

        monkeypatch.setattr(daemon, "_global_rgb_manager", None)
        assert daemon.handle_rgb_wled_stdin_line("__RGB_WLED_TEST__") is True
        output = capsys.readouterr().out
        assert daemon.RGB_WLED_STATUS_PREFIX in output
        assert "disabled" in output.lower()

    def test_unknown_wled_line_is_ignored(self):
        import jarvis.daemon as daemon

        assert daemon.handle_rgb_wled_stdin_line("__RGB_WLED_NOPE__:1") is False


class TestWLEDConfigDefaults:
    def test_default_wled_is_disabled_on_port_4048_at_20fps(self):
        from jarvis.config import get_default_config

        cfg = get_default_config()
        assert cfg["wled_enabled"] is False
        assert cfg["wled_port"] == 4048
        assert cfg["wled_fps"] == 20.0
        assert cfg["wled_led_count"] == 0
        assert cfg["wled_segments"] == []


class TestDaemonRealSDKIntegration:
    def test_daemon_initializes_real_sdk_client_and_writes(self, monkeypatch):
        """The daemon must use the binary SDK client and reach a fake server."""
        import jarvis.daemon as daemon_module
        from jarvis.config import get_default_config

        fake = FakeOpenRGB([{
            "name": "HyperX Alloy Elite RGB",
            "vendor": "HyperX",
            "colors": [RGBColor(0, 0, 0)] * 4,
            "type": 5,
        }])
        cfg = get_default_config()
        cfg.update({
            "rgb_enabled": True,
            "rgb_host": "127.0.0.1",
            "rgb_port": fake.port,
            "rgb_devices": ["HyperX"],
            "rgb_brightness": 100,
            "rgb_animation_speed": 1.0,
            "rgb_audio_reaction": True,
            "rgb_base_color": "#ffa500",
            "tts_enabled": False,
            "use_stdin": True,
            "db_path": "/tmp/test_rgb_daemon.db",
            "dialogue_memory_timeout": 300.0,
            "background_tasks_enabled": False,
            "mcps": {},
        })

        class FakeSTTManager:
            _instance = None

            def __init__(self, cfg=None):
                self.cfg = cfg

            @classmethod
            def instance(cls, cfg=None):
                if cls._instance is None:
                    cls._instance = cls(cfg)
                return cls._instance

        tts = MagicMock(enabled=False)
        tts.get_audio_level.return_value = 0.0

        patches = [
            (daemon_module, "load_settings", {"return_value": MagicMock(**cfg)}),
            (daemon_module, "Database", {"return_value": MagicMock()}),
            (daemon_module, "create_tts_engine", {"return_value": tts}),
            (daemon_module, "STTManager", {"new": FakeSTTManager}),
            (daemon_module, "VoiceListener", {"return_value": MagicMock()}),
            (daemon_module, "_install_signal_handlers", {"return_value": MagicMock()}),
        ]
        import contextlib
        with contextlib.ExitStack() as stack:
            for target, name, kwargs in patches:
                stack.enter_context(patch.object(target, name, **kwargs))
            thread = threading.Thread(
                target=daemon_module._run_daemon, kwargs={"smoke_test": False},
                daemon=True,
            )
            thread.start()
            try:
                assert _wait_for(
                    lambda: daemon_module._global_rgb_manager is not None
                    and daemon_module._global_rgb_manager.connected
                    and len(daemon_module._global_rgb_manager.selected_device_names) == 1,
                    timeout=6.0,
                )
                manager = daemon_module._global_rgb_manager
                assert manager.get_status()["protocol_version"] == 3
                assert _wait_for(lambda: len(fake.writes) > 0, timeout=5.0)
                assert any(
                    any(color.r + color.g + color.b > 0 for color in colors)
                    for _dev, colors in fake.writes
                )
            finally:
                daemon_module.request_stop()
                thread.join(timeout=5.0)
                fake.stop()

    def _launch(self, cfg, fake):
        import contextlib

        import jarvis.daemon as daemon_module

        tts = MagicMock(enabled=False)
        tts.get_audio_level.return_value = 0.0

        class FakeSTTManager:
            _instance = None

            def __init__(self, cfg=None):
                self.cfg = cfg

            @classmethod
            def instance(cls, cfg=None):
                if cls._instance is None:
                    cls._instance = cls(cfg)
                return cls._instance

        patches = [
            (daemon_module, "load_settings",
             {"return_value": MagicMock(**cfg)}),
            (daemon_module, "Database", {"return_value": MagicMock()}),
            (daemon_module, "create_tts_engine", {"return_value": tts}),
            (daemon_module, "STTManager", {"new": FakeSTTManager}),
            (daemon_module, "VoiceListener", {"return_value": MagicMock()}),
            (daemon_module, "_install_signal_handlers",
             {"return_value": MagicMock()}),
        ]
        stack = contextlib.ExitStack()
        for target, name, kwargs in patches:
            stack.enter_context(patch.object(target, name, **kwargs))
        thread = threading.Thread(
            target=daemon_module._run_daemon,
            kwargs={"smoke_test": False},
            daemon=True,
        )
        thread.start()
        return stack, thread

    def _base_cfg(self, fake, **overrides):
        from jarvis.config import get_default_config

        cfg = get_default_config()
        cfg.update({
            "rgb_enabled": True,
            "rgb_host": "127.0.0.1",
            "rgb_port": fake.port,
            "rgb_devices": ["HyperX"],
            "rgb_brightness": 100,
            "rgb_animation_speed": 1.0,
            "rgb_audio_reaction": True,
            "rgb_base_color": "#ffa500",
            "tts_enabled": False,
            "use_stdin": True,
            "db_path": "/tmp/test_rgb_daemon_wled.db",
            "dialogue_memory_timeout": 300.0,
            "background_tasks_enabled": False,
            "mcps": {},
        })
        cfg.update(overrides)
        return cfg

    def test_daemon_wled_ddp_runs_with_openrgb(self):
        """WLED DDP is a second output of the same manager, not a new engine."""
        import jarvis.daemon as daemon_module

        fake = FakeOpenRGB([{
            "name": "HyperX Alloy Elite RGB",
            "vendor": "HyperX",
            "colors": [RGBColor(0, 0, 0)] * 8,
            "type": 5,
        }])
        wled = FakeWLEDUDP(8)
        stack, thread = None, None
        try:
            cfg = self._base_cfg(
                fake,
                wled_enabled=True,
                wled_host="127.0.0.1",
                wled_port=wled.port,
                wled_led_count=8,
                wled_segments=[],
                wled_fps=20,
                wled_timeout_ms=500,
            )
            stack, thread = self._launch(cfg, fake)
            assert _wait_for(
                lambda: (daemon_module._global_rgb_manager is not None
                         and daemon_module._global_rgb_manager.connected
                         and len(
                             daemon_module._global_rgb_manager
                             .selected_device_names) == 1),
                timeout=6.0,
            )
            manager = daemon_module._global_rgb_manager
            assert _wait_for(lambda: wled.packet_count() > 0, timeout=5.0)
            status = manager.get_status()
            assert status["wled"]["connected"] is True
            assert status["wled"]["frames_sent"] > 0
            assert status["wled"]["fps"] == 20

            manager.set_state(JarvisRGBState.ERROR)
            # WLED uses its controlled red warning profile; OpenRGB stays
            # on the solid-red shared profile.
            assert _wait_for(
                lambda: (wled.latest_frame() is not None
                         and sum(c[0] for c in wled.latest_frame())
                         / len(wled.latest_frame()) > 100
                         and max(c[1] for c in wled.latest_frame()) < 100
                         and max(c[2] for c in wled.latest_frame()) < 100),
                3.0,
            )
            assert _wait_for(
                lambda: fake.writes and all(
                    c == RGBColor(255, 0, 0) for c in fake.writes[-1][1]
                ),
                3.0,
            )
        finally:
            if stack is not None:
                daemon_module.request_stop()
                thread.join(timeout=5.0)
                stack.close()
            wled.stop()
            fake.stop()

    def test_daemon_wled_geometry_error_keeps_openrgb_running(self):
        """Invalid WLED geometry disables only WLED, not OpenRGB."""
        import jarvis.daemon as daemon_module

        fake = FakeOpenRGB([{
            "name": "HyperX Alloy Elite RGB",
            "vendor": "HyperX",
            "colors": [RGBColor(0, 0, 0)] * 8,
            "type": 5,
        }])
        wled = FakeWLEDUDP(8)
        stack, thread = None, None
        try:
            cfg = self._base_cfg(
                fake,
                wled_enabled=True,
                wled_host="127.0.0.1",
                wled_port=wled.port,
                wled_led_count=8,
                # Gap: segments 0-3 and 4-8 would be valid; this leaves a
                # gap and must not block OpenRGB.
                wled_segments=[{"start": 0, "stop": 3}],
                wled_fps=20,
            )
            stack, thread = self._launch(cfg, fake)
            assert _wait_for(
                lambda: (daemon_module._global_rgb_manager is not None
                         and daemon_module._global_rgb_manager.connected
                         and len(fake.writes) > 0),
                timeout=6.0,
            )
            manager = daemon_module._global_rgb_manager
            assert manager.connected is True
            status = manager.get_status()
            assert status["wled_error"] is not None
            assert status["wled"]["enabled"] is False
            assert wled.packet_count() == 0
        finally:
            if stack is not None:
                daemon_module.request_stop()
                thread.join(timeout=5.0)
                stack.close()
            wled.stop()
            fake.stop()