"""Unit tests for the WLED DDP driver and frame mapping.

The tests use a local UDP receiver and a fake clock; no WLED hardware or
network access is required.  DDP frames are decoded back to per-LED RGB so
tests verify the actual payload, not just packet counts.
"""
from __future__ import annotations

import socket
import threading

import pytest

from jarvis.rgb import RGBColor, WLEDConfig, WLEDDriver, WLEDSegment, encode_ddp_frame


class FakeWLEDUDP:
    def __init__(self) -> None:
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

    def latest_frame(self) -> list[tuple[int, int, int]]:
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
        return [leds[index] for index in sorted(leds)]

    def packet_count(self) -> int:
        with self._lock:
            return len(self.packets)


class FakeClock:
    def __init__(self, start: float = 1000.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class FlakyFactory:
    def __init__(self) -> None:
        self.fail_next = False


def make_flaky_driver(config: WLEDConfig, clock: FakeClock,
                     factory: FlakyFactory) -> WLEDDriver:
    def socket_factory():
        real = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        return _LazyFlakySocket(real, factory)

    return WLEDDriver(
        config, clock=clock, socket_factory=socket_factory  # type: ignore[arg-type]
    )


class _LazyFlakySocket:
    def __init__(self, real: socket.socket, factory: FlakyFactory):
        self._real = real
        self._factory = factory
        self._address = None

    def connect(self, address):
        self._address = address
        return self._real.connect(address)

    def setblocking(self, flag):
        return self._real.setblocking(flag)

    def send(self, data):
        if self._factory.fail_next:
            self._factory.fail_next = False
            raise OSError("simulated WLED network failure")
        return self._real.send(data)

    def close(self):
        return self._real.close()


class TestDDPPacketBuilder:
    def test_header_and_payload_layout(self):
        packet = encode_ddp_frame(
            [RGBColor(1, 2, 3), RGBColor(4, 5, 6)],
            offset_leds=2,
            sequence=9,
        )
        assert packet[0] == 0x41  # DDP v1 + PUSH
        assert packet[1] == 9
        assert packet[2] == 0x0B  # RGB24
        assert packet[3] == 1  # DDP_ID_DISPLAY
        assert int.from_bytes(packet[4:8], "big") == 6  # 2 LEDs * 3 channels
        assert int.from_bytes(packet[8:10], "big") == 6
        assert packet[10:] == bytes((1, 2, 3, 4, 5, 6))

    def test_non_push_packet(self):
        packet = encode_ddp_frame([RGBColor(0, 0, 0)], push=False)
        assert packet[0] == 0x40
        assert len(packet) == 13

    def test_rejects_invalid_sequence_and_offset(self):
        with pytest.raises(ValueError):
            encode_ddp_frame([RGBColor(0, 0, 0)], sequence=0)
        with pytest.raises(ValueError):
            encode_ddp_frame([RGBColor(0, 0, 0)], offset_leds=-1)
        with pytest.raises(ValueError):
            encode_ddp_frame([])


def test_load_settings_parses_wled_configuration(tmp_path, monkeypatch):
    import json

    from jarvis.config import get_default_config, load_settings

    cfg = get_default_config()
    cfg.update({
        "wled_enabled": True,
        "wled_host": "192.168.1.50",
        "wled_port": 4048,
        "wled_led_count": 12,
        "wled_segments": [
            {"start": 0, "stop": 5},
            {"start": 5, "stop": 12},
        ],
        "wled_fps": 25,
        "wled_timeout_ms": 250,
    })
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(cfg), encoding="utf-8")
    monkeypatch.setenv("JARVIS_CONFIG_PATH", str(config_path))

    settings = load_settings()
    assert settings.wled_enabled is True
    assert settings.wled_host == "192.168.1.50"
    assert settings.wled_port == 4048
    assert settings.wled_led_count == 12
    assert settings.wled_segments == [
        {"start": 0, "stop": 5},
        {"start": 5, "stop": 12},
    ]
    assert settings.wled_fps == 25.0
    assert settings.wled_timeout_ms == 250


class TestWLEDConfig:
    def test_default_segment_covers_strip(self):
        config = WLEDConfig(enabled=True, host="127.0.0.1", led_count=10)
        assert config.segments == (WLEDSegment(0, 10),)

    def test_segments_must_tile_without_gaps_or_overlaps(self):
        with pytest.raises(ValueError, match="tile"):
            WLEDConfig(
                enabled=True,
                host="127.0.0.1",
                led_count=10,
                segments=(WLEDSegment(0, 4), WLEDSegment(6, 10)),
            )
        with pytest.raises(ValueError, match="tile"):
            WLEDConfig(
                enabled=True,
                host="127.0.0.1",
                led_count=10,
                segments=(WLEDSegment(0, 6), WLEDSegment(4, 10)),
            )

    def test_infer_led_count_from_last_segment(self):
        config = WLEDConfig(
            enabled=True,
            host="127.0.0.1",
            led_count=0,
            segments=(WLEDSegment(0, 5), WLEDSegment(5, 9)),
        )
        assert config.led_count == 9

    def test_requires_led_count_or_segments(self):
        with pytest.raises(ValueError, match="led_count"):
            WLEDConfig(enabled=True, host="127.0.0.1", led_count=0)

    def test_enabled_requires_host(self):
        with pytest.raises(ValueError, match="wled_host"):
            WLEDConfig(enabled=True, led_count=8)

    def test_from_mapping_parses_segments_and_options(self):
        config = WLEDConfig.from_mapping({
            "enabled": True,
            "host": "10.0.0.2",
            "port": 4048,
            "led_count": 6,
            "segments": [
                {"start": 0, "stop": 3},
                {"start": 3, "stop": 6},
            ],
            "fps": 25,
            "timeout_ms": 250,
            "connect_on_start": False,
            "auto_reconnect": False,
        })
        assert config.enabled is True
        assert config.host == "10.0.0.2"
        assert config.port == 4048
        assert config.led_count == 6
        assert config.segments == (WLEDSegment(0, 3), WLEDSegment(3, 6))
        assert config.fps == 25
        assert config.timeout_ms == 250
        assert config.connect_on_start is False
        assert config.auto_reconnect is False

    def test_invalid_geometry_raises_for_caller_isolation(self):
        with pytest.raises(ValueError):
            WLEDConfig.from_mapping({
                "enabled": True,
                "led_count": 6,
                "segments": [{"start": 0, "stop": 2}],
            })


class TestWLEDDriver:
    def _config(self, port: int, **overrides) -> WLEDConfig:
        values = {
            "enabled": True,
            "host": "127.0.0.1",
            "port": port,
            "led_count": 8,
            "fps": 20,
            "timeout_ms": 500,
        }
        values.update(overrides)
        return WLEDConfig(**values)

    def test_starts_and_sends_current_frame(self):
        receiver = FakeWLEDUDP()
        driver = None
        try:
            driver = WLEDDriver(self._config(receiver.port))
            driver.start()
            frame = [RGBColor(i * 20, 0, 0) for i in range(8)]
            assert driver.publish(lambda: frame, force=True) is True
            assert _wait_for_packets(receiver, 1)
            assert receiver.latest_frame() == [
                (i * 20, 0, 0) for i in range(8)
            ]
            status = driver.get_status()
            assert status["connected"] is True
            assert status["fps"] == 20
            assert status["led_count"] == 8
            assert status["segments"] == [{"start": 0, "stop": 8}]
        finally:
            if driver is not None:
                driver.stop()
            receiver.stop()

    def test_deduplicates_identical_frames_and_respects_fps(self):
        receiver = FakeWLEDUDP()
        clock = FakeClock()
        driver = None
        try:
            driver = WLEDDriver(
                self._config(receiver.port), clock=clock
            )
            driver.start()
            frame_a = [RGBColor(i, 0, 0) for i in range(8)]
            assert driver.publish(lambda: frame_a, force=True) is True
            assert _wait_for_packets(receiver, 1)

            # Before the 20 FPS interval: no send and no dedup count.
            clock.advance(0.04)
            assert driver.publish(lambda: frame_a) is False
            assert receiver.packet_count() == 1
            assert driver.get_status()["deduped"] == 0

            # Due but still identical: deduplicated, not retransmitted.
            clock.advance(0.06)
            assert driver.publish(lambda: frame_a) is False
            assert receiver.packet_count() == 1
            assert driver.get_status()["deduped"] == 1

            frame_b = [RGBColor(i, 10, 0) for i in range(8)]
            assert driver.publish(lambda: frame_b) is True
            assert _wait_for_packets(receiver, 2)
            assert receiver.latest_frame() == [
                (i, 10, 0) for i in range(8)
            ]
        finally:
            if driver is not None:
                driver.stop()
            receiver.stop()

    def test_adaptive_fps_reduces_after_send_failures(self):
        receiver = FakeWLEDUDP()
        clock = FakeClock()
        driver = None
        try:
            driver = WLEDDriver(
                self._config(receiver.port, fps=20, min_fps=5),
                clock=clock,
                socket_factory=_AlwaysFailingFactory(),
            )
            driver.start()
            frame = [RGBColor(1, 2, 3) for _ in range(8)]
            assert driver.publish(lambda: frame, force=True) is False
            assert driver.get_status()["fps"] == 10
            assert driver.get_status()["send_errors"] >= 1

            clock.advance(0.1)
            assert driver.publish(lambda: frame) is False
            assert driver.get_status()["fps"] == 5

            clock.advance(0.2)
            assert driver.publish(lambda: frame) is False
            assert driver.get_status()["fps"] == 5
            assert driver.get_status()["connected"] is False
        finally:
            if driver is not None:
                driver.stop()
            receiver.stop()

    def test_reconnect_resends_current_frame_after_failure(self):
        receiver = FakeWLEDUDP()
        clock = FakeClock()
        factory = FlakyFactory()
        driver = None
        try:
            driver = make_flaky_driver(
                self._config(receiver.port), clock, factory
            )
            driver.start()
            frame_a = [RGBColor(i, 0, 0) for i in range(8)]
            assert driver.publish(lambda: frame_a, force=True) is True
            assert _wait_for_packets(receiver, 1)

            factory.fail_next = True
            clock.advance(0.1)  # 20 FPS interval
            frame_b = [RGBColor(i, 20, 0) for i in range(8)]
            assert driver.publish(lambda: frame_b) is False
            assert driver.get_status()["fps"] < 20
            assert receiver.packet_count() == 1

            factory.fail_next = False
            clock.advance(0.2)  # reduced 10 FPS interval
            assert driver.publish(lambda: frame_b) is True
            assert _wait_for_packets(receiver, 2)
            assert receiver.latest_frame() == [
                (i, 20, 0) for i in range(8)
            ]

            # Reconnect forces the current frame even though bytes match.
            driver.reconnect()
            assert driver.publish(lambda: frame_b) is True
            assert _wait_for_packets(receiver, 3)
            assert driver.get_status()["connected"] is True
        finally:
            if driver is not None:
                driver.stop()
            receiver.stop()

    def test_connect_on_start_false_waits_for_first_interval(self):
        receiver = FakeWLEDUDP()
        clock = FakeClock()
        driver = None
        try:
            driver = WLEDDriver(
                self._config(receiver.port, connect_on_start=False),
                clock=clock,
            )
            driver.start()
            frame = [RGBColor(1, 2, 3) for _ in range(8)]
            assert driver.publish(lambda: frame) is False
            clock.advance(0.06)
            assert driver.publish(lambda: frame) is True
        finally:
            if driver is not None:
                driver.stop()
            receiver.stop()

    def test_static_frame_heartbeat_prevents_false_disconnect(self):
        receiver = FakeWLEDUDP()
        clock = FakeClock()
        driver = None
        try:
            driver = WLEDDriver(
                self._config(receiver.port, fps=20, timeout_ms=200),
                clock=clock,
            )
            driver.start()
            frame = [RGBColor(i, 0, 0) for i in range(8)]
            assert driver.publish(lambda: frame, force=True) is True
            assert _wait_for_packets(receiver, 1)

            # The old implementation treated more than the timeout without a
            # *new unique* frame as a disconnect and logged/resynced.  A
            # static frame must instead be retransmitted as a heartbeat while
            # staying connected.
            clock.advance(3.0)
            assert driver.publish(lambda: frame) is True
            assert _wait_for_packets(receiver, 2)
            status = driver.get_status()
            assert status["connected"] is True
            assert status["udp_sent"] is True
            assert status["last_send_ok"] is True
            assert status["last_error"] is None
            assert status["resyncs"] == 0
            assert status["wled_received"] is None
            assert status["ack_available"] is False

            # Another long idle period: still connected, still no resync.
            clock.advance(3.0)
            assert driver.publish(lambda: frame) is True
            assert _wait_for_packets(receiver, 3)
            status = driver.get_status()
            assert status["connected"] is True
            assert status["resyncs"] == 0
            assert status["frames_sent"] == 3
        finally:
            if driver is not None:
                driver.stop()
            receiver.stop()

    def test_duplicate_frames_are_deduped_until_heartbeat(self):
        receiver = FakeWLEDUDP()
        clock = FakeClock()
        driver = None
        try:
            driver = WLEDDriver(
                self._config(receiver.port, fps=20), clock=clock
            )
            driver.start()
            frame = [RGBColor(i, 0, 0) for i in range(8)]
            assert driver.publish(lambda: frame, force=True) is True
            assert _wait_for_packets(receiver, 1)

            # Inside the heartbeat window duplicates are skipped...
            clock.advance(0.1)
            assert driver.publish(lambda: frame) is False
            assert receiver.packet_count() == 1
            assert driver.get_status()["deduped"] == 1

            # ...and retransmitted once the heartbeat interval elapses.
            clock.advance(0.45)
            assert driver.publish(lambda: frame) is True
            assert _wait_for_packets(receiver, 2)
            assert driver.get_status()["connected"] is True
            assert driver.get_status()["deduped"] == 1
        finally:
            if driver is not None:
                driver.stop()
            receiver.stop()

    def test_status_separates_local_send_from_reception(self):
        receiver = FakeWLEDUDP()
        clock = FakeClock()
        factory = FlakyFactory()
        driver = None
        try:
            driver = make_flaky_driver(
                self._config(receiver.port, fps=20), clock, factory
            )
            driver.start()
            frame = [RGBColor(i, 0, 0) for i in range(8)]
            assert driver.publish(lambda: frame, force=True) is True
            assert _wait_for_packets(receiver, 1)

            status = driver.get_status()
            assert status["connected"] is True
            assert status["udp_sent"] is True
            assert status["last_send_ok"] is True
            assert status["send_errors"] == 0
            assert status["resyncs"] == 0
            # DDP has no acknowledgment: never report reception as fact.
            assert status["wled_received"] is None
            assert status["ack_available"] is False

            # A local UDP send failure is real; it must clear the local-send
            # flag and connected state until a frame actually succeeds again.
            factory.fail_next = True
            clock.advance(0.1)
            assert driver.publish(lambda: frame, force=True) is False
            status = driver.get_status()
            assert status["connected"] is False
            assert status["udp_sent"] is False
            assert status["last_send_ok"] is False
            assert status["send_errors"] == 1
            assert status["needs_reconnect"] is False  # auto-reconnect is on

            factory.fail_next = False
            clock.advance(0.2)
            assert driver.publish(lambda: frame, force=True) is True
            assert _wait_for_packets(receiver, 2)
            status = driver.get_status()
            assert status["connected"] is True
            assert status["udp_sent"] is True
            assert status["last_send_ok"] is True
            assert status["send_errors"] == 1
            assert status["resyncs"] == 0
        finally:
            if driver is not None:
                driver.stop()
            receiver.stop()

    def test_resync_only_on_explicit_reconnect(self):
        receiver = FakeWLEDUDP()
        clock = FakeClock()
        driver = None
        try:
            driver = WLEDDriver(
                self._config(receiver.port, fps=20), clock=clock
            )
            driver.start()
            frame = [RGBColor(i, 0, 0) for i in range(8)]
            assert driver.publish(lambda: frame, force=True) is True
            assert _wait_for_packets(receiver, 1)

            # Long idle with a static frame must not increment resyncs.
            clock.advance(5.0)
            assert driver.publish(lambda: frame) is True
            assert _wait_for_packets(receiver, 2)
            assert driver.get_status()["resyncs"] == 0

            driver.reconnect()
            status = driver.get_status()
            assert status["resyncs"] == 1
            assert status["connected"] is False
            assert status["udp_sent"] is False

            assert driver.publish(lambda: frame) is True
            assert _wait_for_packets(receiver, 3)
            status = driver.get_status()
            assert status["connected"] is True
            assert status["resyncs"] == 1
        finally:
            if driver is not None:
                driver.stop()
            receiver.stop()

    def test_frame_length_mismatch_is_rejected(self):
        receiver = FakeWLEDUDP()
        driver = None
        try:
            driver = WLEDDriver(self._config(receiver.port, led_count=8))
            driver.start()
            assert driver.publish(
                lambda: [RGBColor(1, 2, 3) for _ in range(7)], force=True
            ) is False
            assert receiver.packet_count() == 0
            assert "expects 8" in driver.get_status()["last_error"]
        finally:
            if driver is not None:
                driver.stop()
            receiver.stop()

    def test_auto_reconnect_false_requires_manual_reconnect(self):
        receiver = FakeWLEDUDP()
        clock = FakeClock()
        factory = FlakyFactory()
        driver = None
        try:
            driver = make_flaky_driver(
                self._config(receiver.port, auto_reconnect=False),
                clock,
                factory,
            )
            driver.start()
            frame_a = [RGBColor(i, 0, 0) for i in range(8)]
            assert driver.publish(lambda: frame_a, force=True) is True
            assert _wait_for_packets(receiver, 1)

            frame_b = [RGBColor(i, 20, 0) for i in range(8)]
            factory.fail_next = True
            clock.advance(0.1)
            assert driver.publish(lambda: frame_b) is False
            assert driver.get_status()["needs_reconnect"] is True
            assert driver.get_status()["auto_reconnect"] is False

            # No automatic retries while auto-reconnect is disabled.
            errors = driver.get_status()["send_errors"]
            clock.advance(1.0)
            assert driver.publish(lambda: frame_b) is False
            assert driver.get_status()["send_errors"] == errors
            assert receiver.packet_count() == 1

            factory.fail_next = False
            driver.reconnect()
            assert driver.publish(lambda: frame_b) is True
            assert _wait_for_packets(receiver, 2)
            assert driver.get_status()["connected"] is True
            assert driver.get_status()["needs_reconnect"] is False
        finally:
            if driver is not None:
                driver.stop()
            receiver.stop()

    def test_disabled_driver_sends_nothing(self):
        receiver = FakeWLEDUDP()
        driver = None
        try:
            driver = WLEDDriver(
                WLEDConfig(
                    enabled=False, host="127.0.0.1", port=receiver.port,
                    led_count=8,
                )
            )
            driver.start()
            assert driver.publish(
                lambda: [RGBColor(1, 2, 3) for _ in range(8)], force=True
            ) is False
            assert receiver.packet_count() == 0
        finally:
            if driver is not None:
                driver.stop()
            receiver.stop()

    def test_power_off_sends_black_and_power_on_resumes(self):
        receiver = FakeWLEDUDP()
        clock = FakeClock()
        driver = None
        try:
            driver = WLEDDriver(
                self._config(receiver.port), clock=clock
            )
            driver.start()
            colored = [RGBColor(i * 20, 0, 0) for i in range(8)]
            assert driver.publish(lambda: colored, force=True) is True
            assert _wait_for_packets(receiver, 1)

            assert driver.set_output_enabled(False) is True
            assert _wait_for_packets(receiver, 2)
            assert receiver.latest_frame() == [(0, 0, 0)] * 8
            assert driver.get_status()["power_enabled"] is False

            clock.advance(0.2)
            assert driver.publish(lambda: colored) is False
            assert receiver.packet_count() == 2

            assert driver.set_output_enabled(True) is True
            clock.advance(0.2)
            assert driver.publish(lambda: colored) is True
            assert _wait_for_packets(receiver, 3)
            assert receiver.latest_frame() == [
                (i * 20, 0, 0) for i in range(8)
            ]
            assert driver.get_status()["power_enabled"] is True
        finally:
            if driver is not None:
                driver.stop()
            receiver.stop()

    def test_apply_config_updates_geometry_fps_and_resyncs(self):
        receiver = FakeWLEDUDP()
        clock = FakeClock()
        driver = None
        try:
            driver = WLEDDriver(
                self._config(receiver.port, led_count=8, fps=20),
                clock=clock,
            )
            driver.start()
            assert driver.publish(
                lambda: [RGBColor(i, 0, 0) for i in range(8)],
                force=True,
            ) is True
            assert _wait_for_packets(receiver, 1)

            driver.apply_config(self._config(
                receiver.port, led_count=12, fps=60,
                segments=({"start": 0, "stop": 5},
                          {"start": 5, "stop": 12}),
            ))
            status = driver.get_status()
            assert status["configured_fps"] == 60
            assert status["fps"] == 60
            assert status["led_count"] == 12
            assert status["segments"] == [
                {"start": 0, "stop": 5},
                {"start": 5, "stop": 12},
            ]
            # The geometry change forces a full-frame resync even if the
            # provider would otherwise produce identical bytes.
            assert driver.publish(
                lambda: [RGBColor(i % 256, (i * 3) % 256, 0)
                         for i in range(12)],
                force=False,
            ) is True
            assert _wait_for_packets(receiver, 2)
            assert len(receiver.latest_frame()) == 12

            # A disabled config stops all output without touching the socket
            # state used by a later re-enable.
            driver.apply_config(self._config(
                receiver.port, led_count=12, fps=60, enabled=False,
            ))
            clock.advance(0.2)
            assert driver.publish(
                lambda: [RGBColor(1, 2, 3) for _ in range(12)],
                force=True,
            ) is False
            assert receiver.packet_count() == 2
        finally:
            if driver is not None:
                driver.stop()
            receiver.stop()

    def test_chunks_frames_above_480_leds(self):
        receiver = FakeWLEDUDP()
        driver = None
        try:
            driver = WLEDDriver(
                self._config(receiver.port, led_count=500, fps=20)
            )
            driver.start()
            frame = [RGBColor(i % 256, (i * 7) % 256, (i * 13) % 256)
                     for i in range(500)]
            assert driver.publish(lambda: frame, force=True) is True
            assert _wait_for_packets(receiver, 2), (
                "expected two DDP packets for 500 LEDs"
            )
            assert receiver.latest_frame() == [
                tuple(color.to_list()) for color in frame
            ]
            assert driver.get_status()["packets_sent"] == 2
        finally:
            if driver is not None:
                driver.stop()
            receiver.stop()


class _AlwaysFailingFactory:
    def __call__(self):
        raise OSError("WLED unreachable (test)")


def _wait_for_packets(receiver: FakeWLEDUDP, count: int,
                      timeout: float = 2.0) -> bool:
    import time

    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if receiver.packet_count() >= count:
            return True
        time.sleep(0.01)
    return receiver.packet_count() >= count
