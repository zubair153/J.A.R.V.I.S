# RGB: synchronized OpenRGB + WLED

Jarvis has one RGB engine: `RGBStateManager` computes frames from the current
state, a monotonic animation phase, and the smoothed TTS audio RMS. OpenRGB
and WLED are two **outputs** of that same state/phase/audio timebase. There is
no second animation engine and no separate WLED state machine. The two outputs
use two effect profiles: OpenRGB keeps the original shared `_colors_for_count`
renderer, while WLED uses a dedicated `WLEDEffectRenderer` with profiles tuned
for a long strip. Both consume the same state, phase, audio RMS, base color and
brightness.

## Architecture

- The daemon loop advances the phase once per tick at up to 60 FPS and reads
  the audio level produced by the existing TTS audio visualizer. OpenRGB
  writes remain on their existing ~30 FPS cadence; WLED can use the full 60 FPS
  loop and its own configured driver cadence. Both outputs use the same state,
  phase, audio envelope, base color, and brightness.
- `_colors_for_count(count, state)` remains the OpenRGB profile. WLED uses
  `WLEDEffectRenderer.render(...)` with the WLED-only profiles. Both are
  normalized over their own LED count, so a 3-LED keyboard and a 180-LED strip
  show the corresponding animation at their own resolution without inventing
  coordinates.
- WLED profiles: THINKING is a white/cyan energy zone with comets, decaying
  trails, independent sparks and incommensurate surges so long thinking is not
  a simple loop. IDLE is a dark but visible blue/cyan base with slow breathing
  and an occasional slow pulse. LISTENING is a clear red pulse driven by the
  mic level when available. SPEAKING is an audio-reactive ribbon with a smooth
  attack/release envelope from the TTS RMS. ERROR is a controlled, slow red
  warning scan (not an uncontrolled strobe and not the old solid-red frame).
  Priority is unchanged: ERROR > SPEAKING > THINKING > LISTENING > IDLE.
- State changes cross-fade over 0.35-1.0 s depending on state. Normal state
  changes do not produce black frames or hard resets. The explicit strip-power
  off/on paths intentionally fade from/to black.
- WLED receives a frame provider, not a callback that runs animation code.
  The driver calls the provider only when a frame is due or forced, so WLED
  colors are not recomputed every loop tick when WLED runs below 60 FPS.

## WLED transport

- UDP DDP on WLED's DDP port (default 4048). No HTTP request per frame and no
  Home Assistant continuous transport. Home Assistant may still be used for
  other integrations; it is not in the frame path.
- DDP packet: 10-byte header (`0x41` = DDP v1 + PUSH, sequence 1–15,
  type `0x0B` RGB24, destination `1` display, big-endian channel offset and
  length), followed by RGB bytes in LED order. Frames are chunked at
  480 LEDs/packet; only the last packet carries PUSH.
- WLED's DDP output is a full-strip display protocol. The configured segments
  must tile `[0, wled_led_count)` exactly; one full frame is sent. DDP
  overrides WLED's per-segment effects/modes while Jarvis output is active;
  the segment table defines the LED geometry/coverage, not separate
  animations. Gaps/overlaps are rejected and disable WLED only. Do not invent
  segment bounds or LED coordinates.
- If an installation has multiple independent WLED strips that are not one
  contiguous strip, use one WLED instance/config per strip, or configure one
  segment covering the intended strip. A single WLED device with segments is
  expected to be contiguous.

## Configuration

Add to the Jarvis config (or `config.example.json`):

```json
{
  "rgb_enabled": true,
  "rgb_host": "127.0.0.1",
  "rgb_port": 6742,
  "rgb_devices": ["HyperX", "ROCCAT"],
  "rgb_brightness": 80,
  "rgb_animation_speed": 1.0,
  "rgb_audio_reaction": true,

  "wled_enabled": false,
  "wled_host": "192.168.1.50",
  "wled_port": 4048,
  "wled_led_count": 60,
  "wled_segments": [],
  "wled_fps": 20.0,
  "wled_timeout_ms": 500,
  "wled_connect_on_start": true,
  "wled_auto_reconnect": true,
  "wled_power_enabled": true
}
```

- `wled_segments`: optional list of `{"start": 0, "stop": 60}` using
  half-open intervals `[start, stop)`. Empty means one segment covering the
  whole strip. The ranges must tile the strip without gaps or overlaps.
- `wled_fps`: target WLED frame rate, default 20 (allowed 1–60). The daemon
  loop runs at up to 60 FPS so WLED can reach 60; OpenRGB writes stay at the
  existing ~30 FPS cadence. WLED sends only at its own cadence and adapts
  downward after send failures.
- `wled_power_enabled`: strip power switch. When false, Jarvis sends one black
  frame to the WLED strip only; OpenRGB/Jarvis keep running. When true, the
  current WLED animation resumes with a fade from black. This is separate from
  `wled_enabled`, which stops all WLED output entirely.
- `wled_timeout_ms`: diagnostic/expected cadence (default 500 ms). DDP has no
  acknowledgment, so the driver does not treat elapsed silence as a disconnect
  signal; identical frames are retransmitted on a heartbeat instead. A real UDP
  send failure is handled separately.
- `wled_auto_reconnect`: default true. When false, a send failure sets
  `needs_reconnect` and waits for a manual RGB reconnect; silence alone never
  does.
- `wled_connect_on_start`: send the first frame immediately; when false the
  first frame waits one WLED interval.
- No WLED IP is hardcoded. Leave `wled_enabled` false until the host/port and
  LED count are correct.

The desktop settings dialog has a dedicated **🌈 WLED LED STRIP** page with a
master enable checkbox, an independent strip-power checkbox, host, DDP port
(default 4048), LED count, FPS (1-60), half-open segment configuration
(`start-stop,start-stop`; empty means one full-strip segment), timeout,
connect-on-start and auto-reconnect controls. It also has **Test Connection**,
**Reconnect WLED**, a live connection/status line, and the normal Save/Reset
actions.

Enable/power toggles apply immediately without restarting Jarvis or OpenRGB.
Save writes the real `~/.config/jarvis/config.json` (preserving unmanaged keys)
and then applies the new WLED geometry/FPS/power state to the live driver; in
subprocess mode the daemon applies the same IPC command and writes the status
file. Invalid segment geometry blocks the save and is reported instead of
disabling WLED silently. The dialog starts from the existing config and
preserves unknown keys, so WLED settings survive restarts. The status file is
polled/updated after live controls; DDP has no ACK, so a successful test means
the frame was sent, not that WLED acknowledged it.

WLED can run with OpenRGB disabled (`rgb_enabled: false`,
`wled_enabled: true`): the daemon starts the shared manager in WLED-only mode
and does not require/start the OpenRGB server. OpenRGB behavior is unchanged
when it is enabled. If OpenRGB is enabled but its server is unavailable and
WLED is enabled, the daemon also falls back to WLED-only rather than dropping
both.

## Failure handling, recovery, performance

- UDP errors are isolated: a WLED send failure reduces the WLED cadence
  controllably (configured → 1/2 → 1/4 … down to the 5 FPS floor by default), logs rate-limited, and keeps the
  daemon/OpenRGB loop running. The next frame is always the full current
  Jarvis frame.
- DDP has no acknowledgment. A successful `sendto()` only proves the packet
  left the local machine; it is not proof that the ESP8266 received or
  displayed it. Status exposes `driver_started`, `udp_sent`/`last_send_ok`,
  `last_sent_age_s`, `last_error`, `send_errors`, `frames_sent`,
  `packets_sent`, `deduped` and `resyncs`, and explicitly reports
  `wled_received: null` with `ack_available: false` because no backchannel
  exists. `connected` means the driver is enabled/running and the last local
  send succeeded (or is recovering), not that WLED received the frame.
- Identical frames are skipped inside a heartbeat window (at least 0.5 s or
  the configured interval) and retransmitted afterwards, so a static animation
  cannot look like a silent link. There is no timeout-based resync loop.
  Manual **Reconnect WLED**, config/apply, power-on and test-pattern expiry
  force a resend even if the bytes match. With `wled_auto_reconnect: false`,
  a send failure sets `needs_reconnect` and waits for a manual reconnect.
- Master disable stops all WLED packets. Strip-power-off sends one black frame
  to WLED only; Jarvis/OpenRGB are untouched. Strip-power-on fades from black
  and resumes the current animation. Invalid WLED geometry disables only WLED
  and leaves OpenRGB running (the status reports `wled_error`/the apply error).
- WLED failure does not affect OpenRGB. If OpenRGB is unreachable but WLED
  is enabled, WLED still runs from the same state/phase/audio; the manager
  no longer requires OpenRGB to tick. The daemon also supports WLED-only
  startup when `rgb_enabled` is false and `wled_enabled` is true.
- No extra background thread is added for WLED: send/resync happens in the
  existing RGB loop (now at up to 60 FPS, with OpenRGB writes at ~30 FPS).
  UDP is non-blocking; a full send buffer is treated as a normal send failure,
  not a hang. There is no HTTP polling loop and no per-frame Web Server load.
- Expected load: up to 60 FPS × up to 1450-byte DDP packets for a full
  480-LED frame (~86 KB/s at 60 FPS; ~29 KB/s at 20 FPS), much less for
  smaller strips; identical frames are suppressed. OpenRGB remains at its
  existing ~30 FPS local cadence.

## Tests and live verification

Run:

```bash
.venv/bin/python -m pytest tests/test_wled_driver.py tests/test_wled_effects.py tests/test_rgb_integration.py tests/test_daemon_rgb_startup.py tests/test_settings_window.py -q
```

Coverage includes DDP layout/chunking, segment validation, frame mapping,
dedup, FPS/adaptive reduction, power-off black/power-on resume, live config
apply/invalid-geometry rejection, reconnect/resync, the test pattern, OpenRGB
independence, WLED-only profiles and cross-fades (no black frames on state
changes), audio reactivity/smoothing, daemon WLED startup, WLED-only startup
when OpenRGB is disabled, daemon IPC commands/status writes, and WLED settings
UI save/restore/preservation/live controls.

This environment has no OpenRGB server or WLED/ESP8266 device, so the live
hardware test could not be performed here. The tests use a fake OpenRGB TCP
server and a local UDP DDP receiver; effect/transitions tests are deterministic
mock tests. On the host:

1. Open **Settings → 🌈 WLED LED STRIP**, set enable, strip power, host, port
   (4048), LED count, FPS and contiguous segments (or empty for one full strip),
   then Save. The page applies live and shows the status line.
2. Use **Test Connection** to send the diagnostic pattern and **Reconnect WLED**
   after a network change. Enable/power toggles apply immediately; power-off
   darkens only the WLED strip.
3. Check the status line for connected/disconnected, FPS, sent/deduped
   counters, and `last_error`. Connection loss retries automatically when
   auto-reconnect is enabled; otherwise use Reconnect WLED.
4. Exercise LISTENING (PTT), THINKING, SPEAKING (TTS), IDLE and ERROR; verify
   the strip looks lively and non-strobing, including long THINKING sessions,
   and that state changes do not flash black. Verify OpenRGB/HyperX/ROCCAT
   behavior is unchanged.
5. If the strip does not change, verify WLED is listening on UDP 4048 and that
   the configured LED count/segments match the hardware. DDP must be enabled in
   the WLED build; an unsupported build fails only WLED and is reported in
   status. Test with WLED Wi-Fi disabled and restored to confirm automatic
   resync without a Jarvis restart.
