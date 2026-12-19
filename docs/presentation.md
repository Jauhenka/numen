# Player display

[Watch the 12-second demo](oracle-demo.mp4) · [Still frame](oracle.png)

## Run locally

From an editable checkout with the locked environment, start a public session. The `test` extra includes `presentation`. For just the display use `uv sync --locked --extra presentation`. Include `--extra audio --extra vision` when retaining those local adapters. No Node installation, remote fonts, CDN, model server or hardware capture is required to run the mock.

```sh
source .venv/bin/activate
numen run --character characters/oracle --present head --open-screen
numen run --character characters/radio_operator --present terminal --open-screen
```

Run one at a time. Enter lines in the terminal after the display loads. Type `/quit` to shut down. Without `--open-screen`, open the entire printed URL, including the fragment. The token grants live viewing for this run. Keep it local and avoid sharing it. Use `--port 0` to choose a free port. Reload after a connection loss to rejoin if automatic retries fail. Use the new URL after a restart.

Add `--present head --open-screen` to the [local inference](../README.md#stream-a-local-model) or [voice](../README.md#speak-with-a-character) command. Typed output gets captions and expressions. Only speech playback drives the live mouth. With consent, `--camera on` adds anonymous gaze tracking. For a controlled area with separate opt-in, [automatic recognition](vision.md#automatic-recognition-on-arrival) can add a public name to the greeting. Verified player and faction sessions cannot use the public screen. This applies to all runtime handles sharing the live session and character. No device is opened by the browser.

| Player key | Action |
| --- | --- |
| F or double-click | Enter fullscreen. F or Escape leaves fullscreen. |
| 1 / 2 / 3 | Switch between the lightweight mask, Oracle sculpture and text. |
| C | Toggle captions. |
| D | Toggle local diagnostics with expression, status, frame rate, gaze and mouth. Off by default. |

Insert a query **before** the URL fragment to customize the screen. For example, `http://127.0.0.1:8047/?height=720&captions=0#TOKEN` caps the drawing buffer at 720 pixels tall. The default height limit is 1080, adjustable from 240 to 2160, with a width limit of 2560. CSS fills the window. Use `?debug=1` for diagnostics. The 3D view needs WebGL 2 and falls back to the simple mask if startup fails. A client that loses graphics resources during play may need a reload.

## Replay and verify

With the server running, open [the silent visual loop](http://127.0.0.1:8047/?demo=1) on the default port. This mode ignores live events and needs no token. Watch the mask look left, look up to the right, blink, speak, listen, and look down. Add `&time=1.7` for an exact pose. In that mode `window.seekDemo(seconds)` sets a deterministic frame. The [recording](oracle-demo.mp4) uses 360 WebKit frames at 1000 × 820. A locally synthesized Russian line from Piper Dmitri starts at 4.25 s. Each frame uses the corresponding 1/30 s mono PCM window for the mouth override. The video is scripted. Its encoding rate does not measure live performance.

```sh
pytest -q tests/integration/test_presentation_contract.py
# Optional, provision WebKit once in an environment with the test extra
uv pip install playwright==1.66.1
python -m playwright install webkit
NUMEN_TEST_BROWSER=1 pytest -q tests/hardware/test_browser.py
```

Browser checks bind ephemeral loopback ports. They exercise both packs, reload, timed PCM callbacks, interruption, view switching and scripted poses. To measure render cadence, instrument WebGL2RenderingContext.clear for the sculpture canvas with performance.now() before page load, warm up for two seconds in the live demo loop and collect timestamps for twelve seconds. Divide the interval count by elapsed seconds. These CPU-side timestamps do not measure scanout or GPU completion.

## Ownership and wire contract

The [output coordinator](../src/numen/output.py) hands each action to exactly one terminal or playback owner. A [visual observer](../src/numen/presentation.py) projects approved public output, character affect and normalized attention into complete frames. The browser never synthesizes or acknowledges audio. The terminal confirms flushed text. The speaker monitor supplies approximate mouth openness from the mean absolute PCM amplitude divided by 4000, clamped to one. The client closes the mouth on a stop, disconnect, or a 230 ms gap in sample updates. There is no phoneme alignment.

The [FastAPI WebSocket endpoint](../src/numen/server.py) binds IPv4 loopback. It checks Host, Origin and a per-run random token. Send one JSON message to `/events` within three seconds.

```json
{"type":"hello","schema_version":1,"token":"TOKEN"}
```

The server returns a silent `snapshot` followed by `state` or `speech.cancel` frames. Any further client messages terminate the connection. Frames contain `schema_version`, `run_id`, `character_id`, optional `turn_id` and `segment_id`, monotonic `sequence` and `at_s` (server clock in seconds), cancellation `epoch`, `status`, `expression`, `intensity`, `gaze`, `mouth`, `sample_at_s` and `caption`. No input dialogue, track IDs, memory, audio or commands cross this interface. Caption rendering uses literal text. At most one pending frame per subscriber is retained. Sequence gaps are expected. A higher epoch invalidates older motion even when the explicit stop was coalesced. Reconnection suppresses previous captions and any phrase in progress. Use a trusted computer and trusted browser profile. Loopback does not provide isolation from other local applications.

## Art and dependencies

The [original Oracle sculpture](../characters/oracle/assets/oracle.glb) and its [parametric source](../web/sculpt.mjs) ship with this checkout. The [Three.js adapter](../web/head.js) animates a single built-in asset for either pack. The server serves a fixed file list and never resolves dialogue, pack paths or model suggestions to web assets. The generated GLB embeds its buffers. The player loads the bundled Three.js r180 [GLTFLoader](https://threejs.org/docs/pages/GLTFLoader.html) locally. Build tooling uses [GLTFExporter](https://threejs.org/docs/pages/GLTFExporter.html). See the [Three.js MIT notice](../web/THREE-LICENSE.txt) and [upstream license](https://github.com/mrdoob/three.js/blob/r180/LICENSE).

| Runtime signal | GLB mapping |
| --- | --- |
| Playback openness | `jawOpen` on Porcelain, Upper, Lower and Cavity |
| Joy / sadness | `smile` / `frown` on lips and cavity, `grief` on brows |
| Surprise / curiosity / listening | `wide` on eye layers and `browUp` on both brows or asymmetrically |
| Idle blink / eyelid tension | `blink` on Rim, Kohl and Eye, vertical scaling of IrisL and IrisR |
| Attention, listening, thinking and idle | IrisL and IrisR offsets, rotation and lift of Oracle. Positive x goes right, positive y goes down. |

To change the sculpture or loader, rebuild with Node 24 and pnpm 11, then rerun the browser checks. Commit both source and generated artifacts. The locked development dependencies are Three.js 0.180.0 and esbuild 0.25.12.

```sh
cd web
pnpm install --frozen-lockfile
pnpm run model
pnpm run build
```
