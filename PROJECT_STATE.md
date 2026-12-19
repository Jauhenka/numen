# Numen project state

**Task 7 follow-up · Prepared characters, riddles and object reactions** on `numen-encounters`. [Prepare a character](scripts/Prepare-Oracle.command) · [Play](scripts/Numen-Introductions.command) · [Setup and examples](docs/vision.md#prepare-the-oracle-before-play) · [End game](scripts/End-Oracle-Game.command).

## Implemented functionality and decisions

- New enrollments and introductions default to a fixed 365 days (525600 minutes maximum), subject to earlier withdrawal or end of game. Existing deadlines stay unchanged. The spoken invitation and operator notices reflect the duration. Previously granted permissions do not expand.
- `numen identity prepare` opens a private, offline Tk editor targeting the Oracle. An organizer confirms permission, selects 1–8 solo portraits, supplies an ID, name, public profile, feeling (neutral, love, hate or fear), optional greeting and optional riddle. Dialogue retention needs its own grant. The Mac launchers use the same local `mirror` session. The editor never opens a camera. The OpenCV provider extracts local templates. No photos enter the database or Git. Failed batches roll back and existing enrollments cannot be silently overwritten by imports.
- The protected identity database scopes the profile and progress by session, character and enrollment. Cleanup follows enrollment deletion. A stable solo visit can trigger a personal greeting. Authored lines and public profile context enter the real LangGraph workflow as transient turn context. Matching grants no private access. Offer and reward transitions require successful, unrevoked delivery to the same visit. An exact normalized answer or explicit alternative can solve the riddle. No model-selected game actions. Added fear and anger to the two visual adapters.
- The Mac play script adds `--objects`. On Mac, [Apple Vision](docs/vision.md#object-reactions) locates cats and dogs and retries the center square for missing labels. For other props and as a fallback, a checksum-verified local [NanoDet](https://github.com/opencv/opencv_zoo/tree/main/models/object_detection_nanodet) adapter shares the camera thread. The [Oracle pack](characters/oracle/pack.yaml) supplies priorities, expressions and Russian lines for cats, dogs, birds, knives, clocks and books. Cup and bottle can be configured too. One transient gaze target is smoothed outside the graph. The graph arbitrates speech on ticks. Objects never join the audience, start a face enrollment or enter player history. Device failure, interruption, loss, cooldowns and camera shutdown have explicit paths.

## Verification and limitations

- TDD reproduced the two-hour default, missing profile, photo, expression and object paths, and an overlong direct grant. Tests cover expiry, cleanup, rejection of mixed/duplicate faces, scope, stale visits, revocation before playback, interruption, restart, gaze, speaker priority and detector failure. `pytest -q` passed 338 tests with 18 opt-in skips in 23.41 seconds. Ruff lint and formatting passed. The Oracle pack validated. Rebuilt the local Three.js bundle. Three opt-in WebKit checks passed.
- Local checksums matched for all three vision models. `NUMEN_TEST_VISION=1 NUMEN_CAT_IMAGE=.tools/chelsea.png pytest -q tests/hardware/test_camera.py` passed 4 with 2 live tests skipped. The [scikit-image cat sample](https://github.com/scikit-image/scikit-image/blob/v0.24.0/skimage/data/chelsea.png) yielded a cat score of 0.576. Repeated still frames through a simulated camera with real inference drove active gaze and the joyful cat line. Blank image import was rejected. The Mac Tk form saved a temporary profile using an injected synthetic face vector and the database reopened correctly.
- A temporary game with a synthetic visitor and final transcripts exercised the existing Qwen 35B, local Piper and an in-memory sink. The Oracle greeted Луна with fear, asked the riddle and answered a backstory question about the lighthouse. After reopening the game, «Ответ: река» produced «Клад под дубом.» and completed the quest. The reward was absent from the earlier model request. No personal portraits, live devices or actual game records were used.
- These are functional checks only. Real portrait-to-camera accuracy, room lighting, live cats/props, acoustic behavior, throughput and latency with all models running remain unvalidated. One target can switch between same-class objects. Matching can fail or accept a picture. A shared microphone cannot establish who spoke. Public lines may be overheard and dialogue recall can be inaccurate. Keep secrets out of player profiles and rewards. Storage is owner-only and unencrypted. Inactive games purge expired data on next identity-store access. The editor adds new profiles only. Replacing an existing enrollment requires withdrawal and loses its history.

## Continue development

Read the [product spec](docs/specs/numen-runtime-spec.en.md), [plan](2026-12-18-numen-implementation-plan.en.md) and [vision guide](docs/vision.md). Run `uv sync --locked --extra test --extra audio --extra vision`, activate `.venv`, then run `pytest -q`, `ruff check .` and `ruff format --check src tests`. Keep hardware checks opt-in. Task 8 organizer controls and authorized actions and Task 9 field verification and release documentation remain pending.

## Historical introductions record


**Task 7 follow-up · Conversational introductions and game-scoped recall** on `numen-introductions`. [Setup, entry notice and privacy](docs/vision.md#introduce-yourself-to-the-oracle) · [Start or resume on macOS](scripts/Numen-Introductions.command) · [End the game](scripts/End-Oracle-Game.command). Task 8 remains pending.

## Implemented and decisions

- Optional `--introductions` uses a stable solo visit in an attended, informed, opt-in area. One organizer confirmation per launch. The Oracle asks an unknown visitor's name in play. A clear answer after completed delivery can register three fresh consistent probes. No manual player ID or typed participant consent phrase in this mode. Declining leaves the visitor anonymous. Older check-in and greeting permissions never inherit permission to retain conversations.
- A new visitor can receive this question during the normal greeting cooldown. Previously recognized players retain the cooldown. The mode uses the existing local OpenCV worker, LangGraph, delivery receipts and replaceable voice/display adapters. Offers are valid for 30 seconds. New names never merge with an existing alias. The shared microphone cannot verify a speaker. Use only the current solo visitor's push-to-talk or typed input. Recognition never grants faction or private access.
- Public conversation text is linked to a game, character and enrollment in the protected identity sidecar. Only acknowledged output is saved. The model sees the game name and a budgeted selection of recent and relevant older lines. No raw media, embeddings or dialogue in graph checkpoints. `identity end`, withdrawal, reset or replacement deletes linked conversations. The default 120 minutes from introduction can be changed with `--introduction-minutes`. Exiting and restarting play preserves unexpired permission and context. Expiration is checked on access and active monitoring. Inactive files are purged on next identity-store access.

## Verification and limitations

- TDD started from missing `numen.introductions`. Regression tests reproduced a greeting racing the second vote, a stopped question accepting a late receipt, a new visitor receiving the last visitor's name answer, expired dialogue remaining in an active game and an oversized Cyrillic context. `pytest -q tests/integration/test_introductions.py` passed 45 cases. `pytest -q` passed 313 with 15 opt-in skips. Ruff checks and formatting passed.
- A temporary game used synthetic face vectors and final transcripts, actual local Qwen4 35B and Piper Dmitri, the presentation observer and an in-memory sink. Луна mentioned a blue sapphire. A fresh runtime reopened the game and answered “Сапфир.” The game-end operation cleared the dialogue table. One scripted smoke test only. The Mac launcher declined device startup using a temporary game. A separate temporary database confirmed that cancelling End Game retained both rows and confirming removed both. No real face enrollment or hardware performance claim.
- Remaining limits include recognition and transcription errors, false acceptance of a name-like word, rejecting unusual names, delayed camera frames, shared-room attribution, no liveness checks, public repetition of game dialogue and local unencrypted files. The full transcript is retained for eligible turns. Prompt selection and model recall are approximate. No real-world accuracy or latency validation for this mode yet.

## Continue development

Read the [specification](docs/specs/numen-runtime-spec.en.md), [plan](2026-12-18-numen-implementation-plan.en.md) and [vision guide](docs/vision.md). Use `uv sync --locked --extra test --extra audio --extra vision`, activate `.venv`, then run `pytest -q`, `ruff check .` and `ruff format --check src tests`. Keep live media tests opt-in. Task 8 covers organizer controls and authorized game actions. Task 9 covers field verification and release documentation.

## Historical automatic-recognition record


**Task 7 follow-up · Automatic, consent-scoped arrival recognition** on `numen-arrival-recognition`. See [automatic recognition on arrival](docs/vision.md#automatic-recognition-on-arrival) for commands and consent. Task 8 has not started.

## What changed

- The local organizer can use `identity enroll --arrival-name Луна` to request a separate grant for automatic comparison and public greeting. Regular check-in grants remain unchanged. Existing protected identity databases acquire a nullable name column. Only explicitly named grants enter the live matcher. The game database, session, enrollment token, consent and expiration are checked. Each participant enters `I CONSENT` for their own enrollment. The organizer enables `run --camera on --recognize-arrivals --db ...` and confirms `ALL OPTED IN` in a controlled area before capture. Voice and the 3D player remain optional.
- The same camera worker handles detection and throttled CPU SFace probes. Two stable, sufficiently distinct same-track votes are required. No face vectors in LangGraph. Only the approved public name can enter the proactive greeting. The Oracle pack supplies `persona.return_greeting`. A named greeting uses an authored line, joy and the existing speech owner. No model request, speaker attribution, private recall or faction access follows from a match. Gaze and public dialogue remain available without recognition.
- Rechecking eligibility before sampling and delivery guards against stale matches. Loss of the visit, multiple faces, consent expiry, changed enrollment or camera shutdown can cancel a named greeting. A roster change disables further matching on recheck until the operator restarts. Normal camera mode remains anonymous. Use `/camera-off` immediately if the area is no longer controlled and `identity end` to remove game templates.

## Limits and evidence

- Recognition is intentionally solo. A bystander in view could be sampled if the organizer does not control entry. No liveness defense. Thresholds and lighting tolerance remain uncalibrated. A missed or late match can produce a generic greeting. The Oracle observes its two-second delay and 60-second cooldown. A public name can be displayed and heard. A native call can finish after cancellation. See the guide for revocation, expiry and local unencrypted storage limits.
- Baseline `585b596` had 246 passes and 15 skips. TDD first failed on the missing matcher, then missing device, runtime and CLI interfaces. Tests reproduced stale geometry arriving before match reset and rejection missing across two identically named games in separate databases. `pytest -q tests/integration/test_arrival_recognition.py` passed 22 cases. `pytest -q` passed 268 with 15 opt-in skips. `ruff check .`, `ruff format --check src tests` and validation of both fixture packs passed.
- `NUMEN_TEST_VISION=1 pytest -q tests/hardware/test_camera.py` passed the model-only check with two device skips. A separate anonymous diagnostic on this Mac after camera permission received five frames. A local anonymous session reported voice active. Neither proves recognition. A temporary synthetic enrollment and camera stream exercised the live timer, real LangGraph, Piper Dmitri, a held in-memory sink and WebKit with the 3D avatar. The named caption appeared without a model call. Withdrawal stopped the sink and cleared the caption. No real biometric enrollment, recognition quality, end-to-end latency or combined performance results are claimed.

## Continue development

Read the [specification](docs/specs/numen-runtime-spec.en.md), [plan](2026-12-18-numen-implementation-plan.en.md) and [vision guide](docs/vision.md). Restore with `uv sync --locked --extra test --extra audio --extra vision`, activate `.venv` and repeat the checks above. Field validation requires consenting volunteers. Keep recognition off by default and preserve public-only shared speech. Task 8 covers organizer controls and authorized game actions. Task 9 covers evaluation and release validation.

## Historical Task 7 record


**Task 7 · Replaceable realtime embodiments** on `numen-task-7`. [Player guide](docs/presentation.md) · [12-second demo](docs/oracle-demo.mp4) · [Oracle still](docs/oracle.png). Task 8 has not started.

## Implemented through Task 7

- `numen run --character characters/oracle --present head --open-screen` starts the browser player alongside the terminal. Use `face` for the lightweight mask and `terminal` for a text-only screen. Keys 1, 2 and 3 switch views without touching the character, memory or current playback. F enters fullscreen, C toggles captions and D toggles diagnostics. The display is opt-in. Audio-only remains available without the web dependencies or a renderer.
- The new observer projects normalized attention, expression, idle and speaking state, delivery-confirmed terminal captions and playback-clock mouth openness. Reconnects start silent. Stop and disconnect reset the mouth. The original locally bundled Three.js GLB has named shape keys and articulated eyes. Its source, mapping, dependencies and regeneration steps are in the guide.
- Cognitive turns still use LangGraph. The CLI owns a loopback FastAPI server outside the graph. Browser clients are read-only and never own audio. A versioned handshake, per-run capability, strict host and origin, fixed file list, public audience checks and one queued frame per subscriber keep the display separate from the operator and private inputs. No pack-selected web resources or model weights in the distribution.

## Decisions and current limitations

1. The player uses the editable source checkout, including `web/` and the stock asset under `characters/oracle`. Both fixture packs can use this head. Per-pack artist assets and packaged distribution remain future work. No Unity or separate media service. Use trusted local browsers and keep the printed capability private. Reopening a session requires its new URL.
2. Live lip sync uses amplitude from the playback owner. It approximates jaw motion without phoneme recognition. Text-only responses intentionally keep the mouth closed. Captions are rolling phrases, with up to 240 characters for adjacent text. Slow viewers can miss transitions. WebGL startup failure selects the lightweight mask. Live graphics context loss may require reload.
3. The recording uses scripted poses and an offline Piper Dmitri phrase. No physical capture. Display scanout, audible sync, live camera gaze, combined Qwen / voice / camera / display load, long-run behavior, other browsers and the full acceptance benchmarks remain pending.

## Task 7 verification

Development Mac, M1 Max 64 GiB, Python 3.12.14. Baseline `5dabc58` passed 228 tests with 12 opt-in skips. First tests failed on the missing presentation module and later on absent player routes, GLB, CLI flags and frame seeking. Additional red tests reproduced dropped multi-sentence captions and access via a verified Python audience.

| Check | Observed result |
| --- | --- |
| `pytest -q tests/integration/test_presentation_contract.py` | 18 passed |
| `pytest -q` and Ruff lint and format | 246 passed, 15 opt-in skips. Both Ruff checks clean. |
| Playwright 1.66.1, WebKit 27.2, 960 × 720 | Three passes covering both fixture packs, all three displays, silent reload, simulated output, interruption, switching and deterministic poses. Visually checked the 1000 × 820 renders. |
| Existing Local LLM Qwen4-35B-A3B-Heretic-Q6_K, llama.cpp Metal, context 16384, Piper Dmitri and Denis | Two short public Russian turns through WebKit. The 3D Oracle showed mouth activity then a cancelled segment. The simple radio operator mask showed mouth activity then a completed segment. Both returned to idle with zero mouth opening. In-memory sink with 20 ms blocks. No model download or audio devices. |
| Scripted 3D loop, headless WebKit, 1000 × 820, two seconds warmup, twelve seconds sampling | Initial 22.16 FPS with relative callback cutoff. Fixed 30 Hz deadline schedule yielded 359 intervals over 11.967 s, 30.00 FPS rounded, median 33 ms, P95 35 ms, maximum 38 ms. WebGL clear call timestamps only. Single run without model, voice or camera. |
| Recorded clip | FFmpeg decoded all 360 H.264 frames and mono AAC over 12 seconds. |

The initial Task 7 commit also passed an offline installation from a fresh Git archive. Both characters validated, seven replay steps matched, five local CPU model tests passed and six opt-in cases skipped. Missing audio and camera models fell back to text. An independent CLI and WebKit walkthrough checked the height limit, captions in all three views, silent reload and clean shutdown.

Review tests reproduced three defects. One runtime could start a verified utterance and a second handle could finish it on a public screen. All handles sharing a scene now check public audience eligibility before input and at the turn boundary. An interrupted queued turn could restart the thinking pose. The display now checks the interruption version before that cue. A gaze or timer frame could prolong stale mouth motion. The playback sample timestamp now travels separately from visual updates. All three regressions and the browser checks pass after the fixes.

## Continue development

1. Read this file, the [specification](docs/specs/numen-runtime-spec.en.md) and [implementation plan](2026-12-18-numen-implementation-plan.en.md). Run `uv sync --locked --extra test`, adding `--extra audio --extra vision` to retain local device support. Activate `.venv`. Run `pytest -q`, `ruff check .` and `ruff format --check src tests`. Follow the guide for optional WebKit checks.
2. Start Task 8 only when requested. Write the GM control and permission tests first. Keep operator commands separate from the public display. Retain one playback owner, immediate interruption, consent boundaries, durable receipts, offline operation and synthetic defaults.
3. Task 9 covers evaluation, release licensing and field validation. Preserve the existing Local LLM assets outside Git. Update this file and commit each verified increment.

## Historical Task 6 record


**Task 6 · Consent-scoped vision and social identity** on `numen-task-6`. See the [camera and identity guide](docs/vision.md) for setup, demo, commands, privacy and measurement protocol.

## Implemented through Task 6

- The existing LangGraph workflow now receives anonymous arrivals, meaningful gaze changes and departures. It asks who spoke in Russian or English on ambiguous multi-person speech before retrieving lore or memory. A face never selects a speaker. The [camera adapter](src/numen/providers/vision.py) keeps capture and OpenCV inference on a worker thread and passes only semantic changes to the writer. Disable or lose the camera and voice and text remain available. Ambient tracking is optional, public and separate from recognition.
- [IdentityStore](src/numen/identity.py) supports scoped enrollment, expiry, threshold, margin, ordered same-track votes, revocation and end of game. Consent is checked before starting a solo ceremony and during sampling. Default play requires no camera or identity database. The organizer can still verify pseudonyms manually. Optional `run --check-in` additionally requires a successful comparison and rechecks the enrollment token before each verified text input. No face-based speaker or faction inference.
- Templates live in a separate owner-only SQLite file. Subject deletion also clears tagged records and relationships across characters and all session checkpoints. Reset clears enrollments. Expiry and `identity end` remove templates while preserving fictional game history. No images, templates or track geometry enter graph checkpoints or exports. Existing Task 1–5 functionality remains available.
- The optional `vision` extra pins opencv-python-headless 4.14.0.94. A single latest frame of detections bounds capture backlog. The runtime verifies the [model hashes](docs/vision-checksums.txt) before loading YuNet for detection or SFace for check-in. No model weights in Git. [Sources and license notices](docs/vision.md#provision-the-optional-cpu-models).

## Decisions and limitations

1. Ordinary camera use never compares faces. Use an attended, controlled single-person check-in with active consent and independent organizer verification. Timed consent defaults to two hours, with explicit `identity end` at game end. A CLI process exiting is not the end of a game. Expired templates are purged on identity-store access. Files rely on local permissions without encryption. Use a private directory, one trusted writer and no synced copies. Follow the guide for withdrawal and deletion limits.
2. Initial gates require three stable detections, 0.5 s sample spacing, cosine similarity at least 0.55, margin at least 0.10 and two same-track votes 0.25–2 s apart. No calibration or liveness protection. Missed faces, crossings, low light, glare, masks, motion, similar faces and spoofing can cause errors. Fallback is manual. Geometry tracks never authorize disclosure. An outstanding native operation can finish after disable. The 20 Hz capture setting is a target.
3. No approval for physical camera use was available during these checks. Live detection, recognition errors, lighting calibration, camera release timing, capture FPS, simultaneous Qwen/voice/vision performance and field validation remain pending. No new language model downloads or paid API use.

## Task 6 verification

Development Mac, M1 Max 64 GiB, Python 3.12.14. Baseline `4d1c5f8` passed 180 tests with 9 opt-in skips and clean Ruff checks.

| Command or exercise | Observed result |
| --- | --- |
| `pytest -q tests/unit/test_identity.py tests/integration/test_encounter.py` | Red on missing identity, then missing vision. Four remaining failures included missing watcher and an ordinary reply instead of clarification. Final 39 passed including all seven named cases. |
| `pytest -q tests/integration/test_cli.py` | Missing command and flags initially failed. A short session also exposed a startup status race. The new controls and missing-model fallback pass in the suite. |
| `.tools/bin/uv sync --offline --cache-dir .uv-cache --extra test --extra audio --extra vision` and `.tools/bin/uv pip check --offline --cache-dir .uv-cache` | Populated cache installed the vision wheel. 56 packages compatible. |
| `pytest -q && ruff check . && ruff format --check src tests` | 228 passed, 12 opt-in skips. Lint and formatting clean. |
| `(cd .tools/vision && shasum -a 256 -c ../../docs/vision-checksums.txt)` | Both downloaded ONNX files matched their upstream Git LFS SHA-256 values. |
| `NUMEN_TEST_VISION=1 pytest -q tests/hardware/test_camera.py` | One model-only pass, two device skips. YuNet found no faces on a blank input. SFace returned 128 finite features from a synthetic crop. This checks CPU execution only. |

Additional red-to-green tests caught check-in access after game end, out-of-order votes and a permissions change on an open sidecar. Manual synthetic walkthrough used `numen.cli.main`, a temporary SQLite database, simulated terminal consent and a fake sample source. Enrollment, separate verification, a returning checked-in player saving a moonstone claim, revocation and refusal of the next check all passed. No physical capture.

Review regressions first reproduced an in-progress enrollment surviving withdrawal, feature extraction after consent expiry and identity writes joining an unrelated model transaction. The camera worker now checks permission on the event loop immediately before embedding. Saving checks the original enrollment token and game maintenance version again under the writer reservation. End, reset or revocation invalidates an older ceremony. Conflicting writes fail busy. A separate synthetic threaded capture completed three enrollment samples, two verification votes and both device releases.

Other tests reproduced stale attribution after revocation, a healthy camera timing out when a consumer was slow, mixed known and unknown listeners bypassing clarification, an interrupted consent prompt returning success and camera-off commands being ignored in automatic voice modes. The fixes pass. Fresh-install checks used a Git archive and the local offline cache. The base environment ran the mock suite without OpenCV or speech packages. Both characters validated, all seven replay steps matched expectations, and enabling both extras passed the four CPU voice checks and one CPU vision check. No live camera was opened.

## Historical Task 5 record


**Task 5 · Voice and interruption** on `numen-task-5`. See [Speak with a character](README.md#speak-with-a-character) for setup, offline demo commands, options and provider contracts. The existing Local LLM Qwen 35B GGUF is reused in place. No Qwen weights were downloaded.

## Implemented through Task 5

- [VoiceSession](src/numen/voice.py) joins real microphone capture, WebRTC VAD, rolling CPU Whisper, the existing LangGraph workflow, CPU Piper and timed playback. Optional `--input voice` supports Russian and English. The CLI treats the microphone as public. Voice IDs select different Russian defaults. The operator can change the local voice and speed. No LLM access to asset paths or devices.
- The media loop classifies 20 ms blocks. Automatic mode requires 100 ms sustained activity and ends after 440 ms silence by default. A short pre-roll protects word starts. A 15 s hard limit bounds each utterance before pre-roll. Whisper decodes a growing window every 1.5 seconds and at the endpoint. Partial, stale and duplicate transcripts stay out of cognitive state. A semantic `speech.ended` clears abandoned input without inventing dialogue. Final speech requests one short sentence in the configured language.
- The runtime binds the speech start ID and interruption epoch before waiting for the writer. Only the owner can submit a recognized endpoint under the writer lock. Interruption invalidates the words, a new start supersedes the old one and a timer tick preserves ownership. An external interrupt or change of listeners discards any embedded session's prior audience privileges. Reverify before creating another privileged session.
- [Playback](src/numen/playback.py) is the single output owner for this adapter. It overlaps phrase synthesis and playback with model streaming. Each handed-off action has a revocation signal so a new onset, pause, audience change or explicit interrupt can stop the sink during synthesis or playback. Late chunks and mismatched IDs cannot start playback. Terminal receipts retain only verified prefix lengths. The real sink completes after the estimated last DAC sample. Interrupted Piper speech has unknown progress because Piper supplies no word alignment. The bounded mouth event history uses playback-clock amplitude and resets to zero on cancellation.
- Optional [audio providers](src/numen/providers/audio.py) use a 50-frame microphone ring and 128-frame utterance queue, one native inference call per model at a time, at most two recognition tasks and two playback workers. Callback code does no inference, networking, graph or database work. A new onset still interrupts when both recognizers are occupied. The adapter drops that input until release or silence. Recognition has a 20 s initial timeout, reset to 5 s when the recognizer consumes the final block. Timeout, overrun or device failure degrades to text. Captured PCM and provisional transcripts are transient. No recording files or private transcript logs. See the [dependency decision](docs/adr/0001-local-voice.md) and [asset hashes](docs/voice-checksums.txt).

## Decisions and current limitations

1. Half duplex is the conservative default. It ignores capture during synthesis, playback and a short acoustic tail. Push-to-talk uses Return to toggle transmission on a terminal. Full duplex uses normalized correlation against 400 ms of recent speaker samples. This is an experimental reference filter with incomplete echo rejection. Prefer headphones or push-to-talk. There is no speaker identification, source separation or automatic attribution of overlapping voices.
2. Speech is phrase-buffered with a 45 s playback worker deadline. A native operation can outlive cancellation but cannot authorize stale output. CPU speed, speech quality and endpoint behavior depend on device and voice. Mouth openness is approximate. This slice implements no renderer, camera or expressive TTS upgrade. The CLI reports redacted health and falls back to the same model profile for typed input. A failed model still requires operator recovery.
3. A local language model can ignore the requested language or produce invalid formatting. The real Whisper tiny sample made errors even with generated speech. Test planned questions, names and accents before play. No accuracy or sustained-performance claim. Physical microphone and speaker checks used short controlled windows. No participant dialogue was recorded. In-room conversation, simultaneous independent speakers, noisy-room field use, acoustic false-interruption rate, last audible sample latency, P50/P95 and soak testing remain pending.

## Task 5 verification

Apple M1 Max, 64 GiB unified memory, macOS ARM64, Python 3.12.14. Baseline `fabf7d6` passed 153 tests with one hardware skip, Ruff lint and format. The isolated 2.0.4 speech spike returned empty audio. Version 1.12.40 produced three voices. The initial project install failed to load libonnxruntime. Explicitly pinning the matching core wheel fixed it. All four downloaded archives matched `(cd .tools/voices && shasum -a 256 -c ../../docs/voice-checksums.txt)`.

| Command | Observed result |
| --- | --- |
| `.tools/bin/uv sync --offline --locked --cache-dir .uv-cache --extra test --extra audio` then `.tools/bin/uv pip check --cache-dir .uv-cache --offline` | Installed environment passed dependency checks. |
| `pytest -q tests/integration/test_voice.py` | Red on missing audio module and then VoiceSession. Final 26 passed including all six named scenarios. |
| `pytest -q tests/integration/test_cli.py -k voice --tb=short` | Initially rejected voice mode. Missing model directory now yields typed fallback. |
| `pytest -q && ruff check . && ruff format --check src tests` | 180 passed, 9 opt-in skips. Lint and formatting clean. |

Red-to-green cases also caught push-to-talk including the first released microphone block, disconnect during generation and recognizer failure leaving the character listening, conflicts between pack style and speech language, and missing operator status after invalid speech. Additional tests cover delayed recognition, stale synthesis, physical sink failures using fakes, partial delivery and a blocked sink.

Review regression tests first reproduced interruption during onset, a stale endpoint clearing a newer speaker’s uncertainty, old permissions surviving a listener change and a disconnect after a timer tick. They also reproduced recognition saturation, timeout, provider aborts, a late stop erasing a completed receipt and rejection notices delayed until exit. All pass after the fixes. A rejected response now produces an immediate redacted notice.

### Opt-in results

Models were already provisioned for inference. No paid services. These small samples verify execution only.

- `NUMEN_TEST_VOICE=1 pytest -q -s tests/hardware/test_audio_devices.py` passed four checks. For one synthetic phrase each, speech generation time divided by generated duration was 0.086 for Dmitri, 0.056 for LJSpeech and 0.053 for Denis. Rolling recognition time divided by that duration was 0.105, 0.106 and 0.110 respectively, including test resampling. Dmitri's question was recognized correctly in this run. English “Hello” became “below” and Denis gained a stray word. Twenty independent one-second seeded Gaussian noise windows at 80 PCM16 units standard deviation produced zero five-frame VAD starts. This is a synthetic noise check.
- `NUMEN_TEST_VOICE_LLM=1 pytest -q -s tests/hardware/test_audio_devices.py -k local_voice_turn --tb=short` passed two checks. The existing `Qwen4-35B-A3B-Heretic-Q6_K.gguf` ran under the Local LLM llama.cpp server on 127.0.0.1:18035 with Task 4 flags. Piper questions mixed with seeded noise went through VAD, Whisper, LangGraph, Qwen, Piper and an in-memory fake sink. On the first attempt the English stream ended without a usage report after one played segment. The pack had Russian style instructions. After clarifying speech language and surfacing rejection status, both checks passed with one completed phrase each. Russian TTFT was 649 ms and first proposal 1,577 ms. English TTFT was 615 ms and first proposal 1,137 ms. These intervals start at inference, exclude playback and do not establish a cause for the first failure. A second successful run after the interruption fixes delivered one phrase per language with Russian TTFT 621 ms and first proposal 927 ms, English TTFT 602 ms and first proposal 1,275 ms. The server was stopped.
- `NUMEN_TEST_AUDIO_DEVICES=1 pytest -q -s tests/hardware/test_audio_devices.py -k test_audio_devices --tb=short` passed the Russian device test before adding the English case. The default Mac speaker played a synthetic question and stopped during a repeat. The sink stop call including stream restart took 121 ms. In 125 microphone blocks, VAD flagged 117 as voiced and the reference matched 16. The counts are not labeled ground truth. They give no assurance of reliable hands-free interruption.
- `NUMEN_TEST_AUDIO_DEVICES=1 pytest -q -s tests/hardware/test_audio_devices.py -k english_barge_in --tb=short` passed. A scripted English response played through Piper and the physical speaker. A simulated semantic onset interrupted it after about 350 ms of speech. Mouth openness reset to zero and the receipt was cancelled with unknown progress. Onset to adapter idle was 120.6 ms. No instrument measured the last audible sample.

## Continue development

1. Read this file, the [specification](docs/specs/numen-runtime-spec.en.md) and the [plan](2026-12-18-numen-implementation-plan.en.md). Activate the locked environment. Run the full mock suite and lint checks. Keep real devices opt-in and reuse the existing Local LLM files.
2. Start Task 6 only when requested. Write the named fake vision and consent tests first. Preserve independent interruption, anonymous voice operation, scoped retrieval and conservative delivery handling. Never infer identity from a microphone or a weak track.
3. Verify each scoped increment, update this file and commit it.

| Pending task | Goal |
| --- | --- |
| 6 | Consent-scoped vision and identity |
| 7 | Replaceable digital presentation |
| 8 | Organizer controls, permitted game actions and reliability |
| 9 | Replay evaluation, license inventory and field validation |

## Historical Task 4 record

## Implemented through Task 4

- [LocalLLM](src/numen/providers/llm.py) implements the same replaceable provider as FakeLLM. The optional `local` profile uses HTTPX 0.29.0 for OpenAI-compatible chat completion events on loopback. No remote URL, redirect, proxy, implicit provisioning or fallback. The model alias, port, thinking flag, output limit and input byte budget are configurable. Chat templates and exact context size belong to the server. Usage counts come from the server if available. Malformed, oversized, failed or truncated responses stop generation. Provider error content stays out of checkpoints.
- The real [LangGraph workflow](src/numen/graph.py) retains ingest, decision, one optional generation and validation. It selects streaming or buffered mode after scoped retrieval. [SpeechParser](src/numen/output.py) accepts fragmented text, typed directives and a narrow inline emotion syntax, neutralizes invalid emotion names, discards supported reasoning and tool blocks and rejects unknown markup. The parser caps replies at 1,024 characters and phrases at 240. Runtime context holds the parser and transient output. Checkpoints contain workflow metadata only. Embodiment and all device work remain outside the graph.
- [Runtime](src/numen/runtime.py) publishes validated public segments during generation. Restricted lore, private memories, recent personal dialogue and remember requests wait for whole-turn validation and commit. The terminal flushes each segment before acknowledgment. The [replay adapter](src/numen/replay.py) reports zero delivered characters for simulated speech. Content-free TTFT and segment publication times are available on `runtime.timings` and via `--timings`.
- `await runtime.interrupt(reason)` and semantic interruption revoke the current generation without acquiring the cognitive writer lock. Shared handles observe the same cancellation epoch. The coordinator removes undrained actions, prioritizes `speech.cancel` for handed-off speech, accepts `segment.started/completed/cancelled` receipts and tracks the confirmed prefix in Unicode code points. A cancelled partial remains partial. A missing range is unknown. The latest terminal receipts are bounded in process.
- SQLite adds a `segments` table to the existing domain file. Public segment identifiers, length, order and hashed event ID are durable **before** publication. During generation the writer commits only these proposals and receipt updates, immediately renews its reservation and checks for a competing writer. Receipts from another handle on this loop use the active writer. Buffered proposals commit atomically with the final turn, disposition and any scoped claim. No generated text is saved. An interrupted event with proposals but no final receipt returns idle with the prior proposal IDs and current revision, without another model call. Final receipts take precedence. Reset clears segment records. Keep event IDs unique per character and game.

## Decisions and limitations

- One game process and event loop with a trusted local organizer. Access checks precede retrieval. Newly unknown listeners revoke queued work. Already delivered public speech cannot be withdrawn if a later fragment fails. Speech audio, identity hardware and renderer integration are pending. A terminal acknowledgment confirms a flushed stdout write only.
- By default, 64 queued actions and 64 outstanding speech acknowledgments are allowed. Consume and acknowledge continuously. Saturation fails closed. Cancellation signals the provider and ignores late fragments. At most two provider workers can remain active per live scene, allowing a replacement while a cancelled provider winds down. An uncooperative third-party coroutine can still occupy a slot until it exits. The local client has a 60-second deadline. The CLI exits on provider failure. No automatic retry or lifecycle management of servers.
- The 8,192-byte prompt guard is a conservative pre-template bound. Exact token budgeting and language quality evaluation remain open. A manual 35B response mixed in an English word and reached the 150-token pack limit. The small model also produced awkward Russian. Neither smoke validates character quality. The tested servers are unauthenticated, and llama.cpp warned about permissive CORS. Use a trusted machine, local files and offline flags. A system-wide offline traffic audit remains pending.
- The 35B test used the existing Local LLM GGUF in place per operator instruction. Its Q6_K quantization differs from the proposed Q4/Q5 configuration. The alternative 35B MLX download was stopped and its incomplete files removed. No weights, endpoints with credentials or local server binaries are committed.

## Task 4 verification

macOS ARM64, Apple M1 Max, 64 GiB unified memory, CPython 3.12.14, LangGraph 1.3.5. From the project root, activate `source .venv/bin/activate` after syncing.

| Command | Observed result |
| --- | --- |
| `.tools/bin/uv sync --offline --locked --cache-dir .uv-cache --extra test` | Task 3 baseline on `d4c9d08` passed 109 tests and Ruff. Repeated after promoting HTTPX to a direct locked dependency. |
| `pytest -q tests/unit/test_stream_parser.py tests/integration/test_delivery.py` | Red on missing output and DeliveryAck, then missing LocalLLM. Before wiring, the synchronized public turn produced nothing while paused and the restricted reply merged both sentences. Final 42 passed. |
| `pytest -q tests/integration/test_cli.py --tb=short` | Both mock packs initially printed an extra label per sentence. New flags also failed before implementation. Final 13 passed. |
| `pytest -q && ruff check . && ruff format --check src tests` | 153 passed, 1 opt-in skip. Lint and formatting clean. |

Further failing tests reproduced an in-flight duplicate returning a provisional receipt, a cross-handle acknowledgment blocked by SQLite, restricted publication before commit, a failed event invalidating newer speech, queue saturation reported as a model error, loss of volatile receipts and replay saturation after 64 segments. The fixes passed along with cancellation of a byte-fragmented HTTP stream, bounded noncooperative providers, late output suppression and interrupted restarts both with and without confirmation.

Independent review found two additional issues before the review session ended early. Both were reproduced and fixed. A direct coordinator submission could replay a completed segment or a late segment after the cancellation history rolled over. A duplicate input with a changed audience could let private output continue or retry a failed generation with the previous listener's recent lines. The coordinator now accepts only a live run and turn with increasing sequence numbers. In-flight duplicates join the same result or exception and changed listeners immediately revoke output. The five cases in `pytest -q tests/integration/test_delivery.py -k 'coordinator_ or changed_audience_never' --tb=short` failed before the fixes and passed afterward.

Manual upgrade used `git archive d4c9d08 src characters` in a temporary directory and the archived source via `PYTHONPATH` to create a remembered claim. The new CLI retained the claim, advanced to revision 2 and recorded 25 of 25 characters printed. Both `numen validate-character` commands passed. Running `numen replay examples/encounter.jsonl --character characters/oracle --db "$D/demo.sqlite" --session demo` twice produced seven revisions, no stale speech at interruption and no actions on the second run.

### Opt-in hardware report

A separate local MLX transport probe used a tiny initialized synthetic Qwen3 architecture, then pretrained 0.6B. Both streamed, detected the closed connection and served another request. The table below reports the final post-review reruns on pretrained models. The [hardware test](tests/hardware/test_local_llm.py) runs the oracle with the same short Russian question three times, closing a separate 512-token counting request after two answer fragments between turns 2 and 3. First request after server readiness, repeat and post-cancellation are shown in order. TTFT measures model request start to first answer content. Segment time ends at publication. Throughput divides generated token count by total `handle` duration, including prompt work. Server peak RSS comes from Darwin `wait4` over the server's lifetime including a subsequent CLI turn. It excludes other processes and cannot establish total unified memory use.

| Profile | Prompt tokens per turn | Generated tokens | TTFT ms | First segment ms | Completion tokens per turn second | Client close ms | Server peak RSS bytes |
| --- | --- | --- | --- | --- | --- | --- | --- |
| MLX LM 0.32.2, MLX 0.33.0, Qwen3 0.6B 4-bit | 217 | 19, 19, 19 | 179, 82, 549 | 264, 168, 636 | 70.0, 108.7, 29.6 | 0.156 | 699,695,104 |
| llama.cpp 1.2.0-dev build 13435 `0c93da0d7`, Qwen4 35B-A3B Heretic Q6_K | 218 | 37, 37, 37 | 871, 841, 890 | 1698, 1664, 1711 | 21.4, 21.9, 21.3 | 0.195 | 30,510,399,488 |

- `NUMEN_TEST_LOCAL_LLM=1 NUMEN_BASE_URL=http://127.0.0.1:18871/v1 pytest -q -s tests/hardware/test_local_llm.py` passed with `mlx-community/Qwen3-0.6B-4bit` revision `73e3e38d981303bc594367cd910ea6eb48349da8`. The server logged BrokenPipeError on intentional disconnect and served the next request.
- `NUMEN_TEST_LOCAL_LLM=1 NUMEN_MODEL=qwen4 NUMEN_BASE_URL=http://127.0.0.1:18035/v1 pytest -q -s tests/hardware/test_local_llm.py` passed with the existing `Qwen4-35B-A3B-Heretic-Q6_K.gguf`. Used `--offline -ngl all -c 16384 -np 1 --alias qwen4 --reasoning off` and the checkpoint template. Flash Attention over K/V rows was disabled by the server. It logged task cancellation, released the slot and served the next request. Its three decode rates were 42.31, 42.58 and 42.65 tokens/s. The first CLI smoke rejected paragraph breaks after complete sentences. `pytest -q tests/unit/test_stream_parser.py -k paragraph --tb=short` reproduced that failure. After the fix, the hardware test passed again and `numen run --character characters/oracle --profile local --model qwen4 --base-url http://127.0.0.1:18035/v1 --timings` streamed 11 segments, first at 876 ms. The post-review CLI rerun streamed seven segments, first at 869 ms, with some mixed-language output.
- Both test servers were stopped. Client close time measures local stream cleanup only. No claim about GPU stop time or audible latency. Q4/Q5 35B, full system memory and swap, P50/P95 across 50+ representative turns, concurrent voice, vision and rendering, noisy-room and soak targets remain unmeasured.

## Historical Task 3 record

## Implemented through Task 3

- The existing graph now advances bounded valence, arousal and dominance on semantic inputs. The pack baseline stays fixed. Mood changes slowly and short reactions settle toward it. The prompt includes simulated affect. Independent semantic `expression.set` and `attention.look_at` proposals carry intensity and normalized gaze without any device dependency.
- [Attention](src/numen/state.py) prioritizes the current speaking track, then confidence, the previous target and horizontal proximity to center. It moves halfway toward the target per update with a small deadband. Tracks below 0.6 confidence are ineligible. A track can narrow access, never grant a player identity. Anonymous or conflicting re-entry drops a prior binding. Once a speaking track becomes uncertain, its final transcript is public-only and cannot be attributed or saved as a private claim. Unknown presence cannot overwrite the last known speaker. No live tracks, speaker IDs or coordinates enter LangGraph checkpoints.
- A configurable stable arrival can trigger one brief greeting in an occupied encounter. Both packs use a two-second delay and 60-second cooldown. The oracle opts in, the radio operator opts out. Direct engagement suppresses another greeting. No proactive output during speech, pause, empty occupancy or cooldown. One replaceable provider call per speaking turn. Greeting context excludes personal data. Pending replies are invalidated on audience or interruption changes. Cooperative in-flight greetings yield to speech.
- [Reflection](src/numen/reflection.py) consolidates explicit game observations into private relationship snapshots with the original event ID. Kept promises add 0.1 trust and 0.05 respect. Broken promises subtract 0.2 trust and 0.1 respect. Trust clamps to [−1, 1] and respect to [0, 1]. Dialogue, including a remembered promise, cannot certify an outcome. No model is called for consolidation.
- The [CLI replay](examples/encounter.jsonl) simulates a complete encounter. The text CLI, scoped memories, receipt deduplication, session management and two replaceable packs from earlier slices remain available.

## Architecture and limitations

1. LangGraph still runs ingest, decide, optional generate and validate. The injected monotonic clock drives event processing. `update_affect` uses exponential decay with a 30-second time constant. Mood uses one tenth of the cue and a 300-second time constant. These are design choices for simulation, with no hardware or psychological calibration. The optional asyncio timer coalesces busy periods and emits semantic ticks only. Real-time capture, rendering and playback remain outside the graph.
2. The optional SQLite domain store adds a dispositions table to existing Task 2 files. Each turn atomically commits mood, affect, paused state and remaining greeting cooldown alongside its receipt. A restart conservatively resumes the saved remaining cooldown without counting downtime. Re-establish occupancy after restart. Reset removes dispositions. Subject deletion retains character-level mood but invalidates live identity, dialogue, proposals and scoped checkpoints on refresh. Session export reports memories and revisions. It is not a full database backup.
3. Reflection runs only with durable storage. A pending source may be superseded by newer work. Apply checks session, character, latest receipt, turn ID, revision, source existence, provenance, eligibility and previous observation time under the writer lock. It rejects stale, duplicate, deleted and fabricated claim-based updates. `auto_reflect=False` permits manual scheduling with `await runtime.apply_reflection(proposal, expected_revision)`. `flush_reflection()` waits for scheduled work. This is a narrow rule-based consolidation, without free-form summaries or autonomous plans.
4. One trusted operator, process and event loop per live game. Identity bindings, pause and game outcomes are supplied by the adapter. No authentication, encryption, camera recognition or microphone input. Use fictional data. Encounter tracking is bounded to 32 tracks. Overflow restricts retrieval to public context for the rest of the live scene until restart. One current speaking track is modeled. The single writer still spans generation. At capacity, speech takes priority over optional cues. Drain output regularly.
5. The mock follows its script. Interruption here discards undrained proposals and can cancel a cooperative greeting. There are no playback receipts, real audio interruption, model server, renderer or hardware measurements. Noncooperative providers, incremental streaming and delivery reconciliation remain Task 4 work. Full offline traffic audit, target hardware benchmarks, field testing and project licensing remain pending.

## Task 3 verification

Local macOS ARM64 with CPython 3.12.14 and LangGraph 1.3.5. No new dependencies, paid services or hardware. The original 74 tests and Ruff passed at `ab3ac7f` after `.tools/bin/uv sync --offline --locked --cache-dir .uv-cache --extra test` and `source .venv/bin/activate`.

| Command | Observed result |
| --- | --- |
| `pytest -q tests/unit/test_affect.py tests/integration/test_proactivity.py` | Initially missing Affect and should_initiate. Then four unit passes and 12 integration failures before runtime wiring. Final 34 passes including all seven named scenarios. |
| `pytest -q tests/integration/test_cli.py -k semantic --tb=short` | Initially rejected the replay command. Passed after CLI implementation. |
| `pytest -q && ruff check . && ruff format --check src tests` | 109 passed. Lint and formatting clean. |

Additional red-to-green regressions covered a slow greeting blocking speech, an idle timer writing empty turns, stale queued output, mismatched and low-confidence tracks, overflow, invalid typed payloads and an uncertain relationship seeding a new snapshot. Fake clocks and synchronized scripted providers exercise behavior without timing claims.

Separate review identified reused and disappearing tracks that could expose the previous player's context and a floating-point residual that kept idle ticks writing receipts. All five cases in `pytest -q tests/integration/test_proactivity.py -k 'ambiguous_final or settles_after' --tb=short` failed before the fixes and passed afterwards. Decay now snaps to its target below a difference of 0.0000001. At a simulated 60-second interval, the timer stopped writing empty turns before the 12,000-second fixture ended.

An upgrade probe used `git archive ab3ac7f src characters` and the archived CLI with `PYTHONPATH` set to the archived source to save a private claim. The Task 3 runtime reopened that temporary database at revision 1, retrieved the claim in the verified player's request, and committed revision 2 and a disposition. This checks one local Task 2 database upgrade. It does not establish general migration compatibility.

### Manual replay

```sh
D=$(mktemp -d "$TMPDIR/numen-t3.XXXXXX")
numen validate-character characters/oracle
numen validate-character characters/radio_operator
numen replay examples/encounter.jsonl --character characters/oracle --session winter --db "$D/game.sqlite" | tee "$D/trace.jsonl"
numen session export --db "$D/game.sqlite" --session winter
numen replay examples/encounter.jsonl --character characters/radio_operator --session winter --db "$D/game.sqlite" > "$D/radio.jsonl"
```

Both packs validated. Both traces showed revisions 1–7. Only the oracle proposed speech on the two-second tick. The six-second promise reply stayed queued. At 6.1 simulated seconds the interruption produced listening and no stale speech. Both traces ended idle with no target. The oracle export contained one private player claim and no relationship. These timestamps come from the fixture.

## Historical Task 2 record


## Implemented through Task 2

- The oracle and radio operator each have a pack-local lexical lore index. Every chunk has a file and ordinal. Only eligible Markdown and text sources are read. Unknown visibility labels, duplicate YAML keys, aliased source files and escaping paths fail validation. GM-only text stays outside dialogue.
- `Audience` carries known listeners, organizer-verified roles, a current speaker and an unknown-listener flag. The default is public-only. Faction access requires unanimous membership. Private access requires a sole verified speaker matching the owner and retrieval subject.
- `Runtime.open` with `db_path` uses a SQLite domain repository and a separate real LangGraph `AsyncSqliteSaver` at `<db>.checkpoints.sqlite`. Without a path, the original disposable CLI and constructor still work. The namespace is the session and character pair, plus the optional subject for retrieval. Thread IDs use `session/character` with slash excluded from either identifier.
- Explicit `/remember` inputs become private player claims. Ordinary addressed lines for a verified solo player have a four-line volatile window. No raw transcript or proposed answer is stored as delivered. The repository accepts observations, fiction, beliefs, claims, world facts and relationship snapshots with source IDs, timestamps, confidence, visibility and provenance. Only organizer/game provenance can supply authoritative world facts and relationships. Late relationship updates cannot displace newer observations.
- Organizer commands support session export, reset, deletion and deletion by subject. The API and examples are in [README.md](README.md). The text provider stays replaceable and scripted.

## Design and boundaries

1. LangGraph still owns ingest, decision, generation and validation. Scoped retrieval happens inside generation before the one provider call. Role instructions, JSON data and the current user input are separate messages. The deterministic search counts shared case-folded words, with memory recency and stable ordering for ties. Only eligible records with confidence at least 0.8 and no elapsed expiry can be ranked. Up to eight memories and four lore chunks compete for 6,144 characters of context within 12,288 total message characters. These are character caps until a real tokenizer exists.
2. The graph checkpoints workflow metadata. Request-local context carries audience, input, recent dialogue and draft output. Provider errors are redacted at the graph boundary because LangGraph persists exception messages. Turn receipts use a hash of the source event ID. The repository reserves the SQLite writer before dispatch and commits the receipt, revision and optional claim before exposing an action. Duplicate IDs return the original receipt without replay. A fresh run uses the latest committed domain revision and a new run ID. Graph and domain files have separate transactions. A checkpoint alone cannot authorize replay.
3. Subject deletion removes records tagged with that ID throughout one game and clears all that game's execution threads, including pending writes. The next turn or action drain detects a changed maintenance receipt and drops pending actions and volatile history. The receipt contains the session hash, operation ID and organizer operation, without the player ID. Reset also removes game turn receipts. Pack text, already delivered content and exported copies remain outside deletion.

## Current limitations

- Manual audience declarations and organizer-only commands trust the local operator. No identity verification, role enrollment, authentication or encryption. Use fictional data only. Newly created stores use owner-only permissions on this host. Exports contain restricted information. Expiry filters retrieval but leaves the source record available for organizer export. Subject deletion depends on accurate subject tags and cannot identify names in arbitrary free text.
- Use one event loop and process per live game. Handles on that loop share a writer lock and track audience changes per session and character. A valid audience change invalidates in-flight and queued proposals before waiting for the lock. Separate processes do not share this live audience signal. Competing processes and unrelated record writes during a turn can receive a busy error and should retry after completion. A write reservation spans the model call. Search scans the scoped rows and uses exact words, without stemming or embeddings. No large-session measurements. Checkpoints and receipts accumulate until cleanup.
- The mock cycles authored lines. Recall is verified in captured requests, independent of the response. No delivery acknowledgements, real inference, microphone, camera, renderer or background reflection. Hardware validation, benchmark targets, soak testing, system-wide offline traffic audit and a project license remain pending.

## Task 2 verification

Local macOS ARM64, CPython 3.12.14, LangGraph 1.3.5, langgraph-checkpoint-sqlite 3.2.0 and aiosqlite 0.22.1. From the checkout, with `source .venv/bin/activate`, the original baseline passed 41 tests and Ruff. The named tests first failed to collect because the SQLite package and policy module were absent. After installing the dependency they stopped at the missing knowledge and policy modules. The next run had ten runtime failures and seven passes before durable handling was implemented. CLI lifecycle tests initially rejected the new options.

```sh
.tools/bin/uv add --cache-dir .uv-cache --no-sync langgraph-checkpoint-sqlite
.tools/bin/uv sync --cache-dir .uv-cache --extra test
.tools/bin/uv sync --offline --locked --extra test --cache-dir .uv-cache
.tools/bin/uv pip check --offline --cache-dir .uv-cache
```

Offline locked sync and dependency checks passed. No paid API, device or real inference was used.

| Command | Result |
| --- | --- |
| `pytest -q tests/integration/test_scoped_memory.py tests/unit/test_policy.py` | 30 passed, including all eight named scenarios |
| `pytest -q tests/integration/test_cli.py` | 10 passed |
| `pytest -q && ruff check . && ruff format --check src tests` | 74 passed, lint and formatting clean |
| `numen validate-character characters/oracle` and `numen validate-character characters/radio_operator` | Both validated |

Regression tests caught provider errors containing private text in checkpoint writes, stale queued proposals after deletion, duplicate lore permissions, conflicting source events and late relationship updates. These checks passed after fixes. Four earlier pack tests needed complete copies of the new lore directory in their temporary fixtures.

Separate review found that an arriving listener could wait behind a private turn and that a concurrent organizer write could be rolled back with a failing provider. Running `pytest -q tests/integration/test_scoped_memory.py -k 'inflight or suspended' --tb=short` first reproduced three failures. After applying the audience and writer guards all three passed. The tests use asyncio events to order the calls.

### Manual restart and privacy check

```sh
D=$(mktemp -d "$TMPDIR/numen-t2.XXXXXX")
DB="$D/demo.sqlite"
printf '/remember I promise to return the moonstone.\n/quit\n' | numen run --character characters/oracle --db "$DB" --session game --player a --faction order
printf 'What was my promise?\n/quit\n' | numen run --character characters/oracle --db "$DB" --session game --player a --faction order
numen session export --db "$DB" --session game
```

Each new process started the mock script at its opening. Export showed revision 2 and one private claim. A separate Python probe reopened that DB, confirmed revision 2 and sent `клятва promise трон` twice. For player a alone the captured request contained the moonstone promise, public bells and faction key. Adding an unknown listener left only the public bells. Neither request contained the GM throne. The checkpoint DB showed four checkpoints on `game/oracle`. The same privacy assertions run in the automated suite.

```sh
numen session delete-subject --db "$DB" --session game --player a
numen session export --db "$DB" --session game
numen session reset --db "$DB" --session game
numen session export --db "$DB" --session game
```

The first export had zero memories and revision 4. The second had zero memories and no revisions. These are functional checks only. No performance or hardware result is claimed.

## Historical Task 1 verification


Local macOS ARM64, CPython 3.12.14, uv 0.14.0, LangGraph 1.3.5, Pydantic 2.14.4, pytest 9.2.0, pytest-asyncio 1.5.0 and Ruff 0.17.8. Commands ran from the repository root. The existing system Python was 3.9, so provisioning used a locally available 3.12 interpreter.

```sh
PYTHON=~/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3.12
"$PYTHON" -m pip install --no-cache-dir --target .tools uv
.tools/bin/uv sync --cache-dir .uv-cache --python "$PYTHON" --extra test
source .venv/bin/activate
.tools/bin/uv sync --offline --locked --extra test --cache-dir .uv-cache
.tools/bin/uv pip check --offline --cache-dir .uv-cache
```

The network-restricted first download failed DNS resolution. Provisioning with package access succeeded. The offline sync succeeded from local cache and the dependency check reported no conflicts. For another machine use the portable [setup instructions](README.md).

| Command | Observed result |
| --- | --- |
| `pytest -q tests/integration/test_text_agent.py` | Initially stopped at missing numen.config before implementation. Final run passed 34 cases including all five required scenarios. |
| `pytest -q tests/integration/test_cli.py` | Six failures before the CLI existed, then six passes and a seventh after review. |
| `pytest -q tests/integration/test_text_agent.py -k malformed --tb=short` | Three failures reproduced unsafe pack strings and a boolean schema version. All pass after validation changes. |
| `pytest -q && ruff check .` | 41 passed after review. Lint clean after making subprocess return-code handling explicit. |
| `pytest -q -k 'diagnostics or affect_requires' --tb=short` | Four review regressions failed, then passed after escaping CLI diagnostics and rejecting booleans in all three affect fields. |
| `ruff format --check src tests` | Passed. |
| `numen validate-character characters/oracle` and `numen validate-character characters/radio_operator` | Both returned the expected ID and exited successfully. |
| `numen run --character characters/oracle --profile mock --input text` | Two interactive Russian inputs produced the oracle opening and oath question. /quit exited successfully. |
| `numen run --character characters/radio_operator --profile mock --input text` | Two interactive inputs produced the lighthouse call and course request. /quit exited successfully. Piped input also ended cleanly at EOF. |

### Task 1 clean installation from cache

The archived feature commit `a8624b5` installed into an empty directory using only cached packages. All 37 tests passed, Ruff found no lint issues and the radio operator printed its opening line. To repeat from the provisioned checkout with the same Python variable, start outside any activated environment.

```sh
CHECK=$(mktemp -d "$TMPDIR/numen-check.XXXXXX")
git archive HEAD | tar -x -C "$CHECK"
UV="$PWD/.tools/bin/uv"
export UV_CACHE_DIR="$PWD/.uv-cache"
cd "$CHECK"
"$UV" sync --offline --locked --extra test --python "$PYTHON"
source .venv/bin/activate
pytest -q && ruff check .
printf 'Алло\n' | numen run --character characters/radio_operator --profile mock --input text
```

The automated offline test blocks socket connect and DNS during a mock turn with tracing requested in the environment. This covers the tested path only. No system-wide traffic audit or disconnected hardware run was performed.

**Benchmarks pending.** No performance measurements or target compatibility claims. The M1 Max 64 GB profile, local inference, audio latency, barge-in, recognition, frame rates, memory pressure, noisy-room behavior, offline field test and eight-hour soak remain unvalidated.
