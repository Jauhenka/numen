# Numen

Numen brings fictional characters to live-action role-playing games. Talk to a magic mirror, consult an oracle or call a lighthouse radio operator. Each character uses LangGraph to decide when to speak. You can run a scripted scene offline or connect a language model for open-ended conversations.

## Play the magic mirror

[English sample](characters/mirror_en/README.md) · [Russian sample](characters/mirror/README.md) · [Watch the Russian voice demo](docs/mirror-demo.mp4)

Use Python 3.12 and uv from the repository root. The first run installs the locked dependencies. The text sample needs no model weights, API key, microphone or camera.

```sh
uv run --locked python characters/mirror_en/sample.py --play
```

Type `My name is Maya`, then `/cat` to startle the mirror. Ask it to `Repeat the riddle` and try your answer. Omit `--play` for a walkthrough with spoilers. For Russian, replace `mirror_en` with `mirror`.

Run `python scripts/package_mirror.py --language en` to build `dist/numen-mirror-en.zip`. Omit the language flag to build the original Russian archive.

## Set up with a coding agent

Open the repository root in your agent and ask it to run the sample or build a character. The [Numen skill](.claude/skills/numen/SKILL.md) is shared through a repository symlink. Keep symlinks enabled when cloning.

| Agent | Example request |
| --- | --- |
| [Codex](https://learn.chatgpt.com/docs/build-skills) | `$numen Set up the mirror and verify the offline sample.` |
| [Claude Code](https://code.claude.com/docs/en/skills) | `/numen Create a copy of the mirror with three new riddles and test it.` |
| [OpenCode](https://opencode.ai/docs/skills/) | `Load the numen skill and prepare a local text rehearsal.` |

[Local Qwen versus DeepSeek Flash](docs/lab.md#local-qwen-versus-deepseek-flash) covers 20 timed audio turns and 110 evaluation cases per model.

## Runtime inspector and experiments

![Runtime inspector showing a scripted Oracle session](docs/inspector.png)

[Dashboard, provider setup, semantic memory and measured results](docs/lab.md)

```sh
numen run --character characters/oracle --open-inspector
numen benchmark --runs 20 --warmup 1
numen eval
```

These examples use scripted replies. Choose `--profile local` for loopback inference. The optional `--profile deepseek` sends prompts and retrieved context to the cloud and uses `DEEPSEEK_API_KEY`. Local sessions never switch to the cloud automatically.

## Run the live mirror on macOS

The [Mac launcher](scripts/Numen-Mirror.command) runs the [Russian pack](characters/mirror/pack.yaml). The [English pack](characters/mirror_en/pack.yaml) has its own dialogue and riddles. To use it with a running local Qwen server, see [Stream a local model](#stream-a-local-model) and substitute `--character characters/mirror_en`.

### Setup and controls

The launcher starts [Qwen with llama.cpp](#stream-a-local-model) on port 18035. Close any earlier game using that port. For voice and video, install the `audio`, `vision` and `presentation` extras, [Whisper, Silero and Piper Dmitri](#provision-audio-on-a-fresh-checkout), plus [YuNet and SFace](docs/vision.md) for face detection and matching.

| Command | Mode |
| --- | --- |
| `scripts/Numen-Mirror.command` | Voice, camera and session-only face matching |
| `scripts/Numen-Mirror.command --no-recognition` | Voice and camera without face matching |
| `scripts/Numen-Mirror.command --inspect` | Live game with a separate operator dashboard showing state, timing and events without transcripts |
| `scripts/Numen-Mirror.command --rehearse` | Text with local Qwen, no camera or microphone. Type `/quit` to exit. |

Once Qwen loads, the mask opens. Allow microphone and camera access. The mirror asks for a name even before it sees a face. Press **F** for fullscreen and **C** for captions. Type `/camera-off` in the terminal to disable the camera or press **Ctrl-C** to end the game.

The Russian voice uses Aidar from [Silero v5.6](https://github.com/snakers4/silero-models#text-to-speech) locally. The terminal identifies the selected voice. If the model is missing or fails validation, the launcher warns you and tries Piper Dmitri. The [mirror demo](docs/mirror-demo.mp4) uses Aidar with the same voice effects as the live game.

### Guests, riddles and cats

For a personal greeting, approach the camera alone, wait for the mirror and introduce yourself. Return alone so the mirror can recognize you, resume an unfinished riddle or acknowledge an earlier win. Matching can be wrong. Face templates stay in RAM until the camera closes or the game exits. The launcher saves no faces, dialogue or progress to disk. Restart for a fresh game.

After introductions, guests can stand together. Use distinct names and take turns speaking after the mirror finishes. Leonid, Lyonya, Lyonik and Rudolf get the two chairs. Evgen and Evgeny complete a saying. Other guests cycle through three fairy-tale riddles. Names select public lines. The mirror applies an answer to the last question it asked. Reintroduce yourself or ask it to repeat the riddle in Russian to resume. If it mishears you, type your line in the terminal and press Return.

The mirror checks listed answers first and asks Qwen to judge other guesses by meaning. The model can make mistakes. The camera follows movement and looks for cats using [Apple Vision](docs/vision.md#object-reactions), with a center crop retry and NanoDet fallback. One confident sighting or two weaker ones trigger a warning. A photo works too. The mirror waits for ongoing speech to finish, completes its warning even if the cat disappears, then waits 15 seconds before reacting again.

## Try it

Use Python 3.12 and uv from the repository root. The first install needs access to the packages or a populated cache. After provisioning, the commands in the virtual environment work offline with no accounts, model weights or hardware devices.

```sh
uv sync --locked --extra test
source .venv/bin/activate
numen validate-character characters/oracle
numen run --character characters/oracle --profile mock --input text
```

Enter a line and press Return. Use `/quit`, EOF or Ctrl-C to exit. To change character, start a new session.

```sh
numen run --character characters/radio_operator --profile mock --input text
```

For a repeatable example, send two lines to the Oracle. The mock provider responds with the same two scripted Russian lines regardless of the input.

```sh
printf 'Who is there?\nI am listening.\n' | numen run --character characters/oracle
```

## Show the Oracle

[Watch the 12-second demo](docs/oracle-demo.mp4) or [see the rendered head](docs/oracle.png). With the quickstart environment active, try the public player display.

```sh
numen run --character characters/oracle --present head --open-screen
```

Type in the terminal after the browser opens. Press **F** for fullscreen, **1** for the animated mask, **2** for the rigged 3D head or **3** for captions alone. **D** toggles diagnostics. **C** toggles captions. Expression and gaze follow the character. Live mouth motion follows voice playback. Try the [silent animation loop](http://127.0.0.1:8047/?demo=1) while the default server is running to see the entire range without devices.

The [player guide](docs/presentation.md) covers the public-only display, voice and camera options, resolution, offline assets, WebSocket protocol, replay and browser checks. The screen is optional. Add `--present head --open-screen` to either public local model or voice command below to use it.

## Stream a local model

The default `mock` profile needs no server. The `local` profile connects to an OpenAI-compatible server on the same machine. Use one model at a time. If you already have a GGUF checkpoint and [llama.cpp](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md), use them in place. The following example matches the tested Local LLM folder layout. Skip the first block if that server is already running.

```sh
LLM="$HOME/Documents/Local LLM"
"$LLM/runtime/llama-server" --offline -m "$LLM/Qwen4-35B-A3B-Heretic-Q6_K.gguf" \
  -ngl all -c 16384 -np 1 --host 127.0.0.1 --port 18035 --alias qwen4 --reasoning off
```

In a second terminal from the Numen checkout, run the CLI or the optional smoke test.

```sh
source .venv/bin/activate
numen run --character characters/oracle --profile local --model qwen4 \
  --base-url http://127.0.0.1:18035/v1 --timings
NUMEN_TEST_LOCAL_LLM=1 NUMEN_MODEL=qwen4 NUMEN_BASE_URL=http://127.0.0.1:18035/v1 \
  pytest -q -s tests/hardware/test_local_llm.py
```

Use a trusted host. Both tested servers lack authentication, and the tested llama.cpp server warned of permissive CORS. Keep them bound to loopback, avoid untrusted browser pages and stop the server after play.

### Small Apple Silicon setup

For [MLX LM](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/SERVER.md), install the server in its own environment and download a checkpoint once. Skip provisioning if those files are already present.

```sh
uv venv --python 3.12 .tools/mlx
uv pip install --python .tools/mlx/bin/python mlx-lm==0.32.2 mlx==0.33.0
export HF_HUB_DISABLE_TELEMETRY=1
.tools/mlx/bin/hf download mlx-community/Qwen3-0.6B-4bit \
  --revision 73e3e38d981303bc594367cd910ea6eb48349da8 --local-dir .tools/small
```

Start a local server in one terminal. The server uses the checkpoint's chat template. Its `--chat-template` option accepts a trusted template string. Keep the server on a trusted host and bound to loopback. Its HTTP interface has no authentication. Leave remote code loading and prompt debug logging disabled.

```sh
HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 TRANSFORMERS_OFFLINE=1 \
  .tools/mlx/bin/mlx_lm.server --host 127.0.0.1 --port 8080 \
  --model "$PWD/.tools/small" --log-level WARNING
```

Use a second terminal in the project directory.

```sh
source .venv/bin/activate
numen run --character characters/oracle --profile local --timings
NUMEN_TEST_LOCAL_LLM=1 pytest -q -s tests/hardware/test_local_llm.py
```

`--model default_model` selects the server's loaded model. Use `--base-url http://127.0.0.1:8080/v1` to change the port. Only literal loopback endpoints and `localhost` mapped to IPv4 loopback are accepted. The client ignores environment proxies, refuses redirects and never downloads weights. The smoke test accepts `NUMEN_BASE_URL` and `NUMEN_MODEL`. Set [offline mode on the server](https://huggingface.co/docs/huggingface_hub/en/package_reference/environment_variables#hfhuboffline) too. A loopback URL alone cannot establish what a third-party service does with requests.

Thinking defaults off. `--thinking` requests it through the chat template on models that support it. Only answer content goes to the speech parser. `--max-tokens` can lower the pack's output budget. `--prompt-bytes` bounds UTF-8 message content before template expansion, default 8,192 bytes. This conservative check does not measure exact tokenizer usage. The local request deadline is 60 seconds. A failed provider stops the CLI with a redacted error. There is no cloud fallback. `--timings` writes first content and segment publication times in milliseconds to stderr.

The 0.6B profile is useful for setup. Check responses in character before using any model in play. The [0.6B model card](https://huggingface.co/mlx-community/Qwen3-0.6B-4bit) and local metadata for the tested [35B GGUF](https://huggingface.co/synthetic0x/Qwen4-35B-A3B-Heretic-GGUF) list Apache-2.0. [llama.cpp](https://github.com/ggml-org/llama.cpp) uses MIT. [MLX LM](https://github.com/ml-explore/mlx-lm) and [MLX](https://github.com/ml-explore/mlx) use MIT. Weights and server dependencies stay outside the runtime package.

## Speak with a character

Start the existing [local llama.cpp server](#stream-a-local-model) in another terminal. On the provisioned development Mac the audio extra and speech files already exist. Reuse them. Run in the project directory, with permission to use the microphone and speakers. Start with headphones.

```sh
source .venv/bin/activate
numen run --character characters/oracle --profile local --model qwen4 \
  --base-url http://127.0.0.1:18035/v1 --input voice --voice-mode ptt --timings
```

Press Return to start speaking and again to release. In English mode, try “Who are you?” Press Return while the character is speaking to interrupt. Ctrl-C closes the session. Use `--language en` for English or `--character characters/radio_operator` for the Russian radio voice. The default `mock` profile plays a scripted reply in the pack's original language. A local profile is needed for unscripted dialogue.

| `--voice-mode` | Behavior |
| --- | --- |
| `half` (default) | Automatically listen between responses. Discard mic input during synthesis and playback plus a 250 ms acoustic tail. |
| `ptt` | Return toggles transmission in a terminal. The microphone stays open. Only pressed frames and a silent endpoint reach recognition. |
| `duplex` | Experimental hands-free interruption. Compare microphone frames to recent output. Use headphones. Reflections can cause false interruptions and matching speech may be suppressed. |

The CLI treats speech as public. A shared microphone cannot verify identity. `--player` and `--faction` apply to typed input only. Overlapping speakers require human clarification. There is no raw audio recording. The optional introductions mode stores opted-in game dialogue. Use fictional dialogue. Avoid capture without consent. The CLI reports rejected responses immediately without displaying the text. If a device, speech backend or model fails, voice mode closes and the CLI offers typed fallback. It retains the current model profile. `--timings` prints the last turn's model and segment times on exit. It does not measure audible delay.

### Provision audio on a fresh checkout

The speech stack is optional. Install on Python 3.12 with a compatible PortAudio backend. The [dependency decision](docs/adr/0001-local-voice.md) covers native wheels and licensing. Download only missing [Whisper](https://k2-fsa.github.io/sherpa/onnx/pretrained_models/whisper/index.html) and [Piper](https://k2-fsa.github.io/sherpa/onnx/tts/all/Russian/vits-piper-ru_RU-dmitri-medium.html) assets. These commands never download a language model.

```sh
uv sync --locked --extra test --extra audio
mkdir -p .tools/voices
(
  set -e
  cd .tools/voices
  for name in sherpa-onnx-whisper-tiny vits-piper-ru_RU-dmitri-medium \
      vits-piper-ru_RU-denis-medium vits-piper-en_US-ljspeech-medium
  do
    if test -d "$name"; then continue; fi
    release=tts-models
    if test "$name" = sherpa-onnx-whisper-tiny; then release=asr-models; fi
    curl -fL -O "https://github.com/k2-fsa/sherpa-onnx/releases/download/$release/$name.tar.bz2"
    grep "  $name.tar.bz2$" ../../docs/voice-checksums.txt | shasum -a 256 -c -
    tar xjf "$name.tar.bz2"
  done
)
```

For the Russian mirror, install the [Silero v5.6 Russian model](https://github.com/snakers4/silero-models#text-to-speech) separately. Its [license](https://github.com/snakers4/silero-models/blob/master/LICENSE) limits use to noncommercial purposes. On Apple Silicon the audio extra includes the tested PyTorch build. The game verifies the model before loading its executable package. Gameplay never downloads weights.

```sh
uv sync --locked --extra test --extra audio --extra vision
(
  set -e
  cd .tools/voices
  if test ! -f v5_6_ru.pt; then
    curl -fL https://models.silero.ai/models/tts/ru/v5_6_ru.pt -o v5_6_ru.pt
  fi
  grep '  v5_6_ru.pt$' ../../docs/voice-checksums.txt | shasum -a 256 -c -
)
NUMEN_TEST_AIDAR=1 .venv/bin/pytest -q tests/hardware/test_audio_devices.py -k aidar
```

After provisioning, `uv sync --offline --locked --extra test --extra audio` works with a populated cache. Set `--audio-models DIR` to use another local root. The oracle uses Dmitri, the radio operator uses Denis and English uses LJSpeech. Override with `--piper-voice DIR` pointing to a trusted `vits-piper-NAME` folder containing `NAME.onnx`, `tokens.txt` and `espeak-ng-data`. Only the operator selects a filesystem path. Tune `--speed` (Piper only, 0.5–2), `--vad` (0–3), `--onset-ms` (40–500, default 100), `--endpoint-ms` (100–2000, default 440) and `--echo-threshold` (0–1, excluding zero, default 0.65).

### Verify voice

```sh
pytest -q tests/integration/test_voice.py
NUMEN_TEST_VOICE=1 pytest -q -s tests/hardware/test_audio_devices.py
NUMEN_TEST_VOICE_LLM=1 pytest -q -s tests/hardware/test_audio_devices.py -k local_voice_turn
```

The second command synthesizes and recognizes test phrases in memory. The third uses the local Qwen server on port 18035 with a fake sink. The separate command `NUMEN_TEST_AUDIO_DEVICES=1 pytest -q -s tests/hardware/test_audio_devices.py` **opens the default microphone and plays brief speech**. Use it only with consent. Device checks retain counts and timings.

For embedding, run one [VoiceSession](src/numen/voice.py) as an async context manager per runtime and call `await session.listen(frames)`. Its output task owns the action drain. Use `await session.flush()` for finite fixtures. [Audio providers](src/numen/providers/audio.py) exchange timestamped mono little-endian PCM16, 20 ms input frames at 16 kHz and phrase-level output at the voice sample rate. Raw frames stay outside the graph. Utterance IDs bind rolling and final transcripts. Output chunks carry the runtime turn ID and the envelope action ID as segment ID. A sink returns from `play` only on completion. `session.mouth` holds recent playback-clock amplitude events and `session.health` exposes redacted status. Integrate the existing `runtime.interrupt` or `speech.started` boundary for immediate revocation.

An embedded session defaults to an unknown audience. A change of listeners or an external interruption invalidates previously supplied permissions. Start a new session with freshly verified permissions to restore them. At capacity, a new onset still interrupts and drops the incoming utterance. Recognition times out after 20 seconds or 5 seconds from reading the endpoint. The timeout excludes language generation and playback.

## Camera and player identity

The camera and recognition are both off by default. See the [setup, consent and privacy guide](docs/vision.md) for anonymous gaze, manual ID, opt-in enrollment, check-in, revocation and camera shutdown. Always obtain permission before opening a camera. Ordinary camera tracking never compares faces. A match alone cannot authorize private speech.

[Prepare the Oracle before play](docs/vision.md#prepare-the-oracle-before-play) with the [local character editor](scripts/Prepare-Oracle.command). Add permitted portraits, a game name, backstory, relationship, custom greeting and optional riddle. The [play launcher](scripts/Numen-Introductions.command) uses the same game and enables [object tracking](docs/vision.md#object-reactions). Edit the [Oracle pack](characters/oracle/pack.yaml) to change what the Oracle says about cats and other objects. New grants expire after 365 days or at game end. Existing permissions keep their original deadlines.

For the simplest solo experience, [let the Oracle ask a visitor’s name](docs/vision.md#introduce-yourself-to-the-oracle). The [Mac launcher](scripts/Numen-Introductions.command) resumes the same game with local Qwen, voice, camera and 3D display. After an informed opt-in at entry, giving a name lets the Oracle remember the visitor and public conversation across restarts. The default lifetime is one year (365 days) from introduction or until [game end](scripts/End-Oracle-Game.command), whichever comes first. Only the current visitor may use the input.

For a controlled game area where everyone opts in, [automatic recognition on arrival](docs/vision.md#automatic-recognition-on-arrival) lets the Oracle greet a returning player by a public game name. Enroll each person with `--arrival-name`, then enable `--recognize-arrivals` with the same game database and session. Older check-in permissions stay separate. The pack field `persona.return_greeting` takes a line with one literal `{name}` placeholder. Public greetings respect the existing arrival delay, interruption rules and cooldown.

## Replay a live encounter

```sh
numen replay examples/encounter.jsonl --character characters/oracle
numen replay examples/encounter.jsonl --character characters/radio_operator
```

The [seven-event fixture](examples/encounter.jsonl) runs without devices, a model server or real-time waits. Compare the `tick` at two simulated seconds. The oracle initiates a greeting. The radio operator waits. At six seconds, `defer_output` leaves the reply to a spoken promise in the queue. The next `speech.started` interrupts it. Check that the interruption row contains no `speech.segment`. Departure clears the attention target.

Each JSON output row contains the event type, simulated time, state revision, affect, expression, attention target, proposal count and drained action types. These are semantic actions. The demo plays no audio. Pass `--db PATH --session ID` to retain the promise and disposition. Use a fresh session for each replay because input IDs are stable and duplicates are ignored.

Losing a speaking track or its confidence keeps the pending transcript public-only. Reusing a track ID without a matching verified identity clears the old binding.

Replay files are trusted game fixtures. Each line supplies `at_s` (nondecreasing seconds from 0 through 86400), `event_id`, `type`, `payload` and an optional trusted `audience`. The fixture clock starts at midnight UTC on 2026-12-18. Missing audience data means unknown. Keep real player data out of fixtures.

| Input | Payload and behavior |
| --- | --- |
| `presence.entered` | A temporary `track_id`, optional normalized `x` and `y` from −1 to 1, `confidence` from 0 to 1, and optional organizer-verified `participant_id`. |
| `attention.changed`, `presence.left` | Update an existing track's normalized position and confidence, or remove a track by ID. |
| `speech.started`, `speech.final` | Start listening with an optional `track_id`. Final input accepts `text`, `addressed` and `remember` like typed input. |
| `tick` | Empty object. Advance decay, gaze and the greeting decision using the injected monotonic clock. |
| `gm.command` | The trusted `command` is `pause` or `resume`. Pausing gates generation and discards queued proposals. |
| `world.changed` | A trusted `subject_id` and `outcome` of `promise.kept` or `promise.broken`. With a database, the game observation can produce a private relationship snapshot. Saying these words in dialogue cannot change trust. |

The pack's `behavior.proactive` switch enables greetings. The oracle waits for two seconds of stable occupancy, greets once per encounter, and enforces at least 60 seconds between greetings. A direct exchange counts as engagement. Configure `arrival_delay_seconds` and `greeting_cooldown_seconds` in the pack. The same graph handles direct dialogue and proactive greetings. Greetings omit dialogue history and private memories.

For an embedded runtime, schedule `runtime.run_timer(stop_event)` on the same asyncio loop as `handle`. Drain actions separately, set the stop event and await the timer before closing. It skips busy turns, full queues and settled empty scenes. Replay drives ticks explicitly. The basic `run` command defaults to typed input.

Use `await runtime.flush_reflection()` when a replay or test needs a deterministic boundary. Reflection is a bounded, low-priority rule for game-confirmed outcomes. It can skip work when a newer turn takes priority. No extra inference is involved.


## Keep a longer conversation in memory

For a verified solo text session, add `--rolling-summary --player guest1` to a local or DeepSeek run. Older exchanges become a private, session-only note using the selected model. See [limits, cost and paired tests](docs/lab.md#rolling-dialogue-summary).

## Remember a promise across restarts

Storage is opt-in. The following example creates a private temporary directory, starts the oracle twice and shows the organizer's session export.

```sh
D=$(mktemp -d)
DB="$D/demo.sqlite"
printf '/remember I promise to return the moonstone.\n/quit\n' | numen run --character characters/oracle --db "$DB" --session game --player a --faction order
printf 'What was my promise?\n/quit\n' | numen run --character characters/oracle --db "$DB" --session game --player a --faction order
numen session export --db "$DB" --session game
```

Expect revision 2 and one `player_claim` with visibility `private:a`. The mock restarts its script each time. The [restart test](tests/integration/test_scoped_memory.py) inspects the actual request to verify recall. An actual model may still answer incorrectly.

**Use only fictional data.** The terminal operator supplies the sole verified speaker and listener with `--player` and their verified memberships with repeated `--faction` arguments. Leave those flags off for unknown audiences. Never give a player access to organizer flags or exports. The local CLI assumes a trusted operator and provides no authentication.

- Only `/remember TEXT` requests durable storage of a claim. This requires `--db` and a known solo player. Ordinary addressed lines can stay in a four-line, in-process window for that speaker. A changed audience clears this window and invalidates queued and in-flight proposals. Use one process and event loop per live game so all handles observe the change. The runtime never saves generated proposals as confirmed dialogue.
- The database holds game records and turn receipts. A sibling `.checkpoints.sqlite` file holds LangGraph workflow metadata. Keep the directory private. Files are local and unencrypted. Exports include restricted records and must be protected separately.
- These organizer commands modify the example session. Deleting a subject removes records tagged with that player across all characters in the session, clears that session's checkpoints, and keeps other players' records and turn receipts. Reset clears all memories, receipts and checkpoints for the session. `session delete` is an alias for reset. Neither command edits packs, other games, backups or already exported copies.

```sh
numen session delete-subject --db "$DB" --session game --player a
numen session reset --db "$DB" --session game
```

## Lore and memory access

[Connect a LarpStack game](docs/larpstack.md) with local E5 search and per-character permissions for individual Markdown sections.

Declare UTF-8 Markdown or text files in `knowledge.sources`. The [oracle pack](characters/oracle/pack.yaml) shows `public`, `faction:order` and `gm_only`. The loader validates paths and skips loading GM text. Each file gets one access label. Never put restricted information in public persona fields or scripted replies.

The [policy](src/numen/policy.py) allows faction lore only when every listener is known and belongs to that faction. A private record additionally requires the matching owner as the only listener and current speaker. Retrieval filters by scope, visibility, confidence and expiry before ranking. Player text has no authority to change these rules.

For a durable runtime, use `async with Runtime.open(character, provider, session_id="game", db_path=Path("demo.sqlite")) as runtime`. Pass verified listener information separately with `await runtime.handle(event, audience=audience)`. The default audience is unknown. The equivalent of `/remember` is `remember=True` on the text payload. The [repository](src/numen/memory.py) supports explicit organizer or game records for world facts and relationship snapshots. Use opaque IDs and tag all relevant subjects for deletion.


## Make a character

Copy [the oracle directory](characters/oracle/pack.yaml), give the copy a new `id`, and edit its `pack.yaml`. Keep the existing structure and adapt the persona, opening and lore to the new language. For example, change the following fields in the copy.

```yaml
id: ferryman
display_name: Ferryman
language: en
mock_replies:
  - I have one oar. Which shore are you bound for?
  - The fare is a story. Begin.
```

Set `persona.opening` to the first line the character should say. The remaining scripted lines follow in order. Validate the new directory before running it. Only `speak` and `wait` are available. A wait-only pack stays silent. Asset and source paths must name existing files inside the pack, including after resolving symlinks. The runtime reads dialogue-eligible lore and only validates presentation asset paths.

The [Pydantic models](src/numen/config.py) define the supported subset of the specification. To inspect the schema, run `python -c 'import json; from numen.config import CharacterDefinition; print(json.dumps(CharacterDefinition.model_json_schema(), indent=2))'`.

## One turn

```mermaid
flowchart LR
    V[Anonymous camera tracking] --> A
    A[Text or semantic events] --> B[Runtime scope and duplicate check]
    B --> C
    subgraph LangGraph
        C[Ingest and update affect] --> D{Decide}
        D -->|Addressed and allowed| E[Filter context and generate]
        D -->|Idle| F[Validate]
        E --> F
    end
    E -->|Validated public segment| G[Record proposal]
    F --> J[Commit turn and buffered proposals]
    G --> K[Cancellable output]
    J --> K
    K --> H[Terminal or voice adapter]
    H --> L[Delivery receipts]
    H -.-> M[Public visual observer]
    M --> N[Browser mask, head or text]
    J -.-> I[Version-checked reflection]
```

- Create one `Runtime(character, provider, session_id=...)` per session and character. Call `await runtime.handle(event)` with a version 1 [Event](src/numen/contracts.py). Give each new event a unique ID. A `text.input` payload takes `text` and an optional `addressed` flag that defaults to true. A `tick` takes an empty object.
- Each new accepted event advances the state revision once. The result includes turn ID, revision, status and action IDs. Repeating a committed ID returns the original receipt without enqueuing anything. In-flight duplicates share the original outcome. An audience change during generation revokes output even on a duplicate. Status is `idle`, `rejected` or `proposed`. A proposal makes no claim about delivery.
- Inspect the latest node durations with `runtime.last_node_ms` or export Mermaid source with `runtime.graph.get_graph().draw_mermaid()`. Tracing is disabled for runtime turns.

## Stream and interrupt a turn

`runtime.actions()` drains once and finishes when empty. To consume public speech during generation, run `runtime.handle` as an asyncio task. Wait for `runtime.output.ready` or task completion, drain, then repeat until the task is done. The [terminal](src/numen/cli.py) demonstrates this pattern. Runtime owns the coordinator’s producer lifecycle. An independent producer must call `turn_id = output.begin(run_id)` before `await output.submit(action)` and `output.finish(turn_id)` when generation ends. Only the active run and turn can submit increasing sequence numbers. It prints a single line per turn and confirms each flushed segment. A terminal receipt only confirms a write to stdout.

- A `speech.segment` carries text, pack voice ID and bounded emotion. Sequence numbers increase within a turn across speech and presentation cues. Speech ends at sentence punctuation or a 240-character phrase cap. The parser limits a reply to 1,024 characters. A typed directive or `<emotion="joy">` can select joy, sadness, surprise or curiosity. Invalid emotion values become neutral. Unsupported markup, controls and incomplete tags can reject a response. No command execution is available. Public segments already delivered cannot be withdrawn.
- Await `runtime.interrupt("barge-in")` from the adapter, or send a `speech.started` event. Both revoke pending output immediately and request upstream cancellation. Process `speech.cancel` ahead of queued work, stop the matching turn and discard any asynchronous synthesis result for it. Respect the run and turn IDs across reconnects. Voice playback runs outside the graph.
- Send `await runtime.output.ack(DeliveryAck(turn_id=action.turn_id, action_id=action.action_id, status="segment.completed"))` only for confirmed completion. Import `DeliveryAck` from `numen.contracts`. Report `segment.started` and `segment.cancelled` with an optional exclusive `delivered_end` in Unicode code points from the start of that segment. Unknown progress stays unknown. Terminal receipts are idempotent. Inspect `runtime.output.receipts` for recent terminal reports or `runtime.memory.deliveries(runtime.scope, turn_id)` with a database.
- Drain and acknowledge regularly. The default limits are 64 queued actions and 64 speech segments awaiting acknowledgment. A full queue raises `BufferError`. A turn with any durable segment record will not be replayed. Recover from an interrupted response with a new event. The replay command discards simulated speech with a confirmed range of zero.
- A replacement [LLMProvider](src/numen/providers/llm.py) yields text or directive fragments. Requests carry run and turn IDs, persona instructions, user data, allowed intentions and an output token limit. Restricted lore, private memory, remembered input and recent dialogue require whole-turn validation and commit before publication. Unknown audiences receive public context only.

## Verify

```sh
pytest -q tests/unit/test_stream_parser.py tests/integration/test_delivery.py
pytest -q && ruff check .
```

See [project state](PROJECT_STATE.md) for evidence and limits, the [specification](docs/specs/numen-runtime-spec.en.md) for the design and the [plan](2026-12-18-numen-implementation-plan.en.md) for later increments.

The character packs contain project-authored text and the oracle opening supplied in the specification. The Oracle GLB is original procedural art. The browser bundle includes [Three.js under MIT](web/THREE-LICENSE.txt). The mirror demo uses the synthetic Aidar voice from Silero v5.6. The Oracle demo uses Piper Dmitri. No voice or language model weights are bundled. Installed package metadata lists MIT for LangGraph, langgraph-checkpoint-sqlite, LangSmith, Pydantic, PyYAML, pytest and Ruff, BSD-3-Clause for HTTPX, and Apache-2.0 for pytest-asyncio. Numen is released under the [MIT License](LICENSE). The full third-party distribution inventory is pending.
