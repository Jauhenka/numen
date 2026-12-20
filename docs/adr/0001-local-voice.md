# ADR 0001 · Local voice on the CPU

Accepted in Task 5 on an M1 Max with Python 3.12.

## Context and evidence

The operator already has a 35B GGUF served by llama.cpp. Keep the GPU available to it. The voice path must take mono PCM directly in memory, run offline and avoid blocking either the capture callback or the cognitive workflow.

The isolated [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx) 2.0.4 wheel with the converted Piper Dmitri model and bundled espeak-ng data returned a sample rate of zero and no samples. Its native diagnostic reported no phoneme frontend. In the same environment 1.12.40 generated 22,050 Hz audio with Dmitri, Denis and LJSpeech. Its int8 multilingual Whisper tiny recognizer decoded all three samples, with some word errors. The initial universal uv lock omitted the native core library and the Apple Silicon extension failed to load libonnxruntime. Adding an explicit, matching core pin fixed the install. This evidence concerns those builds, voices and host only.

## Decision

Use matching sherpa-onnx and sherpa-onnx-core 1.12.40 wheels in an optional audio extra. Keep model assets outside Git and resolve only operator-supplied local directories. Rolling Whisper runs on three CPU threads. Piper uses two threads, one phrase at a time. Each model admits one native call. A cancelled call can finish in the background and loses authorization to play. The adapter uses [WebRTC VAD](https://github.com/wiseman/py-webrtcvad) for 20 ms decisions and [sounddevice](https://python-sounddevice.readthedocs.io/en/latest/api/streams.html) for callback streams and the estimated DAC playback clock. Keep the graph independent of these choices.

### Russian mirror on macOS

The Russian mirror uses a checksum-pinned Silero v5.6 package with Aidar at 24 kHz on the CPU. Piper Dmitri remains available if the model cannot load. See the [setup and license notes](../../README.md#provision-audio-on-a-fresh-checkout).

During a stress test, a Python garbage collection lasting 52 ms interrupted the PortAudio playback clock for 39 ms without setting the underrun flag. The mirror now sends a complete in-memory segment to [AVAudioPlayerNode](https://developer.apple.com/documentation/avfaudio/avaudioplayernode) through PyObjC. The player clock drives mouth movement. Each segment has its own playback completion event, so stopping a line cannot complete the next one. PortAudio continues to handle microphone capture, other voices and fallback if the native output cannot open.

Run `NUMEN_TEST_MAC_OUTPUT=1 .venv/bin/pytest -q tests/hardware/test_mirror_output.py` to check playback during an event-loop stall and interruption. These tests open the default output device and play silence. They do not open the microphone.

## Consequences

No cloud credentials or resident speech service. The model installation adds several hundred MB outside the base environment. Recheck the native bindings, nonempty waveform, bilingual recognition and cancellation before updating either pin. The [Whisper weights](https://github.com/openai/whisper#license) are MIT. Sherpa-onnx is Apache-2.0. Sounddevice is MIT, webrtcvad-wheels includes MIT and WebRTC notices, and NumPy has BSD and bundled component notices. Piper archives include [eSpeak NG](https://github.com/espeak-ng/espeak-ng) data. Check its GPL terms and all model and dataset notices before redistributing a bundled build. The [Dmitri](https://huggingface.co/rhasspy/piper-voices/blob/main/ru/ru_RU/dmitri/medium/MODEL_CARD) and [Denis](https://huggingface.co/rhasspy/piper-voices/blob/main/ru/ru_RU/denis/medium/MODEL_CARD) cards list CC0 datasets and Lessac fine-tuning. [LJSpeech](https://huggingface.co/rhasspy/piper-voices/blob/main/en/en_US/ljspeech/medium/MODEL_CARD) lists a public-domain dataset. Dataset labels do not resolve all distribution rights.
