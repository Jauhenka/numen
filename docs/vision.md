# Camera and player identity

Both camera capture and recognition default to off. Keep them off outside a controlled game space. Offer manual play on equal terms. Use a trusted organizer terminal, a private local directory and fictional IDs. Never let players set organizer flags or see another player's data.

## Run without a camera

Use the [base setup](../README.md#try-it) and the mock profile. No vision packages or model files are needed.

```sh
D=$(mktemp -d)
DB="$D/game.sqlite"
numen run --character characters/oracle --db "$DB" --session winter --player p1
```

`--player p1` is the organizer's independent verification of the sole participant and typed speaker. Omit it for public play. Try `/remember I promised a moonstone` and `/quit`. Reopen the same session for recall. The mock follows a script. Use the [local profile](../README.md#stream-a-local-model) for free dialogue. Run `pytest -q tests/unit/test_identity.py tests/integration/test_encounter.py` for the deterministic demo with synthetic identities and real graph turns.

## Provision the optional CPU models

The development Mac already has the files in `.tools/vision`. On a new checkout, install the optional extra and fetch only missing assets. For voice too, add `--extra audio` to the sync command.

```sh
uv sync --locked --extra test --extra vision
mkdir -p .tools/vision
(
  set -e
  cd .tools/vision
  for asset in face_detection_yunet/face_detection_yunet_2023mar.onnx face_recognition_sface/face_recognition_sface_2021dec.onnx
  do
    file=${asset##*/}
    if ! test -f "$file"; then
      curl -fL -o "$file" "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/$asset"
    fi
  done
  shasum -a 256 -c ../../docs/vision-checksums.txt
)
NUMEN_TEST_VISION=1 pytest -q tests/hardware/test_camera.py
```

The test uses a blank image and synthetic landmarks. It never opens the camera. Runtime startup verifies [SHA-256](vision-checksums.txt) before loading either model from the operator directory (`--vision-models DIR`). No automatic model download. OpenCV's [CPU detector and recognizer APIs](https://docs.opencv.org/4.x/d0/dd4/tutorial_dnn_face.html) support the two separate paths below. The Zoo directories include the [YuNet MIT notice](https://github.com/opencv/opencv_zoo/blob/main/models/face_detection_yunet/LICENSE) and [SFace Apache 2.0 notice](https://github.com/opencv/opencv_zoo/blob/main/models/face_recognition_sface/LICENSE). Review the [wheel and native component notices](https://pypi.org/project/opencv-python-headless/) before distribution. No weights ship in Git.

## Anonymous presence

Obtain permission from everyone in the camera area before enabling it.

```sh
numen run --character characters/oracle --camera on
```

Add `--input voice --voice-mode ptt` for push-to-talk. The terminal reports camera status. Enter `/camera-off` in an interactive terminal in text or any voice mode. On macOS, the printed `kill -USR1 PID` command also disables capture during speech or automatic listening. Ctrl-C exits. A blocking native call can take time to return. Check the camera indicator. If capture fails, play continues with the remaining inputs.

Only temporary geometry reaches [tracking](../src/numen/providers/vision.py). No embedding model is loaded. A worker targets 20 Hz, resizes to at most 640 pixels wide and exposes the latest detections. Position changes within a normalized distance of 0.08 are coalesced. Nearest tracks can switch at crossings. Gaze, arrivals and departures never grant identity. The live camera CLI is public and excludes `--player`. The microphone is always public. When several people could have spoken, the character asks who spoke without retrieving memory or calling the LLM.

For embedding, pass a `VisionProvider` with an async `events()` generator to `runtime.watch_camera(provider)` on its own task. Emit only anonymous `presence.entered`, `attention.changed` and `presence.left` events scoped to the current game and character. Supply fresh track IDs. Drain output separately. Await `runtime.disable_camera()` and the watcher before closing. Inspect `runtime.camera_status` for failures.

## Attended, opt-in check-in

Use one consenting person at a time in a closed area. Explain comparisons with the game's enrolled templates, the expiry, withdrawal and the manual option. Confirm a pseudonym with the organizer independently. Keep bystanders out of view. The detector can miss faces. Do not run matching where consent is uncertain.

```sh
numen identity enroll --db "$DB" --session winter --player p1 --minutes 120
numen identity check --db "$DB" --session winter --player p1
numen run --character characters/oracle --db "$DB" --session winter --player p1 --check-in
```

Each command requires the participant to type `I CONSENT` on an interactive terminal before camera sampling. Look straight ahead in even light. Ctrl-C aborts. Enrollment stores three templates. The worker checks consent immediately before computing a template. Withdrawal or game end invalidates an unfinished enrollment. A cancelled prompt returns a nonzero exit code. Standalone check reports a match only for the claimed ID. `--check-in` repeats the check before a private typed session with a separately verified speaker. Access is rechecked before each typed turn. Close the terminal when the verified participant leaves. Matching cannot verify the speaker, determine roles, or secure an unattended terminal.

[IdentityStore](../src/numen/identity.py) accepts time-limited game and player consent. Check-in waits for three stable, high-confidence detections and spaces samples by at least 0.5 s. Multiple faces abort. A lost or displaced face after sampling also aborts. Matching compares normalized vectors by maximum cosine per player. Initial settings require 0.55 similarity, a 0.10 lead over the next player, and two consistent votes 0.25–2 s apart on one track. These settings are uncalibrated. There is no liveness or spoof detection. A miss or tie grants nothing. Use manual identification when uncertain.

## Automatic recognition on arrival

Use this only in a closed, attended area where **everyone who can enter has explicitly opted in**. The system cannot tell who has consented just by detecting a face. It will temporarily process any suitable solo face within view. Keep bystanders out. If consent is uncertain, disable the camera with `/camera-off` immediately. Use anonymous or manual play instead. No live comparison runs with `--camera on` alone.

Use the same private `DB` path and session throughout one game. Enroll people individually before starting play. Choose a different fictional ID and a distinct public name for each person. A name takes 1–32 letters with an optional internal hyphen. The named greeting is audible and may appear in captions. Never use confidential information as a game name.

```sh
numen identity enroll --db "$DB" --session winter --player p1 --arrival-name Луна
# Repeat for each consenting participant, then run with the local model server ready
numen run --character characters/oracle --db "$DB" --session winter \
  --camera on --recognize-arrivals --input voice --voice-mode ptt \
  --present head --open-screen --profile local --model qwen4 \
  --base-url http://127.0.0.1:18035/v1
```

1. The participant reviews the purpose, public name, storage and expiry and types `I CONSENT`. Face the camera alone in good light, close enough for a clear crop. Existing check-in grants remain check-in only. Re-enroll explicitly to add live recognition. Re-enrolling without `--arrival-name` replaces the live grant with ordinary check-in permission.
2. At launch the organizer confirms `ALL OPTED IN` before capture. For a local test without speech devices or a model server, omit the voice, profile, model and base URL arguments. This still opens the camera. The named greeting is authored in the pack and works with the mock profile.
3. Enter alone, look at the camera and wait quietly a few seconds. Terminal reports a match without printing an identifier in the diagnostic. The Oracle can say “Серебро помнит тебя, Луна. С чем ты возвращаешься?” in a joyful pose. The pack requires two seconds of stable presence. A prior greeting starts a 60-second cooldown. Leave the camera view completely before returning. A generic greeting can win if the match arrives too late. Talking first can suppress the greeting.
4. In Terminal press Return once to start talking and again to release. In the browser click the avatar and press **1**, **2** or **3** to change views. Matching never verifies the shared microphone or permits private or faction material.
5. Stop with Ctrl-C. Run `numen identity end --db "$DB" --session winter` at game end. Follow the [withdrawal instructions](#end-play-or-withdraw) to remove an individual. Use `/camera-off` before withdrawing consent during play.

The local YuNet/SFace worker checks eligibility before embedding. Sampling requires three stable detections, confidence at least 0.9 and a complete crop of at least 90 × 90 pixels. It samples at most twice per second. Multiple faces, missing or unstable tracks and unsuitable crops reset the vote. Two consistent solo votes must meet the existing threshold and margin. An unmatched probe is discarded. A live match expires after 1.25 seconds without fresh evidence. A change to the eligible roster, revocation, expiry or inability to verify permission disarms matching on recheck. Restart after confirming the area again. Detection can continue anonymously.

Only the consenting public alias is available for the greeting. No probe or identity token enters the dialogue prompt, character checkpoint or player protocol. The camera can miss people and matches can be wrong. The operator controls the area. There is no liveness check. A pending native operation may finish and already spoken words cannot be withdrawn.


## End play or withdraw

```sh
numen identity end --db "$DB" --session winter
numen identity revoke --db "$DB" --session winter --player p1
```

- Run `identity end` at game end. This deletes all templates in that game and preserves fictional records. Exiting a character allows another visit in the same game. Consent also expires after the specified interval (default 120 minutes, range 1–1440). Expired rows are ineligible and removed on the next identity-store access. There is no background janitor.
- Use `identity revoke` on withdrawal. It also removes tagged memories and relationships across the game's characters and clears game checkpoints. `session delete-subject` does the same. `session reset` or `session delete` clears the whole game including enrollment. Stop active play first. A conflicting SQLite writer can cause a busy error. Retry after it finishes and verify completion.
- The `.identity.sqlite` sidecar is separate, local, owner-only (0600 on POSIX) and unencrypted. Protect the directory, the account and the disk. Exclude it from sync and backups. Session export omits templates. No raw camera recordings, embeddings in diagnostics or cross-game searches. Deletion cannot recall prior exports, backups, already delivered speech or untagged mentions in arbitrary fiction.

## Optional physical checks

With all participants consenting, `NUMEN_CAMERA_CONSENT=detection pytest -q -s tests/hardware/test_camera.py` opens the camera for a 30-frame detection check. Only with a sole consenting volunteer in frame, `NUMEN_CAMERA_CONSENT=solo-match pytest -q tests/hardware/test_camera.py` takes one temporary reference and two subsequent probes in memory. Neither test records images or saves a participant template. Repeat controlled visits and consenting nonmatches under different light, distance, masks and motion before choosing venue settings. Record aggregate misses, wrong matches, ambiguous results and false accepts. No accuracy guarantee.
