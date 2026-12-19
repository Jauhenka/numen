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
  for asset in face_detection_yunet/face_detection_yunet_2023mar.onnx face_recognition_sface/face_recognition_sface_2021dec.onnx object_detection_nanodet/object_detection_nanodet_2022nov.onnx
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

The test uses a blank image and synthetic landmarks. It never opens the camera. Runtime startup verifies [SHA-256](vision-checksums.txt) before loading each model from the operator directory (`--vision-models DIR`). No automatic model download. OpenCV's [CPU detector and recognizer APIs](https://docs.opencv.org/4.x/d0/dd4/tutorial_dnn_face.html) support the two separate paths below. The Zoo directories include the [YuNet MIT notice](https://github.com/opencv/opencv_zoo/blob/main/models/face_detection_yunet/LICENSE) and [SFace Apache 2.0 notice](https://github.com/opencv/opencv_zoo/blob/main/models/face_recognition_sface/LICENSE). Review the [wheel and native component notices](https://pypi.org/project/opencv-python-headless/) before distribution. No weights ship in Git.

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

## Prepare the Oracle before play

Stop the Oracle. Use [Prepare-Oracle.command](../scripts/Prepare-Oracle.command) on this Mac or run `numen identity prepare --db "$DB" --session mirror`. This opens a local Tk window and needs the vision extra, YuNet and SFace. The editor uses no camera, model server or network. The Mac launchers share the same game directory and session. Use a new private `NUMEN_GAME_DIR` with both launchers for a separate game.

1. Obtain the player's permission for this use of their portraits, local facial comparisons, public role, greetings and quest progress before selecting photos. Explain the one-year limit, possible misidentification, withdrawal and anonymous option. Ask separately about remembering public dialogue. Entry permission alone does not cover importing someone's photos.
2. Choose **1–8 JPEG or PNG photos**, up to 16 MiB each, showing only that player. Use bright, sharp portraits with a fully visible face, ideally including a look similar to the costume. Keep originals outside the repository. Numen reads each file in memory and leaves the source untouched. It requires one high-confidence face per photo, a complete crop at least 90 pixels across both dimensions after resizing, and consistent face vectors. A failed import saves no new profile.
3. Fill in the character. Use a unique ASCII ID such as `moon-1` for withdrawal. The spoken name accepts up to 32 letters including spaces and hyphens. Background takes up to 600 characters. Each other authored line takes up to 200. Use the language you want spoken. The optional greeting must contain `{name}` once. Leave it blank for a line based on the Oracle’s feelings. The Oracle shows joy for love, anger for hate, fear for fear and curiosity for neutral greetings.
4. For a riddle, fill all three quest fields. Leave them all blank for a character without a quest. Everything here must be safe to say in a public room, including the reward. Only check the permissions the player granted. Save, keep the ID and repeat for other players. Duplicate IDs, names and likely duplicate live matches are rejected. No automatic upgrade of an earlier check-in. To replace an enrollment, first [revoke it](#end-play-or-withdraw). This erases its history.
5. Close the editor, then start [Numen-Introductions.command](../scripts/Numen-Introductions.command). Follow the [launch steps](#play-on-this-mac). A prepared player can wait quietly for a greeting. One person at a time, with a clear view of their face. The two-second arrival delay and 60-second greeting cooldown still apply. An unrecognized person can decline a new introduction. Recognition can be wrong, particularly with masks, unusual lighting or makeup.

| Example field | Value |
| --- | --- |
| Spoken game name | Луна Севера |
| Oracle’s feeling | fear |
| Public backstory | Смотритель маяка. Однажды разбила волшебное зеркало. |
| Greeting | {name}… Ты снова здесь? Пощади моё стекло! |
| Offer and question | Назови ответ и узнаешь, где клад. Что бежит без ног? |
| Accepted answers | река \| вода |
| Spoken reward | Клад под старым дубом у маяка. |

Say **«Загадка»** or **“Riddle”** to request or repeat the offer, even during the greeting cooldown. Wait for it to finish. Try **«Ответ — река»** or simply **«Река»**. Use `|` for up to ten accepted alternatives. Matching ignores case, punctuation, extra whitespace and ё versus е. An explicit wrong answer starting with «Ответ» or “Answer” gets a retry cue. Other unmatched phrases go to normal conversation. The Oracle checks answers in code. The dialogue model receives public character details during an eligible solo turn. The configured answers and reward stay out of the prompt. Spoken answers and delivered rewards may subsequently appear in consented dialogue history. The model can still guess or invent information.

The offer and solution advance only after full delivery while the same player remains matched. Interruptions allow a retry. The solved state survives restarts. This is one spoken riddle per profile with no inventory or external effects. The profile and progress live beside the templates in the local owner-only, unencrypted identity database. No photos are saved by Numen. Withdrawal, game end, replacement, reset and expiry remove the linked records. No private or faction access follows from matching. Only use the controlled-area setup with the current visitor typing or using push-to-talk.

## Object reactions

The Mac play launcher enables `--objects` with `--camera on`. For an anonymous camera without facial comparisons or stored profiles, use `numen run --character characters/oracle --camera on --objects --present head --open-screen`. Ask everyone in view first. Stop both kinds of vision with `/camera-off`.

On macOS the `vision` extra includes PyObjC. At startup Numen asks [Apple Vision](https://developer.apple.com/documentation/vision/vnrecognizeanimalsrequest) which animals it can locate and uses it for matching character rules (currently cats and dogs). The terminal lists the active labels, e.g. `Apple Vision: cat` for the mirror. If the full frame misses a configured animal, Vision checks the central square once for missing labels. Gaze coordinates always refer to the original frame. Both passes count as one sighting. The images stay in memory on this Mac.

Other labels use NanoDet. It also handles animal labels on other platforms or if Apple Vision is unavailable or fails. A normal miss leaves Vision in charge of that label. The mirror only needs NanoDet as a fallback. The optional [OpenCV Zoo NanoDet Plus model](https://github.com/opencv/opencv_zoo/tree/main/models/object_detection_nanodet) uses the same camera worker as face detection. See the [upstream notice](https://github.com/opencv/opencv_zoo/blob/main/models/object_detection_nanodet/LICENSE) and [model setup](#provision-the-optional-cpu-models). Missing or failed object inference leaves face tracking available.

Edit `behavior.object_reactions` in the [Oracle pack](../characters/oracle/pack.yaml) before launch. Each rule selects a label, exact spoken line, expression, priority (1–10) and optional `cooldown_s`. The supplied pack reacts to cats, dogs, birds, knives, books and clocks. You can also add `cup` or `bottle` rules. A cat draws a joyful look and an observation about mirrors. A knife takes priority and frightens the Oracle. Test with pictures. Objects are theatrical cues only. False detections and missed objects are possible.

The detector samples at most once per 300 ms. By default two sightings scoring at least 0.45 activate one smoothed gaze target. A rule can also specify `single_frame_confidence` for a strong single sighting. The mirror uses 0.65 for a cat and holds one pending warning for four seconds (`hold_s`). If someone is speaking, the grace period restarts when speech ends. Losing the cat after the warning starts does not stop playback. The highest priority wins, with confidence breaking ties. A second without evidence clears the target. Speech and pause take priority. An idle graph tick can trigger an authored line once per continuous sighting, with an eight-second gap across objects and a default 60-second cooldown per class. A new run resets object attention. Objects never count as listeners, trigger biometric matching or enter player history. No images enter LangGraph. A picture or screen can also trigger recognition. Two objects of one kind can exchange focus.

To check locally without opening the camera, set `NUMEN_CAT_IMAGE` to the path of a cat photo and run `NUMEN_TEST_VISION=1 NUMEN_CAT_IMAGE="/path/to/cat.png" pytest -q tests/hardware/test_camera.py`. Leave `NUMEN_CAMERA_CONSENT` unset. On Mac add `NUMEN_TEST_APPLE_VISION=1` to exercise Vision with both characters. Add `NUMEN_TEST_VOICE=1` with the audio extra and Piper installed to check that the warning finishes after the photo disappears.


## Introduce yourself to the Oracle

This option replaces the separate check-in ceremony for a controlled, one-visitor-at-a-time game. The operator confirms the room setup once at launch. Players answer the character directly. Existing check-in and arrival-only grants do **not** enable dialogue storage.

Before anyone enters, explain how this room works and offer a route to play anonymously outside the matching area. For example, post this notice at the entrance.

> This room uses a camera to compare faces locally during play. Giving the Oracle a game name saves a face template, your game name and our conversation for up to one year (365 days) or until the game ends, whichever comes first. The Oracle may speak or display those words again. Recognition can be wrong. Please use fictional details. No audio or images are recorded. Ask the organizer to forget you or to play without the camera.

Update the duration if you change it. Use this mode only where everyone entering has knowingly opted in to comparison. A camera cannot establish permission. It can sample a bystander. Stop capture if the room becomes uncontrolled. A refusal to give a name means no new enrollment. Temporary comparisons continue in this room while the camera is on.

### Play on this Mac

With the audio, vision and presentation extras and local models provisioned, open [Numen-Introductions.command](../scripts/Numen-Introductions.command). It starts the existing llama.cpp server and opens the 3D avatar after confirmation. Stop the previous demo first. Defaults use the [local model layout](../README.md#stream-a-local-model). Override `NUMEN_LLM_HOME` or `NUMEN_GGUF` if needed.

1. The organizer types `ALL OPTED IN` once for that run. Keep other people away from the camera and microphone. Only the current visitor should use the input.
2. Enter alone and face the camera. Wait for the Oracle to finish asking your name. Press Return in Terminal, say “Меня зовут Луна” or your chosen game name, and press Return again. Keep facing the camera for another two seconds. A name can also be typed in text mode.
3. If the Oracle repeats the name, the introduction succeeded. Talk using Return to start and finish each utterance. Say “Нет, спасибо” instead of a name for anonymous conversation. An unclear answer can be declined. Leave the camera view completely before another visitor approaches.
4. Use `/camera-off` to disable capture, Ctrl-C to stop the runtime, and the same launcher to resume the game. Expiration continues while stopped. [End-Oracle-Game.command](../scripts/End-Oracle-Game.command) asks for `END GAME`, then clears the game's enrollments, cast profiles, quest progress and dialogue. Stop the runtime first.

The launchers use session `mirror` in `~/Library/Application Support/Numen/Oracle/game.sqlite`. Set `NUMEN_GAME_DIR` for a different private folder. Do not reuse an active game for a different group. The earlier demo's temporary game and its grants stay separate.

### Run from the CLI

Use the same database and session on restart. No roster is required at startup. This example runs a typed mock with camera tracking. The mock's scripted responses do not demonstrate free-form recall. Add the local model flags and `--input voice --voice-mode ptt` for spoken play. Continuous microphone modes are excluded from introductions.

```sh
mkdir -p "$HOME/Library/Application Support/Numen/Oracle"
DB="$HOME/Library/Application Support/Numen/Oracle/game.sqlite"
numen run --character characters/oracle --db "$DB" --session mirror \
  --camera on --introductions --present head --open-screen
# After stopping play, withdraw one enrollment with the ID printed at introduction
numen identity revoke --db "$DB" --session mirror --player "$PLAYER_ID"
# Or end this game
numen identity end --db "$DB" --session mirror
```

### What gets remembered

- The game requires a stable solo visit and a completed question. The next clear name within 30 seconds can start enrollment. The local parser accepts a single game name with an optional internal hyphen or a short Russian or English introduction. It rejects common refusals, questions and commands. It is a heuristic. Speech recognition errors or a name-like word can still result in an unwanted name. Use the printed player ID to revoke it. Matching names never merge players.
- The camera collects three fresh, mutually consistent face samples after the answer. No pre-answer probe is retained for registration. Losing the track, ambiguous votes, a second face, interruption or game maintenance can cancel the attempt. A new solo encounter can get an introduction question during the usual greeting cooldown. Recognized greetings keep the pack's cooldown.
- The protected local identity sidecar stores each enrolled visitor's public game conversation separately by character and enrollment. It includes the question, the accepted name response, subsequent submitted dialogue and confirmed character output. Failed or undelivered audio is not assumed to have been heard. Context is used only in this mode during an eligible visit. The prompt includes recent and lexically relevant older lines within a byte budget. It does not contain the face template or enrollment token. No private or faction authorization follows from being recognized.
- The operator must ensure that only the current visitor can use push-to-talk or typed input. Continuity checks cannot distinguish an off-camera speaker. The screen and speaker are public. Keep secrets out of these exchanges.
- `--introduction-minutes` sets a fixed lifetime of 1–525600 minutes from introduction, default 365 days. Restarting or speaking does not renew it. Expiration blocks access immediately on recheck. The running introduction monitor or the next identity-store access purges expired records. No process runs while Numen is closed. Changes to existing permissions can disarm recognition until the next launch. End, reset, replacement and revocation clear linked dialogue. Backups, previously heard speech and external recordings remain outside this process. Keep the private directory out of backups and sync. The ordinary game export omits this sidecar.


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

For an ordinary live enrollment, the greeting uses only the approved alias. A prepared character can also have a relationship and riddle. No probe or identity token enters the dialogue prompt, character checkpoint or player protocol. The camera can miss people and matches can be wrong. The operator controls the area. There is no liveness check. A pending native operation may finish and already spoken words cannot be withdrawn.


## End play or withdraw

```sh
numen identity end --db "$DB" --session winter
numen identity revoke --db "$DB" --session winter --player p1
```

- Run `identity end` at game end. This deletes all templates and their linked profiles, quests and dialogue in that game. Separately authored fictional records remain. Exiting a character allows another visit in the same game. Consent also expires after the specified interval (default 365 days, range 1–525600 minutes). Expired rows are ineligible and removed on the next identity-store access. There is no background janitor.
- Use `identity revoke` on withdrawal. It also removes tagged memories and relationships across the game's characters and clears game checkpoints. `session delete-subject` does the same. `session reset` or `session delete` clears the whole game including enrollment. Stop active play first. A conflicting SQLite writer can cause a busy error. Retry after it finishes and verify completion.
- The `.identity.sqlite` sidecar is separate, local, owner-only (0600 on POSIX) and unencrypted. Protect the directory, the account and the disk. Exclude it from sync and backups. Session export omits templates. No raw camera recordings, embeddings in diagnostics or cross-game searches. Deletion cannot recall prior exports, backups, already delivered speech or untagged mentions in arbitrary fiction.

## Optional physical checks

With all participants consenting, `NUMEN_CAMERA_CONSENT=detection pytest -q -s tests/hardware/test_camera.py` opens the camera for a 30-frame detection check. Only with a sole consenting volunteer in frame, `NUMEN_CAMERA_CONSENT=solo-match pytest -q tests/hardware/test_camera.py` takes one temporary reference and two subsequent probes in memory. Neither test records images or saves a participant template. Repeat controlled visits and consenting nonmatches under different light, distance, masks and motion before choosing venue settings. Record aggregate misses, wrong matches, ambiguous results and false accepts. No accuracy guarantee.
