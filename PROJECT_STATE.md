# Numen project state

**Task 4 · Local streaming inference and cancellable output** is the current slice on `numen-task-4`. Task 5 has not started. See the [README](README.md#stream-a-local-model) for setup, smoke tests, the local CLI and the output adapter contract.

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

## Continue development

1. Read this file, the [specification](docs/specs/numen-runtime-spec.en.md) and the [plan](2026-12-18-numen-implementation-plan.en.md). Sync the locked environment, activate it and rerun the verification commands. Reuse existing local model files.
2. Begin Task 5 only when requested. Write its fake-device tests first. Connect the playback adapter to the existing cancellation and acknowledgment contract. Keep capture, playback and synthesis outside the graph. Do not infer audible delivery from generated tokens.
3. Keep hardware tests opt-in, document actual results and commit the scoped increment.

| Pending task | Goal |
| --- | --- |
| 5 | Voice and interruption |
| 6 | Consent-scoped vision and identity |
| 7 | Replaceable digital presentation |
| 8 | Organizer controls, permitted game actions and reliability |
| 9 | Replay evaluation, license inventory and field validation |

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
