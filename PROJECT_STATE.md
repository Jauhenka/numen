# Numen project state

**Task 2 · Scoped knowledge and durable memory** is the current slice on `numen-task-2`. Task 3 has not started. See the [README](README.md) for the runnable demo.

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

## Continue development

1. Read this file, the [specification](docs/specs/numen-runtime-spec.en.md) and the [implementation plan](2026-12-18-numen-implementation-plan.en.md). Use `uv sync --locked --extra test`, activate the environment and repeat the full test and lint command.
2. Start Task 3 only when requested. Write its named tests in `tests/unit/test_affect.py` and `tests/integration/test_proactivity.py` and confirm failures. Use a fake clock. Keep affect and reflection updates version-safe and preserve the Task 2 access boundary.
3. Run targeted and full suites, smoke-test the increment, record evidence and limitations here, and commit verified changes.

| Pending task | Goal |
| --- | --- |
| 3 | Affect, attention, initiative and reflection |
| 4 | Local streaming inference and cancellable delivery |
| 5 | Voice and interruption |
| 6 | Consent-scoped vision and identity |
| 7 | Replaceable digital presentation |
| 8 | Organizer controls, permitted game actions and reliability |
| 9 | Replay, evaluation, license inventory and field validation |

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
