# Numen project state

**Task 1 · P0 text runtime** — the first runnable slice. Work stops here. The next task is scoped knowledge and durable memory.

## Implemented

- Editable Python package and `numen` console entry point, Python 3.12 minor pin, uv lockfile and test extra.
- Versioned immutable Pydantic contracts and safe YAML loading. The oracle and radio operator have distinct personas, goals, scripts and voice metadata. Validation checks schema, affordances, affect bounds and paths including symlinks.
- Async serialized turns through a compiled LangGraph StateGraph. Ingest, decide, conditionally generate, validate, end. Tick and unaddressed events take the idle path. One injected provider request per speaking turn. Local node timing and Mermaid export.
- In-memory duplicate receipts and state revisions, a bounded FIFO for validated action envelopes and a text adapter. See the [quickstart and contracts](README.md).

## Decisions and limits

One runtime owns one session and character. A lock covers duplicate lookup through publication. Scope is checked before duplicate lookup. Receipts contain IDs and status, grow with unique events and disappear on exit. Every accepted distinct event advances revision, including idle events. There is no durable state, chat history, retrieval or permission system yet.

Presentation data stays out of the provider request. The CLI forces terminal output even when the pack declares audio-only presentation. The mock cycles scripted responses, captures requests in tests and disables capture in the CLI. It does not understand questions. LangSmith is present with LangGraph and used to disable tracing explicitly. No cloud adapter or automatic fallback is configured.

P0 buffers a single proposal, ignores typed directives and caps output independently of the requested token budget. No tokenizer, incremental output parser, delivery acknowledgement, retries, cancellation, device loops or reflection. No authentication, player tracking or private material should be used in this demo. No project license was supplied or selected.

## Verification record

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

### Clean installation from cache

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

## Continue development

1. Read the [spec](docs/specs/numen-runtime-spec.en.md) and [implementation plan](2026-12-18-numen-implementation-plan.en.md). Activate the environment and repeat the full test and lint command above.
2. Start Task 2 with its named tests in `tests/integration/test_scoped_memory.py` and `tests/unit/test_policy.py`. Confirm failures before adding code. Keep SQLite domain data separate from graph checkpoints. Filter by audience and scope before context assembly. Test restart, deletion, claims and injection.
3. Keep mock tests hardware-free. Run targeted and full suites, smoke-test the increment, record commands and limitations here, and commit only verified work.

| Pending task | Goal |
| --- | --- |
| 2 | Scoped knowledge, policy and durable memory |
| 3 | Affect, attention, initiative and reflection |
| 4 | Local streaming inference and cancellable delivery |
| 5 | Voice and interruption |
| 6 | Consent-scoped vision and identity |
| 7 | Replaceable digital presentation |
| 8 | Organizer controls, permitted game actions and reliability |
| 9 | Replay, evaluation, license inventory and field validation |
