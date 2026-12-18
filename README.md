# Numen

Numen runs fictional characters for live-action role-playing games. The text runtime lets you type to an oracle or a lighthouse radio operator. A real LangGraph turn chooses whether to answer. The mock provider cycles through the pack's Russian lines regardless of the question.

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

For a repeatable example, pipe two lines into the first command below.

```sh
printf 'Кто здесь?\nСлушаю.\n' | numen run --character characters/oracle
```

```text
Оракул> Кто потревожил мой покой?
Оракул> Ты просишь ответа. А чем скрепишь своё слово?
```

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

For an embedded runtime, schedule `runtime.run_timer(stop_event)` on the same asyncio loop as `handle`. Drain actions separately, set the stop event and await the timer before closing. It skips busy turns, full queues and settled empty scenes. Replay drives ticks explicitly. The basic `run` command remains a typed terminal.

Use `await runtime.flush_reflection()` when a replay or test needs a deterministic boundary. Reflection is a bounded, low-priority rule for game-confirmed outcomes. It can skip work when a newer turn takes priority. No extra inference is involved.


## Remember a promise across restarts

Storage is opt-in. The following example creates a private temporary directory, starts the oracle twice and shows the organizer's session export.

```sh
D=$(mktemp -d)
DB="$D/demo.sqlite"
printf '/remember I promise to return the moonstone.\n/quit\n' | numen run --character characters/oracle --db "$DB" --session game --player a --faction order
printf 'What was my promise?\n/quit\n' | numen run --character characters/oracle --db "$DB" --session game --player a --faction order
numen session export --db "$DB" --session game
```

Expect revision 2 and one `player_claim` with visibility `private:a`. The mock restarts its script each time. The [restart test](tests/integration/test_scoped_memory.py) inspects the actual request to verify recall. The text you hear or see from a future provider will depend on that provider.

**Use only fictional data.** The terminal operator supplies the sole verified speaker and listener with `--player` and their verified memberships with repeated `--faction` arguments. Leave those flags off for unknown audiences. Never give a player access to organizer flags or exports. The local CLI assumes a trusted operator and provides no authentication.

- Only `/remember TEXT` requests durable storage of a claim. This requires `--db` and a known solo player. Ordinary addressed lines can stay in a four-line, in-process window for that speaker. A changed audience clears this window and invalidates queued and in-flight proposals. Use one process and event loop per live game so all handles observe the change. The runtime never saves generated proposals as confirmed dialogue.
- The database holds game records and turn receipts. A sibling `.checkpoints.sqlite` file holds LangGraph workflow metadata. Keep the directory private. Files are local and unencrypted. Exports include restricted records and must be protected separately.
- These organizer commands modify the example session. Deleting a subject removes records tagged with that player across all characters in the session, clears that session's checkpoints, and keeps other players' records and turn receipts. Reset clears all memories, receipts and checkpoints for the session. `session delete` is an alias for reset. Neither command edits packs, other games, backups or already exported copies.

```sh
numen session delete-subject --db "$DB" --session game --player a
numen session reset --db "$DB" --session game
```

## Lore and memory access

Declare UTF-8 Markdown or text files in `knowledge.sources`. The [oracle pack](characters/oracle/pack.yaml) shows `public`, `faction:order` and `gm_only`. The loader validates paths and skips loading GM text. Each file gets one access label. Never put restricted information in public persona fields or scripted replies.

The [policy](src/numen/policy.py) allows faction lore only when every listener is known and belongs to that faction. A private record additionally requires the matching owner as the only listener and current speaker. Retrieval filters by scope, visibility, confidence and expiry before ranking. Player text has no authority to change these rules.

For a durable runtime, use `async with Runtime.open(character, provider, session_id="game", db_path=Path("demo.sqlite")) as runtime`. Pass verified listener information separately with `await runtime.handle(event, audience=audience)`. The default audience is unknown. The equivalent of `/remember` is `remember=True` on the text payload. The [repository](src/numen/memory.py) supports explicit organizer or game records for world facts and relationship snapshots. Use opaque IDs and tag all relevant subjects for deletion.


## Make a character

Copy [the oracle directory](characters/oracle/pack.yaml), give the copy a new `id`, and edit its `pack.yaml`. Keep the existing version, language, persona, behavior, knowledge and presentation sections. For example, change the following fields in the copy.

```yaml
id: ferryman
display_name: Паромщик
mock_replies:
  - У меня одно весло. Какой берег тебе нужен?
  - Платой будет история. Начинай.
```

Set `persona.opening` to the first line the character should say. The remaining scripted lines follow in order. Validate the new directory before running it. Only `speak` and `wait` are available. A wait-only pack stays silent. Asset and source paths must name existing files inside the pack, including after resolving symlinks. The runtime reads dialogue-eligible lore and only validates presentation asset paths.

The [Pydantic models](src/numen/config.py) define the supported subset of the specification. To inspect the schema, run `python -c 'import json; from numen.config import CharacterDefinition; print(json.dumps(CharacterDefinition.model_json_schema(), indent=2))'`.

## One turn

```mermaid
flowchart LR
    A[Text or semantic events] --> B[Runtime scope and duplicate check]
    B --> C
    subgraph LangGraph
        C[Ingest and update affect] --> D{Decide}
        D -->|Addressed and allowed| E[Filter context and generate]
        D -->|Idle| F[Validate]
        E --> F
    end
    F --> G[Commit state before queuing output]
    G --> H[Terminal or semantic adapter]
    G -.-> I[Version-checked reflection]
```

- Create one `Runtime(character, provider, session_id=...)` per session and character. Call `await runtime.handle(event)` with a version 1 [Event](src/numen/contracts.py). Give each new event a unique ID. A `text.input` payload takes `text` and an optional `addressed` flag that defaults to true. A `tick` takes an empty object.
- Each new accepted event advances the state revision once. The result includes turn ID, revision, status and action IDs. Repeating an ID returns the original receipt without enqueuing anything. Status is `idle`, `rejected` or `proposed`. A proposal makes no claim about delivery.
- Drain pending output with `async for action in runtime.actions()` after handling input. The iterator finishes when empty. The runtime emits at most one `speech.segment` per turn, with sequence 1, text and a voice ID. Optional expression and gaze actions follow in sequence. The terminal displays text for both packs. Drain before the 64-action queue fills or the next new event raises `BufferError` and can be retried.
- A replacement [LLMProvider](src/numen/providers/llm.py) yields text or inert directive fragments. Requests carry run and turn IDs, persona instructions, a separate user message, allowed intentions and the pack's token budget. The graph buffers at most 1,024 characters of output and rejects invalid replies. The mock has no tokenizer. Voice selection and display stay outside the graph.
- Inspect the latest node durations with `runtime.last_node_ms` or export Mermaid source with `runtime.graph.get_graph().draw_mermaid()`. Tracing is disabled for runtime turns.

## Verify

```sh
pytest -q tests/unit/test_affect.py tests/integration/test_proactivity.py
pytest -q && ruff check .
```

See [project state](PROJECT_STATE.md) for evidence and limits, the [specification](docs/specs/numen-runtime-spec.en.md) for the design and the [plan](2026-12-18-numen-implementation-plan.en.md) for later increments.

The two packs contain project-authored text and the oracle opening supplied in the specification. No external art, models or voice assets are bundled. Installed package metadata lists MIT for LangGraph, langgraph-checkpoint-sqlite, LangSmith, Pydantic, PyYAML, pytest and Ruff, and Apache-2.0 for pytest-asyncio. The project license and full distribution inventory are pending.
