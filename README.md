# Numen

Numen runs fictional characters for live-action role-playing games. This first slice lets you type to an oracle or a lighthouse radio operator. A real LangGraph turn chooses whether to answer. The mock provider cycles through the pack's Russian lines regardless of the question.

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

## Make a character

Copy [the oracle directory](characters/oracle/pack.yaml), give the copy a new `id`, and edit its `pack.yaml`. Keep the existing version, language, persona, behavior, knowledge and presentation sections. For example, change the following fields in the copy.

```yaml
id: ferryman
display_name: Паромщик
mock_replies:
  - У меня одно весло. Какой берег тебе нужен?
  - Платой будет история. Начинай.
```

Set `persona.opening` to the first line the character should say. The remaining scripted lines follow in order. Validate the new directory before running it. Only `speak` and `wait` are available. A wait-only pack stays silent. Asset and source paths must name existing files inside the pack, including after resolving symlinks. P0 checks these paths without consuming the files. Keep private material out of packs and dialogue.

The [Pydantic models](src/numen/config.py) define the supported subset of the specification. To inspect the schema, run `python -c 'import json; from numen.config import CharacterDefinition; print(json.dumps(CharacterDefinition.model_json_schema(), indent=2))'`.

## One turn

```mermaid
flowchart LR
    A[Text CLI] --> B[Runtime scope and duplicate check]
    B --> C
    subgraph LangGraph
        C[Ingest] --> D{Decide}
        D -->|Addressed and allowed| E[Generate]
        D -->|Idle| F[Validate]
        E --> F
    end
    F --> G[Runtime state and action queue]
    G --> H[Terminal]
```

- Create one `Runtime(character, provider, session_id=...)` per session and character. Call `await runtime.handle(event)` with a version 1 [Event](src/numen/contracts.py). Give each new event a unique ID. A `text.input` payload takes `text` and an optional `addressed` flag that defaults to true. A `tick` takes an empty object.
- Each new accepted event advances the state revision once. The result includes turn ID, revision, status and action IDs. Repeating an ID returns the original receipt without enqueuing anything. Status is `idle`, `rejected` or `proposed`. A proposal makes no claim about delivery.
- Drain pending output with `async for action in runtime.actions()` after handling input. The iterator finishes when empty. P0 emits at most one `speech.segment` per turn, with sequence 1, text and a voice ID. The terminal displays text for both packs. Drain before the 64-action queue fills or the next new event raises `BufferError` and can be retried.
- A replacement [LLMProvider](src/numen/providers/llm.py) yields text or inert directive fragments. Requests carry run and turn IDs, persona instructions, a separate user message, allowed intentions and the pack's token budget. The graph buffers at most 1,024 characters of output and rejects invalid replies. The mock has no tokenizer. Voice selection and display stay outside the graph.
- Inspect the latest node durations with `runtime.last_node_ms` or export Mermaid source with `runtime.graph.get_graph().draw_mermaid()`. Tracing is disabled for runtime turns.

## Verify

```sh
pytest -q tests/integration/test_text_agent.py
pytest -q && ruff check .
```

See [project state](PROJECT_STATE.md) for evidence and limits, the [specification](docs/specs/numen-runtime-spec.en.md) for the design and the [plan](2026-12-18-numen-implementation-plan.en.md) for later increments.

The two packs contain project-authored text and the oracle opening supplied in the specification. No external art, models or voice assets are bundled. Installed package metadata lists MIT for LangGraph, LangSmith, Pydantic, PyYAML, pytest and Ruff, and Apache-2.0 for pytest-asyncio. The project license and full distribution inventory are pending.
