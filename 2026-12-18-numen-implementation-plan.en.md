# Numen Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build an offline-capable, realtime, configurable character runtime for LARP, with a working single-character demo and replaceable modalities.

**Architecture:** Three loops: independent asynchronous reflex/media control, serialized LangGraph cognitive turns, and low-priority reflection. A typed event/action boundary and scoped local persistence decouple the character from any specific presentation or physical object.

**Tech Stack:** Python 3.11+, LangGraph, asyncio, Pydantic v2, SQLite, pytest/pytest-asyncio, ruff; local quantized LLM, local STT/TTS, camera adapter, FastAPI/WebSocket and a browser presentation client.

**Spec:** `docs/specs/numen-runtime-spec.en.md` (place the supplied specification there before starting).

## Global Constraints
- Python 3.11+; pin a tested supported minor version and lock dependencies.
- Primary target: macOS ARM64, M1 Max, 64 GB unified memory; platform-independent mock tests on CI.
- No cloud dependency in the standard offline profile; no silent cloud fallback, telemetry off by default.
- No projector, physical enclosure, optics, arbitrary device actuation or mandatory multi-agent infrastructure.
- Audio callbacks, frame loops and barge-in stay outside LangGraph; one serialized mutable-state turn per character; one main LLM call for ordinary dialogue.
- No unauthorized biometric collection, real-world sensitive-trait inference, raw audio/video recording or raw biometric logs.
- Keep fictional access control deterministic; unknown/mixed audience uses intersection and unknown is public only. GM-only lore never enters speech context.
- Original or licensed assets only; no model weights, credentials or actual player biometrics in Git.
- Every phase has mocked automated tests and a small running demo. Hardware-dependent integrations must be separately tested and honestly marked pending when no hardware is available.
- Performance targets are hypotheses, not achieved claims: P50 <=1.5 s and P95 <=3 s to audible output; P95 <=250 ms interruption, 30 FPS, <=55 GB peak, 8h soak.
- Do not implement all phases at once. Commit working vertical slices; document decisions, evidence, remaining work. Keep `PROJECT_STATE.md` current after each task.

## Review Focus
- Chunk/message arriving after interruption or reconnect must not restart speech.
- Unknown or multiple people present must not disclose player-private or faction-only lore.
- Crash/restart after delivery but before a recorded graph transition must not replay speech/tools.
- A newly arriving unknown player or camera dropout must not overwrite the last recognized person's relationship.
- An untrusted dialogue/pack asset path must not cross a trust boundary even if the LLM suggests it.

## Repository map

```
pyproject.toml                  # dependencies/extras, CLI, tool settings
src/numen/
  contracts.py                 # validated Event, ActionEnvelope, DeliveryAck, scoped IDs
  config.py                    # CharacterDefinition, RuntimeConfig, pack loader
  state.py                     # graph state, affect, encounter and relationships
  graph.py                     # compiled cognitive StateGraph and node definitions
  runtime.py                   # serialized event scheduling, lifecycle/cancellation
  policy.py                    # deterministic audience, capabilities, access checks
  memory.py                    # SQLite domain data, scoped retrieval and reset/deletion
  knowledge.py                 # pack lore ingestion and retrieval
  reflection.py                # bounded version-safe consolidation and initiatives
  providers/
    llm.py                     # protocol and fake/real local streaming adapter
    audio.py                   # STT, TTS, VAD and media adapter protocols/implementations
    vision.py                  # ephemeral tracks, opt-in identity adapter
  output.py                    # action stream, playback acknowledgements, barge-in
  tools.py                     # policy-gated game actions and receipts
  server.py                    # local control and presentation API
  cli.py                       # validate-character, run, session management, benchmark
  telemetry.py                 # local structured metrics and health
characters/oracle/             # pack.yaml, lore, original/licensed assets
characters/radio_operator/
web/                           # fullscreen simple face, renderer, terminal and GM UI
tests/
  unit/
  integration/
  replay/
  hardware/                    # opt-in, excluded by default
benchmarks/                    # replay scenarios, measurement scripts, results schema
docs/specs/
docs/superpowers/plans/
docs/adr/                       # decisions and compatibility findings
README.md
PROJECT_STATE.md
```

Prefer focused modules; split provider implementations into files if needed. This map defines ownership, not a requirement to create empty directories up front. Do not introduce stubs that silently return success.

## Execution rules

For each task: write the named failing tests first; run them and confirm they fail for the feature's absence, implement the stated interface, run targeted and full suites, and commit. For fresh repository scaffolding, install editable package with test extras first. Record exact commands/outcomes in PROJECT_STATE.md. Use fake clock, scripted event IDs and fake providers so tests are not timing-flaky. Real model/audio/camera tests require explicit opt-in, separate report. Use code review plus manual smoke test before marking a phase done. If an API/version mismatch blocks a proposed component, make a focused spike, choose the smallest working alternative, and write an ADR instead of faking a result.

## Task 1 — P0: bootstrap and runnable text agent

**Files:** pyproject.toml, src/numen/{contracts,config,state,graph,runtime,cli}.py, src/numen/providers/llm.py, characters/{oracle,radio_operator}/pack.yaml, tests/integration/test_text_agent.py, README.md, PROJECT_STATE.md.

**Interfaces produced:** `load_character(path: Path) -> CharacterDefinition`; `Event`, `ActionEnvelope` and `CharacterState`; `LLMProvider.stream(request: LLMRequest) -> AsyncIterator[LLMChunk]` (protocol); `build_graph(deps: GraphDeps) -> CompiledStateGraph`; `Runtime.handle(event: Event) -> TurnResult` (async); `Runtime.actions() -> AsyncIterator[ActionEnvelope]`. Define LLMRequest with bounded role messages, allowed typed actions, output budget and run/turn IDs; LLMChunk as text or typed directive fragment, not arbitrary executable content. TurnResult contains turn ID, status, state revision and action IDs. Fake provider produces scripted chunks, records request count.

- [ ] Scaffold package, locked test environment and CLI entry point `numen`. Write tests:
  - `test_text_turn_routes_through_graph`: scripted response produces one speech action sequence for an addressed event; exactly one model request and a state revision increment.
  - `test_irrelevant_tick_does_not_call_llm`: zero requests, zero speech actions.
  - `test_duplicate_event_is_not_dispatched_twice`: same event_id results in one model request and one turn.
  - `test_switch_character_pack_changes_context`: oracle and radio pack give distinct ID/persona in fake model's captured request, no changed graph code.
  - `test_pack_path_cannot_escape`: asset/lore path `../private.txt` rejected (including resolved symlink escapes).
- [ ] Run `pytest -q tests/integration/test_text_agent.py`; confirm red.
- [ ] Implement contracts and runtime, real LangGraph graph with ingest → decide → generate → validate → end. CLI `numen validate-character characters/oracle` and `numen run --character characters/oracle --profile mock --input text` support interactive typed turns, actions and clean exit. Fresh packs must validate.
- [ ] Run targeted tests + `pytest -q && ruff check .`; manually run both CLI personas.
- [ ] Commit `feat: bootstrap LangGraph character runtime`; update project state.

## Task 2 — P1: knowledge, state, privacy and durable memory

**Files:** memory.py, knowledge.py, policy.py, state.py, graph.py, characters/*/lore/, tests/integration/test_scoped_memory.py, tests/unit/test_policy.py.

**Consumes:** CharacterDefinition, Event, Runtime and graph from Task 1.
**Produces:** `Audience` (known IDs, verified roles, unknown flag); `Policy.allowed_visibility(audience: Audience, visibility: str) -> bool`; `MemoryRepository.retrieve(scope: MemoryScope, query: str, audience: Audience, limit: int) -> list[MemoryRecord]`; `record(memory: MemoryRecord) -> None`; `delete_subject(session_id: str, subject_id: str) -> None`; `KnowledgeIndex.search(character_id: str, query: str, audience: Audience, limit: int) -> list[LoreChunk]`. MemoryScope includes session + character + optional subject; all persistent mutations carry unique source/event identity and provenance. Introduce real SQLite LangGraph checkpointer and domain storage.

- [ ] Write `test_unknown_audience_public_only`, `test_mixed_audience_intersection` (one allowed, one unknown => neither restricted lore nor private memory exposed to fake LLM request); `test_gm_only_never_in_dialogue`; `test_memory_persists_across_restart` (A's promise survives recreation from same DB); `test_character_and_session_isolation` (other character/session cannot retrieve it); `test_claim_is_not_world_fact`; `test_delete_subject_erases_retrievable_identity` (including scoped checkpoints, not just FTS index); `test_prompt_injection_cannot_change_permissions`.
- [ ] Confirm failures: `pytest -q tests/integration/test_scoped_memory.py tests/unit/test_policy.py`.
- [ ] Implement scoped memory/knowledge ingestion and explicit policy before context assembly; deterministic lexical search, bounded prompt, relationship and world provenance, stable thread IDs, idempotent updates, session management CLI. Validate all supplied visibility labels; default deny unrecognized ones. Treat unknown ownership/recipient as public only.
- [ ] Run tests and restart CLI manually against temporary SQLite paths; inspect captured model context for absence of secrets.
- [ ] Commit `feat: scoped knowledge and durable character memory`.

## Task 3 — P1/P3: affect, attention, proactive behavior and reflection

**Files:** state.py, reflection.py, runtime.py, graph.py, tests/unit/test_affect.py, tests/integration/test_proactivity.py.

**Consumes:** prior runtime, memory, graph and typed audience.
**Produces:** `Affect` with bounded VAD coordinates; `update_affect(prior: Affect, cue: AffectCue, elapsed_s: float, baseline: Affect) -> Affect`; `should_initiate(state: CharacterState, event: Event, now: float) -> bool`; `apply_reflection(proposal: ReflectionProposal, expected_revision: int) -> bool` on runtime (serialized, stale proposal false).

- [ ] Test `test_affect_clamps_and_decays` (valence -1..1, arousal/dominance 0..1, converges to baseline); `test_event_reaction_without_llm`; `test_proactive_once_per_encounter` (60 s configured cooldown, no repeat); `test_proactive_does_not_interrupt_human`; `test_pause_disables_initiative`; `test_stale_reflection_does_not_overwrite_turn`; `test_unknown_presence_does_not_replace_known_identity`.
- [ ] Run `pytest -q tests/unit/test_affect.py tests/integration/test_proactivity.py`; confirm red.
- [ ] Implement deterministic cues, continuous idle/attention updates, fake-clock timer, bounded proactive events that re-use cognitive graph. Add low-priority consolidation of sourced candidate memories, no mandatory extra LLM call in ordinary turn; relationship deltas bounded and version-safe.
- [ ] Run targeted/full suite; CLI replay with arrival, spoken promise, interruption and departure events.
- [ ] Commit `feat: persistent affect and proactive character behavior`.

## Task 4 — P2: local streaming LLM and safe output coordinator

**Files:** providers/llm.py, output.py, graph.py, runtime.py, telemetry.py, tests/unit/test_stream_parser.py, tests/integration/test_delivery.py, tests/hardware/test_local_llm.py.

**Produces:** real local provider implementing Task 1 contract; `OutputCoordinator.submit(action: ActionEnvelope) -> None`, `cancel(turn_id: str) -> None`, `ack(receipt: DeliveryAck) -> None` (async); `DeliveryAck` tracks actual delivered segment/partial range; `Runtime.interrupt(reason: str) -> None` async.

- [ ] Test `test_split_directive_never_spoken` (fragmented markup parsed and invalid cue becomes neutral); `test_first_segment_precedes_final_chunk` (synchronized fake stream); `test_restricted_turn_is_buffered_or_not_retrieved`; `test_barge_in_drops_late_chunks`; `test_partial_delivery_only_is_recorded`; `test_restart_does_not_replay_confirmed_or_uncertain_audio`; `test_offline_profile_rejects_external_provider`.
- [ ] Run `pytest -q tests/unit/test_stream_parser.py tests/integration/test_delivery.py`; confirm red.
- [ ] Implement local OpenAI-compatible or native server adapter after verifying streaming/cancellation on a real candidate (MLX or llama.cpp); enforce loopback default, configurable model, template/limits, bounded queues and cancellation epochs, no implicit remote calls. Parse incremental validated speech, buffer sensitive cases, record delivered vs intended separately; replay uses receipts, never raw output. Record TTFT and segment timings.
- [ ] Run targeted/full tests. On Mac, opt-in smoke with a small model first, then actual quantized Qwen 35B-A3B candidate; record version, memory, speed and cancellation behavior. If hardware not available, mark real smoke pending, don't claim it passed.
- [ ] Commit `feat: local streaming inference and cancellable output`.

## Task 5 — P2: actual voice pipeline

**Files:** providers/audio.py, output.py, runtime.py, cli.py, tests/integration/test_voice.py, tests/hardware/test_audio_devices.py.

**Produces:** `SpeechRecognizer.transcribe(audio_stream) -> AsyncIterator[Transcript]`; `SpeechSynthesizer.synthesize(segment: SpeechSegment) -> AsyncIterator[AudioChunk]`; `AudioSink.play(chunk: AudioChunk) -> None` async, `AudioSink.stop(turn_id: str) -> None` async; all stream messages carry turn/segment IDs or utterance ID and timestamps. Fake sink supports deterministic playback acks.

- [ ] Test `test_partial_transcript_not_committed`; `test_final_speech_produces_audio`; `test_new_speech_stops_active_sink_and_ignores_stale_audio`; `test_self_echo_does_not_start_turn` using injected echo/reference classification; `test_microphone_disconnect_text_fallback`; `test_tts_failure_health_without_false_delivery`.
- [ ] Run `pytest -q tests/integration/test_voice.py`; confirm red.
- [ ] Implement real mic capture, local VAD/STT (initial Whisper path), one verified CPU-compatible Russian TTS, timed playback and mouth timing events, push-to-talk fallback, endpointing, bounded queue, configurable full duplex/echo handling. No cloud API. Voice-only CLI demo.
- [ ] Run suite; manually demonstrate on target Mac with Russian/English, interruption, background noise and own-speaker echo; record unresolved acoustic limitations. Try expressive TTS only as optional follow-up if resource budget permits.
- [ ] Commit `feat: realtime local speech interaction`.

## Task 6 — P3: consent-scoped vision and social identity

**Files:** providers/vision.py, runtime.py, memory.py, policy.py, cli.py, tests/unit/test_identity.py, tests/integration/test_encounter.py, tests/hardware/test_camera.py.

**Produces:** `VisionProvider.events() -> AsyncIterator[Event]`; `IdentityStore.enroll(session_id: str, player_id: str, consent: ConsentRecord, templates: list[Embedding]) -> None`; `recognize(session_id: str, embedding: Embedding) -> IdentityMatch`; `revoke(session_id: str, player_id: str) -> None`. Protocol returns unknown/ambiguous when threshold, margin, temporal consistency or consent insufficient; do not log templates. Camera adapter does not retain unknown/non-consenting face embeddings.

- [ ] Test `test_enrollment_requires_valid_consent`; `test_ambiguous_match_returns_unknown`; `test_unknown_track_not_persisted`; `test_revoke_removes_templates_and_related_identity_artifacts`; `test_cross_session_match_forbidden`; `test_camera_dropout_preserves_voice`; `test_multi_speaker_uncertainty_asks_identity`.
- [ ] Run `pytest -q tests/unit/test_identity.py tests/integration/test_encounter.py`; confirm red.
- [ ] Implement ephemeral tracking, throttled stable face embeddings using verified local model, protected session-scoped enrollment storage, opt-in/manual ID path, consent expiration, camera-off switch, attention integration. Do not infer speaker solely from face or identify passersby. Default identity disabled, no raw video retained.
- [ ] Run deterministic tests with synthetic vectors; on Mac only use consenting test participant(s), document detection/recognition errors, calibration and lighting limitations.
- [ ] Commit `feat: consent-scoped presence and player identity`.

## Task 7 — P4: presentation clients and visual character

**Files:** server.py, output.py, web/, characters/*/assets/, tests/integration/test_presentation_contract.py, README.md.

**Produces:** WebSocket action stream with handshake/schema version, run/turn/sequence IDs, snapshot on reconnect; separate audio playback single owner. Presentation client applies expression, gaze, visemes, text/status and cancels obsolete turns. Use original/licensed 3D character asset with declared morph target mapping; optional Unity alternative requires ADR.

- [ ] Test `test_reconnect_does_not_replay_stale_audio`; `test_presentation_cancel_resets_mouth`; `test_terminal_and_face_consume_same_stream`; `test_audio_only_needs_no_renderer`; `test_unknown_schema_rejected`.
- [ ] Run `pytest -q tests/integration/test_presentation_contract.py`; confirm red; add browser automation tests where supported.
- [ ] Implement simple fullscreen face and terminal first, then a rigged 3D head in browser (e.g. Three.js GLB/VRM), visible idle animation, gaze, affect, speaking mouth aligned with playback clock; debug overlay separate from clean game output. Cap 30 FPS. Keep personality and memory unaffected by switching embodiment.
- [ ] Run core tests and manual browser smoke with both fixture packs, actual silence/speech/interrupt transitions, check 3D motion and frames visually. Record hardware FPS and known limits when available.
- [ ] Commit `feat: replaceable realtime embodiments`.

## Task 8 — P5: GM controls, permissioned fictional actions and reliability

**Files:** tools.py, policy.py, server.py, runtime.py, web/GM UI, tests/integration/test_tools_and_controls.py.

**Produces:** `ToolGateway.execute(request: ToolRequest, context: ToolContext) -> ToolReceipt` async; `Runtime.command(command: GMCommand) -> CommandReceipt` async. Explicit pause, resume, mute, stop, camera disable, identify, inject_world_event, set_allowed_fact, export, delete/reset session. Local admin only; no player WS access.

- [ ] Test `test_replayed_tool_has_one_effect`; `test_crash_after_tool_write_uses_receipt` (quest flag transaction and receipt atomic); `test_model_cannot_execute_unlisted_tool`; `test_player_cannot_send_gm_command`; `test_mute_preempts_backlog`; `test_queue_overload_drops_low_priority_not_stop`; `test_shutdown_closes_resources`; `test_gm_approval_required_when_pack_requests_it`.
- [ ] Run `pytest -q tests/integration/test_tools_and_controls.py`; confirm red.
- [ ] Implement simulated quest flag, idempotent transaction/receipt, optional LangGraph approval interrupt with explicit resume/revalidated authority, CLI and minimal local GM panel. No actual external or OS actions. Add recoverable provider health, timeouts, retry limits, in-character idle fallback, privacy operations and local audit.
- [ ] Run tests, exercise GM kill/mute during speech, restart test and pack reset/export/delete with test data.
- [ ] Commit `feat: organizer controls and permissioned game actions`.

## Task 9 — P5: reproducible evaluation and field-ready v0.1

**Files:** benchmarks/, tests/replay/, telemetry.py, README.md, docs/adr/, PROJECT_STATE.md.

**Produces:** `numen benchmark --scenario <file> --profile <profile> --output <report.json>`; JSON report includes measured vs pending, configuration, sample count, P50/P95, memory and render information, per-stage timings, errors and limitations; no external services in offline profile.

- [ ] Write deterministic replay tests for acceptance story: A promise, B interruption, unknown audience, private lore, conflicting player claim, restart, new arrival/greeting, disabled camera, disconnected TTS/model, GM mute and radio embodiment. Assert actual delivered output/receipts and state transitions, not only fake provider responses. `test_report_never_marks_unmeasured_metric_passed`; `test_offline_does_not_make_external_requests` with instrumented transport and loopback allowance; `test_benchmark_quantiles_from_known_timings`.
- [ ] Run `pytest -q tests/replay`; confirm red.
- [ ] Implement replay runner, local logs/metrics, benchmark schema, repeatable hardware setup, dependency/asset/model license inventory. Add >=50 scripted real warm turns and 8-hour soak commands, warm vs cold and acoustic manual test protocol, prompt/quantization and simultaneous modality measurement. Include human character consistency and recall rubric. No fabricated numbers.
- [ ] Run full automated suite and `ruff check .`; generate mock report marked mock, then separately run hardware suite on actual target. Confirm offline run after provisioning and disconnecting internet. If hardware missing, publish pending checklist rather than performance claims.
- [ ] Record demo walkthrough and honest results; verify fresh-install text → voice → face → radio progression. Update README, architecture diagram, quickstart, authoring guide, privacy guide, known limitations and PROJECT_STATE.md; tag v0.1 only after required validation is satisfied or label an incomplete release explicitly.
- [ ] Commit `feat: reproducible evaluations and release documentation`.

## Deferred work (not required for v0.1)

After evidence from a real game, consider independent multi-character runtimes sharing inference and authorized game state, separate client nodes, ability to communicate via constrained inter-character messages, LARPstack integration, richer TTS/rigs, and other perception modalities. Do not use these as reasons to introduce distributed architecture now; preserve clean identity/session and action interfaces.

## Suggested first Codex instruction

Read the spec and this implementation plan in full. Inspect the repository for existing code and instructions. Implement the plan incrementally, starting with Task 1 only. Do not start camera, voice, UI, multi-agent features or hardware optimization before the preceding slice is working. Use actual LangGraph, deterministic fake providers, and tests. Commit only validated changes, update PROJECT_STATE.md with exact commands, results and limitations, and stop to report after Task 1 (or continue one task at a time in a later request). Treat names/provider choices as proposals to validate; ask before any materially different scope. Keep the runtime independent of the shape of the artifact, and do not introduce hardware, projections or external telemetry.
