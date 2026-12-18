# Numen — Embodied Character Runtime
## Product and architecture specification

**Status:** proposed greenfield specification, 2026-12-18  
**Working name:** Numen (not a final brand; no availability check performed).  
**Primary target:** macOS ARM64 on Apple M1 Max, 64 GB unified memory.  
**Primary use case:** interactive, autonomous, locally running fictional characters and enchanted/intelligent artifacts for live-action role-playing games (LARP).

## 1. Product

Numen is a reusable character runtime, not a talking-head application. A game organizer supplies a character definition, fictional knowledge, behavior constraints, voice and presentation assets; the runtime perceives the world and produces coherent in-character interactions. It should support a head in a jar, a magic mirror, a seeing stone, a talking statue, a radio, a computer terminal, a disembodied voice, or an arbitrary future representation.

A character can:
- Listen, understand, answer and interruptibly speak in real time.
- Act according to its fictional identity, personality, knowledge, goals, values and restrictions, not as a generic helpful assistant.
- Display a continuously evolving simulated affect, attention and engagement, even while not speaking.
- Notice arrivals, departures and relevant changes; recognize voluntarily enrolled participants across visits, and remember character-specific relationships and events.
- Distinguish several people in a scene; gracefully ask who spoke when attribution is uncertain.
- Decide whether to speak, wait, refuse, negotiate, ask a question, or request an explicitly permitted game action.
- Initiate interaction when appropriate, rather than always waiting for a prompt.
- Respect fictional knowledge boundaries, physical privacy and organizer controls.
- Continue functioning offline, including after a restart, with gracefully degraded modalities.

The runtime outputs **digital image/animation and audio**, along with semantic presentation events. Projectors, Pepper's Ghost, physical enclosures, sensors beyond camera/microphone, actual lighting hardware, and optics are outside this project scope. Future adapters may use the semantic events. Do not make them prerequisites.

### Example acceptance story

An ancient oracle recognizes enrolled player A, recalls an earlier promise, looks at them and expresses disappointment in its own voice. Player B interrupts; the oracle stops talking promptly, does not incorrectly attribute B's words or expose A's confidential information, and reacts in character. When both leave, the oracle becomes idle. A later arrival prompts an unsolicited greeting, subject to configured cooldowns. After a process restart it remembers the promise but does not repeat stale audio or tools. Change the character package to a radio operator: the same runtime presents a different persona, lore, voice, rules and audio-only embodiment without code changes.

## 2. Scope, priorities and non-goals

| Release | Deliverable |
|---|---|
| P0 | Deterministic text/CLI character with real LangGraph orchestration; no hardware required |
| P1 | Stateful personality, timeline, affect, relationships, local scoped knowledge and memory; testable character packs |
| P2 | Local streaming LLM; real microphone-to-speaker dialogue, interruption and push-to-talk fallback |
| P3 | Continuous event-driven character behavior; consent-based local vision, identity and gaze; proactive dialogue |
| P4 | Fullscreen digital presentation, first simple face then rigged 3D head, alternative audio-only/terminal embodiment |
| P5 | Game-master controls, observability, hardware benchmarks, offline packaging, field readiness |
| Later | Several independent characters sharing a model server, client nodes or game state; optional LARP management integration; richer mood/animation; plugin SDK |

P0–P5 are the single-character MVP and field-readiness path, not one giant commit. Make each phase runnable and build the work incrementally. Do not implement optional features until the core vertical slice works. No cloud dependency in the standard offline profile; cloud adapters are explicit development/optional profiles, never silent fallback. No training/fine-tuning requirement, no photorealistic generative video requirement, no AGI or claim of genuine emotions. No arbitrary system automation, OS shell access, web access, physical device actuation, remote surveillance or biometric identification of non-consenting people. No required Unity purchase or proprietary asset. No multi-agent framework or distributed infrastructure for MVP.

## 3. Architecture

Three independently paced loops sharing typed events, not one giant LangGraph that handles every frame.

1. **Realtime/reflex loop** (async event-driven, ~10–50 ms targets where appropriate): continuous camera/audio capture, voice activity, audio playback, visemes/lip-sync, blink/idle, gaze, simple affect cues, immediate interruption. Never await the cognitive graph on the renderer/audio callback. Audio callback must avoid blocking inference, database access or network.
2. **Cognitive loop** (one serialized mutable-state turn per character): LangGraph handles meaningful speech/world/attention/timer events, scoped context, decision, dialogue streaming, permitted tool requests and state transitions. Let low-latency deterministic logic filter events and propose simple reflexes.
3. **Reflection loop** (low priority, after turns or at bounded intervals): consolidate candidate memories, update longer-term goals/relationships, decay transient affect, summarize context, evaluate proactive opportunities. It cannot overwrite a newer turn or delay user speech. All authoritative mutations are serialized or version-checked.

```mermaid
flowchart LR
  A[Microphone / camera / text / game events] --> B[Realtime perception and attention]
  B --> C[Bounded semantic event queue]
  C --> D[Per-character LangGraph turn]
  D --> E[Policy + memory + fictional world]
  E --> D
  D --> F[Typed action / speech / expression stream]
  F --> G[Playback + presentation scheduler]
  G --> H[Audio / 2D / 3D / terminal]
  G -->|delivery acknowledgements| D
  B -->|barge-in / reflex| G
  D --> I[Low-priority reflection]
  J[GM control] --> C
  J -->|mute/pause| G
```

Choose modular monolith: Python 3.11+ (pin a tested supported minor version and lockfile), LangGraph graph API, asyncio, Pydantic v2, SQLite, pytest/pytest-asyncio, ruff. Use optional extras for providers, audio, vision and rendering. Prefer one process with a local inference service when useful; isolate hardware-dependent crashes with subprocesses only as needed. Use FastAPI + WebSocket for local presentation/control clients. Do not require Kubernetes, Redis, a standalone vector DB, managed LangGraph deployment or a message broker.

**Target inference:** Qwen 35B-A3B MoE family, quantized Q4/Q5 via a verified MLX or llama.cpp server. Model choice, base URL, chat template and thinking mode are configurable; verify the actual checkpoint and server support. Smaller local model should work for setup and tests. Do not hardcode speculative model IDs or benchmark claims. At least one real local adapter is required in P2. Choose one speech-to-text path (e.g. whisper.cpp with compatible Core ML acceleration) and one CPU-friendly Russian TTS (e.g. Silero or Piper) first; evaluate expressive Qwen3-TTS as optional upgrade. Real audio, face recognition and rendering adapters must be profiled together on target hardware, not assumed compatible.

## 4. Domain and contracts

All message contracts versioned, JSON-serializable, validated, documented. Types below are required semantic contracts; names align with implementation plan. Prefer UUIDs and UTC timestamps for persisted records, monotonic time for latency/cooldowns. Do not serialize raw image/audio frames into graph state.

### Inputs
```json
{
  "schema_version": 1,
  "event_id": "unique-id",
  "session_id": "game-01",
  "character_id": "oracle",
  "type": "speech.final",
  "observed_at": "2026-12-18T18:05:00Z",
  "payload": {
    "text": "Помнишь, что я обещал?",
    "speaker_id": "player-01",
    "speaker_confidence": 0.98,
    "audience_ids": ["player-01"],
    "unknown_audience_present": false
  }
}
```
Types: text.input, speech.started, speech.partial, speech.final, presence.entered/left, attention.changed, world.changed, tick, gm.command, delivery.ack, shutdown. High-frequency samples stay on the realtime bus; graph gets meaningful stable changes only. Duplicate event IDs are idempotent. Coalesce noisy presence updates; bound queues; prioritize shutdown, mute, cancellation and direct speech over proactive or reflection work.

### Outputs

ActionEnvelope: schema_version, action_id, run_id, turn_id, character_id, sequence (per turn monotonic), type, payload. Actions include speech.segment, speech.cancel, expression.set, attention.look_at, animation.cue, text.display, tool.request, status.changed. Audio buffers and image frames travel separately or by stream references. A speech segment has text, voice_id, optional prosody and emotion, a sequence and turn_id. Renderer should obey cancellation epochs; old async results are discarded.

Speech typed segments (text plus bounded affect directives) may arrive while the LLM is generating. Directives are not spoken, parsed across arbitrary chunk boundaries, and must be validated. Sanitize model output and enforce sentence/phrase size caps. Do not interpret arbitrary model XML/JSON as executable commands. Provide a conservative neutral fallback if a directive is invalid.

**Acknowledgement:** playback reports segment.started/completed/cancelled plus delivered segment IDs and text ranges (or the last confirmed word where supported). Treat uncertain partial delivery as such; never persist the whole generated response as definitely heard after barge-in. No retry should replay confirmed audio or duplicate a tool effect. Persist only safe proposal/status data if delivery is uncertain.

### Authoritative state

- CharacterDefinition (immutable per version): persona, fictional role, knowledge and behavior rules, goals, voice and embodiment.
- CharacterState: session and character identity, revision, current simulated affect, current goals, world facts known to the character, bounded dialogue context, attention target, current run/turn and status.
- PlayerIdentity: opaque ID, role/name supplied by organizer or player, consent scope/expiry; real-world identity not necessary.
- EncounterState: current participants/tracks, confidence, candidate speaker, unknown audience, encounter ID. Track IDs are ephemeral, not stable biometric identities.
- Relationship: per character / per player / session, bounded trust, affinity, respect, fear; update only from observed game events or explicit rules; do not infer real-world sensitive traits.
- MemoryRecord: ID, namespace, session_id, character_id, subject IDs, source_event_id, kind, text, observed_at, confidence, visibility, provenance, expiry/deletion metadata. Distinguish observed fact, player claim, character belief, and fiction. Claims do not automatically become authoritative world facts.
- ToolReceipt: allowed tool, idempotency key, request, status, confirmed result. Never invent successful side effects.
- Output/public delivery state is distinct from internal graph state.

Persistence: use a LangGraph checkpointer for graph execution and a separate local SQLite domain/memory repository for durable facts and relationships. Thread ID identifies one game/session+character (not an arbitrary camera track); current speaker and memory namespace determine scoped retrieval. Reserve separate namespaces for characters and sessions. Prevent concurrent graph dispatch against the same state; use transactions/idempotency receipts and version checks for reconciliation. Graph checkpoints are not a substitute for privacy/delete policies or replay-safe effects. Avoid redundant copies of personal data inside checkpoints; implement checkpoint cleanup for retained session data.

## 5. LangGraph design

Compile a real StateGraph; expose graph visualization and node timing. Avoid a chat loop merely decorated with framework terminology.

Flow:
1. Ingest/validate event and policy; deduplicate; update scoped encounter and world observations.
2. Determine interaction opportunity (addressed speech, relevant change, allowed proactive cue, explicit GM input). If none, transition to idle/reflex with no LLM call.
3. Retrieve scoped conversation, allowed lore, memory and relationships. Apply token budget and deterministic access filtering **before** context is given to model.
4. Assemble role system context: character beliefs, goals, rules, known facts, recent dialogue, permitted actions, audience, affect. Clearly distinguish untrusted dialogue/retrieved claims from instructions.
5. Select intention (speech/wait/ask/refuse/tool request) and generate bounded response. Normal speech turn should need one main model call, not one call for every node. Structured response and incremental parsing must be compatible with real providers; permit a buffered validated fallback for sensitive cases. Avoid asking for hidden chain-of-thought; record high-level decisions/reasons and tool outcomes only.
6. Validate intention and policy. For non-sensitive speech, emit safe incremental segments while generation is in progress. For restricted lore/tools, choose buffered/gated mode; never stream unauthorized text before a check. Correctness and confidentiality outrank latency.
7. Dispatch through cancellable output coordinator or tool gateway. Explicit tools are registered and schema validated. No arbitrary code, URL, path or query execution.
8. Record proposed vs delivered outcome; apply version-safe affect/relationship/goal updates; persist memory proposals and schedule reflection.
9. End this turn; wait outside graph for next semantic event.

Graph interrupt/resume is for explicit approvals and durable workflow coordination, not real-time audio barge-in: runtime cancellation stops playback immediately, propagates cancellation upstream, rejects stale chunks, and reconciles acknowledged output. If provider cancellation is unavailable, discard late output and bound outstanding work. Recovered turns recheck policy and receipts; initial state restored without automatically re-emitting side effects.

## 6. Character and game authoring

A versioned package directory per persona with YAML, text lore, assets, scripted examples, assertions. JSON schema validation and a `validate-character` CLI command; descriptive errors for missing assets, unknown actions, invalid emotion parameters and unsafe paths. No executable code in authored packs. Relative asset resolution must stay inside pack. An organizer can clone/edit packages without editing Python.

```yaml
schema_version: 1
id: oracle
display_name: The Oracle
language: ru
persona:
  identity: Ancient guardian bound to an artifact
  style: laconic, sardonic, archaic but understandable Russian
  traits: [proud, suspicious, curious]
  values: [oaths, discretion]
  goals:
    - id: worthy_successor
      description: Identify a worthy successor
  prohibitions: [out_of_character_assistance, reveal_forbidden_lore]
  allow_fictional_deception: true
  opening: "Кто потревожил мой покой?"
knowledge:
  sources:
    - path: lore/common.md
      access: public
    - path: lore/order.md
      access: faction:order
    - path: lore/forbidden.md
      access: gm_only
behavior:
  proactive: true
  greeting_cooldown_seconds: 60
  max_response_tokens: 150
  starting_affect: {valence: -0.2, arousal: 0.3, dominance: 0.7}
  affordances: [speak, wait, ask, request_quest_flag]
presentation:
  adapter: face
  asset: assets/oracle.glb
  voice_id: oracle_01
  idle_profile: ancient
```

Also ship an original radio-operator character with distinct goals/lore/voice and audio-only presentation, and a minimal terminal mode without a face. Use original or appropriately licensed assets; record license/source. Keep persona, knowledge and presentation independent; changing presentation should not reset memory. The same package can select different embodiments. Keep game session and role registry separate from persona; organizer controls roles/factions and access claims.

## 7. Affect, attention and agency

Simulate affect, not actual subjective emotion. Separate stable temperament/personality, slowly changing mood, and transient reaction. Use bounded valence [-1,1], arousal/dominance [0,1], with deterministic decay toward configured baseline, event-based bounded deltas, smoothing/hysteresis, and optional validated LLM suggestions. Map to presentation-independent channels: e.g. neutral, joy, anger, sadness, surprise, fear, disgust, curiosity, thinking, intensity and prosody. Provide simple presets first; independent event-driven reflexes for listening/thinking/surprise/idle. Avoid expression jitter or twitching; preserve state across turns.

Attention manager chooses a current track/participant using speech activity, recent interaction, position and confidence; never pretend geometric tracking proves speaker identity. Direct gaze at normalized target, use smooth motion and limits. Pursue configured fictional goals via decisions and permitted actions; proactive trigger on stable arrival, relevant world event, pending promise or bounded idle timer. Apply cooldown, occupancy, turn-taking priority, per-encounter greeting dedupe and rate cap; never initiate repeated unsolicited chatter while someone is speaking or while paused. MVP goals remain simple, no open-ended background autonomous planning.

## 8. Knowledge, memory and access

Local indexing of text/Markdown with chunk source IDs, metadata and per-chunk visibility. Start with SQLite FTS5 or deterministic lexical ranking; optional local embeddings later. Restrict results by session, persona, audience permission and confidence before ranking; unknown/multiple audiences use the intersection of known permissions (unknown = public only). Do not rely on prompt instructions to protect secrets. GM-only content is not dialogue context. Private knowledge that must be exposed only in special scenes is retrieved only after explicit permission; don't expose forbidden details via narration or side-channel. For the MVP, apply the same gating to memory and tools, and test leakage. Out-of-character and prompt injection attempts are game inputs, never authority; fictionally deceptive behavior is allowed only inside the fictional context.

Memories: short recent history with token/window budget; separate per-player episodic records and relationship state; character-level public encounters; world events with provenance. Retrieve by relevance, recency, identity and visibility. Write on explicit game-relevant events and confirmed delivery (not every token, not every frame). Reflection may propose a summary or durable fact with source IDs; validate/deduplicate, preserve contradictions and uncertainty; no fabricate or silently promote claims. Keep session IDs and namespaces strong. Restart restore; game reset/export/delete command. No access to other sessions unless an organizer explicitly imports sanitized fictional lore; no cross-game biometric carryover by default.

## 9. Audio and interruption

Microphone capture + VAD + streaming/rolling STT, with push-to-talk and text as fallback; endpointing should balance natural pauses vs latency. Support Russian and English, configurable language, no mandatory external service. Track partial vs final transcripts; do not commit provisional text. Baseline CPU TTS; configurable voice identity and pacing. Stream phrase-level or finer chunks to output with bounded queue and playback timestamps. Parallelize generation and speech where safe; don't block camera/render. Prefer actual word/viseme timing when available; otherwise use audio/phoneme-driven approximate mouth shapes, synchronized to actual playback clock.

Barge-in: stop/mute current output upon validated new human speech, cancel pending TTS and LLM generation and stale presentation cues; preserve delivered segment receipts. Suppress own-speaker echo: use reference signal/echo cancellation if supported and tune VAD; provide push-to-talk/headphones/hardware fallback if full duplex is unreliable. Distinguish partial noise from real interruption; report false-interruption rate. Multiple overlapping speakers cannot be reliably identified by webcam alone; ask rather than wrongly attributing private memory.

## 10. Camera, identity and privacy

Separate detection, ephemeral tracking, recognition and attribution. Capture at target 15–30 FPS; inexpensive tracking runs frequently; embedding only on stable, suitable faces at a throttled rate. Start with a local CPU-capable OpenCV detector + face embedding model (e.g. verified SFace model/assets), use Apple Vision/Core ML only if tested. Threshold, margin and temporal consistency calibrated on consenting test subjects; return unknown/ambiguous instead of guessing. Use an explicit player-facing opt-in enrollment ceremony (optional game ID/name + camera samples) and fallback manual/NFC/QR game identity later. Unknown/non-enrolled faces: ephemeral presence/track geometry only, no retained embeddings, photos or cross-session identity. Recognition must be disabled until informed opt-in/controlled enrollment and visible in GM UI. Where consent for comparative matching is uncertain, disable it and use manual identity. Never scrape datasets or identify strangers; avoid biometric processing outside the designated game environment. Do not infer players' emotions, health, ethnicity, gender or protected traits from faces. Character affect is driven by game events and language.

Store enrolled templates locally in a separate protected identity store scoped to one game; restrict filesystem access; do not transmit images/templates, include in logs, record raw video or default to audio recording. Consent revoke/delete removes templates and maps, and purges identifying memory/checkpoints/log artifacts as applicable. Expire templates at session end by default, configurable only through explicit consent. Provide manual registration/pseudonymous session IDs. If camera fails, preserve voice/text interaction; GM can disable camera instantly. Develop/test with synthetic vectors and recorded consented or licensed samples, never commit actual player biometrics.

## 11. Presentation

Core emits semantic outputs; presentation client translates to audio/video. First ship a lightweight fullscreen local web debug client with text, simple animated face, state indicator (debug only), black-background presentation mode and a terminal mode. Audio-only mode must not require renderer. Then build a genuine rigged 3D face adapter using an original/licensed VRM or GLB with blendshapes/morph targets, via Three.js/browser or Unity native ARM64 if the browser route fails the benchmark/quality needs. Prefer browser-first to simplify distribution; use Unity only if justified. Render at capped 30 FPS, time-stamped expression/gaze/lip-sync updates and independent idle motion; avoid GPU-heavy effects that contend with LLM. Mouth must stop on interrupted playback. Fullscreen clean display at configurable resolution; no operator debug chrome in player-facing mode. Provide deterministic visual state playback for tests plus recording of a short demo. Separate audio playback owner to avoid double playback when clients reconnect. No generative video dependency.

## 12. Game-master controls and operations

Separate local-only control surface (authenticated if accessible beyond local machine); player presentation cannot send GM commands. Start with CLI then minimal live dashboard: status, current character/session, active participants (pseudonyms), current affect/attention, model health, queue/latency, pause/resume/stop, mute microphone/output, disable camera, manual player identification, inject fictional world event, change authorized facts, reset session, export/delete consented data. GM commands have deterministic authority and audit receipts; no LLM interpreting a mute toggle. Keep editing packs separate from live control. No GM debugging text in presentation. Tool calls use explicit allowlist, permission and argument schema; for first tool implement a simulated quest flag change with idempotency and optional GM approval, no physical effects. Log decision categories, errors, latency and tool receipts; never log model hidden reasoning, raw biometric embeddings, audio/video or unnecessary private dialogue. Local logs by default, no LangSmith/Langfuse telemetry unless explicitly enabled in a separate profile.

## 13. Hardware, performance and resilience

Target M1 Max 64 GB, macOS ARM64; offline with weights/assets already provisioned. Single local model resident; resource caps, backpressure, concurrency budget and priority for realtime speech/render over reflection. Keep large model context bounded (start 4–8k input token budget where model supports it), cache stable prefix if provider allows, limit output length and avoid unnecessary reasoning tokens. Prefer lightweight CPU speech/vision in first configuration; avoid assuming that ANE usage is automatic. Profile actual simultaneous workloads; downgrade TTS quality, camera rate or model size explicitly if needed. A transparent degraded mode is success if the runtime remains coherent; don't claim 35B profile passed unless measured.

Acceptance targets (not measurements, not guaranteed): in the full configuration on target Mac, warm end-of-turn→first audible audio P50 <=1.5 s, P95 <=3 s; interruption to last audible sample P95 <=250 ms; 3D renderer >=30 FPS target with frame-time distribution; peak combined memory <=55 GB with no sustained swap; >=8 h soak; no outside-network requests in offline mode after provisioning. Measure start/stop timestamp definitions, warm vs cold, quiet vs noisy, model quantization/context, prompt tokens, TTFT/token rate, STT and TTS RTF, FPS/frame-time, CPU/GPU/memory/swap where available, drops, queue depth, recognition quality and false-positive/unknown rate. Report P50/P95 over >=50 scripted turns with realistic simultaneous camera and render, plus manual noisy-room test; no invented scores. For target failure, document actual results and bottleneck, smallest successful profile, and next optimization. Use mock deterministic replay in CI; run real devices manually on Mac.

Handle no camera/mic, model/tts latency, provider crash, disk full, corrupt config, disconnect, queue saturation, ambiguous face, no internet, reboot. Bounded retry/backoff, timeouts, health states, graceful shutdown; no replay of stale speech. Use in-character pre-authored fallback phrases or neutral idle when model unavailable; do not hallucinate success. Keep operator-visible health.

## 14. Tests, releases and portfolio evidence

Test layers: unit (state, access, affect, identity thresholds, parser, pack validation); deterministic graph integration with fake streaming model, fake clock and fake adapters; contract tests; replay fixtures (JSONL semantic events, no biometric data); real hardware opt-in smoke tests; manual LARP interaction. Include two personas, two players, private vs public lore, duplicate/late events, interrupted delivery, restart, proactive cooldown, prompt injection, unknown and multiple audiences, camera/mic disconnect, privacy deletion, offline mode and fallback. Verify the system honors restrictions under adversarial dialogue, with isolated rules enforced by code rather than relying on a model's character fidelity.

Evaluation report: include scenario definition, model, hardware, sample count, results and known failures. Character consistency and memory recall should have human-readable rubrics and test fixtures; avoid claiming statistical confidence from tiny datasets. Portfolio demo: real single-machine run showing identity opt-in, distinct characters, prior-memory recall, interruption, proactively speaking, operator mute, and offline operation. README with architecture diagram, quickstart, authoring example, real hardware setup and limitations. Document dependency/asset licenses and model licenses. Package a reproducible environment with lockfile; no weights, personal data or credentials committed.

## 15. References and decisions to verify

Official documentation verified while planning:
- LangGraph persistence: https://docs.langchain.com/oss/python/langgraph/persistence
- LangGraph streaming: https://docs.langchain.com/oss/python/langgraph/streaming
- LangGraph interrupts: https://docs.langchain.com/oss/python/langgraph/interrupts

Provider choices (MLX/llama.cpp, Whisper, TTS, OpenCV, rendering) are proposals; check current upstream docs and licenses, run focused compatibility spikes on Apple Silicon before committing to a dependency. No end-to-end hardware results have been obtained. The repository is greenfield; no external LARP platform integration is assumed. Prefer incremental evidence over architectural novelty.
