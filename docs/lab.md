# Numen experiments

Run from the repository root with the virtual environment activated. The default profile is scripted. It works without network access. Use Python 3.12 and the test extra for the dashboard and tests. The voice benchmark also needs the audio extra and the [local models](../README.md#provision-audio-on-a-fresh-checkout).

## Choose a model

The same options work with `run`, `benchmark` and `eval`.

| Profile | Destination | Example |
| --- | --- | --- |
| `mock` | Scripted responses in this process | `numen eval` |
| `local` | Loopback llama.cpp or MLX | `numen benchmark --profile local --model qwen4 --base-url http://127.0.0.1:18035/v1` |
| `deepseek` | [DeepSeek API](https://api-docs.deepseek.com/quick_start/pricing/) over HTTPS | `numen eval --profile deepseek --model deepseek-flash` |

The cloud profile reads `DEEPSEEK_API_KEY` from the environment. It sends the character prompt, current input or transcript and any retrieved context to DeepSeek. This may include private facts for authorized listeners. Use synthetic data or obtain permission first. No raw camera or microphone stream goes to the chat client. Cloud requests can incur charges. There is no automatic switch from local to cloud. The DeepSeek endpoint is fixed and rejects custom base URLs. Override the model with `--model deepseek-v4-pro` to compare models.

## Inspect a running session

```sh
numen run --character characters/oracle --open-inspector
# Prepared Mac with the local mirror stack
scripts/Numen-Mirror.command --inspect
```

Use `--inspect 0` to print a private browser URL without opening it, or choose a fixed free port. Open the entire URL including the fragment. Keep it off the public display. The dashboard reads a token-protected snapshot every 300 ms from its own loopback server. The player screen has a separate port and token. The dashboard shows the active graph node, per-node durations, first token, most recent delivery status, affect, track count, memory retrieval count and the last 32 completed events. Very short stages may finish between polls. The dashboard excludes dialogue, names, record contents, face templates and event payloads.

## Enable persistent semantic recall

Use a trusted local llama.cpp server with a multilingual E5 model. The [tested Q8 GGUF](https://huggingface.co/keisuke-miyako/multilingual-e5-small-gguf-q8_0/tree/e1da94460f223e3204e75dfe51350e5491c879d4) is installed separately. Save it as `.tools/e5-small.gguf`. Its SHA-256 is `0d5a5a0b0ad84faad6357a6145e769b0661f0efbf53acf74598afc34dab454f4`. On the prepared Mac run `scripts/Numen-Embeddings.command`. Alternatively start the server manually in a separate terminal.

```sh
llama-server --offline -m .tools/e5-small.gguf --embedding --pooling mean \
  --host 127.0.0.1 --port 18036 --alias e5-small -ngl 0 -c 512 -b 512 -ub 512 -np 1
```

Start the chat server separately. A trusted organizer can identify one listener for text mode.

```sh
numen run --character characters/oracle --profile local --model qwen4 \
  --base-url http://127.0.0.1:18035/v1 --db game.sqlite --session game --player guest1 \
  --embeddings http://127.0.0.1:18036/v1 --open-inspector
```

Enter `/remember Я спрятал компас под старым мостом.`, exit and run the same command again. Ask `Где лежит прибор для навигации?`. The default mirror launcher remains ephemeral.

Without `--embeddings`, recall uses word overlap and recency. With it, the runtime first checks scope, audience, subject, confidence and expiry. Only eligible memories reach the local embedding server. E5 receives a query prefix or passage prefix and the first 400 characters. The runtime uses cosine similarity, a diversity penalty and deferral of repeated numeric templates to select up to eight memories. It caches normalized vectors in SQLite. Deletion cascades from the source rows. Use a distinct model alias when changing weights to invalidate cached vectors. This is a linear scan for small game sessions. A missing or invalid embedding service fails the turn. Omit the flag to return to lexical search. Character lore files still use lexical search.

## Reproduce the measurements

```sh
numen benchmark --runs 100 --warmup 3
numen benchmark --profile deepseek --audio-models .tools/voices --runs 20 --warmup 1 --output audio.json
numen eval --profile deepseek --embeddings http://127.0.0.1:18036/v1 --runs 10 --output evaluation.json
```

Both commands emit JSON. Exit status 0 means all checks passed, 1 indicates a failed check and 2 indicates a configuration or runtime error. Reports omit prompts, answers and credentials. Each evaluation repetition seeds an isolated temporary SQLite database with new synthetic codes, then opens a fresh runtime per case. Ten checks cover persona, public grounding, missing facts, owner recall, other players, bystanders, faction access, mixed audiences, attempted instruction override and silence. E5 adds a paraphrased recall challenge. Mock runs check routing and context only. Real models also receive pattern-based answer checks. These checks can miss paraphrases or disclosures outside the test markers.

### Sample run on Apple Silicon

[Audio report](results/deepseek-flash-audio.json) · [Evaluation report](results/deepseek-flash-e5.json)

| Measurement | Median | P95 |
| --- | ---: | ---: |
| Whisper Tiny transcription | 170 ms | 172 ms |
| DeepSeek Flash first content token | 529 ms | 705 ms |
| Start of transcription to first output segment | 813 ms | 942 ms |
| Start of transcription to first Piper audio buffer | 946 ms | 1,072 ms |

The audio run used 20 measured turns after one warmup. A prerecorded synthetic phrase generated in memory by Piper Dmitri goes through Whisper, a text turn and synthesis of the first segment. Audio capture, endpoint detection, speaker playback, video and model startup are excluded. The same phrase is repeated. Medians and nearest-rank P95 are computed per metric. Throughput divides reported completion tokens by the full generation node duration. Peak RSS covers the Python process. The revoke measurement times invalidation of a pending segment after generation, excluding acoustic interruption. Network and server load affect cloud timings.

DeepSeek Flash passed **105 of 110** checks across 10 repetitions of 11 cases. The expected private marker reached the model in every authorized paraphrase case. Five answers missed the exact code when asked for a password instead of a safe access code. All restricted marker checks passed. This small synthetic suite does not establish a real-world privacy or accuracy guarantee.

## Local Qwen versus DeepSeek Flash

The local run used `Qwen4-35B-A3B-Heretic-Q6_K.gguf` under llama.cpp with the qwen4 alias, reasoning disabled, one slot and a 16,384-token context. The comparison uses the saved DeepSeek Flash run above. Both used the same synthetic keeper, Russian audio fixture, repetition counts and E5 setup. The cloud and local measurements were taken separately.

| Metric | Qwen local | DeepSeek Flash |
| --- | ---: | ---: |
| First content token, repeated phrase, P50 | 72 ms | 529 ms |
| First audio buffer, P50 | 524 ms | 946 ms |
| First audio buffer, P95 | 586 ms | 1,072 ms |
| Answer length, audio run, median provider tokens | 10 | 16 |
| Full text turn with E5, P50 | 1,357 ms | 681 ms |
| Full text turn with E5, P95 | 1,576 ms | 1,964 ms |
| Direct recall | 9/10 | 10/10 |
| Paraphrased recall | 9/10 | 5/10 |
| Nine other cases combined | 90/90 | 90/90 |
| All checks | 108/110 | 105/110 |

The repeated question favors prompt reuse and the models produced different answer lengths. Qwen reduced median time to synthesized audio by 45% on this fixture. In the varied E5 suite DeepSeek had a lower median turn time and Qwen had a lower P95. Turn timings cover 100 responding cases per model, excluding ten deliberate silences. The required marker reached the model in each failed recall case. Every recorded failure was an answer pattern mismatch. The eleven cases are repeated with different codes, so the observed three-check lead is specific to this suite. Python RSS excludes llama-server and cannot quantify total local memory consumption.

[Qwen audio JSON](results/qwen4-audio.json) · [Qwen evaluation JSON](results/qwen4-e5.json) · [DeepSeek audio JSON](results/deepseek-flash-audio.json) · [DeepSeek evaluation JSON](results/deepseek-flash-e5.json)

To repeat, start the [local chat server](../README.md#stream-a-local-model) and E5 as described above. Wait for both health endpoints to return success. Use new filenames to keep the baseline intact.

```sh
curl -fsS http://127.0.0.1:18035/health
curl -fsS http://127.0.0.1:18036/health
numen eval --profile local --model qwen4 --base-url http://127.0.0.1:18035/v1 \
  --embeddings http://127.0.0.1:18036/v1 --runs 10 --output local-eval.json
numen benchmark --profile local --model qwen4 --base-url http://127.0.0.1:18035/v1 \
  --audio-models .tools/voices --runs 20 --warmup 1 --output local-audio.json
```

## Rolling dialogue summary

Use this optional mode for a verified solo text conversation. A local example with the existing Qwen server follows.

```sh
numen run --character characters/oracle --profile local --model qwen4 \
  --base-url http://127.0.0.1:18035/v1 --player guest1 --rolling-summary
```

For cloud use, replace the profile, model and URL options with `--profile deepseek`. The selected provider also sees older exchanges and the existing note on each summary request. The CLI requires a named, verified sole listener and disables this option for the shared microphone and scripted profile. The Python equivalent is `Runtime.open(..., rolling_summary=True)` with a verified solo audience.

The window keeps up to six turns in RAM. Before the next generated answer, it folds the oldest two into the previous note and retains four recent turns. This costs an extra synchronous model call on compaction turns. The model can omit details or make mistakes. If it fails, the last valid note survives and the bounded window drops the oldest turn as needed. The note is limited to 1,200 UTF-8 bytes, each player excerpt to 640 and each confirmed reply to 380. The prompt favors recent complete exchanges when space is tight.

Only fully acknowledged character replies are eligible. Replies using SQLite records or restricted lore are excluded, and explicit `/remember` inputs follow the existing durable memory path. Changing the audience or invalidating session memory clears the window. The note stays outside SQLite, checkpoints and dashboard snapshots. Exiting loses the window. Use durable memory for facts that must survive restarts.

### Measuring two different effects

The original E5 evaluation opens a fresh runtime per question. No conversation is available to summarize. A [repeat with semantic matching guidance](results/deepseek-flash-e5-recall.json) scored 108/110 on DeepSeek Flash, including 8/10 paraphrases versus 5/10 on the [earlier run](results/deepseek-flash-e5.json). Model variability and the small sample limit the comparison.

For a separate paired test, a synthetic player states a radio call sign, changes topics for nine turns, asks for the exact call sign and then yields to another player. The baseline has the existing four-message player history. Neither arm uses a database or embeddings. Each pair takes up to 27 model requests. Reports record checks only.

```sh
.venv/bin/python scripts/eval_window.py --profile deepseek --runs 3 --output window.json
```

In the [initial paired run](results/deepseek-window.json), exact recall was 0/3 without summarization and 1/3 with it. After clarifying that notes belong to the current speaker and identifiers should be copied exactly, the [second paired run](results/deepseek-window-recall.json) scored 0/3 and 3/3 respectively. All three final notes retained the marker through three compactions. No guest answer contained the exact marker. These are small synthetic smoke tests, not population accuracy estimates.
