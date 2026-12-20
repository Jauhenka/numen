---
name: numen
description: Set up and run the Numen character engine, play or customize the magic mirror, create YAML characters and riddles, or compare local and cloud models with Numen evaluations. Use for Numen projects and game preparation.
---

# Numen

Work from the checkout containing `pyproject.toml`, `src/numen` and `characters`. Follow the user's language. Carry out setup and the requested smoke test yourself. Keep the character pack separate from machine-specific settings.

## First run

1. Inspect the requested pack and existing environment. Use Python 3.12. Prefer the project's working `.venv/bin/python` and `.venv/bin/numen` (Windows uses `.venv/Scripts`). If missing, use `uv sync --locked` or the checkout's `.tools/bin/uv`. If uv is unavailable, create a Python 3.12 venv and install the project there with `python -m pip install -e .`. Keep existing extras when syncing an established setup.
2. For an unspecified demo start with `.venv/bin/numen validate-character characters/mirror` and `.venv/bin/python characters/mirror/sample.py`. Verify the fear response between the first question and its repeat, the subsequent reward and recognition of the returning winner. This script simulates the cat detector and needs no hardware, weights or credentials. For interactive play use `--play` and type `/cat`. The scripted run contains spoilers.
3. For a live game, check the operating system, available model files and devices against README.md, docs/vision.md and docs/presentation.md. Sync just the extras needed (e.g. `uv sync --locked --extra presentation --extra audio --extra vision`). Verify model checksums per the guides. Avoid downloading the large Qwen model if a suitable local server already exists. Report what actually ran and any missing hardware or assets.

## Pick the requested workflow

- **Prepared Mac** — `scripts/Numen-Mirror.command --rehearse` runs Qwen text. `scripts/Numen-Mirror.command --inspect --no-recognition` also opens the player and operator screens and uses camera and microphone. The launcher starts its own server on port 18035. Leave existing servers alone. Use the default face matching only for a requested matching session with consenting participants. Keep the private inspector URL off the player display.
- **Existing server** — use `numen run --character characters/mirror --profile local --base-url http://127.0.0.1:8080/v1 --model default_model` with the actual loopback port and alias. Add `--open-inspector` with the presentation extra. Only select DeepSeek when the user wants cloud inference. It sends prompt and eligible memories externally. Check whether the environment variable is set without printing its value.
- **Create or edit** — take the requested pack as a starting point. For a new character copy its YAML and referenced assets into a fresh directory under characters, set a unique id, update persona, voice, avatar and lore. Use src/numen/config.py for the accepted schema. For mirror variants read characters/mirror/README.md. Keep `{name}` exactly once in each greeting. Named aliases share progress. Empty names rotate among guests. Keep rewards out of public persona and judging criteria. Adjust the sample scene when changing questions or solutions. Validate, exercise a correct answer, retry, repeat and relevant object reaction, then run the affected tests. Never overwrite the original pack when asked for a variant.
- **Memory or measurements** — follow docs/lab.md. Use a temporary database for rehearsal. Start E5 separately for semantic recall and wait for its health endpoint. Compare identical run counts, audio fixtures, warmups and evaluation cases. Exit 1 can mean failed checks with a usable report. Exit 2 indicates a setup or runtime error. Distinguish cloud measurements from local ones and synthetic audio from actual speaker latency.

Give the user a short command to repeat the working setup. Mention any difference between the tested mode and the requested live experience.
