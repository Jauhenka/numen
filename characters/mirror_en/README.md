# The Magic Mirror

Five riddles, one nervous spirit and a cat. Introduce yourself, solve a riddle and find out where the royal baker left your prize. If a cat interrupts, the mirror remembers your question.

## Play in English

From the repository root or the extracted archive, run the following command with Python 3.12 and uv. The first run installs the locked dependencies. The text game needs no API key, model weights, microphone or camera.

```sh
uv run --locked python characters/mirror_en/sample.py --play
```

1. Type `My name is Maya` to get the first riddle.
2. Type `/cat` to startle the mirror. It takes 15 seconds to recover before another cat can scare it.
3. Type `Repeat the riddle` and try an answer. An unfamiliar guess earns a hint.
4. After winning, introduce yourself again with the same name, then try a new one. Type `/quit` to leave.

Omit `--play` for a walkthrough that reveals all five answers. Progress lasts until the program exits.

## Make it yours

Copy the directory and give the copy a unique `id` in [pack.yaml](pack.yaml). Under `behavior.public_riddles`, Leo's and Eugene's aliases select two special riddles. Other names draw from the three entries with `names: []` in rotation.

Keep exactly one `{name}` in each greeting. Edit `answers`, `retry` and `reward` to change the accepted guesses, hint and prize. The text sample matches listed answers. When running the pack with a language model, the judge also uses `criteria` to assess other guesses.

Edit the `cat` entry under `behavior.object_reactions` to change the mirror's warning, emotion or cooldown. The sample feeds a synthetic detection into the camera's object handler. Update `SCENE` in [sample.py](sample.py) when you change the names or solutions. Validate your copy with the following command, replacing the pack path.

```sh
uv run --locked numen validate-character characters/mirror_en
```
