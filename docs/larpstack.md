# Give a Numen character access to a LarpStack game

Use a trusted local copy of the [LarpStack](https://github.com/Jauhenka/larpstack) game directory. Numen reads Markdown directly. It leaves the design project unchanged. Keep access files with the organizer, outside the player distribution.

## Review what the character may say

From the Numen checkout, generate a fresh plan for one character. To rehearse, use LarpStack's `tests/fixtures/theater` in place of `game`.

```sh
GAME=/path/to/larpstack/game
.venv/bin/numen larpstack-plan "$GAME" --character characters/oracle > oracle-access.json
```

Each file starts closed. Edit only the values in its `sections` object. For the theater fixture, an example policy would give `brief.md` the following sections.

```json
{
  "opening": "public",
  "room": "public"
}
```

In the same plan, set `expiry` in `canon.md` to `private:mara` and `residents` in `world/factions.md` to `faction:residents`. Leave the rest closed.

| Value | Who can hear the passage |
| --- | --- |
| `gm_only` or omitted | Nobody through Numen. The passage stays out of the index. |
| `public` | Everyone, including unknown listeners |
| `private:mara` | Mara alone as the verified speaker |
| `faction:residents` | A known audience where every listener has the verified role `residents` |

A section begins after a standalone `<!-- id:opening -->` line and ends at the next valid LarpStack marker or end of file. Check the entire span, including notes and comments. Text before the first marker is ignored. For files without markers, the empty key `""` covers the entire document. Split mixed material before granting access. Use separate plans for different NPCs. The optional `references.json`, draft status, fictional relationships and player claims never grant access. Review rumors and beliefs for wording before sharing them.

## Run a session

Start [local E5](lab.md#enable-persistent-semantic-recall) in a separate terminal with `scripts/Numen-Embeddings.command`. With a local chat server running, use the URL and model alias for that server.

```sh
.venv/bin/numen run --character characters/oracle \
  --larpstack "$GAME" oracle-access.json --embeddings http://127.0.0.1:18036/v1 \
  --profile local --base-url http://127.0.0.1:18035/v1 --model qwen4
```

For an organizer-verified solo text session, append `--player mara --faction residents`. These flags assert the audience for the entire text session. End it when listeners change. Voice and public displays use public lore. Custom adapters can supply a fresh verified `Audience` to each `Runtime.handle` call. DeepSeek sends retrieved passages to the cloud if selected.

At startup Numen checks the character and each granted file's SHA-256 using normalized line endings. After edits, generate a separate plan, review the changes and restart. Stop the running session to revoke access. Use separate session IDs for different games if also using persistent memory.

The index lives in RAM. Numen embeds eligible passages of up to 400 characters on startup or first authorized use. Each turn filters again before cosine ranking, including cached passages. Up to four game passages compete for prompt space with session memories and pack lore. Similarity can return unrelated material, so only grant text safe to disclose in full. Scripted replies bypass retrieval. The mock profile exercises the plumbing and returns scripted lines.
