#!/bin/zsh -f
cd "${0:A:h:h}" || exit 1
umask 077
data="${NUMEN_GAME_DIR:-$HOME/Library/Application Support/Numen/Oracle}"
db="$data/game.sqlite"
scope=(--db "$db" --session mirror)
if [[ ! -f "$db" ]]; then print 'No saved game.'; exit 0; fi
print 'Stop the Oracle with Ctrl-C first. This clears face templates, profiles, quests and dialogue in the mirror game.'
read -r 'confirmation?Type END GAME to erase these records, or Return to cancel > ' || exit
if [[ "$confirmation" == 'END GAME' ]]; then
    .venv/bin/numen identity end "${scope[@]}"
fi
