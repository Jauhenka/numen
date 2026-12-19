#!/bin/zsh -f
cd "${0:A:h:h}" || exit 1
umask 077
data="${NUMEN_GAME_DIR:-$HOME/Library/Application Support/Numen/Oracle}"
mkdir -p "$data" || exit 1
.venv/bin/numen identity prepare --db "$data/game.sqlite" --session mirror
