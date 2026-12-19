#!/bin/zsh -f
cd "${0:A:h:h}" || exit 1
printf '\033]0;Numen · Оракул · Знакомство · Local model\007'
print 'Numen  ·  Оракул  ·  Local model  ·  local'
umask 077
data="${NUMEN_GAME_DIR:-$HOME/Library/Application Support/Numen/Oracle}"
db="$data/game.sqlite"
scope=(--db "$db" --session mirror)
mkdir -p "$data" || exit 1
print 'Welcome back to the same game. Ctrl-C pauses play. End-Oracle-Game.command clears faces, profiles, quests and dialogue.'
print 'Loading local model. The microphone and camera will stay off until the organizer confirms.'
source scripts/local-model.zsh || exit 1
args=(run --present head --open-screen --port 0 --character characters/oracle --profile local --model qwen4 --base-url "$url/v1")
print 'Prepared characters can say «Загадка» to hear a riddle or «Ответ» followed by the answer.'
print 'After the question, press Return, say «Меня зовут Луна» using your chosen game name, then press Return again.'
print 'Keep facing the camera for two seconds. Press Return to talk and again to release. /camera-off stops the camera.'
.venv/bin/numen "${args[@]}" "${scope[@]}" --input voice --voice-mode ptt --camera on --introductions --objects
