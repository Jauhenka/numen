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
llm="${NUMEN_LLM_HOME:-$HOME/Documents/Local LLM}"
model="${NUMEN_GGUF:-$llm/Qwen4-35B-A3B-Heretic-Q6_K.gguf}"
if [[ ! -x "$llm/runtime/llama-server" || ! -f "$model" || ! -x .venv/bin/numen ]]; then
    print 'Check the local llama-server, GGUF and Numen installation. See docs/vision.md.'
    exit 1
fi
url=http://127.0.0.1:18035
if /usr/sbin/lsof -nP -iTCP:18035 -sTCP:LISTEN >/dev/null 2>&1; then
    print 'Port 18035 is in use. Close the previous demo before starting a new one.'
    exit 1
fi
"$llm/runtime/llama-server" --offline -m "$model" \
  -ngl all -c 16384 -np 1 --host 127.0.0.1 --port 18035 --alias qwen4 --reasoning off \
  </dev/null >/dev/null 2>&1 &
server=$!
function stop_numen_demo() {
    kill -TERM "$server" 2>/dev/null
    wait "$server" 2>/dev/null
}
trap stop_numen_demo EXIT
trap 'exit 130' INT TERM HUP
for attempt in {1..120}; do
    kill -0 "$server" 2>/dev/null || { print 'Model server stopped during startup.'; exit 1; }
    /usr/bin/curl --noproxy '*' -fs "$url/health" --max-time 2 >/dev/null && break
    sleep 1
done
/usr/bin/curl --noproxy '*' -fs "$url/health" --max-time 2 >/dev/null || { print 'Timed out loading the model.'; exit 1; }
args=(run --present head --open-screen --port 0 --character characters/oracle --profile local --model qwen4 --base-url "$url/v1")
print 'Prepared characters can say «Загадка» to hear a riddle or «Ответ» followed by the answer.'
print 'After the question, press Return, say «Меня зовут Луна» using your chosen game name, then press Return again.'
print 'Keep facing the camera for two seconds. Press Return to talk and again to release. /camera-off stops the camera.'
.venv/bin/numen "${args[@]}" "${scope[@]}" --input voice --voice-mode ptt --camera on --introductions --objects
