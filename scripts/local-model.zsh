# Sourced by the macOS launchers. Keep the server tied to this shell.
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
