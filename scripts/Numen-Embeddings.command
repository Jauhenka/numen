#!/bin/zsh -f
cd "${0:A:h:h}" || exit 1
llm="${NUMEN_LLM_HOME:-$HOME/Documents/Local LLM}"
model="${NUMEN_E5:-.tools/e5-small.gguf}"
if [[ ! -x "$llm/runtime/llama-server" || ! -f "$model" ]]; then
    print 'Install llama-server and E5 Small first. See docs/lab.md.'
    exit 1
fi
print 'Local E5 · --embeddings http://127.0.0.1:18036/v1 · Ctrl-C to stop'
exec "$llm/runtime/llama-server" --offline -m "$model" --embedding --pooling mean \
  --host 127.0.0.1 --port 18036 --alias e5-small -ngl 0 -c 512 -b 512 -ub 512 -np 1
