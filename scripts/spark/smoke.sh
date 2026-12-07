#!/usr/bin/env bash
# Week-1 smoke test against one running instance: thinking control, sleep and wake.
#   smoke.sh <port> <model-name>
set -uo pipefail
PORT="$1"; MODEL="$2"; U="localhost:$PORT"
PY="$HOME/ai/envs/unsloth/bin/python"
mem() { awk '/MemAvailable/{printf "%.1f GB available", $2/1048576}' /proc/meminfo; }
ask() {  # ask <label> <extra-json-fields>
  local t0 t1 out
  t0=$(date +%s.%N)
  out=$(curl -s -m 600 "$U/v1/chat/completions" -H 'Content-Type: application/json' -d "{
    \"model\": \"$MODEL\", \"seed\": 1,
    \"messages\": [{\"role\": \"user\", \"content\": \"A train leaves at 9:40 and arrives at 13:05. It stops for 12 minutes at each of 3 stations. How many minutes is it actually moving? Give the number.\"}],
    $2}")
  t1=$(date +%s.%N)
  echo "$out" | "$PY" -c "
import json,sys
d=json.load(sys.stdin); dt=$t1-$t0
if 'choices' not in d: print('$1: ERROR', json.dumps(d)[:300]); sys.exit()
m=d['choices'][0]['message']; u=d['usage']
r=(m.get('reasoning') or m.get('reasoning_content') or '')
rt=(u.get('completion_tokens_details') or {}).get('reasoning_tokens')
print('$1: %.1f s, completion_tokens=%d (reasoning_tokens=%s, reasoning chars=%d), %.1f tok/s, finish=%s' % (dt,u['completion_tokens'],rt,len(r),u['completion_tokens']/dt,d['choices'][0]['finish_reason']))
print('   answer:', (m.get('content') or '').strip().replace('\n',' ')[:160])
"
}
echo "== start: $(mem)"
ask "warm-up     " '"chat_template_kwargs": {"enable_thinking": false}, "max_tokens": 64'
ask "thinking off" '"chat_template_kwargs": {"enable_thinking": false}, "max_tokens": 2048'
ask "budget 512  " '"thinking_token_budget": 512, "max_tokens": 2560'
ask "budget 64   " '"thinking_token_budget": 64, "max_tokens": 2112'
ask "no budget   " '"max_tokens": 10240'
for level in 1 2; do
  echo "== sleep level $level"
  before=$(mem); t0=$(date +%s.%N)
  curl -s -m 300 -o /dev/null -w "   sleep http %{http_code}\n" -X POST "$U/sleep?level=$level"
  t1=$(date +%s.%N); sleep 3
  echo "   sleeping: $(curl -s -m 10 $U/is_sleeping)   took $(echo "$t1 - $t0" | bc) s"
  echo "   before: $before   asleep: $(mem)"
  nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader | sort -t, -k2 -n | tail -1 | sed 's/^/   largest GPU process: /'
  t0=$(date +%s.%N)
  curl -s -m 600 -o /dev/null -w "   wake http %{http_code}\n" -X POST "$U/wake_up"
  if [ "$level" = 2 ]; then
    curl -s -m 600 -o /dev/null -w "   reload_weights http %{http_code}\n" -X POST "$U/collective_rpc" -H 'Content-Type: application/json' -d '{"method": "reload_weights"}'
    curl -s -m 60 -o /dev/null -w "   reset_prefix_cache http %{http_code}\n" -X POST "$U/reset_prefix_cache"
  fi
  t1=$(date +%s.%N)
  echo "   wake took $(echo "$t1 - $t0" | bc) s; awake: $(mem)"
  ask "after wake $level" '"chat_template_kwargs": {"enable_thinking": false}, "max_tokens": 2048'
done
echo "== end: $(mem)"
