#!/usr/bin/env bash
# Serve several instances inside ONE run-job job (the GPU queue allows one job at a time).
#   serve_many.sh <repo>:<port>:<fraction>[:<quantization>[:<max-num-seqs>]] [...]
# Leave <quantization> empty to set only <max-num-seqs>, e.g. Qwen/Qwen3.5-4B:8203:0.20::128
# Instances start one after another (each waits for the previous /health) so their
# start-up memory peaks do not overlap. Stopping the job stops every container.
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
PORTS=()
cleanup() { for p in "${PORTS[@]}"; do docker stop -t 20 "inferx-vllm-$p" >/dev/null 2>&1; done; }
trap cleanup EXIT INT TERM
for spec in "$@"; do
  IFS=: read -r repo port frac quant seqs <<<"$spec"
  PORTS+=("$port")
  bash "$HERE/serve.sh" "$repo" "$port" "$frac" 32768 "${seqs:-32}" "${quant:-}" &
  pid=$!
  for _ in $(seq 1 240); do
    [ "$(curl -s -m 3 -o /dev/null -w '%{http_code}' "localhost:$port/health")" = 200 ] && break
    kill -0 "$pid" 2>/dev/null || { echo "[serve_many] $repo on $port died during start-up; stopping the job"; exit 1; }
    sleep 5
  done
  echo "[serve_many] $repo on $port: health $(curl -s -m 3 -o /dev/null -w '%{http_code}' "localhost:$port/health")"
done
wait
