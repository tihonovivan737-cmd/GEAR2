#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
model="${MODEL:-$HOME/models/Inkling-2-Mini-UD-Q2_K_XL/Inkling-2-Mini-UD-Q2_K_XL.gguf}"
prior="${PREVIOUS_PROJECT:-$HOME/FFN-to-MoE}"
mode="${1:-smoke}"
case "$mode" in
  inspect) exec python inkling_gguf.py "$model" --inspect ;;
  smoke) options=(--sequence-length 64 --calibration-samples 256 --dev-samples 2 --distill-samples 2 --eval-samples 4 --distill-epochs 1 --log-every 1 --dev-eval-batches 1 --task-limit 0 --generation-tokens 2) ;;
  full) options=(--eval-samples 1024 --compact --prune-fraction "${PRUNE_FRACTION:-0.25}") ;;
  full50) options=(--eval-samples 1024 --compact --prune-fraction 0.50 --dev-samples 64 --distill-samples 2402 --distill-epochs 1 --log-every 64 --dev-eval-batches 4 --eval-modes teacher,gear2) ;;
  *) echo "Usage: bash run_gguf.sh inspect|smoke|full|full50" >&2; exit 2 ;;
esac
test -r "$model" || { echo "Missing GGUF: $model" >&2; exit 1; }
python - <<'PY'
import os
import torch
assert torch.cuda.device_count() >= 2, "Two CUDA GPUs required by this launcher"
need = float(os.environ.get('MIN_FREE_GIB', '12')) * 2**30
for i in range(torch.cuda.device_count()):
    free, total = torch.cuda.mem_get_info(i)
    print(f'GPU {i}: {free/2**30:.1f} GiB free of {total/2**30:.1f} GiB', flush=True)
    if free < need:
        raise SystemExit(f'GPU {i} has less than {need/2**30:.0f} GiB free; stop stale jobs first')
PY
run="${RUN_ROOT:-$HOME/inkling-gear2-runs}"
mkdir -p "$run"
dir=$(mktemp -d "$run/$mode-XXXXXXXX")
data="$prior/run-full-fp16"
if [[ ! -s "$data/train.jsonl" || ! -s "$data/eval.jsonl" ]]; then
  data="$dir/prepared"
  python "$prior/data.py" --output "$data"
fi
python split_data.py --train "$data/train.jsonl" --eval "$data/eval.jsonl" --out "$dir/splits"
cmd=(python -u experiment.py --gguf-file "$model" --weight-cache "${WEIGHT_CACHE:-$HOME/.cache/gear2}" --data "$dir/splits" --eval "$data/eval.jsonl" --output "$dir/result" "${options[@]}")
printf '%q ' "${cmd[@]}" > "$dir/command.sh"
printf '\n' >> "$dir/command.sh"
echo "Run directory: $dir"
"${cmd[@]}" 2>&1 | tee "$dir/run.log"
