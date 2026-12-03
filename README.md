# Inkling 2 Mini: GEAR² research prototype

**Status: incomplete research prototype. It is not a training or deployment pipeline.**
The selected target is Inkling 2 Mini UD-Q2_K_XL (PolyStrata GGUF); the FFN-to-MoE project supplies text datasets only. Qwen activations cannot be reused. Server files, GPUs and model presence have not been verified.

## What exists

- `gear_reference.py`: a NumPy, unoptimized reference of paper equations 5–10 for a single already-recorded layer pass. A boolean mask marks experts retained; router output must come from the original model and original top-k weights are not renormalized. Calibration fits weighted scales and errors on co-activations, with a configurable minimum count (default 16, an adaptation; use 1 to match the paper's stated non-empty rule). Gated proxy uses threshold, mean is fallback; low-rank residual is a forward function only. Indices break equal-error ties, rather than original router top-k order; this is a known deviation.
- `test_gear.py`: synthetic tests only; no model or hardware test.
- `split_data.py`: splits existing `train.jsonl` by text hash into calibration (75%), distillation (15%) and dev (10%); checks exact normalized overlap against the separate `eval.jsonl`. It cannot detect paraphrases, shared dataset passages, benchmark contamination, or training-data overlap. Keep the original eval and benchmark sets untouched.

## What is missing

No Inkling GGUF activation/route capture, REAP mask estimation, differentiable end-to-end KL distillation, threshold NLL search, physical expert removal, export, PolyStrata integration, full-model metrics or benchmarking are implemented. The code cannot yet optimize or run the model. A compatible runtime for GGUF weights, extra loop-pass-aware tracing, and a differentiable teacher/student backend must be implemented and validated first. Transformers and GGUF may use different weights/precision; report any change and remeasure baseline on identical inputs. The three loop passes reuse weights; statistics and residual sharing across passes need a deliberate policy and validation. Existing `--tail-skip 4` changes the model; compare like with like and separately measure with it disabled.

## Dataset preparation on server

Use the previous project's data.py and exact identifiers if the files are missing. Generate into a NEW directory; do not overwrite the old run:

```bash
cd ~/FFN-to-MoE
source .venv/bin/activate
python data.py --output "$HOME/inkling-gear2-data/raw" --per-domain 4096 --eval-per-domain 256
python /path/to/inkling-gear2/split_data.py --train "$HOME/inkling-gear2-data/raw/train.jsonl" --eval "$HOME/inkling-gear2-data/raw/eval.jsonl" --out "$HOME/inkling-gear2-data/splits"
```

If existing train/eval JSONL files are usable, point the script at them instead. Retain evaluation data separately; verify dataset versions, split provenance, hashes, benchmark disjointness and licenses. Texts for code, maths, QA and general language come from the prior experiment, not from model activation traces.

## Reproduction status

Paper: https://arxiv.org/html/2611.20616v1. Original GEAR² calibrates routing co-activations and trains one missing-mass-weighted low-rank residual per layer by end-to-end forward KL. It freezes original model weights, uses rank 32, 64 steps, AdamW 5e-4, temperature 1, gradient clipping 1; threshold is selected on separate dev data. The paper did not test Inkling and looped-layer adaptation is not specified. We have not located official source code. The included numerical reference is not a replacement for end-to-end distillation.

Test with `python test_gear.py` (NumPy needed). Only synthetic CPU tests have been run. No promises about 2x3090 fit, speed, quality or GEAR² correctness of an eventual implementation can be made without executing it.
