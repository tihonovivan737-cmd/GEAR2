# GEAR² for Inkling 2 Mini — research implementation

**Experimental:** the pipeline is CPU-tested on a tiny random Inkling2Loop, not the real 26B model or two RTX 3090. PolyStrata integration is out of scope.

**The requested UD-Q2_K_XL GGUF is not supported yet.** Transformers 5.25.1 does not list `inkling2_loop` as a supported GGUF architecture; gguf 0.19.0 also cannot parse one of this file's tensor types (42). The program fails explicitly rather than silently using different weights. A verified GGUF loader and differentiable adapter for its packed expert tensors are still needed. Unsloth has a separate experimental packed-GGUF implementation, but it has not been integrated or tested here.

The implementation accepts an Inkling2Loop Transformers model with unpacked floating-point expert tensors. That is a different baseline from the requested Q2 GGUF; never report its measurements as Q2 results. The actual model could require more memory than two 24-GB cards provide.

## Pipeline

1. Split the previous experiment's training JSONL deterministically into calibration, distillation and dev, checking exact normalized text overlap with untouched held-out eval. Near-duplicates or benchmark contamination require independent investigation.
2. Freeze original parameters and collect expert outputs, original routing indices and weights, including repeated loop visits. **Adaptation:** pool statistics and share a residual across visits of each physical layer; the paper did not test looped Inkling.
3. Rank experts by router-weighted output norm (REAP-inspired), prune 25% by default, retain original router and original route weights.
4. Fit paper-style weighted pairwise scales. Use the best co-activated retained expert if reliable, otherwise the removed expert's calibrated mean. Choose threshold using dev NLL, never held-out eval.
5. Train a rank-32 `missing_mass * B @ A @ x` residual with end-to-end forward KL distillation, frozen original parameters, AdamW, 64 steps and clipping. This is a research reference implementation, not authors' released code.
6. Compare teacher, GEAR and GEAR² on the same held-out text for perplexity and on ARC-Challenge, CommonsenseQA, MMLU high-school math and CS. The scripts save counts, scores, greedy generation throughput, sampled process RSS and per-GPU process usage. Routed-expert parameter uses per token include loop visits and exclude attention; they are not total unique active parameters. Generation disables KV cache and is not production throughput.
7. Optional `--compact` physically removes pruned rows from unpacked floating-point expert tensors, validating unchanged logits before/after. `compacted-experts.pt` is an overlay, not a standalone model: load the exact same base checkpoint, then call `gear2_torch.load_compacted(model, path)`. This initially loads the full checkpoint. `gear2.pt` contains only calibration and residual weights.

## Setup

First install a CUDA PyTorch build suitable for the server using the official PyTorch installation selector. Then:

```bash
git clone https://github.com/tihonovivan737-cmd/GEAR2.git
cd GEAR2
python3 -m venv .venv --system-site-packages
source .venv/bin/activate
pip install -r requirements.txt
python -m unittest -v test_torch
python smoke_pipeline.py
```

The smoke test needs no model download or GPU. It verifies calibration, distillation, compaction, and overlay reloading on a tiny randomized real Inkling2Loop model. Synthetic tests cannot establish real-model accuracy or correctness on packed weights.

## Prepare existing data

This reads the previous run but writes a new directory. If inputs are missing, use the previous project's `data.py` to prepare them in a separate directory; do not use Qwen's saved activations.

```bash
python split_data.py \
  --train ~/FFN-to-MoE/run-full-fp16/train.jsonl \
  --eval ~/FFN-to-MoE/run-full-fp16/eval.jsonl \
  --out ~/inkling-gear2-data/splits
```

## Run with unpacked floating-point Inkling weights

`MODEL` must refer to a verified local Transformers checkpoint with tokenizer/config and floating-point expert tensors; **this is not the UD-Q2_K_XL GGUF**. The first run should use low sample counts as a smoke test, then a new output directory for the full run. Two 24-GB GPUs are not guaranteed to fit the dequantized model, activations and logits; disk/meta offloading is rejected and CUDA OOM is possible.

```bash
MODEL=/path/to/unpacked-inkling-checkpoint
python experiment.py \
  --model "$MODEL" \
  --data ~/inkling-gear2-data/splits \
  --eval ~/FFN-to-MoE/run-full-fp16/eval.jsonl \
  --output ~/inkling-gear2-runs/smoke \
  --sequence-length 128 --calibration-samples 128 \
  --dev-samples 4 --distill-samples 4 --eval-samples 4 \
  --steps 2 --task-limit 0 --generation-tokens 4 --compact
```

Increase `--calibration-samples` if any expert was never observed. After a successful smoke run, start a new output directory with defaults:

```bash
python experiment.py \
  --model "$MODEL" \
  --data ~/inkling-gear2-data/splits \
  --eval ~/FFN-to-MoE/run-full-fp16/eval.jsonl \
  --output ~/inkling-gear2-runs/full --compact
```

`manifest.json` records arguments, versions, input hashes and source hashes; `gear2.pt` is the learned adaptation; `compacted-experts.pt` is the optional compressed overlay; `tasks.json` preserves selected questions; `results.json` is written after each evaluation mode. Metrics sample RSS and each GPU process every 100 ms and can miss brief peaks. Total process VRAM includes resident model memory. Run each mode in a fresh process for strict isolated peak comparison. `task_accuracy` refuses non-single-token answer labels; resolve tokenizer differences instead of silently changing the evaluation.

No speedup, memory saving, Q2 equivalence or retained model quality is claimed without real-device measurements. The existing laptop's `--tail-skip 4` changes behavior: any comparison must document or disable it.

Method reference: https://arxiv.org/html/2611.20616v1. The article uses different MoE models, 25%/50% pruning, 100 × 4096 calibration tokens, rank 32 and 64 distillation steps. Here defaults are smaller and route statistics are pooled across loop visits; this is an adaptation.
