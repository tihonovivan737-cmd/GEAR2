# Inkling 2 Mini full50 with PolyStrata

On the training server, activate the training environment and run:

```bash
python export_gguf.py
```

The exporter prints the chosen result directory and a SHA-256 digest. It selects the latest full50 manifest with a final checkpoint. For a particular run use `python export_gguf.py --result ~/inkling-gear2-runs/full50-XXXXXXXX/result`. It reads the pinned UD-Q2_K_XL GGUF from the run manifest (override with MODEL), and the learned masks, means, pair tables, rank-32 matrices and threshold from gear2.pt or compacted-experts.pt. It writes ~/models/Inkling-GEAR2-50.gguf exclusively. Allow 5 GiB free. Each physical layer keeps 64 of 128 experts. The retained original quantized bytes and per-expert scales are gathered in ascending original index order. This relies on the frozen backbone used by this project.

Transfer this single file and verify its SHA-256. The extra gear2 tensors require the patched engine. A standard reader may load the compact 64-way router and silently omit compensation. Use the GEAR2 launcher.

## Rebuilding the engine

The patch targets [PolyStrata 4106d1a](https://github.com/simplexai-labs/PolyStrata/tree/4106d1a7c1dc37db8c0dd4d51261699d2cb65f4e). In that checkout, from a VS 2022 x64 developer prompt with CUDA 12.9, Ninja and CMake (architecture 86 for the target laptop):

```text
git apply /path/to/GEAR2/polystrata-gear2.patch
cmake -S engine -B build-gear2 -G Ninja -DSTRATA_ENABLE_CUDA=ON -DSTRATA_BUILD_TESTS=OFF -DCMAKE_CUDA_ARCHITECTURES=86 -DCMAKE_BUILD_TYPE=Release
cmake --build build-gear2 --target strata-poly -j 4
```

Use a dedicated directory for strata-poly.exe, the original Inkling tokenizer pack and these engine flags:

```text
--model Inkling-GEAR2-50.gguf --max-context 32768 --window 1 --no-graphs --prompt-batch 8 --no-draft --lookup 0
```

Single GPU, one sequence. The CPU computes original 128-way router scores, top-8 selection, proxy coefficients, mean fallback and missing-mass residual. PolyStrata executes the selected compact experts and adds the correction before the FFN convolution. Proxy weights are folded into the retained routes. This changes accumulation order. Quantized inference, top-k tie order and rounding can differ from the decoded PyTorch evaluation. Measure accuracy and speed on the trained file separately.
