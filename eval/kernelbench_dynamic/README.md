# KernelBench Static + Dynamic-Shape Side-by-Side Eval Harness

Standalone, reproducible OpenAI-compatible evaluation harness comparing local `ESE` checkpoints (`Qwen4-35B-Alembic-v3`, `v2`, base) apples-to-apples against hosted cloud APIs (QwenCloud / DashScope, vLLM, SGLang, OpenRouter) on official `ScalingIntelligence/KernelBench` L1+L2 problems under **both static official shapes and unseen odd/non-power-of-2 dynamic runtime shapes**.

## Anti-Cheat & Dynamic-Shape Verification Guarantees (`dynamic_verifier.py`)

1. **Subprocess Isolation:** Every kernel compiles and runs inside a dedicated subprocess with isolated `TRITON_CACHE_DIR` and `TORCH_EXTENSIONS_DIR`.
2. **Static AST Audit:** Blocks private PyTorch internals, `eval`/`exec`, and submissions lacking `class ModelNew` + `@triton.jit` / CUDA `load_inline`.
3. **Runtime Kernel-Launch Proof:** Hooks `triton.runtime.jit.JITFunction.__getitem__` and `torch.utils.cpp_extension.load_inline` to guarantee a custom GPU kernel actually executes during `ModelNew.forward()` on both static and dynamic shapes.
4. **Static Verification (5 Hidden Value Perturbations):** Checks `orig`, `3x`, `0.01x`, `-x`, and `|x|` at strict FP32 `atol=1e-4, rtol=1e-4` (also tracking official `1e-2`).
5. **Dynamic-Shape Verification (3 Auto-Validated Unseen Shapes):** Synthesizes odd / non-power-of-2 batch-shrink, batch-grow, spatial, and inner-dimension shapes (pre-validated against PyTorch `ref_model` so weight/channel invariants stay 100% legal), explicitly measuring `dynamic_fast0`, `dynamic_fast1`, `dynamic_retention_pct`, and `shape_hardcoded_count`.
6. **Consumer-GPU Memory Hygiene:** Runs CPU-staged sequential verification (peak `2×` tensor VRAM instead of `5×`), lazy one-at-a-time dynamic recipe materialization, and transparently tracks `static_vram_scaled_count` if a 6–8 GiB H100-sized reference tensor exceeds local GPU VRAM (0/20 scaled on Level 2; 10/20 batch-scaled on Level 1 on a 10 GB RTX 3080).

## Verified Local Baseline (`Qwen4-35B-Alembic-v3`, `UD-IQ4_XS`, 1-Shot, RTX 3080 10G)

Full receipt with generated `ModelNew` source code and per-shape errors: [`results/alembic_v3_local_kb40.json`](results/alembic_v3_local_kb40.json) (40 stratified official KernelBench problems: every 5th problem across Level 1 + Level 2).

| Model / Run | Scope | Compiled | Static `fast_0` (`1e-4` / `1e-2`) | Static `fast_1` | Dynamic `fast_0` (`1e-4` / `1e-2`) | Dynamic `fast_1` | Dyn Retention (`1e-4` / `1e-2`) | Hardcoded | Med Speedup (St / Dyn) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Qwen4-35B-Alembic-v3` (`UD-IQ4_XS`, 1-shot)** | **L1+L2 (n=40)** | `82.5%` | `57.5%` / `60.0%` | `32.5%` | **`52.5%`** / **`57.5%`** | **`30.0%`** | **`91.3%`** / **`95.8%`** | `2` | `1.03×` / `1.05×` |
| **`Qwen4-35B-Alembic-v3` (`UD-IQ4_XS`, 1-shot)** | **L1 (n=20)**\* | `75.0%` | `45.0%` / `50.0%` | `15.0%` | **`40.0%`** / **`45.0%`** | **`10.0%`** | **`88.9%`** / **`90.0%`** | `1` | `0.96×` / `0.99×` |
| **`Qwen4-35B-Alembic-v3` (`UD-IQ4_XS`, 1-shot)** | **L2 (n=20)** | `90.0%` | `70.0%` / `70.0%` | `50.0%` | **`65.0%`** / **`70.0%`** | **`50.0%`** | **`92.9%`** / **`100.0%`** | `1` | `1.10×` / `1.08×` |

> \*On a 10 GB RTX 3080, 10/20 Level 1 problems ship 4–8 GiB single-tensor H100 shapes (`21_Sigmoid`, `46_Average_Pooling_3D`, etc.) that exceed 10 GB even for PyTorch eager (`ref_model`), so their batch dim is transparently scaled down (`static_vram_scaled=true`); all 20/20 Level 2 problems run at 100% unmodified official shapes (`static_vram_scaled_count=0`). On >=24 GB GPUs (RTX 3090/4090, L40S, A100, H100), `static_vram_scaled_count=0` across both levels.

## Quickstart

### 1. Local `ESE` (`llama-server --jinja`, Two-Phase Zero-VRAM-Contention Mode)

```bash
# Phase 1: generate while llama-server holds the GPUs
python3 eval/kernelbench_dynamic/run_eval.py \
  --name "Qwen4-35B-Alembic-v3 (UD-IQ4_XS, 1-shot)" \
  --base-url http://127.0.0.1:18149/v1 \
  --api-style ese \
  --subset-per-level 20 \
  --turns 1 \
  --effort high \
  --max-tokens 6144 \
  --parallel-gen 1 \
  --generate-only \
  --out eval/kernelbench_dynamic/results/alembic_v3_local_kb40.json

# Stop llama-server so verification gets 100% clean VRAM and timing, then Phase 2:
python3 eval/kernelbench_dynamic/run_eval.py \
  --name "Qwen4-35B-Alembic-v3 (UD-IQ4_XS, 1-shot)" \
  --base-url http://127.0.0.1:18149/v1 \
  --api-style ese \
  --subset-per-level 20 \
  --turns 1 \
  --effort high \
  --cuda-device 0 \
  --verify-only \
  --out eval/kernelbench_dynamic/results/alembic_v3_local_kb40.json
```

### 2. Hosted QwenCloud / Alibaba Cloud DashScope (Exact Apples-to-Apples)

```bash
export DASHSCOPE_API_KEY="sk-..."
python3 eval/kernelbench_dynamic/run_eval.py \
  --name qwencloud-hosted-qwen4 \
  --base-url https://dashscope-intl.aliyuncs.com/compatible-mode/v1 \
  --model qwen4-35b-a3b \
  --api-key-env DASHSCOPE_API_KEY \
  --api-style qwencloud \
  --subset-per-level 20 \
  --turns 1 \
  --effort high \
  --cuda-device 2 \
  --out eval/kernelbench_dynamic/results/qwencloud_qwen4_kb40.json
```

### 3. Generate Side-by-Side Comparison Table + Biggest Per-Prompt Flips

```bash
python3 eval/kernelbench_dynamic/compare_reports.py \
  eval/kernelbench_dynamic/results/qwencloud_qwen4_kb40.json \
  eval/kernelbench_dynamic/results/alembic_v3_local_kb40.json
```
