# `ese-moe-trainer` (`ESE-Train`)

**Hardware-Calibrated Asymmetric Multi-GPU Double-Buffered Frozen-Expert Streaming Trainer for Sparse MoE Models** — the companion local training engine for **[`Expert Streaming Engine (ESE)`](https://github.com/xero00000/expert-streaming-engine)** (`v2.9.0+`), enabling **100% local, `$0` cloud-cost SFT, RPO-DPO, and Async `REINFORCE-K` (`arXiv:2612.27713`) post-training** on heterogeneous consumer GPU rigs.

**[Main Inference Engine: ESE (`expert-streaming-engine`) →](https://github.com/xero00000/expert-streaming-engine)** ·
**[Bit-Exact INT4 RL Lab: `zerodrift-intrl`](https://github.com/xero00000/zerodrift-intrl)** ·
**[Flagship Locally-Trained Models: `Alembic-v4` (HF)](https://huggingface.co/xero0000/Qwen4-35B-Alembic-v4)** ·
**[`Alembic-v3` (HF)](https://huggingface.co/xero0000/Qwen4-35B-Alembic-v3)** ·
**[Discord Community](https://discord.gg/A7cHGupjKx)** ·
**[Systems Paper](https://huggingface.co/xero0000/Qwen4-35B-Alembic-v3/blob/main/paper/PAPER.md)**

[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![Companion Engine: ESE](https://img.shields.io/badge/companion%20engine-ESE%20v2.9.0-emerald.svg)](https://github.com/xero00000/expert-streaming-engine)
[![Companion Lab: ZeroDrift-IntRL](https://img.shields.io/badge/companion%20lab-ZeroDrift--IntRL-7c3aed.svg)](https://github.com/xero00000/zerodrift-intrl)
[![Discord Community](https://img.shields.io/badge/Discord-Join%20ESE%20Community-5865F2.svg?logo=discord&logoColor=white)](https://discord.gg/A7cHGupjKx)

> **Proven in Production:** `ese-moe-trainer` trained **[`xero0000/Qwen4-35B-Alembic-v3`](https://huggingface.co/xero0000/Qwen4-35B-Alembic-v3)** (56.4B total params w/ PLE, 3B active) 100% locally on 3 consumer GPUs (`RTX 3060 Ti 8G + RTX 2080 SUPER 8G + RTX 3080 10G`, 26 GB aggregate VRAM) — pushing official **KernelBench L1+L2 (`n=200`, FP32 `1e-4`)** by **`+8.0 pp` 1-shot (`61.5% fast_0 / 42.5% fast_1`)** and **`+7.5 pp` 2-turn (`72.0% fast_0 / 52.5% fast_1`)**, surpassing **`Fable 5.1`** and **`Claude Opus 5.5`** on Level 2 Triton kernel fusion (`62.0%` 1-shot / `72.0%` 2-turn)!

![ese-moe-trainer Architecture and Measured Telemetry](assets/fig3_ese_moe_trainer_systems.png)

## Why `ESE-Train`?

Post-training a 35B–56B sparse Mixture-of-Experts (MoE) model on mixed consumer GPUs (e.g., an `RTX 3080 10G` on PCIe Gen4 x16 paired with an `RTX 3060 Ti 8G` on x4 and an `RTX 2080 SUPER 8G` on x1) breaks naive multi-GPU training in four ways:
1. **Static `device_map="auto"` OOMs** as soon as total expert bytes + activations + optimizer states exceed aggregate VRAM.
2. **Naive single-GPU block swapping** leaves secondary GPUs idle and pays full PCIe transfer cost on *every microbatch* (`2 × M` sweeps per optimizer step).
3. **Homogeneous BF16 casts** cripple Turing (`sm_75`) GPUs to software-emulated ~5 TFLOPS instead of ~72 TFLOPS native FP16 Tensor Cores.
4. **Rotational HDD mmap stalls (`ROTA=1`)** silently crush random 4 KiB page-fault throughput on large per-layer-embedding (PLE) / GGUF models (~80 IOPS).

`ESE-Train` solves all four with a modular 7-part memory-hierarchy co-design:
- **Live Hardware Probing, Profile Caching & Storage Audit (`ese_train/hardware.py`)**: Measures real pinned H2D/D2H PCIe bandwidth, free VRAM, and FP16 vs. BF16 Tensor Core TFLOPS on every GPU, caches machine-fingerprinted profiles (`ese-train profile`), and flags rotational HDDs (`ROTA=1`) via `check_storage_tier()`.
- **Compute-Balanced Asymmetric Pin-First Placement (`ese_train/planner.py`)**: Pins **100% statically resident layers** onto slow-PCIe GPUs (zero expert PCIe traffic over x1/x4 links!), balances layer counts by probed effective architecture throughput (`balance_pipeline_compute=True`), and routes all streaming exclusively through the fastest PCIe link (`Gen4 x16`).
- **Auto-Tiered Zero-Stall Checkpoints (`ese_train/ckpt_compress.py`, `ese_train/layer_major.py`)**: Compresses slow-PCIe GPU activation checkpoints on-VRAM via fused Triton Group-64 symmetric `INT8` (`1.94×`, `0.99998` cosine) or packed `INT4` (`3.76×`, `0.994` cosine) so zero checkpoint bytes ever stall over PCIe x1/x4, while fast-PCIe GPUs use a reusable pinned host slab with async D2H saves and backward lookahead H2D prefetch on a dedicated CUDA stream.
- **Concurrent Multi-GPU 1F1B Wave Pipelining & Microbatch Stacking (`ese_train/layer_major.py`)**: Overlaps all GPU stages concurrently with strict BWD-over-FWD 1F1B priority scheduling (`pipeline_waves=4..8`, bounded `O(S - stage)` in-flight checkpoint memory), VRAM-aware microbatch stacking (`fwd_batch_size`, `bwd_batch_size`) that amortizes 256-expert `IQ4_XS` MoE grouped GEMMs by `2–3×`, and active-slot eviction protection with bidirectional ping-pong ring reuse (`ese_train/streamer.py`).
- **Mixed-Architecture Per-Stage Precision & Turing Tensor Core Fast Paths (`ese_train/layer_major.py`, `ese_train/fast_kernels.py`)**: Runs Ampere+ (`cc >= 8.0`) stages in native `BF16` and Turing (`cc < 8.0`) stages in native `FP16` Tensor Cores with local stage gradient scaling (`128×`), explicit-KV CUTLASS Memory-Efficient SDPA (`5.0×` faster on `sm_75`), and FP16 Tensor Core chunked Gated Delta Rule (`1.52×` faster on `sm_75`, `1.000000` cosine parity).
- **Double-Buffered Frozen-Expert-Only Ping-Pong Ring (`ese_train/streamer.py`)**: Keeps dense weights (`~38 MiB/layer`) and trainable LoRA permanently resident on-GPU while streaming *only* frozen 4-bit routed experts (`~416 MiB/layer`) from page-locked pinned host RAM on an async CUDA copy stream with GPU-side event fences (`O(2 × layer_exps)` streaming VRAM regardless of total expert count).
- **Layer-Major Microbatch Amortization (`ese_train/layer_major.py`)**: Sweeps all `M = grad_accum` microbatches through each fetched layer before advancing, reducing PCIe weight traffic by **`M×`** (plus free `ring_slots`-layer cache hits at every forward→backward turnaround) while holding peak activation VRAM to **1 layer × 1 microbatch**.
- **Single-Decode Vocab-Tiled Online-Softmax `lm_head` & Zero-Copy Triton Kernels (`ese_train/loss.py`, `ese_train/fast_kernels.py`)**: Computes exact FP32 Cross-Entropy, pairwise RPO-DPO, and `REINFORCE-K` across 248,320-token vocabularies with **1× vocab decode total for Fwd+Bwd** (`6.82 s → 0.58 s`, **`11.8×` faster**, `<250 MiB` VRAM), alongside `UNSLOTH_GGUF_KERNELS=zoo` Triton GGUF ops, zero-copy channel-first Triton `causal_conv1d`, safe `is_causal=True` GQA SDPA, compute-dtype LoRA (`FP32StateAdamW`), and single-sync multi-GPU `_foreach_norm` gradient clipping.
- **Host-RAM Frozen Embedding Offload (`ese_train/planner.py`, `ese_train/model_adapter.py`)**: Automatically keeps frozen large vocabulary embedding tables (`~1 GiB` for 248K vocab) in host RAM (`0.00 GiB` Stage-0 VRAM, moving only RoPE to GPU), freeing enough VRAM on Stage 0 to rebalance the 40-layer `Qwen4-35B` split to `10 / 7 / 23` and finish all 3 heterogeneous GPUs within ~10% of each other.
- **Native `torch._grouped_mm` Chunked GGUF MoE & Exact `1×`-Decode Recompute-Skip (`ese_train/fast_kernels.py`)**: Dispatches chunked GGUF expert dequantization into native `torch._grouped_mm` (`1.35×–1.47×` faster FWD on `sm_86`, eliminates the 256-iteration Python loop on `sm_75`) and stashes compact `[B*T, H]` routed-MoE outputs during forward so backward skips 100% of MoE forward recompute while executing an exact `1×`-decode fused chunked backward for both `hidden_states` and `top_k_weights` (`1.32×–1.66×` faster across all 3 GPUs, `global_grad_cos = 1.000` across all 1,188 LoRA tensors).
- **Wave-Batched `1×`-Decode `lm_head` & Zero-Pad Dynamic Bucketing / FFD Packing (`ese_train/loss.py`, `ese_train/packing.py`)**: Concatenates all valid supervised tokens across every microbatch in a wave so the 248,320-token `Q6_K` `lm_head` decodes **once per wave** across SFT (`head = 0.74–1.24 s`), RPO-DPO (`head = 0.31 s`), and reference-logprob precomputation, paired with automatic `align_to=64` zero-pad length bucketing (`bucket_and_trim_microbatches`, `bucket_and_trim_rpo_pairs`) and zero-cross-bleed FFD dense sequence packing (`pack_sft_sequences`).
- **Zero-Quant-Drift `ESE` Rollout Bridge & GGUF LoRA Export (`ese_train/ese_rollout.py`, `ese_train/gguf_export.py`)**: Shares the **exact same single quantized GGUF** between `ESE v2.9.0` rollouts and `ESE-Train` packed `IQ4_XS`/`Q4_K` backprop, and exports native F16 GGUF LoRAs for instant hot-loading.
- **Native `FuseSpec` (`arXiv:2612.37709`) Self-Speculative Training & Single-File GGUF Export (`ese_train/fusespec.py`)**: Trains **Row-Gated LoRA** (`h_t=0` bit-exact `0.0`-diff verification bypass, `h_t=1` drafting suffix across Attention `q/k/v/o` + hybrid GDN `in_proj_qkv`/`out_proj`), the **top-256 Bigram Correction Head**, and the **4-layer causal Micro-Verifier** with early-layer tap fusion via Algorithm 2 two-round soft-carry joint training (`fusespec_layer_major_step`), and exports ONE self-contained `.gguf` bundle (`export_fusespec_to_gguf`) directly loadable in `ESE` (`--spec-type fusespec --fusespec-adapter`).

## Measured End-to-End Benchmarks (`Qwen4-35B-A3B`, 26 GiB Total VRAM, `$0` Cloud Cost)

Evaluated live on a heterogeneous consumer desktop (`RTX 3080 10G [Gen4 x16, 22.4 GiB/s]` + `RTX 3060 Ti 8G [x4, 2.65 GiB/s]` + `RTX 2080 SUPER 8G [x1, 0.70 GiB/s]`, `47 GiB` host RAM, NVMe SSD) training full **40-layer `Qwen4-35B-A3B`** (`56.4B` total params w/ PLE, `256` routed experts, `UD-IQ4_XS` packed GGUF, rank-64 shared-backbone LoRA = `222.1M` trainable params, `expert_tensors = 0`):

### Live Training & Streaming Telemetry

| Workload (40-Layer `Qwen4-35B` `UD-IQ4_XS`) | Context / Batch | Wall Time | Throughput | H2D Traffic / Step | Peak VRAM (`3060 Ti` / `2080S` / `3080`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Sprint-3 Full Stack SFT (`waves=8`, `--int8-frozen`, `10/7/23`)** | **`T=2048`, `M=16`** | **`25.62 s/step`** (`head=1.24s`) | **`1,239.1` tok/s** *(7.7× vs v0.1!)* | **`97.5 GiB`** overlapped | **`6.48 / 6.42 / 7.41 GiB`** (0 OOM) |
| **Sprint-3 Full Stack SFT (`waves=4`, `--int8-frozen`, `10/7/23`)** | **`T=2048`, `M=8`** | **`14.76 s/step`** (`head=0.74s`) | **`1,075.3` tok/s** *(6.7× vs v0.1!)* | **`48.8 GiB`** overlapped | **`6.46 / 6.42 / 7.41 GiB`** (0 OOM) |
| **Sprint-3 Zero-Pad Bucketed RPO-DPO (`4` pairs, `1×` wave head)** | **`T=1216` (from `2048`)** | **`9.51 s/step`** (`head=0.31s`) | **`1,723.2` eq-pad tok/s** *(5.7× vs v0.1!)* | overlapped | **`< 6.5 / 6.5 / 7.4 GiB`** (0 OOM) |
| **Sprint-3 Padded RPO-DPO (`4` pairs, `1×` wave head)** | **`T=2048`, `M=8`** | **`13.90 s/step`** (`head=0.33s`) | **`1,178.7` seq tok/s** *(3.9× vs v0.1!)* | overlapped | **`< 6.5 / 6.5 / 7.4 GiB`** (0 OOM) |
| **Sprint-2 Balanced 1F1B SFT (`waves=8`, `--int8-frozen`)** | **`T=2048`, `M=16`** | **`30.54 s/step`** | **`1,039.4` tok/s** *(6.5× vs v0.1!)* | **`117.0 GiB`** overlapped | **`6.43 / 6.58 / 6.93 GiB`** (0 OOM) |
| **Sprint-2 Balanced 1F1B SFT (`waves=4`, `--int8-frozen`)** | **`T=2048`, `M=8`** | **`17.32 s/step`** | **`916.4` tok/s** *(5.7× vs v0.1!)* | **`58.5 GiB`** overlapped | **`6.43 / 6.58 / 6.93 GiB`** (0 OOM) |
| **Sprint-2 Async `REINFORCE-K` (`waves=4`, `--int8-frozen`)** | **`T=2048`, `M=8`** | **`17.77 s/step`** | **`893.3` tok/s** *(2.4× vs Sprint 1!)* | **`52.0 GiB`** (`303 ms`) | **`5.93 / 6.47 / 7.26 GiB`** (0 OOM) |
| **Sprint-2 Serial Stacked SFT (`waves=1`, `--int8-frozen`)** | **`T=2048`, `M=8`** | **`29.74 s/step`** | **`533.7` tok/s** *(1.6× vs Sprint 1!)* | **`13.0 GiB`** (`779 ms`) | **`6.01 / 6.58 / 7.94 GiB`** (0 OOM) |
| **Sprint-1 Warm SFT (`T=2048, M=8`, `--int8-frozen` + `zoo` Triton)** | **`T=2048`, `M=8`** | **`47.70 s/step`** (`head=0.59s`) | **`332.7` tok/s** *(~2× vs v0.1!)* | **`11.38 GiB`** (`608 ms`) | **`6.85 / 7.27 / 6.53 GiB`** (0 OOM) |
| **`Alembic-v3` Clean Native-Jinja SFT (`40` steps, v0.1 baseline)** | **`T=2048`**, `M=8` | **`~40 min`** | **`150–170` tok/s** | **`13.0 GiB`** (`32` fetches) | **`6.40 / 6.72 / 7.96 GiB`** (0 OOM) |
| **`Alembic-v3` Clean RPO-DPO (`31` steps, v0.1 baseline)** | **`T=2048`**, `M=8` | **`~28 min`** | **`95–130` tok/s** | **`13.0 GiB`** overlapped | **`6.40 / 6.72 / 7.96 GiB`** (0 OOM) |

### Official Post-Training Gain (`Alembic-v2` → Local 3-GPU `Alembic-v3`, Verified on Blackwell G4)

| Benchmark (`UD-IQ4_XS`, Strict FP32 `1e-4`, `--jinja`, `effort="high"`) | `Alembic-v2` (Cloud Base) | **`Alembic-v3` (100% Local 3-GPU)** | Delta |
| :--- | :---: | :---: | :---: |
| **Official KernelBench L1+L2 (`n=200`, 1-Shot)** (`fast_0` / `fast_1_e`) | `53.5%` / `34.5%` | **`61.5%` / `42.5%`** *(L2 `62.0%`!)* | **`+8.0 pp` / `+8.0 pp`** |
| **Official KernelBench L1+L2 (`n=200`, 2-Turn)** (`fast_0` / `fast_1_e`) | `65.0%` / `45.0%` | **`72.0%` / `52.5%`** *(L2 `72.0%`!)* | **`+7.0 pp` / `+7.5 pp`** |
| **Dynamic-Shape KernelBench L1+L2 (`n=40`, 1-Shot, 3 Odd Shapes)** | — | **`52.5%` dyn `fast_0` (`91.3%` ret.) · L2 `65.0%` / `50.0%` `fast_1`** | [Harness & Receipts →](eval/kernelbench_dynamic/README.md) |
| **Multi-File Repo-Repair (`Orig-6`)** | `5/6` (`83.3%`) | **`6/6` (`100.0%`)** | **`+16.7 pp`** |
| **Median Pass@1 Thinking Length (`KB-200`)** | `4,309` chars | **`3,788` chars** *(5.3× vs Base)* | **`-12.1%`** |

### Exact Numerical Parity (`tests/test_parity_synthetic_moe.py`)
- **Chunked FP32 `REINFORCE-K` vs. full-logit PyTorch:** `loss_diff = 2.38e-07`, `max_grad_diff = 5.40e-08`.
- **3-GPU Heterogeneous (`BF16` + Turing `FP16` + 2-slot double-buffered ring) vs. single-GPU PyTorch autograd across 48 LoRA tensors:** **`min_cosine = 0.999957`, `max_abs_diff = 1.33e-05`**.
- **3-GPU Concurrent 1F1B Wave Pipeline + Microbatch Stacking + Group-64 Compressed Checkpoints:** `waves=2` INT8 achieves **`min_cosine = 0.999933`** across 48 LoRA tensors; pairwise RPO-DPO `waves=1` vs `waves=2` achieves **`loss_diff = 0.00`**, **`min_cosine = 0.999991`**; Turing FP16 GDN achieves **`cos_y = 1.000000`, `cos_gq = 1.000000`**.
- **Sprint-3 Live 40-Layer `Qwen4-35B` Parity & 12-Test Suite:** Full 40-layer Sprint-3 (`1×`-decode MoE recompute-skip + `torch._grouped_mm` + host-RAM frozen embeddings + `1×`-decode wave `lm_head`) matches baseline at **`loss_diff = 0.00`** and **`global_grad_cos = 1.000`** across all `1,188` LoRA tensors; synthetic 3-GPU host-embed + `1×`-decode wave-head achieves **`loss_diff = 0.00`, `min_cosine = 0.999998`** (all `12/12` CPU + 3-GPU tests passing).
- **Native `INT8` Tensor Core Frozen-Linear (`ese_train/int8_ops.py`, `tests/bench_int8_rig.py`):** Auto-dispatches fused Triton `INT8×INT8` GEMM + register epilogue on Ampere (`sm_86`) and cuBLASLt IMMA (`torch._int_mm`) on Turing (`sm_75`) using **one single 1-byte/param INT8 weight copy** (`2×` smaller VRAM). Lifts the 3-GPU rig from **`209.4 TFLOPS` (16-bit) → `384.4–401.4 TOPS` (`1.84×–1.91×`)**, runs `1.19×–1.25×` faster end-to-end on `M=4096` LoRA Fwd+Bwd across all 3 GPUs, and preserves **`0.99999` LoRA gradient cosine parity** vs. FP32 (`load_gguf_packed_on_cpu(..., int8_frozen=True)`).
- **Cross-Repo `FuseSpec` Parity (`tests/test_fusespec.py` ↔ `ESE` `test-fusespec`):** `RowGatedLoRALinear` verification bypass achieves **`0.0` max diff** (PyTorch & live 3-GPU `Qwen4-35B` `1×` vs `50×` scale); exported single-file `.gguf` heads match `ESE` C++ to **`2.09e-07`** (Bigram probs) and **`2.98e-08`** (4-layer Micro-Verifier + tap fusion); live 3-GPU 40-layer `Qwen4-35B` training (`100` Row-Gated LoRA modules) → single `66.16 MiB` `.gguf` export → `ESE` `llama-cli --spec-type fusespec` achieves **exact character-for-character greedy parity**.

## Quickstart

```bash
# 1. Install in editable mode
pip install -e .

# 2. Calibrate and cache your rig's PCIe bandwidth, FP16/BF16 TFLOPS, VRAM & storage tier
ese-train profile --check-path /path/to/model.gguf

# 3. Run the 3-GPU heterogeneous numerical parity test suite (BF16 + Turing FP16 + Streamed)
python tests/test_parity_synthetic_moe.py

# 4. Benchmark live 40-layer Qwen4-35B GGUF streaming SFT + Async REINFORCE-K
python tests/test_qwen4_local_step.py --gguf /path/to/Qwen4-35B-Alembic-v2-UD-IQ4_XS.gguf
```

## License
Apache-2.0.
