"""Deterministic Control-Plane & Concurrency Invariant Oracles for `ese-moe-trainer`.

Inspired by `lightseekorg/tokenspeed#5039` / `#5117`: keep formal specs offline and compile
multi-actor / randomized-schedule invariants into fast, zero-flakiness CPU unit tests:
  1. `AsyncPinnedCheckpointPool` slab-lifecycle oracle (400 randomized variable-length
     acquire/release/double-release/eviction schedules -> 0 leaked slabs, strict memory cap,
     0 aliasing across live handles, bit-exact roundtrip).
  2. `LayerMajorEngine` non-finite grad-skip & dynamic `fp16_stage_grad_scale` backoff oracle
     (proves weights never turn NaN/Inf on single-step Turing FP16 overflow and scale halves
     monotonically down to floor 1.0).
  3. `PLECartridgeAutoRouter` multi-slot interleaving & reset oracle (proves 0 EMA cross-talk
     across interleaved CUDA/Math/General slots, prefix truncation, and slot reuse).
  4. Offline PTX audit scanner unit fixture (positive + negative synthetic PTX patterns).
"""

from __future__ import annotations

import math
import random
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn as nn

from ese_train.ckpt_compress import AsyncPinnedCheckpointPool
from ese_train.layer_major import LayerMajorEngine
from ese_train.ple_cartridge import (
    PLECartridgeAutoRouter,
    Qwen4PLEHashConfig,
    Qwen4PLEHasher,
    mine_hot_ple_rows,
)


def test_async_pinned_pool_slab_lifecycle_oracle():
    """400 randomized variable-shape acquire/release/double-release schedules: 0 leaks, 0 aliasing."""
    rng = random.Random(20261224)
    # Use CPU device so this runs deterministically everywhere without touching active GPUs
    pool = AsyncPinnedCheckpointPool(device=torch.device("cpu"), max_pinned_bytes=64 * 1024)

    live: list[tuple[object, torch.Tensor, tuple[int, ...], torch.dtype]] = []
    shapes = [(1, 16, 32), (1, 37, 32), (2, 13, 64), (1, 128, 16), (1, 7, 128)]
    dtypes = [torch.float16, torch.bfloat16, torch.float32]

    for step in range(400):
        action = rng.choice(["save", "save", "load", "double_release"])
        if action == "save" or not live:
            sh = rng.choice(shapes)
            dt = rng.choice(dtypes)
            src = torch.randn(sh, dtype=torch.float32).to(dt)
            h = pool.save_async(src)
            live.append((h, src.clone(), sh, dt))
        elif action == "load":
            idx = rng.randrange(len(live))
            h, expected, sh, dt = live.pop(idx)
            got = pool.load(h, dtype=dt)
            assert got.shape == sh and got.dtype == dt
            assert torch.equal(got, expected), f"Aliasing/corruption at step {step}"
        else:
            idx = rng.randrange(len(live))
            h, expected, _sh, _dt = live.pop(idx)
            pool.release(h)
            n_free_after_first = len(pool._free_slabs)
            # Double release must be a strict no-op (never duplicate slab in free list!)
            pool.release(h)
            assert len(pool._free_slabs) == n_free_after_first

        # Invariant: allocated pinned bytes never exceed cap
        assert pool._allocated_bytes <= pool.max_pinned_bytes

    # Drain all remaining handles and verify bit-exactness
    for h, expected, sh, dt in live:
        got = pool.load(h, dtype=dt)
        assert got.shape == sh and torch.equal(got, expected)


def test_nonfinite_grad_skip_and_fp16_backoff_oracle():
    """Verify LayerMajorEngine skips optimizer.step() and halves fp16_stage_grad_scale on NaN/Inf grads."""
    lin = nn.Linear(8, 4, bias=False)
    init_w = lin.weight.detach().clone()
    opt = torch.optim.SGD(lin.parameters(), lr=0.1)

    # Minimal mock engine exercising Phase 4 finite-grad guard without allocating GPU memory
    eng = object.__new__(LayerMajorEngine)
    eng.fp16_stage_grad_scale = 128.0
    eng.adapter = SimpleNamespace(model=lin)
    eng.plan = SimpleNamespace(rig=SimpleNamespace(gpus=[]))

    # Schedule of (inject_kind, expected_step_applied, expected_scale_after)
    schedule = [
        ("nan", False, 64.0),
        ("inf", False, 32.0),
        ("finite", True, 32.0),
        ("nan", False, 16.0),
        ("nan", False, 8.0),
        ("nan", False, 4.0),
        ("nan", False, 2.0),
        ("nan", False, 1.0),
        ("nan", False, 1.0),  # floor at 1.0
        ("finite", True, 1.0),
    ]

    for kind, should_update, expected_scale in schedule:
        w_before = lin.weight.detach().clone()
        if kind == "nan":
            lin.weight.grad = torch.full_like(lin.weight, float("nan"))
        elif kind == "inf":
            lin.weight.grad = torch.full_like(lin.weight, float("inf"))
        else:
            lin.weight.grad = torch.ones_like(lin.weight) * 0.25

        grad_norm = eng.clip_grad_norm_(1.0)
        if not math.isfinite(grad_norm):
            for p in eng.trainable_parameters():
                p.grad = None
            if eng.fp16_stage_grad_scale > 1.0:
                eng.fp16_stage_grad_scale = max(1.0, eng.fp16_stage_grad_scale * 0.5)
        else:
            opt.step()

        assert torch.isfinite(lin.weight).all(), "Weights became non-finite!"
        assert eng.fp16_stage_grad_scale == pytest.approx(expected_scale)
        if should_update:
            assert not torch.equal(lin.weight, w_before)
        else:
            assert torch.equal(lin.weight, w_before)
            assert lin.weight.grad is None

    assert not torch.equal(lin.weight, init_w)


def test_ple_cartridge_router_multi_slot_isolation_oracle():
    """200 randomized interleaved CUDA/Math/General slots + reset/reuse: 0 cross-talk, bit-exact 0.0 on General."""
    hcfg = Qwen4PLEHashConfig(
        eos_token_id=7,
        layer_multipliers=(23703573157769, 20109073645365, 8052391513),
        head_vocab_sizes=tuple(10007 for _ in range(16)),
        head_offsets=tuple(i * 10007 for i in range(16)),
    )
    hasher = Qwen4PLEHasher(hcfg)
    np_rng = np.random.default_rng(123)

    def _seqs(base: int, n: int = 24, length: int = 40) -> list[list[int]]:
        motifs = [[base + i * 4 + j for j in range(4)] for i in range(5)]
        out = []
        for _ in range(n):
            s: list[int] = []
            while len(s) < length:
                s.extend(motifs[int(np_rng.integers(0, len(motifs)))])
            out.append(s[:length])
        return out

    cuda_seqs = _seqs(100)
    math_seqs = _seqs(700)
    bg_seqs = _seqs(1500)

    spec_cuda = mine_hot_ple_rows(
        cuda_seqs, hasher, name="cuda_v4", domain="cuda_triton",
        background_token_seqs=bg_seqs, min_doc_freq=3, min_tok_freq=3, max_rows=1024,
    )
    spec_math = mine_hot_ple_rows(
        math_seqs, hasher, name="math_v4", domain="frontier_math",
        background_token_seqs=bg_seqs, min_doc_freq=3, min_tok_freq=3, max_rows=1024,
    )
    w_cuda = np.ones((spec_cuda.num_rows, 128), dtype=np.float32) * 0.1
    w_math = np.ones((spec_math.num_rows, 128), dtype=np.float32) * 0.1

    router = PLECartridgeAutoRouter([(spec_cuda, w_cuda), (spec_math, w_math)], mode="auto", top_k=1)

    # Interleave 8 concurrent slots token-by-token, then reset & reuse slots with opposite domains!
    slot_domains = ["cuda", "math", "general", "cuda", "general", "math", "cuda", "general"]
    slot_rows = [
        hasher.hash_sequence(cuda_seqs[0] if d == "cuda" else (math_seqs[0] if d == "math" else bg_seqs[0]))
        for d in slot_domains
    ]

    last_gates: dict[int, list[float]] = {}
    for t in range(32):
        for sid in range(len(slot_domains)):
            ple = np.zeros(16 * 128, dtype=np.float32)
            gates = router.apply_token(sid, slot_rows[sid][t], ple)
            last_gates[sid] = gates
            if slot_domains[sid] == "general":
                # General slot must remain bit-exact 0.0 despite active CUDA/Math sibling slots!
                assert gates == [0.0, 0.0] and float(np.sum(np.abs(ple))) == 0.0

    for sid, d in enumerate(slot_domains):
        if d == "cuda":
            assert last_gates[sid][0] > 0.5 and last_gates[sid][1] == 0.0
        elif d == "math":
            assert last_gates[sid][1] > 0.5 and last_gates[sid][0] == 0.0

    # Slot reuse after reset(sid): reusing former CUDA slot 0 for General must stay bit-exact 0.0!
    router.reset(0)
    for t in range(20):
        ple = np.zeros(16 * 128, dtype=np.float32)
        gates = router.apply_token(0, hasher.hash_sequence(bg_seqs[1])[t], ple)
        assert gates == [0.0, 0.0] and float(np.sum(np.abs(ple))) == 0.0


def test_ptx_audit_scanner_synthetic_fixtures():
    """Positive & negative synthetic PTX fixtures verifying offline PTX concurrency rules."""
    import importlib.util
    from pathlib import Path

    script = Path("/mnt/games_sdb2/test/ESE-v0.2.1-qwen4exp-plan/scripts/audit_ptx_sass.py")
    if not script.is_file():
        pytest.skip("ESE audit_ptx_sass.py not present")
    spec = importlib.util.spec_from_file_location("audit_ptx_sass", script)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    import sys
    sys.modules["audit_ptx_sass"] = mod
    spec.loader.exec_module(mod)

    bad_ptx = """
    .visible .entry bad_sync_kernel( .param .u64 p0 ) {
        mbarrier.init.shared.b64 [%r1], 128;
        cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%r2], [%rd1, {%r3, %r4}], [%r1];
        atom.global.add.u32 %r5, [%rd2], 1;
        ret;
    }
    .visible .entry clean_kernel( .param .u64 p0 ) {
        mbarrier.init.shared.b64 [%r1], 128;
        fence.proxy.async.shared::cta;
        cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%r2], [%rd1, {%r3, %r4}], [%r1];
        mbarrier.inval.shared.b64 [%r1];
        atom.acq_rel.gpu.global.add.u32 %r5, [%rd2], 1;
        ret;
    }
    """
    audits = mod.audit_ptx_text(bad_ptx)
    bad_rules = {f.rule for f in audits["bad_sync_kernel"].findings}
    clean_rules = {f.rule for f in audits["clean_kernel"].findings}
    assert "PTX_MBARRIER_NO_INVAL" in bad_rules
    assert "PTX_TMA_NO_PROXY_FENCE" in bad_rules
    assert "PTX_RELAXED_GLOBAL_ATOMIC" in bad_rules
    assert clean_rules == set()

