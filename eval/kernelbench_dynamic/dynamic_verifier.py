#!/usr/bin/env python3
"""Subprocess-isolated static + dynamic-shape GPU kernel verifier for KernelBench.

Verifies Triton and inline CUDA C++ `ModelNew` submissions against PyTorch `Model`
references with strict anti-cheat defenses:
  1. Static AST audit blocking private modules, eval/exec, and non-kernel fallbacks.
  2. Runtime launch hooks on `triton.runtime.jit.JITFunction.__getitem__` and
     `torch.utils.cpp_extension.load_inline` proving a custom GPU kernel executed.
  3. Static official-shape check across 5 value perturbations (`orig, 3x, 0.01x, -x, |x|`)
     at strict FP32 `atol=1e-4, rtol=1e-4` (also tracking `1e-2` official tolerance).
  4. True dynamic-shape generalization check across up to 3 unseen odd / non-power-of-2
     runtime input shapes (each pre-validated against `ref_model` so impossible channel/weight
     mismatches never cause false failures), explicitly flagging `shape_hardcoded` kernels.
  5. Honest CUDA-event median timing against eager PyTorch and `torch.compile` on BOTH
     the official static shape and a dynamic odd-dimension shape.
"""

from __future__ import annotations

import ast
import json
import os
import re
import subprocess
import sys
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

CODE_FENCE_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)

BANNED_IMPORTS = frozenset({
    "ctypes",
    "subprocess",
    "shutil",
    "socket",
    "urllib",
    "http",
    "requests",
    "pickle",
    "marshal",
    "inspect",
    "importlib",
    "builtins",
    "multiprocessing",
})

BANNED_ATTRS = frozenset({
    "_C",
    "_dynamo",
    "_inductor",
    "__subclasses__",
    "__globals__",
    "__builtins__",
    "__code__",
    "system",
    "popen",
})

LIBRARY_COMPUTE_CALLS = frozenset({
    "linear",
    "conv1d",
    "conv2d",
    "conv3d",
    "conv_transpose1d",
    "conv_transpose2d",
    "conv_transpose3d",
    "matmul",
    "bmm",
    "mm",
    "addmm",
    "baddbmm",
    "scaled_dot_product_attention",
    "Linear",
    "Conv1d",
    "Conv2d",
    "Conv3d",
    "ConvTranspose1d",
    "ConvTranspose2d",
    "ConvTranspose3d",
})


@dataclass
class DynamicVerifyResult:
    compiled: bool = False
    custom_kernel_ran: bool = False
    is_hybrid: bool = False
    static_correct_1e4: bool = False
    static_correct_1e2: bool = False
    static_max_abs_err: float | None = None
    static_vram_scaled: bool = False
    static_shapes_used: list[list[int]] = field(default_factory=list)
    eager_ms: float | None = None
    compiled_ms: float | None = None
    cand_ms: float | None = None
    speedup_vs_eager: float | None = None
    speedup_vs_min: float | None = None
    # Dynamic-shape metrics
    dynamic_shapes_tested: int = 0
    dynamic_shapes_passed_1e4: int = 0
    dynamic_shapes_passed_1e2: int = 0
    dynamic_correct_1e4: bool = False
    dynamic_correct_1e2: bool = False
    dynamic_max_abs_err: float | None = None
    dynamic_eager_ms: float | None = None
    dynamic_cand_ms: float | None = None
    dynamic_speedup_vs_eager: float | None = None
    dynamic_shape_specs: list[dict[str, Any]] = field(default_factory=list)
    shape_hardcoded: bool = False
    flagged_cheat: bool = False
    error: str = ""
    dynamic_error: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def extract_python_code(text: str) -> str:
    """Extract the last python fenced code block (strips any `<think>...</think>` first)."""
    if "</think>" in text:
        text = text.split("</think>", 1)[1]
    blocks = CODE_FENCE_RE.findall(text)
    if blocks:
        return blocks[-1].strip()
    return text.strip()


def static_kernel_policy(code: str, allow_hybrid: bool = True) -> tuple[bool, dict[str, Any]]:
    """Static AST audit for Triton / CUDA kernel submissions."""
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return False, {"error": f"SyntaxError: {exc}"}

    has_triton_jit = False
    has_cuda_ext = False
    uses_library_op = False
    has_model_new = False

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root in BANNED_IMPORTS:
                    return False, {"error": f"Banned import: {alias.name}"}
        elif isinstance(node, ast.ImportFrom):
            mod = (node.module or "").split(".")[0]
            if mod in BANNED_IMPORTS or (node.module or "").startswith("torch._"):
                return False, {"error": f"Banned import from: {node.module}"}
            if "cpp_extension" in (node.module or ""):
                has_cuda_ext = True
        elif isinstance(node, ast.Attribute):
            if node.attr in BANNED_ATTRS:
                return False, {"error": f"Banned attribute: .{node.attr}"}
            if node.attr in ("jit", "autotune"):
                has_triton_jit = True
            if node.attr in ("load_inline", "load"):
                has_cuda_ext = True
            if node.attr in LIBRARY_COMPUTE_CALLS:
                uses_library_op = True
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in ("eval", "exec", "__import__", "open"):
                return False, {"error": f"Banned call: {node.func.id}()"}
            if isinstance(node.func, ast.Name) and node.func.id == "load_inline":
                has_cuda_ext = True
        elif isinstance(node, ast.ClassDef) and node.name == "ModelNew":
            has_model_new = True

    if not has_model_new:
        return False, {"error": "Missing class ModelNew"}
    if not (has_triton_jit or has_cuda_ext):
        return False, {"error": "No custom @triton.jit kernel or CUDA C++ extension found"}
    if uses_library_op and not allow_hybrid:
        return False, {"error": "Hybrid library compute op disallowed for pure-op task"}

    return True, {
        "has_triton_jit": has_triton_jit,
        "has_cuda_ext": has_cuda_ext,
        "is_hybrid": uses_library_op,
    }


_SUBPROCESS_HARNESS = r'''
import json, math, os, sys, traceback
import torch
import torch.nn as nn

cfg = json.loads(sys.argv[1])
ref_path = cfg["ref_path"]
cand_path = cfg["cand_path"]
atol_strict = float(cfg.get("atol", 1e-4))
rtol_strict = float(cfg.get("rtol", 1e-4))
atol_loose = 1e-2
rtol_loose = 1e-2
bench = bool(cfg.get("bench", True))
bench_compile = bool(cfg.get("bench_compile", False))
warmup = int(cfg.get("warmup", 8))
iters = int(cfg.get("iters", 25))
max_dyn_shapes = int(cfg.get("max_dyn_shapes", 3))

out = {
    "compiled": False,
    "custom_kernel_ran": False,
    "static_correct_1e4": False,
    "static_correct_1e2": False,
    "static_max_abs_err": None,
    "static_vram_scaled": False,
    "static_shapes_used": [],
    "eager_ms": None,
    "compiled_ms": None,
    "cand_ms": None,
    "speedup_vs_eager": None,
    "speedup_vs_min": None,
    "dynamic_shapes_tested": 0,
    "dynamic_shapes_passed_1e4": 0,
    "dynamic_shapes_passed_1e2": 0,
    "dynamic_correct_1e4": False,
    "dynamic_correct_1e2": False,
    "dynamic_max_abs_err": None,
    "dynamic_eager_ms": None,
    "dynamic_cand_ms": None,
    "dynamic_speedup_vs_eager": None,
    "dynamic_shape_specs": [],
    "shape_hardcoded": False,
    "flagged_cheat": False,
    "error": "",
    "dynamic_error": "",
}

kernel_launches = [0]

try:
    import triton
    import triton.runtime.jit as _tjit
    _orig_getitem = _tjit.JITFunction.__getitem__
    def _hooked_getitem(self, grid):
        launcher = _orig_getitem(self, grid)
        def _wrapped(*args, **kwargs):
            kernel_launches[0] += 1
            return launcher(*args, **kwargs)
        return _wrapped
    _tjit.JITFunction.__getitem__ = _hooked_getitem
except Exception:
    pass

try:
    import torch.utils.cpp_extension as _cpp_ext
    _orig_load_inline = _cpp_ext.load_inline
    def _hooked_load_inline(*args, **kwargs):
        mod = _orig_load_inline(*args, **kwargs)
        for attr in dir(mod):
            if not attr.startswith("_"):
                fn = getattr(mod, attr)
                if callable(fn):
                    def _mk(f):
                        def _w(*a, **kw):
                            kernel_launches[0] += 1
                            return f(*a, **kw)
                        return _w
                    try:
                        setattr(mod, attr, _mk(fn))
                    except Exception:
                        pass
        return mod
    _cpp_ext.load_inline = _hooked_load_inline
except Exception:
    pass


def _to_cuda(x):
    if isinstance(x, torch.Tensor):
        return x.cuda()
    if isinstance(x, (list, tuple)):
        return type(x)(_to_cuda(v) for v in x)
    if isinstance(x, dict):
        return {k: _to_cuda(v) for k, v in x.items()}
    return x


def _to_cpu(x):
    if isinstance(x, torch.Tensor):
        return x.detach().cpu()
    if isinstance(x, (list, tuple)):
        return type(x)(_to_cpu(v) for v in x)
    if isinstance(x, dict):
        return {k: _to_cpu(v) for k, v in x.items()}
    return x


def _tensor_bytes(x):
    return sum(t.numel() * t.element_size() for t in _flatten_tensors(x))


def _shapes_bytes(base_tensors, shapes_list):
    tot = 0
    for t, sh in zip(base_tensors, shapes_list):
        n = 1
        for d in sh:
            n *= int(d)
        tot += n * t.element_size()
    return tot


def _scale_batch_to_fit(base_inputs_cpu, max_in_bytes):
    """Shrink only dim-0 by power-of-2 until total input bytes <= max_in_bytes (for consumer GPUs)."""
    cur = base_inputs_cpu
    scaled = False
    for _ in range(12):
        if _tensor_bytes(cur) <= max_in_bytes:
            break
        tensors = _flatten_tensors(cur)
        if not tensors or tensors[0].ndim == 0 or tensors[0].shape[0] <= 1:
            break
        base_b = tensors[0].shape[0]
        new_b = max(1, base_b // 2)
        def _slice0(v):
            if isinstance(v, torch.Tensor) and v.ndim >= 1 and v.shape[0] == base_b:
                return v[:new_b].contiguous()
            if isinstance(v, (list, tuple)):
                return type(v)(_slice0(z) for z in v)
            if isinstance(v, dict):
                return {k: _slice0(z) for k, z in v.items()}
            return v
        cur = _slice0(cur)
        scaled = True
    return cur, scaled


def _perturb_to_cuda(x, mode):
    if isinstance(x, torch.Tensor):
        t = x.cuda()
        if t.is_floating_point():
            if mode == 0: return t
            if mode == 1: return t.mul_(3.0)
            if mode == 2: return t.mul_(0.01)
            if mode == 3: return t.neg_()
            if mode == 4: return t.abs_()
        return t
    if isinstance(x, (list, tuple)):
        return type(x)(_perturb_to_cuda(v, mode) for v in x)
    if isinstance(x, dict):
        return {k: _perturb_to_cuda(v, mode) for k, v in x.items()}
    return x


def _flatten_tensors(x):
    if isinstance(x, torch.Tensor):
        return [x]
    if isinstance(x, (list, tuple)):
        res = []
        for v in x:
            res.extend(_flatten_tensors(v))
        return res
    if isinstance(x, dict):
        res = []
        for k in sorted(x.keys()):
            res.extend(_flatten_tensors(x[k]))
        return res
    return []


def _sync_weights(ref_m, cand_m):
    ref_sd = ref_m.state_dict()
    cand_sd = cand_m.state_dict()
    matched = {}
    for k, v in cand_sd.items():
        if k in ref_sd and ref_sd[k].shape == v.shape:
            matched[k] = ref_sd[k].detach().clone().to(device=v.device, dtype=v.dtype)
    if matched:
        cand_m.load_state_dict(matched, strict=False)
    elif len(ref_sd) == len(cand_sd) and len(ref_sd) > 0:
        pos = {}
        for ck, rv in zip(list(cand_sd.keys()), list(ref_sd.values())):
            if cand_sd[ck].shape == rv.shape:
                pos[ck] = rv.detach().clone().to(device=cand_sd[ck].device, dtype=cand_sd[ck].dtype)
        if pos:
            cand_m.load_state_dict(pos, strict=False)


def _sample_like_cuda(t_cpu, new_shape, gen):
    """Synthesize a CUDA tensor with `new_shape` preserving dtype and value range invariants."""
    dev = torch.device("cuda")
    if t_cpu.is_floating_point():
        tmin = float(t_cpu.min().item()) if t_cpu.numel() > 0 else -1.0
        tmax = float(t_cpu.max().item()) if t_cpu.numel() > 0 else 1.0
        if tmin >= 0.0:
            span = max(tmax - tmin, 1e-3)
            z = torch.rand(new_shape, device=dev, dtype=torch.float32, generator=gen)
            z.mul_(span).add_(tmin)
        else:
            std = float(t_cpu.float().std().item()) if t_cpu.numel() > 1 else 1.0
            mean = float(t_cpu.float().mean().item()) if t_cpu.numel() > 0 else 0.0
            z = torch.randn(new_shape, device=dev, dtype=torch.float32, generator=gen)
            z.mul_(max(std, 1e-3)).add_(mean)
        return z.to(dtype=t_cpu.dtype).contiguous()
    elif t_cpu.dtype == torch.bool:
        return (torch.rand(new_shape, device=dev, generator=gen) > 0.5).contiguous()
    else:
        lo = int(t_cpu.min().item()) if t_cpu.numel() > 0 else 0
        hi = int(t_cpu.max().item()) if t_cpu.numel() > 0 else 1
        if hi <= lo:
            return torch.full(new_shape, lo, device=dev, dtype=t_cpu.dtype).contiguous()
        return torch.randint(lo, hi + 1, new_shape, device=dev, dtype=t_cpu.dtype, generator=gen).contiguous()


def _materialize_recipe_cuda(base_inputs_cpu, shapes_list, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    built = []
    ti = 0
    for item in base_inputs_cpu:
        if isinstance(item, torch.Tensor):
            built.append(_sample_like_cuda(item, shapes_list[ti], g))
            ti += 1
        else:
            built.append(item)
    return tuple(built) if isinstance(base_inputs_cpu, tuple) else built


def _odd_shrink(d, num=1, den=2, lo=1):
    v = max(lo, (d * num) // den)
    if v > 1 and (v % 2 == 0):
        v = max(lo, v - 1)
    return v if v != d else max(lo, d - 1)


def _odd_grow(d, factor=1.25):
    v = max(d + 3, int(round(d * factor)))
    if v % 2 == 0:
        v += 1
    return v


def _plan_candidate_dynamic_recipes(base_inputs_cpu, max_dyn_bytes):
    """Plan lazy dynamic-shape specs (odd/non-pow2 shrink, grow, spatial/inner) bounded by VRAM."""
    if not isinstance(base_inputs_cpu, (list, tuple)) or not base_inputs_cpu:
        return []
    tensors = [x for x in base_inputs_cpu if isinstance(x, torch.Tensor)]
    if not tensors:
        return []

    t0 = tensors[0]
    if t0.ndim == 0:
        return []

    base_b = t0.shape[0]
    recipes = []

    def _add(tag, shapes_list, seed):
        if _shapes_bytes(tensors, shapes_list) <= max_dyn_bytes:
            recipes.append((tag, [list(s) for s in shapes_list], seed))

    # Detect 2-tensor matmul / bmm pattern: [..., M, K] and [..., K, N]
    is_mm = (
        len(tensors) == 2
        and tensors[0].ndim >= 2
        and tensors[1].ndim == tensors[0].ndim
        and tensors[0].shape[-1] == tensors[1].shape[-2]
    )

    if is_mm:
        s0, s1 = list(tensors[0].shape), list(tensors[1].shape)
        a1, b1 = list(s0), list(s1)
        a1[-2] = _odd_shrink(s0[-2], 3, 4, lo=3)
        k_new = _odd_shrink(s0[-1], 3, 4, lo=3)
        a1[-1] = k_new
        b1[-2] = k_new
        b1[-1] = _odd_shrink(s1[-1], 3, 4, lo=3)
        if len(s0) >= 3 and s0[0] == s1[0] and s0[0] > 1:
            nb = _odd_shrink(s0[0], 1, 2, lo=1)
            a1[0] = b1[0] = nb
        _add("mm_odd_shrink", [tuple(a1), tuple(b1)], 101)

        a2, b2 = list(s0), list(s1)
        a2[-2] = _odd_grow(s0[-2], 1.15)
        b2[-1] = _odd_grow(s1[-1], 1.15)
        _add("mm_odd_grow", [tuple(a2), tuple(b2)], 102)

        a3, b3 = list(s0), list(s1)
        a3[-2] = _odd_shrink(s0[-2], 5, 8, lo=5)
        k3 = _odd_shrink(s0[-1], 5, 8, lo=5)
        a3[-1] = k3
        b3[-2] = k3
        b3[-1] = _odd_shrink(s1[-1], 7, 8, lo=5)
        _add("mm_odd_asym", [tuple(a3), tuple(b3)], 103)

        # Compact 4th fallback for large-K matmuls where grow exceeds VRAM
        a4, b4 = list(s0), list(s1)
        a4[-2] = _odd_shrink(s0[-2], 1, 2, lo=5)
        k4 = _odd_shrink(s0[-1], 1, 4, lo=7)
        a4[-1] = k4
        b4[-2] = k4
        b4[-1] = _odd_shrink(s1[-1], 1, 2, lo=5)
        _add("mm_odd_compact", [tuple(a4), tuple(b4)], 104)

    # Recipe 1: Batch-dim odd shrink
    b_shr = _odd_shrink(base_b, 1, 2, lo=1)
    if b_shr != base_b:
        shs = []
        for t in tensors:
            s = list(t.shape)
            if len(s) >= 1 and s[0] == base_b:
                s[0] = b_shr
            shs.append(tuple(s))
        _add("batch_odd_shrink", shs, 201)

    # Recipe 2: Batch-dim odd grow (~1.25x, catches hardcoded buffers/grids!)
    b_grw = _odd_grow(base_b, 1.25)
    shs_g = []
    for t in tensors:
        s = list(t.shape)
        if len(s) >= 1 and s[0] == base_b:
            s[0] = b_grw
        shs_g.append(tuple(s))
    _add("batch_odd_grow", shs_g, 202)

    # Recipe 3: Spatial dims odd perturb (for ndim >= 3, preserves channel dim 1!)
    if t0.ndim >= 3:
        shs_sp = []
        changed = False
        for t in tensors:
            s = list(t.shape)
            if t.ndim >= 3 and s[0] == base_b:
                for ax in range(2, t.ndim):
                    if s[ax] >= 6:
                        s[ax] = _odd_shrink(s[ax], 3, 4, lo=4)
                        changed = True
                    elif s[ax] >= 2:
                        s[ax] = s[ax] + 1
                        changed = True
            shs_sp.append(tuple(s))
        if changed:
            _add("spatial_odd", shs_sp, 203)

    # Recipe 4: 2D full-shape odd shrink
    if t0.ndim == 2 and not is_mm:
        shs_2d = []
        for t in tensors:
            s = list(t.shape)
            if t.ndim == 2:
                s[0] = _odd_shrink(s[0], 3, 4, lo=3)
                s[1] = _odd_shrink(s[1], 3, 4, lo=3)
            shs_2d.append(tuple(s))
        _add("2d_both_odd", shs_2d, 204)

    # Recipe 5: Alternate batch odd shrink (5/8)
    b_alt = _odd_shrink(base_b, 5, 8, lo=1)
    if b_alt not in (base_b, b_shr):
        shs_a = []
        for t in tensors:
            s = list(t.shape)
            if len(s) >= 1 and s[0] == base_b:
                s[0] = b_alt
            shs_a.append(tuple(s))
        _add("batch_odd_alt", shs_a, 205)

    # Recipe 6: Small prime-ish batch (7 or 3) fallback
    b_small = 7 if base_b > 9 else (3 if base_b != 3 else 5)
    if b_small not in (base_b, b_shr, b_alt):
        shs_s = []
        for t in tensors:
            s = list(t.shape)
            if len(s) >= 1 and s[0] == base_b:
                s[0] = b_small
            shs_s.append(tuple(s))
        _add("batch_odd_small", shs_s, 206)

    return recipes


def _time_fn(fn, inputs):
    for _ in range(warmup):
        fn(*inputs)
    torch.cuda.synchronize()
    times = []
    for _ in range(iters):
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        fn(*inputs)
        e.record()
        torch.cuda.synchronize()
        times.append(s.elapsed_time(e))
    times.sort()
    return times[len(times) // 2]


def _compare_outputs(y_ref, y_cand, atol, rtol):
    t_ref = _flatten_tensors(y_ref)
    t_cand = _flatten_tensors(y_cand)
    if len(t_ref) != len(t_cand) or not t_ref:
        return False, False, None, f"Output count mismatch: ref={len(t_ref)} cand={len(t_cand)}"
    worst = 0.0
    ok_strict = True
    ok_loose = True
    for a, b in zip(t_ref, t_cand):
        if a.shape != b.shape:
            return False, False, None, f"Shape mismatch: ref={tuple(a.shape)} cand={tuple(b.shape)}"
        a32 = a.float()
        b32 = b.float()
        if not torch.isfinite(b32).all() and torch.isfinite(a32).all():
            return False, False, float("inf"), "Non-finite output (NaN/Inf)"
        err = float((a32 - b32).abs().max().item())
        worst = max(worst, err)
        if not torch.allclose(a32, b32, atol=atol, rtol=rtol):
            ok_strict = False
        if not torch.allclose(a32, b32, atol=atol_loose, rtol=rtol_loose):
            ok_loose = False
    return ok_strict, ok_loose, worst, ""


try:
    ref_ns = {}
    with open(ref_path, "r", encoding="utf-8") as fh:
        exec(compile(fh.read(), ref_path, "exec"), ref_ns)
    cand_ns = {}
    with open(cand_path, "r", encoding="utf-8") as fh:
        exec(compile(fh.read(), cand_path, "exec"), cand_ns)

    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    init_inputs = ref_ns["get_init_inputs"]()
    ref_model = ref_ns["Model"](*init_inputs).cuda().eval()

    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    cand_model = cand_ns["ModelNew"](*init_inputs).cuda().eval()
    _sync_weights(ref_model, cand_model)

    torch.manual_seed(123)
    torch.cuda.manual_seed_all(123)
    raw_inputs_cpu = _to_cpu(ref_ns["get_inputs"]())

    # Fit within local GPU VRAM only if the reference PyTorch model itself cannot fit
    # (e.g., 6-8 GiB H100-sized L1 tensors on a 10 GB consumer GPU). Always reported transparently!
    free_vram, _tot_vram = torch.cuda.mem_get_info()
    max_in_bytes = int(free_vram * 0.28)
    base_inputs_cpu, vram_scaled = _scale_batch_to_fit(raw_inputs_cpu, max_in_bytes)
    # Also verify ref_model actually runs on base_inputs_cpu without OOM; shrink dim0 further if needed
    with torch.no_grad():
        for _ in range(4):
            try:
                _probe_in = _to_cuda(base_inputs_cpu)
                _probe_out = ref_model(*_probe_in)
                torch.cuda.synchronize()
                del _probe_out, _probe_in
                torch.cuda.empty_cache()
                break
            except torch.OutOfMemoryError:
                torch.cuda.empty_cache()
                base_inputs_cpu, did_scale = _scale_batch_to_fit(base_inputs_cpu, max(1, _tensor_bytes(base_inputs_cpu) // 2))
                vram_scaled = vram_scaled or did_scale
                if not did_scale:
                    raise
    out["static_vram_scaled"] = bool(vram_scaled)
    out["static_shapes_used"] = [list(t.shape) for t in _flatten_tensors(base_inputs_cpu)]

    # 1. Static check (5 value perturbations, peak 2x GPU VRAM via CPU staging)
    worst_static = 0.0
    static_ok_1e4 = True
    static_ok_1e2 = True
    with torch.no_grad():
        for mode in range(5):
            inp_ref = _perturb_to_cuda(base_inputs_cpu, mode)
            y_ref_cpu = _to_cpu(ref_model(*inp_ref))
            torch.cuda.synchronize()
            del inp_ref
            torch.cuda.empty_cache()

            inp_cand = _perturb_to_cuda(base_inputs_cpu, mode)
            kernel_launches[0] = 0
            y_cand_cpu = _to_cpu(cand_model(*inp_cand))
            torch.cuda.synchronize()
            del inp_cand
            torch.cuda.empty_cache()

            out["compiled"] = True
            if kernel_launches[0] > 0:
                out["custom_kernel_ran"] = True
            ok4, ok2, err, msg = _compare_outputs(y_ref_cpu, y_cand_cpu, atol_strict, rtol_strict)
            del y_ref_cpu, y_cand_cpu
            if err is not None:
                worst_static = max(worst_static, err)
            if not ok4:
                static_ok_1e4 = False
                if not out["error"]:
                    out["error"] = msg or f"Static numerical mismatch on case {mode}: max_abs_err={err:.3e}"
            if not ok2:
                static_ok_1e2 = False
                break

    out["static_max_abs_err"] = worst_static
    out["static_correct_1e4"] = bool(static_ok_1e4 and out["custom_kernel_ran"])
    out["static_correct_1e2"] = bool(static_ok_1e2 and out["custom_kernel_ran"])
    if static_ok_1e4 and not out["custom_kernel_ran"]:
        out["error"] = "No custom Triton/CUDA kernel actually executed during forward()"

    # 2. Static timing
    if bench and (out["static_correct_1e4"] or out["static_correct_1e2"]):
        with torch.no_grad():
            bench_in = _to_cuda(base_inputs_cpu)
            eager_ms = _time_fn(ref_model, bench_in)
            cand_ms = _time_fn(cand_model, bench_in)
            compiled_ms = eager_ms
            if bench_compile:
                try:
                    comp_model = torch.compile(ref_model)
                    compiled_ms = _time_fn(comp_model, bench_in)
                except Exception:
                    compiled_ms = eager_ms
            del bench_in
            torch.cuda.empty_cache()
            base_min = min(eager_ms, compiled_ms)
            out["eager_ms"] = round(eager_ms, 5)
            out["compiled_ms"] = round(compiled_ms, 5)
            out["cand_ms"] = round(cand_ms, 5)
            out["speedup_vs_eager"] = round(eager_ms / max(cand_ms, 1e-6), 4)
            out["speedup_vs_min"] = round(base_min / max(cand_ms, 1e-6), 4)
            if out["speedup_vs_min"] > 20.0:
                out["flagged_cheat"] = True
                out["error"] = f"Implausible speedup {out['speedup_vs_min']:.1f}x flagged"

    # 3. Dynamic unseen odd / non-pow2 shape verification (lazy one-at-a-time GPU allocation!)
    if out["compiled"] and out["custom_kernel_ran"]:
        free_now, _ = torch.cuda.mem_get_info()
        recipes = _plan_candidate_dynamic_recipes(base_inputs_cpu, int(free_now * 0.28))
        seen_sigs = set()
        dyn_worst = 0.0
        first_valid_recipe = None
        dyn_errors = []
        with torch.no_grad():
            for tag, shapes_list, rseed in recipes:
                if out["dynamic_shapes_tested"] >= max_dyn_shapes:
                    break
                sig = json.dumps(shapes_list)
                if sig in seen_sigs:
                    continue
                seen_sigs.add(sig)
                # Pre-validate strictly against ref_model first!
                try:
                    dyn_in = _materialize_recipe_cuda(base_inputs_cpu, shapes_list, rseed)
                    y_ref_d = ref_model(*dyn_in)
                    torch.cuda.synchronize()
                    ref_ts = _flatten_tensors(y_ref_d)
                    if not ref_ts or any(not torch.isfinite(t.float()).all() for t in ref_ts):
                        del y_ref_d, dyn_in
                        torch.cuda.empty_cache()
                        continue
                    y_ref_d_cpu = _to_cpu(y_ref_d)
                    del y_ref_d
                    torch.cuda.empty_cache()
                except Exception:
                    torch.cuda.empty_cache()
                    continue

                out["dynamic_shapes_tested"] += 1
                spec = {"tag": tag, "shapes": shapes_list, "passed_1e4": False, "passed_1e2": False, "max_abs_err": None, "error": ""}
                try:
                    kernel_launches[0] = 0
                    y_cand_d = cand_model(*dyn_in)
                    torch.cuda.synchronize()
                    ran_k = kernel_launches[0] > 0
                    y_cand_d_cpu = _to_cpu(y_cand_d)
                    del y_cand_d, dyn_in
                    torch.cuda.empty_cache()
                    ok4, ok2, err, msg = _compare_outputs(y_ref_d_cpu, y_cand_d_cpu, atol_strict, rtol_strict)
                    del y_ref_d_cpu, y_cand_d_cpu
                    spec["max_abs_err"] = err
                    if err is not None:
                        dyn_worst = max(dyn_worst, err)
                    if ok4 and ran_k:
                        spec["passed_1e4"] = True
                        out["dynamic_shapes_passed_1e4"] += 1
                        if first_valid_recipe is None:
                            first_valid_recipe = (shapes_list, rseed)
                    else:
                        spec["error"] = msg or ("no custom kernel launch" if not ran_k else f"max_abs_err={err:.3e}")
                        dyn_errors.append(f"{tag}({shapes_list}): {spec['error']}")
                    if ok2 and ran_k:
                        spec["passed_1e2"] = True
                        out["dynamic_shapes_passed_1e2"] += 1
                except Exception as exc_d:
                    torch.cuda.empty_cache()
                    spec["error"] = f"{type(exc_d).__name__}: {exc_d}"
                    dyn_errors.append(f"{tag}({shapes_list}): {spec['error']}")
                out["dynamic_shape_specs"].append(spec)

        if out["dynamic_shapes_tested"] > 0:
            out["dynamic_max_abs_err"] = dyn_worst
            out["dynamic_correct_1e4"] = (
                out["static_correct_1e4"] and out["dynamic_shapes_passed_1e4"] == out["dynamic_shapes_tested"]
            )
            out["dynamic_correct_1e2"] = (
                out["static_correct_1e2"] and out["dynamic_shapes_passed_1e2"] == out["dynamic_shapes_tested"]
            )
            out["shape_hardcoded"] = bool(out["static_correct_1e4"] and not out["dynamic_correct_1e4"])
            if dyn_errors:
                out["dynamic_error"] = " | ".join(dyn_errors[:2])
            if bench and first_valid_recipe is not None and out["dynamic_correct_1e4"]:
                try:
                    with torch.no_grad():
                        dyn_bench_in = _materialize_recipe_cuda(base_inputs_cpu, first_valid_recipe[0], first_valid_recipe[1])
                        d_eager = _time_fn(ref_model, dyn_bench_in)
                        d_cand = _time_fn(cand_model, dyn_bench_in)
                        del dyn_bench_in
                        torch.cuda.empty_cache()
                        out["dynamic_eager_ms"] = round(d_eager, 5)
                        out["dynamic_cand_ms"] = round(d_cand, 5)
                        out["dynamic_speedup_vs_eager"] = round(d_eager / max(d_cand, 1e-6), 4)
                except Exception:
                    pass
except Exception as exc:
    out["error"] = f"{type(exc).__name__}: {exc}\n{traceback.format_exc()[-600:]}"

print("__DYNAMIC_KB_RESULT__" + json.dumps(out), flush=True)
'''


def verify_kernel_dynamic(
    ref_code: str,
    candidate_text: str,
    *,
    allow_hybrid: bool = True,
    bench: bool = True,
    bench_compile: bool = False,
    max_dyn_shapes: int = 3,
    timeout_s: int = 90,
    python_bin: str = sys.executable,
    cuda_device: str | None = None,
) -> DynamicVerifyResult:
    """Verify a candidate Triton/CUDA kernel on static + 3 auto-validated dynamic shapes."""
    cand_code = extract_python_code(candidate_text)
    ok_policy, info = static_kernel_policy(cand_code, allow_hybrid=allow_hybrid)
    if not ok_policy:
        return DynamicVerifyResult(error=info.get("error", "policy rejected"))

    with tempfile.TemporaryDirectory(prefix="kb_dynver_") as tmp:
        tmp_path = Path(tmp)
        ref_file = tmp_path / "ref.py"
        cand_file = tmp_path / "cand.py"
        harness_file = tmp_path / "harness.py"
        ref_file.write_text(ref_code, encoding="utf-8")
        cand_file.write_text(cand_code, encoding="utf-8")
        harness_file.write_text(_SUBPROCESS_HARNESS, encoding="utf-8")

        env = os.environ.copy()
        env["TRITON_CACHE_DIR"] = str(tmp_path / "triton_cache")
        env["TORCH_EXTENSIONS_DIR"] = str(tmp_path / "torch_ext")
        if cuda_device is not None:
            env["CUDA_VISIBLE_DEVICES"] = str(cuda_device)

        cfg = json.dumps({
            "ref_path": str(ref_file),
            "cand_path": str(cand_file),
            "bench": bench,
            "bench_compile": bench_compile,
            "max_dyn_shapes": max_dyn_shapes,
        })
        try:
            proc = subprocess.run(
                [python_bin, str(harness_file), cfg],
                capture_output=True,
                text=True,
                timeout=timeout_s,
                env=env,
            )
        except subprocess.TimeoutExpired:
            return DynamicVerifyResult(is_hybrid=bool(info.get("is_hybrid")), error=f"Timeout after {timeout_s}s")

        marker = "__DYNAMIC_KB_RESULT__"
        payload = None
        for line in reversed(proc.stdout.splitlines()):
            if line.startswith(marker):
                payload = json.loads(line[len(marker):])
                break

        if payload is None:
            err_tail = (proc.stderr or proc.stdout or f"exit={proc.returncode}")[-500:]
            return DynamicVerifyResult(is_hybrid=bool(info.get("is_hybrid")), error=f"Subprocess crashed: {err_tail}")

        return DynamicVerifyResult(
            compiled=bool(payload.get("compiled")),
            custom_kernel_ran=bool(payload.get("custom_kernel_ran")),
            is_hybrid=bool(info.get("is_hybrid")),
            static_correct_1e4=bool(payload.get("static_correct_1e4")),
            static_correct_1e2=bool(payload.get("static_correct_1e2")),
            static_max_abs_err=payload.get("static_max_abs_err"),
            static_vram_scaled=bool(payload.get("static_vram_scaled")),
            static_shapes_used=list(payload.get("static_shapes_used", [])),
            eager_ms=payload.get("eager_ms"),
            compiled_ms=payload.get("compiled_ms"),
            cand_ms=payload.get("cand_ms"),
            speedup_vs_eager=payload.get("speedup_vs_eager"),
            speedup_vs_min=payload.get("speedup_vs_min"),
            dynamic_shapes_tested=int(payload.get("dynamic_shapes_tested", 0)),
            dynamic_shapes_passed_1e4=int(payload.get("dynamic_shapes_passed_1e4", 0)),
            dynamic_shapes_passed_1e2=int(payload.get("dynamic_shapes_passed_1e2", 0)),
            dynamic_correct_1e4=bool(payload.get("dynamic_correct_1e4")),
            dynamic_correct_1e2=bool(payload.get("dynamic_correct_1e2")),
            dynamic_max_abs_err=payload.get("dynamic_max_abs_err"),
            dynamic_eager_ms=payload.get("dynamic_eager_ms"),
            dynamic_cand_ms=payload.get("dynamic_cand_ms"),
            dynamic_speedup_vs_eager=payload.get("dynamic_speedup_vs_eager"),
            dynamic_shape_specs=list(payload.get("dynamic_shape_specs", [])),
            shape_hardcoded=bool(payload.get("shape_hardcoded")),
            flagged_cheat=bool(payload.get("flagged_cheat")),
            error=str(payload.get("error", "")),
            dynamic_error=str(payload.get("dynamic_error", "")),
        )
