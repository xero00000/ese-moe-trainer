"""Hardware-calibrated multi-GPU topology, PCIe bandwidth, and compute prober."""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import torch

DEFAULT_PROFILE_CACHE = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "ese-train" / "rig_profile.json"


@dataclass
class GPUProfile:
    index: int
    name: str
    cc_major: int
    cc_minor: int
    total_vram_bytes: int
    free_vram_bytes: int
    sm_count: int
    h2d_gibs: float
    d2h_gibs: float
    fp16_tflops: float
    bf16_tflops: float
    recommended_dtype: torch.dtype
    is_fast_pcie: bool = False

    @property
    def device(self) -> torch.device:
        return torch.device(f"cuda:{self.index}")

    @property
    def cc(self) -> tuple[int, int]:
        return (self.cc_major, self.cc_minor)

    @property
    def usable_vram_gib(self) -> float:
        return self.free_vram_bytes / (1024**3)

    @property
    def effective_tflops(self) -> float:
        return self.bf16_tflops if self.recommended_dtype == torch.bfloat16 else self.fp16_tflops


@dataclass
class RigProfile:
    gpus: list[GPUProfile]
    host_total_bytes: int
    host_avail_bytes: int
    fast_stream_gpu_index: int
    p2p_matrix: dict[tuple[int, int], bool] = field(default_factory=dict)
    profile_source: str = "live_probe"

    def gpu(self, idx: int) -> GPUProfile:
        for g in self.gpus:
            if g.index == idx:
                return g
        raise KeyError(f"GPU index {idx} not found in RigProfile")

    def summary_table(self, include_provenance: bool = False) -> str:
        lines = [
            f"Host RAM: {self.host_avail_bytes/1024**3:.1f} GiB avail / {self.host_total_bytes/1024**3:.1f} GiB total "
            f"[profile={self.profile_source}]",
            f"{'GPU':<6} {'Name':<28} {'CC':<5} {'FreeGiB':>7} {'H2D GiB/s':>10} {'FP16 TF':>8} {'BF16 TF':>8} {'Dtype':<8} {'Role'}",
            "-" * 96,
        ]
        for g in self.gpus:
            role = "FAST_STREAMER" if g.index == self.fast_stream_gpu_index else "STATIC_RESIDENT"
            dt = "bf16" if g.recommended_dtype == torch.bfloat16 else "fp16"
            lines.append(
                f"cuda:{g.index:<1} {g.name[:28]:<28} {g.cc_major}.{g.cc_minor:<3} "
                f"{g.free_vram_bytes/1024**3:>7.2f} {g.h2d_gibs:>10.2f} "
                f"{g.fp16_tflops:>8.1f} {g.bf16_tflops:>8.1f} {dt:<8} {role}"
            )
        if include_provenance:
            lines.append("Provenance:")
            for g in self.gpus:
                dt_reason = (
                    f"bf16 native (cc {g.cc_major}.{g.cc_minor}, BF16={g.bf16_tflops:.1f} TF)"
                    if g.recommended_dtype == torch.bfloat16
                    else f"fp16 tensor cores ({g.fp16_tflops/max(g.bf16_tflops,0.1):.1f}x faster than BF16 on cc {g.cc_major}.{g.cc_minor})"
                )
                role_reason = (
                    f"FAST_STREAMER (top H2D={g.h2d_gibs:.1f} GiB/s)"
                    if g.index == self.fast_stream_gpu_index
                    else f"STATIC_RESIDENT (H2D={g.h2d_gibs:.2f} GiB/s; zero per-step weight H2D)"
                )
                lines.append(f"  cuda:{g.index}: {dt_reason} | {role_reason}")
        return "\n".join(lines)


def check_storage_tier(path: str | Path) -> dict[str, Any]:
    """Detect whether `path` resides on a rotational HDD (ROTA=1) or SSD/NVMe (ROTA=0) on Linux.

    Handles ext4/xfs/btrfs/bind mounts via `/proc/self/mountinfo` + `/sys/class/block/*/queue/rotational`.
    Large mmap'd GGUF / per-layer-embedding (PLE) models suffer severe random 4 KiB page-fault
    stalls on 5400/7200 RPM spinning HDDs (~80 IOPS). Use this at startup to warn users cleanly.
    """
    p = Path(path).resolve()
    info: dict[str, Any] = {"path": str(p), "rotational": None, "block_dev": None, "warning": None}
    try:
        # Longest mountpoint match in /proc/self/mountinfo (works for btrfs, ext4, xfs, etc.)
        best_mp = ""
        best_src = ""
        p_str = str(p)
        if Path("/proc/self/mountinfo").is_file():
            for line in Path("/proc/self/mountinfo").read_text(encoding="utf-8", errors="ignore").splitlines():
                pre, sep, post = line.partition(" - ")
                if not sep:
                    continue
                pre_parts = pre.split()
                post_parts = post.split()
                if len(pre_parts) < 5 or len(post_parts) < 2:
                    continue
                mp = pre_parts[4].replace("\\040", " ")
                src = post_parts[1]
                if (p_str == mp or p_str.startswith(mp.rstrip("/") + "/")) and len(mp) > len(best_mp):
                    best_mp = mp
                    best_src = src

        real_blk: Path | None = None
        if best_src.startswith("/dev/"):
            dev_real = Path(best_src).resolve()
            cand = Path("/sys/class/block") / dev_real.name
            if cand.exists():
                real_blk = cand.resolve()
        if real_blk is None:
            st = os.stat(p if p.exists() else p.parent)
            sys_dev = Path(f"/sys/dev/block/{os.major(st.st_dev)}:{os.minor(st.st_dev)}")
            if sys_dev.exists():
                real_blk = sys_dev.resolve()
        if real_blk is None:
            return info

        rota_file = real_blk / "queue" / "rotational"
        if not rota_file.exists() and (real_blk.parent / "queue" / "rotational").exists():
            real_blk = real_blk.parent
            rota_file = real_blk / "queue" / "rotational"
        info["block_dev"] = real_blk.name
        if rota_file.exists():
            rota = int(rota_file.read_text(encoding="utf-8").strip())
            info["rotational"] = bool(rota)
            if rota == 1:
                info["warning"] = (
                    f"Storage warning: '{p.name}' sits on rotational HDD '/dev/{real_blk.name}' (ROTA=1, ~80 IOPS). "
                    "Mmap'd GGUF / PLE tables can stall 10-20x on random page faults; copy the model to an NVMe/SSD!"
                )
    except OSError:
        pass
    return info


def _host_ram_bytes() -> tuple[int, int]:
    total = avail = 0
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    total = int(line.split()[1]) * 1024
                elif line.startswith("MemAvailable:"):
                    avail = int(line.split()[1]) * 1024
    except OSError:
        total = 32 * (1024**3)
        avail = 16 * (1024**3)
    return total, avail


def _bench_pcie_mib(dev_idx: int, probe_mib: int = 128) -> tuple[float, float]:
    """Measure real pinned H2D/D2H bandwidth in GiB/s (wakes PCIe link out of Gen1 idle)."""
    dev = torch.device(f"cuda:{dev_idx}")
    nbytes = probe_mib * 1024 * 1024
    host = torch.empty(nbytes, dtype=torch.uint8, pin_memory=True)
    host.fill_(7)
    buf = torch.empty(nbytes, dtype=torch.uint8, device=dev)
    try:
        for _ in range(3):
            buf.copy_(host, non_blocking=True)
        torch.cuda.synchronize(dev)

        iters = 6
        t0 = time.perf_counter()
        for _ in range(iters):
            buf.copy_(host, non_blocking=True)
        torch.cuda.synchronize(dev)
        dt_h2d = max(1e-6, (time.perf_counter() - t0) / iters)

        t0 = time.perf_counter()
        for _ in range(iters):
            host.copy_(buf, non_blocking=True)
        torch.cuda.synchronize(dev)
        dt_d2h = max(1e-6, (time.perf_counter() - t0) / iters)

        gib = nbytes / (1024**3)
        return gib / dt_h2d, gib / dt_d2h
    finally:
        del buf, host
        torch.cuda.empty_cache()


def _bench_gemm_tflops(dev_idx: int, dtype: torch.dtype, dim: int = 2048) -> float:
    dev = torch.device(f"cuda:{dev_idx}")
    M, N, K = dim, dim * 2, dim
    try:
        a = torch.randn(M, K, device=dev, dtype=dtype)
        b = torch.randn(K, N, device=dev, dtype=dtype)
        for _ in range(4):
            c = a @ b
        torch.cuda.synchronize(dev)
        iters = 20
        t0 = time.perf_counter()
        for _ in range(iters):
            c = a @ b
        torch.cuda.synchronize(dev)
        dt = max(1e-6, (time.perf_counter() - t0) / iters)
        return (2.0 * M * N * K) / dt / 1e12
    except Exception:
        return 0.0
    finally:
        torch.cuda.empty_cache()


def _gpu_fingerprint(ids: Sequence[int]) -> list[dict[str, Any]]:
    fp = []
    for idx in ids:
        props = torch.cuda.get_device_properties(idx)
        _, total_b = torch.cuda.mem_get_info(idx)
        fp.append({
            "index": int(idx),
            "name": props.name,
            "cc_major": int(props.major),
            "cc_minor": int(props.minor),
            "total_vram_bytes": int(total_b),
            "sm_count": int(props.multi_processor_count),
        })
    return fp


def save_rig_profile(rig: RigProfile, cache_path: Path = DEFAULT_PROFILE_CACHE) -> Path:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "version": 1,
        "timestamp": time.time(),
        "fingerprint": [
            {
                "index": g.index,
                "name": g.name,
                "cc_major": g.cc_major,
                "cc_minor": g.cc_minor,
                "total_vram_bytes": g.total_vram_bytes,
                "sm_count": g.sm_count,
            }
            for g in rig.gpus
        ],
        "gpus": [
            {
                "index": g.index,
                "h2d_gibs": round(g.h2d_gibs, 4),
                "d2h_gibs": round(g.d2h_gibs, 4),
                "fp16_tflops": round(g.fp16_tflops, 4),
                "bf16_tflops": round(g.bf16_tflops, 4),
                "recommended_dtype": "bf16" if g.recommended_dtype == torch.bfloat16 else "fp16",
            }
            for g in rig.gpus
        ],
    }
    cache_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return cache_path


def probe_rig(
    device_ids: Sequence[int] | None = None,
    probe_mib: int = 128,
    fast_probe: bool = False,
    use_cache: bool = False,
    refresh_cache: bool = False,
    cache_path: Path = DEFAULT_PROFILE_CACHE,
) -> RigProfile:
    """Probe all visible CUDA GPUs for real VRAM, PCIe H2D/D2H bandwidth, and FP16/BF16 TFLOPS.

    When `use_cache=True` and a valid machine-fingerprinted cache exists at `cache_path`,
    reuses calibrated bandwidth/TFLOPS while refreshing live free VRAM & host RAM (<5 ms).
    """
    if not torch.cuda.is_available():
        raise RuntimeError("ESE-Train requires at least one CUDA GPU.")

    count = torch.cuda.device_count()
    ids = list(range(count)) if device_ids is None else list(device_ids)
    if not ids:
        raise ValueError("device_ids must be non-empty.")

    cached_by_idx: dict[int, dict[str, Any]] | None = None
    if use_cache and not refresh_cache and not fast_probe and cache_path.is_file():
        try:
            raw = json.loads(cache_path.read_text(encoding="utf-8"))
            if raw.get("fingerprint") == _gpu_fingerprint(ids):
                cached_by_idx = {int(g["index"]): g for g in raw.get("gpus", [])}
        except Exception:
            cached_by_idx = None

    gpus: list[GPUProfile] = []
    for idx in ids:
        props = torch.cuda.get_device_properties(idx)
        free_b, total_b = torch.cuda.mem_get_info(idx)
        if cached_by_idx is not None and idx in cached_by_idx:
            cg = cached_by_idx[idx]
            h2d, d2h = float(cg["h2d_gibs"]), float(cg["d2h_gibs"])
            fp16_tf, bf16_tf = float(cg["fp16_tflops"]), float(cg["bf16_tflops"])
        elif fast_probe:
            h2d, d2h = 16.0, 16.0
            fp16_tf = 60.0
            bf16_tf = 60.0 if props.major >= 8 else 4.0
        else:
            h2d, d2h = _bench_pcie_mib(idx, probe_mib=probe_mib)
            fp16_tf = _bench_gemm_tflops(idx, torch.float16)
            bf16_tf = _bench_gemm_tflops(idx, torch.bfloat16) if props.major >= 7 else 0.0

        # Ampere (cc >= 8.0) has native BF16 Tensor Cores; Turing (cc 7.5) is ~14x faster in FP16!
        use_bf16 = props.major >= 8 and bf16_tf >= 0.75 * max(fp16_tf, 1e-6)
        rec_dtype = torch.bfloat16 if use_bf16 else torch.float16

        gpus.append(
            GPUProfile(
                index=idx,
                name=props.name,
                cc_major=props.major,
                cc_minor=props.minor,
                total_vram_bytes=int(total_b),
                free_vram_bytes=int(free_b),
                sm_count=int(props.multi_processor_count),
                h2d_gibs=h2d,
                d2h_gibs=d2h,
                fp16_tflops=fp16_tf,
                bf16_tflops=bf16_tf,
                recommended_dtype=rec_dtype,
            )
        )

    # Select the highest-H2D-bandwidth GPU (tie-break by free VRAM) as the Fast Streaming GPU.
    fast_gpu = max(gpus, key=lambda g: (round(g.h2d_gibs, 1), g.free_vram_bytes))
    for g in gpus:
        g.is_fast_pcie = g.h2d_gibs >= 10.0 or g.index == fast_gpu.index

    p2p: dict[tuple[int, int], bool] = {}
    for i in ids:
        for j in ids:
            if i != j:
                p2p[(i, j)] = bool(torch.cuda.can_device_access_peer(i, j))

    host_total, host_avail = _host_ram_bytes()
    source = "cached" if cached_by_idx is not None else ("fast_est" if fast_probe else "live_probe")
    rig = RigProfile(
        gpus=gpus,
        host_total_bytes=host_total,
        host_avail_bytes=host_avail,
        fast_stream_gpu_index=fast_gpu.index,
        p2p_matrix=p2p,
        profile_source=source,
    )
    if (use_cache or refresh_cache) and source == "live_probe":
        try:
            save_rig_profile(rig, cache_path=cache_path)
        except OSError:
            pass
    return rig
