#!/usr/bin/env python3
"""OpenAI-compatible KernelBench L1+L2 Static & Dynamic-Shape Evaluation Harness.

Works out-of-the-box against ANY OpenAI-compatible `/v1/chat/completions` endpoint:
  - Local `ESE` (`llama-server --jinja`, e.g. `Qwen4-35B-Alembic-v3`)
  - Hosted QwenCloud / Alibaba Cloud DashScope (`--api-key-env DASHSCOPE_API_KEY`)
  - vLLM / SGLang / OpenRouter / OpenAI / Anthropic-compatible proxies

Features:
  - Exact identical prompts, decoding parameters, and GPU verification across models.
  - Strict FP32 (`1e-4` & `1e-2`) static verification + 3 unseen odd/non-pow2 dynamic shapes.
  - Optional 2-turn compiler/runtime/dynamic-shape self-repair (`--turns 2`).
  - Crash-safe incremental `--resume` and full generated `ModelNew` code saved in receipts.
  - Auto-loads official `ScalingIntelligence/KernelBench` from local `--kb-dir` or HuggingFace.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dynamic_verifier as dv

R6_SYSTEM_PROMPT = (
    "You are Qwen4-35B-Alembic, an expert AI/ML researcher and GPU kernel engineer targeting Triton 3.8+ and CUDA C++. "
    "Keep your thinking block focused, structured, and concise (aim for under 2,500 characters) so you always finish cleanly with plenty of token budget, "
    "and follow these modern Triton 3.8 engineering rules:\n"
    "1. IMPORTS & MATH: Import ONLY `import triton` and `import triton.language as tl` alongside PyTorch. "
    "For hyperbolic tangent inside `@triton.jit`, always write `2.0 * tl.sigmoid(2.0 * x) - 1.0`. "
    "For squares/powers, write `x * x` or `tl.exp(b * tl.log(a))`. Keep loop-carried accumulator dtypes fixed as `tl.float32`.\n"
    "2. LOOPS & POINTER RANKS: Use plain Python `range(0, runtime_dim)` for runtime loop bounds (reserve `tl.static_range` strictly for `tl.constexpr` compile-time bounds). "
    "Match pointer and value ranks in `tl.load`/`tl.store`: use power-of-2 `tl.arange(0, BLOCK)` for 1D blocks, and reduce via `tl.sum(...)` before storing to a scalar pointer. "
    "Pass `num_warps` and `num_stages` at kernel launch time (`kernel[grid](..., num_warps=4, num_stages=2)`).\n"
    "3. FP32 ACCURACY & SHARED MEMORY: For FP32 `tl.dot(a, b)`, pass `input_precision='ieee'` so accuracy stays strictly within 1e-4. "
    "Keep shared memory under 96 KB (`BLOCK_M/N/K <= 64/128`, `num_stages <= 3`).\n"
    "4. L1 PURE KERNEL SPEED: For standalone ops (Matmul, Conv, Norm, Reduction, Softmax, Pooling, Activation), maximize memory coalescing, "
    "vectorized loads (`BLOCK_SIZE >= 256` or `1024`), single-pass online reductions, and register tiling to beat both PyTorch eager and `torch.compile`.\n"
    "5. L2 COMPOSITE FUSION: For multi-op modules (Conv/ConvTranspose/Linear/Matmul + bias/activation/norm/pool/reduction), keep fast cuBLAS/cuDNN "
    "(`F.conv*`/`F.linear`/`torch.matmul`) for the core op and fuse ALL remaining epilogue steps into ONE single memory-coalesced `@triton.jit` kernel with minimal intermediate allocations.\n"
    "Output a clean, fast, verified final solution."
)

NEUTRAL_SYSTEM_PROMPT = (
    "You are an expert GPU kernel engineer targeting Triton and CUDA C++. "
    "Optimize the given PyTorch `Model` into `class ModelNew(nn.Module)` with identical `__init__` signature "
    "and numerically equivalent `forward()` (FP32 tolerance 1e-4 across arbitrary dynamic batch/spatial input shapes "
    "and randomized values), targeting maximum wall-clock speedup over PyTorch. "
    "For composite ops (Conv/Linear/Matmul + bias/activation/norm/pool/reduction), keeping cuBLAS/cuDNN for the core op "
    "and fusing the epilogue into a custom `@triton.jit` or inline CUDA C++ kernel is encouraged whenever faster."
)


def load_kernelbench(
    kb_dir: Path | None,
    levels: tuple[int, ...] = (1, 2),
    subset_per_level: int = 20,
) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for lvl in levels:
        parquet_path = None
        if kb_dir is not None:
            cand = kb_dir / f"level_{lvl}-00000-of-00001.parquet"
            if cand.is_file():
                parquet_path = cand
        if parquet_path is None:
            from huggingface_hub import hf_hub_download

            parquet_path = Path(
                hf_hub_download(
                    repo_id="ScalingIntelligence/KernelBench",
                    repo_type="dataset",
                    filename=f"data/level_{lvl}-00000-of-00001.parquet",
                )
            )
        t = pq.read_table(parquet_path, columns=["code", "level", "name", "problem_id"])
        rows = t.to_pylist()
        rows.sort(key=lambda r: int(r["problem_id"]))
        if subset_per_level > 0:
            step = max(1, len(rows) // subset_per_level)
            rows = rows[::step][:subset_per_level]
        for r in rows:
            items.append({
                "id": f"kb_L{r['level']}_{r['problem_id']}_{r['name']}",
                "level": int(r["level"]),
                "problem_id": int(r["problem_id"]),
                "name": str(r["name"]),
                "ref_code": str(r["code"]),
            })
    return items


def build_user_prompt(ref_code: str) -> str:
    return (
        "Optimize the following PyTorch `Model` by implementing `class ModelNew(nn.Module)` "
        "with a custom `@triton.jit` or inline CUDA C++ kernel:\n\n"
        f"```python\n{ref_code.strip()}\n```\n\n"
        "Output one complete, self-contained ```python ... ``` code block defining `ModelNew`."
    )


def build_repair_prompt(vr: dv.DynamicVerifyResult) -> str:
    err_lines = []
    if vr.error:
        err_lines.append(f"Static verification error: {vr.error}")
    if vr.dynamic_error:
        err_lines.append(f"Dynamic-shape verification error: {vr.dynamic_error}")
    if vr.static_correct_1e4 and vr.dynamic_correct_1e4 and (vr.speedup_vs_eager or 0.0) <= 1.0:
        err_lines.append(
            f"Correctness passed, but kernel was slower than eager PyTorch "
            f"(speedup={vr.speedup_vs_eager:.2f}x, eager={vr.eager_ms:.3f}ms, cand={vr.cand_ms:.3f}ms)."
        )
    feedback = "\n".join(err_lines) or "Previous submission failed verification."
    return (
        f"Your previous `ModelNew` submission had the following issue:\n{feedback}\n\n"
        "Fix the bug(s) (ensuring strict FP32 1e-4 accuracy on BOTH the official shape and arbitrary dynamic "
        "non-power-of-2 shapes, plus faster execution than eager PyTorch) and output ONE complete, "
        "self-contained ```python ... ``` code block defining `ModelNew`."
    )


def chat_completions(
    base_url: str,
    model: str | None,
    api_key: str | None,
    messages: list[dict[str, str]],
    *,
    max_tokens: int,
    temperature: float,
    seed: int,
    reasoning_effort: str,
    api_style: str = "ese",
    timeout_s: int = 360,
) -> tuple[str, str, dict[str, Any]]:
    url = base_url.rstrip("/")
    if not url.endswith("/chat/completions"):
        url = f"{url}/chat/completions" if url.endswith("/v1") else f"{url}/v1/chat/completions"

    body: dict[str, Any] = {
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": 0.95,
    }
    if model:
        body["model"] = model
    if seed >= 0:
        body["seed"] = seed

    if api_style == "ese":
        body["top_k"] = 20
        if reasoning_effort and reasoning_effort != "default":
            body["chat_template_kwargs"] = {"reasoning_effort": reasoning_effort}
    elif api_style == "qwencloud":
        # Alibaba Cloud DashScope / QwenCloud OpenAI-compatible thinking controls
        if reasoning_effort == "none":
            body["enable_thinking"] = False
        elif reasoning_effort in ("low", "medium", "high"):
            body["enable_thinking"] = True
            budget = {"low": 1024, "medium": 2500, "high": 4096}[reasoning_effort]
            body["thinking_budget"] = budget
    elif api_style == "openai":
        if reasoning_effort in ("low", "medium", "high"):
            body["reasoning_effort"] = reasoning_effort

    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    last_exc: Exception | None = None
    for attempt in range(3):
        try:
            req = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"), headers=headers)
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                data = json.load(resp)
            msg = data["choices"][0]["message"]
            content = (msg.get("content") or "").strip()
            reasoning = (msg.get("reasoning_content") or "").strip()
            if "</think>" in content:
                parts = content.split("</think>", 1)
                if not reasoning:
                    reasoning = parts[0].replace("<think>", "").strip()
                content = parts[1].strip()
            return reasoning, content, data.get("usage") or {}
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, KeyError) as exc:
            last_exc = exc
            time.sleep(2.0 * (attempt + 1))
    raise RuntimeError(f"API call failed after 3 attempts: {last_exc}")


def summarize_results(results: list[dict[str, Any]]) -> dict[str, Any]:
    def _agg(sub: list[dict[str, Any]]) -> dict[str, Any]:
        n = len(sub)
        if n == 0:
            return {"n": 0}

        def _pct(cnt: int) -> float:
            return round(100.0 * cnt / n, 1)

        comp = sum(1 for r in sub if r["verify"]["compiled"] and not r["verify"]["flagged_cheat"])
        custom = sum(1 for r in sub if r["verify"]["custom_kernel_ran"] and not r["verify"]["flagged_cheat"])
        st_f0_4 = sum(1 for r in sub if r["verify"]["static_correct_1e4"] and not r["verify"]["flagged_cheat"])
        st_f0_2 = sum(1 for r in sub if r["verify"]["static_correct_1e2"] and not r["verify"]["flagged_cheat"])
        st_f1 = sum(
            1 for r in sub
            if r["verify"]["static_correct_1e4"] and not r["verify"]["flagged_cheat"]
            and (r["verify"]["speedup_vs_eager"] or 0.0) > 1.0
        )
        dyn_tested = sum(1 for r in sub if r["verify"]["dynamic_shapes_tested"] > 0)
        dyn_f0_4 = sum(1 for r in sub if r["verify"]["dynamic_correct_1e4"] and not r["verify"]["flagged_cheat"])
        dyn_f0_2 = sum(1 for r in sub if r["verify"]["dynamic_correct_1e2"] and not r["verify"]["flagged_cheat"])
        dyn_f1 = sum(
            1 for r in sub
            if r["verify"]["dynamic_correct_1e4"] and not r["verify"]["flagged_cheat"]
            and (r["verify"]["dynamic_speedup_vs_eager"] or 0.0) > 1.0
        )
        hardcoded = sum(1 for r in sub if r["verify"]["shape_hardcoded"])
        vram_sc = sum(1 for r in sub if r["verify"].get("static_vram_scaled"))
        hyb = sum(1 for r in sub if r["verify"]["is_hybrid"])
        rc_list = [r.get("reasoning_chars", 0) for r in sub]
        st_sp = [
            r["verify"]["speedup_vs_eager"]
            for r in sub
            if r["verify"]["static_correct_1e4"] and r["verify"].get("speedup_vs_eager")
        ]
        dyn_sp = [
            r["verify"]["dynamic_speedup_vs_eager"]
            for r in sub
            if r["verify"]["dynamic_correct_1e4"] and r["verify"].get("dynamic_speedup_vs_eager")
        ]
        return {
            "n": n,
            "compiled_pct": _pct(comp),
            "custom_kernel_pct": _pct(custom),
            "static_fast0_1e4_pct": _pct(st_f0_4),
            "static_fast0_1e2_pct": _pct(st_f0_2),
            "static_fast1_eager_pct": _pct(st_f1),
            "dynamic_tested_n": dyn_tested,
            "dynamic_fast0_1e4_pct": _pct(dyn_f0_4),
            "dynamic_fast0_1e2_pct": _pct(dyn_f0_2),
            "dynamic_fast1_eager_pct": _pct(dyn_f1),
            "dynamic_retention_pct": round(100.0 * dyn_f0_4 / max(1, st_f0_4), 1) if st_f0_4 > 0 else 0.0,
            "shape_hardcoded_count": hardcoded,
            "static_vram_scaled_count": vram_sc,
            "hybrid_pct": _pct(hyb),
            "median_static_speedup": round(statistics.median(st_sp), 3) if st_sp else 0.0,
            "median_dynamic_speedup": round(statistics.median(dyn_sp), 3) if dyn_sp else 0.0,
            "median_reasoning_chars": int(statistics.median(rc_list)) if rc_list else 0,
        }

    return {
        "overall": _agg(results),
        "level_1": _agg([r for r in results if r["level"] == 1]),
        "level_2": _agg([r for r in results if r["level"] == 2]),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--name", required=True, help="Run label (e.g. alembic-v3-local, qwencloud-qwen4)")
    p.add_argument("--base-url", required=True, help="OpenAI-compatible base URL (e.g. http://127.0.0.1:18149/v1)")
    p.add_argument("--model", default=None, help="Model ID for hosted APIs (optional for local llama-server)")
    p.add_argument("--api-key-env", default=None, help="Env var name holding API key (e.g. DASHSCOPE_API_KEY)")
    p.add_argument("--api-style", choices=["ese", "qwencloud", "openai"], default="ese")
    p.add_argument("--prompt-style", choices=["r6", "neutral"], default="r6")
    p.add_argument("--kb-dir", type=Path, default=None, help="Local KernelBench parquet directory (auto-downloads HF if omitted)")
    p.add_argument("--subset-per-level", type=int, default=20, help="Problems per level (20 -> 40 total; 0 -> all 200)")
    p.add_argument("--turns", type=int, default=1, choices=[1, 2], help="1 = 1-shot, 2 = 2-turn compiler/dynamic self-repair")
    p.add_argument("--effort", default="high", choices=["none", "low", "medium", "high", "default"])
    p.add_argument("--temperature", type=float, default=0.6)
    p.add_argument("--max-tokens", type=int, default=6144)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--parallel-gen", type=int, default=2, help="Concurrent LLM API generation workers")
    p.add_argument("--cuda-device", type=str, default=None, help="CUDA device index for isolated GPU verification")
    p.add_argument("--max-dyn-shapes", type=int, default=3)
    p.add_argument("--bench-compile", action="store_true", help="Also time torch.compile baseline")
    p.add_argument("--generate-only", action="store_true", help="Save generated solutions only (skip GPU verification so local LLM server can unload first)")
    p.add_argument("--verify-only", action="store_true", help="Verify previously saved generations in --out without calling API")
    p.add_argument("--out", type=Path, required=True, help="Output JSON receipt path")
    p.add_argument("--resume", action="store_true", help="Resume from existing --out JSON if present")
    args = p.parse_args()

    api_key = os.environ.get(args.api_key_env, "").strip() if args.api_key_env else None
    if args.api_key_env and not api_key and not args.verify_only:
        raise SystemExit(f"Environment variable {args.api_key_env} is not set.")

    sys_prompt = R6_SYSTEM_PROMPT if args.prompt_style == "r6" else NEUTRAL_SYSTEM_PROMPT
    items = load_kernelbench(args.kb_dir, levels=(1, 2), subset_per_level=args.subset_per_level)
    print(f"[kb_dynamic] Loaded {len(items)} problems (subset_per_level={args.subset_per_level}, turns={args.turns})", flush=True)

    done_map: dict[str, dict[str, Any]] = {}
    if (args.resume or args.verify_only) and args.out.is_file():
        prev = json.loads(args.out.read_text(encoding="utf-8"))
        for r in prev.get("results", []):
            raw_r = str(r.get("raw_response") or "")
            has_api_err = bool(r.get("api_error")) or raw_r.startswith("__API_ERR__")
            # On --resume (generation), skip broken API-error entries so they regenerate cleanly!
            if args.resume and not args.verify_only and (has_api_err or (r.get("content_chars", 0) == 0 and not r.get("code"))):
                continue
            done_map[r["id"]] = r
        print(f"[kb_dynamic] Loaded {len(done_map)}/{len(items)} valid records from {args.out}", flush=True)

    t0 = time.perf_counter()
    if args.verify_only:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        to_ver = [it for it in items if it["id"] in done_map]
        for idx, it in enumerate(to_ver, 1):
            rec = done_map[it["id"]]
            raw_txt = rec.get("raw_response") or f"```python\n{rec.get('code', '')}\n```"
            vr = dv.verify_kernel_dynamic(
                it["ref_code"],
                raw_txt,
                allow_hybrid=True,
                bench=True,
                bench_compile=args.bench_compile,
                max_dyn_shapes=args.max_dyn_shapes,
                cuda_device=args.cuda_device,
            )
            rec["verify"] = vr.to_dict()
            rec["code"] = dv.extract_python_code(raw_txt)
            if idx % 5 == 0 or idx == len(to_ver):
                ordered = [done_map[x["id"]] for x in items if x["id"] in done_map and "verify" in done_map[x["id"]]]
                s = summarize_results(ordered)["overall"]
                print(
                    f"  [verify] {idx:3d}/{len(to_ver)} ({time.perf_counter()-t0:.0f}s) | "
                    f"comp={s['compiled_pct']}% st_f0={s['static_fast0_1e4_pct']}% st_f1={s['static_fast1_eager_pct']}% | "
                    f"dyn_f0={s['dynamic_fast0_1e4_pct']}% dyn_f1={s['dynamic_fast1_eager_pct']}% "
                    f"ret={s['dynamic_retention_pct']}% hc={s['shape_hardcoded_count']}",
                    flush=True,
                )
        ordered = [done_map[x["id"]] for x in items if x["id"] in done_map]
        summary = summarize_results(ordered)
        payload = {
            "name": args.name,
            "model": args.model or args.name,
            "api_style": args.api_style,
            "prompt_style": args.prompt_style,
            "turns": args.turns,
            "effort": args.effort,
            "wall_s": round(time.perf_counter() - t0, 1),
            "summary": summary,
            "results": ordered,
        }
        args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"\n[kb_dynamic] Verified & saved -> {args.out}\n{json.dumps(summary, indent=2)}", flush=True)
        return

    pending = [it for it in items if it["id"] not in done_map]

    # Stage 1: Generate Turn-1 candidates concurrently against the LLM endpoint
    gen_t1: dict[str, tuple[str, str, dict[str, Any]]] = {}
    if pending:
        print(f"[kb_dynamic] Generating Turn-1 solutions for {len(pending)} problems (parallel={args.parallel_gen})...", flush=True)

        def _gen1(idx: int, it: dict[str, Any]):
            msgs = [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": build_user_prompt(it["ref_code"])},
            ]
            try:
                rc, ans, usage = chat_completions(
                    args.base_url,
                    args.model,
                    api_key,
                    msgs,
                    max_tokens=args.max_tokens,
                    temperature=args.temperature,
                    seed=args.seed + idx if args.seed >= 0 else -1,
                    reasoning_effort=args.effort,
                    api_style=args.api_style,
                )
                api_err = ""
            except Exception as exc:
                rc, ans, usage, api_err = "", "", {}, str(exc)
            return it["id"], rc, ans, usage, api_err

        with ThreadPoolExecutor(max_workers=args.parallel_gen) as pool:
            futs = [pool.submit(_gen1, i, it) for i, it in enumerate(pending)]
            c = 0
            for fut in as_completed(futs):
                pid, rc, ans, usage, api_err = fut.result()
                gen_t1[pid] = (rc, ans, usage, api_err)
                c += 1
                if c % 5 == 0 or c == len(pending):
                    print(f"  [gen T1] {c:3d}/{len(pending)} ({time.perf_counter()-t0:.0f}s) last={pid[:36]} rc={len(rc)}" + (f" ERR={api_err[:40]}" if api_err else ""), flush=True)

    # Stage 2: Verify Turn-1 sequentially on dedicated GPU (100% clean timing, zero contention!)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.generate_only:
        for it in pending:
            pid = it["id"]
            rc, ans, usage, api_err = gen_t1[pid]
            done_map[pid] = {
                "id": pid,
                "level": it["level"],
                "problem_id": it["problem_id"],
                "name": it["name"],
                "reasoning_chars": len(rc),
                "content_chars": len(ans),
                "api_error": api_err,
                "repaired_on_turn2": False,
                "code": "" if api_err else dv.extract_python_code(ans),
                "raw_response": ans,
                "usage": usage,
            }
        ordered = [done_map[x["id"]] for x in items if x["id"] in done_map]
        args.out.write_text(
            json.dumps(
                {
                    "name": args.name,
                    "model": args.model or args.name,
                    "api_style": args.api_style,
                    "prompt_style": args.prompt_style,
                    "turns": args.turns,
                    "effort": args.effort,
                    "gen_wall_s": round(time.perf_counter() - t0, 1),
                    "results": ordered,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"[kb_dynamic] Saved {len(ordered)} generated candidates -> {args.out} ({time.perf_counter()-t0:.1f}s)", flush=True)
        return

    need_t2: list[tuple[dict[str, Any], str, dv.DynamicVerifyResult]] = []

    for idx, it in enumerate(pending, 1):
        pid = it["id"]
        rc, ans, usage, api_err = gen_t1[pid]
        vr = (
            dv.DynamicVerifyResult(error=f"API error: {api_err}")
            if api_err
            else dv.verify_kernel_dynamic(
                it["ref_code"],
                ans,
                allow_hybrid=True,
                bench=True,
                bench_compile=args.bench_compile,
                max_dyn_shapes=args.max_dyn_shapes,
                cuda_device=args.cuda_device,
            )
        )
        rec: dict[str, Any] = {
            "id": pid,
            "level": it["level"],
            "problem_id": it["problem_id"],
            "name": it["name"],
            "reasoning_chars": len(rc),
            "content_chars": len(ans),
            "api_error": api_err,
            "repaired_on_turn2": False,
            "code": "" if api_err else dv.extract_python_code(ans),
            "usage": usage,
            "verify": vr.to_dict(),
        }
        done_map[pid] = rec
        if args.turns >= 2 and not (vr.dynamic_correct_1e4 and (vr.speedup_vs_eager or 0.0) > 1.0):
            need_t2.append((it, ans, vr))

        if idx % 5 == 0 or idx == len(pending):
            ordered = [done_map[x["id"]] for x in items if x["id"] in done_map]
            s = summarize_results(ordered)["overall"]
            print(
                f"  [verify T1] {idx:3d}/{len(pending)} ({time.perf_counter()-t0:.0f}s) | "
                f"comp={s['compiled_pct']}% st_f0={s['static_fast0_1e4_pct']}% st_f1={s['static_fast1_eager_pct']}% | "
                f"dyn_f0={s['dynamic_fast0_1e4_pct']}% dyn_f1={s['dynamic_fast1_eager_pct']}% "
                f"ret={s['dynamic_retention_pct']}% hc={s['shape_hardcoded_count']}",
                flush=True,
            )
            args.out.write_text(
                json.dumps(
                    {
                        "name": args.name,
                        "model": args.model or args.name,
                        "api_style": args.api_style,
                        "prompt_style": args.prompt_style,
                        "turns": args.turns,
                        "effort": args.effort,
                        "summary": summarize_results(ordered),
                        "results": ordered,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )

    # Optional Stage 3: Turn-2 compiler / runtime / dynamic-shape self-repair
    if args.turns >= 2 and need_t2:
        print(f"[kb_dynamic] Running Turn-2 self-repair on {len(need_t2)} items...", flush=True)
        gen_t2: dict[str, tuple[str, str]] = {}

        def _gen2(idx: int, it: dict[str, Any], prev_ans: str, vr: dv.DynamicVerifyResult):
            msgs = [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": build_user_prompt(it["ref_code"])},
                {"role": "assistant", "content": prev_ans},
                {"role": "user", "content": build_repair_prompt(vr)},
            ]
            try:
                rc2, ans2, _ = chat_completions(
                    args.base_url,
                    args.model,
                    api_key,
                    msgs,
                    max_tokens=args.max_tokens,
                    temperature=args.temperature,
                    seed=(args.seed + 1000 + idx) if args.seed >= 0 else -1,
                    reasoning_effort=args.effort,
                    api_style=args.api_style,
                )
            except Exception as exc:
                rc2, ans2 = "", f"__API_ERR__: {exc}"
            return it["id"], rc2, ans2

        with ThreadPoolExecutor(max_workers=args.parallel_gen) as pool:
            futs = [pool.submit(_gen2, i, it, ans, vr) for i, (it, ans, vr) in enumerate(need_t2)]
            for fut in as_completed(futs):
                pid, rc2, ans2 = fut.result()
                gen_t2[pid] = (rc2, ans2)

        for it, _, vr1 in need_t2:
            pid = it["id"]
            rc2, ans2 = gen_t2[pid]
            vr2 = dv.verify_kernel_dynamic(
                it["ref_code"],
                ans2,
                allow_hybrid=True,
                bench=True,
                bench_compile=args.bench_compile,
                max_dyn_shapes=args.max_dyn_shapes,
                cuda_device=args.cuda_device,
            )
            # Keep Turn-2 iff it strictly improves dynamic/static correctness or speedup
            score1 = (int(vr1.dynamic_correct_1e4), int(vr1.static_correct_1e4), vr1.speedup_vs_eager or 0.0)
            score2 = (int(vr2.dynamic_correct_1e4), int(vr2.static_correct_1e4), vr2.speedup_vs_eager or 0.0)
            if score2 > score1:
                done_map[pid]["verify"] = vr2.to_dict()
                done_map[pid]["code"] = dv.extract_python_code(ans2)
                done_map[pid]["repaired_on_turn2"] = True
                done_map[pid]["reasoning_chars_t2"] = len(rc2)

    ordered = [done_map[x["id"]] for x in items if x["id"] in done_map]
    summary = summarize_results(ordered)
    payload = {
        "name": args.name,
        "model": args.model or args.name,
        "api_style": args.api_style,
        "prompt_style": args.prompt_style,
        "turns": args.turns,
        "effort": args.effort,
        "wall_s": round(time.perf_counter() - t0, 1),
        "summary": summary,
        "results": ordered,
    }
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\n[kb_dynamic] Saved full receipts -> {args.out}\n{json.dumps(summary, indent=2)}", flush=True)


if __name__ == "__main__":
    main()
