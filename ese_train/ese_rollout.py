"""Native ESE v2.8.0 llama-server rollout & exact pre-sampling logprob collector for Async REINFORCE-K."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence


@dataclass
class ESERolloutConfig:
    ese_server_bin: str
    model_gguf: str
    lora_gguf: str | None = None
    port: int = 18140
    host: str = "127.0.0.1"
    parallel: int = 4
    ctx_size: int = 16384
    n_gpu_layers: int = 99
    n_cpu_moe: int = 6
    ple_mode: str = "mmap"
    ple_cache_mib: int = 256
    enable_mtp: bool = False  # Note: disable MTP when collecting exact token-level pre-sampling logprobs if needed
    extra_args: tuple[str, ...] = ("-ts", "7,7,8")
    log_path: str | None = "/tmp/ese_rollout_server.log"


@dataclass
class RolloutSample:
    prompt_id: str
    prompt_text: str
    completion_text: str
    token_ids: list[int]
    logprobs: list[float]
    finish_reason: str
    elapsed_s: float


class ESERolloutServer:
    """Lifecycle manager for a local ESE v2.8.0 `llama-server` collecting Async REINFORCE-K trajectories."""

    def __init__(self, cfg: ESERolloutConfig) -> None:
        self.cfg = cfg
        self.proc: subprocess.Popen | None = None
        self.base_url = f"http://{cfg.host}:{cfg.port}"
        self._lock = threading.Lock()

    def start(self, timeout_s: float = 180.0, log_path: str | None = None) -> None:
        if self.proc is not None and self.proc.poll() is None:
            return
        log_path = log_path or self.cfg.log_path
        cmd = [
            self.cfg.ese_server_bin,
            "-m", self.cfg.model_gguf,
            "--host", self.cfg.host,
            "--port", str(self.cfg.port),
            "-ngl", str(self.cfg.n_gpu_layers),
            "-ncmoe", str(self.cfg.n_cpu_moe),
            "-np", str(self.cfg.parallel),
            "-c", str(self.cfg.ctx_size),
            "--cache-ram", "0",
            "--ese-ple-mode", self.cfg.ple_mode,
            "--ese-ple-cache-mib", str(self.cfg.ple_cache_mib),
            "-fa", "on",
        ]
        if self.cfg.lora_gguf:
            cmd += ["--lora", self.cfg.lora_gguf]
        if self.cfg.enable_mtp:
            cmd += ["--spec-type", "mtp"]
        cmd += list(self.cfg.extra_args)

        log_file = open(log_path, "w", encoding="utf-8") if log_path else subprocess.DEVNULL
        self.proc = subprocess.Popen(
            cmd,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )

        deadline = time.time() + timeout_s
        while time.time() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(f"ESE llama-server exited early with rc={self.proc.returncode}")
            try:
                with urllib.request.urlopen(f"{self.base_url}/health", timeout=2.0) as resp:
                    if resp.status == 200:
                        return
            except Exception:
                pass
            time.sleep(1.0)
        self.stop()
        raise TimeoutError(f"ESE llama-server failed to become ready within {timeout_s}s")

    def stop(self) -> None:
        if self.proc is None:
            return
        try:
            os.killpg(os.getpgid(self.proc.pid), signal.SIGTERM)
            self.proc.wait(timeout=10.0)
        except Exception:
            try:
                os.killpg(os.getpgid(self.proc.pid), signal.SIGKILL)
            except Exception:
                pass
        self.proc = None

    def __enter__(self) -> "ESERolloutServer":
        self.start()
        return self

    def __exit__(self, *args: Any) -> None:
        self.stop()

    def complete_with_logprobs(
        self,
        prompt_id: str,
        prompt_text: str,
        *,
        max_tokens: int = 2048,
        temperature: float = 0.6,
        top_p: float = 0.95,
        top_k: int = 20,
        seed: int | None = None,
        stop: Sequence[str] = (),
        timeout_s: float = 600.0,
    ) -> RolloutSample:
        """Query OpenAI-compatible `/v1/completions` with `logprobs=1` and `post_sampling_probs=false`
        for exact sampled token IDs and pre-sampling behavior logprobs."""
        payload: dict[str, Any] = {
            "prompt": prompt_text,
            "max_tokens": int(max_tokens),
            "temperature": float(temperature),
            "top_p": float(top_p),
            "top_k": int(top_k),
            "logprobs": 1,
            "post_sampling_probs": False,
            "cache_prompt": False,
        }
        if seed is not None:
            payload["seed"] = int(seed)
        if stop:
            payload["stop"] = list(stop)

        t0 = time.perf_counter()
        last_err: Exception | None = None
        data: dict[str, Any] = {}
        for attempt in range(3):
            if self.proc is None or self.proc.poll() is not None:
                with self._lock:
                    if self.proc is None or self.proc.poll() is not None:
                        self.stop()
                        self.start()
            req = urllib.request.Request(
                f"{self.base_url}/v1/completions",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                last_err = None
                break
            except Exception as exc:
                last_err = exc
                time.sleep(2.0)
        if last_err is not None:
            raise last_err
        dt = time.perf_counter() - t0

        choice = (data.get("choices") or [{}])[0]
        text = str(choice.get("text", data.get("content", "")))
        lp_obj = choice.get("logprobs") or {}
        lp_entries = lp_obj.get("content") or data.get("completion_probabilities") or []

        token_ids: list[int] = []
        logprobs: list[float] = []
        for entry in lp_entries:
            tok_id = entry.get("id")
            lp = entry.get("logprob")
            if tok_id is not None and lp is not None:
                token_ids.append(int(tok_id))
                logprobs.append(float(lp))

        return RolloutSample(
            prompt_id=prompt_id,
            prompt_text=prompt_text,
            completion_text=text,
            token_ids=token_ids,
            logprobs=logprobs,
            finish_reason="stop" if data.get("stopped_eos") or data.get("stopped_word") else "length",
            elapsed_s=dt,
        )

    def collect_batch(
        self,
        prompts: Sequence[tuple[str, str]],
        **gen_kwargs: Any,
    ) -> list[RolloutSample]:
        """Collect rollouts in parallel across all `-np` server slots."""
        out: list[RolloutSample | None] = [None] * len(prompts)
        t0 = time.perf_counter()
        done = 0
        with ThreadPoolExecutor(max_workers=max(1, self.cfg.parallel)) as pool:
            futs = {
                pool.submit(self.complete_with_logprobs, pid, ptxt, **gen_kwargs): idx
                for idx, (pid, ptxt) in enumerate(prompts)
            }
            for fut in as_completed(futs):
                s = fut.result()
                out[futs[fut]] = s
                done += 1
                if done % 5 == 0 or done == len(prompts):
                    print(
                        f"  [ese_gen] {done}/{len(prompts)} ({time.perf_counter()-t0:.0f}s) "
                        f"last={s.prompt_id[:36]} toks={len(s.token_ids)} chars={len(s.completion_text)}",
                        flush=True,
                    )
        return [x for x in out if x is not None]
