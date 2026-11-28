#!/usr/bin/env python3
"""Comprehensive benchmark suite comparing kronos-rs (Rust/Candle) vs official PyTorch Kronos.

Follows MLPerf Inference & MLPerf Power reporting conventions:
- Strict process isolation between engines and 1.0s GPU cooldown between runs
- Explicit warmup outside timed windows
- Latency percentiles (p50, p95, mean ± std) and throughput (candles/s, tok/s; 2 BSQ tokens/candle)
- Process Peak RSS & CPU utilization via /proc/<pid>/{stat,status} and wait4(2)
- GPU VRAM delta, SM/mem utilization, power draw (W), energy (J/forecast), and tok/J via NVML
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import platform
import re
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent
CSV_PATH = ROOT / "scripts/Kronos_ref/tests/data/regression_input.csv"
RUST_BIN = ROOT / "target/release/kronos-rs"
COLS = ["open", "high", "low", "close", "volume", "amount"]
TOKENS_PER_CANDLE = 2  # Hierarchical BSQ: s1 (coarse) + s2 (fine)
MAX_WARM_RUNS = 25
GPU_COOLDOWN_S = 1.0
VPS_ENV_OVERRIDES = {
    "RAYON_NUM_THREADS": "1",
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
}


# ---------------------------------------------------------------------------
# NVML telemetry (ctypes -> libnvidia-ml.so.1, no external pynvml required)
# ---------------------------------------------------------------------------

class _NvmlMemory(ctypes.Structure):
    _fields_ = [
        ("total", ctypes.c_ulonglong),
        ("free", ctypes.c_ulonglong),
        ("used", ctypes.c_ulonglong),
    ]


class _NvmlUtilization(ctypes.Structure):
    _fields_ = [
        ("gpu", ctypes.c_uint),
        ("memory", ctypes.c_uint),
    ]


class NvmlClient:
    """Thin ctypes wrapper around NVML for device 0 telemetry."""

    def __init__(self, device_index: int = 0) -> None:
        self._lib = None
        for libname in ("libnvidia-ml.so.1", "/usr/lib/wsl/lib/libnvidia-ml.so.1"):
            try:
                self._lib = ctypes.CDLL(libname)
                break
            except OSError:
                continue
        if self._lib is None:
            raise RuntimeError("Unable to load libnvidia-ml.so.1")
        if self._lib.nvmlInit_v2() != 0:
            raise RuntimeError("nvmlInit_v2 failed")
        self._handle = ctypes.c_void_p()
        if self._lib.nvmlDeviceGetHandleByIndex_v2(device_index, ctypes.byref(self._handle)) != 0:
            self._lib.nvmlShutdown()
            raise RuntimeError(f"nvmlDeviceGetHandleByIndex_v2({device_index}) failed")

    def sample(self) -> dict[str, float]:
        mem = _NvmlMemory()
        util = _NvmlUtilization()
        power_mw = ctypes.c_uint()
        temp_c = ctypes.c_uint()
        clock_mhz = ctypes.c_uint()

        out: dict[str, float] = {}
        if self._lib.nvmlDeviceGetMemoryInfo(self._handle, ctypes.byref(mem)) == 0:
            out["vram_mib"] = mem.used / (1024.0 * 1024.0)
        if self._lib.nvmlDeviceGetUtilizationRates(self._handle, ctypes.byref(util)) == 0:
            out["gpu_util_pct"] = float(util.gpu)
            out["mem_util_pct"] = float(util.memory)
        if self._lib.nvmlDeviceGetPowerUsage(self._handle, ctypes.byref(power_mw)) == 0:
            out["power_w"] = power_mw.value / 1000.0
        if self._lib.nvmlDeviceGetTemperature(self._handle, 0, ctypes.byref(temp_c)) == 0:
            out["temp_c"] = float(temp_c.value)
        if self._lib.nvmlDeviceGetClockInfo(self._handle, 0, ctypes.byref(clock_mhz)) == 0:
            out["clock_mhz"] = float(clock_mhz.value)
        return out


    def measure_idle(self, duration_s: float = 0.5, interval_s: float = 0.05) -> dict[str, float]:
        samples: list[dict[str, float]] = []
        deadline = time.perf_counter() + duration_s
        while True:
            samples.append(self.sample())
            if time.perf_counter() >= deadline:
                break
            time.sleep(interval_s)
        return {
            "idle_vram_mib": statistics.median(s["vram_mib"] for s in samples if "vram_mib" in s),
            "idle_power_w": statistics.median(s["power_w"] for s in samples if "power_w" in s),
            "idle_temp_c": statistics.median(s["temp_c"] for s in samples if "temp_c" in s),
        }

    def close(self) -> None:
        if self._lib is not None:
            self._lib.nvmlShutdown()
            self._lib = None


class NvmlMonitor:
    """Background NVML sampler with idle baseline subtraction."""

    def __init__(self, nvml: NvmlClient, idle: dict[str, float], interval_s: float = 0.04) -> None:
        self._nvml = nvml
        self._idle = idle
        self._interval_s = interval_s
        self._stop = threading.Event()
        self._samples: list[dict[str, float]] = []
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        while not self._stop.is_set():
            self._samples.append(self._nvml.sample())
            self._stop.wait(self._interval_s)

    def start(self) -> None:
        self._samples.append(self._nvml.sample())
        self._thread.start()

    def stop(self) -> dict[str, Any]:
        self._stop.set()
        self._thread.join(timeout=2.0)
        self._samples.append(self._nvml.sample())

        vrams = [s["vram_mib"] for s in self._samples if "vram_mib" in s]
        gpu_utils = [s["gpu_util_pct"] for s in self._samples if "gpu_util_pct" in s]
        mem_utils = [s["mem_util_pct"] for s in self._samples if "mem_util_pct" in s]
        powers = [s["power_w"] for s in self._samples if "power_w" in s]
        temps = [s["temp_c"] for s in self._samples if "temp_c" in s]
        clocks = [s["clock_mhz"] for s in self._samples if "clock_mhz" in s]

        idle_vram = self._idle["idle_vram_mib"]
        idle_power = self._idle["idle_power_w"]
        peak_vram = max(vrams) if vrams else idle_vram
        mean_power = statistics.fmean(powers) if powers else idle_power

        return {
            "idle_vram_mib": round(idle_vram, 2),
            "peak_vram_mib": round(peak_vram, 2),
            "vram_delta_peak_mib": round(max(0.0, peak_vram - idle_vram), 2),
            "gpu_util_mean_pct": round(statistics.fmean(gpu_utils), 2) if gpu_utils else 0.0,
            "gpu_util_peak_pct": round(max(gpu_utils), 2) if gpu_utils else 0.0,
            "mem_util_mean_pct": round(statistics.fmean(mem_utils), 2) if mem_utils else 0.0,
            "power_idle_w": round(idle_power, 2),
            "power_mean_w": round(mean_power, 2),
            "power_peak_w": round(max(powers), 2) if powers else round(idle_power, 2),
            "power_delta_mean_w": round(max(0.0, mean_power - idle_power), 2),
            "temp_peak_c": round(max(temps), 1) if temps else round(self._idle["idle_temp_c"], 1),
            "clock_mean_mhz": round(statistics.fmean(clocks), 1) if clocks else 0.0,
            "samples_count": len(self._samples),
        }


# ---------------------------------------------------------------------------
# /proc/<pid> CPU & RAM sampler
# ---------------------------------------------------------------------------

CLK_TCK = os.sysconf("SC_CLK_TCK")
LOGICAL_CPUS = os.cpu_count() or 1


def read_proc_cpu_ticks(pid: int) -> int | None:
    try:
        raw = Path(f"/proc/{pid}/stat").read_text()
    except OSError:
        return None
    rparen = raw.rfind(")")
    if rparen == -1:
        return None
    fields = raw[rparen + 2 :].split()
    if len(fields) <= 12:
        return None
    # fields[0] is state (field 3); utime is field 14 (idx 11), stime is field 15 (idx 12)
    return int(fields[11]) + int(fields[12])


def read_proc_mem_kib(pid: int) -> tuple[float | None, float | None, float | None, float | None]:
    try:
        raw = Path(f"/proc/{pid}/status").read_text()
    except OSError:
        return None, None, None, None
    rss_kib = None
    hwm_kib = None
    anon_kib = None
    file_kib = None
    for line in raw.splitlines():
        if line.startswith("VmRSS:"):
            rss_kib = float(line.split()[1])
        elif line.startswith("VmHWM:"):
            hwm_kib = float(line.split()[1])
        elif line.startswith("RssAnon:"):
            anon_kib = float(line.split()[1])
        elif line.startswith("RssFile:"):
            file_kib = float(line.split()[1])
    return rss_kib, hwm_kib, anon_kib, file_kib


def get_cgroup_dir(pid: int) -> Path | None:
    try:
        raw = Path(f"/proc/{pid}/cgroup").read_text().strip()
    except OSError:
        return None
    for line in raw.splitlines():
        parts = line.split(":", 2)
        if len(parts) == 3:
            p = Path("/sys/fs/cgroup" + parts[2])
            if p.exists():
                return p
    return None


def read_cgroup_stats(cg_dir: Path | None) -> dict[str, Any]:
    if cg_dir is None or not cg_dir.exists():
        return {}
    out: dict[str, Any] = {}
    peak_p = cg_dir / "memory.peak"
    if peak_p.exists():
        try:
            out["cgroup_peak_mib"] = round(int(peak_p.read_text().strip()) / (1024.0 * 1024.0), 2)
        except OSError:
            pass
    ev_p = cg_dir / "memory.events"
    if ev_p.exists():
        try:
            for line in ev_p.read_text().splitlines():
                k, v = line.split()
                if k in ("high", "max", "oom", "oom_kill"):
                    out[f"cgroup_{k}"] = int(v)
        except OSError:
            pass
    return out



def vps_wrap_cmd(cmd: list[str], mem_limit: str) -> list[str]:
    return [
        "systemd-run", "--user", "--scope", "--quiet",
        "-p", f"MemoryMax={mem_limit}",
        "-p", "MemorySwapMax=0",
        "-p", "CPUQuota=100%",
        "taskset", "-c", "0",
        *cmd,
    ]


class ProcMonitor:
    """Samples process RSS/HWM/Anon/File and exact user+sys CPU time across a window."""

    def __init__(self, pid: int, interval_s: float = 0.04) -> None:
        self._pid = pid
        self._interval_s = interval_s
        self._stop = threading.Event()
        self._rss_kib: list[float] = []
        self._hwm_kib: list[float] = []
        self._anon_kib: list[float] = []
        self._file_kib: list[float] = []
        self._ticks_start: int | None = None
        self._t0: float = 0.0
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _poll_once(self) -> None:
        rss, hwm, anon, f_kib = read_proc_mem_kib(self._pid)
        if rss is not None:
            self._rss_kib.append(rss)
        if hwm is not None:
            self._hwm_kib.append(hwm)
        if anon is not None:
            self._anon_kib.append(anon)
        if f_kib is not None:
            self._file_kib.append(f_kib)

    def _run(self) -> None:
        while not self._stop.is_set():
            self._poll_once()
            self._stop.wait(self._interval_s)

    def start(self) -> None:
        self._t0 = time.perf_counter()
        self._ticks_start = read_proc_cpu_ticks(self._pid)
        self._poll_once()
        self._thread.start()

    def stop(self, n_inferences: int) -> dict[str, Any]:
        self._stop.set()
        self._thread.join(timeout=2.0)
        self._poll_once()
        ticks_end = read_proc_cpu_ticks(self._pid)
        wall_s = max(time.perf_counter() - self._t0, 1e-9)

        cpu_time_s = 0.0
        if self._ticks_start is not None and ticks_end is not None and ticks_end >= self._ticks_start:
            cpu_time_s = (ticks_end - self._ticks_start) / float(CLK_TCK)

        peak_kib = max(self._hwm_kib) if self._hwm_kib else (max(self._rss_kib) if self._rss_kib else 0.0)
        med_kib = statistics.median(self._rss_kib) if self._rss_kib else peak_kib
        drift_mib = ((self._rss_kib[-1] - self._rss_kib[0]) / 1024.0) if len(self._rss_kib) >= 2 else 0.0
        anon_peak_mib = (max(self._anon_kib) / 1024.0) if self._anon_kib else 0.0
        file_med_mib = (statistics.median(self._file_kib) / 1024.0) if self._file_kib else 0.0
        cpu_cores_pct = 100.0 * cpu_time_s / wall_s
        cpu_total_pct = cpu_cores_pct / float(LOGICAL_CPUS)

        return {
            "ram_peak_mib": round(peak_kib / 1024.0, 2),
            "ram_median_mib": round(med_kib / 1024.0, 2),
            "ram_drift_mib": round(drift_mib, 2),
            "rss_anon_peak_mib": round(anon_peak_mib, 2),
            "rss_file_median_mib": round(file_med_mib, 2),
            "cpu_time_s": round(cpu_time_s, 4),
            "cpu_ms_per_inf": round((cpu_time_s * 1000.0) / max(n_inferences, 1), 3),
            "cpu_util_cores_pct": round(cpu_cores_pct, 2),
            "cpu_util_total_pct": round(cpu_total_pct, 2),
            "window_wall_s": round(wall_s, 4),
        }


# ---------------------------------------------------------------------------
# Timestamp helpers (matching kronos-rs infer_candle_step)
# ---------------------------------------------------------------------------

def infer_median_step(ts: pd.Series) -> pd.Timedelta:
    deltas = sorted(d for d in ts.diff().dropna() if d > pd.Timedelta(0))
    if not deltas:
        raise ValueError("Unable to infer positive candle step")
    return deltas[len(deltas) // 2]


def prepare_inputs(lookback: int, pred_len: int) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    df_full = pd.read_csv(CSV_PATH)
    df = df_full.tail(lookback).reset_index(drop=True)
    x_ts = pd.to_datetime(df["timestamps"])
    step = infer_median_step(x_ts)
    y_ts = pd.Series([x_ts.iloc[-1] + step * i for i in range(1, pred_len + 1)])
    return df, x_ts, y_ts


# ---------------------------------------------------------------------------
# Isolated PyTorch worker (executed via --worker-config)
# ---------------------------------------------------------------------------

def run_pytorch_worker(cfg: dict[str, Any]) -> None:
    ctrl_out = sys.stdout
    sys.stdout = sys.stderr
    sys.path.insert(0, str((ROOT / "scripts/Kronos_ref").resolve()))
    from model import Kronos, KronosPredictor, KronosTokenizer  # noqa: E402

    device_str: str = cfg["device"]
    dtype_str: str = cfg["dtype"]
    lookback: int = cfg["lookback"]
    pred_len: int = cfg["pred_len"]
    sample_count: int = cfg["sample_count"]
    batch_size: int = cfg["batch_size"]
    greedy: bool = cfg["greedy"]
    top_p: float = cfg["top_p"]
    warmup: int = cfg["warmup"]
    min_runs: int = cfg["min_runs"]
    min_duration_s: float = cfg["min_duration_s"]
    seed: int | None = cfg.get("seed")

    if cfg.get("single_thread"):
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)

    if seed is not None:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    df, x_ts, y_ts = prepare_inputs(lookback, pred_len)
    tok_ref = cfg.get("tokenizer_ref") or str(ROOT / "models/tokenizer")
    model_ref = cfg.get("model_ref") or str(ROOT / "models/base")
    max_context = int(cfg.get("max_context", 512))
    tok = KronosTokenizer.from_pretrained(tok_ref).eval().float()
    base = Kronos.from_pretrained(model_ref).eval()
    if dtype_str == "bf16":
        base = base.to(torch.bfloat16)
    else:
        base = base.float()

    pred = KronosPredictor(base, tok, device=device_str, max_context=max_context, clip=5)
    is_cuda = device_str.startswith("cuda")

    def invoke() -> Any:
        t_arg = 1.0
        k_arg = 1 if greedy else 0
        p_arg = 1.0 if greedy else top_p
        if batch_size > 1:
            out = pred.predict_batch(
                [df[COLS]] * batch_size,
                [x_ts] * batch_size,
                [y_ts] * batch_size,
                pred_len=pred_len,
                T=t_arg,
                top_k=k_arg,
                top_p=p_arg,
                sample_count=sample_count,
                verbose=False,
            )
        else:
            out = pred.predict(
                df[COLS],
                x_ts,
                y_ts,
                pred_len=pred_len,
                T=t_arg,
                top_k=k_arg,
                top_p=p_arg,
                sample_count=sample_count,
                verbose=False,
            )
        if is_cuda:
            torch.cuda.synchronize()
        return out


    for _ in range(warmup):
        _ = invoke()

    if is_cuda:
        torch.cuda.reset_peak_memory_stats()

    print("READY", file=ctrl_out, flush=True)
    go_line = sys.stdin.readline()
    if not go_line:
        raise RuntimeError("Parent closed stdin before GO")

    times_ms: list[float] = []
    last_out = None
    loop_t0 = time.perf_counter()
    while len(times_ms) < MAX_WARM_RUNS:
        t0 = time.perf_counter()
        last_out = invoke()
        times_ms.append((time.perf_counter() - t0) * 1000.0)
        if len(times_ms) >= min_runs and (time.perf_counter() - loop_t0) >= min_duration_s:
            break

    torch_vram_alloc = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0) if is_cuda else 0.0
    torch_vram_res = torch.cuda.max_memory_reserved() / (1024.0 * 1024.0) if is_cuda else 0.0

    greedy_rows = None
    if greedy and batch_size == 1 and isinstance(last_out, pd.DataFrame):
        greedy_rows = last_out[COLS].to_numpy(dtype=np.float64).tolist()

    result = {
        "times_ms": times_ms,
        "torch_vram_alloc_mib": round(torch_vram_alloc, 2),
        "torch_vram_reserved_mib": round(torch_vram_res, 2),
        "greedy_output": greedy_rows,
    }
    print("RESULT " + json.dumps(result), file=ctrl_out, flush=True)


# ---------------------------------------------------------------------------
# Parent-side isolated runners
# ---------------------------------------------------------------------------

def summarize_stats(
    times_ms: list[float],
    batch_size: int,
    sample_count: int,
    pred_len: int,
    proc_stats: dict[str, Any],
    nvml_stats: dict[str, Any] | None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    arr = np.array(times_ms, dtype=np.float64)
    p50_ms = float(np.percentile(arr, 50))
    p95_ms = float(np.percentile(arr, 95))
    mean_ms = float(arr.mean())
    std_ms = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0

    candles_per_inf = batch_size * sample_count * pred_len
    tokens_per_inf = TOKENS_PER_CANDLE * candles_per_inf
    candles_per_s = candles_per_inf / (p50_ms / 1000.0)
    tok_per_s = tokens_per_inf / (p50_ms / 1000.0)

    out: dict[str, Any] = {
        "runs": len(times_ms),
        "candles_per_inf": candles_per_inf,
        "tokens_per_inf": tokens_per_inf,
        "p50_ms": round(p50_ms, 2),
        "p95_ms": round(p95_ms, 2),
        "mean_ms": round(mean_ms, 2),
        "std_ms": round(std_ms, 2),
        "candles_per_s": round(candles_per_s, 2),
        "tok_per_s": round(tok_per_s, 2),
        **proc_stats,
    }
    if nvml_stats is not None:
        energy_j = nvml_stats["power_mean_w"] * (mean_ms / 1000.0)
        energy_delta_j = nvml_stats["power_delta_mean_w"] * (mean_ms / 1000.0)
        tok_per_j = tokens_per_inf / energy_j if energy_j > 0 else 0.0
        out.update(nvml_stats)
        out["energy_j_per_inf"] = round(energy_j, 3)
        out["energy_delta_j_per_inf"] = round(energy_delta_j, 3)
        out["tok_per_joule"] = round(tok_per_j, 2)
    if extra:
        out.update(extra)
    return out



def run_pytorch_scenario(
    cfg: dict[str, Any],
    nvml: NvmlClient | None,
    vps_mem_limit: str | None = None,
) -> tuple[dict[str, Any], Any]:
    is_gpu = cfg["device"].startswith("cuda")
    idle = nvml.measure_idle() if (is_gpu and nvml is not None) else None

    cmd = [sys.executable, str(Path(__file__).resolve()), "--worker-config", json.dumps(cfg)]
    env = None
    if vps_mem_limit is not None:
        cmd = vps_wrap_cmd(cmd, vps_mem_limit)
        env = os.environ.copy()
        env.update(VPS_ENV_OVERRIDES)

    proc = subprocess.Popen(
        cmd,
        cwd=str(ROOT),
        env=env,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
    )
    assert proc.stdout is not None and proc.stdin is not None and proc.stderr is not None

    while True:
        ready_line = proc.stdout.readline()
        if not ready_line:
            rc = proc.wait()
            err = proc.stderr.read()
            if vps_mem_limit is not None and rc in (-9, 137):
                return {"status": "OOM", "mem_limit": vps_mem_limit, "exit_code": rc}, None
            raise RuntimeError(f"PyTorch worker failed before READY (rc={rc}): {err}")
        if ready_line.strip() == "READY":
            break

    cg_dir = get_cgroup_dir(proc.pid) if vps_mem_limit is not None else None
    proc_mon = ProcMonitor(proc.pid)
    nvml_mon = NvmlMonitor(nvml, idle) if (is_gpu and nvml is not None and idle is not None) else None

    proc_mon.start()
    if nvml_mon is not None:
        nvml_mon.start()

    proc.stdin.write("GO\n")
    proc.stdin.flush()

    while True:
        result_line = proc.stdout.readline()
        if not result_line:
            if nvml_mon is not None:
                nvml_mon.stop()
            rc = proc.wait()
            err = proc.stderr.read()
            if vps_mem_limit is not None and rc in (-9, 137):
                return {"status": "OOM", "mem_limit": vps_mem_limit, "exit_code": rc}, None
            raise RuntimeError(f"PyTorch worker failed during run (rc={rc}): {err}")
        if result_line.startswith("RESULT "):
            result_line = result_line.strip()
            break

    payload = json.loads(result_line[len("RESULT ") :])
    nvml_stats = nvml_mon.stop() if nvml_mon is not None else None
    proc_stats = proc_mon.stop(len(payload["times_ms"]))
    cg_stats = read_cgroup_stats(cg_dir) if vps_mem_limit is not None else {}

    proc.stdin.close()
    rc = proc.wait(timeout=15)
    if rc != 0:
        if vps_mem_limit is not None and rc in (-9, 137):
            return {"status": "OOM", "mem_limit": vps_mem_limit, "exit_code": rc}, None
        raise RuntimeError(f"PyTorch worker exited {rc}: {proc.stderr.read()}")

    if is_gpu:
        time.sleep(GPU_COOLDOWN_S)

    extra: dict[str, Any] = {}
    if is_gpu:
        extra["torch_vram_alloc_mib"] = payload["torch_vram_alloc_mib"]
        extra["torch_vram_reserved_mib"] = payload["torch_vram_reserved_mib"]
    if vps_mem_limit is not None:
        extra["status"] = "OK"
        extra["mem_limit"] = vps_mem_limit
        extra.update(cg_stats)

    stats = summarize_stats(
        payload["times_ms"],
        cfg["batch_size"],
        cfg["sample_count"],
        cfg["pred_len"],
        proc_stats,
        nvml_stats,
        extra=extra,
    )
    return stats, payload.get("greedy_output")


def run_rust_warm_scenario(
    device: str,
    dtype: str,
    payload_template: dict[str, Any],
    warmup: int,
    min_runs: int,
    min_duration_s: float,
    greedy: bool,
    nvml: NvmlClient | None,
    vps_mem_limit: str | None = None,
    cpuset: str | None = None,
    thread_count: int | None = None,
    hf_tokenizer: str | None = None,
    hf_model: str | None = None,
    max_context: int | None = None,
) -> tuple[dict[str, Any], Any]:
    is_gpu = device == "cuda"
    idle = nvml.measure_idle() if (is_gpu and nvml is not None) else None

    cmd = [str(RUST_BIN), "--serve-jsonl", "--device", device, "--dtype", dtype]
    if hf_tokenizer is not None:
        cmd.extend(["--hf-tokenizer", hf_tokenizer])
    if hf_model is not None:
        cmd.extend(["--hf-model", hf_model])
    if max_context is not None:
        cmd.extend(["--max-context", str(max_context)])
    env = None
    if vps_mem_limit is not None:
        cmd = vps_wrap_cmd(cmd, vps_mem_limit)
        env = os.environ.copy()
        env.update(VPS_ENV_OVERRIDES)
    elif cpuset is not None or thread_count is not None:
        if cpuset is not None:
            cmd = ["taskset", "-c", cpuset, *cmd]
        if thread_count is not None:
            env = os.environ.copy()
            env.update({
                "RAYON_NUM_THREADS": str(thread_count),
                "OMP_NUM_THREADS": str(thread_count),
            })

    proc = subprocess.Popen(
        cmd,
        cwd=str(ROOT),
        env=env,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
    )
    assert proc.stdin is not None and proc.stdout is not None and proc.stderr is not None

    while True:
        line = proc.stderr.readline()
        if not line:
            rc = proc.wait()
            if vps_mem_limit is not None and rc in (-9, 137):
                return {"status": "OOM", "mem_limit": vps_mem_limit, "exit_code": rc}, None
            raise RuntimeError(f"Rust JSONL worker exited before ready (rc={rc})")
        if "JSONL worker ready" in line:
            break

    def query_once(req_id: int) -> tuple[float, float, dict[str, Any]]:
        req = dict(payload_template)
        req["id"] = req_id
        t0 = time.perf_counter()
        proc.stdin.write(json.dumps(req) + "\n")
        proc.stdin.flush()
        resp_raw = proc.stdout.readline()
        wall_ms = (time.perf_counter() - t0) * 1000.0
        if not resp_raw:
            raise EOFError("Rust worker closed stdout")
        resp = json.loads(resp_raw)
        if not resp.get("ok"):
            raise RuntimeError(f"Rust worker error: {resp.get('error')}")
        return float(resp["elapsed_ms"]), wall_ms, resp["forecast"]

    try:
        for idx in range(warmup):
            _ = query_once(idx)

        cg_dir = get_cgroup_dir(proc.pid) if vps_mem_limit is not None else None
        proc_mon = ProcMonitor(proc.pid)
        nvml_mon = NvmlMonitor(nvml, idle) if (is_gpu and nvml is not None and idle is not None) else None
        proc_mon.start()
        if nvml_mon is not None:
            nvml_mon.start()

        infer_times: list[float] = []
        wall_times: list[float] = []
        last_fc = None
        loop_t0 = time.perf_counter()
        req_id = warmup
        while len(infer_times) < MAX_WARM_RUNS:
            inf_ms, w_ms, fc = query_once(req_id)
            req_id += 1
            infer_times.append(inf_ms)
            wall_times.append(w_ms)
            last_fc = fc
            if len(infer_times) >= min_runs and (time.perf_counter() - loop_t0) >= min_duration_s:
                break

        nvml_stats = nvml_mon.stop() if nvml_mon is not None else None
        proc_stats = proc_mon.stop(len(infer_times))
        cg_stats = read_cgroup_stats(cg_dir) if vps_mem_limit is not None else {}
    except EOFError:
        rc = proc.wait()
        if vps_mem_limit is not None and rc in (-9, 137):
            return {"status": "OOM", "mem_limit": vps_mem_limit, "exit_code": rc}, None
        raise RuntimeError(f"Rust worker closed stdout unexpectedly (rc={rc}): {proc.stderr.read()}")

    proc.stdin.close()
    rc = proc.wait(timeout=15)
    if rc != 0:
        if vps_mem_limit is not None and rc in (-9, 137):
            return {"status": "OOM", "mem_limit": vps_mem_limit, "exit_code": rc}, None
        raise RuntimeError(f"Rust worker exited {rc}: {proc.stderr.read()}")

    if is_gpu:
        time.sleep(GPU_COOLDOWN_S)

    greedy_rows = None
    if greedy and last_fc is not None:
        greedy_rows = [[row[c] for c in COLS] for row in last_fc["mean"]]

    extra: dict[str, Any] = {"ipc_wall_p50_ms": round(float(np.percentile(wall_times, 50)), 2)}
    if vps_mem_limit is not None:
        extra["status"] = "OK"
        extra["mem_limit"] = vps_mem_limit
        extra.update(cg_stats)

    stats = summarize_stats(
        infer_times,
        1,
        payload_template["sample_count"],
        payload_template["pred_len"],
        proc_stats,
        nvml_stats,
        extra=extra,
    )
    return stats, greedy_rows


def run_rust_batch_scenario(nvml: NvmlClient | None) -> dict[str, Any]:
    """Benchmark Rust --batch-dir across 5 consecutive batches of 4 series (20 CSVs)."""
    idle = nvml.measure_idle() if nvml is not None else None
    n_batches = 5
    batch_size = 4
    n_files = n_batches * batch_size

    with tempfile.TemporaryDirectory() as tmp_in, tempfile.TemporaryDirectory() as tmp_out:
        csv_text = CSV_PATH.read_text()
        for idx in range(n_files):
            (Path(tmp_in) / f"series_{idx:02d}.csv").write_text(csv_text)

        cmd = [
            str(RUST_BIN),
            "--batch-dir", tmp_in,
            "--output-dir", tmp_out,
            "--batch-size", str(batch_size),
            "--lookback", "400",
            "--pred-len", "24",
            "--sample-count", "5",
            "--temperature", "1.0",
            "--top-p", "0.9",
            "--seed", "42",
            "--device", "cuda",
            "--dtype", "f32",
        ]
        proc = subprocess.Popen(
            cmd,
            cwd=str(ROOT),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
        )
        assert proc.stderr is not None
        proc_mon = ProcMonitor(proc.pid)
        nvml_mon = NvmlMonitor(nvml, idle) if (nvml is not None and idle is not None) else None
        proc_mon.start()
        if nvml_mon is not None:
            nvml_mon.start()

        t0 = time.perf_counter()
        stderr_txt = proc.stderr.read()
        _, status, rusage = os.wait4(proc.pid, 0)
        total_wall_ms = (time.perf_counter() - t0) * 1000.0
        proc.returncode = os.waitstatus_to_exitcode(status)
        nvml_stats = nvml_mon.stop() if nvml_mon is not None else None
        proc_stats = proc_mon.stop(n_batches)
        if proc.returncode != 0:
            raise RuntimeError(f"Rust batch failed ({proc.returncode}): {stderr_txt}")
        cpu_time_s = rusage.ru_utime + rusage.ru_stime
        wall_s = max(total_wall_ms / 1000.0, 1e-9)
        cpu_cores_pct = 100.0 * cpu_time_s / wall_s
        proc_stats["ram_peak_mib"] = round(max(proc_stats["ram_peak_mib"], rusage.ru_maxrss / 1024.0), 2)
        proc_stats["cpu_time_s"] = round(cpu_time_s, 4)
        proc_stats["cpu_ms_per_inf"] = round((cpu_time_s * 1000.0) / n_batches, 3)
        proc_stats["cpu_util_cores_pct"] = round(cpu_cores_pct, 2)
        proc_stats["cpu_util_total_pct"] = round(cpu_cores_pct / float(LOGICAL_CPUS), 2)

    time.sleep(GPU_COOLDOWN_S)

    m = re.search(r"in ([0-9.]+)(ms|s)\b", stderr_txt)
    if not m:
        raise RuntimeError(f"Could not parse batch timing from stderr: {stderr_txt!r}")
    val = float(m.group(1))
    total_infer_ms = val if m.group(2) == "ms" else val * 1000.0
    per_batch_ms = total_infer_ms / float(n_batches)

    return summarize_stats(
        [per_batch_ms],
        batch_size=batch_size,
        sample_count=5,
        pred_len=24,
        proc_stats=proc_stats,
        nvml_stats=nvml_stats,
        extra={
            "runs": n_batches,
            "total_batch_loop_ms": round(total_infer_ms, 2),
            "process_wall_ms": round(total_wall_ms, 2),
            "note": "5 consecutive batches of 4 via --batch-dir (includes CSV writes)",
        },
    )


def run_cold_oneshot(
    engine: str,
    device: str,
    runs: int,
    nvml: NvmlClient | None,
) -> dict[str, Any]:
    is_gpu = device == "cuda"
    if engine == "pytorch":
        py_dev = "cuda:0" if is_gpu else "cpu"
        code = (
            "import sys, pandas as pd, torch; "
            f"sys.path.insert(0, {str((ROOT / 'scripts/Kronos_ref').resolve())!r}); "
            "from model import Kronos, KronosPredictor, KronosTokenizer; "
            f"df = pd.read_csv({str(CSV_PATH)!r}).tail(400).reset_index(drop=True); "
            "x_ts = pd.to_datetime(df['timestamps']); "
            "deltas = sorted(d for d in x_ts.diff().dropna() if d > pd.Timedelta(0)); "
            "step = deltas[len(deltas)//2]; "
            "y_ts = pd.Series([x_ts.iloc[-1] + step * i for i in range(1, 25)]); "
            "tok = KronosTokenizer.from_pretrained('models/tokenizer').eval().float(); "
            "m = Kronos.from_pretrained('models/base').eval().float(); "
            f"p = KronosPredictor(m, tok, device={py_dev!r}, max_context=512, clip=5); "
            "p.predict(df[['open','high','low','close','volume','amount']], x_ts, y_ts, pred_len=24, T=1.0, top_k=1, top_p=1.0, sample_count=1, verbose=False); "
            + ("torch.cuda.synchronize()" if is_gpu else "")
        )
        cmd = [sys.executable, "-c", code]
    else:
        cmd = [
            str(RUST_BIN),
            "--input", str(CSV_PATH),
            "--lookback", "400",
            "--pred-len", "24",
            "--sample-count", "1",
            "--temperature", "0",
            "--device", device,
            "--dtype", "f32",
            "-o", "/dev/null",
        ]

    wall_list: list[float] = []
    rss_list: list[float] = []
    cpu_list: list[float] = []
    vram_deltas: list[float] = []
    power_means: list[float] = []
    power_peaks: list[float] = []
    gpu_utils: list[float] = []
    nvml_sample_counts: list[int] = []

    for _ in range(runs):
        idle = nvml.measure_idle(duration_s=0.35) if (is_gpu and nvml is not None) else None
        nvml_mon = NvmlMonitor(nvml, idle, interval_s=0.025) if (is_gpu and nvml is not None and idle is not None) else None
        t0 = time.perf_counter()
        proc = subprocess.Popen(cmd, cwd=str(ROOT), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if nvml_mon is not None:
            nvml_mon.start()
        _, status, rusage = os.wait4(proc.pid, 0)
        wall_ms = (time.perf_counter() - t0) * 1000.0
        nvml_stats = nvml_mon.stop() if nvml_mon is not None else None
        if not (os.WIFEXITED(status) and os.WEXITSTATUS(status) == 0):
            raise RuntimeError(f"Cold one-shot failed for {engine} ({device})")

        wall_list.append(wall_ms)
        rss_list.append(rusage.ru_maxrss / 1024.0)
        cpu_list.append(rusage.ru_utime + rusage.ru_stime)
        if nvml_stats is not None:
            vram_deltas.append(nvml_stats["vram_delta_peak_mib"])
            power_means.append(nvml_stats["power_mean_w"])
            power_peaks.append(nvml_stats["power_peak_w"])
            gpu_utils.append(nvml_stats["gpu_util_peak_pct"])
            nvml_sample_counts.append(nvml_stats["samples_count"])
        if is_gpu:
            time.sleep(GPU_COOLDOWN_S)

    med_wall_ms = float(statistics.median(wall_list))
    med_cpu_s = float(statistics.median(cpu_list))
    candles_per_inf = 24
    tokens_per_inf = 48
    out: dict[str, Any] = {
        "runs": runs,
        "p50_ms": round(med_wall_ms, 2),
        "min_ms": round(min(wall_list), 2),
        "max_ms": round(max(wall_list), 2),
        "ram_peak_mib": round(float(statistics.median(rss_list)), 2),
        "cpu_time_s": round(med_cpu_s, 4),
        "cpu_util_cores_pct": round(100.0 * med_cpu_s / (med_wall_ms / 1000.0), 2),
        "cpu_util_total_pct": round((100.0 * med_cpu_s / (med_wall_ms / 1000.0)) / float(LOGICAL_CPUS), 2),
        "tok_per_s_end_to_end": round(tokens_per_inf / (med_wall_ms / 1000.0), 2),
        "candles_per_s_end_to_end": round(candles_per_inf / (med_wall_ms / 1000.0), 2),
    }
    if is_gpu and vram_deltas:
        p_mean = float(statistics.median(power_means))
        out.update({
            "vram_delta_peak_mib": round(float(statistics.median(vram_deltas)), 2),
            "power_mean_w": round(p_mean, 2),
            "power_peak_w": round(float(max(power_peaks)), 2),
            "gpu_util_peak_pct": round(float(statistics.median(gpu_utils)), 2),
            "energy_j_per_inf": round(p_mean * (med_wall_ms / 1000.0), 3),
            "nvml_samples_min": min(nvml_sample_counts),
        })
    return out


def run_vps_cold_oneshot(engine: str, mem_limit: str, runs: int = 3) -> dict[str, Any]:
    """Run cold one-shot CPU inference inside a 1-vCPU cgroup v2 memory-capped scope."""
    if engine == "pytorch":
        code = (
            "import sys, pandas as pd, torch; "
            "torch.set_num_threads(1); torch.set_num_interop_threads(1); "
            f"sys.path.insert(0, {str((ROOT / 'scripts/Kronos_ref').resolve())!r}); "
            "from model import Kronos, KronosPredictor, KronosTokenizer; "
            f"df = pd.read_csv({str(CSV_PATH)!r}).tail(400).reset_index(drop=True); "
            "x_ts = pd.to_datetime(df['timestamps']); "
            "deltas = sorted(d for d in x_ts.diff().dropna() if d > pd.Timedelta(0)); "
            "step = deltas[len(deltas)//2]; "
            "y_ts = pd.Series([x_ts.iloc[-1] + step * i for i in range(1, 25)]); "
            "tok = KronosTokenizer.from_pretrained('models/tokenizer').eval().float(); "
            "m = Kronos.from_pretrained('models/base').eval().float(); "
            "p = KronosPredictor(m, tok, device='cpu', max_context=512, clip=5); "
            "p.predict(df[['open','high','low','close','volume','amount']], x_ts, y_ts, pred_len=24, T=1.0, top_k=1, top_p=1.0, sample_count=1, verbose=False)"
        )
        inner_cmd = [sys.executable, "-c", code]
    else:
        inner_cmd = [
            str(RUST_BIN),
            "--input", str(CSV_PATH),
            "--lookback", "400",
            "--pred-len", "24",
            "--sample-count", "1",
            "--temperature", "0",
            "--device", "cpu",
            "--dtype", "f32",
            "-o", "/dev/null",
        ]

    wrapper = (
        "import json, os, subprocess, sys, time; from pathlib import Path; "
        "cg = Path('/proc/self/cgroup').read_text().strip().split(':')[-1]; "
        "d = Path('/sys/fs/cgroup' + cg); "
        "t0 = time.perf_counter(); "
        "p = subprocess.Popen(sys.argv[1:], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL); "
        "_, status, rusage = os.wait4(p.pid, 0); "
        "dt = (time.perf_counter() - t0) * 1000.0; "
        "peak = int((d / 'memory.peak').read_text().strip()) / 1048576.0; "
        "ev = dict(line.split() for line in (d / 'memory.events').read_text().splitlines()); "
        "print(json.dumps({'rc': os.waitstatus_to_exitcode(status), 'wall_ms': dt, "
        "'rss_mib': rusage.ru_maxrss / 1024.0, 'cpu_s': rusage.ru_utime + rusage.ru_stime, "
        "'cgroup_peak_mib': peak, 'oom_kill': int(ev.get('oom_kill', 0))}), flush=True)"
    )

    env = os.environ.copy()
    env.update(VPS_ENV_OVERRIDES)
    cmd = vps_wrap_cmd(["python3", "-c", wrapper, *inner_cmd], mem_limit)

    walls: list[float] = []
    rss_list: list[float] = []
    cpus: list[float] = []
    cg_peaks: list[float] = []
    oom_kills = 0

    for _ in range(runs):
        proc = subprocess.run(cmd, cwd=str(ROOT), env=env, capture_output=True, text=True, check=True)
        res = json.loads(proc.stdout.strip().splitlines()[-1])
        oom_kills += int(res["oom_kill"])
        if res["rc"] != 0 or res["oom_kill"] > 0:
            return {
                "status": "OOM",
                "mem_limit": mem_limit,
                "exit_code": res["rc"],
                "cgroup_peak_mib": round(res["cgroup_peak_mib"], 2),
                "cgroup_oom_kill": oom_kills,
            }
        walls.append(res["wall_ms"])
        rss_list.append(res["rss_mib"])
        cpus.append(res["cpu_s"])
        cg_peaks.append(res["cgroup_peak_mib"])

    med_wall_ms = float(statistics.median(walls))
    med_cpu_s = float(statistics.median(cpus))
    return {
        "status": "OK",
        "mem_limit": mem_limit,
        "runs": runs,
        "p50_ms": round(med_wall_ms, 2),
        "min_ms": round(min(walls), 2),
        "max_ms": round(max(walls), 2),
        "ram_peak_mib": round(float(statistics.median(rss_list)), 2),
        "cgroup_peak_mib": round(max(cg_peaks), 2),
        "cgroup_oom_kill": oom_kills,
        "cpu_time_s": round(med_cpu_s, 4),
        "cpu_util_cores_pct": round(100.0 * med_cpu_s / (med_wall_ms / 1000.0), 2),
        "tok_per_s_end_to_end": round(48.0 / (med_wall_ms / 1000.0), 2),
        "candles_per_s_end_to_end": round(24.0 / (med_wall_ms / 1000.0), 2),
    }


def run_vps_suite() -> dict[str, Any]:
    """Run all 1-vCPU / 1.5 GiB -> 2 GiB VPS trading-bot scenarios."""
    warm_scenarios: list[dict[str, Any]] = []

    def run_with_fallback(fn, *args, **kwargs):
        res, out = fn(*args, vps_mem_limit="1536M", **kwargs)
        if res.get("status") == "OOM":
            print(f"    -> Hit OOM at 1536M; retrying at 2G ...", flush=True)
            res_2g, out_2g = fn(*args, vps_mem_limit="2G", **kwargs)
            return {"limit_1536m": res, "result": res_2g, "effective_limit": "2G"}, out_2g
        return {"limit_1536m": None, "result": res, "effective_limit": "1536M"}, out

    # 1. Warm persistent daemon F32 Greedy (lb=400, p=24, s=1)
    print("\n[VPS] Running vps_warm_f32_s1 (1 vCPU, MemoryMax=1536M, 0 swap) ...", flush=True)
    py_cfg_s1 = {
        "device": "cpu", "dtype": "f32", "lookback": 400, "pred_len": 24,
        "sample_count": 1, "batch_size": 1, "greedy": True, "top_p": 1.0,
        "warmup": 1, "min_runs": 3, "min_duration_s": 0.0, "seed": 42, "single_thread": True,
    }
    py_s1_wrap, py_s1_greedy = run_with_fallback(run_pytorch_scenario, py_cfg_s1, None)
    rs_s1_f32_wrap, rs_s1_f32_greedy = run_with_fallback(
        run_rust_warm_scenario, "cpu", "f32",
        {"input_path": str(CSV_PATH), "lookback": 400, "pred_len": 24, "sample_count": 1, "temperature": 0.0},
        1, 6, 5.0, True, None,
    )
    if py_s1_greedy is not None and rs_s1_f32_greedy is not None:
        rs_s1_f32_wrap["result"]["max_rel_diff"] = max_rel_diff(py_s1_greedy, rs_s1_f32_greedy)
    warm_scenarios.append({
        "id": "vps_warm_f32_s1",
        "label": "F32 Greedy Daemon (lb=400, p=24, s=1)",
        "rust": rs_s1_f32_wrap,
        "pytorch": py_s1_wrap,
    })

    # 2. Warm persistent daemon BF16 Greedy (lb=400, p=24, s=1) — ultra-low-RAM Rust profile
    print("\n[VPS] Running vps_warm_bf16_s1 (1 vCPU, MemoryMax=1536M, 0 swap) ...", flush=True)
    rs_s1_bf16_wrap, rs_s1_bf16_greedy = run_with_fallback(
        run_rust_warm_scenario, "cpu", "bf16",
        {"input_path": str(CSV_PATH), "lookback": 400, "pred_len": 24, "sample_count": 1, "temperature": 0.0},
        1, 5, 5.0, True, None,
    )
    if py_s1_greedy is not None and rs_s1_bf16_greedy is not None:
        rs_s1_bf16_wrap["result"]["max_rel_diff"] = max_rel_diff(py_s1_greedy, rs_s1_bf16_greedy)
    warm_scenarios.append({
        "id": "vps_warm_bf16_s1",
        "label": "BF16 Ultra-Low-RAM Daemon (lb=400, p=24, s=1)",
        "rust": rs_s1_bf16_wrap,
        "pytorch": None,
        "baseline_pytorch": py_s1_wrap,
    })

    # 3. Warm persistent daemon F32 Stochastic s=5 (lb=400, p=24, s=5)
    print("\n[VPS] Running vps_warm_f32_s5 (1 vCPU, MemoryMax=1536M, 0 swap) ...", flush=True)
    py_cfg_s5 = {
        "device": "cpu", "dtype": "f32", "lookback": 400, "pred_len": 24,
        "sample_count": 5, "batch_size": 1, "greedy": False, "top_p": 0.9,
        "warmup": 1, "min_runs": 2, "min_duration_s": 0.0, "seed": 42, "single_thread": True,
    }
    py_s5_wrap, _ = run_with_fallback(run_pytorch_scenario, py_cfg_s5, None)
    rs_s5_wrap, _ = run_with_fallback(
        run_rust_warm_scenario, "cpu", "f32",
        {"input_path": str(CSV_PATH), "lookback": 400, "pred_len": 24, "sample_count": 5, "temperature": 1.0, "top_p": 0.9, "seed": 42},
        1, 5, 5.0, False, None,
    )
    warm_scenarios.append({
        "id": "vps_warm_f32_s5",
        "label": "F32 Stoch Quantile Daemon (lb=400, p=24, s=5)",
        "rust": rs_s5_wrap,
        "pytorch": py_s5_wrap,
    })

    # 4. Cold one-shot CLI (cron-style bot, lb=400, p=24, s=1)
    print("\n[VPS] Running vps_cold_f32_s1 (1 vCPU, MemoryMax=1536M, 0 swap) ...", flush=True)
    rs_cold = run_vps_cold_oneshot("rust", "1536M", runs=3)
    rs_cold_wrap = {"limit_1536m": None, "result": rs_cold, "effective_limit": "1536M"}
    if rs_cold.get("status") == "OOM":
        rs_cold_wrap = {"limit_1536m": rs_cold, "result": run_vps_cold_oneshot("rust", "2G", runs=3), "effective_limit": "2G"}

    py_cold = run_vps_cold_oneshot("pytorch", "1536M", runs=3)
    py_cold_wrap = {"limit_1536m": None, "result": py_cold, "effective_limit": "1536M"}
    if py_cold.get("status") == "OOM":
        print("    -> PyTorch cold hit OOM at 1536M; retrying at 2G ...", flush=True)
        py_cold_wrap = {"limit_1536m": py_cold, "result": run_vps_cold_oneshot("pytorch", "2G", runs=3), "effective_limit": "2G"}

    return {
        "sandbox": "systemd-run --user --scope (MemoryMax=1536M/2G, MemorySwapMax=0, CPUQuota=100%, taskset -c 0, single-thread)",
        "warm": warm_scenarios,
        "cold": {
            "id": "vps_cold_f32_s1",
            "label": "F32 One-Shot Cron (lb=400, p=24, s=1)",
            "rust": rs_cold_wrap,
            "pytorch": py_cold_wrap,
        },
        "vcore_scaling": run_vps_vcore_scaling(),
    }


def run_vps_vcore_scaling() -> list[dict[str, Any]]:
    """Measure warm kronos-rs CPU scaling across 1, 2, 4, and 8 physical P-cores."""
    configs = [
        (1, "0", "OVH Value (1 vCore, 2-4 GB)"),
        (2, "0,2", "OVH Essential (2 vCores, 4-8 GB)"),
        (4, "0,2,4,6", "OVH Comfort (4 vCores, 4-16 GB)"),
        (8, "0,2,4,6,8,10,12,14", "OVH Elite (8 vCores, 8-32 GB)"),
    ]
    rows: list[dict[str, Any]] = []
    base_s1_p50: float | None = None
    base_s5_p50: float | None = None
    for n_cores, cpuset, tier in configs:
        print(f"\n[VCORE] Running {n_cores} vCore(s) ({tier}) ...", flush=True)
        s1_stats, _ = run_rust_warm_scenario(
            "cpu", "f32",
            {"input_path": str(CSV_PATH), "lookback": 400, "pred_len": 24, "sample_count": 1, "temperature": 0.0},
            warmup=1, min_runs=4, min_duration_s=3.0, greedy=True, nvml=None,
            cpuset=cpuset, thread_count=n_cores,
        )
        s5_stats, _ = run_rust_warm_scenario(
            "cpu", "f32",
            {"input_path": str(CSV_PATH), "lookback": 400, "pred_len": 24, "sample_count": 5, "temperature": 1.0, "top_p": 0.9, "seed": 42},
            warmup=1, min_runs=4, min_duration_s=3.0, greedy=False, nvml=None,
            cpuset=cpuset, thread_count=n_cores,
        )
        if base_s1_p50 is None:
            base_s1_p50 = s1_stats["p50_ms"]
            base_s5_p50 = s5_stats["p50_ms"]
        rows.append({
            "vcores": n_cores,
            "cpuset": cpuset,
            "ovh_tier": tier,
            "s1_greedy": s1_stats,
            "s5_stoch": s5_stats,
            "s1_scaling_vs_1vcore": round(base_s1_p50 / s1_stats["p50_ms"], 2),
            "s5_scaling_vs_1vcore": round((base_s5_p50 or s5_stats["p50_ms"]) / s5_stats["p50_ms"], 2),
        })
    return rows


# ---------------------------------------------------------------------------
# Parity & system metadata
# ---------------------------------------------------------------------------

def max_rel_diff(py_rows: list[list[float]], rs_rows: list[list[float]]) -> float:
    py_arr = np.asarray(py_rows, dtype=np.float64)
    rs_arr = np.asarray(rs_rows, dtype=np.float64)
    if py_arr.shape != rs_arr.shape:
        raise ValueError(f"Parity shape mismatch: {py_arr.shape} vs {rs_arr.shape}")
    rel = np.abs(py_arr - rs_arr) / np.maximum(np.abs(py_arr), 1e-8)
    return float(rel.max())


def collect_metadata() -> dict[str, Any]:
    cpu_model = "unknown"
    for line in Path("/proc/cpuinfo").read_text().splitlines():
        if line.startswith("model name"):
            cpu_model = line.split(":", 1)[1].strip()
            break

    mem_total_gib = 0.0
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemTotal:"):
            mem_total_gib = int(line.split()[1]) / (1024.0 * 1024.0)
            break

    gpu_info = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
        text=True,
    ).strip()
    rust_ver = subprocess.check_output(["rustc", "--version"], text=True).strip()
    git_rev = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=str(ROOT), text=True).strip()

    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": git_rev,
        "os": f"{platform.system()} {platform.release()}",
        "cpu_model": cpu_model,
        "logical_cpus": LOGICAL_CPUS,
        "ram_total_gib": round(mem_total_gib, 2),
        "gpu": gpu_info,
        "python_version": platform.python_version(),
        "pytorch_version": torch.__version__,
        "pytorch_cuda": torch.version.cuda,
        "pytorch_cpu_threads": torch.get_num_threads(),
        "rust_version": rust_ver,
        "tokens_per_candle": TOKENS_PER_CANDLE,
        "model_config": json.loads((ROOT / "models/base/config.json").read_text()),
        "tokenizer_config": json.loads((ROOT / "models/tokenizer/config.json").read_text()),
    }


# ---------------------------------------------------------------------------
# Report generation
# ---------------------------------------------------------------------------

def fmt_parity(val: float | None, note: str | None = None) -> str:
    if val is not None:
        return f"`{val:.2e}`"
    return note if note else "stochastic"


def render_markdown(report: dict[str, Any]) -> str:
    meta = report["metadata"]
    warm_gpu = report["warm_gpu"]
    warm_cpu = report["warm_cpu"]
    cold = report["cold_oneshot"]

    lines: list[str] = []
    lines.append("# Kronos Inference Benchmark: `kronos-rs` vs PyTorch Reference")
    lines.append("")
    lines.append(f"Generated: `{meta['timestamp_utc']}` | Commit: `{meta['git_commit']}`")
    lines.append("")
    lines.append("> Looking for `Kronos-base` vs `Kronos-small` vs `Kronos-mini`? See [BENCHMARKS_MODELS.md](BENCHMARKS_MODELS.md).")
    lines.append("")
    lines.append("## 1. Environment & Methodology")
    lines.append("")
    lines.append("### Hardware & Software Stack")
    lines.append(f"- **CPU**: `{meta['cpu_model']}` (`{meta['logical_cpus']}` logical threads)")
    lines.append(f"- **RAM**: `{meta['ram_total_gib']:.2f} GiB`")
    lines.append(f"- **GPU**: `{meta['gpu']}`")
    lines.append(f"- **OS / Kernel**: `{meta['os']}`")
    lines.append(f"- **Python / PyTorch**: `Python {meta['python_version']}`, `PyTorch {meta['pytorch_version']}` (CUDA `{meta['pytorch_cuda']}`, `torch.get_num_threads()={meta['pytorch_cpu_threads']}`)")
    lines.append(f"- **Rust**: `{meta['rust_version']}` (`candle-core` + CUDA, `--release`)")
    lines.append(f"- **Model**: Kronos base (`d_model={meta['model_config']['d_model']}`, `n_layers={meta['model_config']['n_layers']}`, `n_heads={meta['model_config']['n_heads']}`, `s1_bits={meta['model_config']['s1_bits']}`, `s2_bits={meta['model_config']['s2_bits']}`)")
    lines.append("")
    lines.append("### Standards & Accounting Conventions (MLPerf Inference / MLPerf Power)")
    lines.append("- **Process Isolation**: Every engine & scenario runs in its own isolated subprocess (`--worker-config` for PyTorch, `--serve-jsonl` / `--batch-dir` / one-shot CLI for `kronos-rs`) with a 1.0s GPU cooldown between runs.")
    lines.append("- **Warmup & Measurement Window**: Explicit warmup iterations execute before timing and before starting `/proc` & NVML monitors. Warm loops run at least `min_runs` iterations and at least `min_duration_s` seconds (up to 25 runs).")
    lines.append("- **Latency & Throughput**: Reported as `p50` (median), `p95`, and `mean ± std` in milliseconds (using `torch.cuda.synchronize()` for PyTorch GPU and internal `elapsed_ms` synchronized on device for Rust). **Token definition**: Kronos emits **2 hierarchical BSQ tokens per predicted candle** (`s1` coarse + `s2` fine), so `tokens = 2 × batch_size × sample_count × pred_len` and `tok/s = tokens / (p50_ms / 1000)`.")
    lines.append("- **Memory & Utilization**: `Peak RAM` is `VmHWM` from `/proc/<pid>/status` (`ru_maxrss` via `wait4` for one-shot). `Peak VRAM Δ` is `peak_vram_used - idle_vram_baseline` polled at ~25 Hz via NVML (`libnvidia-ml.so.1`), avoiding WSL2 `compute-apps` `[N/A]` limits. CPU utilization is exact `(Δutime + Δstime) / wall_time` (`100%` = 1 logical core; system-wide `%` also stored in `benchmarks/results.json`).")
    lines.append("- **Power & Energy**: Mean and peak GPU board power (`W`) are sampled via NVML during the active window. `Energy/forecast (J) = P_mean × (mean_ms / 1000)`, and `tok/J = tokens_per_inf / Energy_per_inf`.")
    lines.append("- **Architectural Note**: The official PyTorch reference (`scripts/Kronos_ref`) recomputes the full context window at every autoregressive step (no KV cache). `kronos-rs` implements pre-allocated `LayerKvCache`, fused QKV/SwiGLU weights, RoPE cache, and precomputed `TimeEmbedding`, plus `--exact-sliding-window` when exact parity beyond `max_context=512` is required.")
    lines.append("")

    # Section 2: GPU Performance
    lines.append("## 2. GPU Performance & Throughput (CUDA)")
    lines.append("")
    lines.append("| Scenario | Engine | p50 (ms) | p95 (ms) | Mean ± Std (ms) | Candles/s | Tok/s | Speedup | Max Rel Diff |")
    lines.append("| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for item in warm_gpu:
        scen = item["label"]
        py = item["pytorch"]
        for eng_label, eng in item["rust_variants"]:
            sp = py["p50_ms"] / eng["p50_ms"]
            parity = fmt_parity(eng.get("max_rel_diff"), eng.get("parity_note"))
            lines.append(
                f"| {scen} | {eng_label} | **{eng['p50_ms']:.2f}** | {eng['p95_ms']:.2f} | "
                f"{eng['mean_ms']:.2f} ± {eng['std_ms']:.2f} | {eng['candles_per_s']:.1f} | **{eng['tok_per_s']:.1f}** | "
                f"**{sp:.2f}x** | {parity} |"
            )
        lines.append(
            f"| {scen} | PyTorch ref | {py['p50_ms']:.2f} | {py['p95_ms']:.2f} | "
            f"{py['mean_ms']:.2f} ± {py['std_ms']:.2f} | {py['candles_per_s']:.1f} | {py['tok_per_s']:.1f} | 1.00x | ref |"
        )
    lines.append("")
    lines.append("> **Batch note (`gpu_f32_batch_4x5`)**: `kronos-rs` runs 5 consecutive batches of 4 series via `--batch-dir` (including CSV write I/O inside the timed loop); PyTorch runs `predict_batch` warm in memory.")
    lines.append("")

    # Section 3: GPU Footprint & Power
    lines.append("## 3. GPU Resource Footprint, Utilization & Energy")
    lines.append("")
    lines.append("| Scenario | Engine | Peak RAM (MiB) | Peak VRAM Δ (MiB) | GPU Util Mean/Peak (%) | Power Mean/Peak (W) | Energy (J/inf) | Tok/J | CPU Util (cores %) |")
    lines.append("| :--- | :--- | ---: | ---: | :---: | :---: | ---: | ---: | ---: |")
    for item in warm_gpu:
        scen = item["label"]
        for eng_label, eng in item["rust_variants"]:
            lines.append(
                f"| {scen} | {eng_label} | {eng['ram_peak_mib']:.1f} | {eng['vram_delta_peak_mib']:.1f} | "
                f"{eng['gpu_util_mean_pct']:.0f}% / {eng['gpu_util_peak_pct']:.0f}% | "
                f"{eng['power_mean_w']:.1f} / {eng['power_peak_w']:.1f} | "
                f"{eng['energy_j_per_inf']:.2f} | **{eng['tok_per_joule']:.1f}** | {eng['cpu_util_cores_pct']:.1f}% |"
            )
        py = item["pytorch"]
        lines.append(
            f"| {scen} | PyTorch ref | {py['ram_peak_mib']:.1f} | {py['vram_delta_peak_mib']:.1f} "
            f"(alloc {py['torch_vram_alloc_mib']:.0f}) | "
            f"{py['gpu_util_mean_pct']:.0f}% / {py['gpu_util_peak_pct']:.0f}% | "
            f"{py['power_mean_w']:.1f} / {py['power_peak_w']:.1f} | "
            f"{py['energy_j_per_inf']:.2f} | {py['tok_per_joule']:.1f} | {py['cpu_util_cores_pct']:.1f}% |"
        )
    lines.append("")

    # Section 4: CPU
    lines.append("## 4. CPU Performance, Throughput & Resource Footprint")
    lines.append("")
    lines.append("| Scenario | Engine | p50 (ms) | p95 (ms) | Candles/s | Tok/s | Speedup | Peak RAM (MiB) | CPU Util (cores %) | CPU Time/inf (ms) | Max Rel Diff |")
    lines.append("| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for item in warm_cpu:
        scen = item["label"]
        py = item["pytorch"]
        rs = item["rust"]
        sp = py["p50_ms"] / rs["p50_ms"]
        parity = fmt_parity(rs.get("max_rel_diff"))
        lines.append(
            f"| {scen} | kronos-rs | **{rs['p50_ms']:.2f}** | {rs['p95_ms']:.2f} | {rs['candles_per_s']:.2f} | "
            f"**{rs['tok_per_s']:.2f}** | **{sp:.2f}x** | {rs['ram_peak_mib']:.1f} | "
            f"{rs['cpu_util_cores_pct']:.1f}% | {rs['cpu_ms_per_inf']:.1f} | {parity} |"
        )
        lines.append(
            f"| {scen} | PyTorch ref | {py['p50_ms']:.2f} | {py['p95_ms']:.2f} | {py['candles_per_s']:.2f} | "
            f"{py['tok_per_s']:.2f} | 1.00x | {py['ram_peak_mib']:.1f} | "
            f"{py['cpu_util_cores_pct']:.1f}% | {py['cpu_ms_per_inf']:.1f} | ref |"
        )
    lines.append("")

    # Section 5: Low-Resource VPS Simulation
    vps = report.get("vps_1vcpu_2gb")
    if vps:
        lines.append("## 5. Low-Resource VPS Simulation (1 vCPU, 1.5 GiB / 2 GiB RAM, 0 Swap)")
        lines.append("")
        lines.append(
            "- **Sandbox**: `systemd-run --user --scope` enforcing `CPUQuota=100%`, `taskset -c 0` (1 logical thread), "
            "`MemorySwapMax=0` (zero swap), and single-thread env (`RAYON_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, `torch.set_num_threads(1)`)."
        )
        lines.append(
            "- **Memory Budget**: `MemoryMax=1536M` models a **2 GiB RAM VPS** leaving `512 MiB` headroom for Linux OS + systemd + trading bot orchestration. "
            "If an engine hits OOM at `1536M`, it is marked `OOM @ 1536M` and re-tested at `2G` (`2048M`)."
        )
        lines.append("")
        lines.append("### 5.1 Always-On Daemon (`--serve-jsonl` vs PyTorch Warm)")
        lines.append("")
        lines.append("| Scenario | Engine | Limit / Status | p50 (ms) | p95 (ms) | Candles/s | Tok/s | Speedup | Peak RSS (MiB) | Steady RSS (MiB) | RssAnon Peak (MiB) | Cgroup Peak (MiB) | RAM Drift | Max Rel Diff |")
        lines.append("| :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for item in vps["warm"]:
            scen = item["label"]
            rs_wrap = item["rust"]
            rs = rs_wrap["result"]
            py_wrap = item["pytorch"]
            py = py_wrap["result"] if py_wrap else None
            base_py = (py_wrap or item.get("baseline_pytorch") or {}).get("result")

            def _vps_row(eng_name: str, wrap: dict[str, Any], speedup_str: str, parity_str: str) -> str:
                r = wrap["result"]
                oom_note = "OOM @ 1536M -> " if wrap.get("limit_1536m") else ""
                status_str = f"{oom_note}{wrap['effective_limit']} {r.get('status', 'OK')}"
                if r.get("status") != "OK":
                    return f"| {scen} | {eng_name} | {status_str} | — | — | — | — | — | — | — | — | {r.get('cgroup_peak_mib', 0):.1f} | — | — |"
                return (
                    f"| {scen} | {eng_name} | {status_str} | **{r['p50_ms']:.1f}** | {r['p95_ms']:.1f} | "
                    f"{r['candles_per_s']:.2f} | **{r['tok_per_s']:.2f}** | {speedup_str} | "
                    f"{r['ram_peak_mib']:.1f} | {r['ram_median_mib']:.1f} | {r.get('rss_anon_peak_mib', 0):.1f} | "
                    f"{r.get('cgroup_peak_mib', 0):.1f} | {r.get('ram_drift_mib', 0):+.2f} MiB | {parity_str} |"
                )

            sp_rs = f"**{base_py['p50_ms'] / rs['p50_ms']:.2f}x**" if (base_py and base_py.get("status") == "OK" and rs.get("status") == "OK") else "—"
            parity_rs = fmt_parity(rs.get("max_rel_diff"), "stochastic" if "Stoch" in scen else None)
            rs_eng_name = "kronos-rs (BF16)" if "BF16" in scen else "kronos-rs (F32)"
            lines.append(_vps_row(rs_eng_name, rs_wrap, sp_rs, parity_rs))
            if py_wrap is not None:
                lines.append(_vps_row("PyTorch ref (F32)", py_wrap, "1.00x", "ref"))
        lines.append("")
        lines.append("### 5.2 One-Shot Cron Bot (`lb=400, pred_len=24, s=1, F32`)")
        lines.append("")
        lines.append("| Engine | Limit / Status | Median Wall (ms) | Min–Max Wall (ms) | Peak RSS (MiB) | Cgroup Peak (MiB) | CPU Time (s) | Tok/s (e2e) |")
        lines.append("| :--- | :---: | ---: | :---: | ---: | ---: | ---: | ---: |")
        cold_vps = vps["cold"]
        for eng_name, wrap in (("kronos-rs", cold_vps["rust"]), ("PyTorch ref", cold_vps["pytorch"])):
            r = wrap["result"]
            oom_note = "OOM @ 1536M -> " if wrap.get("limit_1536m") else ""
            status_str = f"{oom_note}{wrap['effective_limit']} {r.get('status', 'OK')}"
            if r.get("status") != "OK":
                lines.append(f"| {eng_name} | {status_str} | — | — | — | {r.get('cgroup_peak_mib', 0):.1f} | — | — |")
            else:
                lines.append(
                    f"| {eng_name} | {status_str} | **{r['p50_ms']:.1f}** | {r['min_ms']:.1f}–{r['max_ms']:.1f} | "
                    f"{r['ram_peak_mib']:.1f} | {r['cgroup_peak_mib']:.1f} | {r['cpu_time_s']:.3f} | {r['tok_per_s_end_to_end']:.2f} |"
                )
        lines.append("")
        lines.append(
            "> **Trading-bot takeaways**: On 1 vCPU, `kronos-rs` fits comfortably inside `1536M` (0 swap) with ~700–1150 MiB of free cgroup headroom "
            "and `0.00 MiB` steady-state RAM drift. Note that `taskset -c 0` uses one core of an `i9-13900HX`; on a shared cloud VPS vCPU (EPYC/Xeon), "
            "expect ~1.3–2.0× longer inference (`~2.5–5.5 s`), which still gives <2% duty cycle on 5m–1h trading bars. Also note that `RAYON_NUM_THREADS=1` "
            "outperforms unrestricted 32-thread CPU inference on this hybrid CPU (`1.84s` vs `2.57s`) by avoiding P+E core thread-pool overhead."
        )
        lines.append("")

        vcore_rows = vps.get("vcore_scaling")
        if vcore_rows:
            lines.append("### 5.3 Multi-vCore Thread Scaling & OVH VPS Tier Mapping (`kronos-rs`, F32, `lb=400, p=24`)")
            lines.append("")
            lines.append("| vCores / OVH Tier | `RAYON_NUM_THREADS` | `s=1` p50 (ms) | `s=1` Tok/s | `s=5` p50 (ms) | `s=5` Tok/s | Peak / Steady RSS (MiB) | Scaling vs 1 vCore (`s=1` / `s=5`) |")
            lines.append("| :--- | :---: | ---: | ---: | ---: | ---: | :---: | :---: |")
            for row in vcore_rows:
                s1 = row["s1_greedy"]
                s5 = row["s5_stoch"]
                lines.append(
                    f"| {row['ovh_tier']} | `{row['vcores']}` | **{s1['p50_ms']:.1f}** | {s1['tok_per_s']:.1f} | "
                    f"**{s5['p50_ms']:.1f}** | {s5['tok_per_s']:.1f} | "
                    f"{s5['ram_peak_mib']:.0f} / {s5['ram_median_mib']:.0f} | "
                    f"{row['s1_scaling_vs_1vcore']:.2f}x / {row['s5_scaling_vs_1vcore']:.2f}x |"
                )
            lines.append("")
            lines.append(
                "> **Scaling note**: `RAYON_NUM_THREADS=2` is the single-worker sweet spot. Beyond 2 threads, Rayon pool synchronization on small single-series "
                "matmuls slows down a single worker; on 4–8 vCore VPS tiers (`Comfort` / `Elite`), scale horizontally by running multiple `1`- or `2`-thread "
                "`--serve-jsonl` workers in parallel (which share read-only `mmap` model weights in kernel page cache)."
            )
            lines.append("")

    # Section 6: Cold Start
    lines.append("## 6. Cold Start / One-Shot CLI Footprint (`lb=400, pred_len=24, s=1, F32`)")
    lines.append("")
    lines.append("| Device | Engine | Median Wall (ms) | Min–Max Wall (ms) | Peak RSS (MiB) | Peak VRAM Δ (MiB) | CPU Time (s) | CPU Util (cores %) | Power Mean/Peak (W) | Energy (J) |")
    lines.append("| :--- | :--- | ---: | :---: | ---: | ---: | ---: | ---: | :---: | ---: |")
    for item in cold:
        dev = item["label"]
        for eng_label, d in (("kronos-rs", item["rust"]), ("PyTorch ref", item["pytorch"])):
            vram_str = f"{d['vram_delta_peak_mib']:.1f}" if "vram_delta_peak_mib" in d else "—"
            pwr_str = f"{d['power_mean_w']:.1f} / {d['power_peak_w']:.1f}" if "power_mean_w" in d else "—"
            eng_str = f"{d['energy_j_per_inf']:.2f}" if "energy_j_per_inf" in d else "—"
            lines.append(
                f"| {dev} | {eng_label} | **{d['p50_ms']:.1f}** | {d['min_ms']:.1f}–{d['max_ms']:.1f} | "
                f"{d['ram_peak_mib']:.1f} | {vram_str} | {d['cpu_time_s']:.3f} | "
                f"{d['cpu_util_cores_pct']:.1f}% | {pwr_str} | {eng_str} |"
            )
    lines.append("")

    # Section 7: Reproducibility
    lines.append("## 7. Reproducibility")
    lines.append("")
    lines.append("Requires a Python 3.10+ virtual environment with PyTorch (CUDA build for GPU runs) and the upstream Kronos reference (`torch`, `numpy`, `pandas`, `einops`, `huggingface_hub`, `safetensors`, `tqdm`):")
    lines.append("")
    lines.append("```bash")
    lines.append("# 1. Build kronos-rs (with CUDA for GPU benchmarks)")
    lines.append("cargo build --release --features cuda")
    lines.append("")
    lines.append("# 2. Clone the official Kronos reference & create a Python venv")
    lines.append("git clone https://github.com/shiyu-coder/Kronos scripts/Kronos_ref")
    lines.append("python3 -m venv .venv && source .venv/bin/activate")
    lines.append("pip install torch numpy pandas einops huggingface_hub safetensors tqdm")
    lines.append("")
    lines.append("# 3. Run the benchmark suite")
    lines.append("python scripts/benchmark_compare.py \\")
    lines.append("  --output-json benchmarks/results.json \\")
    lines.append("  --output-md BENCHMARKS.md")
    lines.append("```")
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main orchestrator
# ---------------------------------------------------------------------------

def run_suite(output_json: Path, output_md: Path) -> None:
    if not RUST_BIN.exists():
        raise FileNotFoundError(f"Rust binary not found at {RUST_BIN}; build with --features cuda first")

    nvml = NvmlClient(0)
    try:
        meta = collect_metadata()
        print(f"Hardware: {meta['cpu_model']} | {meta['gpu']}")
        print(f"Software: Python {meta['python_version']} / PyTorch {meta['pytorch_version']} | {meta['rust_version']}")

        warm_gpu: list[dict[str, Any]] = []
        warm_cpu: list[dict[str, Any]] = []
        cold_oneshot: list[dict[str, Any]] = []

        # --- GPU Warm Scenarios ---
        gpu_specs = [
            {
                "id": "gpu_f32_greedy_24",
                "label": "F32 Greedy (lb=400, p=24, s=1)",
                "dtype": "f32",
                "lookback": 400,
                "pred_len": 24,
                "sample_count": 1,
                "batch_size": 1,
                "greedy": True,
                "top_p": 1.0,
                "warmup": 2,
                "min_runs": 8,
                "min_duration_s": 3.0,
            },
            {
                "id": "gpu_f32_stoch_24_s5",
                "label": "F32 Stoch (lb=400, p=24, s=5)",
                "dtype": "f32",
                "lookback": 400,
                "pred_len": 24,
                "sample_count": 5,
                "batch_size": 1,
                "greedy": False,
                "top_p": 0.9,
                "warmup": 2,
                "min_runs": 6,
                "min_duration_s": 3.0,
            },
            {
                "id": "gpu_f32_greedy_96",
                "label": "F32 Greedy (lb=400, p=96, s=1)",
                "dtype": "f32",
                "lookback": 400,
                "pred_len": 96,
                "sample_count": 1,
                "batch_size": 1,
                "greedy": True,
                "top_p": 1.0,
                "warmup": 2,
                "min_runs": 5,
                "min_duration_s": 3.0,
            },
            {
                "id": "gpu_f32_sliding_512_48",
                "label": "F32 Sliding (lb=512, p=48, s=1)",
                "dtype": "f32",
                "lookback": 512,
                "pred_len": 48,
                "sample_count": 1,
                "batch_size": 1,
                "greedy": True,
                "top_p": 1.0,
                "warmup": 2,
                "min_runs": 5,
                "min_duration_s": 3.0,
                "sliding_both": True,
            },
            {
                "id": "gpu_f32_batch_4x5",
                "label": "F32 Batch 4x5 (lb=400, p=24)",
                "dtype": "f32",
                "lookback": 400,
                "pred_len": 24,
                "sample_count": 5,
                "batch_size": 4,
                "greedy": False,
                "top_p": 0.9,
                "warmup": 2,
                "min_runs": 5,
                "min_duration_s": 3.0,
                "is_batch": True,
            },
            {
                "id": "gpu_bf16_stoch_24_s5",
                "label": "BF16 Stoch (lb=400, p=24, s=5)",
                "dtype": "bf16",
                "lookback": 400,
                "pred_len": 24,
                "sample_count": 5,
                "batch_size": 1,
                "greedy": False,
                "top_p": 0.9,
                "warmup": 2,
                "min_runs": 6,
                "min_duration_s": 3.0,
            },
        ]

        for spec in gpu_specs:
            print(f"\n[GPU] Running {spec['id']} ...", flush=True)
            py_cfg = {
                "device": "cuda:0",
                "dtype": spec["dtype"],
                "lookback": spec["lookback"],
                "pred_len": spec["pred_len"],
                "sample_count": spec["sample_count"],
                "batch_size": spec["batch_size"],
                "greedy": spec["greedy"],
                "top_p": spec["top_p"],
                "warmup": spec["warmup"],
                "min_runs": spec["min_runs"],
                "min_duration_s": spec["min_duration_s"],
                "seed": 42,
            }
            py_stats, py_greedy = run_pytorch_scenario(py_cfg, nvml)

            rust_variants: list[tuple[str, dict[str, Any]]] = []
            if spec.get("is_batch"):
                rs_stats = run_rust_batch_scenario(nvml)
                rs_stats["parity_note"] = "batch"
                rust_variants.append(("kronos-rs (--batch-dir)", rs_stats))
            elif spec.get("sliding_both"):
                for exact_flag, r_label in ((False, "kronos-rs (rolling KV)"), (True, "kronos-rs (exact window)")):
                    rs_payload = {
                        "input_path": str(CSV_PATH),
                        "lookback": spec["lookback"],
                        "pred_len": spec["pred_len"],
                        "sample_count": spec["sample_count"],
                        "temperature": 0.0,
                        "exact_sliding_window": exact_flag,
                    }
                    rs_stats, rs_greedy = run_rust_warm_scenario(
                        "cuda", spec["dtype"], rs_payload,
                        spec["warmup"], spec["min_runs"], spec["min_duration_s"],
                        True, nvml,
                    )
                    rs_stats["max_rel_diff"] = max_rel_diff(py_greedy, rs_greedy)
                    rust_variants.append((r_label, rs_stats))
            else:
                rs_payload = {
                    "input_path": str(CSV_PATH),
                    "lookback": spec["lookback"],
                    "pred_len": spec["pred_len"],
                    "sample_count": spec["sample_count"],
                    "temperature": 0.0 if spec["greedy"] else 1.0,
                    "top_p": spec["top_p"],
                    "seed": 42,
                }
                rs_stats, rs_greedy = run_rust_warm_scenario(
                    "cuda", spec["dtype"], rs_payload,
                    spec["warmup"], spec["min_runs"], spec["min_duration_s"],
                    spec["greedy"], nvml,
                )
                if spec["greedy"]:
                    rs_stats["max_rel_diff"] = max_rel_diff(py_greedy, rs_greedy)
                rust_variants.append(("kronos-rs", rs_stats))

            warm_gpu.append({
                "id": spec["id"],
                "label": spec["label"],
                "pytorch": py_stats,
                "rust_variants": rust_variants,
            })

        # --- CPU Warm Scenarios ---
        cpu_specs = [
            {
                "id": "cpu_f32_greedy_24",
                "label": "F32 Greedy (lb=400, p=24, s=1)",
                "lookback": 400,
                "pred_len": 24,
                "sample_count": 1,
                "greedy": True,
                "top_p": 1.0,
                "warmup": 1,
                "min_runs": 3,
                "min_duration_s": 2.0,
            },
            {
                "id": "cpu_f32_stoch_24_s5",
                "label": "F32 Stoch (lb=400, p=24, s=5)",
                "lookback": 400,
                "pred_len": 24,
                "sample_count": 5,
                "greedy": False,
                "top_p": 0.9,
                "warmup": 1,
                "min_runs": 2,
                "min_duration_s": 2.0,
            },
            {
                "id": "cpu_f32_greedy_96",
                "label": "F32 Greedy (lb=400, p=96, s=1)",
                "lookback": 400,
                "pred_len": 96,
                "sample_count": 1,
                "greedy": True,
                "top_p": 1.0,
                "warmup": 1,
                "min_runs": 2,
                "min_duration_s": 2.0,
            },
        ]

        for spec in cpu_specs:
            print(f"\n[CPU] Running {spec['id']} ...", flush=True)
            py_cfg = {
                "device": "cpu",
                "dtype": "f32",
                "lookback": spec["lookback"],
                "pred_len": spec["pred_len"],
                "sample_count": spec["sample_count"],
                "batch_size": 1,
                "greedy": spec["greedy"],
                "top_p": spec["top_p"],
                "warmup": spec["warmup"],
                "min_runs": spec["min_runs"],
                "min_duration_s": spec["min_duration_s"],
                "seed": 42,
            }
            py_stats, py_greedy = run_pytorch_scenario(py_cfg, None)
            rs_payload = {
                "input_path": str(CSV_PATH),
                "lookback": spec["lookback"],
                "pred_len": spec["pred_len"],
                "sample_count": spec["sample_count"],
                "temperature": 0.0 if spec["greedy"] else 1.0,
                "top_p": spec["top_p"],
                "seed": 42,
            }
            rs_stats, rs_greedy = run_rust_warm_scenario(
                "cpu", "f32", rs_payload,
                spec["warmup"], spec["min_runs"], spec["min_duration_s"],
                spec["greedy"], None,
            )
            if spec["greedy"]:
                rs_stats["max_rel_diff"] = max_rel_diff(py_greedy, rs_greedy)
            warm_cpu.append({
                "id": spec["id"],
                "label": spec["label"],
                "pytorch": py_stats,
                "rust": rs_stats,
            })

        # --- Cold Start One-Shot Scenarios ---
        for dev_id, dev_label in (("cuda", "GPU (CUDA)"), ("cpu", "CPU")):
            print(f"\n[COLD] Running {dev_id}_f32_cold_oneshot ...", flush=True)
            rs_cold = run_cold_oneshot("rust", dev_id, runs=3, nvml=nvml if dev_id == "cuda" else None)
            py_cold = run_cold_oneshot("pytorch", dev_id, runs=3, nvml=nvml if dev_id == "cuda" else None)
            cold_oneshot.append({
                "id": f"{dev_id}_f32_cold_oneshot",
                "label": dev_label,
                "rust": rs_cold,
                "pytorch": py_cold,
            })

        vps_1vcpu_2gb = run_vps_suite()

        report = {
            "metadata": meta,
            "warm_gpu": warm_gpu,
            "warm_cpu": warm_cpu,
            "vps_1vcpu_2gb": vps_1vcpu_2gb,
            "cold_oneshot": cold_oneshot,
        }

        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(json.dumps(report, indent=2) + "\n")
        md_text = render_markdown(report)
        output_md.write_text(md_text)
        print(f"\nWrote {output_json} and {output_md}")
    finally:
        nvml.close()


def run_only_vps(output_json: Path, output_md: Path) -> None:
    if not RUST_BIN.exists():
        raise FileNotFoundError(f"Rust binary not found at {RUST_BIN}; build first")
    if not output_json.exists():
        raise FileNotFoundError(f"{output_json} does not exist; run full suite first")
    report = json.loads(output_json.read_text())
    report["vps_1vcpu_2gb"] = run_vps_suite()
    output_json.write_text(json.dumps(report, indent=2) + "\n")
    output_md.write_text(render_markdown(report))
    print(f"\nUpdated {output_json} and {output_md} with vps_1vcpu_2gb")


def run_only_vcore_scaling(output_json: Path, output_md: Path) -> None:
    if not RUST_BIN.exists():
        raise FileNotFoundError(f"Rust binary not found at {RUST_BIN}; build first")
    if not output_json.exists():
        raise FileNotFoundError(f"{output_json} does not exist; run full suite first")
    report = json.loads(output_json.read_text())
    report.setdefault("vps_1vcpu_2gb", {})["vcore_scaling"] = run_vps_vcore_scaling()
    output_json.write_text(json.dumps(report, indent=2) + "\n")
    output_md.write_text(render_markdown(report))
    print(f"\nUpdated {output_json} and {output_md} with vcore_scaling")


def resolve_model_disk_info(spec: dict[str, Any]) -> dict[str, Any]:
    from huggingface_hub import hf_hub_download

    if spec.get("local_only"):
        tok_dir = ROOT / "models/tokenizer"
        mod_dir = ROOT / "models/base"
        tok_cfg_p = tok_dir / "config.json"
        tok_wt_p = tok_dir / "model.safetensors"
        mod_cfg_p = mod_dir / "config.json"
        mod_wt_p = mod_dir / "model.safetensors"
    else:
        tok_cfg_p = Path(hf_hub_download(spec["hf_tokenizer"], "config.json"))
        tok_wt_p = Path(hf_hub_download(spec["hf_tokenizer"], "model.safetensors"))
        mod_cfg_p = Path(hf_hub_download(spec["hf_model"], "config.json"))
        mod_wt_p = Path(hf_hub_download(spec["hf_model"], "model.safetensors"))

    tok_bytes = tok_cfg_p.stat().st_size + tok_wt_p.stat().st_size
    mod_bytes = mod_cfg_p.stat().st_size + mod_wt_p.stat().st_size
    mod_cfg = json.loads(mod_cfg_p.read_text())
    tok_cfg = json.loads(tok_cfg_p.read_text())
    return {
        "model_config": mod_cfg,
        "tokenizer_config": tok_cfg,
        "tokenizer_mib": round(tok_bytes / (1024.0 * 1024.0), 1),
        "backbone_mib": round(mod_bytes / (1024.0 * 1024.0), 1),
        "total_disk_mib": round((tok_bytes + mod_bytes) / (1024.0 * 1024.0), 1),
    }


def eval_rolling_windows(
    spec: dict[str, Any],
    lookback: int,
    max_context: int,
    n_windows: int = 5,
    pred_len: int = 24,
) -> dict[str, Any]:
    """Run Rust greedy F32 forecast across non-overlapping held-out windows on regression_input.csv."""
    df_full = pd.read_csv(CSV_PATH)
    total_rows = len(df_full)

    cmd = [str(RUST_BIN), "--serve-jsonl", "--device", "cpu", "--dtype", "f32", "--max-context", str(max_context)]
    if spec.get("hf_tokenizer"):
        cmd.extend(["--hf-tokenizer", spec["hf_tokenizer"]])
    if spec.get("hf_model"):
        cmd.extend(["--hf-model", spec["hf_model"]])

    env = os.environ.copy()
    env.update(VPS_ENV_OVERRIDES)
    proc = subprocess.Popen(
        cmd, cwd=str(ROOT), env=env,
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True, bufsize=1,
    )
    assert proc.stdin is not None and proc.stdout is not None and proc.stderr is not None
    while True:
        line = proc.stderr.readline()
        if not line:
            raise RuntimeError(f"eval worker exited early: {proc.stderr.read()}")
        if "JSONL worker ready" in line:
            break

    preds_per_win: list[np.ndarray] = []
    actuals_per_win: list[np.ndarray] = []
    dir_hits = 0
    try:
        for w in range(n_windows):
            gt_end = total_rows - pred_len * (n_windows - 1 - w)
            gt_start = gt_end - pred_len
            hist_start = gt_start - lookback
            if hist_start < 0:
                raise ValueError(f"Not enough rows ({total_rows}) for lookback={lookback}")
            hist_df = df_full.iloc[hist_start:gt_start]
            gt_df = df_full.iloc[gt_start:gt_end]

            candles = [
                {
                    "timestamp": str(r["timestamps"]),
                    "open": float(r["open"]),
                    "high": float(r["high"]),
                    "low": float(r["low"]),
                    "close": float(r["close"]),
                    "volume": float(r["volume"]),
                    "amount": float(r["amount"]),
                }
                for _, r in hist_df.iterrows()
            ]
            req = {
                "id": w,
                "candles": candles,
                "future_timestamps": [str(ts) for ts in gt_df["timestamps"].tolist()],
                "pred_len": pred_len,
                "lookback": lookback,
                "max_context": max_context,
                "sample_count": 1,
                "temperature": 0.0,
            }
            proc.stdin.write(json.dumps(req) + "\n")
            proc.stdin.flush()
            resp = json.loads(proc.stdout.readline())
            if not resp.get("ok"):
                raise RuntimeError(f"eval error: {resp.get('error')}")
            pred_close = np.array([row["close"] for row in resp["forecast"]["mean"]], dtype=np.float64)
            gt_close = gt_df["close"].to_numpy(dtype=np.float64)
            last_hist_close = float(hist_df["close"].iloc[-1])

            preds_per_win.append(pred_close)
            actuals_per_win.append(gt_close)
            if (pred_close[-1] - last_hist_close) * (gt_close[-1] - last_hist_close) > 0:
                dir_hits += 1
    finally:
        proc.stdin.close()
        proc.wait(timeout=10)

    all_pred = np.concatenate(preds_per_win)
    all_act = np.concatenate(actuals_per_win)
    mae = float(np.mean(np.abs(all_pred - all_act)))
    mape_pct = float(np.mean(np.abs(all_pred - all_act) / np.maximum(np.abs(all_act), 1e-8)) * 100.0)
    return {
        "windows": n_windows,
        "lookback": lookback,
        "close_mae": round(mae, 5),
        "close_mape_pct": round(mape_pct, 3),
        "dir_hits": dir_hits,
        "dir_accuracy_pct": round(100.0 * dir_hits / n_windows, 1),
        "pred_closes": [float(x) for x in all_pred],
    }


def render_models_markdown(report: dict[str, Any]) -> str:
    meta = report["metadata"]
    models = report["models"]
    long_ctx = report["long_context_mini"]
    forecast_eval = report["forecast_eval"]

    lines: list[str] = []
    lines.append("# Kronos Model Comparison: `Kronos-base` vs `Kronos-small` vs `Kronos-mini`")
    lines.append("")
    lines.append(f"Generated: `{meta['timestamp_utc']}` | Commit: `{meta['git_commit']}`")
    lines.append("")
    lines.append(
        "Head-to-head benchmark of all three official public Kronos checkpoints (`NeoQuasar`) running through `kronos-rs` (`--features \"cuda,hf-hub\"`) "
        "and the official PyTorch reference (`scripts/Kronos_ref`), following the same MLPerf Inference / Power & cgroup v2 methodology documented in "
        "[BENCHMARKS.md](BENCHMARKS.md)."
    )
    lines.append("")

    # 1. Specs & Footprint
    lines.append("## 1. Model Specifications & Footprint (`F32`, `lb=400, pred_len=24`)")
    lines.append("")
    lines.append("| Model | Tokenizer | Params | Arch (`L / D / H`) | `max_context` | Disk (Tok+Model) | GPU VRAM Δ (`s=1`) | VPS 1-vCPU Steady RSS (`s=1`) | VPS 1-vCPU Cgroup Peak (`s=1`) |")
    lines.append("| :--- | :--- | :---: | :---: | :---: | ---: | ---: | ---: | ---: |")
    for m in models:
        cfg = m["disk"]["model_config"]
        arch = f"{cfg['n_layers']}L / {cfg['d_model']}d / {cfg['n_heads']}H"
        gpu_vram = m["gpu_s1"]["rust"]["vram_delta_peak_mib"]
        vps_rss = m["vps_1vcpu_s1"]["rust"]["ram_median_mib"]
        vps_cg = m["vps_1vcpu_s1"]["rust"]["cgroup_peak_mib"]
        lines.append(
            f"| **{m['name']}** | `{m['tokenizer_label']}` | {m['params']} | {arch} | `{m['max_context']}` | "
            f"{m['disk']['total_disk_mib']:.1f} MiB | {gpu_vram:.1f} MiB | {vps_rss:.1f} MiB | **{vps_cg:.1f} MiB** |"
        )
    lines.append("")

    # 2. GPU Performance & Energy
    lines.append("## 2. GPU Performance, Energy & Parity (RTX 4060 Laptop GPU, `F32`, `lb=400, p=24`)")
    lines.append("")
    lines.append("| Model | Scenario | Rust p50 (ms) | PyTorch p50 (ms) | Rust Tok/s | PyTorch Tok/s | Speedup | Rust / Py VRAM Δ | Rust / Py Energy (J) | Rust Tok/J | Parity (`max_rel_diff`) |")
    lines.append("| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :---: | :---: | ---: | ---: |")
    for m in models:
        for scen_label, key, is_greedy in (("Greedy (`s=1`)", "gpu_s1", True), ("Stoch (`s=5`)", "gpu_s5", False)):
            r = m[key]["rust"]
            p = m[key]["pytorch"]
            sp = p["p50_ms"] / r["p50_ms"]
            par = f"`{r['max_rel_diff']:.2e}`" if is_greedy else "stochastic"
            lines.append(
                f"| **{m['name']}** | {scen_label} | **{r['p50_ms']:.2f}** | {p['p50_ms']:.2f} | "
                f"**{r['tok_per_s']:.1f}** | {p['tok_per_s']:.1f} | **{sp:.2f}x** | "
                f"{r['vram_delta_peak_mib']:.0f} / {p['vram_delta_peak_mib']:.0f} MiB | "
                f"**{r['energy_j_per_inf']:.2f}** / {p['energy_j_per_inf']:.2f} J | {r['tok_per_joule']:.1f} | {par} |"
            )
    lines.append("")

    # 3. VPS CPU Performance
    lines.append("## 3. Low-Resource VPS Performance (`F32`, `lb=400, p=24`)")
    lines.append("")
    lines.append("### 3.1 1 vCPU / 1536 MiB / 0 Swap (`taskset -c 0`, `RAYON_NUM_THREADS=1`)")
    lines.append("")
    lines.append("| Model | Scenario | Rust p50 (ms) | PyTorch p50 (ms) | Rust Tok/s | Speedup | Rust Steady / Peak RSS | Rust Cgroup Peak | RAM Drift | Parity |")
    lines.append("| :--- | :--- | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: |")
    for m in models:
        for scen_label, key, is_greedy in (("Greedy (`s=1`)", "vps_1vcpu_s1", True), ("Stoch (`s=5`)", "vps_1vcpu_s5", False)):
            r = m[key]["rust"]
            p = m[key]["pytorch"]
            sp = p["p50_ms"] / r["p50_ms"]
            par = f"`{r['max_rel_diff']:.2e}`" if is_greedy else "stochastic"
            lines.append(
                f"| **{m['name']}** | {scen_label} | **{r['p50_ms']:.1f}** | {p['p50_ms']:.1f} | "
                f"**{r['tok_per_s']:.1f}** | **{sp:.2f}x** | "
                f"{r['ram_median_mib']:.0f} / {r['ram_peak_mib']:.0f} MiB | **{r['cgroup_peak_mib']:.1f} MiB** | "
                f"{r.get('ram_drift_mib', 0):+.2f} MiB | {par} |"
            )
    lines.append("")
    lines.append("### 3.2 2 vCores — OVH Essential Sweet Spot (`taskset -c 0,2`, `RAYON_NUM_THREADS=2`, `kronos-rs`)")
    lines.append("")
    lines.append("| Model | `s=1` p50 (ms) | `s=1` Tok/s | `s=5` p50 (ms) | `s=5` Tok/s | Steady / Peak RSS (`s=5`) |")
    lines.append("| :--- | ---: | ---: | ---: | ---: | :---: |")
    for m in models:
        s1 = m["vps_2vcore_s1"]
        s5 = m["vps_2vcore_s5"]
        lines.append(
            f"| **{m['name']}** | **{s1['p50_ms']:.1f}** | {s1['tok_per_s']:.1f} | "
            f"**{s5['p50_ms']:.1f}** | {s5['tok_per_s']:.1f} | {s5['ram_median_mib']:.0f} / {s5['ram_peak_mib']:.0f} MiB |"
        )
    lines.append("")

    # 4. Long-Context Showcase (Kronos-mini)
    lines.append("## 4. Long-Context Showcase (`Kronos-mini`, `lb=1024, max_context=2048, pred_len=24, s=1, F32`)")
    lines.append("")
    lines.append("| Device | Rust p50 (ms) | PyTorch p50 (ms) | Rust Tok/s | Speedup | Rust Memory Footprint | Parity (`max_rel_diff`) |")
    lines.append("| :--- | ---: | ---: | ---: | ---: | :--- | ---: |")
    lc_gpu_r = long_ctx["gpu"]["rust"]
    lc_gpu_p = long_ctx["gpu"]["pytorch"]
    lines.append(
        f"| GPU (CUDA) | **{lc_gpu_r['p50_ms']:.2f}** | {lc_gpu_p['p50_ms']:.2f} | **{lc_gpu_r['tok_per_s']:.1f}** | "
        f"**{lc_gpu_p['p50_ms'] / lc_gpu_r['p50_ms']:.2f}x** | VRAM Δ `{lc_gpu_r['vram_delta_peak_mib']:.1f} MiB` | `{lc_gpu_r['max_rel_diff']:.2e}` |"
    )
    lc_cpu_r = long_ctx["vps_1vcpu"]["rust"]
    lc_cpu_p = long_ctx["vps_1vcpu"]["pytorch"]
    lines.append(
        f"| VPS 1 vCPU (`1536M`, 0 swap) | **{lc_cpu_r['p50_ms']:.1f}** | {lc_cpu_p['p50_ms']:.1f} | **{lc_cpu_r['tok_per_s']:.1f}** | "
        f"**{lc_cpu_p['p50_ms'] / lc_cpu_r['p50_ms']:.2f}x** | Cgroup Peak `{lc_cpu_r['cgroup_peak_mib']:.1f} MiB` / Steady `{lc_cpu_r['ram_median_mib']:.1f} MiB` | `{lc_cpu_r['max_rel_diff']:.2e}` |"
    )
    lines.append("")

    # 5. Illustrative Forecast Comparison
    lines.append("## 5. Illustrative Held-Out Forecast Comparison (`regression_input.csv`, 5 × 24-candle windows)")
    lines.append("")
    lines.append(
        "> **Methodological caveat**: Single-instrument sample (5 non-overlapping 24-candle windows on `regression_input.csv` in greedy `F32`). "
        "Shown to illustrate prediction divergence across checkpoints, **not** as a general multi-asset accuracy benchmark."
    )
    lines.append("")
    lines.append("| Model Variant | Lookback | Close MAE | Close MAPE | 24-Step Direction Hits | Mean Rel Diff vs `Kronos-base` |")
    lines.append("| :--- | :---: | ---: | ---: | :---: | ---: |")
    for ev in forecast_eval:
        lines.append(
            f"| **{ev['label']}** | `{ev['lookback']}` | {ev['close_mae']:.5f} | {ev['close_mape_pct']:.3f}% | "
            f"{ev['dir_hits']} / {ev['windows']} ({ev['dir_accuracy_pct']:.0f}%) | {ev['diff_vs_base']} |"
        )
    lines.append("")

    # 6. Trade-offs & Selection Guide
    lines.append("## 6. Trade-Offs & Model Selection Guide")
    lines.append("")
    lines.append("| Checkpoint | Key Strengths | Trade-Offs | Best Use Case |")
    lines.append("| :--- | :--- | :--- | :--- |")
    lines.append(
        "| **`Kronos-base`** (102.3M) | Highest model capacity (`12L / 832d`); strongest default signal quality | Heaviest RAM (`601–782 MiB` cgroup peak) & slowest on 1-vCPU (`1.52–2.31 s` local, `~2–4.5 s` cloud) | Primary trading engine on **OVH Essential (2 vCores / 4 GB)** or **GPU**, 1–15 assets on 5m–1h bars |"
    )
    lines.append(
        "| **`Kronos-small`** (24.7M) | **`~3.0–3.4×` faster** on 1 vCPU than `base` (`441–779 ms`) with **`~2.1–2.3×` smaller** cgroup RAM (`258–365 MiB`); same `512` context & `Tokenizer-base` | Lower capacity than `base` on nuanced regimes | **Best CPU speed/capacity balance** on **OVH Value (1 vCore / 2 GB)** or multi-ticker 1m scanning |"
    )
    lines.append(
        "| **`Kronos-mini`** (4.1M) | Sub-second even on 1 vCPU (`142–364 ms`), tiny footprint (`157–236 MiB`), and **`max_context=2048`** (`4×` longer lookback) | Smallest parameter count; uses `Tokenizer-2k` (`group_size=5`) | Ultra-high-frequency multi-asset screening, sub-1s 1-vCPU bots, or **long-horizon (`1024–2048` bars)** regime context |"
    )
    lines.append("")

    # 7. Reproducibility
    lines.append("## 7. Reproducibility")
    lines.append("")
    lines.append("Requires a Python 3.10+ virtual environment with PyTorch (CUDA build for GPU runs) and the upstream Kronos reference (`torch`, `numpy`, `pandas`, `einops`, `huggingface_hub`, `safetensors`, `tqdm`):")
    lines.append("")
    lines.append("```bash")
    lines.append("# 1. Build kronos-rs with CUDA + Hugging Face Hub download support")
    lines.append("cargo build --release --features \"cuda,hf-hub\"")
    lines.append("")
    lines.append("# 2. Clone the official Kronos reference & create a Python venv")
    lines.append("git clone https://github.com/shiyu-coder/Kronos scripts/Kronos_ref")
    lines.append("python3 -m venv .venv && source .venv/bin/activate")
    lines.append("pip install torch numpy pandas einops huggingface_hub safetensors tqdm")
    lines.append("")
    lines.append("# 3. Run the multi-model comparison suite")
    lines.append("python scripts/benchmark_compare.py \\")
    lines.append("  --compare-models \\")
    lines.append("  --models-json benchmarks/models_comparison.json \\")
    lines.append("  --models-md BENCHMARKS_MODELS.md")
    lines.append("```")
    lines.append("")
    return "\n".join(lines)


def run_models_comparison(output_json: Path, output_md: Path) -> None:
    if not RUST_BIN.exists():
        raise FileNotFoundError(f"Rust binary not found at {RUST_BIN}; build with --features 'cuda,hf-hub' first")

    specs = [
        {
            "id": "base",
            "name": "Kronos-base",
            "params": "102.3M",
            "max_context": 512,
            "tokenizer_label": "Kronos-Tokenizer-base",
            "tokenizer_ref": str(ROOT / "models/tokenizer"),
            "model_ref": str(ROOT / "models/base"),
            "hf_tokenizer": None,
            "hf_model": None,
            "local_only": True,
        },
        {
            "id": "small",
            "name": "Kronos-small",
            "params": "24.7M",
            "max_context": 512,
            "tokenizer_label": "Kronos-Tokenizer-base",
            "tokenizer_ref": "NeoQuasar/Kronos-Tokenizer-base",
            "model_ref": "NeoQuasar/Kronos-small",
            "hf_tokenizer": "NeoQuasar/Kronos-Tokenizer-base",
            "hf_model": "NeoQuasar/Kronos-small",
            "local_only": False,
        },
        {
            "id": "mini",
            "name": "Kronos-mini",
            "params": "4.1M",
            "max_context": 2048,
            "tokenizer_label": "Kronos-Tokenizer-2k",
            "tokenizer_ref": "NeoQuasar/Kronos-Tokenizer-2k",
            "model_ref": "NeoQuasar/Kronos-mini",
            "hf_tokenizer": "NeoQuasar/Kronos-Tokenizer-2k",
            "hf_model": "NeoQuasar/Kronos-mini",
            "local_only": False,
        },
    ]

    nvml = NvmlClient(0)
    try:
        meta = collect_metadata()
        model_results: list[dict[str, Any]] = []

        for spec in specs:
            print(f"\n=== Benchmarking {spec['name']} ===", flush=True)
            disk = resolve_model_disk_info(spec)

            def bench_pair(device: str, sample_count: int, greedy: bool, vps_mem: str | None, cpuset: str | None, threads: int | None, lookback: int = 400, max_ctx: int = 512, run_py: bool = True):
                py_stats = None
                py_greedy = None
                if run_py:
                    py_cfg = {
                        "device": "cuda:0" if device == "cuda" else "cpu",
                        "dtype": "f32",
                        "lookback": lookback,
                        "pred_len": 24,
                        "sample_count": sample_count,
                        "batch_size": 1,
                        "greedy": greedy,
                        "top_p": 1.0 if greedy else 0.9,
                        "warmup": 2 if device == "cuda" else 1,
                        "min_runs": (8 if greedy else 6) if device == "cuda" else (3 if greedy else 2),
                        "min_duration_s": 3.0 if device == "cuda" else 0.0,
                        "seed": 42,
                        "single_thread": vps_mem is not None,
                        "tokenizer_ref": spec["tokenizer_ref"],
                        "model_ref": spec["model_ref"],
                        "max_context": max_ctx,
                    }
                    py_stats, py_greedy = run_pytorch_scenario(py_cfg, nvml if device == "cuda" else None, vps_mem_limit=vps_mem)

                rs_payload = {
                    "input_path": str(CSV_PATH),
                    "lookback": lookback,
                    "pred_len": 24,
                    "max_context": max_ctx,
                    "sample_count": sample_count,
                    "temperature": 0.0 if greedy else 1.0,
                    "top_p": 1.0 if greedy else 0.9,
                    "seed": 42,
                }
                rs_stats, rs_greedy = run_rust_warm_scenario(
                    device, "f32", rs_payload,
                    warmup=2 if device == "cuda" else 1,
                    min_runs=(8 if greedy else 6) if device == "cuda" else (5 if vps_mem else 4),
                    min_duration_s=3.0,
                    greedy=greedy,
                    nvml=nvml if device == "cuda" else None,
                    vps_mem_limit=vps_mem,
                    cpuset=cpuset,
                    thread_count=threads,
                    hf_tokenizer=spec["hf_tokenizer"],
                    hf_model=spec["hf_model"],
                    max_context=max_ctx,
                )
                if greedy and py_greedy is not None and rs_greedy is not None:
                    rs_stats["max_rel_diff"] = max_rel_diff(py_greedy, rs_greedy)
                return {"rust": rs_stats, "pytorch": py_stats}

            print(f"  [GPU s=1] {spec['name']} ...", flush=True)
            gpu_s1 = bench_pair("cuda", 1, True, None, None, None)
            print(f"  [GPU s=5] {spec['name']} ...", flush=True)
            gpu_s5 = bench_pair("cuda", 5, False, None, None, None)
            print(f"  [VPS 1vCPU s=1] {spec['name']} ...", flush=True)
            vps_1_s1 = bench_pair("cpu", 1, True, "1536M", None, None)
            print(f"  [VPS 1vCPU s=5] {spec['name']} ...", flush=True)
            vps_1_s5 = bench_pair("cpu", 5, False, "1536M", None, None)
            print(f"  [VPS 2vCore s=1/s=5] {spec['name']} ...", flush=True)
            vps_2_s1 = bench_pair("cpu", 1, True, None, "0,2", 2, run_py=False)["rust"]
            vps_2_s5 = bench_pair("cpu", 5, False, None, "0,2", 2, run_py=False)["rust"]

            model_results.append({
                "id": spec["id"],
                "name": spec["name"],
                "params": spec["params"],
                "max_context": spec["max_context"],
                "tokenizer_label": spec["tokenizer_label"],
                "disk": disk,
                "gpu_s1": gpu_s1,
                "gpu_s5": gpu_s5,
                "vps_1vcpu_s1": vps_1_s1,
                "vps_1vcpu_s5": vps_1_s5,
                "vps_2vcore_s1": vps_2_s1,
                "vps_2vcore_s5": vps_2_s5,
            })

        # Long-context showcase for Kronos-mini (lb=1024, max_context=2048)
        mini_spec = specs[2]
        print("\n=== Long-Context Showcase (Kronos-mini, lb=1024, max_context=2048) ===", flush=True)
        def bench_mini_long(device: str, vps_mem: str | None):
            py_cfg = {
                "device": "cuda:0" if device == "cuda" else "cpu",
                "dtype": "f32", "lookback": 1024, "pred_len": 24,
                "sample_count": 1, "batch_size": 1, "greedy": True, "top_p": 1.0,
                "warmup": 2 if device == "cuda" else 1,
                "min_runs": 6 if device == "cuda" else 3,
                "min_duration_s": 3.0 if device == "cuda" else 0.0,
                "seed": 42, "single_thread": vps_mem is not None,
                "tokenizer_ref": mini_spec["tokenizer_ref"],
                "model_ref": mini_spec["model_ref"],
                "max_context": 2048,
            }
            py_stats, py_greedy = run_pytorch_scenario(py_cfg, nvml if device == "cuda" else None, vps_mem_limit=vps_mem)
            rs_payload = {
                "input_path": str(CSV_PATH), "lookback": 1024, "pred_len": 24,
                "max_context": 2048, "sample_count": 1, "temperature": 0.0,
            }
            rs_stats, rs_greedy = run_rust_warm_scenario(
                device, "f32", rs_payload,
                warmup=2 if device == "cuda" else 1,
                min_runs=6 if device == "cuda" else 4,
                min_duration_s=3.0, greedy=True,
                nvml=nvml if device == "cuda" else None,
                vps_mem_limit=vps_mem,
                hf_tokenizer=mini_spec["hf_tokenizer"],
                hf_model=mini_spec["hf_model"],
                max_context=2048,
            )
            rs_stats["max_rel_diff"] = max_rel_diff(py_greedy, rs_greedy)
            return {"rust": rs_stats, "pytorch": py_stats}

        long_ctx = {
            "gpu": bench_mini_long("cuda", None),
            "vps_1vcpu": bench_mini_long("cpu", "1536M"),
        }

        # Illustrative 5-window held-out forecast comparison
        print("\n=== Evaluating 5 held-out windows ===", flush=True)
        eval_configs = [
            (specs[0], "Kronos-base", 400, 512),
            (specs[1], "Kronos-small", 400, 512),
            (specs[2], "Kronos-mini", 400, 2048),
            (specs[2], "Kronos-mini (long ctx)", 1024, 2048),
        ]
        forecast_eval: list[dict[str, Any]] = []
        base_closes = None
        for sp, label, lb, mc in eval_configs:
            ev = eval_rolling_windows(sp, lookback=lb, max_context=mc)
            closes = np.array(ev.pop("pred_closes"), dtype=np.float64)
            if base_closes is None:
                base_closes = closes
                ev["diff_vs_base"] = "ref"
            else:
                rel = np.mean(np.abs(closes - base_closes) / np.maximum(np.abs(base_closes), 1e-8)) * 100.0
                ev["diff_vs_base"] = f"{rel:.3f}%"
            ev["label"] = label
            forecast_eval.append(ev)

        report = {
            "metadata": meta,
            "models": model_results,
            "long_context_mini": long_ctx,
            "forecast_eval": forecast_eval,
        }
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(json.dumps(report, indent=2) + "\n")
        output_md.write_text(render_models_markdown(report))
        print(f"\nWrote {output_json} and {output_md}")
    finally:
        nvml.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="kronos-rs vs PyTorch benchmark suite")
    parser.add_argument("--output-json", type=Path, default=ROOT / "benchmarks/results.json")
    parser.add_argument("--output-md", type=Path, default=ROOT / "BENCHMARKS.md")
    parser.add_argument("--only-vps", action="store_true", help="Run only 1-vCPU/2GB VPS suite and merge into existing results JSON")
    parser.add_argument("--only-vcore-scaling", action="store_true", help="Run only 1/2/4/8 vCore scaling and merge into existing results JSON")
    parser.add_argument("--compare-models", action="store_true", help="Run multi-model benchmark (Kronos-base vs small vs mini)")
    parser.add_argument("--models-json", type=Path, default=ROOT / "benchmarks/models_comparison.json")
    parser.add_argument("--models-md", type=Path, default=ROOT / "BENCHMARKS_MODELS.md")
    parser.add_argument("--worker-config", type=str, default=None, help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.worker_config is not None:
        run_pytorch_worker(json.loads(args.worker_config))
    elif args.compare_models:
        run_models_comparison(args.models_json, args.models_md)
    elif args.only_vps:
        run_only_vps(args.output_json, args.output_md)
    elif args.only_vcore_scaling:
        run_only_vcore_scaling(args.output_json, args.output_md)
    else:
        run_suite(args.output_json, args.output_md)


if __name__ == "__main__":
    main()
