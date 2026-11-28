import json
import os
import re
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent
CSV_PATH = ROOT / "scripts/Kronos_ref/tests/data/regression_input.csv"
RUST_BIN = ROOT / "target/release/kronos-rs"
COLS = ["open", "high", "low", "close", "volume", "amount"]

sys.path.insert(0, str((ROOT / "scripts/Kronos_ref").resolve()))
from model import Kronos, KronosPredictor, KronosTokenizer  # noqa: E402


def bench_warm(fn, warmup=1, runs=3):
    for _ in range(warmup):
        out = fn()
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        out = fn()
        times.append((time.perf_counter() - t0) * 1000.0)
    return statistics.median(times), out


def run_rust_oneshot(args):
    t0 = time.perf_counter()
    proc = subprocess.run(
        [str(RUST_BIN), *args],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    wall_ms = (time.perf_counter() - t0) * 1000.0
    infer_ms = None
    m = re.search(r"in ([0-9.]+)(ms|s)\b", proc.stderr)
    if m:
        val = float(m.group(1))
        infer_ms = val if m.group(2) == "ms" else val * 1000.0
    return wall_ms, infer_ms, proc.stdout


class RustWorker:
    def __init__(self, device="cuda", dtype="f32"):
        self.proc = subprocess.Popen(
            [str(RUST_BIN), "--serve-jsonl", "--device", device, "--dtype", dtype],
            cwd=str(ROOT),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        # Wait until worker prints ready on stderr
        while True:
            line = self.proc.stderr.readline()
            if not line:
                raise RuntimeError("Rust worker exited unexpectedly")
            if "JSONL worker ready" in line:
                break

    def query(self, payload):
        t0 = time.perf_counter()
        self.proc.stdin.write(json.dumps(payload) + "\n")
        self.proc.stdin.flush()
        resp_line = self.proc.stdout.readline()
        wall_ms = (time.perf_counter() - t0) * 1000.0
        resp = json.loads(resp_line)
        if not resp.get("ok"):
            raise RuntimeError(f"Rust worker error: {resp.get('error')}")
        return wall_ms, resp["elapsed_ms"], resp["forecast"]

    def close(self):
        if self.proc.poll() is None:
            self.proc.stdin.close()
            self.proc.wait(timeout=5)


def max_rel_diff_df_vs_json(py_df, rs_forecast):
    rs_mean = rs_forecast["mean"]
    max_rel = 0.0
    for col in COLS:
        py_v = py_df[col].to_numpy(dtype=np.float64)
        rs_v = np.array([row[col] for row in rs_mean], dtype=np.float64)
        rel = np.abs(py_v - rs_v) / np.maximum(np.abs(py_v), 1e-8)
        max_rel = max(max_rel, float(rel.max()))
    return max_rel


def measure_peak_rss_mib(cmd, cwd):
    t0 = time.perf_counter()
    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    _, status, rusage = os.wait4(proc.pid, 0)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    if os.WIFEXITED(status) and os.WEXITSTATUS(status) != 0:
        raise RuntimeError(f"Command failed: {cmd}")
    return rusage.ru_maxrss / 1024.0, elapsed_ms


def main():
    df_full = pd.read_csv(CSV_PATH)
    df400 = df_full.tail(400).reset_index(drop=True)
    x_ts400 = pd.to_datetime(df400["timestamps"])
    step400 = x_ts400.iloc[-1] - x_ts400.iloc[-2]
    y_ts400_24 = pd.Series([x_ts400.iloc[-1] + step400 * i for i in range(1, 25)])

    df512 = df_full.tail(512).reset_index(drop=True)
    x_ts512 = pd.to_datetime(df512["timestamps"])
    step512 = x_ts512.iloc[-1] - x_ts512.iloc[-2]
    y_ts512_24 = pd.Series([x_ts512.iloc[-1] + step512 * i for i in range(1, 25)])

    print("=== 1. Model Load Time (PyTorch CUDA F32) ===")
    t0 = time.perf_counter()
    tok_f32 = KronosTokenizer.from_pretrained(str(ROOT / "models/tokenizer")).eval().float()
    base_f32 = Kronos.from_pretrained(str(ROOT / "models/base")).eval().float()
    pred_cuda_f32 = KronosPredictor(base_f32, tok_f32, device="cuda:0", max_context=512, clip=5)
    torch.cuda.synchronize()
    py_load_ms = (time.perf_counter() - t0) * 1000.0
    print(f"PyTorch CUDA F32 load: {py_load_ms:.1f} ms")

    results = []
    rs_cuda_f32 = RustWorker("cuda", "f32")

    try:
        # Scenario 2: CUDA F32 Greedy (lb=400, p=24, s=1)
        def py_greedy_400():
            out = pred_cuda_f32.predict(
                df400[COLS], x_ts400, y_ts400_24, pred_len=24, T=1.0, top_k=1, top_p=1.0, sample_count=1, verbose=False
            )
            torch.cuda.synchronize()
            return out

        py_ms, py_out_400 = bench_warm(py_greedy_400, warmup=1, runs=3)
        rs_warm_ms, rs_out_400 = bench_warm(
            lambda: rs_cuda_f32.query({
                "input_path": str(CSV_PATH),
                "lookback": 400,
                "pred_len": 24,
                "sample_count": 1,
                "temperature": 0.0,
            })[1:],
            warmup=1,
            runs=3,
        )
        rs_oneshot_wall, rs_oneshot_inf, _ = run_rust_oneshot([
            "--input", str(CSV_PATH), "--lookback", "400", "--pred-len", "24",
            "--sample-count", "1", "--temperature", "0", "--device", "cuda", "--dtype", "f32",
        ])
        rel_400 = max_rel_diff_df_vs_json(py_out_400, rs_out_400[1])
        results.append(("CUDA F32 greedy (lb=400, p=24, s=1)", py_ms, rs_warm_ms, rs_oneshot_wall, f"{rel_400:.2e}"))

        # Scenario 3: CUDA F32 Stochastic (lb=400, p=24, s=5)
        def py_stoch_400():
            out = pred_cuda_f32.predict(
                df400[COLS], x_ts400, y_ts400_24, pred_len=24, T=1.0, top_k=0, top_p=0.9, sample_count=5, verbose=False
            )
            torch.cuda.synchronize()
            return out

        py_ms, _ = bench_warm(py_stoch_400, warmup=1, runs=3)
        rs_warm_ms, _ = bench_warm(
            lambda: rs_cuda_f32.query({
                "input_path": str(CSV_PATH),
                "lookback": 400,
                "pred_len": 24,
                "sample_count": 5,
                "temperature": 1.0,
                "top_p": 0.9,
                "seed": 42,
            })[1],
            warmup=1,
            runs=3,
        )
        rs_oneshot_wall, _, _ = run_rust_oneshot([
            "--input", str(CSV_PATH), "--lookback", "400", "--pred-len", "24",
            "--sample-count", "5", "--temperature", "1.0", "--top-p", "0.9", "--seed", "42",
            "--device", "cuda", "--dtype", "f32",
        ])
        results.append(("CUDA F32 stoch (lb=400, p=24, s=5)", py_ms, rs_warm_ms, rs_oneshot_wall, "stochastic"))

        # Scenario 4: CUDA F32 Sliding window (lb=512, p=24, s=1, greedy)
        def py_sw_512():
            out = pred_cuda_f32.predict(
                df512[COLS], x_ts512, y_ts512_24, pred_len=24, T=1.0, top_k=1, top_p=1.0, sample_count=1, verbose=False
            )
            torch.cuda.synchronize()
            return out

        py_ms, py_out_512 = bench_warm(py_sw_512, warmup=1, runs=3)
        rs_roll_ms, rs_roll_out = bench_warm(
            lambda: rs_cuda_f32.query({
                "input_path": str(CSV_PATH),
                "lookback": 512,
                "pred_len": 24,
                "sample_count": 1,
                "temperature": 0.0,
                "exact_sliding_window": False,
            })[1:],
            warmup=1,
            runs=3,
        )
        rs_exact_ms, rs_exact_out = bench_warm(
            lambda: rs_cuda_f32.query({
                "input_path": str(CSV_PATH),
                "lookback": 512,
                "pred_len": 24,
                "sample_count": 1,
                "temperature": 0.0,
                "exact_sliding_window": True,
            })[1:],
            warmup=1,
            runs=3,
        )
        rel_roll = max_rel_diff_df_vs_json(py_out_512, rs_roll_out[1])
        rel_exact = max_rel_diff_df_vs_json(py_out_512, rs_exact_out[1])
        results.append(("CUDA F32 sliding rolling (lb=512, p=24)", py_ms, rs_roll_ms, float("nan"), f"{rel_roll:.2e}"))
        results.append(("CUDA F32 sliding exact (lb=512, p=24)", py_ms, rs_exact_ms, float("nan"), f"{rel_exact:.2e}"))

        # Scenario 5: CUDA F32 Multi-series batch (4 x 5 samples, lb=400, p=24)
        def py_batch4():
            out = pred_cuda_f32.predict_batch(
                [df400[COLS]] * 4, [x_ts400] * 4, [y_ts400_24] * 4,
                pred_len=24, T=1.0, top_k=0, top_p=0.9, sample_count=5, verbose=False,
            )
            torch.cuda.synchronize()
            return out

        py_ms, _ = bench_warm(py_batch4, warmup=1, runs=3)
        with tempfile.TemporaryDirectory() as tmp_in, tempfile.TemporaryDirectory() as tmp_out:
            for k in range(4):
                (Path(tmp_in) / f"s{k}.csv").write_text(CSV_PATH.read_text())
            rs_batch_wall, rs_batch_inf, _ = run_rust_oneshot([
                "--batch-dir", tmp_in, "--output-dir", tmp_out, "--batch-size", "4",
                "--lookback", "400", "--pred-len", "24", "--sample-count", "5",
                "--temperature", "1.0", "--top-p", "0.9", "--seed", "42",
                "--device", "cuda", "--dtype", "f32",
            ])
        results.append(("CUDA F32 batch 4x5 (lb=400, p=24)", py_ms, rs_batch_inf, rs_batch_wall, "batch"))
    finally:
        rs_cuda_f32.close()

    py_cuda_vram_mib = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)

    # Scenario 6: CUDA BF16 Stochastic (lb=400, p=24, s=5)
    base_bf16 = Kronos.from_pretrained(str(ROOT / "models/base")).eval().to(torch.bfloat16)
    pred_cuda_bf16 = KronosPredictor(base_bf16, tok_f32, device="cuda:0", max_context=512, clip=5)
    rs_cuda_bf16 = RustWorker("cuda", "bf16")
    try:
        def py_bf16_stoch():
            out = pred_cuda_bf16.predict(
                df400[COLS], x_ts400, y_ts400_24, pred_len=24, T=1.0, top_k=0, top_p=0.9, sample_count=5, verbose=False
            )
            torch.cuda.synchronize()
            return out

        py_ms, _ = bench_warm(py_bf16_stoch, warmup=1, runs=3)
        rs_warm_ms, _ = bench_warm(
            lambda: rs_cuda_bf16.query({
                "input_path": str(CSV_PATH),
                "lookback": 400,
                "pred_len": 24,
                "sample_count": 5,
                "temperature": 1.0,
                "top_p": 0.9,
                "seed": 42,
            })[1],
            warmup=1,
            runs=3,
        )
        rs_oneshot_wall, _, _ = run_rust_oneshot([
            "--input", str(CSV_PATH), "--lookback", "400", "--pred-len", "24",
            "--sample-count", "5", "--temperature", "1.0", "--top-p", "0.9", "--seed", "42",
            "--device", "cuda", "--dtype", "bf16",
        ])
        results.append(("CUDA BF16 stoch (lb=400, p=24, s=5)", py_ms, rs_warm_ms, rs_oneshot_wall, "stochastic"))
    finally:
        rs_cuda_bf16.close()

    # Free GPU memory before CPU + Peak RSS subprocess tests
    del pred_cuda_f32, pred_cuda_bf16, base_f32, base_bf16, tok_f32
    torch.cuda.empty_cache()

    # Scenario 7: CPU F32 Greedy (lb=400, p=24, s=1)
    tok_cpu = KronosTokenizer.from_pretrained(str(ROOT / "models/tokenizer")).eval().float()
    base_cpu = Kronos.from_pretrained(str(ROOT / "models/base")).eval().float()
    pred_cpu = KronosPredictor(base_cpu, tok_cpu, device="cpu", max_context=512, clip=5)
    rs_cpu = RustWorker("cpu", "f32")
    try:
        py_cpu_ms, py_cpu_out = bench_warm(
            lambda: pred_cpu.predict(
                df400[COLS], x_ts400, y_ts400_24, pred_len=24, T=1.0, top_k=1, top_p=1.0, sample_count=1, verbose=False
            ),
            warmup=1,
            runs=2,
        )
        rs_cpu_warm, rs_cpu_out = bench_warm(
            lambda: rs_cpu.query({
                "input_path": str(CSV_PATH),
                "lookback": 400,
                "pred_len": 24,
                "sample_count": 1,
                "temperature": 0.0,
            })[1:],
            warmup=1,
            runs=2,
        )
        rs_cpu_wall, _, _ = run_rust_oneshot([
            "--input", str(CSV_PATH), "--lookback", "400", "--pred-len", "24",
            "--sample-count", "1", "--temperature", "0", "--device", "cpu", "--dtype", "f32",
        ])
        rel_cpu = max_rel_diff_df_vs_json(py_cpu_out, rs_cpu_out[1])
        results.append(("CPU F32 greedy (lb=400, p=24, s=1)", py_cpu_ms, rs_cpu_warm, rs_cpu_wall, f"{rel_cpu:.2e}"))
    finally:
        rs_cpu.close()

    # Scenario 8: Peak RSS subprocess comparison (fresh process, CUDA F32)
    py_one_shot_code = (
        "import sys, pandas as pd, torch; "
        f"sys.path.insert(0, {str((ROOT / 'scripts/Kronos_ref').resolve())!r}); "
        "from model import Kronos, KronosPredictor, KronosTokenizer; "
        f"df = pd.read_csv({str(CSV_PATH)!r}).tail(400).reset_index(drop=True); "
        "x_ts = pd.to_datetime(df['timestamps']); step = x_ts.iloc[-1] - x_ts.iloc[-2]; "
        "y_ts = pd.Series([x_ts.iloc[-1] + step * i for i in range(1, 25)]); "
        "tok = KronosTokenizer.from_pretrained('models/tokenizer').eval().float(); "
        "m = Kronos.from_pretrained('models/base').eval().float(); "
        "p = KronosPredictor(m, tok, device='cuda:0', max_context=512, clip=5); "
        "p.predict(df[['open','high','low','close','volume','amount']], x_ts, y_ts, pred_len=24, T=1.0, top_k=1, top_p=1.0, sample_count=1, verbose=False); "
        "torch.cuda.synchronize()"
    )
    py_rss_mib, py_total_ms = measure_peak_rss_mib([sys.executable, "-c", py_one_shot_code], ROOT)
    rs_rss_mib, rs_total_ms = measure_peak_rss_mib(
        [
            str(RUST_BIN), "--input", str(CSV_PATH), "--lookback", "400", "--pred-len", "24",
            "--sample-count", "1", "--temperature", "0", "--device", "cuda", "--dtype", "f32",
        ],
        ROOT,
    )

    print("\n=== Comparative Benchmark Summary ===")
    print(f"{'Scenario':42s} | {'PyTorch(ms)':>11s} | {'Rust Warm(ms)':>13s} | {'Rust 1Shot(ms)':>14s} | {'Speedup':>8s} | {'Parity':>10s}")
    print("-" * 112)
    for name, py_t, rs_w, rs_1, parity in results:
        speedup = py_t / rs_w
        rs_1_str = f"{rs_1:14.1f}" if not np.isnan(rs_1) else f"{'n/a':>14s}"
        print(f"{name:42s} | {py_t:11.1f} | {rs_w:13.1f} | {rs_1_str} | {speedup:7.2f}x | {parity:>10s}")

    print("\n=== Footprint & Cold Start (CUDA F32 one-shot) ===")
    print(f"PyTorch CUDA Peak VRAM allocated: {py_cuda_vram_mib:.1f} MiB")
    print(f"PyTorch one-shot total: {py_total_ms:.1f} ms | Peak RSS: {py_rss_mib:.1f} MiB")
    print(f"Rust    one-shot total: {rs_total_ms:.1f} ms | Peak RSS: {rs_rss_mib:.1f} MiB")


if __name__ == "__main__":
    main()
