import io
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path("scripts/Kronos_ref").resolve()))
from model import Kronos, KronosPredictor, KronosTokenizer

CSV_PATH = "scripts/Kronos_ref/tests/data/regression_input.csv"
LOOKBACK = 400
PRED_LEN = 24
COLS = ["open", "high", "low", "close", "volume", "amount"]

df_full = pd.read_csv(CSV_PATH)
df = df_full.tail(LOOKBACK).reset_index(drop=True)

x_ts = pd.to_datetime(df["timestamps"])
step = x_ts.iloc[-1] - x_ts.iloc[-2]
y_ts = pd.Series([x_ts.iloc[-1] + step * i for i in range(1, PRED_LEN + 1)])

device = "cuda:0" if torch.cuda.is_available() else "cpu"
tokenizer = KronosTokenizer.from_pretrained("models/tokenizer").eval().float()
model = Kronos.from_pretrained("models/base").eval().float()
predictor = KronosPredictor(model, tokenizer, device=device, max_context=512, clip=5)

t0 = time.perf_counter()
py_df = predictor.predict(
    df=df[COLS],
    x_timestamp=x_ts,
    y_timestamp=y_ts,
    pred_len=PRED_LEN,
    T=1.0,
    top_k=1,
    top_p=1.0,
    sample_count=1,
    verbose=False,
)
if device.startswith("cuda"):
    torch.cuda.synchronize()
py_elapsed = time.perf_counter() - t0

cmd = [
    "./target/release/kronos-rs",
    "--input", CSV_PATH,
    "--lookback", str(LOOKBACK),
    "--pred-len", str(PRED_LEN),
    "--sample-count", "1",
    "--temperature", "0",
]
t1 = time.perf_counter()
proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
rs_total_elapsed = time.perf_counter() - t1

rs_df = pd.read_csv(io.StringIO(proc.stdout))

print(f"Python ({device}) forecast: {py_elapsed:.3f}s")
print(f"Rust CLI total (incl. load): {rs_total_elapsed:.3f}s")
for line in proc.stderr.strip().splitlines():
    print(f"  [rust] {line}")

print("\nPer-column max diff across all steps:")
max_rel_overall = 0.0
for col in COLS:
    py_vals = py_df[col].to_numpy(dtype=np.float64)
    rs_vals = rs_df[col].to_numpy(dtype=np.float64)
    abs_diff = np.abs(py_vals - rs_vals)
    rel_diff = abs_diff / np.maximum(np.abs(py_vals), 1e-8)
    max_rel_overall = max(max_rel_overall, float(rel_diff.max()))
    print(
        f"  {col:8s} | max_abs={abs_diff.max():.6e} | max_rel={rel_diff.max():.6e}"
    )

assert max_rel_overall < 1e-4, f"In-context F32 greedy parity failed: max_rel={max_rel_overall:.6e}"

print("\nStep-by-step close comparison:")
py_close = py_df["close"].to_numpy(dtype=np.float64)
rs_close = rs_df["close"].to_numpy(dtype=np.float64)
for i in range(PRED_LEN):
    diff = abs(py_close[i] - rs_close[i])
    print(
        f"  step {i + 1:2d} | py={py_close[i]:.6f} | rs={rs_close[i]:.6f} | diff={diff:.6e}"
    )

# Sliding window test: LOOKBACK=512, PRED_LEN=8 (exceeds max_context=512)
SW_LOOKBACK = 512
SW_PRED_LEN = 8
if len(df_full) >= SW_LOOKBACK:
    df_sw = df_full.tail(SW_LOOKBACK).reset_index(drop=True)
    x_ts_sw = pd.to_datetime(df_sw["timestamps"])
    step_sw = x_ts_sw.iloc[-1] - x_ts_sw.iloc[-2]
    y_ts_sw = pd.Series([x_ts_sw.iloc[-1] + step_sw * i for i in range(1, SW_PRED_LEN + 1)])

    py_sw_df = predictor.predict(
        df=df_sw[COLS],
        x_timestamp=x_ts_sw,
        y_timestamp=y_ts_sw,
        pred_len=SW_PRED_LEN,
        T=1.0,
        top_k=1,
        top_p=1.0,
        sample_count=1,
        verbose=False,
    )

    cmd_exact = [
        "./target/release/kronos-rs",
        "--input", CSV_PATH,
        "--lookback", str(SW_LOOKBACK),
        "--pred-len", str(SW_PRED_LEN),
        "--sample-count", "1",
        "--temperature", "0",
        "--exact-sliding-window",
    ]
    proc_exact = subprocess.run(cmd_exact, capture_output=True, text=True, check=True)
    rs_exact_df = pd.read_csv(io.StringIO(proc_exact.stdout))

    cmd_rolling = [
        "./target/release/kronos-rs",
        "--input", CSV_PATH,
        "--lookback", str(SW_LOOKBACK),
        "--pred-len", str(SW_PRED_LEN),
        "--sample-count", "1",
        "--temperature", "0",
    ]
    proc_rolling = subprocess.run(cmd_rolling, capture_output=True, text=True, check=True)
    rs_rolling_df = pd.read_csv(io.StringIO(proc_rolling.stdout))

    print(f"\nSliding-window check (LOOKBACK={SW_LOOKBACK}, PRED_LEN={SW_PRED_LEN}):")
    sw_exact_max_rel = 0.0
    sw_rolling_max_rel = 0.0
    for col in COLS:
        py_vals = py_sw_df[col].to_numpy(dtype=np.float64)
        ex_vals = rs_exact_df[col].to_numpy(dtype=np.float64)
        ro_vals = rs_rolling_df[col].to_numpy(dtype=np.float64)
        ex_rel = np.abs(py_vals - ex_vals) / np.maximum(np.abs(py_vals), 1e-8)
        ro_rel = np.abs(py_vals - ro_vals) / np.maximum(np.abs(py_vals), 1e-8)
        sw_exact_max_rel = max(sw_exact_max_rel, float(ex_rel.max()))
        sw_rolling_max_rel = max(sw_rolling_max_rel, float(ro_rel.max()))
        print(
            f"  {col:8s} | exact_max_rel={ex_rel.max():.6e} | rolling_kv_max_rel={ro_rel.max():.6e}"
        )
    assert sw_exact_max_rel < 1e-4, f"Exact sliding-window parity failed: max_rel={sw_exact_max_rel:.6e}"
    print(f"Sliding-window exact parity OK (max_rel={sw_exact_max_rel:.6e})")
