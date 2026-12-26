"""Benchmark tinyops.sinusoidal_time_embed against the torch eager reference.

Run with::

    python benchmark/sinusoidal_time_embed/benchmark.py [--device cuda:0]
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402

BENCH_DIR = Path(__file__).resolve().parent
ROOT = BENCH_DIR.parents[1]
for _p in (str(ROOT), str(BENCH_DIR.parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import tinyops  # noqa: E402
from _bench_common import DTYPES, bench_ms  # noqa: E402

DIMENSION = 1024
BATCHES = [1, 4, 16, 64]
MIN_PERIOD = 4e-3
MAX_PERIOD = 4.0


def torch_ref(time: torch.Tensor) -> torch.Tensor:
    half = DIMENSION // 2
    fraction = torch.linspace(0.0, 1.0, half, dtype=torch.float32, device=time.device)
    period = MIN_PERIOD * (MAX_PERIOD / MIN_PERIOD) ** fraction
    scaling = 1.0 / period * 2.0 * math.pi
    sin_input = scaling[None, :] * time[:, None].to(torch.float32)
    return torch.cat([torch.sin(sin_input), torch.cos(sin_input)], dim=1).to(time.dtype)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    device = torch.device(args.device)
    props = torch.cuda.get_device_properties(device)

    results: dict[str, list[tuple[int, float, float, float]]] = {}
    for name, dtype in DTYPES:
        rows = []
        for batch in BATCHES:
            torch.manual_seed(0)
            time = torch.rand(batch, device=device).to(dtype)
            t_ours = bench_ms(lambda: tinyops.sinusoidal_time_embed(time, DIMENSION), 20, 200)
            t_torch = bench_ms(lambda: torch_ref(time), 20, 200)
            rows.append((batch, t_ours, t_torch, t_torch / t_ours))
            print(
                f"[{name}] batch={batch:>3,d}  ours={t_ours:.4f} ms  "
                f"torch={t_torch:.4f} ms  speedup={t_torch / t_ours:.2f}x"
            )
        results[name] = rows

    lines = [
        f"# Sinusoidal Time Embed Benchmark Results ({props.name})",
        "",
        f"- Device: `{props.name}` ({props.multi_processor_count} SMs, "
        f"{props.total_memory / (1 << 30):.1f} GB)",
        f"- Config: dimension={DIMENSION}, min_period={MIN_PERIOD}, max_period={MAX_PERIOD}",
    ]
    for name, _ in DTYPES:
        lines += ["", f"## {name}", "",
                  "| batch | tinyops (ms) | torch (ms) | speedup |",
                  "|---:|---:|---:|---:|"]
        for batch, t_ours, t_torch, speedup in results[name]:
            lines.append(f"| {batch} | {t_ours:.4f} | {t_torch:.4f} | {speedup:.2f}x |")
    (BENCH_DIR / "benchmark_results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    fig, axes = plt.subplots(1, len(DTYPES), figsize=(4.8 * len(DTYPES), 4.2), squeeze=False)
    for col, (name, _) in enumerate(DTYPES):
        rows = results[name]
        ax = axes[0][col]
        xs = [r[0] for r in rows]
        ax.plot(xs, [r[1] * 1e3 for r in rows], "o-", label="tinyops.sinusoidal_time_embed")
        ax.plot(xs, [r[2] * 1e3 for r in rows], "s--", label="torch eager reference")
        ax.set_xscale("log", base=2)
        ax.set_xlabel("batch")
        ax.set_ylabel("latency (us)")
        ax.set_title(f"{name}: latency")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(loc="upper left")
    fig.suptitle(f"Sinusoidal time embedding (dim={DIMENSION}) on {props.name}")
    fig.tight_layout()
    fig.savefig(BENCH_DIR / "benchmark.png", dpi=150)
    plt.close(fig)
    print(f"wrote {BENCH_DIR / 'benchmark.png'} and {BENCH_DIR / 'benchmark_results.md'}")


if __name__ == "__main__":
    main()
