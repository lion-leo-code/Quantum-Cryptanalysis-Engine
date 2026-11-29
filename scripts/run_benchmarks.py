"""Run the factoring benchmark and write results/benchmark.csv (+ metadata JSON).

Examples (PowerShell, from the project root):
    python scripts/run_benchmarks.py
    python scripts/run_benchmarks.py --repeats 10 --shor-max-n 63 --classical-bits 16 24 32 40
    python scripts/run_benchmarks.py --out results/quick.csv --repeats 1 --shor-max-n 35

Shor's algorithm is SIMULATED classically on Qiskit Aer; its timings measure the cost of that
simulation, not the speed of quantum hardware.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from qce.benchmarking.datasets import classical_instances, shor_instances
from qce.benchmarking.harness import ALGORITHMS, run_benchmark
from qce.benchmarking.io import load_records_csv, save_metadata, save_records_csv, summarise


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repeats", type=int, default=5, help="independent trials per (algorithm, N); default 5")
    parser.add_argument("--seed", type=int, default=0, help="master seed; default 0")
    parser.add_argument("--shor-max-n", type=int, default=63,
                        help="largest N given to the Shor simulation (<= 255; 63 keeps it at <= 18 qubits); default 63")
    parser.add_argument("--classical-bits", type=int, nargs="*", default=[16, 20, 24, 28, 32, 36, 40],
                        help="bit lengths of extra semiprimes for the classical algorithms only")
    parser.add_argument("--algorithms", nargs="+", default=list(ALGORITHMS), choices=ALGORITHMS)
    parser.add_argument("--shor-shots", type=int, default=1, help="shots per Shor attempt; default 1")
    parser.add_argument("--out", type=Path, default=Path("results/benchmark.csv"), help="CSV output path")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    instances = shor_instances(args.shor_max_n) + classical_instances(args.classical_bits, seed=args.seed)
    total = sum(
        args.repeats
        for inst in instances
        for algo in args.algorithms
        if not (algo == "shor" and (inst.n > args.shor_max_n or inst.n % 2 == 0))
    )
    done = 0
    start = time.perf_counter()

    def progress(record) -> None:
        nonlocal done
        done += 1
        if done % max(1, total // 20) == 0 or done == total:
            print(f"  {done}/{total} trials ({time.perf_counter() - start:.1f}s elapsed)", flush=True)

    print(f"Benchmarking {len(instances)} instances x {args.algorithms}, {args.repeats} repeats -> {total} trials")
    records = run_benchmark(
        instances,
        algorithms=args.algorithms,
        repeats=args.repeats,
        seed=args.seed,
        shor_max_n=args.shor_max_n,
        shor_shots=args.shor_shots,
        on_record=progress,
    )
    csv_path = save_records_csv(records, args.out)
    meta_path = save_metadata(
        csv_path.with_suffix(".meta.json"),
        {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
    )
    summary = summarise(load_records_csv(csv_path))
    print(f"\nWrote {csv_path} and {meta_path}\n")
    print(summary.to_string(index=False, float_format=lambda x: f"{x:.4g}"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
