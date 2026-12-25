"""Recompute the published scheduling comparison using only the standard library."""
from pathlib import Path

from formal_report import LOADS, SEEDS, pair_delta, read_matrix


def main():
    rows = read_matrix(Path(__file__).resolve().parent / "results/formal-20261223")
    counts = [sum(row[key] for row in rows.values())
              for key in ("requests", "failures", "pauses")]
    print(f"{len(rows)} runs: {counts[0]} requests, {counts[1]} failures, {counts[2]} pauses")
    if counts != [2400, 0, 48]:
        raise ValueError("Totals differ from the published experiment")
    for baseline in ("step-fifo", "short-first"):
        for case in ("A", "C"):
            values = [pair_delta(rows, load, seed, baseline, case)
                      for load in LOADS for seed in SEEDS]
            print(f"P95 preempt minus {baseline}, {case}: {min(values):+.2f} to {max(values):+.2f} s")


if __name__ == "__main__":
    main()
