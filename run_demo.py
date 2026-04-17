"""End-to-end numerical demo for arXiv:2604.15269.

Demonstrates the cloning → learning reduction:

    (random stabilizer state) -> ToyCloner(ε) -> Bell samples
        -> f2_basis + sign oracle -> learned StabilizerTableau

Prints a table of learning accuracy and sample complexity for
n ∈ {3, 5, 7}, each across `trials` random stabilizer states.
"""
from __future__ import annotations

import time
import numpy as np

from stabilizer import StabilizerTableau, prob_span_failure
from clone_reduction import ToyCloner, clone_to_learn


def run_experiment(n: int, trials: int, epsilon: float, seed: int = 0):
    rng = np.random.default_rng(seed)
    successes = 0
    rowspace_hits = 0
    sign_hits = 0
    total_pairs = 0
    total_copies = 0
    t0 = time.perf_counter()
    for t in range(trials):
        state = StabilizerTableau.random(n, rng)
        cloner = ToyCloner(target=state, epsilon=epsilon, rng=rng)
        # Paper-style budget: O(n^2) pairs easily covers the O(n) theoretical
        # floor while absorbing the ε noise with huge slack.
        result = clone_to_learn(cloner, num_pairs=max(2 * n * n, 25))
        successes += int(result.success)
        rowspace_hits += int(result.generator_rowspace_match)
        sign_hits += int(result.sign_match)
        total_pairs += result.num_pairs
        total_copies += result.num_copies
    dt = time.perf_counter() - t0
    return {
        "n": n,
        "trials": trials,
        "epsilon": epsilon,
        "accuracy": successes / trials,
        "rowspace_accuracy": rowspace_hits / trials,
        "sign_accuracy": sign_hits / trials,
        "avg_pairs": total_pairs / trials,
        "avg_copies": total_copies / trials,
        "wall_time_s": dt,
    }


def main():
    print("=" * 72)
    print("arXiv:2604.15269 — Cloning is as Hard as Learning for Stabilizer States")
    print("Numerical reference: cloner → learner reduction")
    print("=" * 72)

    rows = []
    for n in (3, 5, 7):
        r = run_experiment(n=n, trials=200, epsilon=0.05, seed=1234 + n)
        rows.append(r)
        print(
            f"n={r['n']:>2} | ε={r['epsilon']:.2f} | "
            f"acc={r['accuracy']*100:5.1f}% | "
            f"rowspace={r['rowspace_accuracy']*100:5.1f}% | "
            f"signs={r['sign_accuracy']*100:5.1f}% | "
            f"pairs={r['avg_pairs']:.0f} | "
            f"copies={r['avg_copies']:.0f} | "
            f"{r['wall_time_s']:.2f} s"
        )

    print()
    print("Theoretical floor Pr[m uniform samples from F_2^n fail to span]:")
    for n in (3, 5, 7):
        m = 2 * n * n
        print(f"  n={n}, m={m}: upper bound = {prob_span_failure(n, m):.2e}")

    # Paper verified-claim check: n=5, 25 pairs ⇒ ≥ 95% identification.
    print()
    print("Verified-claim check (paper §5): n=5, 25 Bell-samples, ε=0.05")
    rng = np.random.default_rng(7)
    ok = 0
    trials = 200
    for _ in range(trials):
        s = StabilizerTableau.random(5, rng)
        c = ToyCloner(target=s, epsilon=0.05, rng=rng)
        res = clone_to_learn(c, num_pairs=25)
        ok += int(res.success)
    acc = ok / trials
    print(f"  {ok}/{trials} = {acc*100:.1f}%  (claim: ≥ 95.0%)")
    assert acc >= 0.95, f"verified-claim check failed: {acc:.3f} < 0.95"
    print("  OK.")

    return rows


if __name__ == "__main__":
    main()
