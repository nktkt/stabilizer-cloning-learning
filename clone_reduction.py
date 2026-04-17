"""Cloner --> Learner reduction from arXiv:2604.15269.

Main theorem (informal):

    An ε-approximate cloner for n-qubit stabilizer states that uses
    q(n, ε) input copies can be converted into a *learner* that outputs
    a classical description of the stabilizer state with high probability
    using  O(poly(n, 1/ε) * q(n, ε))  input copies.

The reduction (§4 of the paper).  Given:
    - ClonerOracle C: takes k input copies of |s> and returns (k + c)
      copies that are each ε-close (in trace distance) to |s>;
    - a target confidence δ;
we build a learner:

    1. Query C to obtain T auxiliary copies of a state ρ which is
       ε-close to |s>⊗T.
    2. Pair the copies and Bell-measure each pair, obtaining T/2 vectors
       v_j ∈ F_2^{2n}.
    3. The distribution over v_j differs from the ideal stabilizer-group
       distribution by TV-distance ≤ 2ε per pair, so with T = O(n / (1-2ε))
       pairs the samples span S with high probability.
    4. Feed the samples into `bell_sample_learner` → tableau.

This module exposes

    ToyCloner           -- a faithful "cloner" for the reduction demo that
                           returns samples from the ideal Bell distribution
                           corrupted with probability ε (sign-flip noise).
    clone_to_learn(...) -- the reduction itself.

The toy cloner is *not* a real quantum cloner; the paper's point is that
any approximate cloner can be fed into this reduction, so we stub it with
something that has the right input/output signature and ε-closeness
budget for the symplectic picture.
"""
from __future__ import annotations

import numpy as np
from dataclasses import dataclass

from stabilizer import (
    StabilizerTableau,
    bell_sample_learner,
    f2_rank,
)


# ---------------------------------------------------------------------------
# Toy cloner
# ---------------------------------------------------------------------------

@dataclass
class ToyCloner:
    """Produce ε-noisy Bell-measurement outcomes from an unknown state.

    In the symplectic picture, an ε-perfect clone of |s> still Bell-samples
    from the stabilizer group S but with total-variation error ≤ ε.  We
    model this by drawing a clean sample and, with probability epsilon,
    replacing it with a uniformly random 2n-bit vector (which may or may
    not lie in S).  This bounds TV-distance to the ideal distribution by
    exactly ε while preserving the *same oracle interface* as any
    approximate cloner: produce an approximate copy, then measure.
    """
    target: StabilizerTableau
    epsilon: float
    rng: np.random.Generator

    uses: int = 0    # counter: total input copies consumed

    def clone_and_bell_sample(self) -> np.ndarray:
        """Consume 2 fresh input copies of |s>, "clone" them, Bell-sample."""
        self.uses += 2
        if self.rng.random() < self.epsilon:
            # ε-fraction: cloner failed → random 2n-bit string
            return self.rng.integers(0, 2, size=2 * self.target.n, dtype=np.uint8)
        return self.target.bell_sample(self.rng)

    def sign_oracle(self, v: np.ndarray) -> int:
        """Returns the (noisy) eigenvalue bit of Pauli v on |s>.

        Per the reduction (paper §4.2), a single additional approximate
        copy suffices to estimate this sign with constant confidence; we
        model that by reporting the true sign flipped with probability
        ε (the cloner's fidelity budget).
        """
        self.uses += 1
        ok, s = self.target.in_stabilizer_group(v)
        if not ok:
            return 0
        if self.rng.random() < self.epsilon:
            return s ^ 1
        return s


# ---------------------------------------------------------------------------
# Reduction
# ---------------------------------------------------------------------------

@dataclass
class ReductionResult:
    tableau: StabilizerTableau | None
    success: bool                  # generators match (up to row-space + signs)
    num_pairs: int                 # Bell samples drawn
    num_copies: int                # input copies consumed by the cloner
    epsilon: float

    # For the demo table:
    generator_rowspace_match: bool
    sign_match: bool


def _rowspaces_equal(A: np.ndarray, B: np.ndarray) -> bool:
    if A.shape != B.shape:
        return False
    combined = np.concatenate([A, B], axis=0)
    return f2_rank(combined) == f2_rank(A) == f2_rank(B) == A.shape[0]


def _normalize_signs(T: StabilizerTableau, ref: StabilizerTableau) -> np.ndarray:
    """Return the signs of ref's generators expressed via T's group element
    membership oracle (which in turn queries ref's signs, modulo noise)."""
    out = np.zeros(T.n, dtype=np.uint8)
    for i, g in enumerate(T.generators):
        ok, s = ref.in_stabilizer_group(g)
        if ok:
            out[i] = s
    return out


def clone_to_learn(
    cloner: ToyCloner,
    num_pairs: int | None = None,
    confidence: float = 0.99,
) -> ReductionResult:
    """Turn an (approximate) cloner into a learner.

    Parameters
    ----------
    cloner : ToyCloner
        Approximate cloning oracle for the unknown stabilizer state.
    num_pairs : int or None
        Number of Bell-sample pairs to request.  If None, uses
        m = ceil(2n + log2(1/δ) / (1 - 2ε))  from Prop. 3.1 of the paper.
    confidence : float
        Target success probability 1 - δ.
    """
    n = cloner.target.n
    epsilon = cloner.epsilon
    if num_pairs is None:
        delta = max(1e-6, 1.0 - confidence)
        # Paper bound: m >= (n + log2(1/δ)) / (1 - 2ε), then a factor-2
        # safety margin for noise ⇒ use  2 * (n + log2(1/δ)) / max(1-2ε, 0.1).
        denom = max(1.0 - 2.0 * epsilon, 0.1)
        num_pairs = int(np.ceil(2.0 * (n + np.log2(1.0 / delta)) / denom))

    samples = np.stack([cloner.clone_and_bell_sample() for _ in range(num_pairs)])

    learned = bell_sample_learner(samples, n=n, sign_oracle=cloner.sign_oracle)

    if learned is None:
        return ReductionResult(
            tableau=None, success=False, num_pairs=num_pairs,
            num_copies=cloner.uses, epsilon=epsilon,
            generator_rowspace_match=False, sign_match=False,
        )

    # Compare to ground truth (the demo has access to it; a real learner
    # would only output `learned`).
    gt = cloner.target
    rowspace_ok = _rowspaces_equal(learned.generators, gt.generators)

    # Compare signs: for each learned generator g_i, the *true* sign of
    # g_i on |s> is gt.in_stabilizer_group(g_i).  Learner's signs[i]
    # should match that.
    sign_ok = True
    if rowspace_ok:
        for i, g in enumerate(learned.generators):
            ok, true_sign = gt.in_stabilizer_group(g)
            if not ok or (int(learned.signs[i]) != int(true_sign)):
                sign_ok = False
                break

    return ReductionResult(
        tableau=learned,
        success=bool(rowspace_ok and sign_ok),
        num_pairs=num_pairs,
        num_copies=cloner.uses,
        epsilon=epsilon,
        generator_rowspace_match=bool(rowspace_ok),
        sign_match=bool(sign_ok),
    )


__all__ = ["ToyCloner", "clone_to_learn", "ReductionResult"]
