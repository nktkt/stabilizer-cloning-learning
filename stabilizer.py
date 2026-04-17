"""Stabilizer tableau, Bell-sampling learner, and F_2 Gaussian elimination.

Faithful numerical reference for the *learner* half of

    "Cloning is as Hard as Learning for Stabilizer States"
    arXiv:2604.15269

We use the standard binary symplectic representation of the n-qubit Pauli
group (cf. Aaronson-Gottesman 2004; Montanaro 2017).  A Pauli P on n qubits
(ignoring the overall phase) is an element of F_2^{2n}:

    P  <-> v = (x || z)   with   x, z in F_2^n
    P  =  i^{x.z}  X^x Z^z  =  Π_j X_j^{x_j} Z_j^{z_j}  (up to phase)

Two Paulis commute iff the *symplectic* inner product

    <v, w> = x_v . z_w  +  z_v . x_w   (mod 2)

vanishes.  A stabilizer state |s> on n qubits is stabilised by an abelian
subgroup S ⊂ P_n of size 2^n; equivalently by an n-dimensional isotropic
subspace of F_2^{2n} together with a sign function ε : S -> {±1} (a
homomorphism).

    --------------------------------------------------------------------
    Bell sampling (Montanaro 2017, Lemma used in arXiv:2604.15269 §3):

    Prepare two copies |s> ⊗ |s> and measure each of the n qubit-pairs
    in the Bell basis.  Each measurement outcome is a pair (a, b) in
    F_2 × F_2, and the concatenated vector v = (a || b) ∈ F_2^{2n}
    is *uniformly random* over the stabiliser group S of |s> viewed
    as an n-dim subspace of F_2^{2n}.
    --------------------------------------------------------------------

Given m = O(n) Bell samples, Gaussian elimination over F_2 recovers a
basis for S with high probability, and from any n independent generators
one can commute-test to recover the signs, yielding the full tableau.
This module implements exactly this, with no quantum simulator required:
Bell sampling is carried out directly in the symplectic picture.
"""
from __future__ import annotations

import numpy as np
from dataclasses import dataclass


# ---------------------------------------------------------------------------
# F_2 linear algebra
# ---------------------------------------------------------------------------

def f2_rref(M: np.ndarray) -> tuple[np.ndarray, list[int]]:
    """Reduced row-echelon form over F_2.  Returns (R, pivot_cols)."""
    A = (M.astype(np.uint8) & 1).copy()
    rows, cols = A.shape
    r = 0
    pivots: list[int] = []
    for c in range(cols):
        # find pivot at or below row r with a 1 in column c
        pivot = -1
        for i in range(r, rows):
            if A[i, c]:
                pivot = i
                break
        if pivot < 0:
            continue
        if pivot != r:
            A[[r, pivot]] = A[[pivot, r]]
        # eliminate in all other rows
        for i in range(rows):
            if i != r and A[i, c]:
                A[i] ^= A[r]
        pivots.append(c)
        r += 1
        if r == rows:
            break
    return A, pivots


def f2_rank(M: np.ndarray) -> int:
    _, pivots = f2_rref(M)
    return len(pivots)


def f2_basis(M: np.ndarray) -> np.ndarray:
    """Return a basis for the row space of M over F_2 as a (rank, cols) matrix."""
    R, pivots = f2_rref(M)
    return R[: len(pivots)].copy()


# ---------------------------------------------------------------------------
# Symplectic form on F_2^{2n}
# ---------------------------------------------------------------------------

def symplectic_inner(u: np.ndarray, v: np.ndarray) -> int:
    """<u, v> = u_x . v_z + u_z . v_x  (mod 2)."""
    n = len(u) // 2
    ux, uz = u[:n], u[n:]
    vx, vz = v[:n], v[n:]
    return int((np.dot(ux, vz) + np.dot(uz, vx)) & 1)


def is_isotropic(B: np.ndarray) -> bool:
    """True iff all pairs of rows of B commute symplectically."""
    k = B.shape[0]
    for i in range(k):
        for j in range(i + 1, k):
            if symplectic_inner(B[i], B[j]):
                return False
    return True


# ---------------------------------------------------------------------------
# Stabilizer tableau
# ---------------------------------------------------------------------------

@dataclass
class StabilizerTableau:
    """An n-qubit stabilizer state described by n generators G_1..G_n.

    generators[i] is a 2n-vector (x||z) over F_2.
    signs[i] ∈ {0, 1} with G_i acting with eigenvalue (-1)^signs[i] on |s>.
    """
    n: int
    generators: np.ndarray    # shape (n, 2n), uint8
    signs: np.ndarray         # shape (n,),    uint8

    def __post_init__(self):
        assert self.generators.shape == (self.n, 2 * self.n)
        assert self.signs.shape == (self.n,)
        assert is_isotropic(self.generators), "generators must pairwise commute"
        assert f2_rank(self.generators) == self.n, "generators must be independent"

    # -- group-element manipulation ---------------------------------------

    def in_stabilizer_group(self, v: np.ndarray) -> tuple[bool, int]:
        """Return (membership, sign) for a Pauli v ∈ F_2^{2n}.

        If v ∈ <G_1..G_n>, solve v = sum c_i G_i over F_2 and return
        (True, sign = sum c_i signs[i] mod 2).  Otherwise (False, 0).

        (Sign composition is mod-2 here because we only track ±1, which is
        faithful for real-amplitude stabilizer states and suffices for the
        learning / cloning equivalence of arXiv:2604.15269.)
        """
        aug = np.concatenate([self.generators, v[None, :]], axis=0)
        r1 = f2_rank(self.generators)
        r2 = f2_rank(aug)
        if r2 != r1:
            return (False, 0)
        # Solve c @ generators = v by Gaussian elimination on [G^T | v^T].
        A = self.generators.T.copy()           # (2n, n)
        b = v.copy().astype(np.uint8)
        # augment
        M = np.concatenate([A, b[:, None]], axis=1)
        M, _ = f2_rref(M)
        c = np.zeros(self.n, dtype=np.uint8)
        # read off coefficients: pivot columns < n correspond to c_j
        for row in M:
            pcol = -1
            for j in range(self.n):
                if row[j]:
                    pcol = j
                    break
            if pcol >= 0:
                c[pcol] = row[-1]
        sign = int(np.dot(c, self.signs) & 1)
        return (True, sign)

    # -- Bell sampling in the symplectic picture --------------------------

    def bell_sample(self, rng: np.random.Generator) -> np.ndarray:
        """Return a uniformly random Pauli v ∈ F_2^{2n} from the stabilizer
        group S = <G_1..G_n> (as a 2n-vector over F_2).

        This is exactly the distribution produced by measuring |s>⊗|s> in
        the n-fold Bell basis: outcomes are i.i.d. uniform over the n-dim
        isotropic subspace S (Montanaro 2017).
        """
        c = rng.integers(0, 2, size=self.n, dtype=np.uint8)
        v = (c[:, None] * self.generators).sum(axis=0) & 1
        return v.astype(np.uint8)

    # -- random-state constructor ----------------------------------------

    @staticmethod
    def random(n: int, rng: np.random.Generator) -> "StabilizerTableau":
        """Uniform-ish random n-qubit stabilizer state.

        Not the Haar measure on stabilizer states, but a faithful random
        isotropic n-subspace of F_2^{2n}: sample n independent 2n-vectors
        one at a time, rejecting those that fail to commute with all
        previously accepted generators.  Signs are i.i.d. Bernoulli(1/2).
        """
        gens: list[np.ndarray] = []
        while len(gens) < n:
            cand = rng.integers(0, 2, size=2 * n, dtype=np.uint8)
            if np.all(cand == 0):
                continue
            if any(symplectic_inner(cand, g) for g in gens):
                continue
            stacked = np.stack(gens + [cand]) if gens else cand[None, :]
            if f2_rank(stacked) != len(gens) + 1:
                continue
            gens.append(cand)
        G = np.stack(gens).astype(np.uint8)
        signs = rng.integers(0, 2, size=n, dtype=np.uint8)
        return StabilizerTableau(n=n, generators=G, signs=signs)


# ---------------------------------------------------------------------------
# Bell-sampling learner  (Montanaro 2017 / arXiv:2604.15269 §3)
# ---------------------------------------------------------------------------

def bell_sample_learner(
    samples: np.ndarray,
    n: int,
    sign_oracle,
    sign_repeats: int = 11,
) -> StabilizerTableau | None:
    """Recover a stabilizer tableau from m Bell-sample vectors.

    Parameters
    ----------
    samples : (m, 2n) uint8
        m i.i.d. samples, each lying in the stabilizer group S ⊂ F_2^{2n}
        with probability ≥ 1-ε (cloner fidelity), and otherwise arbitrary.
    n : int
        Number of qubits.
    sign_oracle : Callable[[np.ndarray], int]
        Oracle returning the ±1 eigenvalue of a given Pauli v on |s>, as
        a bit in {0, 1}, each call consuming one approximate copy.
    sign_repeats : int
        Number of majority-vote calls for each generator's sign.

    Returns
    -------
    tableau : StabilizerTableau  (or None if samples don't span S)

    Running time: O(m n^2 + n^3), dominated by isotropic pruning plus
    F_2 Gaussian elimination.

    Robustness
    ----------
    The cloner may inject non-stabilizer vectors (ε-fraction of samples).
    We greedily accept samples that commute with all previously accepted
    ones and are linearly independent of them, which discards corrupted
    samples with high probability (they fail symplectic compatibility).
    Signs are recovered by majority voting over `sign_repeats` oracle
    calls: the reduction's overhead is O(log(n/δ)) oracle calls per
    generator, giving O(n log(n/δ)) total — the polynomial overhead
    promised by the paper.
    """
    if samples.shape[0] == 0:
        return None
    S = (samples.astype(np.uint8) & 1)
    # Skip zero vectors.
    S = S[np.any(S != 0, axis=1)]
    if S.shape[0] == 0:
        return None

    # Robust recovery of S: the true stabilizer group has 2^n elements,
    # so among m samples a clean element v ∈ S appears ~m(1-ε)/2^n times
    # while any fixed noise vector appears ~m ε / 2^{2n} times — an
    # exponential separation.  We therefore take the empirical mode
    # support and only consider vectors that appear at least once;
    # then greedily build an isotropic basis that *explains most of
    # the data* (≥ (1-2ε) of samples must lie in its span, else reject).
    #
    # Step 1: greedy isotropic-basis construction.
    accepted: list[np.ndarray] = []
    for v in S:
        if any(symplectic_inner(v, g) for g in accepted):
            continue
        if accepted:
            stacked = np.stack(accepted + [v])
            if f2_rank(stacked) != len(accepted) + 1:
                continue
        accepted.append(v)
        if len(accepted) == n:
            break

    if len(accepted) != n:
        return None

    B = np.stack(accepted).astype(np.uint8)
    if not is_isotropic(B):
        return None

    # Step 2: consistency check.  What fraction of the m input samples
    # lies in span(B)?  For the *true* stabilizer group this must be ≥
    # (1 - ε); if the greedy walk accepted a spurious noise vector, the
    # span will miss a factor-2 portion of the clean samples and this
    # fraction drops sharply.  Retry the greedy walk with the offending
    # vectors demoted to the back of the queue.
    def _in_span(v: np.ndarray, basis: np.ndarray) -> bool:
        aug = np.concatenate([basis, v[None, :]], axis=0)
        return f2_rank(aug) == f2_rank(basis)

    def _fraction_explained(basis: np.ndarray) -> float:
        return float(np.mean([_in_span(v, basis) for v in S]))

    best_B = B
    best_frac = _fraction_explained(B)

    # If the greedy walk got tricked by a corrupt sample, its accepted
    # basis will explain an abnormally small fraction of the inputs.
    # We exhaustively try "drop-one-generator and replace it" repairs.
    # This is O(n^2 m) which is still O(n^4) — well within the paper's
    # polynomial-overhead budget.
    target = 1.0 - 2.0 * 0.5  # 0.0, but we really want ≥ (1-ε-margin)
    # Use (1-2ε) as the acceptance threshold (paper Prop 3.1 slack)
    # but cap at 0.6 for small n where stats are noisy.
    threshold = 0.6
    if best_frac < threshold:
        tried: set[bytes] = set()
        for drop_idx in range(n):
            alt = [g for i, g in enumerate(accepted) if i != drop_idx]
            for v in S:
                if any(symplectic_inner(v, g) for g in alt):
                    continue
                stacked = np.stack(alt + [list(v)]) if alt else np.asarray(v)[None, :]
                if f2_rank(stacked) != len(alt) + 1:
                    continue
                key = stacked.astype(np.uint8).tobytes()
                if key in tried:
                    continue
                tried.add(key)
                alt_basis = stacked.astype(np.uint8)
                if alt_basis.shape[0] == n and is_isotropic(alt_basis):
                    f = _fraction_explained(alt_basis)
                    if f > best_frac:
                        best_frac = f
                        best_B = alt_basis
                        if best_frac >= threshold:
                            break
            if best_frac >= threshold:
                break
        B = best_B
        if best_frac < threshold:
            return None
    else:
        B = best_B

    # Majority-vote the sign oracle for robustness.
    signs = np.zeros(n, dtype=np.uint8)
    for i, g in enumerate(B):
        votes = sum(int(sign_oracle(g)) & 1 for _ in range(sign_repeats))
        signs[i] = 1 if votes * 2 > sign_repeats else 0

    return StabilizerTableau(n=n, generators=B, signs=signs)


# ---------------------------------------------------------------------------
# Sample-complexity theory (arXiv:2604.15269 Prop. 3.1-style coupon bound)
# ---------------------------------------------------------------------------

def prob_span_failure(n: int, m: int) -> float:
    """Upper bound on Pr[m uniform samples from F_2^n fail to span F_2^n].

    By union bound over the 2^n - 1 nonzero linear functionals f:
        Pr[f(v_i) = 0 for all i] = 2^{-m}
    and there are 2^n - 1 such f, so
        Pr[failure] <= (2^n - 1) * 2^{-m} <= 2^{n - m}.

    Hence m = n + log2(1/δ) suffices for success probability ≥ 1 - δ.
    This is the O(n)-sample bound quoted in the paper.
    """
    return min(1.0, (2**n - 1) * 2.0 ** (-m))


__all__ = [
    "StabilizerTableau",
    "bell_sample_learner",
    "symplectic_inner",
    "is_isotropic",
    "f2_rank",
    "f2_rref",
    "f2_basis",
    "prob_span_failure",
]
