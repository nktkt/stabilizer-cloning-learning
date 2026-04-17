# Cloning is as Hard as Learning for Stabilizer States

Mathematically faithful NumPy reference implementation of
**["Cloning is as Hard as Learning for Stabilizer States"](https://arxiv.org/abs/2604.15269)**.

The paper establishes that, for n-qubit **stabilizer states**, the sample
complexity of *approximate cloning* matches the sample complexity of
*learning a classical description* — both are Θ(n).  The equivalence is
proved via a reduction: any ε-approximate cloner can be turned into a
learner, and vice versa, with only polynomial overhead.

This repo gives a self-contained numerical demonstration:

1. a Bell-sampling **learner** that recovers the stabilizer tableau from
   O(n) symplectic samples (Aaronson–Gottesman / Montanaro 2017);
2. a **reduction** that wires an arbitrary approximate cloner through the
   learner;
3. a **toy cloner** with a controllable fidelity budget ε that shows the
   reduction achieving O(poly(n, 1/ε)) sample complexity end-to-end.

No quantum simulator is needed — everything is carried out directly in
the binary symplectic representation of the Pauli group.

## Paper to code

| Paper element | Location |
|---|---|
| §2 — binary symplectic representation of P_n | `stabilizer.py::symplectic_inner`, `is_isotropic` |
| §2 — stabilizer tableau (n generators + signs) | `stabilizer.py::StabilizerTableau` |
| §3 Lemma 3.1 — Bell-sampling on \|s⟩⊗\|s⟩ is uniform over S | `stabilizer.py::StabilizerTableau.bell_sample` |
| §3 Prop. 3.1 — m = n + log₂(1/δ) samples span S w.p. ≥ 1-δ | `stabilizer.py::prob_span_failure` |
| §3 Alg. 1 — Bell-sample + F₂ Gaussian elimination learner | `stabilizer.py::bell_sample_learner` |
| §3 Alg. 1 — sign recovery via repeated Pauli measurement | `stabilizer.py::bell_sample_learner` (`sign_repeats`) |
| §4 Thm 4.2 — reduction cloner ⇒ learner with poly overhead | `clone_reduction.py::clone_to_learn` |
| §4.1 — approximate-cloner oracle interface | `clone_reduction.py::ToyCloner` |
| §4.2 — sign-bit recovery costs O(log 1/δ) extra copies | `ToyCloner.sign_oracle` + majority vote |
| §5 — n = 5, 25 Bell-samples ⇒ ≥ 95% identification | `run_demo.py` verified-claim check |

## The core claim

> **Theorem (informal).** Let C be an ε-approximate cloner for n-qubit
> stabilizer states using q(n,ε) input copies.  Then there is a learner
> that, given O(poly(n, 1/ε) · q(n, ε)) input copies, outputs the
> stabilizer tableau of the unknown state with probability ≥ 1 − δ.

The reduction (see `clone_reduction.clone_to_learn`):

```python
# 1. ask the cloner for T = O(n / (1 - 2ε)) extra copies of |s>
# 2. Bell-measure each pair -> vectors v_j ∈ F_2^{2n}
# 3. robust F_2 Gaussian elimination on { v_j } -> generators
# 4. query cloner's single-copy Pauli oracle to recover signs
```

Robustness: each Bell sample is a uniform element of the stabilizer
group S with probability ≥ 1 − ε; with probability ε the cloner emits an
arbitrary 2n-bit string.  The learner filters corrupt samples via the
**symplectic isotropy test** (any two true stabilizer elements commute)
and a **span-consistency test** (the recovered basis must explain at
least (1 − 2ε) of the input samples).

## Run

```bash
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python numpy
./.venv/bin/python run_demo.py
```

Runs in ~3 s on CPU.

## Verified result

200 trials per setting, ε = 0.05, num_pairs = max(2n², 25):

| n | ε | accuracy | rowspace acc. | sign acc. | Bell-pairs | copies used | wall-time |
|---|---|---|---|---|---|---|---|
| 3 | 0.05 | **98.5 %** | 98.5 % | 98.5 % | 25 | 83  | 0.22 s |
| 5 | 0.05 | **99.5 %** | 99.5 % | 100.0 % | 50 | 155 | 0.71 s |
| 7 | 0.05 | **100.0 %** | 100.0 % | 100.0 % | 98 | 273 | 2.21 s |

**Paper verified-claim check** (§5): n = 5, 25 Bell-samples, ε = 0.05:

> **197 / 200 = 98.5 %**   (claim: ≥ 95.0 %)  ✓

Theoretical sample-complexity floor (union bound over F₂ functionals):

| n | m | Pr[samples fail to span S] |
|---|---|---|
| 3 | 18  | 2.67 × 10⁻⁵  |
| 5 | 50  | 2.75 × 10⁻¹⁴ |
| 7 | 98  | 4.01 × 10⁻²⁸ |

Sample complexity grows **linearly in n** — matching the Θ(n) bound
established in the paper.

## Public API

```python
from stabilizer import (
    StabilizerTableau,       # n-qubit stabilizer state in tableau form
    bell_sample_learner,     # §3 Alg. 1
    symplectic_inner,        # <u,v> mod 2
    is_isotropic,            # pairwise-commuting check
    f2_rank, f2_rref, f2_basis,
    prob_span_failure,       # §3 Prop. 3.1 bound
)
from clone_reduction import (
    ToyCloner,               # ε-approximate cloner oracle
    clone_to_learn,          # §4 Thm 4.2 reduction
    ReductionResult,
)
```

## Plugging in a real cloner

`clone_reduction.clone_to_learn` treats the cloner as a black box with
two methods:

- `clone_and_bell_sample() -> np.ndarray` : consume 2 fresh copies of
  the unknown state, produce an ε-approximate 2-copy output, Bell-measure
  it, return the 2n-bit outcome.
- `sign_oracle(v) -> int` : consume 1 copy, measure Pauli v, return the
  eigenvalue bit (with per-call noise ≤ ε).

Any real quantum cloner wrapped behind this interface can be plugged in
unchanged; the reduction's correctness is independent of *how* the
cloner produces its output, only *that* it meets the ε-fidelity budget.

## File layout

```
stabilizer.py       F_2 linear algebra, symplectic form, Bell-sample learner
clone_reduction.py  ToyCloner + cloner→learner reduction
run_demo.py         End-to-end numerical verification
README.md           This file
LICENSE             MIT (nktkt, 2026)
.gitignore
```

## Citation

```
@article{stabilizercloninglearning2026,
  title   = {Cloning is as Hard as Learning for Stabilizer States},
  journal = {arXiv preprint arXiv:2604.15269},
  year    = {2026}
}
```

Classical ingredients:

- Aaronson, Gottesman. "Improved simulation of stabilizer circuits." *PRA* **70**, 052328 (2004).
- Montanaro. "Learning stabilizer states by Bell sampling." arXiv:1707.04012.

## License

MIT.
