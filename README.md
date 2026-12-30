# One quantum evolution for inhomogeneous universes: Gowdy models, gravitational waves, and where it fails

**Arhan Canli** (Quantavane). Preprint, version 2.0, 31 December 2026: [`paper/main.pdf`](paper/main.pdf). Not peer reviewed.

## The question
In quantum cosmology with a free massless scalar field φ as clock the constraint is an equation −∂²Ψ/∂φ² = 2ΘΨ. It fixes the evolution alone if the operator Θ, defined on smooth functions of compact support, has **exactly one self-adjoint extension**. Otherwise something must be added, for example a boundary condition at infinite volume. Earlier papers treated homogeneous universes ([1](https://github.com/arhancanli/quantavane-unique-quantum-cosmology), [2](https://github.com/arhancanli/quantavane-quantum-mixmaster), [3](https://github.com/arhancanli/quantavane-quantum-billiards-evolution), [4](https://github.com/arhancanli/quantavane-cosmological-completeness), [5](https://github.com/arhancanli/quantavane-when-is-quantum-cosmology-unique)). Here space contains waves, or consists of many cells.

## The results
| Model | Kept | Extensions |
|---|---|---|
| Gowdy universe, three-torus, both polarisations, matter | any finite cut-off, exact | one |
| Gowdy universe, polarised, scalar fields | **all modes**, exact | one |
| Three-sphere, gravitational waves | finitely many, second order | one |
| Flat three-torus, waves along two or three axes | finitely many, second order | infinitely many |
| Flat torus, scalar field on any number of cells or modes, **one homogeneous diagonal metric** | gradients along one axis | one |
| the same | gradients along two or more axes | infinitely many |
| Two symmetries with twist, one wave | reduced model | infinitely many |
| N cells with their own volumes | model, only the sum of the constraints | depends on the exponents |
| Gowdy universe, both polarisations | all modes | open |

“Exact” means: no expansion in the strength of the waves. A cut-off is still an approximation.

1. **Gowdy universes with a cut-off.** The local constraints are solved classically in the gauge in which the area e^S of the symmetry orbits does not depend on the position. What remains is Θ = p_S p_ξ + ½Δ_M − e^{2S}W with W ≥ 0, for N cells on a ring or N Fourier modes. It has one extension for every N.
2. **All modes.** For the polarised model the operator becomes Θ = p_S p_ξ + ½Δ_M − e^S H₀ − ⅛ p_ξ² e^{−S} V on a Fock space. It is essentially self-adjoint, and it is the strong resolvent limit of the truncated operators after explicit unitary transformations. For each cut-off these absorb the zero-point energy exactly, by a change of the homogeneous variables; this change diverges when the cut-off is removed. So the relation of ξ and p_S to the original variables has no limit, while S, p_ξ and every single mode keep their meaning. The waves of this model are linear.
3. **Three-sphere.** Finitely many transverse traceless waves, to second order: one extension.
4. **Where it fails.** Waves along two axes of a flat torus, to second order, or one wave together with a twist in a reduced model, can drive the universe to infinite volume at a finite value of the clock. Both deficiency indices are infinite.
5. **Any number of cells, one metric** (new in 2.0). On a flat torus with one homogeneous diagonal metric the number of cells or modes of the scalar field plays no role, only the directions of the links or wave vectors. For Fourier modes along two or three axes the subtraction of the zero-point energy does not restore uniqueness. Without any subtraction the resolvents tend to zero, in natural reference states, when the number of modes goes to infinity.
6. **Cells with their own volumes** (new in 2.0). The potential is a sum of exponentials e^{w_i} with factors g_i + h·L_i h ≥ 0, and there are N time directions. If no nonnegative combination of the w_i is timelike, there is exactly one extension, and all classical orbits are complete. If a combination is timelike and has nonnegative products with all w_i (and positive ones with those that occur in it, whose factors must be bounded below by a positive number), there is more than one extension, and no orbit is complete.
7. **The answer can depend on the number of cells** (new in 2.0). In the chain with the potential Σ exp(a_j + 2y_j + a_{j+1} − y_{j+1}) there is one extension for N = 2 and 3, and there are infinitely many for N ≥ 4. The coupling of this chain is a caricature. It is not the gradient term of general relativity.

Results 1 and 2 rest on a short general argument: for a family of operators K(S), bounded below, whose quadratic forms have a common domain and depend on S in a continuously differentiable way, η p_S − K(S) is essentially self-adjoint for every real η ≠ 0.

## What was known
- The models: **Robert Gowdy**; existence of the classical solutions for all areas: **Vincent Moncrief**.
- The polarised model as a quantum theory: **Beverly Berger**, **Charles Misner**, **Monica Pierri**, **Charles Torre**. The rescaled field with a unitary evolution, and the uniqueness of its Fock representation: **Alejandro Corichi**, **Jerónimo Cortez**, **Guillermo Mena Marugán**, **José Velhinho**. The operators H₀ and V are theirs.
- The same reduction to two global constraints, with a loop quantisation of the homogeneous variables: **Mercedes Martín-Benito**, **Luis Garay**, **Guillermo Mena Marugán** ([arXiv:1005.5654](https://arxiv.org/abs/1005.5654)). The question of a good domain for their constraint is not answered here, because the homogeneous variables are quantised differently.
- Waves on the three-sphere to second order: **Jonathan Halliwell** and **Stephen Hawking**.
- Space as a set of cells: **Vladimir Belinskii**, **Isaak Khalatnikov**, **Evgeny Lifshitz**; in quantum theory **Martin Pilati**, **Carlo Rovelli**, **Francesca Vidotto**, **Edward Wilson-Ewing**, **Herbert Hamber**, **Ruth Williams**. That a smaller model can behave differently from the larger one that contains it was shown by **Karel Kuchař** and **Michael Ryan**.

The paper has more references and says what was searched. The search was limited. We make no claim of priority.

## What is not shown
- Nothing is proved for both polarisations without a cut-off. The paper describes the obstacle: the coupling grows at short distances.
- Results 3 to 7 concern truncations. The paper gives an example in which second order gives the wrong number of extensions.
- One metric for all cells is not a consistent truncation of Einstein's equations: the momentum constraint and the inhomogeneous response of the metric are left out. For cells with their own volumes only the sum of the constraints is imposed.
- Open: cells with their own volumes and three or more links in different directions, apart from one special case; infinitely many cells or modes after a subtraction, for waves in two directions or with both polarisations.
- One gauge, one ordering, one set of variables. The local constraints are solved classically, before the quantisation. No statement about the full theory.
- Gowdy universes are not the generic case: the unending oscillations expected at a generic singularity are absent.
- One extension does not mean that a singularity is absent.

## Program
The proofs are by hand. `programs/checks.py` (Python 3.9 or newer with numpy, a few seconds) checks the algebra with fractions and tests the curvature formula and several inequalities numerically; the latter is a test, not a proof. New in 2.0 are exact checks of the chain for N = 2 to 6, of the products of the exponents in the other cell models, and of the operator identities in the proof of result 6. The program contains controls, false statements that it has to reject. The operator parts of the proofs are not checked by a program.

    cd programs
    ./run_and_check.sh python3 checks.py

## Changes since version 1.0
Results 5 to 7 are new, with two new sections of proofs. Theorem 4 (infinitely many extensions) is stronger: the exponentials may multiply forms in the same field variables. The other theorems of version 1.0 and their proofs are unchanged, and no statement is withdrawn.

## Status
Not peer reviewed, and nobody outside the project has checked it. The proofs have not been formalized in a proof assistant. AI tools were used for assistance in all parts of this work: finding and writing the proofs, the program, the literature search, the internal checks and the text. The author takes responsibility for the content.

## Licence
Copyright (c) 2026 Arhan Canli (Quantavane). Text: CC BY 4.0 (`LICENSE`). Programs: MIT (`LICENSE-CODE`).
