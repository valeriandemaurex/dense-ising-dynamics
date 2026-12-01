# Baseline spin-memory dynamics

This memcomputing-inspired system evolves continuous spins and bounded memories
on dense zero-field Ising instances. It is a baseline for studying dynamics and
solver comparisons. The [instance conventions](instances.md) define the discrete
spin readout, Ising energy, and success measurements used across methods.

## Equations and parameters

For $N$ spins, let $J$ be the symmetric coupling matrix with $J_{ii}=0$,
$s_i\in[-1,1]$ the continuous spins, and $x_{ij}=x_{ji}\in[0,1]$ the memories,
with $x_{ii}=0$. Define $q_{ij}=\mathrm{sign}(J_{ij})$. Away from the
bounds, the derivatives with respect to ODE time are

```math
\dot s_i=F_i=
\sum_{j\ne i}J_{ij}(1-\chi x_{ij})s_j
-\kappa N^{-\zeta}s_i\sum_{j\ne i}|J_{ij}|x_{ij},
```

```math
\dot x_{ij}=G_{ij}=
\gamma N^{-\eta}\left(q_{ij}s_i s_j-\delta N^{-\rho}\right),
\qquad i\ne j.
```

| Parameter | Meaning | Constraint |
| --- | --- | --- |
| $\chi$ | Memory modulation of the interaction field | $\chi\leq1$ |
| $\kappa$ | Strength of memory-dependent damping | $\kappa\geq0$ |
| $\gamma$ | Memory evolution rate | $\gamma\geq0$ |
| $\delta$ | Satisfaction-threshold coefficient | $-1\leq\delta N^{-\rho}\leq1$ |
| $\zeta$ | Size exponent of damping | Any finite value |
| $\eta$ | Size exponent of the memory rate | Any finite value |
| $\rho$ | Size exponent of the satisfaction threshold | Any finite value |

All parameters and their size-scaled values must be finite. The threshold
constraint applies at every simulated size; $\delta$ itself may exceed one.
For example, $\rho=0$ gives a constant threshold and $\rho=1/2$ gives
$\delta/\sqrt N$.

For $\gamma>0$, memories grow when the satisfaction score $q_{ij}s_i s_j$ exceeds
the threshold and shrink below it. Positive $\chi$ weakens remembered interactions;
negative $\chi$ strengthens them. The damping term pulls spin amplitudes toward zero.
At each bound, outward motion is suppressed while inward motion remains active;
the memory diagonal stays zero. These dynamics do not guarantee monotonic
Ising-energy descent or convergence to a ground state.

Unless initial states are supplied, spins are independently uniform in $[-1,1]$
and memories are zero. Configurations of the same instance share their initial
spins and couplings. See the [model implementation](../src/dense_ising_dynamics/dynamics/_model.py)
for parameter and state definitions.

## Numerical integration

Fixed Euler uses a positive step $\Delta t$. Adaptive Euler chooses a separate
step for each configuration $c$ and instance $b$:

```math
\Delta t_{cb}=
\mathrm{clip}\left(
\frac{h_0N^{-\nu}}{\max_i|\widetilde F_{cbi}|+\epsilon},
\Delta t_{\min},\Delta t_{\max}\right).
```

Here $\widetilde F$ is the spin derivative after suppressing outward motion,
$h_0>0$ sets the step scale, $\nu$ controls its size dependence, and
$\epsilon>0$ regularizes the denominator. The positive limits satisfy
$\Delta t_{\min}\leq\Delta t_{\max}$; these scalar settings are shared across
trajectories. Only the numerator is size-scaled. This controller ignores memory
rates and provides neither a truncation-error estimate nor a stability guarantee.

Both methods evaluate spin and memory derivatives at the same pre-update state,
advance both variables with the same step, and clip to their bounds. Evolution
uses the couplings' float32 or float64 precision. When measured, ODE time sums
the actual steps in float64, so adaptive trajectories need not share a time grid.
See the [Euler implementation](../src/dense_ising_dynamics/dynamics/_integrators.py).

## Scientific observables

A recorded flip is a change of discrete spin sign between consecutive numerical
states, timestamped at the new state's ODE time. It does not locate an exact
continuous zero crossing. Burn-in excludes the first chosen number of
transitions without resetting time. WPE recording ends at each instance's first
success, including that step's flips; unsolved instances stop at the run endpoint.
Gaussian SK recordings use the full budget. Observation windows are therefore
not generally equal-duration samples. The [flip recorder](../src/dense_ising_dynamics/dynamics/_flips.py)
describes the recording conventions.

For avalanche analysis, work within each instance's trajectory: pair each flip's
wait to the next same-spin flip with its wait to the next different-spin flip,
retaining pairs only when both are observed.
Simultaneous different-spin flips have zero wait. Pool pairs at each size and
choose the smallest maximizer

```math
w=\arg\max_{u\in\mathcal T}
\left[F_{\mathrm{other}}(u)-F_{\mathrm{same}}(u)\right],
```

Here $F_{\mathrm{other}}(u)$ and $F_{\mathrm{same}}(u)$ are the fractions of paired
waits at most $u$; $\mathcal T$ contains observed waits. No pairs or no positive
separation leaves the window unresolved. Within each instance, connect
**different-spin** flips separated by at most $w$; connected components are
avalanches. Size counts distinct spins, including singleton components. Transitive
links can make duration exceed $w$, and observation-boundary components are
retained. See the [avalanche definitions](../src/dense_ising_dynamics/activity/avalanches.py).

Post-solution occupancy instead continues WPE trajectories through the full
budget. Let $t_k$ be the ODE time at step $k$, $h$ the first successful step,
$K$ the final step, and $I_k$ indicate energy success at state $k$. The fraction is

```math
f=\frac{\sum_{k=h}^{K-1}(t_{k+1}-t_k)I_k}{t_K-t_h}.
```

Intervals use their left endpoint; replacing durations by unit weights gives
step occupancy. Positive follow-up is required: unsolved instances and hits only
at the final endpoint have undefined occupancy. The instance mean weights each
defined fraction equally; pooled occupancy weights by follow-up duration.
These are finite-budget, solve-conditioned measurements, not equilibrium estimates.
The [occupancy recorder](../src/dense_ising_dynamics/dynamics/_occupancy.py) and
[summary calculations](../src/dense_ising_dynamics/study/occupancy.py) define
state identities, visits, returns, and parity statistics.
