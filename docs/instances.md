# Instances and conventions

## Ising energy and spin readout

Both ensembles contain $N\geq2$ spins $s_i\in\lbrace-1,+1\rbrace$ with no external field.
The coupling matrix $J$ is symmetric with $J_{ii}=0$, and the energy is

```math
H(s)=-\sum_{i\lt j}J_{ij}s_i s_j=-\frac12s^{\mathsf T}Js.
```

Continuous solvers read a coordinate $u_i$ as $s_i=+1$ when $u_i\geq0$ and
$s_i=-1$ otherwise. The same quadratic expression evaluated on continuous
coordinates is a diagnostic; success uses discrete spins and the original
couplings, even when a solver normalizes its interaction matrix.

## Gaussian SK

For the Sherrington–Kirkpatrick ensemble, the upper-triangle couplings are
independent draws:

```math
J_{ij}\sim\mathcal N(0,1/N),\qquad i\lt j,\qquad J_{ji}=J_{ij}.
```

Individual samples are neither centered nor rescaled. No planted state or
certified ground-state energy is supplied; solver comparisons report the best
observed energy within a fixed budget.

## Wishart planted ensemble

Choose a target $t\in\lbrace-1,+1\rbrace^N$ and a positive integer constraint count $M$.
With independent standard Gaussian entries in $Z\in\mathbb R^{N\times M}$ and
the $N\times N$ identity matrix $I$, construct

```math
W=\sqrt{\frac{N}{N-1}}\left(I-\frac{tt^{\mathsf T}}{N}\right)Z,
\qquad
J_{ij}=-\frac{(WW^{\mathsf T})_{ij}}{N}\quad(i\ne j).
```

Each entry of $W$ has unit variance. In exact arithmetic, $W^{\mathsf T}t=0$,
giving

```math
H(t)=-\frac{\lVert W\rVert_F^2}{2N},
\qquad
H(s)-H(t)=\frac{\lVert W^{\mathsf T}s\rVert_2^2}{2N}\geq0,
```

where $\lVert\cdot\rVert_F$ is the Frobenius norm and $\lVert\cdot\rVert_2$ the
Euclidean norm. Thus $t$ and $-t$ are ground states. See
[Hamze et al., Section II A](https://arxiv.org/pdf/1906.00275) for the construction.
Targets are independent random signs unless supplied explicitly.

A requested constraint density $\alpha>0$ sets

```math
M=\max\!\left(1,\left\lfloor\alpha N+\frac12\right\rfloor\right).
```

The realized density is $M/N$; $M$ can also be specified directly.

## Precision and success

Instances and dynamics use float32 or float64. Search energies use float64
arithmetic on the original stored couplings. The WPE reference
$E_{\mathrm{planted}}$ is the energy of $t$ under those couplings, rather than
the analytic construction value $-\lVert W\rVert_F^2/(2N)$. Roundoff can separate
these values and perturb the planting guarantee; higher-precision measurements
cannot restore information lost during construction or evolution.

WPE success is the strict total-energy test

```math
H(s)-E_{\mathrm{planted}}<\varepsilon_E,
```

where $\varepsilon_E$ is the energy tolerance, defaulting to $10^{-7}$. It is
neither a per-spin tolerance nor an absolute-value test. Agreement with $t$ or
$-t$ is a separate diagnostic; an energy-qualified state need not match either.

First hits include initialization and remain recorded if a trajectory later
leaves the successful state. Detection occurs at every integration endpoint
for continuous solvers and at every single-spin proposal for parallel tempering,
independently of trajectory sampling. These are observed numerical states,
not continuous-time crossing estimates.

## First-hit measurements

For $B$ instances, the quantile at fraction $q\in(0,1]$ is the
$\lceil qB\rceil$-th first-hit value, without interpolation. Unresolved
quantiles remain missing at budget exhaustion; they are not replaced by the
budget or calculated from only solved instances. With unequal adaptive clocks,
an ODE-time quantile is established only when unobserved hits can no longer
change it. Integration steps, ODE time, and PT replica sweeps are distinct units;
none is wall-clock runtime. Quantile bands describe instance variation, not
confidence intervals or restart costs for a prescribed success probability.

Baseline parameter comparisons can select one configuration or pool each
instance's earliest hit across configurations. Pooling describes a parallel
portfolio and does not account for its extra computation. Selecting a
configuration on the evaluation batch does not measure performance on new
instances.

Equal seeds do not guarantee identical results across devices, precisions,
software versions, or batch shapes. See the
[instance generators](../src/dense_ising_dynamics/instances.py),
[exact instance storage](../src/dense_ising_dynamics/instance_io.py), and
[first-hit statistics](../src/dense_ising_dynamics/dynamics/_thresholds.py)
for implementation details.
