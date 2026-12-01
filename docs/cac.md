# Constant-coefficient cubic CAC

This solver uses the cubic chaotic amplitude control (CAC) equations of
[Leleu et al.](https://arxiv.org/html/1810.12565), with constant coefficients
and repeated fresh starts. The original benchmark's adaptive pump, target,
and control-rescaling rules are outside this model.

## Equations

For $N$ spins with symmetric, zero-diagonal couplings $J$, each spin has a
continuous amplitude $x_i\in\mathbb R$ and positive control $e_i$:

```math
\dot x_i=(p-1)x_i-x_i^3+g e_i\sum_j K_{ij}x_j,
\qquad
\dot e_i=\beta(A-x_i^2)e_i.
```

Dots denote derivatives in solver time; $i,j$ index spins. The coefficients
are linear gain $p$ (`pump`), coupling gain $g>0$ (`coupling_gain`), squared
target amplitude $A>0$ (`target_squared_amplitude`), and control adaptation
rate $\beta>0$ (`control_rate`). At a fixed point with positive controls,
$|x_i|=\sqrt A$. Controls grow below this amplitude and shrink above it.

The normalized coupling matrix $K$ uses the off-diagonal root-mean-square
coupling $J_{\mathrm{rms}}$, measured separately for each instance:

```math
J_{\mathrm{rms}}=
\sqrt{\frac{\sum_{i\ne j}J_{ij}^2}{N(N-1)}},
\qquad K=\frac{J}{J_{\mathrm{rms}}\sqrt N}.
```

This is the same normalization as [dSB](simulated-bifurcation.md), computed
in float64 without subtracting the coupling mean. Zero matrices are rejected.
Positive uniform rescaling of $J$ preserves trajectories up to roundoff;
energies still use the original couplings. Normalization does not guarantee
parameter transfer between ensembles or sizes. For $p>1+A$, controls can decay
toward zero near the uncoupled equilibria, weakening interaction feedback.

## Numerical protocol

Fixed-step forward Euler evaluates both derivatives at the same old state,
then advances both variables by step $h>0$ (`dt`, default $0.05$). Each fresh
attempt independently draws $x_i\sim\mathcal N(0,s^2)$ and sets $e_i=1$;
the initialization standard deviation $s$ defaults to $10^{-4}$.
Configurations share random starts by attempt ordinal.

Amplitudes are unbounded and controls are neither clipped nor rescaled.
Although the continuous equations preserve positive controls, Euler violates
positivity when $1+h\beta(A-x_i^2)\leq0$. Nonpositive controls or nonfinite
states/energies are numerical failures: study/scaling runs raise an error,
and tuning excludes the entire candidate regardless of earlier successes.
Failures do not trigger automatic restarts or repairs.

`restart_interval=L` resets amplitudes and controls every $L$ updates while
preserving coefficients, couplings, best energies, and first hits. `None`
gives uninterrupted dynamics. Budgets count cumulative updates; the last
attempt is truncated without a reset at the cap. A zero budget measures only
initialization.

Binary readout maps $x_i\geq0$ to $+1$ and $x_i<0$ to $-1$. Measurements occur
at initialization, every update, and each reset; see the shared
[energy and success conventions](instances.md).

## Tuning and implementation

Optuna tunes the four coefficients and restart interval at one size, with
time step and initialization width fixed. WPE prioritizes solved count, then
mean first-hit steps among solved instances; SK minimizes mean best energy per
spin. Finalists are selected on separate validation instances; an independent
benchmark batch is still needed.
Study/scaling script settings contain the selected benchmark parameters and
differ from library defaults.

See the [model](../src/dense_ising_dynamics/cac/model.py),
[study](../scripts/cac/run_cac_study.py),
[scaling](../scripts/cac/run_cac_scaling.py), and
[tuning](../scripts/cac/run_cac_tuning.py) implementations.
