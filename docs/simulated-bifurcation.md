# Discrete simulated bifurcation

Discrete simulated bifurcation (dSB) follows
[Goto et al.](https://doi.org/10.1126/sciadv.abe7953), with the update ordering
and endpoint-inclusive pump used by
[MindQuantum](https://github.com/mindspore-ai/mindquantum/blob/master/mindquantum/algorithm/qaia/SB.py).
The solver performs repeated anneals with a linear pump and inelastic walls.

## Equations

For $N$ spins with symmetric, zero-diagonal couplings $J$, continuous positions
$x_i$, momenta $y_i$, and pump $a$, the interior equations are

```math
\dot x_i=y_i,\qquad
\dot y_i=-(1-a)x_i+c_0\sum_j J_{ij}\mathrm{sgn}(x_j).
```

Dots denote derivatives in solver time; $i,j$ index spins. Detuning is fixed
to one. *Discrete* refers to the signed positions in the coupling force;
positions and momenta remain continuous. The positive dimensionless gain $g$
(`coupling_gain`) sets the coupling coefficient $c_0$ through the
off-diagonal root-mean-square coupling $J_{\mathrm{rms}}$:

```math
J_{\mathrm{rms}}=\sqrt{\frac{\sum_{i\ne j}J_{ij}^{2}}{N(N-1)}},
\qquad c_0=\frac{g}{J_{\mathrm{rms}}\sqrt N}.
```

Normalization is computed per instance in float64, without subtracting the
coupling mean. Zero matrices are rejected. Positive uniform rescaling of $J$
preserves trajectories up to roundoff; measured energies use the original
couplings.

## Numerical protocol

An anneal of $L>1$ updates uses $a_k=k/(L-1)$ for update index
$k=0,\ldots,L-1$; a one-update anneal uses zero pump. With fixed positive
step $\Delta t$ (`dt`), first compute the kicked momentum $v_i$ and drifted
position $z_i$:

```math
v_i=y_i^k+\Delta t\left[-(1-a_k)x_i^k+
 c_0\sum_jJ_{ij}\mathrm{sgn}(x_j^k)\right],
\qquad z_i=x_i^k+\Delta t\,v_i.
```

Then apply the inelastic walls:

```math
(x_i^{k+1},y_i^{k+1})=
\begin{cases}
(\mathrm{sgn}(z_i),0),& |z_i|>1,\\
(z_i,v_i),& |z_i|\leq1.
\end{cases}
```

The position uses the newly updated momentum. Equality at a wall does not
reset momentum. The force uses mathematical sign, with $\mathrm{sgn}(0)=0$;
binary readout instead maps zero to $+1$. Nonfinite intermediate positions
and momenta are detected before applying walls. These or nonfinite measured
energies are numerical failures: study/scaling runs raise an error, and
tuning excludes the entire candidate regardless of earlier successes.

Every attempt independently initializes positions and momenta uniformly in
$[-0.1,0.1]$; configurations share random starts by attempt ordinal.
`restart_interval=L` sets both the ramp length and reset interval. Resets
redraw both variables and return the pump to zero, preserving couplings,
best energies, and first hits.

Budgets count cumulative updates. A final partial anneal retains its original
ramp rate, with no reset at the cap. `restart_interval=None` gives one complete
anneal across the budget; zero budget measures initialization only.
Measurements occur at initialization, every update, and each reset; see the
shared [energy and success conventions](instances.md).

## Tuning and implementation

Optuna tunes gain and anneal length at one size while holding the time step
fixed. WPE prioritizes solved count, then mean first-hit steps among solved
instances; SK minimizes mean best energy per spin. Finalists are selected on
separate validation instances; an independent benchmark batch is still needed.
Study/scaling script settings contain the
selected benchmark parameters and differ from library defaults.

See the [model](../src/dense_ising_dynamics/simulated_bifurcation/model.py),
[study](../scripts/simulated_bifurcation/run_sb_study.py),
[scaling](../scripts/simulated_bifurcation/run_sb_scaling.py), and
[tuning](../scripts/simulated_bifurcation/run_sb_tuning.py) implementations.
