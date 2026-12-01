# Parallel tempering

Parallel tempering (PT) evolves $R\geq2$ replicas of each $N$-spin Ising instance
at different temperatures. Exchanges let configurations move between cold, low-energy regions
and hotter regions where barriers are easier to cross. All instances share a
temperature ladder but have independent replicas. See [instances and
conventions](instances.md) for the Hamiltonian and success criterion.

## Metropolis updates and exchanges

For spins $s_i\in\lbrace-1,+1\rbrace$, coupling matrix $J$, and local fields $h=Js$, a
proposed spin flip at temperature $T>0$ has energy change and acceptance probability

```math
\Delta E_i=2s_i h_i,
\qquad
P_{\mathrm{accept}}=\min\left(1,e^{-\Delta E_i/T}\right).
```

Initial spins are independent, uniformly random signs unless supplied explicitly.
One **PT step** attempts each of the $N$ spins once in every replica, sequentially
within each replica. The default order is fixed; random order uses a fresh
permutation each step, shared across replicas and instances. Fields update after
each accepted flip and are recomputed at step boundaries.

An exchange phase follows every `swap_interval` steps, alternating disjoint even
and odd neighboring temperature pairs. For slots $r$ and $r+1$, with current
energies $E_r$ and $E_{r+1}$ and inverse temperatures $\beta_r=1/T_r$,

```math
P_{\mathrm{swap}}=\min\left(1,
\exp\left[(\beta_r-\beta_{r+1})(E_r-E_{r+1})\right]\right).
```

With two replicas the sole pair is attempted at every exchange phase. The
even–odd schedule follows [Syed et al.](https://arxiv.org/abs/1905.02939).

The budget counts PT steps; reported first-hit work counts **replica-sweeps per
instance**, equal to $R$ times the enclosing PT step. Initialization has time
zero. Every state visited after an individual spin proposal is measured, so a
solution reached and left within one sweep is retained. Local updates use the
coupling dtype; energy measurements and exchanges use float64 arithmetic on the
original couplings. These work counts are not wall-clock times.

## Temperature ladders

Slots run from cold to hot, indexed by $r=0,\ldots,R-1$. With
$u_r=r/(R-1)$ and endpoints $0<T_{\min}<T_{\max}$, the available initial ladders are

```math
\begin{aligned}
\text{geometric:}\quad &T_r=T_{\min}(T_{\max}/T_{\min})^{u_r},\\
\text{linear temperature:}\quad &T_r=(1-u_r)T_{\min}+u_rT_{\max},\\
\text{linear inverse temperature:}\quad
&T_r=\left[(1-u_r)/T_{\min}+u_r/T_{\max}\right]^{-1}.
\end{aligned}
```

A fixed ladder uses these temperatures directly. Adaptive calibration adjusts
only the interior temperatures, keeping the endpoints and replica count fixed.

## Shared-ladder calibration

Calibration uses independently generated training instances of the same ensemble,
size, and density as production. Each round reuses the training couplings but
starts with fresh random spins. Feedback excludes a configurable initial settling
period; transport labels restart at that boundary.

A walker is labelled by the endpoint it most recently visited. For training
instance $b$ and slot $r$, let $f_{b,r}$ be the fraction of labelled observations
whose last endpoint was cold. Walkers that have reached neither endpoint are
excluded. With $B_{\mathrm{train}}$ instances, the feedback and target flows are

```math
\bar f_r=\frac{1}{B_{\mathrm{train}}}\sum_b f_{b,r},
\qquad f_r^*=1-\frac{r}{R-1}.
```

Unweighted, non-increasing least-squares isotonic regression smooths $\bar f_r$
to $\tilde f_r$, retaining endpoint values 1 and 0. The next ladder places its
interior temperatures at cumulative-mass quantiles $r/(R-1)$ of the density

```math
\rho(T)=C\frac{\sqrt{\tilde f_r-\tilde f_{r+1}}}{T_{r+1}-T_r},
\qquad T\in[T_r,T_{r+1}],
```

where $C$ normalizes the total mass to one. This adapts the
[feedback method](https://arxiv.org/abs/cond-mat/0602085) to equally weighted
instance flows. It is a heuristic for learning a shared ladder.

Every round measures its current ladder and attempts a proposal, including the
final round. `latest_proposal` (default) uses the latest valid proposal, which
may be unmeasured. `best_measured` instead selects the measured ladder with the
smallest raw flow error $[R^{-1}\sum_r(\bar f_r-f_r^*)^2]^{1/2}$; ties retain the
earlier ladder. If any instance/slot lacks labelled observations, that round
contributes neither a proposal nor a selection score. If no round provides valid
feedback, the initial ladder is retained.

A round trip runs cold–hot–cold; unfinished trips do not enter duration means.
Finite-window flow and completed trips do not establish equilibration or faster
optimization. Production starts independently, and calibration work is reported
separately from production first-hit work.

See the [solver and calibration implementation](../src/dense_ising_dynamics/parallel_tempering/)
and [experiment scripts](../scripts/parallel_tempering/) for settings and diagnostics.
