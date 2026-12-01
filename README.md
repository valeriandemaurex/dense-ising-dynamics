# Dense Ising Dynamics

Research code accompanying **Efficient ground-state search of fully connected
spin glasses with memcomputing**, by Valerian Demaurex, Chesson Sipling, and
Massimiliano Di Ventra.

The project implements batched PyTorch simulations of spin-memory dynamics,
with parallel tempering, discrete simulated bifurcation, and cubic chaotic
amplitude control for comparison. The paper studies the Wishart planted
ensemble (WPE); Gaussian Sherrington–Kirkpatrick (SK) instances are also supported.
Computation runs on CPU or CUDA, with float32 or float64 evolution.

## Scientific reference

- [Instances and conventions](docs/instances.md): Ising energy, WPE and SK
  construction, and success measurements.
- [Spin-memory dynamics](docs/baseline-spin-memory.md): bounded spins and
  memories, numerical integration, and observables.
- [Parallel tempering](docs/parallel-tempering.md): Metropolis updates,
  replica exchanges, and temperature ladders.
- [Discrete simulated bifurcation](docs/simulated-bifurcation.md): oscillator
  equations, annealing, and inelastic walls.
- [Cubic CAC](docs/cac.md): amplitude dynamics and multiplicative control.

The [source package](src/dense_ising_dynamics) contains the scientific methods;
[scripts](scripts) contain experiment settings and entry points. Script `SETTINGS`
and `--help` describe configuration. Script presets differ from generic library
defaults and are not a complete recipe for regenerating every paper figure.

## Installation

Requires Python 3.11–3.13 and uv:

```bash
git clone https://github.com/valeriandemaurex/dense-ising-dynamics.git
cd dense-ising-dynamics
uv sync --locked
```
