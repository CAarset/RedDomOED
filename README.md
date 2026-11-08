# RedDomOED

A-optimal sensor placement for Bayesian linear inverse problems discretised with [NGSolve](https://ngsolve.org),
with global optimality certificates. This is the code for

> C. Aarset, *Global optimality conditions for sensor placement, with extensions to binary low-rank A-optimal
> designs*, Inverse Problems **41** 065013 (2025), [doi:10.1088/1361-6420/add9bf](https://doi.org/10.1088/1361-6420/add9bf)

Priors, observation operators, low-rank factorisations and posteriors come from
[ngsrng](https://github.com/CAarset/ngsrng); `reddomoed` adds the design layer on top of them.

![Design for 24 sensors and the posterior variance in the source disk](docs/design_24.png)

## What it does

Given a Gaussian prior $\mathcal N(m_0, \mathcal C_0)$ on a finite element space and candidate sensors, each making one
or several noisy linear observations $y = Gf + \varepsilon$ with uncorrelated noise, design weights $w_k\in[0,1]$
scale the noise precision of sensor $k$. The A-optimal objective is the L2 trace of the posterior covariance,

$$J(w) = \operatorname{tr}\mathcal C_{\rm post}(w) - \operatorname{tr}\mathcal C_0
       = \operatorname{tr}(L_w^{-1}\hat C) - \operatorname{tr}\hat C, \qquad L_w = I + R\,W R^\top,$$

where ngsrng factorises the prior-preconditioned, whitened adjoint once, $F^\top = L^\top G^\top\Gamma^{-1/2} = QR$
($\mathcal C_0 = LL^\top$), and $\hat C = (LQ)^\top M (LQ)$. Only $L_w$ depends on the design: an evaluation costs one
Cholesky factorisation of the rank-sized matrix $L_w$, and gradients, Hessians and Hessian-vector products come in
closed form (Theorems 8 and 17 of the paper).

| Function | |
|---|---|
| `AOptimal(observations, sensors, noise_scale=...)` | the objective: `value`, `gradient`, `hessian`, `hessp` (both with a choice of `formula`, below), `design_value`, `restrict` (fix sensors on/off), `posterior` (an ngsrng Gaussian for any design), `variance` (exact posterior variance map), `prior_trace`; `AOptimal.from_factors(R, C_hat, ...)` for factorisations made elsewhere |
| `DenseAOptimal` | the same objective with dense full-rank formulas in the whole parameter space: a reference for tests and benchmarks |
| `solve_relaxed(J, k, method=...)` | global minimiser of $J$ over $0\le w\le1$, $\sum w\le k$, to machine precision: a lower bound for every design with $k$ sensors |
| `certify(J, w, k)` | Theorem 3: the redundant–dominant classification of the sensors and a test of global optimality |
| `p_continuation(J, k)` | binary designs by $p$-continuation from the relaxed optimum (Algorithm 1), with the dominant and redundant sensors fixed |
| `greedy(J, k)`, `random_search(J, k)` | reference designs (greedy gains of all candidates in closed form; random or exhaustive search) |
| `reddomoed.helmholtz` | the paper's Helmholtz source problem: geometry, sensor rings, forward operator, prior |
| `reddomoed.solvers` | the optimisation methods below (built-in Newton, or CasADi's solvers), for any smooth objective on the capped simplex |

Sensors with several observations (here: real and imaginary parts at several frequencies) share one weight;
`AOptimal` takes the sensor of every observation. All design linear algebra runs in float64 torch on the prior's
device, so a prior on a GPU (`device="cuda"` in ngsrng) keeps the whole pipeline there.

### Derivatives

Every derivative of $J$ is a per-sensor quadratic form of an $\ell\times\ell$ matrix. With the sensor Grams
$P_k = R_kR_k^\top$ ($R_k$: the columns of $R$ of sensor $k$), $L_w = I + \sum_k w_kP_k$, so $\partial L_w/\partial w_k
= P_k$ and, with $G = L_w^{-1}\hat CL_w^{-1}$ and $V = \sum_l v_lP_l$,

$$\frac{\partial J}{\partial w_k} = -\langle P_k, G\rangle, \qquad (Hv)_k = 2\,\langle P_k,\ L_w^{-1}VG\rangle,$$

because $\mathrm dG[v] = -(T + T^\top)$ with $T = L_w^{-1}VG$. The first is the paper's
$-\sum_{i}\lVert \hat C^{1/2}L_w^{-1}r_i\rVert^2$; the second replaces the paper's Hessian-vector product
(three products with all of $R$) by one $\ell\times\ell$ "sandwich" and one contraction. The $P_k$ do not depend on
the design, so `AOptimal` can precompute them ($n\ell(\ell+1)/2$ numbers, `gram=`): then $L_w$, the gradient and
$Hv$ cost $O(n\ell^2 + \ell^3)$, independent of the number of observations per sensor, instead of $O(m\ell^2)$
($m$ observations, $n$ sensors). `gradient(w, formula=...)` and `hessp(w, v, formula=...)` select:

| formula | gradient (with $L_w$ and its factorisation) | $Hv$ (factorisation reused) |
|---|---|---|
| `"paper"` (Theorems 8, 17) | $2\ell^2m_w + 2\ell rm + O(\ell^3)$ | $2\ell^2m + 6\ell rm$ |
| `"sandwich"` | (= paper) | $2\ell^2(m + m_v) + 4\ell^3$ |
| `"gram"` | $\approx 2n\ell^2 + 3\ell^3$ | $\approx 2n\ell^2 + 4\ell^3$ |
| `"autograd"` | reverse mode through the value | forward over reverse |
| `DenseAOptimal` (no low rank) | $O(N^3 + N^2m)$ | $O(N^3 + N^2m)$ |

(flops; $r$: rank of $\hat C$, $m_w$, $m_v$: observations of sensors with $w_k\ne0$, $v_k\ne0$; $N$: parameters.) The Gram form
trades memory bandwidth for floating-point work, so which is faster depends on the device: `gram="auto"` (default)
times both gradients once at set-up and keeps the faster. `benchmarks/derivatives.py` measures all of them, with
their accuracy against 50-digit arithmetic. On the paper's problem (332 sensors, 4648 observations, $\ell = 336$),
on a laptop CPU (milliseconds):

| | paper | sandwich | gram | autograd |
|---|---|---|---|---|
| gradient | 29 | (= paper) | 33 | 45 |
| $Hv$ | 74 | 44 | 25 | 187 |
| relative error against 50-digit arithmetic (small problem) | 1.5e-13 | 1.5e-13 | 6e-14 | 1.5e-13 |

The dense full-rank formulas (`DenseAOptimal`, synthetic problems with $N = 1500$ parameters) are 20–40 times slower
than any of these and about 100 times less accurate (1e-11): their explicit inverse of $I + BWB^\top$ loses digits.

### Solvers

Every design problem here (the relaxed problem, and each step of the $p$-continuation in the variables $z=w^p$)
minimises a smooth function over the capped simplex $\{0\le x\le 1,\ \sum x\le c\}$, with exact gradients,
Hessian blocks and Hessian-vector products evaluated on the device. `method=` in `solve_relaxed` and `p_continuation`:

- `"newton"` (default): accelerated projected gradient (FISTA with backtracking and adaptive restart, exact
  projection onto the capped simplex) until the active set settles, then a primal active-set Newton method on the
  free variables, which converges to machine precision; a safeguarded variant handles the nonconvex continuation
  steps. It needs Hessians only on the free sensors (a few dozen), so it scales to many sensors.
- any [CasADi](https://web.casadi.org) `nlpsol` plugin (`uv sync --extra casadi`), given the gradient and the
  exact dense Hessian as callbacks: `"ipopt"` ([Ipopt](https://github.com/coin-or/Ipopt), interior point;
  `hessian="limited-memory"` for very many sensors) and `"sqpmethod"` (SQP with an active-set QP solver,
  `qpsol="qrqp"`, `"qpoases"`, `"highs"` or `"daqp"`). They run on the CPU while the objective evaluates on its
  device, and `solve_relaxed` polishes their solution with the Newton phase so that the certificate holds to
  machine precision. `"sqpmethod"` solves the convex relaxed problem in a handful of iterations, but its
  convexification fails on the nonconvex continuation steps (CasADi 3.8); use `"ipopt"` there.
- exact binary designs: `reddomoed.solvers.minimize(relaxed_problem(J, k), x0, method="bonmin", discrete=True)`
  runs Bonmin's branch and bound (exact for this convex objective), practical for a few dozen sensors.

CasADi is the single external source of solvers: its wheel bundles Ipopt, the SQP methods with their QP solvers and
Bonmin, and MadNLP (interior point on NVIDIA GPUs) plugs in the same way once MadNLP's library `libMad.so` is
installed. Convex conic solvers (CVXPY with Clarabel, SCS or MOSEK, or the GPU solvers CuClarabel and cuOpt) can
solve the relaxed problem as a second-order cone program, but not the continuation, and that program's data grow
as rank² × observations. PyTorch has no established solver for bound- and linearly-constrained problems.
`benchmarks/solvers.py` compares all of these (below).

## Installation

With [uv](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/CAarset/RedDomOED && cd RedDomOED
uv sync --extra cpu     # or --extra cuda (NVIDIA GPUs) or --extra rocm (AMD GPUs); add --extra casadi, --extra plot
uv run pytest           # under a minute
```

Choose exactly one accelerator extra. Each installs PyTorch's build for that device and ngsrng's solver stack for it
(cuDSS on NVIDIA, AMG-preconditioned CG on AMD); plain `uv sync` installs PyPI's torch, the CUDA build on Linux. Under
ROCm, torch still names the GPU `device="cuda"`. `uv run python -m ngsrng.tuning show` says which extra fits the
machine and whether the installed torch matches it.

ngsrng is installed from the `main` branch of its GitHub repository (that repository must be readable with your git
credentials); `uv lock --upgrade-package ngsrng` moves the lock to its latest commit. Requires Python >= 3.11 and NGSolve >= 6.2.2608.

## Quick start

```python
import ngsrng  # first: loads torch before NGSolve
import reddomoed as oed
from reddomoed import helmholtz as hz

geometry = hz.Geometry()
mesh = geometry.mesh(maxh=0.1)
sensors = hz.ring_sensors(mesh, 50, *geometry.sensor_radii)        # 72 candidate sensors
model = hz.HelmholtzSource(mesh, order=1)                          # 7 wave numbers: 14 observations per sensor
prior = hz.prior(model.parameter_space)
observations = ngsrng.LinearObservations(prior, model.observation_matrix(sensors), noise=1.0)
sigma2 = 1e-4 * observations.data_variance().mean()           # noise standard deviation: 1% of the data's
J = oed.AOptimal(observations, model.sensor_of_row(len(sensors)), noise_scale=sigma2)

relaxed = oed.solve_relaxed(J, 6)
print(relaxed.certificate.summary())     # dominant / free / redundant sensors; globally optimal
design = oed.p_continuation(J, 6, relaxed)
print(design.sensors, design.gap)        # binary design and its distance to the lower bound
variance = J.variance(J.indicator(design.sensors))   # posterior variance map (GridFunction)
```

See `examples/quickstart.py` for the complete version and `examples/custom_problem.py` for your own prior and
observations.

## Reproducing the paper

`examples/helmholtz_paper.py` runs the experiment of Section 4: second-order elements (8139 source dofs, 21185
field dofs), 332 candidate sensors on four rings, seven wave numbers (14 observations per sensor) and budgets
$m_0 = 1,\dots,36$. For every budget it computes the relaxed optimum with its certificate, the binary design of
the p-continuation, the greedy design, and the best and worst of 1000 random designs, and compares them with the
paper's figure data in `examples/paper_data/`. The noise variance is $0.01^2$ times the mean field energy per source
dof, $\frac1n\sum_j \mathbb E\|u_j\|^2_{L^2(\Omega)}$ over all wave numbers (`HelmholtzSource.field_energy`, an
XNysTrace estimate); this normalisation depends on the mesh.

```bash
uv run python examples/helmholtz_paper.py --plot 24 --out results/paper    # about 15 minutes on a 6-core laptop
```

Objective values $\operatorname{tr}\mathcal C_{\rm post}$ from this run, with the paper's in brackets:

| $m_0$ | 1 | 3 | 6 | 12 | 24 | 35 |
|---|---|---|---|---|---|---|
| relaxed optimum $w^*$ | 0.0575 (0.0703) | 0.0532 (0.0569) | 0.0514 (0.0521) | 0.0500 (0.0488) | 0.0487 (0.0464) | 0.0481 (0.0453) |
| p-continuation $\bar w$ | 2.1629 (2.1261) | 1.2178 (1.1619) | 0.2823 (0.2540) | 0.0597 (0.0576) | 0.0491 (0.0469) | 0.0482 (0.0454) |
| best of 1000 random | 1.9663 (1.9641) | 1.0406 (1.0618) | 0.2597 (0.2171) | 0.0642 (0.0656) | 0.0540 (0.0531) | 0.0524 (0.0497) |
| greedy | 1.9663 | 1.0689 | 0.1966 | 0.0622 | 0.0500 | 0.0484 |

Most values agree to within a few percent. The remaining differences come from the mesh, which current Netgen
generates with 332 instead of 334 candidate sensors and slightly different dofs, and from the random draws. The
relaxed optima for small budgets are certified global optima here, and lie below the paper's values. For
$m_0 = 36$ the relaxed optimum has 20 dominant sensors, as in the paper. The figure at the top shows the design for
$m_0 = 24$.

## Benchmarks

Three benchmarks, meant for capable hardware. Each configuration runs in its own process and appends to a JSON file;
`--table` prints a summary. `--device cuda` is an NVIDIA GPU, or an AMD GPU with PyTorch's ROCm build.

```bash
uv sync --extra cuda --extra casadi --group bench     # AMD GPUs: --extra rocm
# the design solvers on synthetic low-rank problems of growing size: Newton, Ipopt, CasADi's SQP methods,
# Bonmin (exact binary designs, few sensors), CVXPY's conic solvers (relaxed problem only; GPU ones where installed)
uv run python benchmarks/solvers.py --device cuda cpu --sensors 30 100 300 1000 3000 --rank 100 300 --out solvers.json
# the same on the paper's problem (its factors saved by the reproduction run)
uv run python examples/helmholtz_paper.py --save-factors --budgets 1 --random-trials 10 --out results/paper
uv run python benchmarks/solvers.py --device cuda --factors results/paper/factors.npz --budget 6 24 --out paper.json
uv run python benchmarks/solvers.py --table --out solvers.json
# gradient and Hessian-vector formulas (paper, sandwich, gram, autograd, dense): speed and accuracy
uv run python benchmarks/derivatives.py --device cuda cpu --params 4000 --sensors 300 1000 3000 --out derivatives.json
uv run python benchmarks/derivatives.py --device cuda --factors results/paper/factors.npz --out derivatives.json
# the whole pipeline on the Helmholtz problem: observation matrix, factorisation, objective, solvers, baselines
uv run python benchmarks/benchmark.py --device cuda --maxh 0.03 0.02 --order 1 2 --rank exact 500 --out bench.json
```

`benchmarks/solvers.py --methods all` adds the remaining CasADi plugins and QP solvers, MadNLP (if CasADi can load
it) and the GPU conic solvers; methods that do not fit a problem (dense Hessians of very many sensors, Bonmin beyond
a few dozen sensors, conic programs with too much data) are skipped and say why.

## Citation

```bibtex
@article{Aarset2025,
  author  = {Aarset, Christian},
  title   = {Global optimality conditions for sensor placement, with extensions to binary low-rank {A}-optimal designs},
  journal = {Inverse Problems},
  volume  = {41},
  pages   = {065013},
  year    = {2025},
  doi     = {10.1088/1361-6420/add9bf},
}
```
