"""Smooth minimisation over the capped simplex  {0 <= x <= 1, sum(x) <= c}.

Every design problem here has this feasible set: the relaxed problem (x = w, c = k) and the subproblems of the
p-continuation (x = w^p). Two kinds of methods:

``"newton"`` (default)
    Accelerated projected gradient (FISTA with backtracking and adaptive restart; exact projection) until the active
    set settles, then a primal active-set Newton method on the free variables, which converges to machine precision.
    Only objective, gradient and Hessian blocks of the free variables are needed: with a GPU prior, all heavy linear
    algebra stays on the device, and the method's own work is O(n) per iteration plus small dense KKT solves.
any CasADi ``nlpsol`` plugin (``pip install reddomoed[casadi]``)
    with the problem's gradient and exact dense Hessian as callbacks (or ``hessian="limited-memory"``): ``"ipopt"``
    (primal-dual interior point), ``"sqpmethod"`` (SQP with an active-set QP solver, ``qpsol="qrqp"`` by default;
    also "qpoases", "highs", "daqp", ...; relaxed problem only), and others; ``"bonmin"`` with
    ``discrete=True`` solves the binary problem by branch and bound (exact for the convex relaxed objective, but
    only practical for few sensors). These run on the CPU; the objective still evaluates on its own device.

All assume a decreasing objective, so that the budget is used up at a solution (Assumption 2 of the paper).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

__all__ = ["Problem", "Solution", "minimize", "project", "METHODS"]

# Tested here: newton and ipopt on every problem, sqpmethod on the relaxed problem only (its convexification fails
# on the nonconvex continuation steps in CasADi 3.8). Any other loadable CasADi plugin name is also accepted.
METHODS = ("newton", "ipopt", "sqpmethod")


@dataclass
class Problem:
    """min f(x) s.t. 0 <= x <= 1, sum(x) <= budget, with oracles for f, its gradient and Hessian blocks."""

    n: int
    budget: float
    value_and_gradient: Callable[[np.ndarray], tuple[float, np.ndarray]]
    hessian: Callable[[np.ndarray, np.ndarray], np.ndarray]  # (x, subset) -> dense Hessian block on subset
    convex: bool = True
    counts: dict = field(default_factory=lambda: {"gradients": 0, "hessians": 0})

    def fg(self, x):
        self.counts["gradients"] += 1
        return self.value_and_gradient(x)

    def h(self, x, subset):
        self.counts["hessians"] += 1
        return self.hessian(x, subset)


@dataclass
class Solution:
    x: np.ndarray
    value: float
    method: str
    iterations: dict  # per phase
    counts: dict  # oracle calls
    status: str


def project(x, c: float) -> np.ndarray:
    """Euclidean projection onto {0 <= x <= 1, sum(x) <= c}: clip, or shift uniformly (bisection) if over budget."""
    y = np.clip(x, 0.0, 1.0)
    if y.sum() <= c:
        return y
    lo, hi = float(x.min()) - 1.0, float(x.max())
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if np.clip(x - mid, 0.0, 1.0).sum() > c:
            lo = mid
        else:
            hi = mid
        if hi - lo <= 1e-15 * max(1.0, abs(hi)):
            break
    return np.clip(x - hi, 0.0, 1.0)


def minimize(problem: Problem, x0, method: str = "newton", **options) -> Solution:
    """Minimise ``problem`` from ``x0`` (projected onto the feasible set) with ``method``: "newton", or the name of a
    CasADi ``nlpsol`` plugin ("ipopt", "sqpmethod", "feasiblesqpmethod", "bonmin", ...; options: see
    :func:`_casadi`)."""
    x0 = project(np.asarray(x0, dtype=float), problem.budget)
    if method == "newton":
        x, it1 = _fista(problem, x0, **{k: v for k, v in options.items() if k in ("maxiter", "rtol")})
        x, it2, status = _active_set(problem, x, **{k: v for k, v in options.items()
                                                    if k in ("maxsteps", "gtol", "bound")})
        iterations = {"projected_gradient": it1, "newton": it2}
    else:
        x, iterations, status = _casadi(problem, x0, method, **options)
    value, _ = problem.fg(x)
    return Solution(x, value, method, iterations, dict(problem.counts), status)


def _fista(p: Problem, x, maxiter: int = 500, rtol: float = 1e-9):
    """Accelerated projected gradient with backtracking and function-value restart, stopped when the iterates and
    the objective settle (to rtol): an approximate solution whose active set the Newton phase completes."""
    f, g = p.fg(x)
    step = 1.0 / max(float(np.abs(g).max()), 1e-300)
    y, fy, gy, theta = x, f, g, 1.0
    it = 0
    while it < maxiter:
        it += 1
        while True:
            xn = project(y - step * gy, p.budget)
            fn, gn = p.fg(xn)
            d = xn - y
            if fn <= fy + gy @ d + (d @ d) / (2.0 * step) + 1e-15 * abs(fy) or step < 1e-30:
                break
            step *= 0.5
        if fn > f:  # restart the momentum from the last iterate
            y, fy, gy, theta = x, f, g, 1.0
            continue
        theta_n = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * theta**2))
        moved, decrease = float(np.abs(xn - x).max()), f - fn
        y = project(xn + (theta - 1.0) / theta_n * (xn - x), p.budget)
        x, f, g, theta = xn, fn, gn, theta_n
        if moved < 1e-9 or decrease <= rtol * abs(f):
            break
        fy, gy = p.fg(y)
        step *= 1.5
    return x, it


def _active_set(p: Problem, x, maxsteps: int = 500, gtol: float = 1e-13, bound: float = 1e-10, mtol: float = 1e-12):
    """Primal active-set Newton method for min f(x), 0 <= x <= 1, sum(x) = c (the budget is active).

    Variables within ``bound`` of a bound start on it; variables at a bound form the working set. On the free
    variables F, the Newton step solves [H_FF 1; 1^T 0] [d; nu] = [-grad_F; 0] (H_FF + mu I with growing mu if it is
    not a descent direction, e.g. for the nonconvex continuation subproblems); steps are shortened to stay feasible
    (a blocking variable joins the working set) and backtracked; where the Newton direction would leave the box at
    once, projected steepest descent is used instead. When the step vanishes, the bound multipliers grad_i + nu are
    checked (>= 0 at 0, <= 0 at 1): the worst violator is released, or the method stops at a KKT point (the global
    minimum if f is convex).
    """
    c = p.budget
    x = _project_equal(x, c)
    at0, at1 = x <= bound, x >= 1.0 - bound
    x[at0], x[at1] = 0.0, 1.0
    inner = ~(at0 | at1)
    if inner.any():
        x[inner] = _project_equal(x[inner], c - at1.sum())
    steps, status, stuck, slow = 0, "max_steps", 0, 0
    while steps < maxsteps:
        steps += 1
        free = np.flatnonzero(~(at0 | at1))
        value, g = p.fg(x)
        d = np.zeros(0)
        if free.size > 1:
            d = _newton_direction(p.h(x, free), g[free])
        gf = g[free]
        if free.size <= 1 or np.abs(d).max() <= 1e-15 or np.ptp(gf) <= gtol * np.abs(gf).mean() or slow > 3:
            if free.size:
                nu = -float(g[free].mean())
            else:  # binary: a multiplier exists iff max_{x=1} grad <= min_{x=0} grad; test the midpoint
                nu = -0.5 * (float(g[at0].min(initial=0.0)) + float(g[at1].max(initial=0.0)))
            m0 = np.where(at0, g + nu, np.inf)
            m1 = np.where(at1, -(g + nu), np.inf)
            i0, i1 = int(np.argmin(m0)), int(np.argmin(m1))
            if min(m0[i0], m1[i1]) >= -mtol * float(np.abs(g).max()):
                status = "kkt"
                break
            if free.size <= 1:  # the budget pins a single free variable: release a pair
                at0[i0] = at1[i1] = False
            elif m0[i0] <= m1[i1]:
                at0[i0] = False
            else:
                at1[i1] = False
            continue
        xf = x[free]
        if (((xf <= 0.0) & (d < 0)) | ((xf >= 1.0) & (d > 0))).any():
            # the Newton direction leaves the box at a variable just released from a bound (an indefinite Hessian
            # can do that): projected steepest descent moves it inwards, as its multiplier says
            d = -(g[free] - g[free].mean())
        with np.errstate(divide="ignore", invalid="ignore"):
            limits = np.where(d > 0, (1.0 - xf) / d, np.where(d < 0, -xf / d, np.inf))
        block = int(np.argmin(limits))
        tmax = float(limits[block])
        t = min(1.0, tmax)
        slope = float(g[free] @ d)
        trial = x.copy()
        while t > 1e-12:
            trial[free] = np.clip(xf + t * d, 0.0, 1.0)
            if p.fg(trial)[0] <= value + 1e-4 * t * slope:
                break
            t *= 0.5
        else:
            if tmax > 1e-12:  # no decrease along a descent direction: stationary to rounding
                status = "stalled"
                break
        stuck = stuck + 1 if t <= 1e-12 else 0
        slow = slow + 1 if value - p.fg(trial)[0] <= 1e-15 * abs(value) else 0  # stagnation (rounding)
        if stuck > 3:  # no progress in several steps (cycling between a bound and the interior)
            status = "stalled"
            break
        x = trial
        if t == tmax:  # the blocking variable reached its bound
            j = free[block]
            if d[block] > 0:
                x[j], at1[j] = 1.0, True
            else:
                x[j], at0[j] = 0.0, True
    return x, steps, status


def _newton_direction(h, g):
    """Descent direction on {1^T d = 0}: (H + mu I) d + nu 1 = -g with the smallest mu >= 0 that makes it descend."""
    n = g.size
    scale = max(float(np.trace(h)) / n, 1e-300)
    ones = np.ones((n, 1))
    for mu in (1e-14 * scale, *(scale * 10.0 ** e for e in range(-8, 4))):
        kkt = np.block([[h + mu * np.eye(n), ones], [ones.T, np.zeros((1, 1))]])
        try:
            d = np.linalg.solve(kkt, np.concatenate([-g, [0.0]]))[:-1]
        except np.linalg.LinAlgError:
            continue
        if np.isfinite(d).all() and g @ d < 0 or np.abs(d).max() <= 1e-14:
            return d
    return -(g - g.mean())  # projected steepest descent


def _project_equal(x, c):
    """Projection onto {0 <= x <= 1, sum(x) = c}."""
    lo, hi = float(x.min()) - 1.0, float(x.max()) + 1.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if np.clip(x - mid, 0.0, 1.0).sum() > c:
            lo = mid
        else:
            hi = mid
    return np.clip(x - 0.5 * (lo + hi), 0.0, 1.0)


# Quiet, tolerance-driven defaults for the QP solvers of CasADi's SQP methods (any other conic plugin also works)
_QP_QUIET = {"qrqp": {"print_iter": False, "print_header": False}, "ipqp": {"print_iter": False, "print_header": False},
             "qpoases": {"printLevel": "none"}, "highs": {"highs": {"output_flag": False}},
             "osqp": {"osqp": {"verbose": False}}}


def _casadi_options(plugin, p, tol, maxiter, hessian, qpsol, time_limit, verbose):
    """CasADi options of ``plugin`` for the generic settings (unknown plugins get none: pass their own)."""
    if plugin == "ipopt":
        out = {"ipopt.sb": "yes", "ipopt.print_level": 5 if verbose else 0, "ipopt.tol": tol, "ipopt.max_iter": maxiter,
               "ipopt.hessian_approximation": hessian, "ipopt.bound_relax_factor": 0.0,
               "ipopt.honor_original_bounds": "yes"}
        return out | ({"ipopt.max_wall_time": float(time_limit)} if time_limit else {})
    if plugin in ("sqpmethod", "feasiblesqpmethod"):
        qp = qpsol or "qrqp"
        out = {"qpsol": qp, "qpsol_options": {"error_on_fail": False} | _QP_QUIET.get(qp, {}), "max_iter": maxiter,
               "tol_du": tol, "tol_pr": tol, "hessian_approximation": hessian, "print_header": verbose,
               "print_iteration": verbose, "print_status": verbose}
        # the continuation subproblems are nonconvex: keep the QP Hessians positive definite
        return out | ({} if p.convex else {"convexify_strategy": "eigen-clip"})
    if plugin == "bonmin":  # branch and bound with Ipopt on the relaxations: exact for convex objectives
        quiet = {f"{k}_log_level": 0 for k in ("bb", "nlp", "oa", "milp", "fp", "lp")}
        out = {"algorithm": "B-BB", "print_level": 0, "hessian_approximation": hessian} | ({} if verbose else quiet)
        return {"bonmin": out | ({"time_limit": float(time_limit)} if time_limit else {})}
    return {}


def _casadi(p: Problem, x0, plugin: str, *, tol: float = 1e-10, maxiter: int = 1000, hessian: str = "exact",
            qpsol: str | None = None, discrete: bool = False, time_limit: float | None = None, verbose: bool = False,
            **plugin_options):
    """Any CasADi ``nlpsol`` plugin, with the problem's gradient and (unless ``hessian="limited-memory"``) its exact
    Hessian as callbacks. ``tol``, ``maxiter``, ``hessian``, ``qpsol`` (the QP solver of the SQP methods),
    ``time_limit`` and ``verbose`` are translated for ipopt, sqpmethod, feasiblesqpmethod and bonmin; further keyword
    arguments are CasADi options of the plugin, as is (e.g. ``ipopt={"mu_strategy": "monotone"}`` is written
    ``**{"ipopt.mu_strategy": "monotone"}``). ``discrete=True`` makes all variables binary (MINLP plugins: bonmin)."""
    try:
        import casadi as ca
    except ImportError as err:
        raise ImportError(f"method={plugin!r} needs CasADi: pip install 'reddomoed[casadi]'") from err
    if not ca.has_nlpsol(plugin):
        raise ValueError(f"CasADi cannot load the nlpsol plugin {plugin!r} (madnlp needs MadNLP's libMad.so; knitro, "
                         "snopt and worhp need their own libraries)")
    n = p.n
    everything = np.arange(n)
    dense = ca.Sparsity.dense
    last = {}

    def arr(a):  # solvers may step marginally outside the box: the objective is evaluated on it
        return np.clip(np.asarray(a, dtype=float).ravel(), 0.0, 1.0)

    def at(key, fn, x):
        """fn(x), reused while x repeats: CasADi differentiates through a callback in batches of directions and
        evaluates the Hessian callback once per batch, at the same point."""
        b = x.tobytes()
        if key not in last or last[key][0] != b:
            last[key] = (b, fn(x))
        return last[key][1]

    class _Callback(ca.Callback):
        def __init__(self, name, n_in, sp_out, fn, jac=None):
            ca.Callback.__init__(self)
            self._n_in, self._sp_out, self._fn, self._jac = n_in, sp_out, fn, jac
            self.construct(name, {})

        def get_n_in(self):
            return self._n_in

        def get_n_out(self):
            return 1

        def get_sparsity_in(self, i):
            return dense(n, 1)

        def get_sparsity_out(self, i):
            return self._sp_out

        def eval(self, arg):
            return [self._fn(arr(arg[0]))]

        def has_jacobian(self):
            return self._jac is not None

        def get_jacobian(self, name, inames, onames, opts):
            x, out = ca.MX.sym("x", n), ca.MX.sym("out", *self._sp_out.shape)
            return ca.Function(name, [x, out], [self._jac(x)], inames, onames, opts)

    hess = _Callback("hessian", 2, dense(n, n), lambda x: at("h", lambda y: p.h(y, everything), x))
    grad = _Callback("gradient", 1, dense(n, 1), lambda x: at("fg", p.fg, x)[1],
                     (lambda x: hess(x, x)) if hessian == "exact" else None)
    obj = _Callback("objective", 1, dense(1, 1), lambda x: at("fg", p.fg, x)[0], lambda x: grad(x).T)
    x = ca.MX.sym("x", n)
    opts = {"print_time": verbose} | _casadi_options(plugin, p, tol, maxiter, hessian, qpsol, time_limit, verbose)
    opts |= plugin_options | ({"discrete": [True] * n} if discrete else {})
    solver = ca.nlpsol("design", plugin, {"x": x, "f": obj(x), "g": ca.sum1(x)}, opts)
    sol = solver(x0=x0, lbx=0.0, ubx=1.0, lbg=-np.inf, ubg=p.budget)
    stats = solver.stats()
    xs = arr(sol["x"])
    if discrete:
        xs = np.round(xs)
    status = str(stats.get("return_status", stats.get("success")))
    return project(xs, p.budget), {plugin: int(stats.get("iter_count", -1) or -1)}, status
