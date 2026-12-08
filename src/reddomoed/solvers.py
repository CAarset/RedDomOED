"""Smooth minimisation over the capped simplex  {0 <= x <= 1, sum(x) <= c}.

Every design problem here has this feasible set: the relaxed problem (x = w, c = k) and the subproblems of the
p-continuation (x = w^p). Two kinds of methods:

``"newton"`` (default)
    Accelerated projected gradient (FISTA with backtracking and adaptive restart; exact projection) until the active
    set settles, then a primal active-set Newton method, which converges to machine precision (see
    :func:`_active_set`). The budget is a constraint of the working set like the bounds, which leaves it when its
    multiplier turns negative, so objectives that need not use up the budget are covered without a special case.
    Only objective, gradient and Hessian blocks of the free variables are needed: with
    a GPU prior, all heavy linear algebra stays on the device, and the method's own work is small dense algebra on
    the free variables.
any CasADi ``nlpsol`` plugin (``pip install reddomoed[casadi]``)
    with the problem's gradient and exact dense Hessian as callbacks (or ``hessian="limited-memory"``): ``"ipopt"``
    (primal-dual interior point), ``"sqpmethod"`` (SQP with an active-set QP solver, ``qpsol="qrqp"`` by default;
    also "qpoases", "highs", "daqp", ...; relaxed problem only), and others; ``"bonmin"`` with
    ``discrete=True`` solves the binary problem by branch and bound (exact for the convex relaxed objective, but
    only practical for few sensors). These run on the CPU; the objective still evaluates on its own device.

References for ``"newton"``
    [BT09]  A. Beck, M. Teboulle, A fast iterative shrinkage-thresholding algorithm for linear inverse problems,
            SIAM J. Imaging Sci. 2 (2009) 183-202 (FISTA, with backtracking).
    [OC15]  B. O'Donoghue, E. Candes, Adaptive restart for accelerated gradient schemes, Found. Comput. Math. 15
            (2015) 715-732 (function-value restart).
    [WL15]  W. Wang, C. Lu, Projection onto the capped simplex, arXiv:1503.01002 (2015) (projection by a shift).
    [MT91]  J. J. More, G. Toraldo, On the solution of large quadratic programming problems with bound constraints,
            SIAM J. Optim. 1 (1991) 93-113 (projected gradient to identify the active face, then Newton on it).
    [Dos97] Z. Dostal, Box constrained quadratic programming with proportioning and projections, SIAM J. Optim. 7
            (1997) 871-887 (leave a face when the violated multipliers outweigh the free gradient).
    [GMW81] P. E. Gill, W. Murray, M. H. Wright, Practical Optimization, Academic Press (1981), Sect. 5.2
            (active-set methods for linearly constrained problems).
    [NW06]  J. Nocedal, S. J. Wright, Numerical Optimization, 2nd ed., Springer (2006): Sect. 16.5 (primal
            active-set method), Alg. 3.3 (Cholesky with added multiple of the identity), Sect. 3.1 (Armijo
            condition).
    [HZ05]  W. W. Hager, H. Zhang, A new conjugate gradient method with guaranteed descent and an efficient line
            search, SIAM J. Optim. 16 (2005) 170-192 (approximate Armijo condition where f is dominated by rounding).
    [Ste83] T. Steihaug, The conjugate gradient method and trust regions in large scale optimization, SIAM J.
            Numer. Anal. 20 (1983) 626-637 (benchmarked against, not used).
    [LM99]  C.-J. Lin, J. J. More, Newton's method for large bound-constrained optimization problems, SIAM J. Optim.
            9 (1999) 1100-1127 (TRON; benchmarked against, not used).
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
    """Euclidean projection onto {0 <= x <= 1, sum(x) <= c}: clip, or clip(x - tau) with the shift tau >= 0 found by
    bisection if over budget (the KKT conditions of the projection; [WL15] find tau by sorting instead)."""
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
                                                    if k in ("maxsteps", "tol", "bound")})
        iterations = {"projected_gradient": it1, "newton": it2}
    else:
        x, iterations, status = _casadi(problem, x0, method, **options)
    value, _ = problem.fg(x)
    return Solution(x, value, method, iterations, dict(problem.counts), status)


def _fista(p: Problem, x, maxiter: int = 500, rtol: float = 1e-9):
    """Accelerated projected gradient with backtracking [BT09] and function-value restart [OC15], stopped when the
    iterates and the objective settle (to rtol): an approximate solution whose active set the Newton phase completes
    (the two-phase structure of [MT91]). The step grows by 1.5 after every accepted step (a heuristic: [BT09]'s
    backtracking only shrinks it)."""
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


def _active_set(p: Problem, x, maxsteps: int | None = None, tol: float = 1e-12, bound: float = 1e-10):
    """Primal active-set Newton method for min f(x), 0 <= x <= 1, sum(x) <= c.

    The working set holds bounds (x_i = 0 or 1) and possibly the budget (sum(x) = c); on the free variables F, steps
    solve the equality-constrained Newton problem of the face. Variables within ``bound`` of a bound start on it, and
    the budget starts in the working set if it is active to that tolerance. A step that reaches a constraint (a
    bound, or the budget if it is not in the working set) adds it. If it reaches it within rounding (a degenerate
    step, of length 0 or changing x by at most eps, e.g. for a weight left at 1e-16 by an earlier step), it only adds
    the constraint, without a line search, which could not resolve the step. With no free variable, the budget is
    linearly dependent on the bounds and leaves the working set.

    At each iterate, nu = -mean(grad_F) is the budget multiplier (nu = 0 if the budget is not in the working set),
    phi = grad_F + nu the residual on the face, and grad_i + nu the multiplier of a bound (>= 0 at 0, <= 0 at 1;
    nu >= 0 for the budget). The method stops at a KKT point when every residual and multiplier violation is at most
    ``tol`` max|grad| (invariant under scaling of f); otherwise, if the largest violation exceeds max|phi|, the
    violated constraint leaves the working set and a steepest descent step on the new face follows, from the Cauchy
    point (proportioning [Dos97]: as the violation exceeds max|phi|, this step moves the released constraint
    inwards, which a Newton step need not do when the reduced Hessian is nearly singular, e.g. for nearly identical
    sensors, and which rules out cycling); otherwise a Newton step is taken on the face: the
    reduced Hessian Z^T H_FF Z (Z an orthonormal basis of {1^T d = 0} if the budget is in the working set) is made
    positive definite by adding tau I [NW06, Alg. 3.3], and the step is backtracked [NW06, Sect. 3.1] from
    min(1, longest feasible step). Where the change of f is below 1e-6 |f|, function values are dominated by rounding
    and the Armijo condition is replaced by the approximate Armijo condition of [HZ05] plus a decrease of the
    residual on the face, both decided by gradients, which stay accurate there.

    This is the primal active-set method of [NW06, Sect. 16.5] and [GMW81, Sect. 5.2] for a nonlinear objective.
    On the elastic and synthetic benchmarks it needed fewer gradients and Hessians than a trust-region variant with
    Steihaug's CG [Ste83] and TRON's radius update [LM99], which also stalled above the tolerance where the gradient
    differences reach rounding.

    The method stops with status "kkt" (a global minimum if f is convex), "stalled" (no step changes x by more than
    rounding: stationary to working precision but not to ``tol``), or "max_steps" (default 100 + 2n).
    """
    c = float(p.budget)
    maxsteps = 100 + 2 * p.n if maxsteps is None else maxsteps
    x = project(np.asarray(x, dtype=float).copy(), c)
    at0, at1 = x <= bound, x >= 1.0 - bound
    x[at0], x[at1] = 0.0, 1.0
    inner = ~(at0 | at1)
    budget = bool(c - x.sum() <= bound * max(c, 1.0))
    if (budget or x.sum() > c) and inner.any():
        x[inner] = _project_equal(x[inner], min(max(c - at1.sum(), 0.0), inner.sum()))
    steps, status, proportioning = 0, "max_steps", False
    while steps < maxsteps:
        steps += 1
        free = np.flatnonzero(~(at0 | at1))
        on = budget and free.size > 0  # with no free variable the budget depends on the bounds
        f, g = p.fg(x)
        gf = g[free]
        nu = -float(gf.mean()) if on else 0.0
        res = float(np.abs(gf + nu).max(initial=0.0))
        mult = g + nu
        viol = np.where(at0, -mult, np.where(at1, mult, -np.inf))
        i = int(np.argmax(viol))
        worst = max(float(viol[i]), -nu if on else -np.inf, 0.0)
        if max(res, worst) <= tol * max(float(np.abs(g).max()), np.finfo(float).tiny):
            status = "kkt"
            break
        if worst > res:  # leave the face through the most violated constraint
            if on and -nu >= viol[i]:
                budget = False
            elif at0[i]:
                at0[i] = False
            else:
                at1[i] = False
            proportioning = True
            continue
        h = p.h(x, free)
        if proportioning:  # steepest descent on the new face: moves the released constraint inwards
            d = -(gf - gf.mean()) if on else -gf
            curv = float(d @ h @ d)
            t0 = float(d @ d) / curv if curv > 0.0 else np.inf  # the Cauchy point along d
        else:
            d, t0 = _modified_newton(h, gf, on), 1.0
        newton, proportioning = not proportioning, False
        xf = x[free]
        with np.errstate(divide="ignore", invalid="ignore"):
            limits = np.where(d > 0, (1.0 - xf) / d, np.where(d < 0, -xf / d, np.inf))
        j = int(np.argmin(limits))
        tmax, blocker = float(limits[j]), free[j]
        if not budget and d.sum() > 0 and (c - x.sum()) / d.sum() < tmax:
            tmax, blocker = (c - x.sum()) / d.sum(), -1
        tmax = max(tmax, 0.0)
        if tmax <= t0 and not _resolution(x, d, tmax):  # degenerate: the constraint is reached within rounding
            t = tmax
        else:
            t = _armijo(p, x, free, f, gf, d, min(t0, tmax), tmax, on, newton)
        if t is None:
            status = "stalled"
            break
        if t > 0.0:
            x = x.copy()
            x[free] = np.clip(xf + t * d, 0.0, 1.0)
            if on:  # keep sum(x) = c exactly
                x[free] = np.clip(x[free] + (c - x.sum()) / free.size, 0.0, 1.0)
        if t == tmax:
            if blocker < 0:
                budget = True
            elif d[j] > 0:
                x[blocker], at1[blocker] = 1.0, True
            else:
                x[blocker], at0[blocker] = 0.0, True
    return x, steps, status


ARMIJO = 1e-4  # sufficient decrease parameter [NW06, Sect. 3.1]
HZ_EPS = 1e-6  # relative decrease below which function values are replaced by gradients [HZ05]


def _resolution(x, d, t) -> bool:
    """The step t d still changes x (in [0, 1]) by more than rounding."""
    return t * float(np.abs(d).max(initial=0.0)) > np.finfo(float).eps


def _armijo(p, x, free, f, gf, d, t, tmax, on, newton=True):
    """Backtracking from t (blocked if t = tmax, the longest feasible step). While the change of f
    exceeds HZ_EPS |f|: the Armijo condition. Below that, where function values are dominated by rounding [HZ05]:
    their approximate Armijo condition phi'(t) <= (2 ARMIJO - 1) phi'(0), and, for a ``newton`` step that is not
    blocked, a decrease of the residual on the face (which a Newton step guarantees there and which fails at the
    rounding floor). A proportioning step (steepest descent to the Cauchy point) need not decrease the max-norm of
    the residual, and is accepted on the approximate Armijo condition alone. None if no step changes x by more than
    rounding."""
    slope = float(gf @ d)
    if not slope < 0.0:
        return None
    face = (lambda v: v - v.mean()) if on else (lambda v: v)
    res = float(np.abs(face(gf)).max())
    blocked = t == tmax
    trial = x.copy()
    while _resolution(x, d, t):
        trial[free] = np.clip(x[free] + t * d, 0.0, 1.0)
        ft, gt = p.fg(trial)
        if abs(ft - f) > HZ_EPS * abs(f):
            if ft <= f + ARMIJO * t * slope:
                return t
        elif float(gt[free] @ d) <= (2.0 * ARMIJO - 1.0) * slope and (
                blocked or not newton or float(np.abs(face(gt[free])).max()) < res):
            return t
        t, blocked = 0.5 * t, False
    return None


def _null_basis(n: int) -> np.ndarray:
    """Orthonormal basis of {d in R^n : sum(d) = 0}: the Householder reflector mapping 1 to -sqrt(n) e_1, without its
    first column."""
    v = np.ones(n)
    v[0] += np.sqrt(n)
    return (np.eye(n) - (2.0 / (v @ v)) * np.outer(v, v))[:, 1:]


def _modified_newton(h, g, on: bool):
    """Newton direction on the face: (Z^T H Z + tau I) d_Z = -Z^T g, d = Z d_Z, with the smallest tau of [NW06,
    Alg. 3.3] for which the Cholesky factorisation exists (beta = sqrt(eps) max|diag|)."""
    z = _null_basis(g.size) if on else None
    if z is not None:
        h, g = z.T @ h @ z, z.T @ g
    if g.size == 0:
        return np.zeros(0 if z is None else z.shape[0])
    diag = np.diag(h)
    beta = np.sqrt(np.finfo(float).eps) * max(float(np.abs(diag).max()), np.finfo(float).tiny)
    tau = 0.0 if diag.min() > 0.0 else beta - float(diag.min())
    eye = np.eye(g.size)
    while True:
        try:
            chol = np.linalg.cholesky(h + tau * eye)
            break
        except np.linalg.LinAlgError:
            tau = max(2.0 * tau, beta)
    d = -np.linalg.solve(chol.T, np.linalg.solve(chol, g))
    return d if z is None else z @ d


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
