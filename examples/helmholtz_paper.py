"""The numerical experiment of the paper (Section 4): sensor placement for the Helmholtz inverse source problem.

    uv run python examples/helmholtz_paper.py --out results/paper            # P2, as in the paper (hours on a laptop)
    uv run python examples/helmholtz_paper.py --order 1 --budgets 1 6 24     # quicker
    uv run python examples/helmholtz_paper.py --device cuda --rank 600       # prior and design algebra on a GPU
    uv run python examples/helmholtz_paper.py --method ipopt                 # Ipopt (CasADi) instead of Newton

The noise is uncorrelated with variance 0.01^2 times the mean field energy per parameter dof, (1/n) sum_j E|u_j|^2
over the whole domain and all wave numbers (``--noise data``: relative to the mean prior variance of the data
instead; at this resolution that is about 100 times more noise).

For every budget k: the relaxed optimum w* with its redundant-dominant classification (Theorem 3), the binary design
of the p-continuation (Algorithm 1), and the best and worst of 1000 random designs (all designs if fewer). Results
go to ``<out>/aoptimalities.csv`` (columns as the paper's figure data: targets, w0, w, randommin, randommax, plus
greedy) and ``<out>/results.json``; the script ends by comparing with ``examples/paper_data``. Agreement with the
paper is close but not exact: the mesh comes from the installed Netgen version (the paper had 334 candidate sensors
and 21409 state dofs; current Netgen gives 332 and slightly different dofs).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import time
from pathlib import Path

os.environ.setdefault("NGSRNG_QUIET", "1")

import ngsrng  # noqa: E402, I001  (before NGSolve)
import numpy as np  # noqa: E402

import reddomoed as oed  # noqa: E402
from reddomoed import helmholtz as hz  # noqa: E402

DATA = Path(__file__).parent / "paper_data"


def budgets(spec):
    out = []
    for s in spec:
        a, _, b = s.partition("-")
        out += list(range(int(a), int(b) + 1)) if b else [int(a)]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--order", type=int, default=2)
    ap.add_argument("--maxh", type=float, default=0.03)
    ap.add_argument("--refine-source", type=int, default=1)
    ap.add_argument("--sensors", type=int, default=300, help="minimum number of candidate sensors (rings)")
    ap.add_argument("--robin", default="auto", help="'auto' (rho = sqrt(alpha beta)/1.42), a number, or 'none'")
    ap.add_argument("--noise", choices=["field", "data"], default="field",
                    help="noise variance relative to the mean field energy per parameter dof, (1/n) sum_j E|u_j|^2 "
                         "(the paper), or to the mean prior variance of the data")
    ap.add_argument("--noise-level", type=float, default=1e-4, help="the factor (0.01^2: 1%% in standard deviation)")
    ap.add_argument("--rank", default="600", help="'exact', or the rank of a randomised factorisation")
    ap.add_argument("--power-iterations", type=int, default=2)
    ap.add_argument("--rtol", type=float, default=1e-10, help="drop factorisation directions below rtol * largest")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--method", default="newton", help="design solver: newton, or ipopt (CasADi)")
    ap.add_argument("--save-factors", action="store_true",
                    help="save the objective's factors to <out>/factors.npz (for benchmarks/solvers.py --factors)")
    ap.add_argument("--observations", help="cached observation matrix (.npy, as saved by an earlier run) to reuse")
    ap.add_argument("--budgets", nargs="+", default=["1-36"], help="e.g. 1-36, or 1 6 24")
    ap.add_argument("--random-trials", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=199)
    ap.add_argument("--out", default="results/paper")
    ap.add_argument("--plot", type=int, default=None, metavar="K",
                    help="save a figure of the design for budget K and its posterior variance (needs matplotlib)")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    log = {"args": vars(args), "times": {}, "budgets": {}}

    def stage(name, t0):
        log["times"][name] = time.time() - t0
        print(f"{name}: {log['times'][name]:.1f} s", flush=True)
        return time.time()

    t = time.time()
    geometry = hz.Geometry()
    mesh = geometry.mesh(maxh=args.maxh, refine_source=args.refine_source)
    sensors = hz.ring_sensors(mesh, args.sensors, *geometry.sensor_radii)
    model = hz.HelmholtzSource(mesh, order=args.order)
    if args.observations:
        g = np.load(args.observations)
        if g.shape != (model.n_observations_per_sensor * len(sensors), model.parameter_space.ndof):
            raise ValueError("the cached observation matrix does not fit this mesh / order / sensor set")
    else:
        g = model.observation_matrix(sensors)
        np.save(out / "observation_matrix.npy", g)
    t = stage("observation_matrix", t)
    robin = None if args.robin == "none" else (args.robin if args.robin == "auto" else float(args.robin))
    prior = hz.prior(model.parameter_space, robin=robin, device=args.device, seed=0)
    rank = None if args.rank == "exact" else int(args.rank)
    obs = ngsrng.LinearObservations(prior, g, noise=1.0, rank=rank, power_iterations=args.power_iterations)
    t = stage("factorisation", t)
    if args.noise == "field":
        energy, energy_err = model.field_energy(prior, probes=256)
        log["field_energy"] = [energy, energy_err]
        sigma2 = args.noise_level * energy
    else:
        sigma2 = args.noise_level * float(obs.data_variance().mean())
    J = oed.AOptimal(obs, model.sensor_of_row(len(sensors)), noise_scale=sigma2, rtol=args.rtol)
    trace0 = J.prior_trace()
    t = stage("objective", t)
    if args.save_factors:
        np.savez(out / "factors.npz", **J.factors())
    ones = np.ones(J.n)
    log["setup"] = {"parameter_ndof": model.parameter_space.ndof, "state_ndof": model.state_space.ndof,
                    "sensors": len(sensors), "observations": int(g.shape[0]), "rank": J.rank, "sigma2": sigma2,
                    "prior_trace": trace0, "all_sensors": trace0 + J.value(ones)}
    print(json.dumps(log["setup"]), flush=True)
    np.save(out / "sensors.npy", sensors)

    ks = budgets(args.budgets)
    greedy = oed.greedy(J, max(ks))  # nested: one pass gives every budget
    t = stage("greedy", t)
    rows, warm = [], None
    for k in ks:
        t0 = time.time()
        relaxed = oed.solve_relaxed(J, k, w0=warm, method=args.method)
        warm = relaxed.weights
        design = oed.p_continuation(J, k, relaxed, method=args.method)
        t1 = time.time()
        rnd = oed.random_search(J, k, trials=args.random_trials, seed=args.seed)
        greedy_value = greedy.values[k - 1]
        c = relaxed.certificate
        rec = {"relaxed": trace0 + relaxed.value, "binary": trace0 + design.value, "random_min": trace0 + rnd.value,
               "random_max": trace0 + float(rnd.values.max()), "greedy": trace0 + greedy_value,
               "certified": bool(relaxed.optimal), "dominant": int(c.dominant.size), "free": int(c.free.size),
               "redundant": int(c.redundant.size), "binary_certified": bool(design.certified),
               "continuation_success": bool(design.success), "passes": design.passes,
               "design": None if design.sensors is None else design.sensors.tolist(),
               "time_designs": t1 - t0, "time_baselines": time.time() - t1}
        log["budgets"][k] = rec
        np.save(out / f"relaxed_{k}.npy", relaxed.weights)
        rows.append([k, rec["relaxed"], rec["binary"], rec["random_min"], rec["random_max"], rec["greedy"]])
        print(f"k={k:3d}  relaxed {rec['relaxed']:.6f} ({c.dominant.size} dom, {c.free.size} free)  "
              f"binary {rec['binary']:.6f}  random [{rec['random_min']:.6f}, {rec['random_max']:.6f}]  "
              f"greedy {rec['greedy']:.6f}  ({rec['time_designs']:.0f} s)", flush=True)
        with open(out / "aoptimalities.csv", "w", newline="") as f:
            csv.writer(f).writerows([["targets", "w0", "w", "randommin", "randommax", "greedy"], *rows])
        json.dump(log, open(out / "results.json", "w"), indent=1)

    if args.plot in log["budgets"] and log["budgets"][args.plot]["design"] is not None:
        w = J.indicator(log["budgets"][args.plot]["design"])
        plot(mesh, sensors, w, J.variance(w), out / f"design_{args.plot}.png")
    if 24 in log["budgets"]:
        w24 = J.indicator(log["budgets"][24]["design"])
        log["posterior_max"] = {"zero": _vmax(J.prior_variance(), mesh), "ones": _vmax(J.variance(ones), mesh),
                                "24": _vmax(J.variance(w24), mesh)}
        json.dump(log, open(out / "results.json", "w"), indent=1)
    compare(log)


def plot(mesh, sensors, w, variance, path):
    """Design on the sensor rings and posterior variance on the source disk."""
    import matplotlib.pyplot as plt
    import ngsolve as ngs

    xy = np.array([v.point for v in mesh.vertices])
    els = list(mesh.Elements(ngs.VOL))
    tris = np.array([[v.nr for v in el.vertices] for el in els])
    src = np.array([el.mat == hz.SOURCE for el in els])
    p1 = ngs.GridFunction(ngs.H1(mesh, order=1, definedon=hz.SOURCE))  # vertex values on the source disk
    p1.Set(variance, definedon=mesh.Materials(hz.SOURCE))
    vals = p1.vec.FV().NumPy()[: len(xy)].copy()
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.triplot(xy[:, 0], xy[:, 1], tris[~src], color="0.85", lw=0.3)
    tpc = ax.tripcolor(xy[:, 0], xy[:, 1], tris[src], vals, shading="gouraud", cmap="viridis")
    ax.scatter(*sensors[w < 0.5].T, s=6, c="0.6", label="candidates")
    ax.scatter(*sensors[w > 0.5].T, s=40, c="crimson", edgecolors="k", lw=0.5, label=f"{int(w.sum())} chosen")
    fig.colorbar(tpc, ax=ax, shrink=0.7, label="posterior pointwise variance")
    ax.set_aspect("equal")
    ax.axis("off")
    ax.legend(loc="lower left", frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _vmax(gf, mesh):
    """Maximum of a variance map over the vertices of the source disk."""
    pts = [v.point for v in mesh.vertices if np.hypot(*v.point) <= hz.Geometry().source_radius + 1e-12]
    return float(max(gf(mesh(*(np.array(p) * (1 - 1e-9)))) for p in pts))


def compare(log):
    paper = {int(float(r["targets"])): r for r in csv.DictReader(open(DATA / "aoptimalities.csv"))}
    print("\nrelative difference to the paper's figure data (positive: this run is higher)")
    print(f"{'k':>3} {'relaxed':>9} {'binary':>9} {'rand min':>9} {'rand max':>9}")
    for k, rec in log["budgets"].items():
        p = paper.get(int(k))
        if p is None:
            continue
        diffs = [rec[a] / float(p[b]) - 1 for a, b in
                 (("relaxed", "w0"), ("binary", "w"), ("random_min", "randommin"), ("random_max", "randommax"))]
        print(f"{int(k):3d} " + " ".join(f"{d:+9.2%}" for d in diffs))
    if "posterior_max" in log:
        ref = {r["design"]: float(r["posteriormax"]) for r in csv.DictReader(open(DATA / "posterior_max.csv"))}
        print("max posterior variance:", {k: f"{v:.4f} (paper {ref.get(k, float('nan')):.4f})"
                                         for k, v in log["posterior_max"].items()})


if __name__ == "__main__":
    main()
