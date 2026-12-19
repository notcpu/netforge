"""
The Phase-10 experiments. Each has a control, so a result means something:

  propagation    pulse -> cascade across a weight sweep: reach, latency,
                 sub- vs super-critical spread
  associative    pair A with B, then present A alone: does B respond?
                 (controls: C stimulated but never paired, D never touched)
  pattern        nonlinear classification: plastic vs static network vs a
                 linear readout on the raw inputs
  sequence       memory capacity sum_k r^2(u(t-k), readout) with and without
                 resetting state between inputs (Jaeger 2001)
  adaptation     labels flip halfway: accuracy before, right after, at the end
  reorganization correlated input groups vs independent ones: does
                 connectivity become group-structured? (null: same channels
                 and rates, firing independently)

Run:  python netforge.py dsna exp <name> [--quick] [--seed N]
Every function returns a plain dict and prints nothing.
"""

import time

import numpy as np

from .. import dataset as ds_mod
from . import metrics as M
from .config import default_dsna_cfg
from .encoding import InputPort, RateEncoder, idle, present
from .network import Network
from .trainer import DSNAModel, evaluate


def _cfg(n, **over):
    c = default_dsna_cfg()
    c["n_neurons"] = n
    for path, val in over.items():
        o = c
        parts = path.split("__")
        for p in parts[:-1]:
            o = o[p]
        o[parts[-1]] = val
    return c


# ---------------------------------------------------------------------------

def propagation(seed=0, quick=False):
    """Pulse 3% of a frozen random network; sweep the mean weight across
    the sub- to super-critical transition. The seed is a fraction, not a
    count: ignition needs coincident inputs (w < threshold), so a fixed
    number of seeds is far less likely to ignite a bigger network."""
    n = 300 if quick else 1000
    n_seed = max(3, int(0.03 * n))
    out = {"neurons": n, "seeded": n_seed, "sweep": []}
    for w in (0.2, 0.35, 0.5, 0.65, 0.8, 1.0):
        net = Network(_cfg(n, learning__enabled=False, init__out_degree=12,
                           init__w_mean=w, init__w_std=0.05), seed=seed)
        src = net.rng.choice(n, n_seed, replace=False)
        net.inject(src, 2.0)
        first = np.full(n, -1)
        per_tick = []
        t0 = time.perf_counter()
        for _ in range(200):
            t = net.t
            f = net.step()
            per_tick.append(int(f.size))
            first[f[first[f] < 0]] = t
        dt = time.perf_counter() - t0
        lat = first[first >= 0]
        nz = np.flatnonzero(per_tick)
        out["sweep"].append({
            "w_mean": w, "reached_frac": round(float((first >= 0).mean()), 3),
            "latency_mean": round(float(lat.mean()), 2) if lat.size else None,
            "peak_spikes": int(max(per_tick)),
            "last_active_tick": int(nz[-1]) if nz.size else 0,
            "saturation_events": net.stats["saturation_events"],
            "events_per_sec": int(net.stats["delivered"] / max(dt, 1e-9))})
    out["synapses"] = net.n_synapses()
    return out


# ---------------------------------------------------------------------------

def associative(seed=0, quick=False):
    """Pair group A with group B (A leads by 4 ticks), stimulate group C at
    other times, never touch group D. Then drive A alone with plasticity
    frozen and count spikes per group. Association is specific if B gains
    more than C and D. D's gain measures the non-specific excitability
    increase that new A->anything synapses cause."""
    n = 300
    c = _cfg(n, init__out_degree=6, init__w_mean=0.15, init__locality=0.0,
             structural__interval=50, structural__locality=0.0,
             structural__formation_threshold=0.4, structural__max_new_per_step=40,
             structural__candidates_per_step=400, structural__resource_regen=0.02,
             learning__stdp__a_plus=0.02, learning__decay__enabled=False)
    net = Network(c, seed=seed)
    rng = np.random.default_rng(seed + 1)
    A, B, Cg, D = rng.choice(n, 80, replace=False).reshape(4, 20)
    rest = np.setdiff1d(np.arange(n), np.concatenate([A, B, Cg, D]))

    def drive(neurons, ticks):
        for _ in range(ticks):
            net.inject(neurons, 1.5)
            net.step()

    def response():
        was = net.plastic
        net.plastic = False
        net.reset_activity()
        tot = dict.fromkeys(("B", "C", "D", "rest_per20"), 0.0)
        for i in range(30):
            if i < 20:
                net.inject(A, 1.5)
            f = net.step()
            for k, g in (("B", B), ("C", Cg), ("D", D), ("rest_per20", rest)):
                tot[k] += float(np.isin(f, g).sum())
        tot["rest_per20"] = round(tot["rest_per20"] * 20 / len(rest), 1)
        net.plastic = was
        return tot

    def syn_from_A():
        return {k: sum(1 for a in A for b in g if net.syn.find(a, b) >= 0)
                for k, g in (("B", B), ("C", Cg), ("D", D))}

    before = {"spikes": response(), "synapses_from_A": syn_from_A()}
    pairings = 60 if quick else 250
    for _ in range(pairings):
        net.reset_activity()
        drive(A, 4)
        drive(np.concatenate([A, B]), 4)
        idle(net, 20)
        drive(Cg, 4)
        idle(net, 20)
    after = {"spikes": response(), "synapses_from_A": syn_from_A()}
    b, d = after["spikes"]["B"], after["spikes"]["D"]
    return {"pairings": pairings, "before": before, "after": after,
            "specificity_B_vs_D": round((b - d) / max(1.0, b + d), 3),
            "theta_mean": {k: round(float(net.neurons.theta[g].mean()), 2)
                           for k, g in (("B", B), ("C", Cg), ("D", D))},
            "formed": net.stats["formed"], "pruned": net.stats["pruned"]}


# ---------------------------------------------------------------------------

def _tab_task(name, n, seed):
    X, y = ds_mod.make_synth(name, n, 2, 0.1, seed)
    X = (X - X.mean(0)) / (X.std(0) + 1e-8)
    k = n // 5
    return X[k:], y[k:], X[:k], y[:k]


def _train_model(model, X, y, steps, bs, flip_at=None, log=None):
    accs = []
    for s in range(steps):
        rows = model.rng.integers(0, len(X), bs)
        yy = y[rows] if flip_at is None or s < flip_at else 1 - y[rows]
        F, correct = [], 0
        for r, lab in zip(rows, yy):
            f, _ = model.features(X[r])
            correct += int(model.readout.predict(f)[0] == lab)
            F.append(f)
        model.readout.update(np.array(F), yy)
        accs.append(correct / bs)
        if log:
            log(s, accs[-1])
    return accs


def _linear_baseline(X, y, Xe, ye, seed):
    from .encoding import Readout
    rd = Readout(np.arange(X.shape[1]), int(y.max()) + 1, "classification",
                 features="counts", lr=0.2, rng=np.random.default_rng(seed))
    rng = np.random.default_rng(seed)
    for _ in range(600):
        b = rng.integers(0, len(X), 32)
        rd.update(X[b], y[b])
    return rd.evaluate(Xe, ye)["acc"]


def pattern(seed=0, quick=False, task="circle"):
    X, y, Xe, ye = _tab_task(task, 1500, seed)
    steps, bs, n = (25, 16, 200) if quick else (80, 16, 400)
    out = {"task": task, "linear_on_raw_inputs": _linear_baseline(X, y, Xe, ye, seed)}
    for label, learn in (("plastic", True), ("static", False)):
        c = _cfg(n, io__encoder="population", io__readout_lr=0.05)
        c["learning"]["enabled"] = learn
        model = DSNAModel.build(c, 2, int(y.max()) + 1, True, seed)
        _train_model(model, X, y, steps, bs)
        ev = evaluate(model, Xe, ye, 300, with_selectivity=True)
        out[label] = {"eval_acc": ev["acc"], "selectivity": ev.get("selectivity_mean"),
                      "synapses": model.net.n_synapses(),
                      "formed": model.net.stats["formed"], "pruned": model.net.stats["pruned"]}
    return out


# ---------------------------------------------------------------------------

def sequence(seed=0, quick=False, max_lag=6):
    """Memory capacity: an i.i.d. stream u(t) in {0,1}, one value per
    `seg` ticks. Ridge readout of u(t-k) from the state after segment t."""
    n, seg = (200, 10) if quick else (400, 10)
    T = 400 if quick else 1200
    rng = np.random.default_rng(seed + 5)
    u = rng.integers(0, 2, T)
    res = {}
    for label, reset in (("persistent", False), ("reset_each_input", True)):
        net = Network(_cfg(n, learning__enabled=False, init__w_mean=0.3,
                           init__out_degree=12), seed=seed)
        port = InputPort(n, 1, 30, 1.5, np.random.default_rng(seed))
        enc = RateEncoder(port, max_rate=0.6, slope=8.0, center=0.5)
        F = np.zeros((T, n))
        for t in range(T):
            if reset:
                net.reset_activity()
            counts = present(net, enc.plan([u[t]], seg, rng))
            v = net.potentials() / net.neurons.theta
            F[t] = 0.5 * counts / seg + 0.5 * v
        cut = T // 2
        caps = []
        for k in range(max_lag + 1):
            Xtr, Xte = F[k:cut], F[cut:]
            ytr, yte = u[:cut - k], u[cut - k:T - k]
            Xb = np.hstack([Xtr, np.ones((len(Xtr), 1))])
            W = np.linalg.solve(Xb.T @ Xb + 1.0 * np.eye(Xb.shape[1]), Xb.T @ ytr)
            pred = np.hstack([Xte, np.ones((len(Xte), 1))]) @ W
            r = np.corrcoef(pred, yte)[0, 1] if pred.std() > 0 else 0.0
            caps.append(float(max(0.0, r) ** 2))
        res[label] = {"r2_by_lag": [round(x, 3) for x in caps],
                      "memory_capacity": round(float(sum(caps[1:])), 3)}
    return res


# ---------------------------------------------------------------------------

def adaptation(seed=0, quick=False):
    X, y, Xe, ye = _tab_task("moons", 1500, seed)
    steps, bs, n = (30, 16, 200) if quick else (100, 16, 400)
    flip = steps // 2
    c = _cfg(n, io__encoder="population", io__readout_lr=0.1)
    model = DSNAModel.build(c, 2, 2, True, seed)
    syn_trace = []
    accs = _train_model(model, X, y, steps, bs, flip_at=flip,
                        log=lambda s, a: syn_trace.append(
                            (model.net.stats["formed"], model.net.stats["pruned"])))
    w = max(3, steps // 10)
    return {"switch_step": flip,
            "acc_before_switch": float(np.mean(accs[flip - w:flip])),
            "acc_right_after": float(np.mean(accs[flip:flip + w])),
            "acc_end": float(np.mean(accs[-w:])),
            "structural_changes_first_half": syn_trace[flip - 1],
            "structural_changes_total": syn_trace[-1]}


# ---------------------------------------------------------------------------

def reorganization(seed=0, quick=False):
    """Do correlated inputs produce group-structured wiring without any
    imposed regions? Within/between synapse density among the two input
    groups' target neurons, vs a run where the same channels fire
    independently (null)."""
    n = 200 if quick else 300
    ticks = 6000 if quick else 20000
    out = {}
    for label, correlated in (("correlated", True), ("independent", False)):
        c = _cfg(n, init__out_degree=5, init__locality=0.0, structural__locality=0.0,
                 structural__interval=100, structural__min_age=500,
                 structural__formation_threshold=0.3, structural__resource_regen=0.01)
        net = Network(c, seed=seed)
        rng = np.random.default_rng(seed + 9)
        groups = rng.choice(n, 60, replace=False).reshape(2, 30)

        def ratio():
            within = between = 0
            for gi in range(2):
                for gj in range(2):
                    k = sum(1 for a in groups[gi] for b in groups[gj] if net.syn.find(a, b) >= 0)
                    if gi == gj:
                        within += k
                    else:
                        between += k
            return (within / 2 + 1) / (between / 2 + 1), within, between

        # An "event" every 60 ticks: in the correlated run one group fires,
        # each member at a random tick within an 8-tick window. Jitter
        # matters: perfectly synchronous spikes plus delays >= 1 always
        # arrive after the target fired, which STDP scores as LTD. The 60-tick
        # gap keeps events of different groups outside the formation window.
        history = []
        for t in range(ticks):
            if t % 60 == 0:
                if correlated:
                    g = groups[rng.integers(0, 2)]
                    act = g[rng.random(30) < 0.7]
                else:
                    act = groups.ravel()[rng.random(60) < 0.35]
                jit = rng.integers(0, 8, act.size)
                for k in np.unique(jit):
                    net.inject(act[jit == k], 1.5, delay=int(k))
            net.step()
            if (t + 1) % (ticks // 5) == 0:
                r, wi, be = ratio()
                history.append({"t": t + 1, "within_over_between": round(r, 2),
                                "within": wi, "between": be})
        labels, q = M.communities(net)
        out[label] = {"history": history, "modularity": round(q, 3),
                      "communities": int(labels.max() + 1),
                      "formed": net.stats["formed"], "pruned": net.stats["pruned"]}
    return out


EXPERIMENTS = {"propagation": propagation, "associative": associative, "pattern": pattern,
               "sequence": sequence, "adaptation": adaptation,
               "reorganization": reorganization}


def run(name, seed=0, quick=False):
    if name == "all":
        return {k: run(k, seed, quick) for k in EXPERIMENTS}
    if name not in EXPERIMENTS:
        raise ValueError(f"unknown experiment {name!r}; choose from "
                         f"{sorted(EXPERIMENTS)} or 'all'")
    t0 = time.time()
    res = EXPERIMENTS[name](seed=seed, quick=quick)
    res["seconds"] = round(time.time() - t0, 1)
    return res
