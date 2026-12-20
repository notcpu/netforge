"""
Turns a DSNA checkpoint (.pt) or snapshot (.npz) into a 3D "brain" scene:

  * a Source: the network's neurons, synapses, activity, and (when known) which
    neurons receive the input and which ones drive the readout
  * regions: groups of neurons, found from measurements. The input region is
    the neurons the encoder drives. The output region is the smallest set of
    neurons carrying half of the readout's weight. The rest are communities
    from label propagation on the synapse graph, or spatial clusters when the
    network has no community structure yet.
  * a layout: every neuron placed inside a brain-shaped volume. Each region
    sits in its own part of the brain, ordered back to front by how far
    signals travel from the input. A neuron keeps its original spatial
    neighbours, so local wiring stays local on screen.

Each region's description comes only from what was measured (sizes, firing
rates, connection weights, readout weights). It does not claim the network
has anatomy.
"""

import csv
import heapq
import os

import numpy as np

from ..dsna import metrics as M

SCALE = 10.0
# brain volume, normalised units (x: left-right, y: up, z: back -> front)
HEMIS = [((-0.5, 0.05, 0.0), (0.56, 0.66, 0.98)),
         ((0.5, 0.05, 0.0), (0.56, 0.66, 0.98))]
FLOOR = -0.5
CEREB = ((0.0, -0.48, -0.66), (0.48, 0.22, 0.28))
MAX_DRAW_EDGES = 25000

PALETTE = ["#4fd1ff", "#ffb547", "#a78bfa", "#f472b6", "#34d399", "#60a5fa",
           "#fb7185", "#a3e635", "#2dd4bf", "#fbbf24"]
SCATTER_COLOUR = "#7c8597"
LETTERS = "ABCDEFGHIJKLMNOP"


# ---------------------------------------------------------------------------
# geometry
# ---------------------------------------------------------------------------

def _in_ellipsoid(p, c, r, shrink=1.0):
    d = (p - np.asarray(c)) / (np.asarray(r) * shrink)
    return (d * d).sum(-1) < 1.0


def inside_brain(p, shrink=1.0):
    p = np.atleast_2d(p)
    hemi = np.zeros(len(p), bool)
    for c, r in HEMIS:
        hemi |= _in_ellipsoid(p, c, r, shrink)
    hemi &= p[:, 1] > FLOOR * shrink
    return hemi | _in_ellipsoid(p, *CEREB, shrink)


def brain_geometry():
    return {"scale": SCALE, "floor": FLOOR,
            "hemis": [{"c": list(c), "r": list(r)} for c, r in HEMIS],
            "cereb": {"c": list(CEREB[0]), "r": list(CEREB[1])}}


# ---------------------------------------------------------------------------
# sources
# ---------------------------------------------------------------------------

class Source:
    """Everything the viewer needs from one file. `model` is set only for
    checkpoints: it is what makes the network interactive."""

    def __init__(self, path):
        self.path = os.path.abspath(path)
        self.model = None
        self.in_targets = None          # (channels, fanout) or None
        self.ro_imp = None              # (n,) readout importance or None
        self.x_mean = self.x_std = None
        self.feature_names = []
        self.kind = None                # "regression" | "classification" | None
        self.encoder_kind = None
        self.warning = ""
        self.step = 0
        self.spike_n = np.zeros(0, np.int64)

    @property
    def mode(self):
        return "checkpoint" if self.model is not None else "snapshot"


def _csv_feature_names(run, n_features):
    data = (run or {}).get("data") or {}
    path = data.get("csv_path") or ""
    try:
        with open(path, "r", encoding="utf-8", newline="") as fh:
            header = next(csv.reader(fh))
        target = data.get("csv_target") or header[-1]
        names = [h for h in header if h != target]
        if len(names) == n_features:
            return names
    except (OSError, StopIteration, csv.Error):
        pass
    return [f"x{i}" for i in range(n_features)] if n_features > 1 else ["input"]


def load_checkpoint(path):
    from ..dsna.predict import Predictor
    from ..dsna.checkpoint import load_dsna
    src = Source(path)
    try:
        pr = Predictor(path, repeats=1)
        model, src.x_mean, src.x_std = pr.model, pr.x_mean, pr.x_std
        src.step, run = pr.step, pr.run
    except ValueError as exc:
        if "input scaling" not in str(exc):
            raise
        # dataset gone: still interactive, in standardised units
        from ..dsna.trainer import DSNAModel
        ck = load_dsna(path)
        run = ck["run_cfg"] or {}
        io = (run.get("dsna") or ck["net"].cfg)["io"]
        model = DSNAModel(ck["net"], ck["encoder"], ck["readout"], io,
                          np.random.default_rng(0))
        nf = ck["encoder"].port.n_channels // (int(io.get("population_size", 6))
                                                 if io.get("encoder") == "population" else 1)
        src.x_mean, src.x_std = np.zeros(nf), np.ones(nf)
        src.step = ck["step"]
        src.warning = ("the training dataset was not found, so inputs are in "
                       "standardised units (0 = average, 1 = one std above)")
    model.net.plastic = False
    src.model = model
    net, rd = model.net, model.readout
    src.n = net.n
    src.t = net.t
    ns = net.neurons
    src.pos = np.asarray(ns.pos, np.float64)
    src.inhibitory = np.asarray(ns.inhibitory, bool)
    src.rate = np.asarray(ns.rate, np.float64)
    ids = net.syn.alive_ids()
    src.pre, src.post = net.syn.pre[ids].copy(), net.syn.post[ids].copy()
    src.w, src.delay = net.syn.w[ids].astype(np.float64), net.syn.delay[ids].copy()
    src.n_synapses = int(ids.size)
    src.in_targets = np.asarray(model.encoder.port.targets)
    src.ro_imp = readout_importance(rd, net.n)
    src.kind = rd.kind
    src.n_out = rd.n_out
    src.encoder_kind = (run.get("dsna") or {}).get("io", {}).get("encoder", "rate")
    src.feature_names = _csv_feature_names(run, src.x_mean.size)
    src.run = run
    return src


def readout_importance(rd, n):
    k = rd.idx.size
    W = np.abs(np.asarray(rd.W))
    imp = W[:k].sum(1)
    if rd.features == "counts+potential" and W.shape[0] >= 2 * k:
        imp = imp + W[k:2 * k].sum(1)
    out = np.zeros(n)
    out[rd.idx] = imp
    return out


def paired_checkpoint(npz_path):
    """X_live.npz -> X.pt; X_snapshots/step_*.npz -> X.pt."""
    p = os.path.abspath(npz_path)
    base = os.path.splitext(p)[0]
    cands = []
    if base.endswith("_live"):
        cands.append(base[:-5] + ".pt")
    d = os.path.dirname(p)
    if d.endswith("_snapshots"):
        cands.append(d[:-10] + ".pt")
    return next((c for c in cands if os.path.exists(c)), None)


def load_snapshot_file(path):
    from ..dsna.viz import load_snapshot
    d = load_snapshot(path)
    src = Source(path)
    src.n = int(d["n"])
    src.t = int(d.get("t", 0))
    src.step = int(d.get("step", 0))
    pos = np.asarray(d["pos"], np.float64)
    src.pos = pos
    src.inhibitory = np.asarray(d["inhibitory"], bool)
    src.rate = np.asarray(d["rate"], np.float64)
    src.pre = np.asarray(d["syn_pre"], np.int64)
    src.post = np.asarray(d["syn_post"], np.int64)
    src.w = np.asarray(d["syn_w"], np.float64)
    src.delay = np.asarray(d["syn_delay"], np.int64)
    src.n_synapses = int(d.get("n_synapses_total", src.pre.size))
    src.spike_n = np.asarray(d.get("spike_n", np.zeros(0)), np.int64)
    if "in_targets" in d and np.asarray(d["in_targets"]).size:
        src.in_targets = np.asarray(d["in_targets"], np.int64)
    if "ro_imp" in d and np.asarray(d["ro_imp"]).size == src.n:
        src.ro_imp = np.asarray(d["ro_imp"], np.float64)
    if "readout_kind" in d:
        src.kind = str(d["readout_kind"])
    src.done = bool(d.get("done", False))
    return src


def load_source(path):
    ext = os.path.splitext(path)[1].lower()
    if ext == ".npz":
        return load_snapshot_file(path)
    if ext in (".pt", ".bak"):
        return load_checkpoint(path)
    raise ValueError("open a DSNA checkpoint (.pt) or snapshot (.npz)")


# ---------------------------------------------------------------------------
# regions
# ---------------------------------------------------------------------------

def _kmeans(X, k, rng, iters=25):
    C = X[rng.choice(len(X), k, replace=False)]
    lab = np.zeros(len(X), np.int64)
    for _ in range(iters):
        d = ((X[:, None, :] - C[None, :, :]) ** 2).sum(-1)
        lab = d.argmin(1)
        for j in range(k):
            if (lab == j).any():
                C[j] = X[lab == j].mean(0)
    return lab


def find_regions(src, max_groups=7, seed=0):
    """region id per neuron + list of region dicts (without layout)."""
    n = src.n
    rng = np.random.default_rng(seed)
    region = np.full(n, -1, np.int64)
    regions = []

    def add(name, kind, members, colour, grouping=""):
        rid = len(regions)
        region[members] = rid
        regions.append({"id": rid, "name": name, "kind": kind, "colour": colour,
                        "grouping": grouping})

    if src.in_targets is not None:
        add("Input region", "input", np.unique(src.in_targets), PALETTE[0])
    if src.ro_imp is not None and src.ro_imp.sum() > 0:
        imp = np.where(region < 0, src.ro_imp, 0.0)
        order = np.argsort(-imp)
        cum = np.cumsum(imp[order]) / max(imp.sum(), 1e-12)
        k = int(np.searchsorted(cum, 0.5) + 1)
        k = int(np.clip(k, min(5, n), max(5, int(0.15 * n))))
        members = order[:k][imp[order[:k]] > 0]
        if members.size:
            add("Output region", "output", members, PALETTE[1])

    rest = np.flatnonzero(region < 0)
    if rest.size:
        labels, _ = M.communities_from_edges(n, src.pre, src.post, src.w, iters=12, rng=rng)
        lab = labels[rest]
        uniq, counts = np.unique(lab, return_counts=True)
        order = np.argsort(-counts)
        min_size = max(3, int(0.03 * rest.size))
        big = [uniq[i] for i in order[:max_groups] if counts[i] >= min_size]
        covered = sum(int((lab == u).sum()) for u in big) / rest.size
        groups = []
        if covered >= 0.6 and len(big) >= 2:
            grouping = "community detection on the synapse graph"
            for u in big:
                groups.append(rest[lab == u])
        else:
            grouping = ("position (the network has no strong communities yet, so "
                        "these are spatial neighbourhoods, which are wired more densely)")
            k = int(np.clip(round(np.sqrt(rest.size / 40)), 2, max_groups))
            k = min(k, rest.size)
            km = _kmeans(src.pos[rest], k, rng)
            groups = [rest[km == j] for j in range(k) if (km == j).any()]
        groups.sort(key=len, reverse=True)
        for j, g in enumerate(groups):
            add(f"Cluster {LETTERS[j]}", "cluster", g, PALETTE[(2 + j) % len(PALETTE)], grouping)
        left = np.flatnonzero(region < 0)
        if left.size:
            add("Scattered", "scattered", left, SCATTER_COLOUR, grouping)
    return region, regions


def region_flow(src, region, n_regions):
    """F[a, b] = summed synapse weight from region a to region b."""
    F = np.zeros((n_regions, n_regions))
    if src.pre.size:
        np.add.at(F, (region[src.pre], region[src.post]), np.abs(src.w))
    return F


def describe_regions(src, region, regions):
    K = len(regions)
    F = region_flow(src, region, K)
    names = [r["name"] for r in regions]
    avg_rate = float(src.rate.mean()) if src.n else 0.0
    kinds = {r["kind"]: r["id"] for r in regions if r["kind"] in ("input", "output")}
    ro_total = float(src.ro_imp.sum()) if src.ro_imp is not None else 0.0
    for r in regions:
        a = r["id"]
        m = region == a
        size = int(m.sum())
        inh = float(src.inhibitory[m].mean()) if size else 0.0
        rate = float(src.rate[m].mean()) if size else 0.0
        out_tot, in_tot = F[a].sum(), F[:, a].sum()
        internal = F[a, a] / out_tot if out_tot > 0 else 0.0
        outs = [(F[a, b] / out_tot, b) for b in range(K) if b != a and F[a, b] > 0]
        ins = [(F[b, a] / in_tot, b) for b in range(K) if b != a and F[b, a] > 0]
        outs.sort(reverse=True)
        ins.sort(reverse=True)
        ro_share = float(src.ro_imp[m].sum() / ro_total) if ro_total > 0 else None
        top_out = names[outs[0][1]] if outs else None

        if r["kind"] == "input":
            ch, fan = src.in_targets.shape
            role = (f"Receives the input directly: {ch} input channel(s) each drive "
                    f"{fan} neurons here. Everything the network knows about the "
                    f"input enters through this region.")
        elif r["kind"] == "output":
            role = (f"Its activity carries {ro_share:.0%} of the readout's weight, so "
                    f"these neurons shape the answer the most.")
        elif r["kind"] == "scattered":
            role = "Neurons outside any larger group, spread through the network."
        elif inh > 0.5:
            role = (f"Mostly inhibitory: it damps activity"
                    + (f", mainly in {top_out}." if top_out else "."))
        elif "input" in kinds and in_tot > 0 and F[kinds["input"], a] / in_tot >= 0.3:
            role = ("Relay: most of its incoming signal comes straight from the Input "
                    "region" + (f", and it passes it on to {top_out}." if top_out else "."))
        elif "output" in kinds and out_tot > 0 and F[a, kinds["output"]] / out_tot >= 0.3:
            role = "Feeds the Output region: much of its outgoing signal ends there."
        elif internal >= 0.5:
            role = ("Recurrent loop: most of its connections stay inside the group, "
                    "so activity here can keep itself going.")
        elif len(outs) >= 2:
            role = f"Mixing area: spreads signal between {names[outs[0][1]]} and {names[outs[1][1]]}."
        else:
            role = "Part of the network's general recurrent wiring."

        lines = [f"{size:,} neurons, {inh:.0%} inhibitory",
                 f"firing {rate:.4f} spikes/tick (network average {avg_rate:.4f})",
                 f"{internal:.0%} of its outgoing weight stays inside"]
        if outs:
            lines.append("sends most to " + ", ".join(f"{names[b]} ({s:.0%})" for s, b in outs[:2]))
        if ins:
            lines.append("hears most from " + ", ".join(f"{names[b]} ({s:.0%})" for s, b in ins[:2]))
        if ro_share is not None and r["kind"] != "output":
            lines.append(f"{ro_share:.0%} of the readout's weight")
        if r.get("grouping") and r["kind"] in ("cluster", "scattered"):
            lines.append(f"grouped by {r['grouping']}")
        r.update(role=role, lines=lines, size=size)
    return regions, F


# ---------------------------------------------------------------------------
# layout
# ---------------------------------------------------------------------------

def _depths(F, regions):
    """Signal distance of each region from the input (Dijkstra on 1/share)."""
    K = len(regions)
    src_id = next((r["id"] for r in regions if r["kind"] == "input"), None)
    out_id = next((r["id"] for r in regions if r["kind"] == "output"), None)
    if src_id is None:
        d = np.arange(K, dtype=float)
    else:
        share = F / np.maximum(F.sum(1, keepdims=True), 1e-12)
        d = np.full(K, np.inf)
        d[src_id] = 0.0
        pq = [(0.0, src_id)]
        while pq:
            c, a = heapq.heappop(pq)
            if c > d[a]:
                continue
            for b in range(K):
                if b != a and share[a, b] > 0:
                    nc = c + 1.0 / (share[a, b] + 0.05)
                    if nc < d[b]:
                        d[b] = nc
                        heapq.heappush(pq, (nc, b))
        finite = d[np.isfinite(d)]
        d[~np.isfinite(d)] = (finite.max() if finite.size else 0) + 1
    for r in regions:
        if r["kind"] == "scattered":
            d[r["id"]] = np.median(d)
    if out_id is not None:
        d[out_id] = d.max() + 1
    return d


def layout(src, region, regions, F, seed=0):
    rng = np.random.default_rng(seed)
    K = len(regions)
    cand = rng.uniform(-1.1, 1.1, (8000, 3))
    cand = cand[inside_brain(cand, 0.72)]
    # farthest-point sampling: K well-separated anchors
    anchors = [cand[np.argmin(cand[:, 2])]]
    dist = ((cand - anchors[0]) ** 2).sum(1)
    for _ in range(K - 1):
        anchors.append(cand[np.argmax(dist)])
        dist = np.minimum(dist, ((cand - anchors[-1]) ** 2).sum(1))
    anchors = np.array(anchors)[np.argsort(np.array(anchors)[:, 2])]
    order = np.argsort(_depths(F, regions), kind="stable")
    pos = np.zeros((src.n, 3))
    orig = src.pos if src.pos.shape[1] >= 3 else np.column_stack(
        [src.pos, np.zeros((src.n, 3 - src.pos.shape[1]))])
    for slot, rid in enumerate(order):
        r = regions[rid]
        c = anchors[slot]
        m = np.flatnonzero(region == rid)
        R = 0.62 * np.cbrt(len(m) / max(src.n, 1))
        P = orig[m] - orig[m].mean(0)
        sd = P.std(0)
        P = np.where(sd > 1e-9, P / np.maximum(sd, 1e-9), rng.normal(size=P.shape))
        P = P * R * 0.5 + rng.normal(size=P.shape) * R * 0.2
        Q = c + P
        for _ in range(12):
            bad = ~inside_brain(Q, 0.97)
            if not bad.any():
                break
            Q[bad] = c + (Q[bad] - c) * 0.75
        bad = ~inside_brain(Q, 0.97)
        Q[bad] = c + rng.normal(size=(bad.sum(), 3)) * 0.02
        pos[m] = Q
        r["anchor"] = (c * SCALE).round(3).tolist()
        r["radius"] = round(float(np.percentile(
            np.linalg.norm(Q - c, axis=1), 90)) * SCALE + 0.4, 3) if len(m) else 0.5
        r["depth_rank"] = slot
    return pos * SCALE


# ---------------------------------------------------------------------------
# payload
# ---------------------------------------------------------------------------

def _round(a, k=3):
    return np.round(np.asarray(a, np.float64), k).tolist()


def draw_edges(src):
    if src.pre.size > MAX_DRAW_EDGES:
        keep = np.argsort(-src.w)[:MAX_DRAW_EDGES]
    else:
        keep = np.arange(src.pre.size)
    return {"pre": src.pre[keep].tolist(), "post": src.post[keep].tolist(),
            "w": _round(src.w[keep], 3), "delay": src.delay[keep].tolist(),
            "shown": int(keep.size), "total": int(src.n_synapses)}


class Scene:
    """Layout + regions for one network; reusable while the neuron count stays
    the same, so a live run keeps a stable picture."""

    def __init__(self, src, seed=0):
        self.n = src.n
        self.region, regions = find_regions(src, seed=seed)
        self.regions, F = describe_regions(src, self.region, regions)
        self.pos = layout(src, self.region, self.regions, F, seed=seed)

    def refresh(self, src):
        """New activity / weights, same layout and regions."""
        self.regions, _ = describe_regions(src, self.region, self.regions)

    def payload(self, src, extra_meta=None):
        meta = {
            "path": src.path, "name": os.path.basename(src.path), "mode": src.mode,
            "step": int(src.step), "t": int(src.t), "n": int(src.n),
            "n_synapses": int(src.n_synapses), "kind": src.kind,
            "interactive": src.model is not None, "warning": src.warning,
            "live": src.mode == "snapshot",
            "done": bool(getattr(src, "done", False)),
        }
        if src.model is not None:
            io = src.model.io
            meta.update(
                encoder=src.encoder_kind, n_out=int(src.n_out),
                present_ticks=int(src.model.present_ticks),
                rest_ticks=int(src.model.rest_ticks),
                features=[{"name": nm, "mean": float(mu), "std": float(sd)}
                          for nm, mu, sd in zip(src.feature_names, src.x_mean, src.x_std)],
                reset_between=bool(io.get("reset_between", True)))
        else:
            meta["paired_checkpoint"] = paired_checkpoint(src.path)
        if extra_meta:
            meta.update(extra_meta)
        top_out = []
        if src.ro_imp is not None and src.ro_imp.sum() > 0:
            top_out = np.argsort(-src.ro_imp)[:32].tolist()
        rate = src.rate
        rmax = float(np.percentile(rate, 99)) if rate.size and rate.max() > 0 else 1.0
        return {
            "meta": meta,
            "brain": brain_geometry(),
            "pos": _round(self.pos.ravel(), 3),
            "region": self.region.tolist(),
            "inh": src.inhibitory.astype(int).tolist(),
            "rate": _round(np.clip(rate / max(rmax, 1e-9), 0, 1), 3),
            "regions": self.regions,
            "edges": draw_edges(src),
            "inputs": ({"targets": src.in_targets.tolist()} if src.in_targets is not None else None),
            "output": {"neurons": top_out},
            "spikes": src.spike_n.tolist(),
        }
