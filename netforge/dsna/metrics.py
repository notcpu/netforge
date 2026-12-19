"""
Network-organisation metrics (Phase 7). All optional and read-only. None of
them feeds back into the simulation, so measuring never shapes the structure.

  activity    firing rates, fraction silent, population rate
  structure   density, weights, degrees, reciprocity, local vs long-range
  clustering  sampled undirected clustering coefficient
  modules     weighted label propagation + Newman modularity Q
  synchrony   Golomb chi^2 over binned spikes
  changes     formed / pruned / rejected, stale + dropped events, saturation
"""

import numpy as np


def activity(net):
    r = net.neurons.rate
    return {"rate_mean": float(r.mean()), "rate_max": float(r.max()) if r.size else 0.0,
            "silent_frac": float((r < 1e-4).mean()),
            "theta_mean": float(net.neurons.theta.mean())}


def structure(net, locality=None):
    syn, n = net.syn, net.n
    ids = syn.alive_ids()
    E = ids.size
    out_d, in_d = syn.out_degree(), syn.in_degree()
    res = {"n_synapses": int(E), "density": E / max(1, n * (n - 1)),
           "w_mean": float(syn.w[ids].mean()) if E else 0.0,
           "w_std": float(syn.w[ids].std()) if E else 0.0,
           "out_deg_mean": float(out_d.mean()), "out_deg_max": int(out_d.max(initial=0)),
           "in_deg_max": int(in_d.max(initial=0)),
           "isolated": int(((out_d == 0) & (in_d == 0)).sum())}
    if E:
        pre, post = syn.pre[ids], syn.post[ids]
        recip = sum(1 for p, q in zip(pre.tolist(), post.tolist()) if p in syn.out_map[q])
        res["reciprocity"] = recip / E
        d = np.linalg.norm(net.neurons.pos[pre] - net.neurons.pos[post], axis=1)
        lam = locality if locality is not None else float(net.cfg["init"]["locality"]) or 0.2
        res["local_frac"] = float((d < lam).mean())
        res["dist_mean"] = float(d.mean())
        res["delay_mean"] = float(syn.delay[ids].mean())
    return res


def _undirected_adj(net):
    adj = [set() for _ in range(net.n)]
    for i, d in enumerate(net.syn.out_map):
        for j in d:
            if i != j:
                adj[i].add(j)
                adj[j].add(i)
    return adj


def clustering(net, sample=300, rng=None):
    """Mean local clustering coefficient of the undirected skeleton, estimated
    on a random sample of neurons."""
    rng = rng if rng is not None else np.random.default_rng(0)
    adj = _undirected_adj(net)
    nodes = rng.choice(net.n, min(sample, net.n), replace=False)
    cs = []
    for v in nodes.tolist():
        nb = list(adj[v])
        k = len(nb)
        if k < 2:
            cs.append(0.0)
            continue
        links = sum(len(adj[a].intersection(nb)) for a in nb) / 2
        cs.append(links / (k * (k - 1) / 2))
    return float(np.mean(cs)) if cs else 0.0


def communities(net, iters=20, rng=None):
    """Weighted label propagation on the undirected skeleton (weights summed
    over both directions). Returns (labels, modularity Q)."""
    syn = net.syn
    ids = syn.alive_ids()
    return communities_from_edges(net.n, syn.pre[ids], syn.post[ids], syn.w[ids], iters, rng)


def communities_from_edges(n, pre, post, w, iters=20, rng=None):
    """Same as communities() on raw edge arrays (used by the viewer)."""
    rng = rng if rng is not None else np.random.default_rng(0)
    labels = np.arange(n)
    if len(pre) == 0:
        return labels, 0.0
    nbrs = [dict() for _ in range(n)]
    for p, q, w in zip(np.asarray(pre).tolist(), np.asarray(post).tolist(),
                       np.asarray(w).tolist()):
        if p == q:
            continue
        nbrs[p][q] = nbrs[p].get(q, 0.0) + w
        nbrs[q][p] = nbrs[q].get(p, 0.0) + w
    for _ in range(iters):
        changed = 0
        for v in rng.permutation(n).tolist():
            if not nbrs[v]:
                continue
            score = {}
            for u, w in nbrs[v].items():
                score[labels[u]] = score.get(labels[u], 0.0) + w
            best = max(score.values())
            cands = [lab for lab, s in score.items() if s == best]
            new = cands[0] if len(cands) == 1 else cands[int(rng.integers(len(cands)))]
            if new != labels[v]:
                labels[v] = new
                changed += 1
        if not changed:
            break
    _, labels = np.unique(labels, return_inverse=True)
    return labels, modularity(nbrs, labels)


def modularity(nbrs, labels):
    """Newman Q = sum_c [ L_c/m - (d_c/2m)^2 ] on a weighted undirected graph."""
    deg = np.array([sum(d.values()) for d in nbrs])
    two_m = deg.sum()
    if two_m <= 0:
        return 0.0
    k = labels.max() + 1
    inside = np.zeros(k)
    for v, d in enumerate(nbrs):
        lv = labels[v]
        for u, w in d.items():
            if labels[u] == lv:
                inside[lv] += w
    dc = np.bincount(labels, weights=deg, minlength=k)
    return float((inside / two_m - (dc / two_m) ** 2).sum())


def synchrony(net, window=None, bin_ticks=5):
    """Golomb chi^2 = Var_t(pop mean) / mean_i Var_t(s_i), on binned spikes
    from the recent history. 1 = fully synchronous, ~1/sqrt(N) = asynchronous."""
    window = window or (net.spike_hist.maxlen or 64)
    times, who = net.recent_spikes(window)
    nb = max(2, int(window) // bin_ticks)
    if times.size == 0:
        return 0.0
    b = np.clip((times - (net.t - window)) // bin_ticks, 0, nb - 1)
    M = np.zeros((net.n, nb))
    np.add.at(M, (who, b), 1.0)
    var_i = M.var(1).mean()
    if var_i <= 0:
        return 0.0
    return float(np.sqrt(M.mean(0).var() / var_i))


def changes(net):
    s = net.stats
    return {"formed": s["formed"], "pruned": s["pruned"],
            "rejected": dict(s["rejected"]), "stale": s["stale"],
            "dropped": net.wheel.dropped, "saturation_events": s["saturation_events"],
            "spikes": s["spikes"], "delivered": s["delivered"],
            "ltp": net.stdp.n_ltp, "ltd": net.stdp.n_ltd}


def summary(net, full=False):
    out = {"t": net.t}
    out.update(activity(net))
    out.update(structure(net))
    out.update(changes(net))
    out["synchrony"] = synchrony(net)
    if full:
        out["clustering"] = clustering(net)
        labels, q = communities(net)
        out["n_communities"] = int(labels.max() + 1)
        out["modularity"] = q
    return out


def selectivity(responses, labels, n_classes):
    """Per-neuron class selectivity in [0, 1]: (max_c - mean_c) / (max_c + mean_c)
    of mean response per class. `responses` is (samples, neurons)."""
    R = np.asarray(responses, np.float64)
    y = np.asarray(labels).astype(np.int64).ravel()
    means = np.stack([R[y == c].mean(0) if (y == c).any() else np.zeros(R.shape[1])
                      for c in range(n_classes)])
    mx, mu = means.max(0), means.mean(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        s = np.where(mx + mu > 0, (mx - mu) / (mx + mu), 0.0)
    return s
