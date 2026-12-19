"""
Structural plasticity: the network rewires itself.

Runs every `interval` ticks, independently of synaptic weight learning
(docs/DSNA.md section 4.7):

  pruning    remove synapses with w < prune_threshold that are at least
             min_age ticks old (new synapses get a grace period to prove
             themselves)
  formation  correlation-driven, never random: a candidate i -> j is drawn
             from a spike of i shortly *before* a spike of j (the causal
             order STDP rewards). It is created only if its score clears
             formation_threshold, the neuron can pay formation_cost from its
             resource budget, degree caps allow it, and the per-step cap has
             not been reached.

Growth is bounded three ways (threshold, resource budget, per-step cap) plus
the hard max_out / max_in degree limits, so there is no uncontrolled growth.
"""

import numpy as np

from .synapses import OK


class StructuralPlasticity:
    def __init__(self, cfg, tau_plus=20.0, delay_min=1, delay_per_distance=0.0):
        self.enabled = bool(cfg.get("enabled", True))
        self.interval = max(1, int(cfg.get("interval", 250)))
        self.prune_threshold = float(cfg.get("prune_threshold", 0.02))
        self.min_age = int(cfg.get("min_age", 2000))
        self.threshold = float(cfg.get("formation_threshold", 0.3))
        self.window = max(1, int(cfg.get("window", 20)))
        self.locality = float(cfg.get("locality", 0.3))
        self.candidates = max(0, int(cfg.get("candidates_per_step", 200)))
        self.max_new = max(0, int(cfg.get("max_new_per_step", 20)))
        self.cost = float(cfg.get("formation_cost", 1.0))
        self.resource_max = float(cfg.get("resource_max", 3.0))
        self.regen = float(cfg.get("resource_regen", 0.002))
        self.w_new = float(cfg.get("w_new", 0.1))
        self.tau_plus = float(tau_plus)
        self.delay_min = int(delay_min)
        self.delay_per_distance = float(delay_per_distance)

    # -- pruning ------------------------------------------------------------

    def prune(self, net):
        syn, t = net.syn, net.t
        ids = syn.alive_ids()
        if ids.size == 0:
            return 0
        weak = ids[(syn.w[ids] < self.prune_threshold) &
                   (t - syn.born[ids] >= self.min_age)]
        for sid in weak:
            net.log_removal(int(sid))
            syn.remove(int(sid))
        return int(weak.size)

    # -- formation ----------------------------------------------------------

    def candidates_from_history(self, net):
        """Proposals (pre, post, score) from recent causal spike pairs."""
        times, who = net.recent_spikes(self.window)
        empty = (np.zeros(0, np.int64),) * 2 + (np.zeros(0),)
        if times.size < 2 or self.candidates == 0:
            return empty
        rng = net.rng
        k = min(self.candidates, times.size)
        pick = rng.choice(times.size, size=k, replace=False)
        tj, j = times[pick], who[pick]
        lo = np.searchsorted(times, tj - self.window, "left")
        hi = np.searchsorted(times, tj, "left")          # strictly earlier spikes
        ok = hi > lo
        if not ok.any():
            return empty
        tj, j, lo, hi = tj[ok], j[ok], lo[ok], hi[ok]
        idx = lo + (rng.random(lo.size) * (hi - lo)).astype(np.int64)
        i, ti = who[idx], times[idx]
        score = np.exp(-(tj - ti) / self.tau_plus)
        if self.locality > 0:
            d = np.linalg.norm(net.neurons.pos[i] - net.neurons.pos[j], axis=1)
            score = score * np.exp(-d / self.locality)
        keep = score >= self.threshold
        if not net.syn.allow_self:
            keep &= i != j
        return i[keep], j[keep], score[keep]

    def form(self, net):
        pre, post, score = self.candidates_from_history(net)
        if pre.size == 0 or self.max_new == 0:
            return 0
        syn, ns = net.syn, net.neurons
        made = 0
        tried = set()
        for c in np.argsort(-score, kind="stable"):
            i, j = int(pre[c]), int(post[c])
            if (i, j) in tried:
                continue
            tried.add((i, j))
            if ns.resource[i] < self.cost:
                net.stats["rejected"]["resource"] += 1
                continue
            d = float(np.linalg.norm(ns.pos[i] - ns.pos[j]))
            delay = self.delay_min + int(round(d * self.delay_per_distance))
            sid, why = syn.add(i, j, self.w_new, delay, net.t)
            if why != OK:
                net.stats["rejected"][why] = net.stats["rejected"].get(why, 0) + 1
                continue
            ns.resource[i] -= self.cost
            made += 1
            if made >= self.max_new:
                break
        return made

    def step(self, net):
        ns = net.neurons
        ns.resource = np.minimum(self.resource_max,
                                 ns.resource + self.regen * self.interval)
        pruned = self.prune(net)
        formed = self.form(net)
        net.stats["pruned"] += pruned
        net.stats["formed"] += formed
        return formed, pruned
