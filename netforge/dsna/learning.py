"""
Local synaptic learning rules. Each rule is independent and independently
switchable; several can be active at once. None of them uses gradients.

Mathematics: docs/DSNA.md section 4.3 - 4.6.

  STDP          event-driven, delay-aware, pair-based traces; direct or
                reward-gated (three-factor, eligibility traces)
  Oja-Hebbian   periodic, rate-based, self-normalising
  decay         periodic multiplicative relaxation toward w_rest
  homeostasis   periodic intrinsic plasticity of thresholds

All rules act on weight *magnitudes* and clip to [w_min, w_max].
"""

import math

import numpy as np


class STDP:
    """Pair-based STDP with one presynaptic trace per synapse (updated at
    arrival, so propagation delay is respected) and one postsynaptic trace per
    neuron.

        arrival of s at t:  x_s <- x_s e^{-(t-t_x)/tau+} + 1;  dw_s = -A- y_j(t)
        spike of j at t:    y_j <- y_j e^{-(t-t_y)/tau-} + 1;  dw_s = +A+ x_s(t)  for s into j
    """

    def __init__(self, cfg):
        self.enabled = bool(cfg.get("enabled", True))
        self.reward_mode = cfg.get("mode", "direct") == "reward"
        self.a_plus = float(cfg.get("a_plus", 0.008))
        self.a_minus = float(cfg.get("a_minus", 0.009))
        self.tau_plus = float(cfg.get("tau_plus", 20.0))
        self.tau_minus = float(cfg.get("tau_minus", 20.0))
        self.tau_elig = float(cfg.get("tau_elig", 200.0))
        self.reward_lr = float(cfg.get("reward_lr", 1.0))
        self.inhibitory_plastic = bool(cfg.get("inhibitory_plastic", False))
        self.n_ltp = 0
        self.n_ltd = 0

    def _plastic(self, net, sids):
        if self.inhibitory_plastic or sids.size == 0:
            return sids
        return sids[~net.neurons.inhibitory[net.syn.pre[sids]]]

    def _apply(self, syn, sids, dw):
        if self.reward_mode:
            syn.elig[sids] += dw
        else:
            syn.w[sids] = np.clip(syn.w[sids] + dw, syn.w_min, syn.w_max)

    def on_arrival(self, net, sids, t, learn=True):
        """Called with the (valid, unique) synapses delivering at tick t."""
        syn, ns = net.syn, net.neurons
        # presynaptic trace update happens for every synapse so the trace is
        # correct whether or not this synapse is plastic
        syn.x_trace[sids] = syn.x_trace[sids] * np.exp(
            -(t - syn.x_t[sids]) / self.tau_plus) + 1.0
        syn.x_t[sids] = t
        if not (self.enabled and learn):
            return
        sids = self._plastic(net, sids)
        if sids.size == 0:
            return
        post = syn.post[sids]
        y = ns.y_trace[post] * np.exp(-(t - ns.y_t[post]) / self.tau_minus)
        hit = y > 1e-6
        if hit.any():
            self._apply(syn, sids[hit], -self.a_minus * y[hit])
            self.n_ltd += int(hit.sum())

    def on_spikes(self, net, fired, t, learn=True):
        """Called with the neurons that fired at tick t."""
        ns, syn = net.neurons, net.syn
        ns.y_trace[fired] = ns.y_trace[fired] * np.exp(
            -(t - ns.y_t[fired]) / self.tau_minus) + 1.0
        ns.y_t[fired] = t
        if not (self.enabled and learn):
            return
        ptr, ids = syn.csr_in()
        sids = self._plastic(net, syn.gather(ptr, ids, fired))
        if sids.size == 0:
            return
        x = syn.x_trace[sids] * np.exp(-(t - syn.x_t[sids]) / self.tau_plus)
        hit = x > 1e-6
        if hit.any():
            self._apply(syn, sids[hit], self.a_plus * x[hit])
            self.n_ltp += int(hit.sum())

    def decay_eligibility(self, syn, ticks):
        if self.reward_mode and syn.top:
            syn.elig[:syn.top] *= math.exp(-ticks / self.tau_elig)

    def apply_reward(self, syn, reward):
        """Three-factor update: w += lr * reward * eligibility."""
        if not (self.enabled and self.reward_mode) or syn.top == 0:
            return 0
        ids = syn.alive_ids()
        dw = self.reward_lr * float(reward) * syn.elig[ids]
        syn.w[ids] = np.clip(syn.w[ids] + dw, syn.w_min, syn.w_max)
        return int(np.count_nonzero(dw))


class OjaHebbian:
    """dw = eta * (r_pre * r_post - alpha * r_post^2 * w), every `interval` ticks.
    Rates are spikes/tick (EMA), so eta is scaled by interval."""

    def __init__(self, cfg):
        self.enabled = bool(cfg.get("enabled", False))
        self.eta = float(cfg.get("eta", 0.5))
        self.alpha = float(cfg.get("alpha", 1.0))
        self.interval = max(1, int(cfg.get("interval", 100)))

    def step(self, net):
        syn, r = net.syn, net.neurons.rate
        ids = syn.alive_ids()
        if ids.size == 0:
            return
        rp, rq = r[syn.pre[ids]], r[syn.post[ids]]
        w = syn.w[ids]
        dw = self.eta * self.interval * (rp * rq - self.alpha * rq * rq * w)
        syn.w[ids] = np.clip(w + dw, syn.w_min, syn.w_max)


class SynapticDecay:
    """w <- w_rest + (w - w_rest) * (1 - rate)^interval.

    Only for synapses STDP can also strengthen. Decay is the counterweight to
    potentiation, and applying it to non-plastic (inhibitory) synapses only
    erodes them: inhibition faded to ~0, they were pruned, and the network
    went into runaway bursts."""

    def __init__(self, cfg):
        self.enabled = bool(cfg.get("enabled", True))
        self.rate = float(cfg.get("rate", 2e-5))
        self.w_rest = float(cfg.get("w_rest", 0.0))
        self.interval = max(1, int(cfg.get("interval", 100)))

    def step(self, net):
        syn = net.syn
        ids = syn.alive_ids()
        if not net.stdp.inhibitory_plastic:
            ids = ids[~net.neurons.inhibitory[syn.pre[ids]]]
        if ids.size == 0 or self.rate <= 0:
            return
        f = (1.0 - self.rate) ** self.interval
        syn.w[ids] = np.clip(self.w_rest + (syn.w[ids] - self.w_rest) * f,
                             syn.w_min, syn.w_max)


class Homeostasis:
    """Rate EMA + threshold adaptation toward target_rate.

        r <- (1-a) r + a * count/interval,    a = interval / tau_rate
        theta <- clip(theta + eta * (r - r*) / r*, theta_min, theta_max)

    The rate estimate is maintained even when adaptation is off, because
    Hebbian learning and the metrics read it.
    """

    def __init__(self, cfg):
        self.enabled = bool(cfg.get("enabled", True))
        self.target = float(cfg.get("target_rate", 0.02))
        self.eta = float(cfg.get("eta", 0.01))
        self.tau = float(cfg.get("tau_rate", 1000.0))
        self.theta_min = float(cfg.get("theta_min", 0.3))
        self.theta_max = float(cfg.get("theta_max", 5.0))
        self.interval = max(1, int(cfg.get("interval", 20)))

    def update_rates(self, ns):
        a = min(1.0, self.interval / self.tau)
        ns.rate += a * (ns.window_count / self.interval - ns.rate)
        ns.window_count[:] = 0

    def adapt(self, ns):
        if not self.enabled:
            return
        ns.theta += self.eta * (ns.rate - self.target) / self.target
        np.clip(ns.theta, self.theta_min, self.theta_max, out=ns.theta)


class SynapticScaling:
    """Multiplicative synaptic scaling (homeostatic). Each neuron's summed
    excitatory input weight S_j is pulled toward a target T:

        w_ij <- w_ij * (1 + eta * (T / S_j - 1))    for excitatory i -> j

    In mode "cap" it only scales down (S_j > T). STDP can still move weight
    between a neuron's inputs, but it can no longer inflate all of them. That
    inflation is what drove weights from 0.25 to ~0.8 and made the network
    burst at the spike cap for every input.

    T = target_in, or when 0: (1 - inhibitory_fraction) * out_degree *
    w_mean * 1.2, the starting average plus 20% headroom.
    """

    def __init__(self, cfg, net_cfg):
        self.enabled = bool(cfg.get("enabled", True))
        self.eta = float(cfg.get("eta", 0.5))
        self.interval = max(1, int(cfg.get("interval", 100)))
        self.cap_only = cfg.get("mode", "cap") == "cap"
        t = float(cfg.get("target_in", 0.0) or 0.0)
        if t <= 0:
            ic = net_cfg["init"]
            t = ((1.0 - float(net_cfg["inhibitory_fraction"])) * float(ic["out_degree"])
                 * float(ic["w_mean"]) * 1.2)
            if t <= 0:             # no initial wiring: no meaningful automatic target
                self.enabled = False
        self.target = max(t, 1e-6)

    def _eta(self, ticks):
        return 1.0 - (1.0 - min(self.eta, 1.0)) ** max(ticks / self.interval, 0.0)

    def step(self, net, ticks=None):
        syn = net.syn
        ids = syn.alive_ids()
        if ids.size == 0:
            return
        exc = ids[~net.neurons.inhibitory[syn.pre[ids]]]
        post = syn.post[exc]
        S = np.bincount(post, weights=syn.w[exc], minlength=net.n)
        ratio = self.target / np.maximum(S, 1e-12)
        if self.cap_only:
            ratio = np.minimum(ratio, 1.0)
        f = 1.0 + self._eta(self.interval if ticks is None else ticks) * (ratio - 1.0)
        syn.w[exc] = np.clip(syn.w[exc] * f[post], syn.w_min, syn.w_max)

    def scale_torch(self, eng, w, ticks):
        import torch
        exc = eng.exc_in
        S = torch.zeros(eng.N, device=w.device, dtype=w.dtype).index_add_(0, eng.post, w * exc)
        ratio = self.target / S.clamp(min=1e-12)
        if self.cap_only:
            ratio = ratio.clamp(max=1.0)
        f = 1.0 + self._eta(ticks) * (ratio - 1.0)
        return torch.where(exc > 0, w * f[eng.post], w).clamp(eng.net.syn.w_min, eng.net.syn.w_max)
