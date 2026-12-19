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
    """w <- w_rest + (w - w_rest) * (1 - rate)^interval."""

    def __init__(self, cfg):
        self.enabled = bool(cfg.get("enabled", True))
        self.rate = float(cfg.get("rate", 2e-5))
        self.w_rest = float(cfg.get("w_rest", 0.0))
        self.interval = max(1, int(cfg.get("interval", 100)))

    def step(self, net):
        syn = net.syn
        ids = syn.alive_ids()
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
