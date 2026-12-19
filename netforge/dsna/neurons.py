"""
Neuron state and neuron models.

State is struct-of-arrays: `NeuronState.v[i]` is neuron i's membrane potential.
That keeps per-tick updates vectorised over just the neurons that received
input, while `NeuronView` (see network.py) still presents any neuron as one
self-contained unit for inspection.

A neuron model is any object with:

    integrate(state, idx, current, t, max_spikes) -> fired_idx
    potential(state, idx, t) -> decayed v without mutating state
    reset_state(state)

Only LIF is implemented. Add a model by writing a class with those three
methods and registering it in `build_neuron_model`.
"""

import numpy as np


class NeuronState:
    """Every per-neuron quantity, one array each. Index = neuron id."""

    FIELDS = ("v", "theta", "tau_m", "t_last", "refractory_until", "last_spike",
              "y_trace", "y_t", "spike_count", "window_count", "rate",
              "resource", "inhibitory", "pos")

    def __init__(self, n, dims=2):
        self.n = int(n)
        self.v = np.zeros(n, np.float64)            # membrane potential
        self.theta = np.ones(n, np.float64)         # firing threshold
        self.tau_m = np.full(n, 20.0)               # membrane time constant (ms)
        self.t_last = np.zeros(n, np.int64)         # tick v was last brought up to date
        self.refractory_until = np.zeros(n, np.int64)
        self.last_spike = np.full(n, -(1 << 40), np.int64)
        self.y_trace = np.zeros(n, np.float64)      # postsynaptic STDP trace
        self.y_t = np.zeros(n, np.int64)
        self.spike_count = np.zeros(n, np.int64)    # lifetime
        self.window_count = np.zeros(n, np.int64)   # since last homeostasis update
        self.rate = np.zeros(n, np.float64)         # EMA spikes/tick
        self.resource = np.zeros(n, np.float64)     # structural-plasticity budget
        self.inhibitory = np.zeros(n, bool)
        self.pos = np.zeros((n, int(dims)), np.float64)

    def nbytes(self):
        return int(sum(getattr(self, f).nbytes for f in self.FIELDS))

    def state_dict(self):
        return {f: getattr(self, f).copy() for f in self.FIELDS}

    def load_state_dict(self, d):
        for f in self.FIELDS:
            setattr(self, f, np.array(d[f], copy=True))
        self.n = int(self.v.shape[0])


class LIFModel:
    """Leaky integrate-and-fire, evaluated lazily (docs/DSNA.md section 4.1).

    v(t) = v_rest + (v(t_last) - v_rest) * exp(-(t - t_last) * dt / tau_m)

    A neuron that receives nothing is never touched; its decay is applied in
    closed form the next time it does receive input.
    """

    def __init__(self, cfg, dt=1.0):
        self.v_rest = float(cfg.get("v_rest", 0.0))
        self.v_reset = float(cfg.get("v_reset", 0.0))
        self.refractory = int(cfg.get("refractory", 2))
        self.subtract = cfg.get("reset_mode", "reset") == "subtract"
        self.dt = float(dt)
        self.last_n_over = 0

    def potential(self, s, idx, t):
        """Decayed membrane potential at tick t (read-only)."""
        dt = (t - s.t_last[idx]).astype(np.float64) * self.dt
        return self.v_rest + (s.v[idx] - self.v_rest) * np.exp(-dt / s.tau_m[idx])

    def integrate(self, s, idx, current, t, max_spikes=0):
        """Apply this tick's input to neurons `idx` (unique). Returns fired ids.

        Refractory neurons ignore input and stay at v_reset. If more than
        `max_spikes` neurons cross threshold, only the most depolarised fire;
        the rest are clamped just below threshold (counted by the caller as a
        saturation event).
        """
        self.last_n_over = 0
        if idx.size == 0:
            return idx
        v = self.potential(s, idx, t)
        refr = t < s.refractory_until[idx]
        v = np.where(refr, self.v_reset, v + current)
        s.v[idx] = v
        s.t_last[idx] = t
        over = v >= s.theta[idx]
        fired = idx[over]
        self.last_n_over = int(fired.size)
        if max_spikes and fired.size > max_spikes:
            margin = (v - s.theta[idx])[over]
            keep = np.argpartition(-margin, max_spikes - 1)[:max_spikes]
            held = np.setdiff1d(fired, fired[keep], assume_unique=True)
            s.v[held] = np.nextafter(s.theta[held], -np.inf)
            fired = np.sort(fired[keep])
        if fired.size:
            if self.subtract:
                s.v[fired] -= s.theta[fired]
            else:
                s.v[fired] = self.v_reset
            s.refractory_until[fired] = t + 1 + self.refractory
            s.last_spike[fired] = t
            s.spike_count[fired] += 1
            s.window_count[fired] += 1
        return fired

    def reset_state(self, s, t):
        """Clear membrane state (between independent samples). Weights,
        thresholds and learning state are untouched."""
        s.v[:] = self.v_rest
        s.t_last[:] = t
        s.refractory_until[:] = 0
        s.y_trace[:] = 0.0
        s.y_t[:] = t


def build_neuron_model(cfg, dt=1.0):
    kind = str(cfg.get("model", "lif")).lower()
    if kind == "lif":
        return LIFModel(cfg, dt)
    raise ValueError(f"unknown neuron model {kind!r}")
