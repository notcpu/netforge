"""
Input encoders and output decoders: the boundary between conventional data
and network activity. Both live outside the network.

An `InputPort` maps each input channel to `fanout` randomly chosen ordinary
neurons with fixed external gains. Those neurons keep their full recurrent
connectivity and are structurally identical to every other neuron. "Input
neuron" is a property of the port, not of the network.

Encoders turn one sample into a per-tick injection plan:

  CurrentEncoder     numerical/vector: constant current proportional to value
  RateEncoder        numerical/vector: Bernoulli spike trains, rate from value
  PopulationEncoder  scalar -> Gaussian tuning curves -> rates (fine-grained)
  TimeSeriesEncoder  (T, C) sequence: each row presented for `ticks_per_step`
  EventEncoder       explicit (tick, channel, magnitude) events

`present(net, plan)` drives the network through a plan and returns spike
counts. `Readout` turns activity into predictions with a linear map trained
by SGD. That is the only gradient-trained part, and it never reaches the
recurrent network (docs/DSNA.md section 4.9).
"""

import numpy as np


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))


class InputPort:
    def __init__(self, n_neurons, n_channels, fanout, gain, rng, exclude=None):
        self.n_channels = int(n_channels)
        self.fanout = int(fanout)
        pool = np.arange(n_neurons)
        if exclude is not None and len(exclude):
            pool = np.setdiff1d(pool, exclude)
        if self.fanout > pool.size:
            raise ValueError("input fanout larger than the eligible neuron pool")
        self.targets = np.stack([rng.choice(pool, self.fanout, replace=False)
                                 for _ in range(self.n_channels)])
        self.gains = np.full(self.targets.shape, float(gain))

    def neurons(self):
        return np.unique(self.targets)

    def state_dict(self):
        return {"targets": self.targets, "gains": self.gains}

    @classmethod
    def from_state_dict(cls, d):
        p = cls.__new__(cls)
        p.targets = np.array(d["targets"])
        p.gains = np.array(d["gains"])
        p.n_channels, p.fanout = p.targets.shape
        return p


class Encoder:
    """Base: subclasses implement plan(x, ticks, rng) -> list of per-tick
    (targets, currents) pairs (empty arrays for silent ticks)."""

    def __init__(self, port):
        self.port = port

    def channels_needed(self, n_features):
        return n_features

    def _inject_channels(self, ch, mag):
        tg = self.port.targets[ch].ravel()
        cur = (self.port.gains[ch] * np.asarray(mag)[:, None]).ravel()
        return tg, cur


class CurrentEncoder(Encoder):
    """I_c(t) = gain * relu(x_c) every tick, for standardised x."""

    def plan(self, x, ticks, rng):
        x = np.maximum(np.asarray(x, np.float64).ravel(), 0.0)
        ch = np.flatnonzero(x > 0)
        step = self._inject_channels(ch, x[ch]) if ch.size else (np.zeros(0, np.int64), np.zeros(0))
        return [step] * int(ticks)


class RateEncoder(Encoder):
    """Each tick channel c spikes with p = max_rate * sigmoid(x_c), which
    delivers `gain` to each of its target neurons."""

    def __init__(self, port, max_rate=0.3, center=0.0, slope=2.0):
        super().__init__(port)
        self.max_rate = float(max_rate)
        self.center, self.slope = float(center), float(slope)

    def rates(self, x):
        return self.max_rate * _sigmoid(self.slope * (np.asarray(x, np.float64).ravel() - self.center))

    def plan(self, x, ticks, rng):
        p = self.rates(x)
        spikes = rng.random((int(ticks), p.size)) < p
        out = []
        for row in spikes:
            ch = np.flatnonzero(row)
            out.append(self._inject_channels(ch, np.ones(ch.size)))
        return out


class PopulationEncoder(RateEncoder):
    """Each scalar feature drives `size` channels with Gaussian tuning curves
    centred on evenly spaced points of [-2.5, 2.5] (standardised units)."""

    def __init__(self, port, size=6, max_rate=0.3):
        super().__init__(port, max_rate)
        self.size = int(size)
        self.centres = np.linspace(-2.5, 2.5, self.size)
        self.width = (self.centres[1] - self.centres[0]) if self.size > 1 else 1.0

    def channels_needed(self, n_features):
        return n_features * self.size

    def rates(self, x):
        x = np.asarray(x, np.float64).ravel()
        r = np.exp(-0.5 * ((x[:, None] - self.centres[None, :]) / self.width) ** 2)
        return self.max_rate * r.ravel()


class TimeSeriesEncoder:
    """Presents a (T, C) sequence through an inner encoder, one row per
    `ticks_per_step` ticks, so temporal structure reaches the network in order."""

    def __init__(self, inner, ticks_per_step):
        self.inner = inner
        self.ticks_per_step = int(ticks_per_step)

    def plan(self, seq, ticks=None, rng=None):
        out = []
        for row in np.atleast_2d(seq):
            out.extend(self.inner.plan(row, self.ticks_per_step, rng))
        return out


class EventEncoder(Encoder):
    """Explicit events: iterable of (tick, channel, magnitude)."""

    def plan(self, events, ticks, rng=None):
        buckets = [[] for _ in range(int(ticks))]
        for tk, ch, mag in events:
            if 0 <= int(tk) < ticks:
                buckets[int(tk)].append((int(ch), float(mag)))
        out = []
        for b in buckets:
            if b:
                ch = np.array([c for c, _ in b])
                out.append(self._inject_channels(ch, np.array([m for _, m in b])))
            else:
                out.append((np.zeros(0, np.int64), np.zeros(0)))
        return out


def build_encoder(io_cfg, net, n_features, rng=None):
    rng = rng if rng is not None else net.rng
    kind = io_cfg.get("encoder", "rate")
    size = int(io_cfg.get("population_size", 6))
    n_ch = n_features * size if kind == "population" else n_features
    port = InputPort(net.n, n_ch, int(io_cfg.get("input_fanout", 8)),
                     float(io_cfg.get("input_gain", 1.2)), rng)
    if kind == "current":
        return CurrentEncoder(port)
    if kind == "population":
        return PopulationEncoder(port, size, float(io_cfg.get("max_rate", 0.3)))
    return RateEncoder(port, float(io_cfg.get("max_rate", 0.3)))


def present(net, plan, count_idx=None):
    """Drive `net` through a per-tick plan. Returns spike counts (n,) over the
    window. No recursion; one `step()` per tick."""
    counts = np.zeros(net.n, np.int64)
    for tg, cur in plan:
        if len(tg):
            net.inject(tg, cur)
        fired = net.step()
        if fired.size:
            counts[fired] += 1
    return counts if count_idx is None else counts[count_idx]


def idle(net, ticks):
    for _ in range(int(ticks)):
        net.step()


# ---------------------------------------------------------------------------
# Decoding
# ---------------------------------------------------------------------------

class Readout:
    """Linear decoder over network activity features.

    features = [spike counts / ticks] (+ [v / theta] at window end), standardised
    with running moments. Classification: softmax-CE. Regression: MSE.
    """

    def __init__(self, idx, n_out, kind, features="counts+potential",
                 lr=0.05, l2=1e-4, rng=None):
        self.idx = np.asarray(idx, np.int64)
        self.kind = kind                    # "classification" | "regression"
        self.features = features
        self.n_out = int(n_out)
        self.lr, self.l2 = float(lr), float(l2)
        f = self.idx.size * (2 if features == "counts+potential" else 1)
        rng = rng if rng is not None else np.random.default_rng(0)
        self.W = rng.normal(0, 0.01, (f, self.n_out))
        self.b = np.zeros(self.n_out)
        self.mu = np.zeros(f)
        self.var = np.ones(f)
        self.seen = 0

    def featurize(self, counts, net, ticks):
        feats = counts[self.idx] / float(max(1, ticks))
        if self.features == "counts+potential":
            v = net.potentials(self.idx) / net.neurons.theta[self.idx]
            feats = np.concatenate([feats, v])
        return feats

    def _norm(self, F, update):
        if update:
            for row in np.atleast_2d(F):
                self.seen += 1
                a = 1.0 / min(self.seen, 1000)
                d = row - self.mu
                self.mu += a * d
                self.var += a * (d * d - self.var)
        return (F - self.mu) / np.sqrt(self.var + 1e-6)

    def predict_raw(self, F):
        return self._norm(np.atleast_2d(F), False) @ self.W + self.b

    def predict(self, F):
        z = self.predict_raw(F)
        return z.argmax(1) if self.kind == "classification" else z

    def loss_and_grad(self, F, y):
        Z = F @ self.W + self.b
        B = F.shape[0]
        if self.kind == "classification":
            Z = Z - Z.max(1, keepdims=True)
            P = np.exp(Z)
            P /= P.sum(1, keepdims=True)
            yi = np.asarray(y).astype(np.int64).ravel()
            loss = float(-np.log(P[np.arange(B), yi] + 1e-12).mean())
            P[np.arange(B), yi] -= 1.0
            G = P / B
        else:
            Y = np.asarray(y, np.float64).reshape(B, -1)
            E = Z - Y
            loss = float((E ** 2).mean())
            G = 2.0 * E / (B * Y.shape[1])
        return loss, G

    def update(self, F, y):
        """One SGD step on a batch. Returns the pre-update loss."""
        F = self._norm(np.atleast_2d(F), True)
        loss, G = self.loss_and_grad(F, y)
        self.W -= self.lr * (F.T @ G + self.l2 * self.W)
        self.b -= self.lr * G.sum(0)
        return loss

    def evaluate(self, F, y):
        F = self._norm(np.atleast_2d(F), False)
        loss, _ = self.loss_and_grad(F, y)
        out = {"loss": loss}
        if self.kind == "classification":
            pred = (F @ self.W + self.b).argmax(1)
            out["acc"] = float((pred == np.asarray(y).ravel()).mean())
        return out

    def n_params(self):
        return int(self.W.size + self.b.size)

    def state_dict(self):
        return {k: getattr(self, k) for k in ("idx", "kind", "features", "n_out", "lr",
                                              "l2", "W", "b", "mu", "var", "seen")}

    @classmethod
    def from_state_dict(cls, d):
        r = cls.__new__(cls)
        for k, v in d.items():
            setattr(r, k, np.array(v, copy=True) if isinstance(v, np.ndarray) else v)
        return r
