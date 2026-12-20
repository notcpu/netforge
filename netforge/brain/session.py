"""
Runs inputs through a loaded checkpoint and records what happens tick by
tick, for the page to replay at whatever speed the user picks.

One presentation follows the path the trainer and `dsna test` use:
optionally reset activity, then drive the encoder's plan for present_ticks,
read out, then rest_ticks of idle activity. For each tick it records:
  s  the neurons that spiked
  c  the input channels that fired (rate/population encoders) or were
     driven (current encoder)
  e  the running estimate. This is the readout applied to the spike counts
     so far, scaled up to a full window. It is only a preview: the real
     answer is the readout at the end of the window, which is `final`.

Plasticity is off: presenting inputs never changes the network.
"""

import threading

import numpy as np


def _softmax(z):
    z = z - z.max()
    e = np.exp(z)
    return e / e.sum()


class Session:
    def __init__(self, src, seed=0):
        if src.model is None:
            raise ValueError("this file has no encoder/readout; open a checkpoint (.pt)")
        self.src = src
        self.model = src.model
        self.model.net.plastic = False
        self.rng = np.random.default_rng(seed)
        self.lock = threading.Lock()
        tg = np.asarray(self.model.encoder.port.targets)
        self.fanout = tg.shape[1]
        self._row_to_ch = {row.tobytes(): c for c, row in enumerate(tg.astype(np.int64))}

    def _channels(self, tg):
        if not len(tg):
            return []
        rows = np.asarray(tg, np.int64).reshape(-1, self.fanout)
        return [self._row_to_ch.get(r.tobytes(), -1) for r in rows]

    def _readout(self, counts, ticks):
        rd, net = self.model.readout, self.model.net
        f = rd.featurize(counts, net, ticks)
        raw = rd.predict_raw(f)[0]
        if rd.kind == "classification":
            p = _softmax(raw)
            return {"class": int(p.argmax()), "probs": np.round(p, 4).tolist()}
        pred = np.atleast_1d(np.asarray(rd.predict(f), np.float64)[0])
        return {"value": float(pred[0]), "values": np.round(pred, 4).tolist()}

    def channel_drive(self, z):
        enc = self.model.encoder
        if hasattr(enc, "rates"):
            r = enc.rates(z)
            return (r / max(float(getattr(enc, "max_rate", 1.0)), 1e-9)).tolist()
        x = np.maximum(np.asarray(z, np.float64).ravel(), 0)
        return (x / max(x.max(), 1.0)).tolist()

    def present(self, x_raw):
        x = np.asarray(x_raw, np.float64).ravel()
        if x.size != self.src.x_mean.size:
            raise ValueError(f"expected {self.src.x_mean.size} input value(s), got {x.size}")
        z = (x - self.src.x_mean) / self.src.x_std
        with self.lock:
            m, net = self.model, self.model.net
            if m.reset_between:
                net.reset_activity()
            P = m.present_ticks
            plan = m.encoder.plan(z, P, self.rng)
            counts = np.zeros(net.n, np.int64)
            frames = []
            for k, (tg, cur) in enumerate(plan):
                if len(tg):
                    net.inject(tg, cur)
                fired = net.step()
                if fired.size:
                    counts[fired] += 1
                est = self._readout(counts * (P / (k + 1)), P)
                frames.append({"s": fired.tolist(), "c": self._channels(tg), "e": est})
            final = self._readout(counts, P)
            for _ in range(m.rest_ticks):
                fired = net.step()
                frames.append({"s": fired.tolist(), "c": [], "e": final, "rest": 1})
        return {"input": x.tolist(), "z": np.round(z, 4).tolist(),
                "drive": np.round(self.channel_drive(z), 4).tolist(),
                "frames": frames, "final": final, "present_ticks": P,
                "rest_ticks": m.rest_ticks, "kind": m.readout.kind}
