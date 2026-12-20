"""
The DSNA simulation engine.

`Network.step()` advances one tick:

  1. pop everything due now from the timing wheel (synaptic + external)
  2. drop stale events (synapse removed since emission: gen mismatch)
  3. STDP arrival-side update (presynaptic traces, LTD)
  4. sum signed weighted input per target neuron (np.bincount), clamp
  5. integrate only the touched neurons (lazy LIF); collect spikes, capped
  6. STDP spike-side update (postsynaptic traces, LTP)
  7. schedule the spikes' outgoing synapses at t + delay
  8. periodic rules: eligibility decay, homeostasis, decay, Hebbian, structural

Cost per tick is O(events + spikes x fan-out). Silent neurons cost nothing.

The engine knows nothing about datasets, training, or drawing. Encoders call
`inject`, decoders read `neurons`, the trainer calls `step`, and the viewer
reads `snapshot()`.
"""

from collections import deque
from dataclasses import dataclass, field

import numpy as np

from .config import backfill_dsna_cfg
from .learning import STDP, Homeostasis, OjaHebbian, SynapticDecay, SynapticScaling
from .neurons import NeuronState, build_neuron_model
from .scheduler import TimingWheel
from .structural import StructuralPlasticity
from .synapses import OK, SynapseStore


@dataclass
class NeuronView:
    """One neuron presented as a self-contained unit (inspection/tests)."""
    id: int
    v: float
    threshold: float
    refractory: bool
    inhibitory: bool
    tau_m: float
    rate: float
    last_spike: int
    spike_count: int
    resource: float
    post_trace: float
    position: tuple
    outgoing: list = field(default_factory=list)   # [(post, w, delay, sid)]
    incoming: list = field(default_factory=list)   # [(pre, w, delay, sid)]


def _new_stats():
    return {"ticks": 0, "spikes": 0, "delivered": 0, "stale": 0,
            "saturation_events": 0, "formed": 0, "pruned": 0,
            "external": 0, "rejected": {"resource": 0}}


class Network:
    def __init__(self, cfg=None, seed=0, build=True):
        self.cfg = backfill_dsna_cfg(cfg or {})
        c = self.cfg
        self.seed = int(seed)
        self.rng = np.random.default_rng(self.seed)
        self.n = int(c["n_neurons"])
        self.t = 0
        self.plastic = bool(c["learning"]["enabled"])

        nc, sc, lc, ic = c["neuron"], c["synapse"], c["learning"], c["init"]
        self.model = build_neuron_model(nc, float(c["dt"]))
        self.neurons = NeuronState(self.n, int(c["space_dims"]))
        self.syn = SynapseStore(self.n, capacity=max(64, int(self.n * ic["out_degree"] * 1.25)),
                                allow_self=sc["allow_self"], max_out=sc["max_out"],
                                max_in=sc["max_in"], w_min=sc["w_min"],
                                w_max=sc["w_max"], max_delay=sc["max_delay"])
        self.wheel = TimingWheel(sc["max_delay"], c["safety"]["max_queue_events"])
        self.inh_gain = float(sc["inhibitory_gain"])

        self.stdp = STDP(lc["stdp"])
        self.hebb = OjaHebbian(lc["hebbian"])
        self.decay = SynapticDecay(lc["decay"])
        self.homeo = Homeostasis(lc["homeostasis"])
        self.scaling = SynapticScaling(lc["scaling"], c)
        st = c["structural"]
        self.structural = StructuralPlasticity(
            st, tau_plus=lc["stdp"]["tau_plus"], delay_min=ic["delay_min"],
            delay_per_distance=ic["delay_per_distance"])

        ms = int(c["safety"]["max_spikes_per_tick"])
        self.max_spikes = ms if ms > 0 else max(32, self.n // 10)
        self.max_input = float(c["safety"]["max_input"])
        self.bg_rate = float(c["background_rate"])
        self.bg_current = float(c["background_current"])

        hist = max(int(st["window"]), 64)
        self.spike_hist = deque(maxlen=hist)          # (t, fired ids)
        self.removed_log = deque(maxlen=2000)         # (t, pre, post)
        self.stats = _new_stats()
        self.on_spike = None                          # optional observer(t, fired)

        if build:
            self._init_neurons()
            self._init_synapses()

    # -- construction -------------------------------------------------------

    def _init_neurons(self):
        c, ns, rng = self.cfg, self.neurons, self.rng
        nc = c["neuron"]
        ns.pos[:] = rng.random(ns.pos.shape)
        n_inh = int(round(self.n * float(c["inhibitory_fraction"])))
        ns.inhibitory[rng.choice(self.n, n_inh, replace=False)] = True
        th = float(nc["threshold"])
        ns.theta[:] = th * (1 + float(nc["threshold_jitter"]) * rng.standard_normal(self.n))
        np.clip(ns.theta, float(nc["v_reset"]) + 1e-3, None, out=ns.theta)
        tau = float(nc["tau_m"])
        ns.tau_m[:] = tau * np.clip(1 + float(nc["tau_jitter"]) * rng.standard_normal(self.n),
                                    0.1, None)
        ns.v[:] = float(nc["v_rest"])
        ns.resource[:] = float(c["structural"]["resource_max"])

    def _init_synapses(self):
        """Distance-biased random wiring (no layers, no mandated direction).

        Each neuron draws k distinct targets without replacement, with weight
        exp(-d/locality), via the exponential-race (Gumbel-top-k) trick:
        the k smallest keys d/locality + log(E), E ~ Exp(1). This is exact
        for n <= 8000 (chunked distance rows, never an N x N array). Above
        that, targets come from a uniform candidate sample of max(32k, 2048)
        neurons per row: O(N k) instead of O(N^2).
        """
        c, ns, rng = self.cfg, self.neurons, self.rng
        ic, sc = c["init"], c["synapse"]
        k = int(round(float(ic["out_degree"])))
        k = min(k, int(sc["max_out"]), self.n - (0 if sc["allow_self"] else 1))
        if k <= 0:
            return
        lam = float(ic["locality"])
        n = self.n
        exact = n <= 8000
        width = n if exact else min(n, max(32 * k, 2048))
        chunk = max(1, min(n, 4_000_000 // max(1, width)))
        P = ns.pos.astype(np.float32)
        pres, posts = [], []
        for s in range(0, n, chunk):
            rows = np.arange(s, min(n, s + chunk))
            r = np.arange(rows.size)
            if exact:
                cand = None
                diff = P[None, :, :] - P[rows][:, None, :]
            else:
                cand = rng.integers(0, n, (rows.size, width))
                diff = P[cand] - P[rows][:, None, :]
            key = np.log(np.maximum(rng.standard_exponential((rows.size, width), dtype=np.float32),
                                    np.float32(1e-30)))
            if lam > 0:
                key += np.sqrt(np.einsum("ijk,ijk->ij", diff, diff)) / np.float32(lam)
            if not sc["allow_self"]:
                if exact:
                    key[r, rows] = np.inf
                else:
                    key[cand == rows[:, None]] = np.inf
            top = np.argpartition(key, k - 1, axis=1)[:, :k]
            tg = top if exact else np.take_along_axis(cand, top, axis=1)
            pres.append(np.repeat(rows, k))
            posts.append(tg.ravel())
        pre = np.concatenate(pres)
        post = np.concatenate(posts)
        w = rng.normal(float(ic["w_mean"]), float(ic["w_std"]), pre.size)
        d = np.linalg.norm(ns.pos[pre] - ns.pos[post], axis=1)
        delay = np.clip(rng.integers(int(ic["delay_min"]), int(ic["delay_max"]) + 1, pre.size)
                        + np.round(d * float(ic["delay_per_distance"])).astype(np.int64),
                        1, int(sc["max_delay"]))
        self.syn.add_many(pre, post, w, delay, 0)   # refuses duplicates / caps itself

    # -- topology API -------------------------------------------------------

    def connect(self, pre, post, w, delay=1):
        """Create pre -> post. Returns (sid, reason)."""
        return self.syn.add(pre, post, w, delay, self.t)

    def disconnect(self, pre, post):
        sid = self.syn.find(pre, post)
        if sid < 0:
            return False
        self.log_removal(sid)
        return self.syn.remove(sid)

    def log_removal(self, sid):
        self.removed_log.append((self.t, int(self.syn.pre[sid]), int(self.syn.post[sid])))

    # -- input --------------------------------------------------------------

    def inject(self, targets, currents, delay=0):
        """External input arriving at tick t + delay (0 = this tick)."""
        if not 0 <= delay <= self.wheel.size - 1:
            raise ValueError("inject delay outside the wheel")
        k = self.wheel.schedule_external(self.t + delay, targets, currents)
        self.stats["external"] += k
        return k

    # -- the tick -----------------------------------------------------------

    def step(self):
        t = self.t
        ns, syn = self.neurons, self.syn

        if self.bg_rate > 0:
            m = self.rng.binomial(self.n, self.bg_rate)
            if m:
                self.wheel.schedule_external(t, self.rng.choice(self.n, m, replace=False),
                                             self.bg_current)

        sids, gens, ext_t, ext_c = self.wheel.pop(t)

        if sids.size:
            ok = syn.alive[sids] & (syn.gen[sids] == gens)
            if not ok.all():
                self.stats["stale"] += int((~ok).sum())
                sids = sids[ok]
        if sids.size:
            self.stats["delivered"] += int(sids.size)
            pre = syn.pre[sids]
            sign = np.where(ns.inhibitory[pre], -self.inh_gain, 1.0)
            cur = syn.w[sids] * sign
            tgt = syn.post[sids].astype(np.int64)
            # traces always advance; weights change only while plastic
            self.stdp.on_arrival(self, sids, t, learn=self.plastic)
            if ext_t.size:
                tgt = np.concatenate([tgt, ext_t])
                cur = np.concatenate([cur, ext_c])
        else:
            tgt, cur = ext_t, ext_c

        fired = tgt[:0]
        if tgt.size:
            touched, inv = np.unique(tgt, return_inverse=True)
            total = np.bincount(inv, weights=cur, minlength=touched.size)
            np.clip(total, -self.max_input, self.max_input, out=total)
            before = self.stats["spikes"]
            fired = self.model.integrate(ns, touched, total, t, self.max_spikes)
            if self.model.last_n_over > self.max_spikes:
                self.stats["saturation_events"] += 1
            self.stats["spikes"] = before + int(fired.size)

        if fired.size:
            self.stdp.on_spikes(self, fired, t, learn=self.plastic)
            ptr, ids = syn.csr_out()
            out = syn.gather(ptr, ids, fired)
            if out.size:
                self.wheel.schedule_synaptic(t, out, syn.gen[out],
                                             syn.delay[out].astype(np.int64))
            self.spike_hist.append((t, fired))
            if self.on_spike is not None:
                self.on_spike(t, fired)

        self.t = t + 1
        self.stats["ticks"] += 1
        self._periodic()
        return fired

    def _periodic(self):
        t = self.t
        h = self.homeo
        if t % h.interval == 0:
            h.update_rates(self.neurons)
            if self.plastic:
                h.adapt(self.neurons)
        if not self.plastic:
            return
        if self.stdp.reward_mode and t % 10 == 0:
            self.stdp.decay_eligibility(self.syn, 10)
        if self.decay.enabled and t % self.decay.interval == 0:
            self.decay.step(self)
        if self.hebb.enabled and t % self.hebb.interval == 0:
            self.hebb.step(self)
        if self.scaling.enabled and t % self.scaling.interval == 0:
            self.scaling.step(self)
        if self.structural.enabled and t % self.structural.interval == 0:
            self.structural.step(self)

    def run(self, ticks):
        """Advance `ticks` ticks. Returns total spikes."""
        n = 0
        for _ in range(int(ticks)):
            n += self.step().size
        return n

    def apply_reward(self, reward):
        return self.stdp.apply_reward(self.syn, reward) if self.plastic else 0

    def reset_activity(self):
        """Clear membrane potentials, refractory state and in-flight signals
        (between independent samples). Topology, weights, thresholds and
        rate estimates are kept."""
        self.model.reset_state(self.neurons, self.t)
        self.wheel.clear()

    # -- views --------------------------------------------------------------

    def recent_spikes(self, window):
        """(times, neuron ids) of spikes in the last `window` ticks, by time."""
        lo = self.t - int(window)
        ts, ws = [], []
        for t, f in self.spike_hist:
            if t >= lo:
                ts.append(np.full(f.size, t, np.int64))
                ws.append(f)
        if not ts:
            return np.zeros(0, np.int64), np.zeros(0, np.int64)
        return np.concatenate(ts), np.concatenate(ws).astype(np.int64)

    def potentials(self, idx=None):
        idx = np.arange(self.n) if idx is None else np.asarray(idx)
        return self.model.potential(self.neurons, idx, self.t)

    def neuron(self, i):
        ns, syn, i = self.neurons, self.syn, int(i)
        out = [(q, float(syn.w[s]), int(syn.delay[s]), s)
               for q, s in sorted(syn.out_map[i].items())]
        inc = [(p, float(syn.w[s]), int(syn.delay[s]), s)
               for p, s in sorted(syn.in_map[i].items())]
        return NeuronView(
            id=i, v=float(self.potentials([i])[0]), threshold=float(ns.theta[i]),
            refractory=bool(self.t < ns.refractory_until[i]),
            inhibitory=bool(ns.inhibitory[i]), tau_m=float(ns.tau_m[i]),
            rate=float(ns.rate[i]), last_spike=int(ns.last_spike[i]),
            spike_count=int(ns.spike_count[i]), resource=float(ns.resource[i]),
            post_trace=float(ns.y_trace[i]), position=tuple(ns.pos[i].tolist()),
            outgoing=out, incoming=inc)

    def n_synapses(self):
        return self.syn.n_alive

    def nbytes(self):
        return self.neurons.nbytes() + self.syn.nbytes() + 16 * max(0, self.wheel.pending)

    def snapshot(self, max_edges=4000, max_events=600, recent=8):
        """Plain-data view for visualisation. Never mutates the network."""
        syn, ns = self.syn, self.neurons
        ids = syn.alive_ids()
        if ids.size > max_edges:
            ids = ids[np.argsort(-syn.w[ids])[:max_edges]]
        ev_s, ev_t = self.wheel.in_flight(self.t, max_events)
        ok = syn.alive[ev_s] if ev_s.size else ev_s.astype(bool)
        ev_s, ev_t = ev_s[ok], ev_t[ok]
        times, who = self.recent_spikes(recent)
        return {
            "t": self.t,
            "n": self.n,
            "pos": ns.pos[:, :2].copy() if ns.pos.shape[1] >= 2
            else np.column_stack([ns.pos[:, 0], np.zeros(self.n)]),
            "inhibitory": ns.inhibitory.copy(),
            "v_rel": (self.potentials() / ns.theta).astype(np.float32),
            "theta": ns.theta.astype(np.float32),
            "rate": ns.rate.astype(np.float32),
            "spike_t": times, "spike_n": who,
            "syn_id": ids, "syn_pre": syn.pre[ids].copy(), "syn_post": syn.post[ids].copy(),
            "syn_w": syn.w[ids].astype(np.float32), "syn_born": syn.born[ids].copy(),
            "syn_delay": syn.delay[ids].copy(),
            "n_synapses_total": syn.n_alive,
            "ev_pre": syn.pre[ev_s].copy(), "ev_post": syn.post[ev_s].copy(),
            "ev_frac": (1.0 - (ev_t - self.t) / np.maximum(1, syn.delay[ev_s])).astype(np.float32),
            "removed": np.array(list(self.removed_log)[-300:], np.int64).reshape(-1, 3),
            "stats": {k: (dict(v) if isinstance(v, dict) else v) for k, v in self.stats.items()},
        }

    # -- persistence --------------------------------------------------------

    def state_dict(self):
        ht = [t for t, _ in self.spike_hist]
        hf = [f for _, f in self.spike_hist]
        return {
            "format": "dsna-net-1",
            "cfg": self.cfg, "seed": self.seed, "t": self.t, "plastic": self.plastic,
            "neurons": self.neurons.state_dict(),
            "synapses": self.syn.state_dict(),
            "wheel": self.wheel.state_dict(self.t),
            "rng": self.rng.bit_generator.state,
            "stats": {k: (dict(v) if isinstance(v, dict) else v) for k, v in self.stats.items()},
            "hist_t": np.array(ht, np.int64),
            "hist_len": np.array([f.size for f in hf], np.int64),
            "hist_ids": np.concatenate(hf) if hf else np.zeros(0, np.int64),
            "removed": np.array(list(self.removed_log), np.int64).reshape(-1, 3),
            "stdp_counts": (self.stdp.n_ltp, self.stdp.n_ltd),
        }

    @classmethod
    def from_state_dict(cls, d):
        net = cls(d["cfg"], seed=int(d["seed"]), build=False)
        net.t = int(d["t"])
        net.plastic = bool(d["plastic"])
        net.neurons.load_state_dict(d["neurons"])
        net.syn = SynapseStore.from_state_dict(d["synapses"])
        net.wheel.load_state_dict(d["wheel"], net.t)
        net.rng.bit_generator.state = d["rng"]
        net.stats = _new_stats()
        for k, v in d["stats"].items():
            net.stats[k] = dict(v) if isinstance(v, dict) else v
        off = 0
        for t, ln in zip(d["hist_t"].tolist(), d["hist_len"].tolist()):
            net.spike_hist.append((t, d["hist_ids"][off:off + ln].copy()))
            off += ln
        for row in np.asarray(d["removed"]).reshape(-1, 3).tolist():
            net.removed_log.append(tuple(row))
        net.stdp.n_ltp, net.stdp.n_ltd = d.get("stdp_counts", (0, 0))
        return net


__all__ = ["Network", "NeuronView", "OK"]
