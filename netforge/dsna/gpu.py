"""
Batched, time-stepped DSNA engine on torch (CUDA when available).

The event-driven numpy engine (network.py) simulates one sample at a time
and spends its time in Python per spike. Here B samples run at once as
(B, N) tensors, so a tick costs a handful of GPU kernels however many
neurons fire. The model is the same:

  LIF          v <- v_rest + (v - v_rest) e^{-dt/tau}; neurons receiving
               input integrate it (refractory ones are held at v_reset);
               fire at v >= theta, reset or subtract; refractory for
               `refractory` ticks; at most `max_spikes_per_tick` spikes per
               sample per tick (the most depolarised win, the rest are held
               just below threshold), clamped input +-max_input
  synapses     every synapse carries w * (+1 | -inhibitory_gain) to its
               target after its own delay (a ring buffer of D = max_delay+1
               future input slices)
  STDP         pair-based: per-synapse presynaptic trace bumped on
               *arrival* (delay-aware), per-neuron postsynaptic trace;
               LTD at arrival, LTP at postsynaptic spike; direct or
               reward-gated (eligibility per sample)

Where it differs from the event engine (docs/DSNA.md, GPU backend):

  * weight changes from STDP, decay, Hebbian and scaling are accumulated
    over a presentation and applied at its end, summed over the batch (the
    event engine applies them per event, one sample after another)
  * every sample starts from a reset state (as with io.reset_between)
  * homeostasis, decay and structural plasticity advance by the batch's
    sample-ticks (B * ticks), so their per-sample timescales are unchanged.
    Structural plasticity runs on the CPU Network, with sample 0's recent
    spikes as its history, and the synapses are re-uploaded when it rewires
  * the CPU Network is kept in sync after every batch, so checkpoints,
    the viewers and `dsna test` work unchanged
"""

import math

import numpy as np

try:
    import torch
except ImportError:                      # pragma: no cover
    torch = None


def available():
    return torch is not None


def pick_device(name="auto"):
    if torch is None:
        raise RuntimeError("the torch backend needs PyTorch installed")
    name = (name or "auto").lower()
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("dsna.device is cuda but no CUDA GPU is available")
    return torch.device(name)


class TorchEngine:
    def __init__(self, net, encoder, device="auto", dtype=None):
        self.net, self.encoder = net, encoder
        self.dev = pick_device(device) if not isinstance(device, torch.device) else device
        self.dtype = dtype or torch.float32
        c = net.cfg
        nc = c["neuron"]
        self.N = net.n
        self.v_rest = float(nc["v_rest"])
        self.v_reset = float(nc["v_reset"])
        self.refr = int(nc["refractory"])
        self.subtract = nc.get("reset_mode", "reset") == "subtract"
        self.D = int(c["synapse"]["max_delay"]) + 1
        self.max_in = float(net.max_input)
        self.cap = int(net.max_spikes)
        self.bg_rate, self.bg_cur = float(net.bg_rate), float(net.bg_current)
        self._upload_neurons()
        self.upload_synapses()
        self._upload_encoder()
        self.gen = torch.Generator(device=self.dev)
        self.gen.manual_seed(int(net.seed) * 7919 + 1)

    # -- transfer -------------------------------------------------------------

    def _t(self, a, dtype=None):
        return torch.as_tensor(np.asarray(a), device=self.dev, dtype=dtype or self.dtype)

    def _upload_neurons(self):
        ns, dt = self.net.neurons, float(self.net.cfg["dt"])
        self.decay = self._t(np.exp(-dt / ns.tau_m))
        self.theta = self._t(ns.theta)
        self.inh = torch.as_tensor(ns.inhibitory, device=self.dev)

    def upload_synapses(self):
        syn, ns = self.net.syn, self.net.neurons
        ids = syn.alive_ids()
        self.sid = ids
        self.E = int(ids.size)
        pre = syn.pre[ids].astype(np.int64)
        post = syn.post[ids].astype(np.int64)
        delay = np.clip(syn.delay[ids].astype(np.int64), 1, self.D - 1)
        self.pre = self._t(pre, torch.long)
        self.post = self._t(post, torch.long)
        self.w = self._t(syn.w[ids])
        self.sign = self._t(np.where(ns.inhibitory[pre], -self.net.inh_gain, 1.0))
        stdp = self.net.stdp
        self.plastic_mask = self._t(stdp.inhibitory_plastic | ~ns.inhibitory[pre])
        # flat ring-buffer offsets: slot (k + delay) % D, row post
        self.out_off = self._t(delay * self.N + post, torch.long)
        self.arr_off = self._t((self.D - delay) * self.N + pre, torch.long)   # (k - delay) % D
        self.exc_in = self._t(~ns.inhibitory[pre])

    def _upload_encoder(self):
        enc = self.encoder
        kind = type(enc).__name__
        if kind not in ("RateEncoder", "PopulationEncoder", "CurrentEncoder"):
            raise ValueError(f"the torch backend supports rate, population and current "
                             f"encoders, not {kind}; use dsna.backend = event")
        self.enc_kind = "current" if kind == "CurrentEncoder" else "rate"
        port = enc.port
        M = np.zeros((port.n_channels, self.N))
        np.add.at(M, (np.repeat(np.arange(port.n_channels), port.targets.shape[1]),
                      port.targets.ravel()), port.gains.ravel())
        self.M = self._t(M)

    def download(self):
        """GPU weights / thresholds -> the CPU Network."""
        self.net.syn.w[self.sid] = self.w.double().cpu().numpy()
        self.net.neurons.theta[:] = self.theta.double().cpu().numpy()

    # -- one presentation -------------------------------------------------------

    def present(self, Z, ticks, rest=0, plastic=False, feature_idx=None,
                potentials=True, record_hist=0):
        """Run B standardised inputs Z (B, F) in parallel from a reset state.

        Returns dict(counts (B, N) over the input window, vrel (B, N) = v/theta
        at its end, optional `hist` [(tick, ids)] of sample 0, `dw`/`elig`
        state used by finish()). Weights change only in finish()."""
        net = self.net
        Z = np.atleast_2d(np.asarray(Z, np.float64))
        B, N, D, E = Z.shape[0], self.N, self.D, self.E
        dev, dt = self.dev, self.dtype
        stdp = net.stdp
        learn = plastic and net.plastic
        do_stdp = learn and stdp.enabled and E > 0
        reward = do_stdp and stdp.reward_mode

        if self.enc_kind == "rate":
            P = self._t(np.stack([self.encoder.rates(z) for z in Z]))
            const = None
        else:
            const = self._t(np.maximum(Z, 0.0)) @ self.M

        V = torch.full((B, N), self.v_rest, device=dev, dtype=dt)
        ref = torch.zeros((B, N), device=dev, dtype=torch.int16)
        buf = torch.zeros((B, D * N), device=dev, dtype=dt)
        counts = torch.zeros((B, N), device=dev, dtype=dt)
        win_counts = torch.zeros(N, device=dev, dtype=dt)
        sat = torch.zeros((), device=dev, dtype=torch.long)
        if do_stdp:
            hist = torch.zeros((B, D * N), device=dev, dtype=dt)
            x = torch.zeros((B, E), device=dev, dtype=dt)
            y = torch.zeros((B, N), device=dev, dtype=dt)
            dp = math.exp(-1.0 / stdp.tau_plus)
            dm = math.exp(-1.0 / stdp.tau_minus)
            de = math.exp(-1.0 / stdp.tau_elig)
            acc = torch.zeros((B, E) if reward else (E,), device=dev, dtype=dt)
            pm = self.plastic_mask
        rec, vrel = [], None
        total = int(ticks) + (int(rest) if learn else 0)
        theta = self.theta
        capped = 0 < self.cap < N
        for k in range(total):
            slot = (k % D) * N
            I = buf[:, slot:slot + N].clone()
            buf[:, slot:slot + N] = 0
            if k < ticks:
                if const is not None:
                    I += const
                else:
                    ch = (torch.rand(P.shape, device=dev, generator=self.gen) < P).to(dt)
                    I += ch @ self.M
            if self.bg_rate > 0:
                I += (torch.rand((B, N), device=dev, generator=self.gen) < self.bg_rate).to(dt) \
                    * self.bg_cur
            I.clamp_(-self.max_in, self.max_in)
            touched = I != 0

            if do_stdp:
                idx = (self.arr_off + slot) % (D * N)
                arr = hist[:, idx]                                   # (B, E) arrivals now
                x.mul_(dp).add_(arr)
                y.mul_(dm)
                ltd = arr * y[:, self.post] * pm
                if reward:
                    acc.mul_(de).sub_(stdp.a_minus * ltd)
                else:
                    acc.sub_(stdp.a_minus * ltd.sum(0))

            V = self.v_rest + (V - self.v_rest) * self.decay
            refr = ref > 0
            V = torch.where(touched, torch.where(refr, torch.full_like(V, self.v_reset), V + I), V)
            ref = (ref - 1).clamp_(min=0)
            over = touched & (V >= theta)
            if capped:
                margin = torch.where(over, V - theta, torch.full_like(V, -float("inf")))
                kth = torch.topk(margin, self.cap, dim=1).values[:, -1:]
                n_over = over.sum(1)
                sat += (n_over > self.cap).sum()
                keep = over & (margin >= kth)
                held = over & ~keep
                V = torch.where(held, theta - 1e-6, V)
                over = keep
            spk = over.to(dt)
            if self.subtract:
                V = V - spk * theta
            else:
                V = torch.where(over, torch.full_like(V, self.v_reset), V)
            ref = torch.where(over, torch.full_like(ref, self.refr), ref)

            if E:
                contrib = spk[:, self.pre] * (self.w * self.sign)
                buf.index_add_(1, (self.out_off + slot) % (D * N), contrib)
            if do_stdp:
                hist[:, slot:slot + N] = spk
                ltp = x * spk[:, self.post] * pm
                if reward:
                    acc.add_(stdp.a_plus * ltp)
                else:
                    acc.add_(stdp.a_plus * ltp.sum(0))
                y.add_(spk)
            if k < ticks:
                counts += spk
            win_counts += spk.sum(0)
            if record_hist and k >= total - record_hist:
                rec.append((k, torch.nonzero(spk[0]).flatten()))
            if k == ticks - 1 and potentials:
                Vn = self.v_rest + (V - self.v_rest) * self.decay   # read at tick T
                vrel = Vn / theta
        return {"B": B, "ticks": int(ticks), "total": total, "counts": counts, "vrel": vrel,
                "win_counts": win_counts, "sat": sat, "learn": learn,
                "acc": acc if do_stdp else None, "reward": reward,
                "hist": [(k, ids.cpu().numpy()) for k, ids in rec]}

    def features(self, out, idx, mode="counts+potential"):
        """Readout features (B, F), the same as Readout.featurize."""
        idx_t = self._t(idx, torch.long)
        f = out["counts"][:, idx_t] / float(max(1, out["ticks"]))
        if mode == "counts+potential":
            f = torch.cat([f, out["vrel"][:, idx_t]], 1)
        return f.double().cpu().numpy()

    # -- end of a presentation: plasticity + bookkeeping -----------------------------

    def finish(self, out, rewards=None):
        """Apply the presentation's plasticity, update stats/rates/time, sync
        the CPU Network, and run structural plasticity there when due."""
        net = self.net
        B, total = out["B"], out["total"]
        sample_ticks = B * total
        lc = net.cfg["learning"]
        stdp = net.stdp
        st = net.stats
        st["ticks"] += sample_ticks
        st["spikes"] += int(out["win_counts"].sum().item())
        st["saturation_events"] += int(out["sat"].item())

        if out["learn"] and self.E:
            w = self.w
            if out["acc"] is not None:
                if out["reward"]:
                    if rewards is not None:
                        r = self._t(np.asarray(rewards, np.float64).reshape(-1, 1))
                        w = w + stdp.reward_lr * (r * out["acc"]).sum(0)
                else:
                    w = w + out["acc"]
            dec = net.decay
            if dec.enabled and dec.rate > 0:
                f = (1.0 - dec.rate) ** sample_ticks
                w = torch.where(self.plastic_mask > 0, dec.w_rest + (w - dec.w_rest) * f, w)
            rate_now = out["win_counts"] / float(sample_ticks)
            if net.hebb.enabled:
                h = net.hebb
                rp, rq = rate_now[self.pre], rate_now[self.post]
                w = w + h.eta * sample_ticks * (rp * rq - h.alpha * rq * rq * w)
            w = w.clamp(net.syn.w_min, net.syn.w_max)
            if net.scaling.enabled:
                w = net.scaling.scale_torch(self, w, sample_ticks)
            self.w = w

        # rate EMA + homeostatic thresholds (same timescale per sample-tick)
        h = net.homeo
        ns = net.neurons
        obs = (out["win_counts"] / float(sample_ticks)).double().cpu().numpy()
        n_int = sample_ticks / h.interval
        a = 1.0 - (1.0 - min(1.0, h.interval / h.tau)) ** n_int
        ns.rate += a * (obs - ns.rate)
        if out["learn"] and h.enabled:
            step = np.clip(h.eta * n_int * (ns.rate - h.target) / h.target, -0.25, 0.25)
            ns.theta = np.clip(ns.theta + step, h.theta_min, h.theta_max)
            self.theta = self._t(ns.theta)

        t0 = net.t
        net.t += sample_ticks
        if out["learn"]:
            self.download()
            s = net.structural
            if s.enabled and (net.t // s.interval) > (t0 // s.interval):
                base = net.t - out["total"]
                net.spike_hist.clear()
                for k, ids in out["hist"]:
                    if ids.size:
                        net.spike_hist.append((base + k, ids))
                before = (st["formed"], st["pruned"])
                for _ in range(min(4, net.t // s.interval - t0 // s.interval)):
                    s.step(net)
                if (st["formed"], st["pruned"]) != before:
                    self.upload_synapses()
        return out
