"""
DSNA training: netforge's run_cfg / dataset / SharedState / checkpoints,
driving a spiking network instead of an nn.Module.

One step = one batch of `train.batch_size` samples. Each sample is encoded,
presented for `io.present_ticks` ticks (the recurrent network learns locally
throughout), and featurised. Then the linear readout takes one SGD step on
the batch. In reward mode, each sample's correctness is also fed back as a
three-factor reward to the recurrent synapses.

Simulation and training stay separate. This module calls `Network.step()`
through `encoding.present` and never touches the engine's internals.

Reported every step: readout loss/accuracy. Every `dsna.log.stats_every`
steps: structural metrics (synapse count, density, weights, rates, formed and
pruned, synchrony), sent to SharedState as `dsna_stats`, the log, and
`<checkpoint>.dsna.jsonl`. Task performance and structural development are
tracked side by side.
"""

import json
import os
import time

import numpy as np

from .. import dataset as ds_mod
from ..logging_utils import append_log
from ..state import state
from . import metrics as M
from .checkpoint import load_dsna, save_dsna
from .config import backfill_dsna_cfg, validate_dsna_cfg
from .encoding import Readout, build_encoder, idle, present
from .network import Network


class Task:
    """Numpy view of a netforge tabular bundle."""

    def __init__(self, bundle):
        if bundle.get("kind") != "tabular":
            raise ValueError("dsna trains on synthetic or tabular tasks "
                             "(text is not supported yet)")
        self.X = np.asarray(bundle["X"], np.float64)
        self.y = np.asarray(bundle["y"])
        self.Xe = None if bundle.get("X_eval") is None else np.asarray(bundle["X_eval"], np.float64)
        self.ye = None if bundle.get("y_eval") is None else np.asarray(bundle["y_eval"])
        self.classification = self.y.dtype.kind in "iub"
        if self.classification:
            ys = [self.y] + ([self.ye] if self.ye is not None else [])
            self.n_out = int(max(int(a.max()) for a in ys)) + 1
        else:
            self.y = self.y.reshape(len(self.y), -1).astype(np.float64)
            if self.ye is not None:
                self.ye = self.ye.reshape(len(self.ye), -1).astype(np.float64)
            self.n_out = self.y.shape[1]
        self.n_features = self.X.shape[1]


class DSNAModel:
    """Network + encoder + readout: everything that turns a sample into a
    prediction. Kept apart from the training loop so experiments reuse it."""

    def __init__(self, net, encoder, readout, io_cfg, data_rng):
        self.net, self.encoder, self.readout = net, encoder, readout
        self.io = io_cfg
        self.rng = data_rng
        self.present_ticks = int(io_cfg["present_ticks"])
        self.rest_ticks = int(io_cfg["rest_ticks"])
        self.reset_between = bool(io_cfg["reset_between"])

    @classmethod
    def build(cls, dcfg, n_features, n_out, classification, seed):
        net = Network(dcfg, seed=seed)
        rng = np.random.default_rng(seed + 1)
        enc = build_encoder(dcfg["io"], net, n_features, rng=rng)
        k = max(1, int(round(net.n * float(dcfg["io"]["readout_fraction"]))))
        idx = np.sort(rng.choice(net.n, k, replace=False))
        rd = Readout(idx, n_out, "classification" if classification else "regression",
                     dcfg["io"]["features"], dcfg["io"]["readout_lr"],
                     dcfg["io"]["readout_l2"], rng=rng)
        return cls(net, enc, rd, dcfg["io"], np.random.default_rng(seed + 2))

    def features(self, x):
        if self.reset_between:
            self.net.reset_activity()
        counts = present(self.net, self.encoder.plan(x, self.present_ticks, self.rng))
        f = self.readout.featurize(counts, self.net, self.present_ticks)
        if self.rest_ticks:
            idle(self.net, self.rest_ticks)
        return f, counts

    def n_params(self):
        return self.net.n_synapses() + self.readout.n_params()


def reward_for(readout, f, y):
    """+1 / -1 for classification; 1 - 2*min(1, |err|) for regression."""
    if readout.kind == "classification":
        return 1.0 if int(readout.predict(f)[0]) == int(np.asarray(y).ravel()[0]) else -1.0
    err = float(np.abs(readout.predict(f)[0] - np.asarray(y).ravel()).mean())
    return 1.0 - 2.0 * min(1.0, err)


def evaluate(model, X, y, max_samples=400, with_selectivity=False):
    """Held-out evaluation with all plasticity frozen."""
    if X is None or len(X) == 0:
        return None
    net = model.net
    was = net.plastic
    net.plastic = False
    try:
        n = min(len(X), max_samples)
        F, R = [], []
        for i in range(n):
            f, counts = model.features(X[i])
            F.append(f)
            R.append(counts)
        out = model.readout.evaluate(np.array(F), y[:n])
        if with_selectivity and model.readout.kind == "classification":
            s = M.selectivity(np.array(R), y[:n], model.readout.n_out)
            out["selectivity_mean"] = float(np.nanmean(s))
            out["selective_frac"] = float((s > 0.5).mean())
        return out
    finally:
        net.plastic = was


def describe(model):
    return (f"DSNA {model.net.n:,} neurons · {model.net.n_synapses():,} synapses "
            f"· readout {model.readout.n_params():,}")


def train_dsna(run, on_done=None):
    from .. import logging_utils
    from ..config import _backfill

    run = _backfill(run)
    dcfg = backfill_dsna_cfg(run.get("dsna"))
    errs = validate_dsna_cfg(dcfg)
    if errs:
        raise ValueError("; ".join(errs))
    tcfg, rcfg = run["train"], run["runtime"]
    seed = int(tcfg.get("seed", 1337))
    steps = int(tcfg["steps"])
    bs = int(tcfg["batch_size"])

    state.publish(status="loading data", device="cpu (event-driven)", total_steps=steps)
    task = Task(ds_mod.prepare(run, log=state.log))

    ckpt_path = rcfg.get("checkpoint", "netforge_run.pt")
    model, start = None, 0
    if rcfg.get("resume", True) and (os.path.exists(ckpt_path) or os.path.exists(ckpt_path + ".bak")):
        ck = load_dsna(ckpt_path, task.n_features)
        if ck and ck["encoder"] is not None and ck["readout"] is not None \
                and ck["encoder"].port.n_channels == ck["encoder"].channels_needed(task.n_features):
            model = DSNAModel(ck["net"], ck["encoder"], ck["readout"], dcfg["io"],
                              ck["data_rng"] or np.random.default_rng(seed + 2))
            start = ck["step"]
            state.log(f"resumed DSNA from {ck['path']} @ step {start} (t={model.net.t})")
        elif ck is None and os.path.exists(ckpt_path):
            state.log(f"{ckpt_path} is not a DSNA checkpoint; starting fresh "
                      f"(it will be overwritten - pick another runtime.checkpoint to keep it)")
    if model is None:
        state.publish(status="building network")
        model = DSNAModel.build(dcfg, task.n_features, task.n_out, task.classification, seed)
    net, rd = model.net, model.readout
    reward_mode = net.stdp.enabled and net.stdp.reward_mode

    state.publish(n_params=model.n_params(), model_name=describe(model),
                  mem_estimated=net.nbytes(), status="training", total_steps=steps)
    state.log(describe(model) + f" · {task.n_features} features -> "
              f"{task.n_out} {'classes' if task.classification else 'outputs'}"
              f" · {model.present_ticks}+{model.rest_ticks} ticks/sample")

    metrics_path = (os.path.splitext(ckpt_path)[0] + ".dsna.jsonl"
                    if dcfg["log"]["metrics_file"] else None)
    snap_every = int(dcfg["log"]["snapshot_every"])
    snap_dir = os.path.splitext(ckpt_path)[0] + "_snapshots"
    stats_every = max(1, int(dcfg["log"]["stats_every"]))
    log_every = max(1, int(tcfg.get("log_every", 10)))
    eval_every = int(tcfg.get("eval_every", 100))
    ckpt_every = int(tcfg.get("ckpt_every", 500))
    eval_n = max(bs, int(tcfg.get("eval_batches", 20)) * bs)
    n_rows = len(task.X)

    def save(step):
        if save_dsna(ckpt_path, net, model.encoder, rd, step, run_cfg=run,
                     data_rng=model.rng):
            state.log(f"saved {ckpt_path} ({os.path.getsize(ckpt_path) / 1024 ** 2:.1f} MB)")
        else:
            state.log(f"WARNING: could not write {ckpt_path}")

    def record(step, extra):
        m = M.summary(net)
        m.update(extra)
        m["step"] = step
        state.publish(dsna_stats=m)
        if metrics_path:
            try:
                with open(metrics_path, "a", encoding="utf-8") as fh:
                    fh.write(json.dumps(m, default=float) + "\n")
            except OSError:
                pass
        return m

    wall0 = time.time()
    ema, best, samples = None, float("inf"), 0
    step = start
    if start >= steps:
        state.publish(status="done", global_step=start)
        return {"ok": True, "step": start, "already_done": True, "seconds": 0.0,
                "best_loss": float("nan"), "params": model.n_params(), "device": "cpu"}

    for step in range(start, steps):
        if logging_utils.shutdown_requested:
            state.log("stop requested; saving and exiting")
            save(step)
            state.publish(status="stopped")
            return {"ok": True, "stopped": True, "step": step, "seconds": time.time() - wall0,
                    "best_loss": best, "params": model.n_params(), "device": "cpu"}

        rows = model.rng.integers(0, n_rows, bs)
        F, correct = [], 0
        for r in rows:
            f, _ = model.features(task.X[r])
            if task.classification:
                correct += int(rd.predict(f)[0] == int(task.y[r]))
            if reward_mode:
                net.apply_reward(reward_for(rd, f, task.y[r:r + 1]))
            F.append(f)
        loss = rd.update(np.array(F), task.y[rows])
        samples += bs
        ema = loss if ema is None else 0.95 * ema + 0.05 * loss
        best = min(best, loss)
        elapsed = time.time() - wall0
        sps = (step + 1 - start) / max(1e-8, elapsed)
        nbytes = net.nbytes()
        state.publish(global_step=step + 1, loss=loss, loss_smoothed=ema, best_loss=best,
                      grad_norm=0.0, lr=rd.lr, sps=sps, tps=sps * bs, total_tokens=samples,
                      elapsed=elapsed, eta=(steps - step - 1) / max(1e-8, sps),
                      mem_measured=nbytes, n_params=model.n_params(),
                      model_name=describe(model))
        state.push_metrics(step + 1, loss, rd.lr, 0.0, samples, nbytes)

        extra = {"loss": loss}
        if task.classification:
            extra["train_acc"] = correct / bs
        if (step + 1) % stats_every == 0 or step == start:
            record(step + 1, extra)
        if (step + 1) % log_every == 0:
            acc = f" acc {correct / bs:.2f}" if task.classification else ""
            state.log(f"step {step + 1}/{steps} loss {loss:.4f} (ema {ema:.4f}){acc} · "
                      f"syn {net.n_synapses():,} (+{net.stats['formed']}/-{net.stats['pruned']}) "
                      f"· rate {net.neurons.rate.mean():.3f}/tick · {sps * bs:.1f} samples/s")

        if eval_every and (step + 1) % eval_every == 0:
            ev = evaluate(model, task.Xe, task.ye, eval_n, with_selectivity=True)
            if ev:
                state.push_eval(step + 1, ev["loss"])
                state.log("  eval @%d: loss %.4f%s" % (
                    step + 1, ev["loss"],
                    f" acc {ev['acc']:.3f} selectivity {ev.get('selectivity_mean', 0):.2f}"
                    if "acc" in ev else ""))
                record(step + 1, {("eval_" + k): v for k, v in ev.items()})

        if snap_every and (step + 1) % snap_every == 0:
            save_snapshot(net, os.path.join(snap_dir, f"step_{step + 1:07d}.npz"))

        if ckpt_every and (step + 1) % ckpt_every == 0:
            save(step + 1)

    final = step + 1
    ev = evaluate(model, task.Xe, task.ye, eval_n, with_selectivity=True) if eval_every else None
    if ev:
        state.push_eval(final, ev["loss"])
        state.log(f"final eval: {ev}")
    full = M.summary(net, full=True)
    record(final, {"final": True, **({("eval_" + k): v for k, v in ev.items()} if ev else {})})
    state.log("structure: " + ", ".join(
        f"{k} {full[k]:.3g}" for k in ("n_synapses", "density", "w_mean", "reciprocity",
                                       "clustering", "modularity", "synchrony")
        if k in full and isinstance(full[k], (int, float))))
    save(final)
    state.publish(status="done", global_step=final)
    append_log(f"DSNA finished {final} steps in {time.time() - wall0:.1f}s")
    summary = {"ok": True, "step": final, "tokens": samples, "seconds": time.time() - wall0,
               "best_loss": best, "params": model.n_params(), "device": "cpu",
               "eval": ev, "structure": full}
    if on_done:
        on_done(summary)
    return summary


def save_snapshot(net, path):
    """A viewer snapshot (npz, plain arrays; see viz.py)."""
    try:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        snap = net.snapshot()
        stats = snap.pop("stats")
        np.savez_compressed(path, stats=json.dumps(stats), **snap)
        return True
    except OSError:
        return False
