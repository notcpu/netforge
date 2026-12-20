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
            # dataset.standardize only rescales column-shaped targets, and a
            # CSV target arrives flat, so standardise here. The readout keeps
            # (y_mu, y_sd) and predict() converts back to real units.
            self.y_mu = self.y.mean(0)
            self.y_sd = self.y.std(0) + 1e-8
            self.y = (self.y - self.y_mu) / self.y_sd
            if self.ye is not None:
                self.ye = (self.ye - self.y_mu) / self.y_sd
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
        self.on_presented = None      # optional hook(net), e.g. the live viewer writer

    @classmethod
    def build(cls, dcfg, n_features, n_out, classification, seed):
        net = Network(dcfg, seed=seed)
        rng = np.random.default_rng(seed + 1)
        enc = build_encoder(dcfg["io"], net, n_features, rng=rng)
        k = max(1, int(round(net.n * float(dcfg["io"]["readout_fraction"]))))
        idx = np.sort(rng.choice(net.n, k, replace=False))
        lr = dcfg["io"]["readout_lr" if classification else "readout_lr_regression"]
        rd = Readout(idx, n_out, "classification" if classification else "regression",
                     dcfg["io"]["features"], lr,
                     dcfg["io"]["readout_l2"], rng=rng)
        return cls(net, enc, rd, dcfg["io"], np.random.default_rng(seed + 2))

    def features(self, x):
        if self.reset_between:
            self.net.reset_activity()
        counts = present(self.net, self.encoder.plan(x, self.present_ticks, self.rng))
        f = self.readout.featurize(counts, self.net, self.present_ticks)
        if self.on_presented is not None:
            self.on_presented(self.net)       # mid-activity: spikes + signals visible
        if self.rest_ticks:
            idle(self.net, self.rest_ticks)
        return f, counts

    def n_params(self):
        return self.net.n_synapses() + self.readout.n_params()


def reward_for(readout, f, y):
    """+1 / -1 for classification; 1 - 2*min(1, |err|) for regression."""
    if readout.kind == "classification":
        return 1.0 if int(readout.predict(f)[0]) == int(np.asarray(y).ravel()[0]) else -1.0
    err = float(np.abs(readout.predict_raw(f)[0] - np.asarray(y).ravel()).mean())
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

    state.publish(status="loading data", device="dsna", total_steps=steps)
    bundle = ds_mod.prepare(run, log=state.log)
    task = Task(bundle)
    hold = float(dcfg["io"].get("holdout", 0.15))
    if task.Xe is None and hold > 0 and len(task.X) >= 20:
        # netforge only splits tabular data with >= 200 rows; without a split
        # every reported loss is a training loss and generalisation is unseen
        n_all = len(task.X)
        k = max(5, int(round(n_all * hold)))
        perm = np.random.default_rng(seed).permutation(n_all)
        ev, tr = perm[:k], perm[k:]
        task.Xe, task.ye = task.X[ev], task.y[ev]
        task.X, task.y = task.X[tr], task.y[tr]
        state.log(f"held out {k} of {n_all} rows for evaluation (dsna.io.holdout = {hold})")
    st = bundle.get("stats") or {}
    x_stats = ({"x_mean": np.asarray(st["x_mean"]).ravel().tolist(),
                "x_std": np.asarray(st["x_std"]).ravel().tolist()}
               if "x_mean" in st else None)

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
        if not task.classification:
            model.readout.y_mu, model.readout.y_sd = task.y_mu, task.y_sd
    net, rd = model.net, model.readout
    reward_mode = net.stdp.enabled and net.stdp.reward_mode

    backend = dcfg.get("backend", "auto")
    if backend == "auto":
        from . import gpu
        backend = "torch" if gpu.available() and gpu.torch.cuda.is_available() else "event"
    engine = None
    if backend == "torch":
        from .gpu import TorchEngine
        engine = TorchEngine(net, model.encoder, dcfg.get("device", "auto"))
        state.log(f"DSNA backend: torch on {engine.dev} ({bs} samples in parallel per step)")
    else:
        state.log("DSNA backend: event-driven numpy (CPU, one sample at a time)")
    device_name = str(engine.dev) if engine else "cpu (event-driven)"
    solver = dcfg["io"].get("readout_solver", "ridge")
    ridge_every = max(1, int(dcfg["io"].get("ridge_every", 10)))
    ridge_rows = max(2, int(dcfg["io"].get("ridge_rows", 2048)))
    P, R = model.present_ticks, model.rest_ticks
    chunk = max(bs, 256 if engine and engine.dev.type == "cuda" else 64)

    def frozen_features(X):
        """Readout features for rows X with every kind of plasticity off."""
        if engine is not None:
            F = []
            for s in range(0, len(X), chunk):
                out = engine.present(X[s:s + chunk], P, 0, plastic=False)
                F.append(engine.features(out, rd.idx, rd.features))
                engine.finish(out)
            return np.concatenate(F) if F else np.zeros((0, rd.W.shape[0]))
        was = net.plastic
        net.plastic = False
        try:
            return np.array([model.features(x)[0] for x in X])
        finally:
            net.plastic = was

    def evaluate_now():
        if task.Xe is None or len(task.Xe) == 0:
            return None
        if engine is None:
            return evaluate(model, task.Xe, task.ye, eval_n, with_selectivity=True)
        n = min(len(task.Xe), eval_n)
        return rd.evaluate(frozen_features(task.Xe[:n]), task.ye[:n])

    def refit(step):
        n = len(task.X)
        idx = np.arange(n) if n <= ridge_rows else \
            np.random.default_rng(seed + step).choice(n, ridge_rows, replace=False)
        lam, val = rd.fit_ridge(frozen_features(task.X[idx]), task.y[idx],
                                rng=np.random.default_rng(seed + 17 + step))
        return lam, val

    state.publish(n_params=model.n_params(), model_name=describe(model), device=device_name,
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
                     data_rng=model.rng, extra={"x_stats": x_stats}):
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

    live = None
    if dcfg["log"].get("live_view"):
        live = LiveWriter(os.path.splitext(ckpt_path)[0] + "_live.npz",
                          float(dcfg["log"].get("live_every_s", 0.5)), model=model)
        model.on_presented = live
        state.log(f"live view: writing {live.path}")

    wall0 = time.time()
    ema, best, samples = None, float("inf"), 0
    step = start
    if start >= steps:
        state.publish(status="done", global_step=start)
        return {"ok": True, "step": start, "already_done": True, "seconds": 0.0,
                "best_loss": float("nan"), "params": model.n_params(), "device": device_name}

    for step in range(start, steps):
        if logging_utils.shutdown_requested:
            state.log("stop requested; saving and exiting")
            save(step)
            state.publish(status="stopped")
            return {"ok": True, "stopped": True, "step": step, "seconds": time.time() - wall0,
                    "best_loss": best, "params": model.n_params(), "device": device_name}

        if live:
            live.step = step + 1
        if solver == "ridge" and (step == start or (step - start) % ridge_every == 0):
            lam, val = refit(step)
            if step == start or (step + 1) % log_every == 0:
                state.log(f"  ridge readout refit: lambda {lam:.3g} x scale, "
                          f"internal validation {val:.4f}")
        rows = model.rng.integers(0, n_rows, bs)
        correct = 0
        if engine is not None:
            out = engine.present(task.X[rows], P, R, plastic=True,
                                 record_hist=net.structural.window)
            F = engine.features(out, rd.idx, rd.features)
            rewards = ([reward_for(rd, F[i], task.y[r:r + 1]) for i, r in enumerate(rows)]
                       if reward_mode else None)
            engine.finish(out, rewards)
            if model.on_presented is not None:
                model.on_presented(net)
            if task.classification:
                correct = int((rd.predict(F) == task.y[rows].astype(int)).sum())
        else:
            F = []
            for r in rows:
                f, _ = model.features(task.X[r])
                if task.classification:
                    correct += int(rd.predict(f)[0] == int(task.y[r]))
                if reward_mode:
                    net.apply_reward(reward_for(rd, f, task.y[r:r + 1]))
                F.append(f)
            F = np.array(F)
        if solver == "sgd":
            loss = rd.update(F, task.y[rows])
        else:
            loss = rd.evaluate(F, task.y[rows])["loss"]
        if not np.isfinite(loss) or loss > 1e6:
            raise FloatingPointError(
                f"readout loss diverged at step {step + 1} ({loss:.3g}); "
                f"lower dsna.io.readout_lr (now {rd.lr})")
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
            ev = evaluate_now()
            if ev:
                state.push_eval(step + 1, ev["loss"])
                state.log("  eval @%d: loss %.4f%s" % (
                    step + 1, ev["loss"],
                    f" acc {ev['acc']:.3f} selectivity {ev.get('selectivity_mean', 0):.2f}"
                    if "acc" in ev else ""))
                record(step + 1, {("eval_" + k): v for k, v in ev.items()})

        if snap_every and (step + 1) % snap_every == 0:
            save_snapshot(net, os.path.join(snap_dir, f"step_{step + 1:07d}.npz"), model)

        if ckpt_every and (step + 1) % ckpt_every == 0:
            save(step + 1)

    final = step + 1
    if solver == "ridge":
        lam, val = refit(final)
        state.log(f"final ridge readout: lambda {lam:.3g} x scale, internal validation {val:.4f}")
        train_ev = rd.evaluate(frozen_features(task.X[:min(len(task.X), eval_n)]),
                               task.y[:min(len(task.X), eval_n)])
        state.log(f"final train loss (frozen network): {train_ev['loss']:.4f}")
    ev = evaluate_now() if eval_every else None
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
    if live:
        live.write(net, force=True, done=True)
    state.publish(status="done", global_step=final)
    append_log(f"DSNA finished {final} steps in {time.time() - wall0:.1f}s")
    summary = {"ok": True, "step": final, "tokens": samples, "seconds": time.time() - wall0,
               "best_loss": best, "params": model.n_params(), "device": device_name,
               "eval": ev, "structure": full}
    if on_done:
        on_done(summary)
    return summary


class LiveWriter:
    """Writes the network's current snapshot to one .npz file, at most every
    `every_s` seconds, for `dsna viz --watch`. The write is atomic (temp file
    + os.replace), uncompressed (fast), and is skipped instead of retried if
    the viewer happens to hold the file open: training never waits on it."""

    def __init__(self, path, every_s=0.5, max_edges=8000, model=None):
        self.path = path
        self.model = model             # adds input targets + readout weights
        self.every_s = float(every_s)
        self.max_edges = int(max_edges)
        self.last = 0.0
        self.step = 0
        try:
            os.remove(path)                 # no stale view from a previous run
        except OSError:
            pass

    def __call__(self, net):
        self.write(net)

    def write(self, net, force=False, done=False):
        now = time.monotonic()
        if not force and now - self.last < self.every_s:
            return False
        self.last = now
        tmp = self.path[:-4] + ".tmp.npz"
        try:
            snap = net.snapshot(max_edges=self.max_edges)
            stats = snap.pop("stats")
            np.savez(tmp, stats=json.dumps(stats), step=self.step, done=done,
                     **snap, **model_extras(self.model, net))
            os.replace(tmp, self.path)
            return True
        except OSError:
            try:
                os.remove(tmp)
            except OSError:
                pass
            return False


def model_extras(model, net):
    """Which neurons get the input and how much each feeds the readout, so a
    snapshot viewer can show the input and output regions."""
    if model is None:
        return {}
    from ..brain.scene import readout_importance
    return {"in_targets": np.asarray(model.encoder.port.targets, np.int64),
            "ro_imp": readout_importance(model.readout, net.n).astype(np.float32),
            "readout_kind": model.readout.kind}


def save_snapshot(net, path, model=None):
    """A viewer snapshot (npz, plain arrays; see viz.py and brain/)."""
    try:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        snap = net.snapshot()
        stats = snap.pop("stats")
        np.savez_compressed(path, stats=json.dumps(stats), **snap, **model_extras(model, net))
        return True
    except OSError:
        return False
