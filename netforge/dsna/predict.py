"""
Use a trained DSNA checkpoint: predict single inputs, or score a whole CSV.

    python netforge.py dsna test --input 5 --input 94           single inputs
    python netforge.py dsna test --csv data/add_three.csv       every row
    python netforge.py dsna test --checkpoint my.pt --repeats 5

Inputs are given in the CSV's own units. They are standardised with the
training run's feature statistics, which are stored in the checkpoint by
runs made after this was added. For older checkpoints they are recomputed
from the dataset the run_cfg points at.

Spiking input encoders are stochastic, so the same input can give a
slightly different answer each time. Each prediction is the mean over
`repeats` presentations, and the spread is reported. Plasticity is frozen:
testing never changes the network.
"""

import numpy as np

from .. import dataset as ds_mod
from .checkpoint import load_dsna
from .trainer import DSNAModel


class Predictor:
    def __init__(self, path, repeats=3, seed=0):
        ck = load_dsna(path)
        if ck is None:
            raise ValueError(f"{path} is not a DSNA checkpoint")
        if ck["encoder"] is None or ck["readout"] is None:
            raise ValueError(f"{path} has no trained encoder/readout")
        run = ck["run_cfg"] or {}
        self.run = run
        self.step = ck["step"]
        self.repeats = max(1, int(repeats))
        io = (run.get("dsna") or ck["net"].cfg)["io"]
        self.model = DSNAModel(ck["net"], ck["encoder"], ck["readout"], io,
                               np.random.default_rng(seed))
        self.model.net.plastic = False
        stats = ((ck.get("extra") or {}).get("x_stats")
                 if isinstance(ck.get("extra"), dict) else None)
        if not stats:
            stats = self._recompute_stats(run)
        self.x_mean = np.asarray(stats["x_mean"], np.float64).ravel()
        self.x_std = np.asarray(stats["x_std"], np.float64).ravel()
        self.kind = self.model.readout.kind
        self.feature_names = stats.get("feature_names")

    @staticmethod
    def _recompute_stats(run):
        if not run:
            raise ValueError("checkpoint has no run_cfg; cannot recover input scaling")
        bundle = ds_mod.prepare(run, log=lambda *a, **k: None)
        st = bundle.get("stats") or {}
        if "x_mean" not in st:
            raise ValueError("could not recover input scaling from the run's dataset")
        return st

    @property
    def n_features(self):
        return self.x_mean.size

    def predict(self, x):
        """x: raw feature vector (or scalar). Returns (mean, spread)."""
        x = np.atleast_1d(np.asarray(x, np.float64)).ravel()
        if x.size != self.n_features:
            raise ValueError(f"expected {self.n_features} input value(s), got {x.size}")
        z = (x - self.x_mean) / self.x_std
        net, rd = self.model.net, self.model.readout
        outs = []
        for _ in range(self.repeats):
            net.reset_activity()
            f, _ = self.model.features(z)
            outs.append(rd.predict(f)[0])
        outs = np.array(outs, np.float64)
        if self.kind == "classification":
            vals, counts = np.unique(outs.astype(int), return_counts=True)
            return int(vals[np.argmax(counts)]), float(counts.max() / len(outs))
        return float(outs.mean()), float(outs.std())

    def score_csv(self, path, target="", progress=None):
        """Predict every row of a CSV. Returns (rows, summary)."""
        X, y = ds_mod.load_csv(path, target=target)
        rows = []
        for i, (x, t) in enumerate(zip(X, y)):
            p, spread = self.predict(x)
            rows.append({"input": [float(v) for v in x], "target": float(t),
                         "prediction": p, "spread": spread})
            if progress:
                progress(i + 1, len(X))
        tgt = np.array([r["target"] for r in rows])
        pred = np.array([r["prediction"] for r in rows], np.float64)
        if self.kind == "classification":
            summary = {"rows": len(rows), "accuracy": float((pred == tgt).mean())}
        else:
            err = np.abs(pred - tgt)
            summary = {"rows": len(rows), "mean_abs_error": float(err.mean()),
                       "max_abs_error": float(err.max()),
                       "exact_after_rounding": float((np.round(pred) == tgt).mean()),
                       "within_1": float((err <= 1).mean())}
        return rows, summary


def format_rows(rows, kind):
    lines = [f"{'input':>14}  {'target':>8}  {'prediction':>10}  {'±':>6}  {'error':>7}"]
    for r in rows:
        x = ",".join(f"{v:g}" for v in r["input"])
        if kind == "classification":
            ok = "ok" if r["prediction"] == r["target"] else "WRONG"
            lines.append(f"{x:>14}  {r['target']:>8g}  {r['prediction']:>10}  "
                         f"{r['spread']:>6.0%}  {ok:>7}")
        else:
            lines.append(f"{x:>14}  {r['target']:>8g}  {r['prediction']:>10.2f}  "
                         f"{r['spread']:>6.2f}  {r['prediction'] - r['target']:>+7.2f}")
    return "\n".join(lines)
