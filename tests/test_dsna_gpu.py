"""Torch (GPU) backend, synaptic scaling, decay sparing inhibition, ridge readout."""
import os
import shutil
import tempfile
import unittest

import numpy as np

from netforge import config as C
from netforge.dsna.config import backfill_dsna_cfg, validate_dsna_cfg
from netforge.dsna.encoding import present
from netforge.dsna.network import Network
from netforge.dsna.trainer import DSNAModel

try:
    import torch
    from netforge.dsna.gpu import TorchEngine
except ImportError:                         # pragma: no cover
    torch = None

DEVICES = ["cpu"] + (["cuda"] if torch is not None and torch.cuda.is_available() else [])


def build(encoder="current", n=400, seed=1, **io):
    cfg = backfill_dsna_cfg({"n_neurons": n, "init": {"out_degree": 12, "w_mean": 0.35},
                             "io": {"encoder": encoder, "input_fanout": 30,
                                    "input_gain": 1.5, **io}})
    return DSNAModel.build(cfg, 3, 1, False, seed=seed)


@unittest.skipIf(torch is None, "torch not installed")
class TorchEngineTest(unittest.TestCase):
    def test_matches_event_engine_exactly(self):
        """Learning off, deterministic input: identical spike counts."""
        for dev in DEVICES:
            m = build()
            m.net.plastic = False
            Z = np.random.default_rng(0).normal(size=(5, 3))
            ref = []
            for z in Z:
                m.net.reset_activity()
                ref.append(present(m.net, m.encoder.plan(z, 40, m.rng)))
            eng = TorchEngine(m.net, m.encoder, dev, dtype=torch.float64)
            got = eng.present(Z, 40, 0, plastic=False)["counts"].cpu().numpy()
            self.assertGreater(np.sum(ref), 100, "the test must produce spikes")
            np.testing.assert_array_equal(np.array(ref), got.astype(int), err_msg=dev)

    def test_features_match_readout_featurize(self):
        m = build()
        m.net.plastic = False
        z = np.array([[0.5, 1.0, -0.2]])
        m.net.reset_activity()
        counts = present(m.net, m.encoder.plan(z[0], 30, m.rng))
        ref = m.readout.featurize(counts, m.net, 30)
        eng = TorchEngine(m.net, m.encoder, "cpu", dtype=torch.float64)
        out = eng.present(z, 30, 0, plastic=False)
        np.testing.assert_allclose(eng.features(out, m.readout.idx, m.readout.features)[0],
                                   ref, atol=1e-5)

    def test_plastic_batch_learns_and_syncs_cpu(self):
        m = build("population", n=300)
        eng = TorchEngine(m.net, m.encoder, DEVICES[-1])
        sid0 = eng.sid.copy()
        w0 = m.net.syn.w[sid0].copy()
        t0 = m.net.t
        for _ in range(3):
            out = eng.present(np.random.default_rng(1).normal(size=(8, 3)), 40, 10,
                              plastic=True, record_hist=20)
            eng.finish(out)
        kept = m.net.syn.alive[sid0]
        self.assertFalse(np.allclose(w0[kept], m.net.syn.w[sid0][kept]), "STDP changed weights")
        np.testing.assert_allclose(m.net.syn.w[eng.sid], eng.w.double().cpu().numpy(), atol=1e-6)
        self.assertEqual(m.net.t - t0, 3 * 8 * 50, "time advances by sample-ticks")
        self.assertEqual(m.net.syn.validate(), [])

    def test_train_run_torch_backend_with_ridge_and_holdout(self):
        from netforge.training import train_run
        d = tempfile.mkdtemp()
        try:
            csv = os.path.join(d, "lin.csv")
            with open(csv, "w") as fh:
                fh.write("x,y\n" + "".join(f"{i},{2 * i + 1}\n" for i in range(60)))
            run = C.default_run_cfg()
            run["model"]["family"] = "dsna"
            run["data"].update(task="tabular", csv_path=csv, csv_target="y")
            run["train"].update(steps=20, batch_size=16, eval_every=10, eval_batches=2)
            run["dsna"].update(n_neurons=300, backend="torch", device=DEVICES[-1])
            run["dsna"]["io"].update(encoder="population", ridge_every=5)
            run["runtime"]["checkpoint"] = os.path.join(d, "x.pt")
            s = train_run(run)
            self.assertTrue(s["ok"], s.get("error"))
            self.assertIsNotNone(s["eval"], "small CSVs get a held-out split")
            self.assertLess(s["eval"]["loss"], 0.5, "a linear target is learned")
            self.assertIn(DEVICES[-1], s["device"])
        finally:
            shutil.rmtree(d, ignore_errors=True)


class RulesTest(unittest.TestCase):
    def test_scaling_caps_excitatory_input(self):
        net = Network({"n_neurons": 200, "init": {"out_degree": 10},
                       "learning": {"scaling": {"eta": 1.0}}}, seed=0)
        syn = net.syn
        ids = syn.alive_ids()
        syn.w[ids] = 0.9
        net.scaling.step(net)
        exc = ids[~net.neurons.inhibitory[syn.pre[ids]]]
        S = np.bincount(syn.post[exc], weights=syn.w[exc], minlength=net.n)
        self.assertLessEqual(S.max(), net.scaling.target + 1e-9)
        inh = ids[net.neurons.inhibitory[syn.pre[ids]]]
        self.assertTrue(np.allclose(syn.w[inh], 0.9), "inhibitory synapses are not scaled")

    def test_decay_spares_non_plastic_inhibitory(self):
        net = Network({"n_neurons": 200, "init": {"out_degree": 10},
                       "learning": {"decay": {"rate": 0.01}}}, seed=0)
        syn = net.syn
        ids = syn.alive_ids()
        before = syn.w[ids].copy()
        net.decay.step(net)
        inh = net.neurons.inhibitory[syn.pre[ids]]
        np.testing.assert_array_equal(syn.w[ids][inh], before[inh])
        self.assertTrue((syn.w[ids][~inh] <= before[~inh]).all())
        self.assertTrue((syn.w[ids][~inh] < before[~inh]).any())

    def test_config_validation(self):
        self.assertEqual(validate_dsna_cfg({}), [])
        errs = validate_dsna_cfg({"backend": "tpu", "io": {"readout_solver": "magic"}})
        self.assertEqual(len(errs), 2)


if __name__ == "__main__":
    unittest.main()
