"""Checkpoints, reproducibility, scale, pathological cases, I/O, integration."""

import os
import shutil
import tempfile
import unittest

import numpy as np

from _dsna_helpers import quiet_cfg, quiet_net
from netforge import config as C
from netforge.dsna.checkpoint import load_dsna, save_dsna
from netforge.dsna.config import default_dsna_cfg, validate_dsna_cfg
from netforge.dsna.encoding import (EventEncoder, InputPort, PopulationEncoder, RateEncoder,
                                    Readout, TimeSeriesEncoder, build_encoder, present)
from netforge.dsna.network import Network


def busy_cfg(n=300):
    c = default_dsna_cfg()
    c["n_neurons"] = n
    c["background_rate"] = 0.01
    c["structural"]["interval"] = 50
    c["structural"]["min_age"] = 100
    return c


def trace(net, ticks):
    return [tuple(net.step().tolist()) for _ in range(ticks)]


class TestReproducibility(unittest.TestCase):
    def test_same_seed_same_everything(self):
        a, b = Network(busy_cfg(), seed=7), Network(busy_cfg(), seed=7)
        self.assertEqual(trace(a, 600), trace(b, 600))
        ia, ib = a.syn.alive_ids(), b.syn.alive_ids()
        self.assertTrue(np.array_equal(ia, ib))
        self.assertTrue(np.array_equal(a.syn.w[ia], b.syn.w[ib]))
        self.assertGreater(a.stats["formed"] + a.stats["pruned"], 0)

    def test_different_seed_differs(self):
        a, b = Network(busy_cfg(), seed=1), Network(busy_cfg(), seed=2)
        self.assertNotEqual(trace(a, 200), trace(b, 200))


class TestCheckpoint(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.dir, ignore_errors=True)

    def test_restore_continues_bit_exact(self):
        net = Network(busy_cfg(), seed=3)
        enc = build_encoder(net.cfg["io"], net, 2, rng=np.random.default_rng(0))
        rd = Readout(np.arange(net.n), 2, "classification", rng=np.random.default_rng(0))
        net.run(333)                          # mid-flight: events pending
        self.assertGreater(net.wheel.pending, 0)
        path = os.path.join(self.dir, "d.pt")
        self.assertTrue(save_dsna(path, net, enc, rd, 5, data_rng=np.random.default_rng(9)))
        self.assertTrue(os.path.exists(os.path.splitext(path)[0] + ".meta.json"))
        ck = load_dsna(path, 2)
        net2 = ck["net"]
        self.assertEqual(net2.t, net.t)
        self.assertEqual(net2.syn.validate(), [])
        self.assertEqual(trace(net, 400), trace(net2, 400))
        ia = net.syn.alive_ids()
        self.assertTrue(np.array_equal(ia, net2.syn.alive_ids()))
        self.assertTrue(np.allclose(net.syn.w[ia], net2.syn.w[ia]))
        self.assertTrue(np.array_equal(ck["encoder"].port.targets, enc.port.targets))
        self.assertTrue(np.array_equal(ck["readout"].W, rd.W))
        self.assertEqual(ck["step"], 5)


class TestScaleAndPathologies(unittest.TestCase):
    def test_large_network_stability(self):
        c = busy_cfg(5000)
        c["init"]["out_degree"] = 20
        net = Network(c, seed=0)
        net.run(400)
        ns = net.neurons
        self.assertTrue(np.isfinite(ns.v).all() and np.isfinite(net.syn.w).all())
        self.assertLess(ns.rate.mean(), 0.2)
        self.assertEqual(net.syn.validate(), [])
        self.assertEqual(net.wheel.dropped, 0)

    def test_runaway_excitation_is_contained(self):
        n = 200
        c = quiet_cfg(n, safety__max_spikes_per_tick=20, safety__max_queue_events=5000)
        net = Network(c, seed=0)
        rng = np.random.default_rng(0)
        for i in range(n):
            for j in rng.choice(n, 40, replace=False):
                net.connect(i, j, 1.0, 1)             # every spike re-ignites 40
        net.inject(np.arange(n), 2.0)
        sizes = [net.step().size for _ in range(300)]
        self.assertLessEqual(max(sizes), 20)
        self.assertGreater(net.stats["saturation_events"], 0)
        self.assertLessEqual(net.wheel.pending, 5000)
        self.assertTrue(np.isfinite(net.neurons.v).all())

    def test_homeostasis_tames_overdrive(self):
        c = busy_cfg(300)
        c["init"]["w_mean"] = 0.8
        c["inhibitory_fraction"] = 0.0
        c["learning"]["homeostasis"]["tau_rate"] = 200.0
        c["learning"]["homeostasis"]["eta"] = 0.05
        net = Network(c, seed=0)
        net.run(500)
        early = net.neurons.rate.mean()
        net.run(4000)
        self.assertLess(net.neurons.rate.mean(), early)
        self.assertGreater(net.neurons.theta.mean(), 1.0)

    def test_isolated_neurons(self):
        net = quiet_net(10)
        net.inject([3], [1.5])
        self.assertEqual(net.step().tolist(), [3])
        self.assertEqual(net.run(100), 0)
        self.assertEqual(net.neuron(3).outgoing, [])

    def test_disconnected_components(self):
        net = quiet_net(8)
        for a, b in [(0, 1), (1, 2), (2, 0), (4, 5), (5, 6), (6, 4)]:
            net.connect(a, b, 1.0, 1)
        net.inject([0], [1.5])
        seen = set()
        for _ in range(50):
            seen.update(net.step().tolist())
        self.assertEqual(seen, {0, 1, 2})

    def test_excessive_formation_is_bounded(self):
        c = busy_cfg(200)
        c["background_rate"] = 0.1
        s = c["structural"]
        s.update(interval=10, formation_threshold=0.0, locality=0.0, formation_cost=0.0,
                 max_new_per_step=7, candidates_per_step=500, prune_threshold=0.0)
        c["synapse"].update(max_out=15, max_in=15)
        net = Network(c, seed=0)
        before = net.n_synapses()
        hist = [net.n_synapses()]
        for _ in range(100):
            net.run(10)
            hist.append(net.n_synapses())
        self.assertLessEqual(max(np.diff(hist)), 7)    # per-step cap
        self.assertLessEqual(net.syn.out_degree().max(), 15)
        self.assertLessEqual(net.syn.in_degree().max(), 15)
        self.assertGreater(net.n_synapses(), before)
        self.assertEqual(net.syn.validate(), [])


class TestIO(unittest.TestCase):
    def test_ports_use_ordinary_neurons(self):
        net = Network(busy_cfg(100), seed=0)
        port = InputPort(net.n, 3, 5, 1.0, np.random.default_rng(0))
        self.assertEqual(port.targets.shape, (3, 5))
        tgt = int(port.targets[0, 0])
        self.assertGreater(len(net.syn.in_map[tgt]) + len(net.syn.out_map[tgt]), 0)

    def test_encoders(self):
        port = InputPort(50, 4, 3, 1.0, np.random.default_rng(0))
        rng = np.random.default_rng(0)
        plan = RateEncoder(port, max_rate=1.0, slope=50).plan([5, -5, 5, -5], 10, rng)
        self.assertEqual(len(plan), 10)
        hit = set(np.concatenate([p[0] for p in plan]).tolist())
        self.assertTrue(set(port.targets[0]).issubset(hit))
        self.assertFalse(set(port.targets[1]) & hit - set(port.targets[0]) - set(port.targets[2]))
        pop = PopulationEncoder(InputPort(50, 2 * 6, 2, 1.0, rng), size=6)
        self.assertEqual(pop.channels_needed(2), 12)
        self.assertEqual(pop.rates([0.0, 2.5]).shape, (12,))
        ts = TimeSeriesEncoder(RateEncoder(port), 5).plan(np.zeros((3, 4)), rng=rng)
        self.assertEqual(len(ts), 15)
        ev = EventEncoder(port).plan([(2, 1, 0.5)], 4)
        self.assertEqual(len(ev[2][0]), 3)
        self.assertEqual(len(ev[0][0]), 0)

    def test_readout_learns(self):
        rng = np.random.default_rng(0)
        X = rng.normal(size=(400, 2))
        y = (X[:, 0] + X[:, 1] > 0).astype(np.int64)
        rd = Readout(np.arange(2), 2, "classification", features="counts", lr=0.5)
        for _ in range(200):
            b = rng.integers(0, 400, 32)
            rd.update(X[b], y[b])
        self.assertGreater(rd.evaluate(X, y)["acc"], 0.95)

    def test_regression_readout_stable_with_many_features(self):
        """2,000 correlated features made the plain SGD step diverge for MSE
        (loss 1e88 by step 30). The normalised step must stay bounded and fit."""
        rng = np.random.default_rng(0)
        x = rng.normal(size=(500, 1))
        F = np.tanh(x @ rng.normal(size=(1, 2000)) + rng.normal(0, 0.1, (500, 2000)))
        y = 2 * x[:, 0] + 0.5
        for lr in (0.05, 0.5, 0.9):
            rd = Readout(np.arange(1000), 1, "regression", lr=lr)
            losses = []
            for _ in range(300):
                b = rng.integers(0, 500, 16)
                losses.append(rd.update(F[b], y[b]))
            self.assertTrue(np.isfinite(losses).all(), lr)
            self.assertLess(np.mean(losses[-20:]), 0.5 * np.mean(losses[:5]), lr)

    def test_present_counts(self):
        net = quiet_net(4)
        net.connect(0, 1, 1.0, 1)
        port = InputPort.from_state_dict({"targets": np.array([[0]]), "gains": np.array([[1.5]])})
        plan = EventEncoder(port).plan([(0, 0, 1.0)], 5)
        self.assertEqual(present(net, plan).tolist(), [1, 1, 0, 0])


class TestIntegration(unittest.TestCase):
    def test_config_validation(self):
        self.assertEqual(validate_dsna_cfg(default_dsna_cfg()), [])
        bad = default_dsna_cfg()
        bad["n_neurons"] = 1
        bad["synapse"]["w_max"] = -1
        bad["io"]["encoder"] = "nope"
        self.assertGreaterEqual(len(validate_dsna_cfg(bad)), 3)

    def test_run_cfg_family(self):
        run = C.default_run_cfg()
        run["model"]["family"] = "dsna"
        run = C._backfill(run)
        self.assertEqual(C.validate_run_cfg(run), [])
        self.assertIs(run["model"]["dsna"], run["dsna"])
        run["data"]["task"] = "text"
        self.assertTrue(any("dsna" in e for e in C.validate_run_cfg(run)))
        d = tempfile.mkdtemp()
        try:
            p = os.path.join(d, "r.json")
            C.save_run_cfg(run, p)
            back = C.load_run_cfg(p)
            with open(p, encoding="utf-8") as fh:
                self.assertNotIn("dsna", __import__("json").load(fh)["model"])
            self.assertIs(back["model"]["dsna"], back["dsna"])
        finally:
            shutil.rmtree(d, ignore_errors=True)

    def test_existing_families_unaffected(self):
        run = C._backfill(C.default_run_cfg())
        self.assertNotIn("dsna", run["model"])
        from netforge import arch
        self.assertEqual(arch.estimate_params(run["model"]),
                         arch.estimate_gpt_params(512, 128, 4, 4, 128, 512, "rope", True, "rmsnorm"))

    def test_train_run_dispatch_and_resume(self):
        from netforge.training import train_run
        d = tempfile.mkdtemp()
        try:
            run = C.default_run_cfg()
            run["model"]["family"] = "dsna"
            run["data"].update(synth="xor", synth_n=600)
            run["train"].update(steps=6, batch_size=8, eval_every=3, eval_batches=2,
                                ckpt_every=3)
            run["dsna"]["n_neurons"] = 120
            run["dsna"]["log"]["metrics_file"] = True
            run["runtime"]["checkpoint"] = os.path.join(d, "x.pt")
            s = train_run(run)
            self.assertTrue(s["ok"], s.get("error"))
            self.assertEqual(s["step"], 6)
            self.assertIn("acc", s["eval"])
            self.assertTrue(os.path.exists(os.path.join(d, "x.dsna.jsonl")))
            run["train"]["steps"] = 9
            s2 = train_run(run)
            self.assertTrue(s2["ok"], s2.get("error"))
            self.assertEqual(s2["step"], 9)
        finally:
            shutil.rmtree(d, ignore_errors=True)

    def test_mlp_training_still_works(self):
        from netforge.training import train_run
        d = tempfile.mkdtemp()
        try:
            run = C.default_run_cfg()
            run["model"].update(family="mlp", n_features=1, hidden=[8])
            run["train"].update(steps=5, eval_every=0, sample_every=0, ckpt_every=0)
            run["runtime"].update(checkpoint=os.path.join(d, "m.pt"), resume=False,
                                  device="cpu")
            self.assertTrue(train_run(run)["ok"])
        finally:
            shutil.rmtree(d, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()


class TestExperiments(unittest.TestCase):
    """Regression checks on the experimental claims, not just the mechanics
    (quick versions, a few seconds each)."""

    def test_recurrence_gives_memory(self):
        from netforge.dsna import experiments as E
        r = E.run("sequence", quick=True)
        self.assertGreater(r["persistent"]["memory_capacity"],
                           5 * r["reset_each_input"]["memory_capacity"] + 0.1)

    def test_association_is_specific(self):
        from netforge.dsna import experiments as E
        r = E.run("associative", quick=True)
        syn = r["after"]["synapses_from_A"]
        self.assertGreater(syn["B"], 2 * syn["D"])
        self.assertGreater(r["after"]["spikes"]["B"], r["after"]["spikes"]["D"])

    def test_propagation_has_a_transition(self):
        from netforge.dsna import experiments as E
        sweep = E.run("propagation", quick=True)["sweep"]
        self.assertLess(sweep[0]["reached_frac"], 0.2)
        self.assertGreater(sweep[-1]["reached_frac"], 0.5)
