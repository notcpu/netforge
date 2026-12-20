"""3D brain viewer backend: scene/regions/layout, presentations, HTTP server."""
import json
import os
import shutil
import tempfile
import threading
import time
import unittest
import urllib.request

import numpy as np

from netforge.brain import scene as S
from netforge.brain.server import State, find_files, serve
from netforge.brain.session import Session
from netforge.dsna.checkpoint import save_dsna
from netforge.dsna.config import backfill_dsna_cfg
from netforge.dsna.trainer import DSNAModel, save_snapshot


def make_model(n=300, seed=0, n_features=2):
    cfg = backfill_dsna_cfg({"n_neurons": n, "init": {"out_degree": 8},
                             "io": {"encoder": "rate", "present_ticks": 20, "rest_ticks": 5}})
    m = DSNAModel.build(cfg, n_features, 1, classification=False, seed=seed)
    m.readout.W = np.random.default_rng(seed).normal(0, 0.3, m.readout.W.shape)
    return m, cfg


class BrainTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.mkdtemp(prefix="brain_test_")
        cls.model, cfg = make_model()
        cls.ckpt = os.path.join(cls.dir, "net.pt")
        run = {"dsna": cfg, "data": {}}
        save_dsna(cls.ckpt, cls.model.net, cls.model.encoder, cls.model.readout, 7,
                  run_cfg=run, extra={"x_stats": {"x_mean": [10.0, -1.0], "x_std": [2.0, 0.5]}})
        cls.snap = os.path.join(cls.dir, "net_snapshots", "step_0000007.npz")
        save_snapshot(cls.model.net, cls.snap, cls.model)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.dir, ignore_errors=True)

    def test_checkpoint_scene(self):
        src = S.load_source(self.ckpt)
        self.assertEqual(src.mode, "checkpoint")
        sc = S.Scene(src)
        self.assertTrue((sc.region >= 0).all(), "every neuron belongs to a region")
        kinds = [r["kind"] for r in sc.regions]
        self.assertEqual(kinds[:2], ["input", "output"])
        inp = np.unique(src.in_targets)
        self.assertTrue((sc.region[inp] == 0).all())
        self.assertTrue(S.inside_brain(sc.pos / S.SCALE, 1.0).all(), "all neurons inside the brain")
        for r in sc.regions:
            self.assertTrue(r["role"] and r["lines"], r["name"])
        p = sc.payload(src)
        json.dumps(p, default=float)
        self.assertTrue(p["meta"]["interactive"])
        self.assertEqual([f["mean"] for f in p["meta"]["features"]], [10.0, -1.0])

    def test_input_flows_back_to_front(self):
        sc = S.Scene(S.load_source(self.ckpt))
        z = {r["kind"]: r["anchor"][2] for r in sc.regions if r["kind"] in ("input", "output")}
        self.assertLess(z["input"], z["output"])

    def test_snapshot_scene_and_pairing(self):
        src = S.load_source(self.snap)
        self.assertEqual(src.mode, "snapshot")
        self.assertIsNotNone(src.in_targets, "snapshot carries the input targets")
        p = S.Scene(src).payload(src)
        self.assertFalse(p["meta"]["interactive"])
        self.assertEqual(p["meta"]["paired_checkpoint"], os.path.abspath(self.ckpt))
        self.assertEqual(p["regions"][0]["kind"], "input")

    def test_presentation_matches_readout(self):
        src = S.load_source(self.ckpt)
        ses = Session(src, seed=3)
        out = ses.present([14.0, 0.0])
        P, R = out["present_ticks"], out["rest_ticks"]
        self.assertEqual(len(out["frames"]), P + R)
        self.assertEqual(out["frames"][P - 1]["e"], out["final"],
                         "the estimate after the last input tick is the answer")
        np.testing.assert_allclose(out["z"], [2.0, 2.0])
        self.assertFalse(src.model.net.plastic, "presenting never changes the network")
        w0 = src.model.net.syn.w.copy()
        ses.present([3.0, -2.0])
        np.testing.assert_array_equal(w0, src.model.net.syn.w)
        with self.assertRaises(ValueError):
            ses.present([1.0])

    def test_find_files(self):
        found = {os.path.basename(f["path"]): f["kind"] for f in find_files([self.dir])}
        self.assertEqual(found.get("net.pt"), "checkpoint")
        self.assertEqual(found.get("step_0000007.npz"), "snapshot")

    def test_live_poll_keeps_layout(self):
        live = os.path.join(self.dir, "run_live.npz")
        st = State([self.dir])
        self.assertTrue(st.open(live)["waiting"], "missing live file: wait for training")
        save_snapshot(self.model.net, live, self.model)
        p = st.open(live)
        pos0 = list(p["pos"])
        self.assertFalse(st.poll()["changed"])
        time.sleep(0.05)
        self.model.net.run(5)
        save_snapshot(self.model.net, live, self.model)
        os.utime(live, None)
        q = st.poll()
        self.assertTrue(q["changed"])
        self.assertEqual(q["pos"], pos0, "same layout while following a run")

    def test_server_requires_token_and_local_host(self):
        srv, url, token = serve([self.dir], 0)
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            html = urllib.request.urlopen(url).read().decode()
            self.assertIn(token, html)
            self.assertNotIn("__BRAIN_TOKEN__", html)
            for path, headers in (("api/files", {}), ("api/files", {"X-Brain-Token": "nope"})):
                req = urllib.request.Request(url + path, headers=headers)
                with self.assertRaises(urllib.error.HTTPError) as cm:
                    urllib.request.urlopen(req)
                self.assertEqual(cm.exception.code, 403)
            req = urllib.request.Request(url + "api/files", headers={"X-Brain-Token": token})
            self.assertIn("files", json.loads(urllib.request.urlopen(req).read()))
            req = urllib.request.Request(url, headers={"Host": "evil.example"})
            with self.assertRaises(urllib.error.HTTPError):
                urllib.request.urlopen(req)
            req = urllib.request.Request(url + "static/js/main.js")
            r = urllib.request.urlopen(req)
            self.assertEqual(r.headers["Content-Type"], "text/javascript")
            with self.assertRaises(urllib.error.HTTPError):
                urllib.request.urlopen(url + "static/../server.py")
        finally:
            srv.shutdown()
            srv.server_close()


if __name__ == "__main__":
    unittest.main()
