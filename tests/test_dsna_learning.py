"""Synaptic learning rules and structural plasticity."""

import unittest

import numpy as np

from _dsna_helpers import quiet_net
from netforge.dsna import metrics as M


def stdp_net(**over):
    kw = dict(learning__enabled=True, learning__stdp__a_plus=0.05,
              learning__stdp__a_minus=0.05)
    kw.update(over)
    return quiet_net(3, **kw)


class TestSTDP(unittest.TestCase):
    def _pair(self, net, first, second, gap):
        net.inject([first], [1.5])
        net.step()
        net.run(gap - 1)
        net.inject([second], [1.5])
        net.step()
        net.run(30)

    def test_pre_before_post_potentiates(self):
        net = stdp_net()
        sid, _ = net.connect(0, 1, 0.3, 1)
        self._pair(net, 0, 1, 3)              # arrives at t=1, post fires at t=3
        self.assertGreater(net.syn.w[sid], 0.3)
        expect = 0.3 + 0.05 * np.exp(-2 / 20.0)
        self.assertAlmostEqual(net.syn.w[sid], expect, places=9)

    def test_post_before_pre_depresses(self):
        net = stdp_net()
        sid, _ = net.connect(0, 1, 0.3, 1)
        self._pair(net, 1, 0, 3)              # post fires at 0, pre arrives at 4
        self.assertLess(net.syn.w[sid], 0.3)
        self.assertAlmostEqual(net.syn.w[sid], 0.3 - 0.05 * np.exp(-4 / 20.0), places=9)

    def test_delay_is_respected(self):
        """Pre fires before post at the soma, but the signal arrives after
        the post spike: with delay 6 that is LTD, not LTP."""
        net = stdp_net()
        sid, _ = net.connect(0, 1, 0.3, 6)
        self._pair(net, 0, 1, 3)
        self.assertLess(net.syn.w[sid], 0.3)

    def test_frozen_when_not_plastic(self):
        net = stdp_net()
        sid, _ = net.connect(0, 1, 0.3, 1)
        net.plastic = False
        self._pair(net, 0, 1, 3)
        self.assertEqual(net.syn.w[sid], 0.3)

    def test_reward_gated(self):
        net = stdp_net(learning__stdp__mode="reward")
        sid, _ = net.connect(0, 1, 0.3, 1)
        self._pair(net, 0, 1, 3)
        self.assertEqual(net.syn.w[sid], 0.3)          # only eligibility so far
        self.assertGreater(net.syn.elig[sid], 0)
        net.apply_reward(1.0)
        self.assertGreater(net.syn.w[sid], 0.3)
        w = net.syn.w[sid]
        net.apply_reward(-1.0)
        self.assertLess(net.syn.w[sid], w)

    def test_bounds(self):
        net = stdp_net(learning__stdp__a_plus=5.0)
        sid, _ = net.connect(0, 1, 0.9, 1)
        self._pair(net, 0, 1, 2)
        self.assertEqual(net.syn.w[sid], 1.0)


class TestPeriodicRules(unittest.TestCase):
    def test_decay(self):
        net = quiet_net(2, learning__enabled=True, learning__decay__enabled=True,
                        learning__decay__rate=0.01, learning__decay__interval=10)
        sid, _ = net.connect(0, 1, 0.5)
        net.run(100)
        self.assertAlmostEqual(net.syn.w[sid], 0.5 * 0.99 ** 100, places=9)

    def test_homeostasis_raises_threshold_of_busy_neuron(self):
        net = quiet_net(2, learning__enabled=True,
                        learning__homeostasis__enabled=True,
                        learning__homeostasis__tau_rate=100.0)
        for _ in range(400):
            net.inject([0], [1.5])
            net.step()
        self.assertGreater(net.neurons.rate[0], 0.1)
        self.assertGreater(net.neurons.theta[0], 1.0)
        self.assertLess(net.neurons.theta[1], 1.0)     # silent neuron gets easier

    def test_oja_hebbian(self):
        net = quiet_net(3, learning__enabled=True, learning__hebbian__enabled=True,
                        learning__hebbian__interval=10, learning__hebbian__eta=1.0)
        a, _ = net.connect(0, 1, 0.1)
        b, _ = net.connect(0, 2, 0.1)
        net.neurons.rate[:] = [0.2, 0.2, 0.0]
        net.run(10)
        self.assertGreater(net.syn.w[a], 0.1)           # co-active
        self.assertEqual(net.syn.w[b], 0.1)             # post silent: no change


def structural_net(**over):
    kw = dict(learning__enabled=True, structural__enabled=True,
              structural__interval=20, structural__locality=0.0,
              structural__formation_threshold=0.5, structural__window=20,
              structural__min_age=50, structural__prune_threshold=0.05)
    kw.update(over)
    return quiet_net(6, **kw)


class TestStructural(unittest.TestCase):
    def test_correlated_pair_forms_connection(self):
        net = structural_net()
        for _ in range(10):
            net.inject([2], [1.5])
            net.step()
            net.run(2)
            net.inject([4], [1.5])
            net.step()
            net.run(16)
        self.assertGreaterEqual(net.syn.find(2, 4), 0)
        self.assertEqual(net.syn.find(4, 2), -1)       # anti-causal not formed
        self.assertGreater(net.stats["formed"], 0)
        self.assertEqual(net.syn.validate(), [])

    def test_formation_costs_resource(self):
        net = structural_net(structural__formation_cost=10.0, structural__resource_max=3.0)
        for _ in range(10):
            net.inject([2], [1.5]); net.step(); net.run(2)
            net.inject([4], [1.5]); net.step(); net.run(16)
        self.assertEqual(net.syn.find(2, 4), -1)
        self.assertGreater(net.stats["rejected"]["resource"], 0)

    def test_prune_weak_old_only(self):
        net = structural_net()
        old_weak, _ = net.connect(0, 1, 0.01)
        old_strong, _ = net.connect(0, 2, 0.5)
        net.run(30)
        young_weak, _ = net.connect(0, 3, 0.01)
        net.run(30)                                     # t=60: old ones are 60 ticks old
        self.assertEqual(net.syn.find(0, 1), -1)
        self.assertGreaterEqual(net.syn.find(0, 2), 0)
        self.assertGreaterEqual(net.syn.find(0, 3), 0)  # only 30 ticks old
        self.assertEqual(net.stats["pruned"], 1)

    def test_independent_of_weight_learning(self):
        net = structural_net(learning__stdp__enabled=False)
        sid, _ = net.connect(0, 1, 0.3, 1)
        for _ in range(5):
            net.inject([0], [1.5]); net.step(); net.inject([1], [1.5]); net.step(); net.run(10)
        self.assertEqual(net.syn.w[sid], 0.3)           # weights untouched


class TestMetrics(unittest.TestCase):
    def test_summary_and_communities(self):
        net = quiet_net(20)
        for g in (range(0, 10), range(10, 20)):          # two dense cliques
            for a in g:
                for b in g:
                    if a != b:
                        net.connect(a, b, 0.5)
        net.connect(0, 10, 0.5)
        labels, q = M.communities(net)
        self.assertEqual(len(set(labels[:10])), 1)
        self.assertNotEqual(labels[0], labels[15])
        self.assertGreater(q, 0.4)
        self.assertAlmostEqual(M.clustering(net, sample=20), 1.0, delta=0.05)
        s = M.summary(net, full=True)
        self.assertEqual(s["n_synapses"], 181)

    def test_selectivity(self):
        R = np.array([[1, 0], [1, 0], [0, 0], [1, 0]])
        s = M.selectivity(R, [0, 0, 1, 1], 2)
        self.assertGreater(s[0], 0)
        self.assertEqual(s[1], 0)


if __name__ == "__main__":
    unittest.main()
