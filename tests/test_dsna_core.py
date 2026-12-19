"""Neuron model, synapse store, scheduler, signal propagation."""

import math
import unittest

import numpy as np

from _dsna_helpers import fire_times, quiet_net
from netforge.dsna import synapses as S
from netforge.dsna.scheduler import TimingWheel


class TestNeuron(unittest.TestCase):
    def test_fires_at_threshold(self):
        net = quiet_net(3)
        net.inject([0, 1], [1.2, 0.5])
        fired = net.step()
        self.assertEqual(fired.tolist(), [0])
        self.assertAlmostEqual(net.neuron(0).v, 0.0)          # reset
        self.assertAlmostEqual(net.neurons.v[1], 0.5)

    def test_membrane_decay_closed_form(self):
        net = quiet_net(2)
        tau = net.neurons.tau_m[0]
        net.inject([0], [0.5])
        net.step()
        net.run(9)                       # 10 ticks after the input tick... t=10
        expect = 0.5 * math.exp(-(net.t - 0) / tau)
        self.assertAlmostEqual(float(net.potentials([0])[0]), expect, places=9)
        # a second sub-threshold input adds to the decayed value, no spike
        net.inject([0], [0.5])
        self.assertEqual(net.step().size, 0)
        self.assertAlmostEqual(float(net.neurons.v[0]), expect + 0.5, places=9)

    def test_silent_neurons_not_touched(self):
        net = quiet_net(5)
        net.run(50)
        self.assertTrue((net.neurons.t_last == 0).all())

    def test_refractory(self):
        net = quiet_net(1, neuron__refractory=3)
        fired = []
        for _ in range(6):
            t = net.t
            net.inject([0], [2.0])
            if net.step().size:
                fired.append(t)
        # fires at 0, blocked for ticks 1-3, fires again at 4
        self.assertEqual(fired, [0, 4])

    def test_subtract_reset(self):
        net = quiet_net(1, neuron__reset_mode="subtract")
        net.inject([0], [1.5])
        net.step()
        self.assertAlmostEqual(net.neurons.v[0], 0.5)

    def test_neuron_view(self):
        net = quiet_net(4)
        net.connect(1, 2, 0.4, 3)
        net.connect(0, 1, 0.2, 1)
        v = net.neuron(1)
        self.assertEqual([o[0] for o in v.outgoing], [2])
        self.assertEqual([i[0] for i in v.incoming], [0])
        self.assertEqual(v.outgoing[0][2], 3)


class TestSynapses(unittest.TestCase):
    def test_directed_creation(self):
        net = quiet_net(4)
        sid, why = net.connect(0, 1, 0.5, 2)
        self.assertEqual(why, S.OK)
        self.assertEqual(net.syn.find(0, 1), sid)
        self.assertEqual(net.syn.find(1, 0), -1)        # direction matters
        self.assertIn(sid, net.syn.outgoing(0).tolist())
        self.assertIn(sid, net.syn.incoming(1).tolist())
        self.assertEqual(net.syn.validate(), [])

    def test_any_to_any_regardless_of_index(self):
        net = quiet_net(800)
        for a, b in [(312, 56), (56, 89), (89, 743), (743, 312)]:
            self.assertEqual(net.connect(a, b, 0.5)[1], S.OK)
        self.assertEqual(net.n_synapses(), 4)
        self.assertEqual(net.syn.validate(), [])

    def test_duplicate_prevented(self):
        net = quiet_net(3)
        net.connect(0, 1, 0.5)
        sid, why = net.connect(0, 1, 0.9)
        self.assertEqual((sid, why), (-1, S.DUPLICATE))
        self.assertEqual(net.n_synapses(), 1)
        self.assertAlmostEqual(net.syn.w[net.syn.find(0, 1)], 0.5)

    def test_reverse_is_independent(self):
        net = quiet_net(3)
        a, _ = net.connect(0, 1, 0.3, 1)
        b, _ = net.connect(1, 0, 0.7, 4)
        self.assertNotEqual(a, b)
        self.assertEqual((net.syn.w[a], net.syn.w[b]), (0.3, 0.7))
        self.assertEqual((net.syn.delay[a], net.syn.delay[b]), (1, 4))
        net.disconnect(0, 1)
        self.assertEqual(net.syn.find(0, 1), -1)
        self.assertEqual(net.syn.find(1, 0), b)
        self.assertEqual(net.syn.validate(), [])

    def test_self_connection_configurable(self):
        self.assertEqual(quiet_net(2).connect(1, 1, 0.5)[1], S.SELF)
        net = quiet_net(2, synapse__allow_self=True)
        self.assertEqual(net.connect(1, 1, 0.5)[1], S.OK)

    def test_degree_caps_and_weight_bounds(self):
        net = quiet_net(10, synapse__max_out=2, synapse__max_in=3)
        self.assertEqual(net.connect(0, 1, 5.0)[1], S.OK)
        self.assertEqual(net.syn.w[net.syn.find(0, 1)], 1.0)   # clipped to w_max
        net.connect(0, 2, 0.1)
        self.assertEqual(net.connect(0, 3, 0.1)[1], S.OUT_FULL)
        for p in (4, 5):
            net.connect(p, 1, 0.1)
        self.assertEqual(net.connect(6, 1, 0.1)[1], S.IN_FULL)

    def test_remove_and_reuse_keeps_consistency(self):
        net = quiet_net(50)
        rng = np.random.default_rng(0)
        for _ in range(2000):
            a, b = rng.integers(0, 50, 2)
            if rng.random() < 0.6:
                net.connect(a, b, rng.random())
            else:
                net.disconnect(a, b)
        self.assertEqual(net.syn.validate(), [])
        ptr, ids = net.syn.csr_out()
        for i in range(50):
            self.assertEqual(sorted(ids[ptr[i]:ptr[i + 1]].tolist()),
                             sorted(net.syn.out_map[i].values()))

    def test_csr_gather(self):
        net = quiet_net(6)
        for a, b in [(0, 1), (0, 2), (3, 4), (5, 0), (3, 1)]:
            net.connect(a, b, 0.5)
        ptr, ids = net.syn.csr_out()
        got = net.syn.gather(ptr, ids, np.array([3, 0]))
        want = list(net.syn.out_map[3].values()) + list(net.syn.out_map[0].values())
        self.assertEqual(sorted(got.tolist()), sorted(want))


class TestScheduler(unittest.TestCase):
    def test_delivery_order(self):
        w = TimingWheel(8)
        w.schedule_synaptic(0, np.array([1, 2, 3]), np.zeros(3, np.int32), np.array([3, 1, 3]))
        self.assertEqual(w.pending, 3)
        self.assertEqual(w.pop(1)[0].tolist(), [2])
        self.assertEqual(w.pop(2)[0].tolist(), [])
        self.assertEqual(sorted(w.pop(3)[0].tolist()), [1, 3])
        self.assertEqual(w.pending, 0)

    def test_overload_drops_and_counts(self):
        w = TimingWheel(4, max_events=5)
        w.schedule_synaptic(0, np.arange(4), np.zeros(4, np.int32), np.ones(4, np.int64))
        w.schedule_synaptic(0, np.arange(4), np.zeros(4, np.int32), np.ones(4, np.int64))
        self.assertEqual((w.pending, w.dropped), (5, 3))

    def test_rejects_bad_delay(self):
        w = TimingWheel(4)
        with self.assertRaises(ValueError):
            w.schedule_synaptic(0, np.array([1]), np.zeros(1, np.int32), np.array([5]))


class TestPropagation(unittest.TestCase):
    def test_chain(self):
        net = quiet_net(4)
        net.connect(0, 1, 1.0, 1)
        net.connect(1, 2, 1.0, 1)
        net.inject([0], [1.5])
        ft = fire_times(net, 5)
        self.assertEqual(ft, {0: [0], 1: [1], 2: [2]})

    def test_delayed_delivery(self):
        net = quiet_net(2)
        net.connect(0, 1, 1.0, 7)
        net.inject([0], [1.5])
        self.assertEqual(fire_times(net, 12), {0: [0], 1: [7]})

    def test_accumulation_of_multiple_inputs(self):
        net = quiet_net(4)
        for p in (0, 1, 2):
            net.connect(p, 3, 0.4, 2)
        net.inject([0, 1], [1.5, 1.5])
        self.assertNotIn(3, fire_times(net, 5))            # 0.8 < 1
        net.reset_activity()
        net.inject([0, 1, 2], [1.5, 1.5, 1.5])
        self.assertIn(3, fire_times(net, 5))               # 1.2 >= 1

    def test_inhibition(self):
        net = quiet_net(3)
        net.neurons.inhibitory[1] = True
        net.connect(0, 2, 1.0, 1)
        net.connect(1, 2, 1.0, 1)
        net.inject([0, 1], [1.5, 1.5])
        self.assertNotIn(2, fire_times(net, 4))

    def test_recurrent_loop_example(self):
        """312 -> 56 -> 89 -> 743 -> 312 keeps cycling, one hop per tick, with
        no recursion and bounded work."""
        net = quiet_net(800)
        cyc = [312, 56, 89, 743]
        for a, b in zip(cyc, cyc[1:] + cyc[:1]):
            net.connect(a, b, 1.0, 1)
        net.inject([312], [1.5])
        ft = fire_times(net, 400, set(cyc))
        self.assertEqual(ft[312][:3], [0, 4, 8])
        self.assertEqual(ft[56][:2], [1, 5])
        self.assertEqual(len(ft[743]), 100)
        self.assertLessEqual(net.wheel.pending, 1)

    def test_stale_events_dropped(self):
        net = quiet_net(2)
        net.connect(0, 1, 1.0, 5)
        net.inject([0], [1.5])
        net.step()                                   # 0 fires, event in flight
        net.disconnect(0, 1)
        net.connect(0, 1, 1.0, 5)                    # slot reused, new generation
        self.assertNotIn(1, fire_times(net, 8))
        self.assertEqual(net.stats["stale"], 1)


if __name__ == "__main__":
    unittest.main()
