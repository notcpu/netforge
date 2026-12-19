import copy
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from netforge.dsna.config import default_dsna_cfg  # noqa: E402
from netforge.dsna.network import Network  # noqa: E402


def quiet_cfg(n=10, **over):
    """A hand-wirable network: no initial synapses, no learning, no noise,
    no threshold jitter, no inhibitory neurons. Tests opt back in."""
    c = default_dsna_cfg()
    c["n_neurons"] = n
    c["inhibitory_fraction"] = 0.0
    c["init"]["out_degree"] = 0
    c["neuron"]["threshold_jitter"] = 0.0
    c["learning"]["enabled"] = False
    c["structural"]["enabled"] = False
    c["learning"]["homeostasis"]["enabled"] = False
    c["learning"]["decay"]["enabled"] = False
    for path, val in over.items():
        o = c
        parts = path.split("__")
        for p in parts[:-1]:
            o = o[p]
        o[parts[-1]] = val
    return copy.deepcopy(c)


def quiet_net(n=10, seed=0, **over):
    return Network(quiet_cfg(n, **over), seed=seed)


def fire_times(net, ticks, neurons=None):
    """Run `ticks` ticks; return {neuron: [ticks it fired]}."""
    out = {}
    for _ in range(ticks):
        t = net.t
        for i in net.step().tolist():
            if neurons is None or i in neurons:
                out.setdefault(i, []).append(t)
    return out
