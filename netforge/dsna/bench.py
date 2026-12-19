"""
Performance measurements (Phase 12): correctness came first; this measures.

    python netforge.py dsna bench [--sizes 1000,5000,20000] [--ticks 500]

Per network size:
  build_s              construction time (wiring included)
  ticks_per_s          simulation steps per second (plasticity on)
  neuron_updates_per_s N x ticks/s: the "neurons simulated per second"
                       a clock-driven simulator would have to match
  touched_per_s        neurons actually integrated per second (event-driven)
  events_per_s         synaptic events delivered per second
  tick_p50_ms/p99_ms   per-tick latency
  structural_ms        mean cost of one structural-plasticity pass
  mem_arrays_mb        numpy arrays + dict estimate (Network.nbytes)
  mem_peak_mb          tracemalloc peak during build + run
  samples_per_s        training throughput: encode + present + featurize
"""

import time
import tracemalloc

import numpy as np

from .config import default_dsna_cfg
from .network import Network
from .trainer import DSNAModel


def bench_size(n, ticks=500, degree=20, bg=0.005, seed=0):
    c = default_dsna_cfg()
    c["n_neurons"] = n
    c["init"]["out_degree"] = degree
    c["background_rate"] = bg
    c["structural"]["interval"] = 100
    tracemalloc.start()
    t0 = time.perf_counter()
    net = Network(c, seed=seed)
    build = time.perf_counter() - t0

    touched = [0]
    orig = net.model.integrate

    def counting(s, idx, cur, t, ms=0):
        touched[0] += idx.size
        return orig(s, idx, cur, t, ms)
    net.model.integrate = counting

    net.run(min(100, ticks))                       # warm-up: CSR built, activity settled
    d0, touched[0] = net.stats["delivered"], 0
    lat = np.zeros(ticks)
    t0 = time.perf_counter()
    for k in range(ticks):
        a = time.perf_counter()
        net.step()
        lat[k] = time.perf_counter() - a
    wall = time.perf_counter() - t0
    events = net.stats["delivered"] - d0

    sp = net.structural
    t1 = time.perf_counter()
    reps = 5
    for _ in range(reps):
        sp.step(net)
    structural_ms = (time.perf_counter() - t1) / reps * 1000
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return {"neurons": n, "synapses": net.n_synapses(), "build_s": round(build, 2),
            "ticks_per_s": round(ticks / wall, 1),
            "neuron_updates_per_s": int(n * ticks / wall),
            "touched_per_s": int(touched[0] / wall),
            "events_per_s": int(events / wall),
            "spikes_per_tick": round(net.neurons.rate.mean() * n, 1),
            "tick_p50_ms": round(float(np.percentile(lat, 50)) * 1000, 3),
            "tick_p99_ms": round(float(np.percentile(lat, 99)) * 1000, 3),
            "structural_ms": round(structural_ms, 2),
            "mem_arrays_mb": round(net.nbytes() / 2 ** 20, 2),
            "mem_peak_mb": round(peak / 2 ** 20, 2)}


def bench_training(n=400, samples=64, seed=0):
    c = default_dsna_cfg()
    c["n_neurons"] = n
    model = DSNAModel.build(c, 2, 2, True, seed)
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(samples, 2))
    t0 = time.perf_counter()
    F = [model.features(x)[0] for x in X]
    model.readout.update(np.array(F), (X[:, 0] > 0).astype(np.int64))
    wall = time.perf_counter() - t0
    ticks = samples * (model.present_ticks + model.rest_ticks)
    return {"neurons": n, "samples_per_s": round(samples / wall, 1),
            "ticks_per_s": round(ticks / wall, 1)}


def run(sizes=(1000, 5000, 20000), ticks=500):
    rows = [bench_size(n, ticks) for n in sizes]
    return {"simulation": rows, "training": bench_training()}


def format_table(res):
    rows = res["simulation"]
    keys = ["neurons", "synapses", "build_s", "ticks_per_s", "neuron_updates_per_s",
            "touched_per_s", "events_per_s", "spikes_per_tick", "tick_p50_ms",
            "tick_p99_ms", "structural_ms", "mem_arrays_mb", "mem_peak_mb"]
    w = max(len(k) for k in keys)
    lines = [f"{k:<{w}}  " + "  ".join(f"{r[k]:>12,}" if isinstance(r[k], int)
                                       else f"{r[k]:>12}" for r in rows) for k in keys]
    t = res["training"]
    lines.append(f"\ntraining throughput ({t['neurons']} neurons): "
                 f"{t['samples_per_s']} samples/s ({t['ticks_per_s']:,} ticks/s)")
    return "\n".join(lines)
