"""
DSNA configuration: the `run["dsna"]` section of netforge's run_cfg.

Follows netforge's conventions: plain JSON-serialisable dicts, defaults in one
function, and a validator that returns a list of strings instead of raising.
Units: time is in ticks (`dt` ms each), rates in spikes/tick.
"""

import copy

NEURON_MODELS = ("lif",)
RESET_MODES = ("reset", "subtract")
ENCODERS = ("rate", "population", "current")
DECODER_FEATURES = ("counts", "counts+potential")
STDP_MODES = ("direct", "reward")
BACKENDS = ("auto", "event", "torch")
SOLVERS = ("ridge", "sgd")
SCALING_MODES = ("cap", "both")


def default_dsna_cfg():
    return {
        "n_neurons": 400,
        "backend": "auto",               # auto (torch on a CUDA GPU, else event) | event | torch
        "device": "auto",                # torch backend: auto | cuda | cpu
        "dt": 1.0,                       # ms per tick (only scales tau_m)
        "space_dims": 2,                 # positions in [0,1]^d - a metric, not layers
        "inhibitory_fraction": 0.2,
        "background_rate": 0.0,          # P(spontaneous kick) per neuron per tick
        "background_current": 1.0,

        "neuron": {
            "model": "lif",
            "tau_m": 20.0,               # membrane time constant (ms)
            "tau_jitter": 0.0,           # relative per-neuron spread of tau_m
            "v_rest": 0.0,
            "v_reset": 0.0,
            "threshold": 1.0,
            "threshold_jitter": 0.1,     # relative per-neuron spread of theta
            "refractory": 2,             # ticks
            "reset_mode": "reset",       # reset | subtract
        },

        "init": {
            "out_degree": 10,            # initial synapses per neuron (mean)
            "locality": 0.2,             # lambda of exp(-d/lambda); 0 = uniform
            "w_mean": 0.25,
            "w_std": 0.08,
            "delay_min": 1,
            "delay_max": 4,
            "delay_per_distance": 6.0,   # extra ticks per unit distance
        },

        "synapse": {
            "w_min": 0.0,
            "w_max": 1.0,
            "max_delay": 16,
            "allow_self": False,
            "max_out": 64,
            "max_in": 64,
            "inhibitory_gain": 1.5,
        },

        "learning": {
            "enabled": True,
            "stdp": {"enabled": True, "mode": "direct",
                     "a_plus": 0.008, "a_minus": 0.009,
                     "tau_plus": 20.0, "tau_minus": 20.0,
                     "tau_elig": 200.0, "reward_lr": 1.0,
                     "inhibitory_plastic": False},
            "hebbian": {"enabled": False, "eta": 0.5, "alpha": 1.0,
                        "interval": 100},
            "decay": {"enabled": True, "rate": 2e-5, "w_rest": 0.0,
                      "interval": 100},
            "homeostasis": {"enabled": True, "target_rate": 0.02,
                            "eta": 0.01, "tau_rate": 1000.0,
                            "theta_min": 0.3, "theta_max": 5.0,
                            "interval": 20},
            # caps each neuron's summed excitatory input (stops STDP runaway)
            "scaling": {"enabled": True, "target_in": 0.0, "eta": 0.5,
                        "interval": 100, "mode": "cap"},
        },

        "structural": {
            "enabled": True,
            "interval": 250,
            "prune_threshold": 0.02,
            "min_age": 2000,
            "formation_threshold": 0.3,
            "window": 20,
            "locality": 0.3,
            "candidates_per_step": 200,
            "max_new_per_step": 20,
            "formation_cost": 1.0,
            "resource_max": 3.0,
            "resource_regen": 0.002,     # per tick
            "w_new": 0.1,
        },

        "safety": {
            "max_spikes_per_tick": 0,    # 0 = auto: max(32, 10% of neurons)
            "max_queue_events": 2_000_000,
            "max_input": 5.0,            # per-neuron per-tick input clamp
        },

        "io": {
            "encoder": "rate",           # rate | population | current
            "input_fanout": 8,           # neurons each channel projects to
            "input_gain": 1.2,
            "max_rate": 0.3,             # spikes/tick at full drive (rate enc.)
            "population_size": 6,        # tuning curves per channel
            "present_ticks": 40,
            "rest_ticks": 10,
            "reset_between": True,       # clear membrane state between samples
            "readout_fraction": 1.0,
            "features": "counts+potential",
            "readout_lr": 0.05,          # classification (softmax SGD)
            "readout_lr_regression": 0.5,  # regression (normalised step, 0-1)
            "readout_l2": 1e-4,
            "readout_solver": "ridge",   # ridge (exact least squares, refit) | sgd
            "ridge_every": 10,           # steps between ridge refits
            "ridge_rows": 2048,          # max training rows used per refit
            "holdout": 0.15,             # rows held out for eval when the data has no split
        },

        "log": {
            "stats_every": 10,           # steps between structural stats
            "snapshot_every": 0,         # steps between viz snapshots (0=off)
            "live_view": False,          # write <checkpoint>_live.npz while training
            "live_every_s": 0.5,         # at most this often (wall-clock seconds)
            "metrics_file": True,        # <checkpoint>.dsna.jsonl
        },
    }


def _num(v, default):
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def backfill_dsna_cfg(cfg):
    """Return a copy with every missing default filled in."""
    base = default_dsna_cfg()
    if not isinstance(cfg, dict):
        return base

    def fill(dst, src):
        for k, v in src.items():
            if k not in dst or dst[k] is None:
                dst[k] = copy.deepcopy(v)
            elif isinstance(v, dict) and isinstance(dst.get(k), dict):
                fill(dst[k], v)
        return dst
    return fill(copy.deepcopy(cfg), base)


def validate_dsna_cfg(cfg):
    """Human-readable problems with a dsna cfg. Never raises."""
    c = backfill_dsna_cfg(cfg)
    errs = []
    n = int(_num(c["n_neurons"], 0))
    if n < 2:
        errs.append(f"dsna.n_neurons must be >= 2, got {c['n_neurons']}")
    if _num(c["dt"], 0) <= 0:
        errs.append("dsna.dt must be > 0")
    if int(_num(c["space_dims"], 0)) < 1:
        errs.append("dsna.space_dims must be >= 1")
    f = _num(c["inhibitory_fraction"], -1)
    if not 0 <= f < 1:
        errs.append("dsna.inhibitory_fraction must be in [0, 1)")
    if not 0 <= _num(c["background_rate"], -1) <= 1:
        errs.append("dsna.background_rate must be in [0, 1]")

    nc = c["neuron"]
    if nc.get("model") not in NEURON_MODELS:
        errs.append(f"dsna.neuron.model must be one of {NEURON_MODELS}")
    if nc.get("reset_mode") not in RESET_MODES:
        errs.append(f"dsna.neuron.reset_mode must be one of {RESET_MODES}")
    if _num(nc["tau_m"], 0) <= 0:
        errs.append("dsna.neuron.tau_m must be > 0")
    if _num(nc["threshold"], 0) <= _num(nc["v_reset"], 0):
        errs.append("dsna.neuron.threshold must exceed v_reset")
    if int(_num(nc["refractory"], -1)) < 0:
        errs.append("dsna.neuron.refractory must be >= 0")

    sc = c["synapse"]
    if _num(sc["w_min"], 0) < 0 or _num(sc["w_max"], 0) <= _num(sc["w_min"], 0):
        errs.append("dsna.synapse needs 0 <= w_min < w_max "
                    "(weights are magnitudes; inhibition comes from the neuron)")
    md = int(_num(sc["max_delay"], 0))
    if md < 1:
        errs.append("dsna.synapse.max_delay must be >= 1")
    ic = c["init"]
    if not 1 <= int(_num(ic["delay_min"], 0)) <= int(_num(ic["delay_max"], 0)) <= max(1, md):
        errs.append("dsna.init needs 1 <= delay_min <= delay_max <= synapse.max_delay")
    if int(_num(sc["max_out"], 0)) < 1 or int(_num(sc["max_in"], 0)) < 1:
        errs.append("dsna.synapse.max_out / max_in must be >= 1")
    if _num(ic["out_degree"], -1) < 0:
        errs.append("dsna.init.out_degree must be >= 0")
    if n >= 2 and _num(ic["out_degree"], 0) > n - 1 + bool(sc.get("allow_self")):
        errs.append(f"dsna.init.out_degree {ic['out_degree']} exceeds the "
                    f"{n - 1} possible targets")

    st = c["learning"]["stdp"]
    if st.get("mode") not in STDP_MODES:
        errs.append(f"dsna.learning.stdp.mode must be one of {STDP_MODES}")
    for k in ("tau_plus", "tau_minus", "tau_elig"):
        if _num(st[k], 0) <= 0:
            errs.append(f"dsna.learning.stdp.{k} must be > 0")
    hc = c["learning"]["homeostasis"]
    if _num(hc["target_rate"], 0) <= 0:
        errs.append("dsna.learning.homeostasis.target_rate must be > 0")
    if _num(hc["theta_min"], 0) <= 0 or _num(hc["theta_max"], 0) < _num(hc["theta_min"], 0):
        errs.append("dsna.learning.homeostasis needs 0 < theta_min <= theta_max")
    for k in ("hebbian", "decay", "homeostasis"):
        if int(_num(c["learning"][k]["interval"], 0)) < 1:
            errs.append(f"dsna.learning.{k}.interval must be >= 1")

    s = c["structural"]
    if int(_num(s["interval"], 0)) < 1:
        errs.append("dsna.structural.interval must be >= 1")
    if int(_num(s["window"], 0)) < 1:
        errs.append("dsna.structural.window must be >= 1")
    if _num(s["formation_cost"], -1) < 0:
        errs.append("dsna.structural.formation_cost must be >= 0")
    if int(_num(s["max_new_per_step"], -1)) < 0:
        errs.append("dsna.structural.max_new_per_step must be >= 0")

    if c.get("backend") not in BACKENDS:
        errs.append(f"dsna.backend must be one of {BACKENDS}")
    if str(c.get("device", "auto")).split(":")[0] not in ("auto", "cuda", "cpu"):
        errs.append("dsna.device must be auto, cuda or cpu")
    scl = c["learning"]["scaling"]
    if scl.get("mode") not in SCALING_MODES:
        errs.append(f"dsna.learning.scaling.mode must be one of {SCALING_MODES}")
    if not 0 < _num(scl["eta"], 0) <= 1:
        errs.append("dsna.learning.scaling.eta must be in (0, 1]")
    if int(_num(scl["interval"], 0)) < 1:
        errs.append("dsna.learning.scaling.interval must be >= 1")

    io = c["io"]
    if io.get("readout_solver") not in SOLVERS:
        errs.append(f"dsna.io.readout_solver must be one of {SOLVERS}")
    if int(_num(io["ridge_every"], 0)) < 1 or int(_num(io["ridge_rows"], 0)) < 2:
        errs.append("dsna.io.ridge_every must be >= 1 and ridge_rows >= 2")
    if not 0 <= _num(io["holdout"], -1) < 0.9:
        errs.append("dsna.io.holdout must be in [0, 0.9)")
    if io.get("encoder") not in ENCODERS:
        errs.append(f"dsna.io.encoder must be one of {ENCODERS}")
    if io.get("features") not in DECODER_FEATURES:
        errs.append(f"dsna.io.features must be one of {DECODER_FEATURES}")
    if int(_num(io["present_ticks"], 0)) < 1:
        errs.append("dsna.io.present_ticks must be >= 1")
    if int(_num(io["rest_ticks"], -1)) < 0:
        errs.append("dsna.io.rest_ticks must be >= 0")
    if n >= 2 and not 1 <= int(_num(io["input_fanout"], 0)) <= n:
        errs.append("dsna.io.input_fanout must be in [1, n_neurons]")
    if not 0 < _num(io["readout_fraction"], 0) <= 1:
        errs.append("dsna.io.readout_fraction must be in (0, 1]")
    if not 0 < _num(io["readout_lr_regression"], 0) < 1:
        errs.append("dsna.io.readout_lr_regression must be in (0, 1); "
                    "it is the fraction of the error corrected per step")
    if not 0 < _num(io["max_rate"], 0) <= 1:
        errs.append("dsna.io.max_rate must be in (0, 1]")
    return errs


def estimate_synapses(cfg):
    """Expected synapse count after initialisation (for param estimates)."""
    c = backfill_dsna_cfg(cfg)
    n = int(_num(c["n_neurons"], 0))
    k = min(_num(c["init"]["out_degree"], 0), float(c["synapse"]["max_out"]))
    return int(max(0, n) * max(0.0, k))
