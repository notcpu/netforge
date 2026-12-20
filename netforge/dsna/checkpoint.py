"""
DSNA checkpoints through netforge's atomic writer.

The payload is a dict of numpy arrays and plain values (`format: "dsna-1"`),
written with `checkpoint._atomic_save` (temp file, fsync, .bak, os.replace),
and with the same JSON sidecar netforge's `ckpt_info` reads. Everything needed
for bit-exact continuation is stored: neuron + synapse state, pending events,
spike history, every RNG state, encoder port, and readout.
"""

import os

import numpy as np

from .. import checkpoint as nf_ckpt
from .encoding import InputPort, Readout, build_encoder
from .network import Network

FORMAT = "dsna-1"


def save_dsna(path, net, encoder, readout, step, run_cfg=None, data_rng=None,
              extra=None):
    payload = {
        "format": FORMAT,
        "step": int(step),
        "network": net.state_dict(),
        "encoder": {"port": encoder.port.state_dict()} if encoder is not None else None,
        "readout": readout.state_dict() if readout is not None else None,
        "data_rng": data_rng.bit_generator.state if data_rng is not None else None,
        "run_cfg": run_cfg,
        "model_cfg": {"family": "dsna", "n_neurons": net.n},
        "extra": extra or {},
    }
    ok = nf_ckpt._atomic_save(payload, path)
    if ok:
        nf_ckpt._write_sidecar(path, {
            "step": int(step),
            "n_params": int(net.n_synapses() + (readout.n_params() if readout else 0)),
            "model_cfg": payload["model_cfg"],
            "tokenizer": None,
            "format": FORMAT,
            "n_synapses": int(net.n_synapses()),
            "t": int(net.t),
            "bytes": os.path.getsize(path),
        })
    return ok


def is_dsna_ckpt(ck):
    return isinstance(ck, dict) and ck.get("format") == FORMAT


def load_dsna(path, n_features=None):
    """Returns dict(net, encoder, readout, step, data_rng, run_cfg) or None."""
    ck = nf_ckpt.load_ckpt(path)
    if not is_dsna_ckpt(ck):
        return None
    net = Network.from_state_dict(ck["network"])
    enc = None
    run = ck.get("run_cfg") or {}
    if ck.get("encoder"):
        port = InputPort.from_state_dict(ck["encoder"]["port"])
        io = (run.get("dsna") or net.cfg)["io"] if run else net.cfg["io"]
        nf = n_features or port.n_channels
        if io.get("encoder") == "population":
            nf = port.n_channels // max(1, int(io.get("population_size", 6)))
        enc = build_encoder(io, net, nf, rng=np.random.default_rng(0))
        enc.port = port
    rd = Readout.from_state_dict(ck["readout"]) if ck.get("readout") else None
    drng = None
    if ck.get("data_rng"):
        drng = np.random.default_rng()
        drng.bit_generator.state = ck["data_rng"]
    return {"net": net, "encoder": enc, "readout": rd, "step": int(ck.get("step", 0)),
            "data_rng": drng, "run_cfg": run, "path": ck.get("_path", path),
            "extra": ck.get("extra") or {}}
