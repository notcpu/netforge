"""
DSNA network viewer (tkinter). Separate from the simulation: it only ever
reads `Network.snapshot()` dicts, either live from a worker thread or from
.npz snapshot files written during training.

    python netforge.py dsna viz                       live demo network
    python netforge.py dsna viz --config run.json     live, your dsna settings
    python netforge.py dsna viz --snapshots dir/      browse a training run

What is drawn:
  neurons     circle per neuron at its spatial position; fill = community
              colour, brightness = membrane potential / threshold; a square
              marks inhibitory neurons
  spikes      white ring on neurons that fired in the last few ticks
  synapses    directed arrows; width = weight; blue = excitatory, red =
              inhibitory; green = formed recently; grey dashed = removed
              recently
  signals     yellow dots travelling along synapses (in-flight events)
  inspect     click a neuron: its state and every incoming/outgoing synapse

Snapshots: "save" writes the current view to .npz; the history slider scrubs
the last 200 live snapshots (or every file in --snapshots mode).
"""

import colorsys
import glob
import json
import os
import threading
import time
import tkinter as tk
from collections import deque
from tkinter import filedialog, ttk

import numpy as np

from . import metrics as M

BG, PANEL, TEXT, MUTED = "#0f1115", "#171a21", "#e6e6e6", "#8a8f98"
EXC, INH, NEW, GONE, SIG = "#4f8cff", "#ff5b5b", "#3ddc84", "#666b73", "#ffd84d"
RECENT_TICKS = 1000


def _hue(label, n_labels):
    h = (label * 0.61803398875) % 1.0
    return h


def _rgb(h, s, v):
    r, g, b = colorsys.hsv_to_rgb(h, s, v)
    return f"#{int(r * 255):02x}{int(g * 255):02x}{int(b * 255):02x}"


def load_snapshot(path):
    with np.load(path, allow_pickle=False) as z:
        d = {k: z[k] for k in z.files}
    d["stats"] = json.loads(str(d.get("stats", "{}")))
    for k in ("t", "n", "n_synapses_total"):
        if k in d:
            d[k] = int(d[k])
    return d


def save_snapshot_dict(snap, path):
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    s = dict(snap)
    s.pop("details", None)
    s.pop("labels", None)
    stats = s.pop("stats", {})
    np.savez_compressed(path, stats=json.dumps(stats), **s)


# ---------------------------------------------------------------------------
# Sources
# ---------------------------------------------------------------------------

class LiveSource:
    """Runs a Network in a daemon thread with a random driving input and
    keeps the latest snapshot + a bounded history. The viewer never touches
    the network except through `inspect()` (under the lock)."""

    def __init__(self, dsna_cfg=None, seed=0, n_inputs=4):
        from .config import backfill_dsna_cfg
        from .encoding import InputPort, RateEncoder
        from .network import Network
        cfg = backfill_dsna_cfg(dsna_cfg)
        self.net = Network(cfg, seed=seed)
        self.lock = threading.Lock()
        rng = np.random.default_rng(seed + 1)
        self.enc = RateEncoder(InputPort(self.net.n, n_inputs,
                                         int(cfg["io"]["input_fanout"]),
                                         float(cfg["io"]["input_gain"]), rng),
                               float(cfg["io"]["max_rate"]))
        self.rng = rng
        self.ticks_per_frame = 5
        self.paused = False
        self.history = deque(maxlen=200)
        self.latest = None
        self.max_edges = 1500
        self._step_once = False
        self._x = rng.normal(size=n_inputs)
        self._stop = False
        self.thread = threading.Thread(target=self._loop, daemon=True, name="dsna-viz-sim")
        self.thread.start()

    def _loop(self):
        k = 0
        while not self._stop:
            if self.paused and not self._step_once:
                time.sleep(0.03)
                continue
            n = 1 if self._step_once else self.ticks_per_frame
            self._step_once = False
            with self.lock:
                for _ in range(n):
                    if k % 200 == 0:           # a new input pattern every 200 ticks
                        self._x = self.rng.normal(size=self.enc.port.n_channels) * 1.5
                    tg, cur = self.enc.plan(self._x, 1, self.rng)[0]
                    if len(tg):
                        self.net.inject(tg, cur)
                    self.net.step()
                    k += 1
                snap = self.net.snapshot(max_edges=self.max_edges)
            self.latest = snap
            self.history.append(snap)
            time.sleep(0.01)

    def step(self):
        self._step_once = True

    def inspect(self, i):
        with self.lock:
            return self.net.neuron(i)

    def stop(self):
        self._stop = True


class FileSource:
    def __init__(self, folder):
        self.files = sorted(glob.glob(os.path.join(folder, "*.npz")))
        if not self.files:
            raise FileNotFoundError(f"no .npz snapshots in {folder}")
        self.cache = {}

    def get(self, idx):
        idx = max(0, min(idx, len(self.files) - 1))
        if idx not in self.cache:
            if len(self.cache) > 20:
                self.cache.pop(next(iter(self.cache)))
            self.cache[idx] = load_snapshot(self.files[idx])
        return self.cache[idx]


# ---------------------------------------------------------------------------
# Viewer
# ---------------------------------------------------------------------------

class Viewer:
    def __init__(self, root, source):
        self.root, self.src = root, source
        self.live = isinstance(source, LiveSource)
        root.title("DSNA network view")
        root.configure(bg=BG)
        root.geometry("1280x820")
        self.selected = None
        self.hist_pos = None          # None = follow live
        self.labels = None
        self.labels_t = -10 ** 9
        self.show = {k: tk.BooleanVar(value=True)
                     for k in ("synapses", "signals", "removed", "new")}

        bar = tk.Frame(root, bg=PANEL)
        bar.pack(side="top", fill="x")
        if self.live:
            self.pause_btn = ttk.Button(bar, text="pause", command=self.toggle_pause)
            self.pause_btn.pack(side="left", padx=4, pady=4)
            ttk.Button(bar, text="step", command=self.src.step).pack(side="left", padx=2)
            tk.Label(bar, text="ticks/frame", bg=PANEL, fg=MUTED).pack(side="left", padx=(10, 2))
            self.speed = tk.IntVar(value=5)
            tk.Spinbox(bar, from_=1, to=200, width=4, textvariable=self.speed,
                       command=self._speed).pack(side="left")
        tk.Label(bar, text="max edges", bg=PANEL, fg=MUTED).pack(side="left", padx=(10, 2))
        self.edge_cap = tk.IntVar(value=1500)
        tk.Spinbox(bar, from_=0, to=20000, increment=250, width=6,
                   textvariable=self.edge_cap).pack(side="left")
        for k, v in self.show.items():
            tk.Checkbutton(bar, text=k, variable=v, bg=PANEL, fg=TEXT, selectcolor=BG,
                           activebackground=PANEL).pack(side="left", padx=4)
        ttk.Button(bar, text="save snapshot", command=self.save).pack(side="right", padx=4)
        ttk.Button(bar, text="open snapshot", command=self.open_file).pack(side="right", padx=2)

        body = tk.Frame(root, bg=BG)
        body.pack(fill="both", expand=True)
        self.canvas = tk.Canvas(body, bg=BG, highlightthickness=0)
        self.canvas.pack(side="left", fill="both", expand=True)
        self.canvas.bind("<Button-1>", self.on_click)
        side = tk.Frame(body, bg=PANEL, width=340)
        side.pack(side="right", fill="y")
        side.pack_propagate(False)
        self.stats_lbl = tk.Label(side, bg=PANEL, fg=TEXT, justify="left", anchor="nw",
                                  font=("Consolas", 9))
        self.stats_lbl.pack(fill="x", padx=8, pady=8)
        tk.Label(side, text="click a neuron to inspect", bg=PANEL, fg=MUTED).pack(anchor="w", padx=8)
        self.info = tk.Text(side, bg=BG, fg=TEXT, font=("Consolas", 9), relief="flat",
                            wrap="none")
        self.info.pack(fill="both", expand=True, padx=8, pady=8)

        foot = tk.Frame(root, bg=PANEL)
        foot.pack(side="bottom", fill="x")
        self.hist_lbl = tk.Label(foot, text="live", bg=PANEL, fg=MUTED, width=18)
        self.hist_lbl.pack(side="left", padx=6)
        self.slider = ttk.Scale(foot, from_=0, to=1, orient="horizontal",
                                command=self.on_slide)
        self.slider.pack(side="left", fill="x", expand=True, padx=6, pady=4)
        if self.live:
            ttk.Button(foot, text="follow live", command=self.follow).pack(side="right", padx=6)
        else:
            self.slider.configure(to=max(1, len(self.src.files) - 1))
            self.hist_pos = 0
        self.snap = None
        self.root.after(50, self.tick)
        root.protocol("WM_DELETE_WINDOW", self.close)

    # -- controls -----------------------------------------------------------

    def toggle_pause(self):
        self.src.paused = not self.src.paused
        self.pause_btn.configure(text="resume" if self.src.paused else "pause")

    def _speed(self):
        try:
            self.src.ticks_per_frame = max(1, int(self.speed.get()))
        except (tk.TclError, ValueError):
            pass

    def follow(self):
        self.hist_pos = None

    def on_slide(self, val):
        n = len(self.src.history) if self.live else len(self.src.files)
        if n == 0:
            return
        idx = int(round(float(val)))
        if self.live:
            self.slider.configure(to=max(1, n - 1))
            if idx >= n - 1:
                self.hist_pos = None
                return
        self.hist_pos = idx

    def save(self):
        if self.snap is None:
            return
        path = filedialog.asksaveasfilename(defaultextension=".npz",
                                            initialfile=f"dsna_t{self.snap['t']}.npz",
                                            filetypes=[("snapshot", "*.npz")])
        if path:
            save_snapshot_dict(self.snap, path)

    def open_file(self):
        path = filedialog.askopenfilename(filetypes=[("snapshot", "*.npz")])
        if path:
            if self.live:
                self.src.paused = True
                self.pause_btn.configure(text="resume")
            self.hist_pos = -1
            self.snap = load_snapshot(path)
            self.render(self.snap)

    def close(self):
        if self.live:
            self.src.stop()
        self.root.destroy()

    # -- frame loop ---------------------------------------------------------

    def current(self):
        if self.hist_pos == -1:
            return self.snap
        if self.live:
            self.src.max_edges = max(0, int(self.edge_cap.get() or 0))
            if self.hist_pos is None or not self.src.history:
                return self.src.latest
            return self.src.history[min(self.hist_pos, len(self.src.history) - 1)]
        return self.src.get(self.hist_pos)

    def tick(self):
        try:
            snap = self.current()
            if snap is not None and (snap is not self.snap or not self.live):
                self.snap = snap
                self.render(snap)
            if self.live:
                n = len(self.src.history)
                self.hist_lbl.configure(text="live" if self.hist_pos is None
                                        else f"history {self.hist_pos + 1}/{n}")
            else:
                self.hist_lbl.configure(text=f"file {self.hist_pos + 1}/{len(self.src.files)}")
        except tk.TclError:
            return
        self.root.after(120, self.tick)

    # -- drawing ------------------------------------------------------------

    def _xy(self, pos):
        w = max(50, self.canvas.winfo_width())
        h = max(50, self.canvas.winfo_height())
        m = 24
        return (m + pos[:, 0] * (w - 2 * m), m + pos[:, 1] * (h - 2 * m))

    def _communities(self, snap):
        if self.labels is None or abs(snap["t"] - self.labels_t) >= 2000 \
                or len(self.labels) != snap["n"]:
            self.labels, _ = M.communities_from_edges(
                snap["n"], snap["syn_pre"], snap["syn_post"], snap["syn_w"], iters=8)
            self.labels_t = snap["t"]
        return self.labels

    def render(self, snap):
        c = self.canvas
        c.delete("all")
        n, t = snap["n"], snap["t"]
        x, y = self._xy(np.asarray(snap["pos"], np.float64))
        self._x, self._y = x, y
        inh = np.asarray(snap["inhibitory"], bool)
        labels = self._communities(snap)
        n_lab = int(labels.max()) + 1 if labels.size else 1
        r = 3 if n > 1500 else 4 if n > 500 else 6
        self._r = r

        cap = max(0, int(self.edge_cap.get() or 0))
        if self.show["synapses"].get() and cap:
            pre, post = snap["syn_pre"][:cap], snap["syn_post"][:cap]
            w, born = snap["syn_w"][:cap], snap["syn_born"][:cap]
            sel = self.selected
            for p, q, ww, b in zip(pre.tolist(), post.tolist(), w.tolist(), born.tolist()):
                if sel is not None and sel not in (p, q):
                    continue
                recent = self.show["new"].get() and t - b < RECENT_TICKS and b > 0
                col = NEW if recent else (INH if inh[p] else EXC)
                c.create_line(x[p], y[p], x[q], y[q], fill=col, width=max(0.5, 2.5 * ww),
                              arrow="last", arrowshape=(6, 7, 2))
        if self.show["removed"].get() and len(snap["removed"]):
            for tr, p, q in np.asarray(snap["removed"]).reshape(-1, 3).tolist():
                if t - tr < RECENT_TICKS:
                    c.create_line(x[p], y[p], x[q], y[q], fill=GONE, dash=(3, 3), arrow="last",
                                  arrowshape=(5, 6, 2))
        if self.show["signals"].get() and len(snap["ev_pre"]):
            fr = np.clip(np.asarray(snap["ev_frac"], np.float64), 0, 1)
            ex = x[snap["ev_pre"]] + fr * (x[snap["ev_post"]] - x[snap["ev_pre"]])
            ey = y[snap["ev_pre"]] + fr * (y[snap["ev_post"]] - y[snap["ev_pre"]])
            for a, b in zip(ex.tolist(), ey.tolist()):
                c.create_oval(a - 2, b - 2, a + 2, b + 2, fill=SIG, outline="")

        v = np.clip(np.asarray(snap["v_rel"], np.float64), 0, 1)
        spiked = set(np.asarray(snap["spike_n"]).tolist())
        for i in range(n):
            col = _rgb(_hue(int(labels[i]), n_lab), 0.55, 0.25 + 0.75 * v[i])
            shape = c.create_rectangle if inh[i] else c.create_oval
            shape(x[i] - r, y[i] - r, x[i] + r, y[i] + r, fill=col,
                  outline="#ffffff" if i in spiked else "",
                  width=2 if i in spiked else 0)
        if self.selected is not None and self.selected < n:
            s = self.selected
            c.create_oval(x[s] - r - 4, y[s] - r - 4, x[s] + r + 4, y[s] + r + 4,
                          outline=SIG, width=2)
            self.show_info(s, snap)

        st = snap.get("stats", {})
        rate = np.asarray(snap["rate"], np.float64)
        self.stats_lbl.configure(text=(
            f"t = {t:,} ticks\nneurons {n:,}   synapses {snap['n_synapses_total']:,}\n"
            f"drawn edges {min(cap, len(snap['syn_pre'])):,}   signals {len(snap['ev_pre'])}\n"
            f"mean rate {rate.mean():.4f}/tick   spiking now {len(spiked)}\n"
            f"communities {n_lab}\n"
            f"formed {st.get('formed', 0):,}   pruned {st.get('pruned', 0):,}\n"
            f"spikes {st.get('spikes', 0):,}   saturation {st.get('saturation_events', 0)}"))

    def on_click(self, ev):
        if self.snap is None:
            return
        d = (self._x - ev.x) ** 2 + (self._y - ev.y) ** 2
        i = int(np.argmin(d))
        self.selected = None if (d[i] > (self._r + 6) ** 2 or i == self.selected) else i
        self.render(self.snap)
        if self.selected is None:
            self.info.delete("1.0", "end")

    def show_info(self, i, snap):
        lines = []
        if self.live and self.hist_pos is None:
            nv = self.src.inspect(i)
            lines += [f"neuron {nv.id}  ({'inhibitory' if nv.inhibitory else 'excitatory'})",
                      f"v {nv.v:+.3f} / theta {nv.threshold:.3f}",
                      f"rate {nv.rate:.4f}/tick  spikes {nv.spike_count}",
                      f"last spike t={nv.last_spike}  refractory {nv.refractory}",
                      f"tau_m {nv.tau_m:.1f}  resource {nv.resource:.2f}",
                      f"pos {tuple(round(p, 3) for p in nv.position)}", "",
                      f"OUT ({len(nv.outgoing)})   post    w     delay"]
            lines += [f"   -> {q:>6}  {w:6.3f}  {d:>3}" for q, w, d, _ in nv.outgoing]
            lines += ["", f"IN ({len(nv.incoming)})    pre     w     delay"]
            lines += [f"   <- {p:>6}  {w:6.3f}  {d:>3}" for p, w, d, _ in nv.incoming]
        else:
            pre, post, w = snap["syn_pre"], snap["syn_post"], snap["syn_w"]
            dl = snap["syn_delay"]
            lines += [f"neuron {i}  ({'inhibitory' if snap['inhibitory'][i] else 'excitatory'})",
                      f"v/theta {float(snap['v_rel'][i]):+.3f}  theta {float(snap['theta'][i]):.3f}",
                      f"rate {float(snap['rate'][i]):.4f}/tick",
                      "(snapshot: only the strongest drawn edges are stored)", "", "OUT"]
            lines += [f"   -> {int(q):>6}  {float(ww):6.3f}  {int(d):>3}"
                      for p, q, ww, d in zip(pre, post, w, dl) if p == i]
            lines += ["", "IN"]
            lines += [f"   <- {int(p):>6}  {float(ww):6.3f}  {int(d):>3}"
                      for p, q, ww, d in zip(pre, post, w, dl) if q == i]
        self.info.delete("1.0", "end")
        self.info.insert("1.0", "\n".join(lines))


def launch(dsna_cfg=None, snapshots=None, seed=0):
    root = tk.Tk()
    src = FileSource(snapshots) if snapshots else LiveSource(dsna_cfg, seed=seed)
    Viewer(root, src)
    root.mainloop()
