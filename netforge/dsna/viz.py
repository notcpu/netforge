"""
DSNA network viewer (tkinter). Separate from the simulation: it only ever
reads `Network.snapshot()` dicts. There are three sources:

    python netforge.py dsna viz                          live demo network
    python netforge.py dsna viz --watch run_live.npz     follow a training run
    python netforge.py dsna viz --snapshots dir/         browse saved snapshots

Training writes `<checkpoint>_live.npz` when `dsna.log.live_view` is on (the
GUI's "live view while training" tick). --watch polls that one file and
redraws when it changes, so the viewer runs in its own process and training
never waits on it.

What is drawn:
  neurons     one circle per neuron at its spatial position; fill = community
              colour, brightness = membrane potential / threshold; squares
              are inhibitory neurons
  spikes      white ring on neurons that fired in the last few ticks
  synapses    directed arrows; width = weight; blue = excitatory, red =
              inhibitory, green = recently formed; thin grey = recently
              removed
  signals     yellow dots travelling along synapses (in-flight events)
  inspect     click a neuron: its state and its synapses

Rendering: each frame is drawn into one Pillow image and shown as a single
canvas item. The first version made thousands of canvas items per frame, and
Tk repainting them was the lag (~150 ms/frame at 1,000 neurons). The viewer
also redraws only when a new snapshot arrives, and community detection runs
at most every few seconds.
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
from PIL import Image, ImageDraw, ImageTk

from . import metrics as M

BG, PANEL, TEXT, MUTED = "#0f1115", "#171a21", "#e6e6e6", "#8a8f98"
EXC, INH, NEW, GONE, SIG = "#4f8cff", "#ff5b5b", "#3ddc84", "#666b73", "#ffd84d"
RECENT_TICKS = 1000
LEVELS = 8                       # brightness buckets: fewer = fewer recolours
COMMUNITY_EVERY_S = 4.0
MAX_SIGNALS = 300


def _rgb(h, s, v):
    r, g, b = colorsys.hsv_to_rgb(h, s, v)
    return f"#{int(r * 255):02x}{int(g * 255):02x}{int(b * 255):02x}"


_PALETTE = {}


def _colour(label, level):
    key = (label % 24, level)
    c = _PALETTE.get(key)
    if c is None:
        c = _PALETTE[key] = _rgb((key[0] * 0.61803398875) % 1.0, 0.55,
                                 0.25 + 0.75 * level / (LEVELS - 1))
    return c


def load_snapshot(path):
    with np.load(path, allow_pickle=False) as z:
        d = {k: z[k] for k in z.files}
    d["stats"] = json.loads(str(d.get("stats", "{}")))
    for k in ("t", "n", "n_synapses_total", "step"):
        if k in d:
            d[k] = int(d[k])
    if "done" in d:
        d["done"] = bool(d["done"])
    return d


def save_snapshot_dict(snap, path):
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    s = dict(snap)
    stats = s.pop("stats", {})
    np.savez_compressed(path, stats=json.dumps(stats), **s)


# ---------------------------------------------------------------------------
# Sources
# ---------------------------------------------------------------------------

class LiveSource:
    """A demo Network stepping in a daemon thread under a random driving
    input. Keeps the latest snapshot and a bounded history."""

    mode = "live"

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
        self.max_edges = 800
        self._step_once = False
        self._x = rng.normal(size=n_inputs)
        self._stop = False
        self.thread = threading.Thread(target=self._loop, daemon=True, name="dsna-viz-sim")
        self.thread.start()

    def _loop(self):
        k = 0
        while not self._stop:
            if self.paused and not self._step_once:
                time.sleep(0.05)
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
            time.sleep(0.04)        # leave the GIL to the UI thread

    def poll(self):
        return self.latest

    def step(self):
        self._step_once = True

    def inspect(self, i):
        with self.lock:
            return self.net.neuron(i)

    def stop(self):
        self._stop = True


class WatchSource:
    """Follows the single live snapshot file a training run rewrites."""

    mode = "watch"

    def __init__(self, path):
        self.path = path
        self.mtime = None
        self.latest = None
        self.history = deque(maxlen=200)

    def poll(self):
        try:
            m = os.stat(self.path).st_mtime_ns
        except OSError:
            return self.latest
        if m != self.mtime:
            try:
                snap = load_snapshot(self.path)
            except (OSError, ValueError, KeyError, EOFError):
                return self.latest      # mid-replace; try again next poll
            self.mtime = m
            self.latest = snap
            self.history.append(snap)
        return self.latest

    def stop(self):
        pass


class FileSource:
    mode = "files"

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

    def stop(self):
        pass


# ---------------------------------------------------------------------------
# Viewer
# ---------------------------------------------------------------------------

class Viewer:
    def __init__(self, root, source):
        self.root, self.src = root, source
        self.mode = source.mode
        root.title({"live": "DSNA network view - demo network",
                    "watch": "DSNA network view - watching training",
                    "files": "DSNA network view - snapshots"}[self.mode])
        root.configure(bg=BG)
        root.geometry("1280x820")
        self.selected = None
        self.hist_pos = None if self.mode != "files" else 0   # None = follow newest
        self.pinned = None            # a snapshot opened from disk
        self.labels, self.labels_at, self.labels_n = None, 0.0, -1
        self.snap = None
        self._img_item = None
        self.show = {k: tk.BooleanVar(value=True)
                     for k in ("synapses", "signals", "removed", "new")}
        for v in self.show.values():
            v.trace_add("write", lambda *_: self.redraw(full=False))

        bar = tk.Frame(root, bg=PANEL)
        bar.pack(side="top", fill="x")
        if self.mode == "live":
            self.pause_btn = ttk.Button(bar, text="pause", command=self.toggle_pause)
            self.pause_btn.pack(side="left", padx=4, pady=4)
            ttk.Button(bar, text="step", command=self.src.step).pack(side="left", padx=2)
            tk.Label(bar, text="ticks/frame", bg=PANEL, fg=MUTED).pack(side="left", padx=(10, 2))
            self.speed = tk.IntVar(value=5)
            tk.Spinbox(bar, from_=1, to=200, width=4, textvariable=self.speed,
                       command=self._speed).pack(side="left")
        tk.Label(bar, text="max edges", bg=PANEL, fg=MUTED).pack(side="left", padx=(10, 2))
        self.edge_cap = tk.IntVar(value=800)
        tk.Spinbox(bar, from_=0, to=20000, increment=200, width=6, textvariable=self.edge_cap,
                   command=lambda: self.redraw(full=False)).pack(side="left")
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
        self.canvas.bind("<Configure>", lambda e: self.redraw(full=True))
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
        self.hist_lbl = tk.Label(foot, text="", bg=PANEL, fg=MUTED, width=22)
        self.hist_lbl.pack(side="left", padx=6)
        self.slider = ttk.Scale(foot, from_=0, to=1, orient="horizontal", command=self.on_slide)
        self.slider.pack(side="left", fill="x", expand=True, padx=6, pady=4)
        if self.mode == "files":
            self.slider.configure(to=max(1, len(self.src.files) - 1))
        else:
            ttk.Button(foot, text="follow newest", command=self.follow).pack(side="right", padx=6)
        root.protocol("WM_DELETE_WINDOW", self.close)
        self.root.after(50, self.tick)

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
        self.pinned = None

    def on_slide(self, val):
        idx = int(round(float(val)))
        if self.mode == "files":
            self.hist_pos = idx
            return
        n = len(self.src.history)
        if n == 0:
            return
        self.slider.configure(to=max(1, n - 1))
        self.hist_pos = None if idx >= n - 1 else idx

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
            if self.mode == "live":
                self.src.paused = True
                self.pause_btn.configure(text="resume")
            self.pinned = load_snapshot(path)

    def close(self):
        self.src.stop()
        self.root.destroy()

    # -- frame loop ---------------------------------------------------------

    def current(self):
        if self.pinned is not None:
            return self.pinned
        if self.mode == "files":
            return self.src.get(self.hist_pos or 0)
        latest = self.src.poll()
        if self.mode == "live":
            try:
                self.src.max_edges = max(0, int(self.edge_cap.get() or 0))
            except (tk.TclError, ValueError):
                pass
        if self.hist_pos is None or not self.src.history:
            return latest
        return self.src.history[min(self.hist_pos, len(self.src.history) - 1)]

    def tick(self):
        try:
            snap = self.current()
            if snap is not None and snap is not self.snap:
                self.snap = snap
                self.redraw(full=False)
            self._footer()
        except tk.TclError:
            return
        self.root.after(100, self.tick)

    def _footer(self):
        if self.pinned is not None:
            txt = "opened file"
        elif self.mode == "files":
            txt = f"file {(self.hist_pos or 0) + 1}/{len(self.src.files)}"
        elif self.snap is None:
            txt = "waiting for training..." if self.mode == "watch" else "starting..."
        elif self.hist_pos is None:
            txt = "newest" + (" (training done)" if self.snap.get("done") else "")
        else:
            txt = f"history {self.hist_pos + 1}/{len(self.src.history)}"
        self.hist_lbl.configure(text=txt)

    # -- drawing ------------------------------------------------------------

    def _xy(self, pos):
        w = max(50, self.canvas.winfo_width())
        h = max(50, self.canvas.winfo_height())
        m = 24
        return m + pos[:, 0] * (w - 2 * m), m + pos[:, 1] * (h - 2 * m)

    def _communities(self, snap):
        now = time.monotonic()
        if self.labels is None or self.labels_n != snap["n"] or \
                now - self.labels_at >= COMMUNITY_EVERY_S:
            self.labels, _ = M.communities_from_edges(
                snap["n"], snap["syn_pre"], snap["syn_post"], snap["syn_w"], iters=6)
            self.labels_at, self.labels_n = now, snap["n"]
        return self.labels

    def redraw(self, full=False):
        """Draw the frame into one Pillow image and show it as a single canvas
        item. Tk repaints thousands of separate canvas items far more slowly
        (~130 ms/frame at 1,000 neurons + 800 synapses) than Pillow draws
        them into a bitmap."""
        snap = self.snap
        if snap is None:
            return
        c = self.canvas
        W, H = max(50, c.winfo_width()), max(50, c.winfo_height())
        n, t = snap["n"], snap["t"]
        x, y = self._xy(np.asarray(snap["pos"], np.float64))
        self._x, self._y = x, y
        self._r = r = 3 if n > 1500 else 4 if n > 500 else 6
        inh = np.asarray(snap["inhibitory"], bool)
        labels = self._communities(snap)
        try:
            cap = max(0, int(self.edge_cap.get() or 0))
        except (tk.TclError, ValueError):
            cap = 0

        img = Image.new("RGB", (W, H), BG)
        d = ImageDraw.Draw(img)

        # synapses with arrowheads at the target's rim
        if self.show["synapses"].get() and cap:
            pre = np.asarray(snap["syn_pre"][:cap])
            post = np.asarray(snap["syn_post"][:cap])
            width = np.clip(np.round(2.5 * np.asarray(snap["syn_w"][:cap])), 1, 3).astype(int)
            born = np.asarray(snap["syn_born"][:cap])
            recent = ((t - born < RECENT_TICKS) & (born > 0)) if self.show["new"].get() \
                else np.zeros(len(pre), bool)
            kind = np.where(recent, 2, np.where(inh[pre], 1, 0))
            if self.selected is not None:
                keep = (pre == self.selected) | (post == self.selected)
                pre, post, width, kind = pre[keep], post[keep], width[keep], kind[keep]
            # draw new (green) last so they stay visible
            order = np.argsort(kind == 2, kind="stable")
            pre, post, width, kind = pre[order], post[order], width[order], kind[order]
            x0, y0, x1, y1 = x[pre], y[pre], x[post], y[post]
            dx, dy = x1 - x0, y1 - y0
            L = np.maximum(np.hypot(dx, dy), 1e-6)
            ux, uy = dx / L, dy / L
            tipx, tipy = x1 - ux * (r + 1), y1 - uy * (r + 1)
            bx, by = tipx - ux * 7, tipy - uy * 7
            px, py = -uy * 3, ux * 3
            cols = (EXC, INH, NEW)
            seg = np.column_stack([x0, y0, tipx, tipy]).tolist()
            tri = np.column_stack([tipx, tipy, bx + px, by + py, bx - px, by - py]).tolist()
            for sg, tr, w_, k in zip(seg, tri, width.tolist(), kind.tolist()):
                col = cols[k]
                d.line(sg, fill=col, width=w_)
                d.polygon(tr, fill=col)

        rem = np.asarray(snap["removed"]).reshape(-1, 3)
        if self.show["removed"].get():
            for _, p, q in rem[t - rem[:, 0] < RECENT_TICKS].tolist():
                d.line((x[p], y[p], x[q], y[q]), fill=GONE, width=1)

        if self.show["signals"].get() and len(snap["ev_pre"]):
            ep = np.asarray(snap["ev_pre"])[:MAX_SIGNALS]
            eq = np.asarray(snap["ev_post"])[:MAX_SIGNALS]
            fr = np.clip(np.asarray(snap["ev_frac"], np.float64)[:MAX_SIGNALS], 0, 1)
            ex, ey = x[ep] + fr * (x[eq] - x[ep]), y[ep] + fr * (y[eq] - y[ep])
            for a, b in zip(ex.tolist(), ey.tolist()):
                d.ellipse((a - 2, b - 2, a + 2, b + 2), fill=SIG)

        lvl = np.round(np.clip(np.asarray(snap["v_rel"], np.float64), 0, 1)
                       * (LEVELS - 1)).astype(int).tolist()
        spiked = np.zeros(n, bool)
        sn = np.asarray(snap["spike_n"], np.int64)
        spiked[sn[sn < n]] = True
        for i, (xi, yi, li, vi, hi, sp) in enumerate(zip(
                x.tolist(), y.tolist(), labels.tolist(), lvl, inh.tolist(), spiked.tolist())):
            box = (xi - r, yi - r, xi + r, yi + r)
            (d.rectangle if hi else d.ellipse)(box, fill=_colour(li, vi),
                                               outline="#ffffff" if sp else None,
                                               width=2 if sp else 0)
        if self.selected is not None and self.selected < n:
            s_ = self.selected
            d.ellipse((x[s_] - r - 4, y[s_] - r - 4, x[s_] + r + 4, y[s_] + r + 4),
                      outline=SIG, width=2)
            self.show_info(s_, snap)

        self._photo = ImageTk.PhotoImage(img)
        if getattr(self, "_img_item", None) is None or full:
            c.delete("all")
            self._img_item = c.create_image(0, 0, anchor="nw", image=self._photo)
        else:
            c.itemconfigure(self._img_item, image=self._photo)

        st = snap.get("stats", {})
        rate = np.asarray(snap["rate"], np.float64)
        step = f"training step {snap['step']:,}\n" if "step" in snap else ""
        self.stats_lbl.configure(text=(
            f"{step}t = {t:,} ticks\nneurons {n:,}   synapses {snap['n_synapses_total']:,}\n"
            f"drawn edges {min(cap, len(snap['syn_pre'])):,}   signals {len(snap['ev_pre'])}\n"
            f"mean rate {rate.mean():.4f}/tick   spiking now {int(spiked.sum())}\n"
            f"communities {int(labels.max()) + 1 if labels.size else 0}\n"
            f"formed {st.get('formed', 0):,}   pruned {st.get('pruned', 0):,}\n"
            f"spikes {st.get('spikes', 0):,}   saturation {st.get('saturation_events', 0)}"))

    def on_click(self, ev):
        if self.snap is None or not hasattr(self, "_x"):
            return
        d = (self._x - ev.x) ** 2 + (self._y - ev.y) ** 2
        i = int(np.argmin(d))
        self.selected = None if (d[i] > (self._r + 6) ** 2 or i == self.selected) else i
        self.redraw()
        if self.selected is None:
            self.info.delete("1.0", "end")

    def show_info(self, i, snap):
        lines = []
        if self.mode == "live" and self.hist_pos is None and self.pinned is None:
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
                      "(snapshot: only the strongest synapses are stored)", "", "OUT"]
            lines += [f"   -> {int(q):>6}  {float(ww):6.3f}  {int(d):>3}"
                      for p, q, ww, d in zip(pre, post, w, dl) if p == i]
            lines += ["", "IN"]
            lines += [f"   <- {int(p):>6}  {float(ww):6.3f}  {int(d):>3}"
                      for p, q, ww, d in zip(pre, post, w, dl) if q == i]
        self.info.delete("1.0", "end")
        self.info.insert("1.0", "\n".join(lines))


def launch(dsna_cfg=None, snapshots=None, seed=0, watch=None):
    root = tk.Tk()
    if watch:
        src = WatchSource(watch)
    elif snapshots:
        src = FileSource(snapshots)
    else:
        src = LiveSource(dsna_cfg, seed=seed)
    Viewer(root, src)
    root.mainloop()
