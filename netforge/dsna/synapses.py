"""
Sparse directed synapse store.

A growable pool of synapse slots (struct-of-arrays) plus, per neuron, a dict
of outgoing {post: sid} and incoming {pre: sid}. The dicts are the source of
truth for topology: O(1) duplicate checks, add, and remove. A CSR view (all
outgoing sids grouped by presynaptic neuron, and the same for incoming) is
rebuilt lazily when the topology version changes. Signal propagation and STDP
read the CSR view, so they never iterate Python dicts.

There is no N x N matrix anywhere: memory is O(N + E).

Every slot has a `gen` counter that is bumped on removal. In-flight events
carry (sid, gen), so a signal on a deleted (or deleted-and-reused) slot is
recognised as stale and dropped instead of reaching the wrong neuron.
"""

import numpy as np

# reasons add() can refuse, used for stats and tests
OK, DUPLICATE, SELF, OUT_FULL, IN_FULL, BAD_INDEX = (
    "ok", "duplicate", "self", "out_full", "in_full", "bad_index")


class SynapseStore:
    FIELDS = ("pre", "post", "w", "delay", "alive", "gen", "born",
              "x_trace", "x_t", "elig")

    def __init__(self, n_neurons, capacity=1024, allow_self=False,
                 max_out=64, max_in=64, w_min=0.0, w_max=1.0, max_delay=16):
        self.n = int(n_neurons)
        self.allow_self = bool(allow_self)
        self.max_out = int(max_out)
        self.max_in = int(max_in)
        self.w_min = float(w_min)
        self.w_max = float(w_max)
        self.max_delay = int(max_delay)
        self._alloc(max(16, int(capacity)))
        self.out_map = [dict() for _ in range(self.n)]
        self.in_map = [dict() for _ in range(self.n)]
        self.free = []
        self.top = 0                  # slots [0, top) have ever been used
        self.n_alive = 0
        self.version = 0              # bumped on every topology change
        self._csr_out = None
        self._csr_in = None

    # -- storage ------------------------------------------------------------

    def _alloc(self, cap):
        self.cap = cap
        self.pre = np.zeros(cap, np.int32)
        self.post = np.zeros(cap, np.int32)
        self.w = np.zeros(cap, np.float64)
        self.delay = np.ones(cap, np.int16)
        self.alive = np.zeros(cap, bool)
        self.gen = np.zeros(cap, np.int32)
        self.born = np.zeros(cap, np.int64)
        self.x_trace = np.zeros(cap, np.float64)   # presynaptic STDP trace (at arrival)
        self.x_t = np.zeros(cap, np.int64)
        self.elig = np.zeros(cap, np.float64)      # eligibility (reward-gated STDP)

    def _grow(self):
        new = self.cap * 2
        for f in self.FIELDS:
            old = getattr(self, f)
            arr = np.zeros(new, old.dtype)
            if f == "delay":
                arr[:] = 1
            arr[:self.cap] = old
            setattr(self, f, arr)
        self.cap = new

    def nbytes(self):
        arrays = sum(getattr(self, f).nbytes for f in self.FIELDS)
        # dict overhead is real and dominates at small E; estimate it
        dicts = 2 * self.n_alive * 100 + 2 * self.n * 64
        return int(arrays + dicts)

    # -- topology -----------------------------------------------------------

    def check(self, pre, post):
        """Why add(pre, post) would fail, or OK."""
        if not (0 <= pre < self.n and 0 <= post < self.n):
            return BAD_INDEX
        if pre == post and not self.allow_self:
            return SELF
        if post in self.out_map[pre]:
            return DUPLICATE
        if len(self.out_map[pre]) >= self.max_out:
            return OUT_FULL
        if len(self.in_map[post]) >= self.max_in:
            return IN_FULL
        return OK

    def add(self, pre, post, w, delay=1, t=0):
        """Create pre -> post. Returns (sid, OK) or (-1, reason)."""
        pre, post = int(pre), int(post)
        why = self.check(pre, post)
        if why != OK:
            return -1, why
        if self.free:
            sid = self.free.pop()
        else:
            if self.top >= self.cap:
                self._grow()
            sid = self.top
            self.top += 1
        self.pre[sid] = pre
        self.post[sid] = post
        self.w[sid] = min(self.w_max, max(self.w_min, float(w)))
        self.delay[sid] = min(self.max_delay, max(1, int(delay)))
        self.alive[sid] = True
        self.born[sid] = t
        self.x_trace[sid] = 0.0
        self.x_t[sid] = t
        self.elig[sid] = 0.0
        self.out_map[pre][post] = sid
        self.in_map[post][pre] = sid
        self.n_alive += 1
        self.version += 1
        return sid, OK

    def add_many(self, pre, post, w, delay, t=0):
        """Vectorised bulk add with the same rules as add(): bad indices,
        self-connections, duplicates (within the batch and against existing
        synapses) and degree caps are refused. Earlier entries win. Returns
        the number created."""
        pre = np.asarray(pre, np.int64)
        post = np.asarray(post, np.int64)
        w = np.broadcast_to(np.asarray(w, np.float64), pre.shape)
        delay = np.broadcast_to(np.asarray(delay, np.int64), pre.shape)
        ok = (pre >= 0) & (pre < self.n) & (post >= 0) & (post < self.n)
        if not self.allow_self:
            ok &= pre != post
        idx = np.flatnonzero(ok)
        key = pre[idx] * self.n + post[idx]
        _, first = np.unique(key, return_index=True)
        idx = np.sort(idx[first])
        if self.n_alive:
            idx = idx[[int(q) not in self.out_map[int(p)]
                       for p, q in zip(pre[idx], post[idx])]]

        def cap(owner, existing, limit, idx):
            # rank of each entry within its owner group, in batch order
            o = owner[idx]
            order = np.argsort(o, kind="stable")
            so = o[order]
            starts = np.flatnonzero(np.r_[True, so[1:] != so[:-1]])
            rank = np.arange(so.size) - np.repeat(starts, np.diff(np.r_[starts, so.size]))
            keep = np.zeros(idx.size, bool)
            keep[order] = rank + existing[so] < limit
            return idx[keep]
        idx = cap(pre, self.out_degree(), self.max_out, idx)
        idx = cap(post, self.in_degree(), self.max_in, idx)
        k = idx.size
        if k == 0:
            return 0
        reuse = min(k, len(self.free))
        slots = [self.free.pop() for _ in range(reuse)]
        while self.top + (k - reuse) > self.cap:
            self._grow()
        sids = np.concatenate([np.array(slots, np.int64),
                               np.arange(self.top, self.top + k - reuse)])
        self.top += k - reuse
        p, q = pre[idx], post[idx]
        self.pre[sids] = p
        self.post[sids] = q
        self.w[sids] = np.clip(w[idx], self.w_min, self.w_max)
        self.delay[sids] = np.clip(delay[idx], 1, self.max_delay)
        self.alive[sids] = True
        self.born[sids] = t
        self.x_trace[sids] = 0.0
        self.x_t[sids] = t
        self.elig[sids] = 0.0
        for s, a, b in zip(sids.tolist(), p.tolist(), q.tolist()):
            self.out_map[a][b] = s
            self.in_map[b][a] = s
        self.n_alive += k
        self.version += 1
        return k

    def remove(self, sid):
        """Delete one synapse by id. Returns True if it existed."""
        sid = int(sid)
        if not (0 <= sid < self.top) or not self.alive[sid]:
            return False
        pre, post = int(self.pre[sid]), int(self.post[sid])
        del self.out_map[pre][post]
        del self.in_map[post][pre]
        self.alive[sid] = False
        self.gen[sid] += 1
        self.w[sid] = 0.0
        self.free.append(sid)
        self.n_alive -= 1
        self.version += 1
        return True

    def remove_pair(self, pre, post):
        sid = self.find(pre, post)
        return self.remove(sid) if sid >= 0 else False

    def find(self, pre, post):
        return self.out_map[int(pre)].get(int(post), -1)

    def outgoing(self, n):
        return np.fromiter(self.out_map[int(n)].values(), np.int64)

    def incoming(self, n):
        return np.fromiter(self.in_map[int(n)].values(), np.int64)

    def out_degree(self):
        return np.fromiter((len(d) for d in self.out_map), np.int64, self.n)

    def in_degree(self):
        return np.fromiter((len(d) for d in self.in_map), np.int64, self.n)

    def alive_ids(self):
        return np.flatnonzero(self.alive[:self.top])

    # -- CSR views ----------------------------------------------------------

    def _build_csr(self, key):
        ids = self.alive_ids()
        owner = (self.pre if key == "out" else self.post)[ids]
        order = np.argsort(owner, kind="stable")
        ids = ids[order]
        counts = np.bincount(owner, minlength=self.n)
        ptr = np.zeros(self.n + 1, np.int64)
        np.cumsum(counts, out=ptr[1:])
        return (self.version, ptr, ids)

    def csr_out(self):
        """(ptr, sids): sids[ptr[i]:ptr[i+1]] are neuron i's outgoing synapses."""
        if self._csr_out is None or self._csr_out[0] != self.version:
            self._csr_out = self._build_csr("out")
        return self._csr_out[1], self._csr_out[2]

    def csr_in(self):
        if self._csr_in is None or self._csr_in[0] != self.version:
            self._csr_in = self._build_csr("in")
        return self._csr_in[1], self._csr_in[2]

    @staticmethod
    def gather(ptr, sids, nodes):
        """Concatenate the CSR rows of `nodes` without a Python loop."""
        if len(nodes) == 0:
            return sids[:0]
        starts, ends = ptr[nodes], ptr[nodes + 1]
        lens = ends - starts
        total = int(lens.sum())
        if total == 0:
            return sids[:0]
        # index = start_of_row + offset_within_row
        row_off = np.repeat(starts - np.concatenate(([0], np.cumsum(lens)[:-1])), lens)
        return sids[np.arange(total) + row_off]

    # -- integrity ----------------------------------------------------------

    def validate(self):
        """Exhaustive consistency check. Returns a list of problems (tests)."""
        probs = []
        ids = self.alive_ids()
        if len(ids) != self.n_alive:
            probs.append(f"n_alive {self.n_alive} != {len(ids)} alive slots")
        seen = set()
        for sid in ids:
            p, q = int(self.pre[sid]), int(self.post[sid])
            if (p, q) in seen:
                probs.append(f"duplicate {p}->{q}")
            seen.add((p, q))
            if self.out_map[p].get(q) != sid:
                probs.append(f"out_map[{p}][{q}] != {sid}")
            if self.in_map[q].get(p) != sid:
                probs.append(f"in_map[{q}][{p}] != {sid}")
            if p == q and not self.allow_self:
                probs.append(f"self connection {p}")
            if not self.w_min - 1e-12 <= self.w[sid] <= self.w_max + 1e-12:
                probs.append(f"weight {self.w[sid]} out of bounds on {sid}")
        n_map = sum(len(d) for d in self.out_map)
        if n_map != self.n_alive:
            probs.append(f"out_map holds {n_map} entries, expected {self.n_alive}")
        if sum(len(d) for d in self.in_map) != self.n_alive:
            probs.append("in_map size mismatch")
        if max((len(d) for d in self.out_map), default=0) > self.max_out:
            probs.append("max_out exceeded")
        if max((len(d) for d in self.in_map), default=0) > self.max_in:
            probs.append("max_in exceeded")
        for sid in self.free:
            if self.alive[sid]:
                probs.append(f"free slot {sid} is alive")
        return probs

    # -- persistence --------------------------------------------------------

    def state_dict(self):
        d = {f: getattr(self, f)[:self.top].copy() for f in self.FIELDS}
        d.update(n=self.n, top=self.top, free=np.array(self.free, np.int64),
                 allow_self=self.allow_self, max_out=self.max_out,
                 max_in=self.max_in, w_min=self.w_min, w_max=self.w_max,
                 max_delay=self.max_delay)
        return d

    @classmethod
    def from_state_dict(cls, d):
        top = int(d["top"])
        s = cls(int(d["n"]), capacity=max(16, top), allow_self=bool(d["allow_self"]),
                max_out=int(d["max_out"]), max_in=int(d["max_in"]),
                w_min=float(d["w_min"]), w_max=float(d["w_max"]),
                max_delay=int(d["max_delay"]))
        for f in cls.FIELDS:
            getattr(s, f)[:top] = d[f]
        s.top = top
        s.free = [int(x) for x in d["free"]]
        for sid in np.flatnonzero(s.alive[:top]):
            p, q = int(s.pre[sid]), int(s.post[sid])
            s.out_map[p][q] = int(sid)
            s.in_map[q][p] = int(sid)
        s.n_alive = int(s.alive[:top].sum())
        s.version = 1
        return s
