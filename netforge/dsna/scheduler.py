"""
Event scheduler: a timing wheel.

Delays are integer ticks in [1, max_delay], so a ring of max_delay + 1 slots
covers every pending event. Slot `t % size` holds everything due at tick t.
Scheduling is O(1) per batch (one array append) and delivery pops the whole
slot as one concatenated array, so a tick's deliveries are processed by a few
numpy calls instead of per-event Python.

Two kinds of events:
  synaptic  (sid, gen)            - resolved to target/weight at delivery
  external  (target, current)     - injected by encoders / tests

No recursion anywhere: a spike schedules events into future slots and returns.
Infinite loops are impossible by construction (each hop costs >= 1 tick), and
`max_events` caps the backlog: scheduling past it drops the excess and counts
it in `dropped`.
"""

import numpy as np

_EMPTY_I = np.zeros(0, np.int64)
_EMPTY_I32 = np.zeros(0, np.int32)
_EMPTY_F = np.zeros(0, np.float64)


class TimingWheel:
    def __init__(self, max_delay, max_events=2_000_000):
        self.size = int(max_delay) + 1
        self.max_events = int(max_events)
        self.syn = [[] for _ in range(self.size)]   # list of (sids, gens)
        self.ext = [[] for _ in range(self.size)]   # list of (targets, currents)
        self.counts = np.zeros(self.size, np.int64)
        self.pending = 0
        self.dropped = 0
        self.scheduled = 0

    def _room(self, k):
        if self.max_events <= 0:
            return k
        return max(0, min(k, self.max_events - self.pending))

    def schedule_synaptic(self, now, sids, gens, delays):
        """Queue events for synapses `sids`, each due at now + delay."""
        k = len(sids)
        if k == 0:
            return 0
        room = self._room(k)
        if room < k:
            self.dropped += k - room
            sids, gens, delays = sids[:room], gens[:room], delays[:room]
            if room == 0:
                return 0
        d = np.asarray(delays, np.int64)
        if np.any(d < 1) or np.any(d >= self.size):
            raise ValueError("delay outside [1, max_delay]")
        due = (now + d) % self.size
        if (due == due[0]).all():
            slot = int(due[0])
            self.syn[slot].append((sids, gens))
            self.counts[slot] += len(sids)
        else:
            order = np.argsort(due, kind="stable")
            due_s = due[order]
            cuts = np.flatnonzero(np.diff(due_s)) + 1
            for chunk in np.split(order, cuts):
                slot = int(due[chunk[0]])
                self.syn[slot].append((sids[chunk], gens[chunk]))
                self.counts[slot] += len(chunk)
        self.pending += len(sids)
        self.scheduled += len(sids)
        return len(sids)

    def schedule_external(self, at, targets, currents):
        """Queue external input for tick `at` (must be within the wheel)."""
        targets = np.asarray(targets, np.int64).ravel()
        currents = np.broadcast_to(np.asarray(currents, np.float64),
                                   targets.shape).copy()
        k = len(targets)
        if k == 0:
            return 0
        room = self._room(k)
        if room < k:
            self.dropped += k - room
            targets, currents = targets[:room], currents[:room]
            if room == 0:
                return 0
        slot = int(at) % self.size
        self.ext[slot].append((targets, currents))
        self.counts[slot] += len(targets)
        self.pending += len(targets)
        return len(targets)

    def pop(self, t):
        """Everything due at tick t: (sids, gens, ext_targets, ext_currents)."""
        slot = int(t) % self.size
        syn, ext = self.syn[slot], self.ext[slot]
        if syn:
            sids = np.concatenate([a for a, _ in syn]) if len(syn) > 1 else syn[0][0]
            gens = np.concatenate([b for _, b in syn]) if len(syn) > 1 else syn[0][1]
        else:
            sids, gens = _EMPTY_I, _EMPTY_I32
        if ext:
            et = np.concatenate([a for a, _ in ext])
            ec = np.concatenate([b for _, b in ext])
        else:
            et, ec = _EMPTY_I, _EMPTY_F
        self.syn[slot] = []
        self.ext[slot] = []
        self.pending -= int(self.counts[slot])
        self.counts[slot] = 0
        return sids, gens, et, ec

    def clear(self):
        for i in range(self.size):
            self.syn[i] = []
            self.ext[i] = []
        self.counts[:] = 0
        self.pending = 0

    def in_flight(self, now, limit=0):
        """(sids, due_tick) of pending synaptic events, for visualisation."""
        out_s, out_t = [], []
        n = 0
        for d in range(self.size):
            slot = (now + d) % self.size
            for sids, _ in self.syn[slot]:
                out_s.append(sids)
                out_t.append(np.full(len(sids), now + d, np.int64))
                n += len(sids)
            if limit and n >= limit:
                break
        if not out_s:
            return _EMPTY_I, _EMPTY_I
        s, t = np.concatenate(out_s), np.concatenate(out_t)
        return (s[:limit], t[:limit]) if limit else (s, t)

    def state_dict(self, now):
        """Pending events as flat arrays keyed by offset from `now`."""
        syn_s, syn_g, syn_o, ext_t, ext_c, ext_o = [], [], [], [], [], []
        for d in range(self.size):
            slot = (now + d) % self.size
            for s, g in self.syn[slot]:
                syn_s.append(s); syn_g.append(g)
                syn_o.append(np.full(len(s), d, np.int64))
            for a, c in self.ext[slot]:
                ext_t.append(a); ext_c.append(c)
                ext_o.append(np.full(len(a), d, np.int64))
        cat = (lambda xs, dt: np.concatenate(xs) if xs else np.zeros(0, dt))
        return {"size": self.size, "max_events": self.max_events,
                "dropped": self.dropped, "scheduled": self.scheduled,
                "syn_sids": cat(syn_s, np.int64), "syn_gens": cat(syn_g, np.int32),
                "syn_off": cat(syn_o, np.int64), "ext_targets": cat(ext_t, np.int64),
                "ext_currents": cat(ext_c, np.float64), "ext_off": cat(ext_o, np.int64)}

    def load_state_dict(self, d, now):
        self.__init__(int(d["size"]) - 1, int(d["max_events"]))
        self.dropped = int(d["dropped"])
        self.scheduled = int(d["scheduled"])
        for off in np.unique(d["syn_off"]):
            m = d["syn_off"] == off
            slot = (now + int(off)) % self.size
            self.syn[slot].append((d["syn_sids"][m].copy(), d["syn_gens"][m].copy()))
            self.counts[slot] += int(m.sum())
        for off in np.unique(d["ext_off"]):
            m = d["ext_off"] == off
            slot = (now + int(off)) % self.size
            self.ext[slot].append((d["ext_targets"][m].copy(), d["ext_currents"][m].copy()))
            self.counts[slot] += int(m.sum())
        self.pending = int(self.counts.sum())
