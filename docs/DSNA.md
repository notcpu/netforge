# DSNA - Dynamic Self-Organizing Neural Architecture

An experimental, event-driven spiking network with arbitrary directed
connectivity and structural plasticity, living inside netforge as a third model
family (`model.family = "dsna"`).

> This is a computational-neuroscience-inspired experiment. Nothing here is,
> or claims to be, conscious or aware. It is a sparse recurrent dynamical
> system with local learning rules.

---

## 1. Framework inspection (Phase 1)

What netforge already has, and what DSNA does with it:

| netforge component | fixed-topology assumption | DSNA use |
|---|---|---|
| `model.py` (`TinyGPT`, `MLPNet`) | `nn.Module`, dense tensors, `forward(x, targets)` | **not reused**: a spiking graph is not a stack of tensors |
| `training.py` `train_run` | optimizer, grad clip, AMP, LR schedule | dispatches to `dsna.trainer.train_dsna` when family is `dsna`; same error handling, same summary dict |
| `config.py` `run_cfg` + `validate_run_cfg` | `MODEL_FAMILIES = (mlp, gpt)` | `dsna` added; new `run["dsna"]` section; validation still returns strings |
| `dataset.prepare` | none for tabular/synthetic | **reused unchanged**: synthetic + CSV tasks with 10% holdout |
| `dataset.get_tab_batch` | none | reused for sampling |
| `state.SharedState` | none | reused; DSNA also publishes `dsna_stats` through `publish(**kw)` |
| `logging_utils` (shutdown flag) | none | reused: stop button and Ctrl+C work the same |
| `checkpoint._atomic_save` / sidecar | payload holds a `state_dict` | reused for atomic writes; DSNA payload holds numpy arrays (`format: "dsna-1"`) |
| `arch.estimate_params`, `memory.estimate` | fall through to GPT for unknown families | taught about `dsna` (synapse count, array bytes) |
| `gui.py` | family combobox `gpt/mlp` | `dsna` added with its own frame + "network view" button |

Nothing in the existing GPT/MLP paths changes behaviour.

## 2. Layout

```
netforge/dsna/
  config.py       default_dsna_cfg + validate (returns strings)
  neurons.py      NeuronState (struct-of-arrays) + LIFModel; models are pluggable
  synapses.py     SynapseStore: sparse directed pool, O(1) dup check, CSR cache
  scheduler.py    timing-wheel event queue with delays and overload guard
  learning.py     STDP (direct or reward-gated), Oja-Hebbian, decay, homeostasis
  structural.py   formation, pruning, resource cost, constraints
  network.py      the engine: Network.step() ties the pieces together
  encoding.py     input encoders + readout decoder (outside the network)
  metrics.py      rates, density, clustering, communities, synchrony...
  trainer.py      integration with run_cfg / dataset / SharedState / checkpoints
  checkpoint.py   save/load via netforge's atomic writer
  experiments.py  the six Phase-10 experiments
  bench.py        throughput / latency / memory benchmarks
  viz.py          tkinter live viewer + snapshot browser (reads snapshots only)
tests/test_dsna_*.py   unittest; `python -m unittest discover tests`
```

One subpackage instead of more flat modules: the README describes a flat
layout, but fourteen `dsna_*.py` files at the top level would bury the existing
modules. The package is self-contained, and only five existing files import it.

## 3. Key design decisions and tradeoffs

**Time.** A discrete clock with `dt` per tick (1 ms nominal); delays are integer
ticks in `[1, max_delay]`. *Alternative:* continuous-time asynchronous events
in a priority queue. That is exact but O(log E) per event and pays Python
overhead on every individual event. Integer delays allow a **timing wheel**:
O(1) scheduling, and each tick's deliveries are handled as one batched numpy
operation. Events in the same tick are processed together, which matches the
discrete-step semantics the spec allows.

**Event-driven neurons.** Only neurons that receive input in a tick are
touched. Their membrane potential is decayed *lazily* from the last time they
were updated (closed-form exponential), so a silent neuron costs nothing. Cost
per tick is O(events + spikes · fan-out), not O(N).

**Storage.** Neuron state is struct-of-arrays (`numpy`): cache-friendly, and
one neuron is still addressable as a unit through `Network.neuron(i)`.
Synapses live in a growable pool (`pre, post, w, delay, ...`) with a free list.
Each neuron has `out_map[i]: {post: sid}` and `in_map[j]: {pre: sid}` dicts.
These are the source of truth, with O(1) duplicate checks and O(1) add and
remove. A **CSR cache** of outgoing/incoming synapse ids is rebuilt lazily when
the topology version changes. Weight changes don't invalidate it, and
structural changes happen in batches at intervals, so the rebuild cost is
amortised. No N×N matrix exists anywhere.

**Stale events.** An event carries `(sid, generation)`. Removing a synapse bumps
its slot's generation, so in-flight signals on a deleted (or deleted-and-reused)
slot are dropped at delivery instead of reaching the wrong neuron.

**Excitation/inhibition.** Each neuron is excitatory or inhibitory (Dale's law,
`inhibitory_fraction`, default 0.2). Weights are stored as magnitudes in
`[w_min, w_max]`, and the presynaptic sign is applied at delivery. Plasticity
acts on magnitudes. Without inhibition, recurrent spiking networks
reliably run away.

**Learning vs training.** Local rules (STDP, Hebbian, homeostasis, structural)
shape the recurrent network. The **readout** that turns activity into a
prediction is a linear decoder trained by gradient descent. The two are kept
separate, as the spec asks, and gradients never touch the recurrent network.
Optionally, STDP runs in *reward-gated* mode (three-factor rule), so the task
signal reaches the network without backprop.

**Inputs/outputs are outside the network.** An encoder owns an `InputPort`:
for each channel, a random set of ordinary neurons and fixed external gains.
Those neurons keep full recurrent connectivity and are not "input neurons" in
any structural sense. Ports are re-sampleable. The decoder reads a configurable
fraction of all neurons.

**Space.** Neurons have positions in `[0,1]^d`, which gives a metric for
local vs long-range connectivity. They are *not* layers. Initial connectivity
and formation can be distance-biased (`locality`). Setting locality to 0 gives
uniform random wiring.

## 4. Mathematics

### 4.1 Leaky integrate-and-fire (per tick, lazily evaluated)

Between updates (no input), with `Δ = t - t_last` ticks and membrane time
constant `τ_m` (per neuron):

    v(t) = v_rest + (v(t_last) - v_rest) · exp(-Δ·dt / τ_m)

On input in tick `t` (sum of weighted arrivals, clamped to `±max_input`):

    v ← v(t) + I(t)          (ignored while t < refractory_until)
    if v ≥ θ_i:  spike;  v ← v_reset ("reset")  or  v ← v - θ_i ("subtract")
                 refractory_until ← t + t_ref

`θ_i` is per-neuron (initial jitter, adapted by homeostasis).

### 4.2 Synaptic transmission

A spike from `i` at tick `t` on synapse `s = (i→j)` with delay `d_s` delivers
at `t + d_s` the current `sign(i) · g_inh(i) · w_s`, where `sign` is −1 for
inhibitory neurons and `g_inh` is `inhibitory_gain` for them (1 otherwise).

### 4.3 STDP (pair-based, trace implementation, delay-aware)

Per synapse, a presynaptic trace `x_s` measured at the **arrival** time (so
delays are respected). Per neuron, a postsynaptic trace `y_j`:

    on arrival of s at t:   x_s ← x_s·exp(-(t - t_x)/τ+) + 1
                            Δw_s = -A- · y_j(t)                 (LTD: post before pre)
    on spike of j at t:     y_j ← y_j·exp(-(t - t_y)/τ-) + 1
                            Δw_s = +A+ · x_s(t)  for every s into j   (LTP: pre before post)

which reproduces `Δw = A+·e^{-Δt/τ+}` for pre→post and `−A-·e^{Δt/τ-}` for
post→pre at the synapse. Weights are clipped to `[w_min, w_max]`.

**Reward-gated mode** (Izhikevich 2007, three-factor): `Δw_s` goes into an
eligibility trace `e_s` instead, `e_s` decays with `τ_e`, and
`apply_reward(r)` performs `w_s ← clip(w_s + η_r · r · e_s)`.

### 4.4 Hebbian (Oja's rule, rate-based, periodic)

With firing-rate estimates `r` (spikes/tick, EMA), every `interval` ticks:

    Δw_s = η · (r_i · r_j − α · r_j² · w_s)

The `−α r_j² w` term is Oja's normaliser. Plain Hebb is unbounded.

### 4.5 Synaptic decay

    w_s ← w_rest + (w_s − w_rest) · (1 − λ)^interval

applied every `interval` ticks. Weights that aren't used drift toward
`w_rest` (default 0), where pruning can find them.

### 4.6 Homeostasis (intrinsic plasticity)

Rate EMA updated every `interval` ticks from that window's spike counts `c_i`:

    r_i ← (1 − α) r_i + α · c_i / interval,      α = interval / τ_rate
    θ_i ← clip(θ_i + η_θ · (r_i − r_target) / r_target,  θ_min, θ_max)

Neurons that fire too often get harder to fire. This is the main
slow-timescale guard against runaway activity.

### 4.7 Structural plasticity (every `interval` ticks)

*Resource*: each neuron has `ρ_i ∈ [0, ρ_max]` that regenerates at `ρ_regen`
per tick. Forming a synapse costs the presynaptic neuron `formation_cost`.

*Pruning*: remove `s` if `w_s < prune_threshold` and `age_s ≥ min_age`.

*Formation* (correlation-driven, no random growth): take spikes from the
last `window` ticks. For each sampled postsynaptic spike `(j, t_j)`, take a
presynaptic spike `(i, t_i)` with `t_j − window ≤ t_i < t_j` and `i ≠ j`
(causal order, as in STDP). Score:

    score = exp(−(t_j − t_i)/τ+) · exp(−dist(i,j)/λ_form)

A synapse `i→j` is created only if `score ≥ formation_threshold`, it doesn't
already exist, `out_deg(i) < max_out`, `in_deg(j) < max_in`, `ρ_i ≥ cost`,
and the per-step cap `max_new_per_step` hasn't been reached. The new weight is
`w_new`, and the delay grows with distance. Self-connections are allowed only
when `allow_self`.

### 4.8 Runaway safeguards

1. Refractory period (hard per-neuron rate cap `1/t_ref`).
2. Inhibitory population.
3. Homeostatic thresholds (§4.6).
4. `max_spikes_per_tick` (auto: max(32, N/10)): if more neurons cross threshold, only the most
   depolarised `k` fire this tick (others are clamped just below threshold).
   This is counted as a *saturation event*.
5. `max_queue_events`: scheduling beyond this drops the event (counted).
6. `max_input`: per-neuron per-tick input clamp.

All counters are visible in `net.stats` and the metrics.

### 4.9 Readout

Features per sample: spike counts of readout neurons over the presentation
window (scaled by `1/present_ticks`), optionally concatenated with
end-of-window membrane potentials `v/θ`. They are standardised by running mean
and variance. The linear map `W, b` is trained by minibatch SGD:

* classification: softmax cross-entropy, `∇W = Fᵀ(softmax(FW+b) − Y)/B + λW`
* regression: MSE, `∇W = Fᵀ(FW+b − y)/B + λW`

## 5. Metrics (Phase 7)

Firing rate (mean, max, fraction silent), connection density `E / N(N−1)`,
mean/std weight, in/out degree, reciprocity, local-vs-long-range fraction,
clustering coefficient (sampled, undirected), communities via weighted label
propagation and Newman modularity `Q`, synchrony `χ²` (Golomb:
`Var(pop rate) / mean_i Var(rate_i)` over binned spikes), structural change
counts (formed / pruned / rejected by reason), events delivered or dropped,
saturation events, and per-neuron class selectivity (trainer eval).

## 6. Usage

```bash
python netforge.py train --set model.family=dsna --set data.synth=circle   # train
python netforge.py dsna info --set dsna.n_neurons=2000                      # validate + estimates
python netforge.py dsna exp all [--quick] [--seed N] [--out r.json]          # Phase-10 experiments
python netforge.py dsna bench --sizes 1000,5000,20000                       # Phase-12 benchmarks
python netforge.py dsna viz                                                 # live viewer
python netforge.py dsna viz --snapshots <checkpoint>_snapshots/             # browse a run
python netforge.py dsna test --csv data/add_three.csv                      # score a checkpoint
python brain.py netforge_run.pt                                             # 3D brain viewer
python -m unittest discover -s tests -p "test_dsna_*.py"
```

In the GUI, choose family `dsna` on the Model tab. It shows the main settings,
a "live view while training" tick (opens the 3D brain viewer, see
[BRAIN_VIEWER.md](BRAIN_VIEWER.md)), and a box for testing the trained
checkpoint. Everything else is in `run["dsna"]` (see
`dsna/config.py`, every key commented). The Data tab's synthetic and CSV tasks
work as they are. Text tasks are rejected for dsna.

Training writes `<checkpoint>.dsna.jsonl` (structural metrics + loss/accuracy
every `dsna.log.stats_every` steps). With `dsna.log.snapshot_every > 0` it
also writes `<checkpoint>_snapshots/step_*.npz` for the viewer.

## 7. Results (seed 0, full size; raw JSON in `results/experiments_seed0.json`)

These are single-seed numbers from small networks. They show the mechanisms
work and the controls behave as expected. They are not benchmarks of the
architecture's capability.

| experiment | result | control |
|---|---|---|
| propagation (1000 neurons, 3% pulsed) | w ≤ 0.35: activity dies within 3 ticks (3% reached). w ≥ 0.5: self-sustaining, 90-93% reached, capped by the runaway guard at N/10 spikes/tick | weight sweep is its own control |
| associative (250 pairings) | A→B synapses 7 → **205**. B fires 100 spikes to A alone | C (stimulated, unpaired): 109 synapses / 64 spikes. D (untouched): 64 / 32. Specificity (B−D)/(B+D) = 0.52 |
| pattern, `circle` | plastic network + linear readout: **0.71** | static network 0.67; linear readout on raw inputs 0.55 (chance-level for this task) |
| sequence memory capacity Σ_{k≥1} r² | persistent state: **0.55** (r²: lag 1 = 0.43, lag 2 = 0.11) | reset between inputs: 0.007 |
| adaptation (labels flip at step 50) | train acc 0.84 → 0.59 right after → **0.86** at the end | — |
| reorganization (20k ticks) | correlated groups: within/between synapse ratio **3.41**, modularity Q = 0.36 | same channels firing independently: ratio 1.26, Q = 0 |

What these do and don't show:

* The recurrent network *does* contribute: circle is not linearly separable,
  and recurrent state carries information about past inputs (memory capacity).
  On `moons` (nearly linear) the network doesn't beat a linear readout on
  the raw inputs (0.89-0.91 vs 0.91).
* Plastic beats static on circle by ~4 points at this scale. That is one seed,
  a small effect, and not yet a robust claim.
* Association is specific but leaky: new A→anything synapses raise
  excitability in general (D's response rises too).
* Structure emerges without being imposed. In `reorganization`, no regions are
  assigned and locality is 0, yet input correlation alone produces modular
  wiring.
* Two design lessons the experiments surfaced: (1) perfectly synchronous
  input groups *lose* their mutual synapses, because with delay ≥ 1 every
  signal arrives after the target fired, which is LTD. Jittered input (real
  sensory timing) is needed. (2) Ignition needs coincident input whenever
  w < θ, so a fixed number of seed neurons that ignites a small network fails
  in a larger one.

## 8. Performance (`dsna bench`, this machine, numpy, single thread, plasticity on)

| neurons | synapses | build | ticks/s | neuron-updates/s | synaptic events/s | tick p50 / p99 | structural pass | arrays |
|---|---|---|---|---|---|---|---|---|
| 1,000 | 20k | 0.2 s | 520 | 0.52 M | 1.04 M | 1.8 / 3.5 ms | 1.3 ms | 5.5 MB |
| 5,000 | 100k | 1.5 s | 219 | 1.09 M | 2.19 M | 4.1 / 8.6 ms | 2.3 ms | 27 MB |
| 20,000 | 400k | 5.4 s | 67 | 1.33 M | 2.66 M | 13.9 / 24.5 ms | 4.9 ms | 110 MB |
| 50,000 | 1.0 M | 14 s | 25 | 1.23 M | 2.46 M | 37 / 81 ms | 14.7 ms | 274 MB |

Training throughput at 400 neurons is ~70-80 samples/s (50 ticks/sample).
These benchmark networks are busy (about 3% of neurons fire per tick under
background drive), so nearly every neuron is touched every tick and the
event-driven saving is small. Sparser activity scales with events, not N.

Optimisation done so far: vectorised bulk wiring + `add_many` cut the 20k
build from 39 s to 5.4 s. Nothing else has been optimised.

## 9. Limitations and next steps

* **CPU / numpy only.** No GPU backend. The natural next step is a torch
  backend for `Network.step()` that keeps the CSR and timing-wheel layout:
  batched scatter-add of deliveries, with structural updates staying on the
  host. Python overhead per tick (~1 ms) dominates below ~2k neurons.
* **One sample at a time.** Training doesn't batch samples through parallel
  copies of the network, because plasticity makes copies diverge. Throughput
  is bounded by ticks/s.
* **Discrete time.** Events in the same tick are simultaneous, and delays are
  integer ticks.
* **STDP on inhibitory synapses is off by default** (`inhibitory_plastic`).
  Inhibitory plasticity rules (e.g. Vogels 2011) aren't implemented.
* **Readout is linear** and is the only gradient-trained part, by design.
* **Text tasks aren't supported** for dsna (validation rejects them).
* Community detection is label propagation: fast but noisy. On dense random
  networks it often finds one community.
* No neurogenesis: the neuron count is fixed per network (set from config,
  never hard-coded).

## GPU backend, synaptic scaling and ridge readout (2026-12-20)

**Backend** (`dsna.backend`: auto | torch | event, `dsna.device`): `netforge/dsna/gpu.py`
runs a whole batch of samples in parallel as (B, N) tensors on torch. With learning off
it produces exactly the same spikes as the event engine (tested on CPU and CUDA). Learning
differs in bookkeeping only: weight changes are summed over the batch and applied once per
presentation, every sample starts from a reset state, and structural plasticity runs on the
CPU Network (kept in sync after every batch) using sample 0's spike history. Measured on an
RTX 5050 laptop GPU: 10,000 neurons, batch 32, about 6 steps/s (the event engine: about 0.3).

**Why the loss sat near 1** (= always predicting the mean of the standardised target):
1. Small CSVs (< 200 rows) got no held-out split, so generalisation was never measured.
   The DSNA trainer now holds out `io.holdout` (15%) of rows when there is no split.
2. Synaptic decay applied to inhibitory synapses that STDP never strengthens, so
   inhibition faded (0.25 -> 0.05) and the network burst at the spike cap for every input.
   Decay now applies only to plastic synapses.
3. STDP inflated excitatory weights (0.25 -> 0.79). New `learning.scaling`: multiplicative
   synaptic scaling caps each neuron's summed excitatory input (default: the starting
   average + 20%).
4. A noisy SGD readout chased a changing network. New `io.readout_solver = ridge`: an exact
   least-squares readout, refit every `io.ridge_every` steps on frozen-network features,
   with lambda chosen on an internal split of the training rows.

add_three.csv, 1,000 neurons, population encoder, 15 held-out rows (single seed):
old setup, held-out MSE about 0.24 (and mostly bursts); new setup, held-out MSE 0.08-0.16
(varies with the stochastic input spikes), mean absolute error about 6 on held-out rows
vs 5.4 on training rows. The 94-96 -> 0 rows are still predicted around 60-70: a linear
readout cannot produce that jump from these features.
