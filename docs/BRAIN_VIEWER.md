# DSNA 3D brain viewer

A browser-based 3D view of a DSNA network: neurons laid out in a brain, grouped
into regions you can hover for an explanation, with inputs you can send and
playback you can slow down to watch signals move.

## Launching

| how | what |
|---|---|
| double-click **`Brain Viewer.bat`** | opens the viewer; pick a file in the page |
| drop a `.pt` / `.npz` onto `Brain Viewer.bat` | opens that file |
| `python brain.py [file]` | same, any OS |
| `python netforge.py dsna brain [file]` | same, through the CLI |
| GUI: Model tab, tick **live view while training**, then Train | opens on `<checkpoint>_live.npz` and follows training |

It starts a small local server (127.0.0.1 only) and opens your browser. Close
the console window to stop it. You need nothing beyond netforge's own
dependencies: three.js (r187, MIT) is included in `netforge/brain/static/vendor/`,
so it works offline.

## Files it opens

* **checkpoint (`.pt`)**: interactive. You get the full network plus the
  encoder and readout, so you can send inputs.
* **snapshot (`.npz`)**: view only. It is a picture of the network during
  training, from `dsna.log.snapshot_every`, and keeps the strongest synapses.
  If the matching checkpoint exists, a button opens it.
* **`*_live.npz`**: written by training when live view is on. The viewer
  follows it as it changes, about twice a second, keeping the layout stable.
  **Re-group** recomputes regions from the current state.

## Regions (what the hover text means)

Regions come from measurements of the network you opened, not from anatomy:

* **Input region**: the neurons the encoder injects input into.
* **Output region**: the smallest set of neurons carrying half of the
  readout's weight (at most 15% of neurons), i.e. whose activity shapes the
  answer most.
* **Clusters A, B, …**: communities found by label propagation on the synapse
  graph. If the network has no community structure yet (common early in
  training), they are spatial neighbourhoods instead, and the panel says so.
* **Scattered**: neurons outside any larger group.

Each region's role sentence ("relay", "recurrent loop", "mostly inhibitory",
"feeds the Output region", …) comes from its measured connection weights to
the other regions, its inhibitory fraction, and its readout weight. The hover
card lists those numbers, plus how many spikes the region produced in the
current run. Regions are placed back to front by how far signal has to travel
from the input, so input sits at the back and output at the front.

## Sending inputs

Type a value in the CSV's own units and press **Send** (or Enter). The server
runs one presentation exactly as `dsna test` does: reset, `present_ticks` of
input, readout, `rest_ticks` of rest. Plasticity is off, so this never changes
the network. The page then replays it tick by tick:

* cyan pulses: input channels firing into the input region
* white flashes: neurons spiking (inhibitory neurons are reddish)
* yellow / red dots: spikes travelling along synapses (they take the synapse's delay)
* amber dots: output-region spikes reaching the output
* **Output**: a running estimate (the readout applied to the spikes so far),
  then the answer at the end of the input window. Spiking input is random, so
  sending the same value twice can give slightly different answers.

The **speed** slider runs from 0.5 to 1,000 ticks per second. Use **pause**,
**replay** and the timeline to scrub. Clicking a region (in the list or in 3D)
focuses it: the camera flies there and everything else dims.

## Code

* `netforge/brain/scene.py`: loading, regions, descriptions, brain layout
* `netforge/brain/session.py`: presentations (per-tick spikes, channels, estimates)
* `netforge/brain/server.py`: stdlib HTTP server (token + local-host checks)
* `netforge/brain/static/`: `index.html`, `style.css`, `js/main.js` (UI and
  playback), `js/brain3d.js` (three.js renderer; animation runs in shaders)
* tests: `tests/test_brain.py`
