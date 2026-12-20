// 3D renderer for a DSNA network laid out as a brain.
//
// Everything that changes per frame is done on the GPU:
//   neurons: one Points draw. Each neuron stores the time of its last spike,
//            and the shader fades the flash, so a frame uploads only the
//            spike-time array
//   signals: a ring buffer of travelling dots. Each stores (from, to, t0, t1)
//            and the shader moves it, so nothing is animated in JavaScript
//   synapses: one LineSegments draw
// Time is measured in network ticks (this.time). The page advances it at
// the speed set by the slider.

import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { EffectComposer } from 'three/addons/postprocessing/EffectComposer.js';
import { RenderPass } from 'three/addons/postprocessing/RenderPass.js';
import { UnrealBloomPass } from 'three/addons/postprocessing/UnrealBloomPass.js';
import { OutputPass } from 'three/addons/postprocessing/OutputPass.js';

const SIGNAL_POOL = 12000;
const NEVER = -1e9;
const INH_COLOUR = new THREE.Color('#ff5b6b');
const INPUT_COLOUR = new THREE.Color('#4fd1ff');
const OUTPUT_COLOUR = new THREE.Color('#ffb547');

const NEURON_VS = /* glsl */`
  attribute vec3 aColor;
  attribute float aSpike, aSize, aRegion, aRate;
  uniform float uTime, uDecay, uFocus, uScale, uGain, uFlash;
  varying vec3 vColor;
  varying float vAlpha;
  void main() {
    float dt = uTime - aSpike;
    float flash = dt >= 0.0 ? exp(-dt / uDecay) : 0.0;
    bool inFocus = uFocus < -0.5 || abs(aRegion - uFocus) < 0.5;
    float dim = inFocus ? 1.0 : 0.13;
    vec3 base = aColor * (0.55 + 0.45 * aRate);
    // uFlash < 1 when many neurons fire together, so bursts don't white out
    vColor = mix(base, vec3(1.0, 0.95, 0.82) * (0.95 + 1.1 * uFlash), flash) * dim;
    vAlpha = 1.0;
    vec4 mv = modelViewMatrix * vec4(position, 1.0);
    gl_PointSize = aSize * (1.0 + 0.9 * flash * uFlash) * uScale / -mv.z;
    gl_Position = projectionMatrix * mv;
  }`;
const NEURON_FS = /* glsl */`
  varying vec3 vColor;
  varying float vAlpha;
  void main() {
    vec2 c = gl_PointCoord - 0.5;
    float d2 = dot(c, c) * 4.0;
    if (d2 > 1.0) discard;
    float nz = sqrt(1.0 - d2);                       // sphere impostor
    float shade = 0.35 + 0.65 * nz + 0.35 * pow(max(0.0, dot(vec3(-c.x, c.y, nz), normalize(vec3(-0.4, 0.5, 0.8)))), 12.0);
    gl_FragColor = vec4(vColor * shade, vAlpha);
  }`;

const EDGE_VS = /* glsl */`
  attribute vec3 aColor;
  attribute float aAlpha, aRegion;
  uniform float uFocus, uOpacity;
  varying vec3 vColor;
  varying float vAlpha;
  void main() {
    bool inFocus = uFocus < -0.5 || abs(aRegion - uFocus) < 0.5;
    vColor = aColor;
    vAlpha = aAlpha * uOpacity * (inFocus ? 1.0 : 0.08);
    gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
  }`;
const EDGE_FS = /* glsl */`
  varying vec3 vColor;
  varying float vAlpha;
  void main() { gl_FragColor = vec4(vColor, vAlpha); }`;

const SIGNAL_VS = /* glsl */`
  attribute vec3 aFrom, aTo, aColor;
  attribute float aT0, aT1;
  uniform float uTime, uScale;
  varying vec3 vColor;
  varying float vAlpha;
  void main() {
    float f = (uTime - aT0) / max(aT1 - aT0, 1e-3);
    if (f < 0.0 || f > 1.0) { gl_Position = vec4(2.0, 2.0, 2.0, 1.0); gl_PointSize = 0.0; return; }
    vec3 p = mix(aFrom, aTo, f);
    vColor = aColor;
    vAlpha = 0.3 + 0.45 * sin(f * 3.14159);
    vec4 mv = modelViewMatrix * vec4(p, 1.0);
    gl_PointSize = 0.22 * uScale / -mv.z;
    gl_Position = projectionMatrix * mv;
  }`;
const SIGNAL_FS = /* glsl */`
  varying vec3 vColor;
  varying float vAlpha;
  void main() {
    float d = length(gl_PointCoord - 0.5);
    if (d > 0.5) discard;
    float core = smoothstep(0.5, 0.0, d);
    gl_FragColor = vec4(vColor * (0.6 + 1.6 * core), core * vAlpha);
  }`;

const SHELL_VS = /* glsl */`
  attribute float aFold;
  varying vec3 vN, vV;
  varying float vFold;
  void main() {
    vec4 mv = modelViewMatrix * vec4(position, 1.0);
    vN = normalize(normalMatrix * normal);
    vV = normalize(-mv.xyz);
    vFold = aFold;
    gl_Position = projectionMatrix * mv;
  }`;
const SHELL_FS = /* glsl */`
  uniform vec3 uColor;
  uniform float uOpacity;
  varying vec3 vN, vV;
  varying float vFold;
  void main() {
    float f = pow(1.0 - abs(dot(normalize(vN), normalize(vV))), 2.4);
    float ridge = 0.55 + 0.9 * smoothstep(0.2, 1.0, vFold);
    gl_FragColor = vec4(uColor * ridge, (f * 0.55 + 0.012) * uOpacity);
  }`;

const HULL_FS = /* glsl */`
  uniform vec3 uColor;
  uniform float uOpacity;
  varying vec3 vN, vV;
  void main() {
    float f = pow(1.0 - abs(dot(normalize(vN), normalize(vV))), 2.0);
    gl_FragColor = vec4(uColor, (f * 0.8 + 0.05) * uOpacity);
  }`;

const additive = (extra) => ({
  transparent: true, depthWrite: false, blending: THREE.AdditiveBlending, ...extra,
});

export class BrainView {
  constructor(canvas) {
    this.canvas = canvas;
    this.renderer = new THREE.WebGLRenderer({ canvas, antialias: true, powerPreference: 'high-performance' });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color('#05070d');
    this.camera = new THREE.PerspectiveCamera(42, 1, 0.1, 600);
    this.camera.position.set(-30, 9, 8);
    this.controls = new OrbitControls(this.camera, canvas);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.07;
    this.controls.minDistance = 4;
    this.controls.maxDistance = 90;
    this.controls.autoRotateSpeed = 0.5;

    this.composer = new EffectComposer(this.renderer);
    this.composer.addPass(new RenderPass(this.scene, this.camera));
    this.bloom = new UnrealBloomPass(new THREE.Vector2(256, 256), 0.6, 0.4, 0.85);
    this.composer.addPass(this.bloom);
    this.composer.addPass(new OutputPass());
    this.glow = true;

    this.time = 0;
    this.decay = 3;
    this.focus = -1;
    this.hover = -1;
    this.root = new THREE.Group();
    this.scene.add(this.root);
    this.uniforms = {
      uTime: { value: 0 }, uDecay: { value: 3 }, uFocus: { value: -1 },
      uScale: { value: 400 }, uGain: { value: 1 }, uFlash: { value: 1 },
    };
    this.flashTarget = 1;
    this._dust();
    this._resize();
    window.addEventListener('resize', () => this._resize());
    this.onFrame = null;
    this._last = performance.now();
    this._fly = null;
    this.renderer.setAnimationLoop(() => this._loop());
  }

  // -- setup ---------------------------------------------------------------

  _resize() {
    const w = window.innerWidth, h = window.innerHeight;
    this.renderer.setSize(w, h, false);
    this.composer.setSize(w, h);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    this.uniforms.uScale.value = h * this.renderer.getPixelRatio() * 0.9;
  }

  _dust() {
    const n = 1400, p = new Float32Array(n * 3);
    for (let i = 0; i < n; i++) {
      const r = 60 + Math.random() * 140, t = Math.random() * Math.PI * 2, u = Math.random() * 2 - 1;
      const s = Math.sqrt(1 - u * u);
      p.set([r * s * Math.cos(t), r * u, r * s * Math.sin(t)], i * 3);
    }
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.BufferAttribute(p, 3));
    this.scene.add(new THREE.Points(g, new THREE.PointsMaterial({
      size: 0.6, color: '#3a4a78', transparent: true, opacity: 0.55, depthWrite: false })));
  }

  _clear() {
    for (const o of [...this.root.children]) {
      this.root.remove(o);
      o.traverse((c) => { c.geometry?.dispose(); c.material?.dispose?.(); });
    }
  }

  load(data) {
    this._clear();
    this.data = data;
    const n = data.meta.n, S = data.brain.scale;
    this.n = n;
    this.S = S;
    this.pos = new Float32Array(data.pos);
    this.region = Int32Array.from(data.region);
    this.regions = data.regions;
    this.regionColour = data.regions.map((r) => new THREE.Color(r.colour));
    this.uniforms.uGain.value = Math.min(1, Math.max(0.22, Math.sqrt(1500 / n)));

    this._buildShell(data.brain);
    this._buildNeurons(data);
    this._buildEdges(data.edges);
    this._buildSignals();
    this._buildHulls();
    this._buildPorts(data);
    this.setFocus(-1);
    if (!this._framed) { this.frameAll(false); this._framed = true; }
  }

  _buildShell(b) {
    const group = new THREE.Group();
    this.shellMat = new THREE.ShaderMaterial(additive({
      vertexShader: SHELL_VS, fragmentShader: SHELL_FS,
      uniforms: { uColor: { value: new THREE.Color('#5d78d0') }, uOpacity: { value: 0.5 } },
    }));
    const part = (c, r, side, floor, cereb) => {
      const g = new THREE.SphereGeometry(1, 150, 100);
      const p = g.attributes.position, fold = new Float32Array(p.count);
      const v = new THREE.Vector3();
      for (let i = 0; i < p.count; i++) {
        v.fromBufferAttribute(p, i);
        let f;
        if (cereb) {
          f = Math.sin(v.y * 34 + Math.sin(v.x * 6) * 1.5) * 0.5 + 0.5;
        } else {
          f = Math.sin(v.x * 9 + Math.sin(v.z * 7.3) * 2.4 + Math.cos(v.y * 5) * 1.3)
            * Math.sin(v.y * 8.5 + Math.cos(v.z * 6.1) * 2.1) * 0.5 + 0.5;
          f = Math.pow(f, 1.4);
        }
        fold[i] = f;
        const k = 1 + (cereb ? 0.018 : 0.035) * (f - 0.5);
        let x = v.x * k, y = v.y * k, z = v.z * k;
        if (side && x * side < 0) x *= 0.82;             // flatter medial wall
        x = c[0] + x * r[0]; y = c[1] + y * r[1]; z = c[2] + z * r[2];
        if (floor !== null && y < floor) y = floor + (y - floor) * 0.2;
        p.setXYZ(i, x * this.S, y * this.S, z * this.S);
      }
      g.setAttribute('aFold', new THREE.BufferAttribute(fold, 1));
      g.computeVertexNormals();
      return new THREE.Mesh(g, this.shellMat);
    };
    b.hemis.forEach((h) => group.add(part(h.c, h.r, Math.sign(h.c[0]), b.floor, false)));
    group.add(part(b.cereb.c, b.cereb.r, 0, null, true));
    group.renderOrder = -1;
    this.shell = group;
    this.root.add(group);
  }

  _buildNeurons(data) {
    const n = this.n;
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.BufferAttribute(this.pos, 3));
    const col = new Float32Array(n * 3), size = new Float32Array(n), reg = new Float32Array(n);
    const rate = new Float32Array(data.rate);
    this.spikeT = new Float32Array(n).fill(NEVER);
    const sizeK = Math.min(1.4, Math.max(0.35, Math.sqrt(1000 / n)));
    const c = new THREE.Color();
    for (let i = 0; i < n; i++) {
      const r = this.region[i];
      c.copy(this.regionColour[r] || INPUT_COLOUR);
      if (data.inh[i]) c.lerp(INH_COLOUR, 0.45);
      col.set([c.r, c.g, c.b], i * 3);
      size[i] = (data.inh[i] ? 0.32 : 0.42) * sizeK;
      reg[i] = r;
    }
    g.setAttribute('aColor', new THREE.BufferAttribute(col, 3));
    g.setAttribute('aSize', new THREE.BufferAttribute(size, 1));
    g.setAttribute('aRegion', new THREE.BufferAttribute(reg, 1));
    this.rateAttr = new THREE.BufferAttribute(rate, 1);
    g.setAttribute('aRate', this.rateAttr);
    this.spikeAttr = new THREE.BufferAttribute(this.spikeT, 1);
    this.spikeAttr.setUsage(THREE.DynamicDrawUsage);
    g.setAttribute('aSpike', this.spikeAttr);
    this.neuronMat = new THREE.ShaderMaterial({
      vertexShader: NEURON_VS, fragmentShader: NEURON_FS, uniforms: this.uniforms });
    this.neurons = new THREE.Points(g, this.neuronMat);
    this.neurons.frustumCulled = false;
    this.root.add(this.neurons);
  }

  _buildEdges(e) {
    if (this.edges) { this.root.remove(this.edges); this.edges.geometry.dispose(); }
    const m = e.pre.length, P = this.pos;
    const pos = new Float32Array(m * 6), col = new Float32Array(m * 6);
    const alpha = new Float32Array(m * 2), reg = new Float32Array(m * 2);
    const gain = Math.min(0.7, Math.max(0.08, Math.sqrt(1200 / Math.max(m, 1))));
    let wmax = 1e-9;
    for (let k = 0; k < m; k++) wmax = Math.max(wmax, e.w[k]);
    const c = new THREE.Color();
    // adjacency for signal emission: pre -> [edge index]
    this.out = new Map();
    for (let k = 0; k < m; k++) {
      const a = e.pre[k], b = e.post[k];
      pos.set([P[a * 3], P[a * 3 + 1], P[a * 3 + 2], P[b * 3], P[b * 3 + 1], P[b * 3 + 2]], k * 6);
      if (this.data.inh[a]) c.copy(INH_COLOUR); else c.copy(this.regionColour[this.region[a]]);
      col.set([c.r, c.g, c.b, c.r * 0.6, c.g * 0.6, c.b * 0.6], k * 6);
      const al = (0.06 + 0.4 * e.w[k] / wmax) * gain;
      alpha[k * 2] = al; alpha[k * 2 + 1] = al * 0.6;
      reg[k * 2] = this.region[a]; reg[k * 2 + 1] = this.region[b];
      let l = this.out.get(a);
      if (!l) this.out.set(a, (l = []));
      l.push(k);
    }
    this.edgeData = e;
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.BufferAttribute(pos, 3));
    g.setAttribute('aColor', new THREE.BufferAttribute(col, 3));
    g.setAttribute('aAlpha', new THREE.BufferAttribute(alpha, 1));
    g.setAttribute('aRegion', new THREE.BufferAttribute(reg, 1));
    if (!this.edgeMat) {
      this.edgeMat = new THREE.ShaderMaterial(additive({
        vertexShader: EDGE_VS, fragmentShader: EDGE_FS,
        uniforms: { uFocus: this.uniforms.uFocus, uOpacity: { value: 1 } } }));
    }
    this.edges = new THREE.LineSegments(g, this.edgeMat);
    this.edges.frustumCulled = false;
    this.edges.visible = this.showEdges !== false;
    this.root.add(this.edges);
  }

  _buildSignals() {
    const N = SIGNAL_POOL, g = new THREE.BufferGeometry();
    this.sig = {
      from: new Float32Array(N * 3), to: new Float32Array(N * 3), col: new Float32Array(N * 3),
      t0: new Float32Array(N).fill(NEVER), t1: new Float32Array(N).fill(NEVER), head: 0, dirty: false,
    };
    g.setAttribute('position', new THREE.BufferAttribute(new Float32Array(N * 3), 3));
    const attr = (name, arr, k) => {
      const a = new THREE.BufferAttribute(arr, k);
      a.setUsage(THREE.DynamicDrawUsage);
      g.setAttribute(name, a);
      return a;
    };
    this.sigAttrs = [attr('aFrom', this.sig.from, 3), attr('aTo', this.sig.to, 3),
      attr('aColor', this.sig.col, 3), attr('aT0', this.sig.t0, 1), attr('aT1', this.sig.t1, 1)];
    this.signals = new THREE.Points(g, new THREE.ShaderMaterial(additive({
      vertexShader: SIGNAL_VS, fragmentShader: SIGNAL_FS, uniforms: this.uniforms })));
    this.signals.frustumCulled = false;
    this.signals.visible = this.showSignals !== false;
    this.root.add(this.signals);
  }

  _buildHulls() {
    this.hulls = this.regions.map((r, i) => {
      const m = new THREE.Mesh(new THREE.SphereGeometry(r.radius, 40, 24),
        new THREE.ShaderMaterial(additive({
          vertexShader: SHELL_VS.replace('attribute float aFold;', '').replace('vFold = aFold;', ''),
          fragmentShader: HULL_FS,
          uniforms: { uColor: { value: this.regionColour[i].clone() }, uOpacity: { value: 0 } } })));
      m.position.fromArray(r.anchor);
      m.userData.region = i;
      m.userData.target = 0;
      this.root.add(m);
      return m;
    });
  }

  _buildPorts(data) {
    const S = this.S, pts = [], cols = [];
    this.portPos = [];
    this.portTargets = data.inputs ? data.inputs.targets : [];
    const C = this.portTargets.length;
    const cols_n = Math.min(C, 12);
    for (let i = 0; i < C; i++) {
      const x = ((i % cols_n) - (cols_n - 1) / 2) * 1.05;
      const y = S * 0.8 + Math.floor(i / cols_n) * 1.05;
      this.portPos.push([x, y, -S * 0.9]);
    }
    this.outPos = [0, S * 0.8, S * 0.9];
    const lines = [], lcol = [];
    const inId = this.regions.findIndex((r) => r.kind === 'input');
    const outId = this.regions.findIndex((r) => r.kind === 'output');
    this.portTargets.forEach((tg, c) => tg.forEach((t) => {
      lines.push(...this.portPos[c], this.pos[t * 3], this.pos[t * 3 + 1], this.pos[t * 3 + 2]);
      lcol.push(INPUT_COLOUR.r, INPUT_COLOUR.g, INPUT_COLOUR.b, INPUT_COLOUR.r * .5, INPUT_COLOUR.g * .5, INPUT_COLOUR.b * .5);
    }));
    this.outNeurons = new Set(data.output.neurons);
    for (const t of data.output.neurons) {
      lines.push(this.pos[t * 3], this.pos[t * 3 + 1], this.pos[t * 3 + 2], ...this.outPos);
      lcol.push(OUTPUT_COLOUR.r * .5, OUTPUT_COLOUR.g * .5, OUTPUT_COLOUR.b * .5, OUTPUT_COLOUR.r, OUTPUT_COLOUR.g, OUTPUT_COLOUR.b);
    }
    if (lines.length) {
      const g = new THREE.BufferGeometry();
      g.setAttribute('position', new THREE.Float32BufferAttribute(lines, 3));
      g.setAttribute('color', new THREE.Float32BufferAttribute(lcol, 3));
      this.root.add(new THREE.LineSegments(g, new THREE.LineBasicMaterial(additive({
        vertexColors: true, opacity: 0.16 }))));
    }
    // ports + output orb share the neuron shader
    const m = C + (data.output.neurons.length ? 1 : 0);
    if (!m) { this.ports = null; return; }
    const g = new THREE.BufferGeometry();
    const P = new Float32Array(m * 3), col = new Float32Array(m * 3);
    const size = new Float32Array(m), reg = new Float32Array(m), rate = new Float32Array(m).fill(1);
    this.portSpike = new Float32Array(m).fill(NEVER);
    for (let i = 0; i < C; i++) {
      P.set(this.portPos[i], i * 3); col.set([INPUT_COLOUR.r, INPUT_COLOUR.g, INPUT_COLOUR.b], i * 3);
      size[i] = 0.85; reg[i] = inId;
    }
    if (m > C) {
      P.set(this.outPos, C * 3); col.set([OUTPUT_COLOUR.r, OUTPUT_COLOUR.g, OUTPUT_COLOUR.b], C * 3);
      size[C] = 1.6; reg[C] = outId;
    }
    this.outIndex = m > C ? C : -1;
    g.setAttribute('position', new THREE.BufferAttribute(P, 3));
    g.setAttribute('aColor', new THREE.BufferAttribute(col, 3));
    g.setAttribute('aSize', new THREE.BufferAttribute(size, 1));
    g.setAttribute('aRegion', new THREE.BufferAttribute(reg, 1));
    g.setAttribute('aRate', new THREE.BufferAttribute(rate, 1));
    this.portSpikeAttr = new THREE.BufferAttribute(this.portSpike, 1);
    g.setAttribute('aSpike', this.portSpikeAttr);
    this.ports = new THREE.Points(g, new THREE.ShaderMaterial({
      vertexShader: NEURON_VS, fragmentShader: NEURON_FS, uniforms: this.uniforms }));
    this.ports.frustumCulled = false;
    this.root.add(this.ports);
  }

  // -- activity --------------------------------------------------------------

  resetActivity() {
    this.spikeT.fill(NEVER);
    this.spikeAttr.needsUpdate = true;
    if (this.ports) { this.portSpike.fill(NEVER); this.portSpikeAttr.needsUpdate = true; }
    this.sig.t0.fill(NEVER); this.sig.t1.fill(NEVER); this.sig.dirty = true;
  }

  _emit(a, b, t0, t1, c) {
    const s = this.sig, h = s.head;
    s.from.set(a, h * 3); s.to.set(b, h * 3);
    s.col[h * 3] = c.r * 1.4; s.col[h * 3 + 1] = c.g * 1.4; s.col[h * 3 + 2] = c.b * 1.4;
    s.t0[h] = t0; s.t1[h] = t1;
    s.head = (h + 1) % SIGNAL_POOL;
    s.dirty = true;
  }

  _p(i) { return [this.pos[i * 3], this.pos[i * 3 + 1], this.pos[i * 3 + 2]]; }

  // neurons that fired at tick t: flash + signals along their drawn synapses
  spikes(ids, t, maxSignals = 260) {
    if (!ids.length) return;
    this.flashTarget = Math.min(1, Math.max(0.3, Math.sqrt(25 / ids.length)));
    let total = 0;
    for (const i of ids) { this.spikeT[i] = t; total += (this.out.get(i)?.length || 0); }
    this.spikeAttr.needsUpdate = true;
    if (this.showSignals !== false) {
      const keep = Math.min(1, maxSignals / Math.max(total, 1)), e = this.edgeData;
      const sig = new THREE.Color('#ffe27a');
      for (const i of ids) {
        const from = this._p(i);
        for (const k of this.out.get(i) || []) {
          if (keep < 1 && Math.random() > keep) continue;
          this._emit(from, this._p(e.post[k]), t, t + Math.max(1, e.delay[k]),
            this.data.inh[i] ? INH_COLOUR : sig);
        }
        if (this.outNeurons.has(i) && this.outIndex >= 0) this._emit(from, this.outPos, t, t + 1.5, OUTPUT_COLOUR);
      }
    }
  }

  // input channels that fired at tick t: pulse travels port -> targets by t+1
  inputs(channels, t) {
    if (!channels.length || !this.ports) return;
    for (const c of channels) {
      if (c < 0 || c >= this.portTargets.length) continue;
      this.portSpike[c] = t;
      if (this.showSignals !== false) {
        for (const tg of this.portTargets[c]) this._emit(this.portPos[c], this._p(tg), t, t + 1, INPUT_COLOUR);
      }
    }
    this.portSpikeAttr.needsUpdate = true;
  }

  outputFlash(t) {
    if (this.outIndex < 0 || !this.ports) return;
    this.portSpike[this.outIndex] = t;
    this.portSpikeAttr.needsUpdate = true;
  }

  setRates(rate) {
    this.rateAttr.array.set(rate);
    this.rateAttr.needsUpdate = true;
  }

  updateEdges(e) { this._buildEdges(e); }

  // -- interaction -----------------------------------------------------------

  setFocus(r) {
    this.focus = r;
    this.uniforms.uFocus.value = r;
    this._hullTargets();
  }

  setHover(r) {
    if (r === this.hover) return;
    this.hover = r;
    this._hullTargets();
  }

  _hullTargets() {
    (this.hulls || []).forEach((h, i) => {
      h.userData.target = i === this.hover ? 0.55 : i === this.focus ? 0.3 : 0;
    });
  }

  pick(cx, cy) {
    if (!this.n) return null;
    const rect = this.canvas.getBoundingClientRect();
    const x = ((cx - rect.left) / rect.width) * 2 - 1, y = -((cy - rect.top) / rect.height) * 2 + 1;
    // nearest neuron on screen within a few pixels (front-most wins)
    const m = new THREE.Matrix4().multiplyMatrices(this.camera.projectionMatrix, this.camera.matrixWorldInverse).elements;
    const P = this.pos, tol = (9 / rect.height) * 2, tol2 = tol * tol;
    let best = -1, bestW = Infinity;
    for (let i = 0; i < this.n; i++) {
      if (this.focus >= 0 && this.region[i] !== this.focus) continue;
      const px = P[i * 3], py = P[i * 3 + 1], pz = P[i * 3 + 2];
      const w = m[3] * px + m[7] * py + m[11] * pz + m[15];
      if (w <= 0) continue;
      const sx = (m[0] * px + m[4] * py + m[8] * pz + m[12]) / w;
      const sy = (m[1] * px + m[5] * py + m[9] * pz + m[13]) / w;
      const dx = (sx - x) * this.camera.aspect, dy = sy - y;
      if (dx * dx + dy * dy < tol2 && w < bestW) { best = i; bestW = w; }
    }
    if (best >= 0) return { neuron: best, region: this.region[best] };
    const ray = new THREE.Raycaster();
    ray.setFromCamera(new THREE.Vector2(x, y), this.camera);
    const hit = ray.intersectObjects(this.hulls || [], false)
      .find((h) => this.focus < 0 || h.object.userData.region === this.focus);
    return hit ? { neuron: -1, region: hit.object.userData.region } : null;
  }

  flyTo(region) {
    const r = this.regions[region];
    const to = new THREE.Vector3().fromArray(r.anchor);
    const dir = this.camera.position.clone().sub(this.controls.target).normalize();
    const dist = Math.max(8, r.radius * 4.5);
    this._fly = { t: 0, fromT: this.controls.target.clone(), toT: to,
      fromP: this.camera.position.clone(), toP: to.clone().add(dir.multiplyScalar(dist)) };
  }

  frameAll(animate = true) {
    const toT = new THREE.Vector3(0, 0.6, 0), toP = new THREE.Vector3(-31, 8, 8);
    if (!animate) { this.controls.target.copy(toT); this.camera.position.copy(toP); return; }
    this._fly = { t: 0, fromT: this.controls.target.clone(), toT,
      fromP: this.camera.position.clone(), toP };
  }

  set(opt, v) {
    if (opt === 'edges') { this.showEdges = v; if (this.edges) this.edges.visible = v; }
    if (opt === 'signals') { this.showSignals = v; if (this.signals) this.signals.visible = v; }
    if (opt === 'shell') { if (this.shell) this.shell.visible = v; }
    if (opt === 'glow') this.glow = v;
    if (opt === 'rotate') this.controls.autoRotate = v;
  }

  // -- frame loop --------------------------------------------------------------

  _loop() {
    const now = performance.now(), dt = Math.min(0.1, (now - this._last) / 1000);
    this._last = now;
    if (this.onFrame) this.onFrame(dt);
    this.uniforms.uTime.value = this.time;
    this.uniforms.uDecay.value = this.decay;
    const fl = this.uniforms.uFlash;
    fl.value += (this.flashTarget - fl.value) * Math.min(1, dt * 6);
    this.flashTarget += (1 - this.flashTarget) * Math.min(1, dt * 0.8);
    if (this.sig?.dirty) {
      for (const a of this.sigAttrs) a.needsUpdate = true;
      this.sig.dirty = false;
    }
    for (const h of this.hulls || []) {
      const u = h.material.uniforms.uOpacity;
      u.value += (h.userData.target - u.value) * Math.min(1, dt * 10);
      h.visible = u.value > 0.003;
    }
    if (this._fly) {
      const f = this._fly;
      f.t = Math.min(1, f.t + dt / 0.9);
      const e = f.t < 0.5 ? 4 * f.t ** 3 : 1 - (-2 * f.t + 2) ** 3 / 2;
      this.controls.target.lerpVectors(f.fromT, f.toT, e);
      this.camera.position.lerpVectors(f.fromP, f.toP, e);
      if (f.t >= 1) this._fly = null;
    }
    this.controls.update();
    if (this.glow) this.composer.render(); else this.renderer.render(this.scene, this.camera);
  }
}
