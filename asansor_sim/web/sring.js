// S-Ring 3D görselleştirmesi: Python sunucusundaki canlı S-Ring simülasyonunu (/api/sring/state) çizer.
import * as THREE from 'three';
import { OrbitControls } from './vendor/OrbitControls.js';
import { CSS2DRenderer, CSS2DObject } from './vendor/CSS2DRenderer.js';
import { RoomEnvironment } from './vendor/RoomEnvironment.js';

const CAR_COLORS = ['#338ced', '#e76624', '#00a888', '#d28e05', '#e24d8b', '#0aac23', '#9887ef', '#eb6263'];
const carColor = c => CAR_COLORS[c % CAR_COLORS.length];
const FH = 3.4, SP = 3.0, SW = 2.4, SD = 2.3;
const CW = 1.9, CH = 2.5, CD = 1.8, DW = 1.4, DH = 2.25, LD = 3.8;
// atlanma sayısına göre yolcu rengi (kısıt: en fazla 4)
const skipColor = k => k <= 1 ? '#e8eaed' : k <= 3 ? '#f2c14e' : k === 4 ? '#f08a3c' : '#ff4d4d';
const TYPE_COLORS = { sabah: '#2f4f7a', 'öğle': '#4d5560', 'akşam': '#7a4a2f', gece: '#2e2b52', sabit: '#3a414b' };

let info = null, state = null, version = -1, evFrom = 0, histFrom = 0, history = [];
const recentEvents = [];

// ---------------------------------------------------------------- render
const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
renderer.setSize(window.innerWidth, window.innerHeight);
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
renderer.toneMapping = THREE.ACESFilmicToneMapping;
document.getElementById('scene').appendChild(renderer.domElement);
const labelRenderer = new CSS2DRenderer({ element: document.getElementById('labels') });
labelRenderer.setSize(window.innerWidth, window.innerHeight);

const scene = new THREE.Scene();
scene.background = new THREE.Color('#15191e');
scene.fog = new THREE.Fog('#15191e', 160, 420);
scene.environment = new THREE.PMREMGenerator(renderer).fromScene(new RoomEnvironment(renderer), 0.04).texture;
const camera = new THREE.PerspectiveCamera(38, window.innerWidth / window.innerHeight, 0.1, 900);
const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.maxPolarAngle = Math.PI * 0.495;
scene.add(new THREE.HemisphereLight('#d6e2f0', '#3a342e', 0.7));
const sun = new THREE.DirectionalLight('#ffffff', 1.3);
sun.castShadow = true;
sun.shadow.mapSize.set(2048, 2048);
scene.add(sun, sun.target);
const ground = new THREE.Mesh(new THREE.PlaneGeometry(900, 900),
  new THREE.MeshStandardMaterial({ color: '#1b2026', roughness: 0.95 }));
ground.rotation.x = -Math.PI / 2; ground.position.y = -0.12; ground.receiveShadow = true;
scene.add(ground);
const grid = new THREE.GridHelper(400, 200, '#2f3742', '#232a32');
grid.position.y = -0.11;
scene.add(grid);

const M = {
  slab: new THREE.MeshStandardMaterial({ color: '#7a838e', roughness: 0.8 }),
  wall: new THREE.MeshStandardMaterial({ color: '#4b535e', roughness: 0.85 }),
  glass: new THREE.MeshStandardMaterial({ color: '#9cc3e6', transparent: true, opacity: 0.07, depthWrite: false, side: THREE.DoubleSide }),
  frame: new THREE.MeshStandardMaterial({ color: '#8d96a1', roughness: 0.35, metalness: 0.8 }),
  door: new THREE.MeshStandardMaterial({ color: '#c9d0d8', roughness: 0.22, metalness: 0.9, transparent: true, opacity: 0.45, depthWrite: false }),
  floorIn: new THREE.MeshStandardMaterial({ color: '#3b3f45', roughness: 0.6 }),
  cabinGlass: new THREE.MeshStandardMaterial({ color: '#cfe3f5', transparent: true, opacity: 0.22, depthWrite: false }),
  roof: new THREE.MeshStandardMaterial({ color: '#3d4550', roughness: 0.7 }),
  head: new THREE.MeshStandardMaterial({ color: '#e9d7c3', roughness: 0.6 }),
};

function label(html, cls) {
  const el = document.createElement('div');
  el.className = cls; el.innerHTML = html;
  return new CSS2DObject(el);
}
function box(w, h, d, mat, x = 0, y = 0, z = 0, shadow = true) {
  const m = new THREE.Mesh(new THREE.BoxGeometry(w, h, d), mat);
  m.position.set(x, y, z); m.castShadow = shadow; m.receiveShadow = true;
  return m;
}

let building = null;
const cars = [], landing = [], people = [];
const shaftX = c => (c - (info.cars - 1) / 2) * SP;

function buildScene() {
  if (building) {
    scene.remove(building);
    building.traverse(o => { if (o.isCSS2DObject) o.element.remove(); });
  }
  cars.length = 0; landing.length = 0; people.length = 0;
  building = new THREE.Group();
  scene.add(building);
  const F = info.floors, C = info.cars, W = C * SP + 4.4, H = F * FH, zF = SD / 2;
  building.add(box(W, H + 0.4, 0.3, M.wall, 0, H / 2 - 0.2, -SD / 2 - 0.35));
  building.add(box(W, 1.6, SD + 0.8, M.roof, 0, H + 0.8, -0.1));
  for (let f = 0; f < F; f++) {
    const y = f * FH;
    building.add(box(W, 0.22, LD, M.slab, 0, y - 0.11, zF + LD / 2));
    for (let c = 0; c <= C; c++) building.add(box(SP - SW, 0.22, SD, M.slab, (c - C / 2) * SP, y - 0.11, 0));
    building.add(box(2.2, 0.22, SD, M.slab, -W / 2 + 1.1, y - 0.11, 0));
    building.add(box(2.2, 0.22, SD, M.slab, W / 2 - 1.1, y - 0.11, 0));
    const fl = label(f === 0 ? 'Z' : String(f), 'floor-label');
    fl.position.set(-W / 2 - 0.9, y + 1.2, zF + 0.4);
    building.add(fl);
    landing[f] = [];
    for (let c = 0; c < C; c++) {
      const x = shaftX(c);
      building.add(box(0.1, DH + 0.1, 0.12, M.frame, x - DW / 2 - 0.05, y + DH / 2, zF + 0.05, false));
      building.add(box(0.1, DH + 0.1, 0.12, M.frame, x + DW / 2 + 0.05, y + DH / 2, zF + 0.05, false));
      building.add(box(DW + 0.2, 0.1, 0.12, M.frame, x, y + DH + 0.05, zF + 0.05, false));
      const L = box(DW / 2, DH, 0.05, M.door, x - DW / 4, y + DH / 2, zF + 0.09, false);
      const R = box(DW / 2, DH, 0.05, M.door, x + DW / 4, y + DH / 2, zF + 0.09, false);
      building.add(L, R);
      landing[f][c] = { L, R, x };
    }
  }
  building.add(box(W, 0.22, LD, M.slab, 0, H - 0.11, zF + LD / 2));
  for (let c = 0; c < C; c++) {
    const shaft = new THREE.Mesh(new THREE.BoxGeometry(SW, H, SD), M.glass);
    shaft.position.set(shaftX(c), H / 2, 0);
    building.add(shaft);
    const edges = new THREE.LineSegments(new THREE.EdgesGeometry(shaft.geometry),
      new THREE.LineBasicMaterial({ color: '#5c6b7a', transparent: true, opacity: 0.5 }));
    edges.position.copy(shaft.position);
    building.add(edges);
  }
  for (let c = 0; c < C; c++) {
    const color = new THREE.Color(carColor(c));
    const body = new THREE.MeshStandardMaterial({ color, roughness: 0.38, metalness: 0.35 });
    const g = new THREE.Group();
    g.add(box(CW, 0.12, CD, M.floorIn, 0, 0.06, 0));
    g.add(box(CW, 0.14, CD, body, 0, CH - 0.07, 0));
    g.add(box(CW, CH, 0.06, body, 0, CH / 2, -CD / 2 + 0.03));
    for (const sx of [-1, 1]) {
      g.add(box(0.05, CH - 0.2, CD, M.cabinGlass, sx * (CW / 2 - 0.025), CH / 2, 0, false));
      g.add(box(0.09, CH, 0.09, body, sx * (CW / 2 - 0.045), CH / 2, CD / 2 - 0.045));
      g.add(box(0.09, CH, 0.09, body, sx * (CW / 2 - 0.045), CH / 2, -CD / 2 + 0.045));
    }
    const dm = new THREE.MeshStandardMaterial({ color: '#c3cad3', metalness: 0.85, roughness: 0.25 });
    const dL = box(DW / 2, DH - 0.05, 0.04, dm, -DW / 4, DH / 2, CD / 2 - 0.02, false);
    const dR = box(DW / 2, DH - 0.05, 0.04, dm, DW / 4, DH / 2, CD / 2 - 0.02, false);
    g.add(dL, dR);
    const badge = label('', 'car-badge');
    badge.position.set(0, CH + 0.7, 0.3);
    g.add(badge);
    g.position.set(shaftX(c), 0, 0);
    building.add(g);
    cars.push({ g, dL, dR, badge, pos: 0, target: 0, dir: 1, door: 0, flash: 0, flashKind: -1, seen: false });
  }
  // her düğüm için bir yolcu figürü (S-Ring'de düğüm başına en fazla bir bekleyen)
  const bodyGeo = new THREE.CapsuleGeometry(0.2, 0.8, 4, 10), headGeo = new THREE.SphereGeometry(0.17, 14, 12);
  for (let k = 0; k < info.nodes; k++) {
    const [f, d] = nodeFloorDir(k);
    const mat = new THREE.MeshStandardMaterial({ color: '#e8eaed', roughness: 0.55 });
    const grp = new THREE.Group();
    const b = new THREE.Mesh(bodyGeo, mat); b.position.y = 0.6; b.castShadow = true;
    const h = new THREE.Mesh(headGeo, M.head); h.position.y = 1.36; h.castShadow = true;
    grp.add(b, h);
    const x = d > 0 ? -W / 2 + 1.0 : W / 2 - 1.0;
    grp.position.set(x, f * FH, zF + 1.2);
    grp.visible = false;
    const lbl = label('', 'cust-label');
    lbl.position.set(0, 2.15, 0);
    grp.add(lbl);
    building.add(grp);
    people.push({ grp, mat, lbl });
  }
  // yön tabelaları
  const H2 = (F - 1) * FH;
  const up = label('▲ yukarı bekleyenler', 'floor-label'); up.position.set(-W / 2 + 1.0, H2 + FH * 0.95, zF + 1.2);
  const dn = label('▼ aşağı bekleyenler', 'floor-label'); dn.position.set(W / 2 - 1.0, H2 + FH * 0.95, zF + 1.2);
  building.add(up, dn);
  sun.position.set(W * 1.2 + 20, H + 30, LD + 40);
  sun.target.position.set(0, H / 2, 0);
  const s = Math.max(W, H) * 0.8 + 10;
  Object.assign(sun.shadow.camera, { left: -s, right: s, top: s, bottom: -s, near: 1, far: 500 });
  sun.shadow.camera.updateProjectionMatrix();
  setCamera('Genel', true);
}

function nodeFloorDir(k) {
  const n = info.floors;
  return k < n - 1 ? [k, 1] : [2 * n - 2 - k, -1];
}

// ---------------------------------------------------------------- kamera
const CAMS = ['Genel', 'Önden', 'Lobi', 'Yukarıdan'];
let camTween = null;
function freeArea() {
  const r = id => document.getElementById(id).getBoundingClientRect();
  return { W: innerWidth, H: innerHeight, x0: r('left').right, x1: r('right').left, y0: r('topbar').bottom, y1: r('legend').top };
}
function fitView() {
  const a = freeArea();
  camera.aspect = a.W / a.H;
  camera.setViewOffset(a.W, a.H, a.W / 2 - (a.x0 + a.x1) / 2, a.H / 2 - (a.y0 + a.y1) / 2, a.W, a.H);
  camera.updateProjectionMatrix();
}
function camPreset(name) {
  const H = info.floors * FH, W = info.cars * SP + 4;
  const a = freeArea();
  const frac = Math.max((a.y1 - a.y0) / a.H, 0.4);
  const fit = (H + 4) / (2 * Math.tan(THREE.MathUtils.degToRad(camera.fov / 2))) / frac;
  const wfit = (W + 4) / (2 * Math.tan(THREE.MathUtils.degToRad(camera.fov / 2))) / Math.max((a.x1 - a.x0) / a.W, 0.3) / camera.aspect;
  const dist = Math.max(fit * 1.02, wfit * 1.1) + 4;
  switch (name) {
    case 'Önden': return { p: [0, H * 0.5, dist], t: [0, H * 0.5, 0] };
    case 'Lobi': return { p: [W * 0.4, 3.6, 12 + W * 0.5], t: [0, 2.2, SD / 2] };
    case 'Yukarıdan': return { p: [dist * 0.3, H * 0.5 + dist * 0.6, dist * 0.8], t: [0, H * 0.5, 0] };
    default: return { p: [dist * 0.38, H * 0.56, dist * 0.93], t: [0, H * 0.48, 0] };
  }
}
function setCamera(name, instant = false) {
  fitView();
  const { p, t } = camPreset(name);
  const to = { p: new THREE.Vector3(...p), t: new THREE.Vector3(...t) };
  document.querySelectorAll('#cams .chip').forEach(b => b.classList.toggle('active', b.dataset.v === name));
  if (instant) { camera.position.copy(to.p); controls.target.copy(to.t); controls.update(); return; }
  camTween = { from: { p: camera.position.clone(), t: controls.target.clone() }, to, k: 0 };
}

// ---------------------------------------------------------------- arayüz
async function post(data) {
  await fetch('api/sring/control', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(data) });
  poll(true);
}
function mk(id, items, cls, onClick, fmt = x => x, title = () => '') {
  const host = document.getElementById(id);
  host.innerHTML = '';
  for (const it of items) {
    const b = document.createElement('button');
    b.className = cls; b.dataset.v = it; b.textContent = fmt(it); b.title = title(it);
    b.onclick = () => onClick(it);
    host.appendChild(b);
  }
}
function setActive(id, v) {
  document.querySelectorAll(`#${id} button`).forEach(b => b.classList.toggle('active', String(b.dataset.v) === String(v)));
}
let uiBuilt = false;
function buildUI() {
  const c = info.configs;
  mk('configs', Object.keys(c), 'chip', v => post({ config: v }), v => v,
    v => `${c[v][0]} kat · ${c[v][1]} asansör · p = ${c[v][2]}`);
  mk('scenarios', info.scenarios, 'opt', v => post({ scenario: v }));
  mk('policies', info.policies, 'opt', v => post({ policy: v }));
  mk('speeds', info.speeds, 'chip', v => post({ speed: v }), v => `${v}`);
  if (!uiBuilt) {
    mk('cams', CAMS, 'chip', v => setCamera(v));
    document.getElementById('btn-run').onclick = () => post({ action: 'toggle' });
    document.getElementById('btn-reset').onclick = () => post({ action: 'reset' });
    document.getElementById('btn-nsga').onclick = () => post({ action: 'nsga2' });
    document.getElementById('btn-lib').onclick = () => post({ action: 'library' });
    document.getElementById('btn-cancel').onclick = () => post({ action: 'cancel' });
    document.getElementById('libq').onchange = e => post({ lib_q: e.target.value / 100 });
    document.getElementById('pareto').addEventListener('click', onParetoClick);
    uiBuilt = true;
  }
  const carItems = Array.from({ length: info.cars }, (_, i) =>
    `<span class="item"><span class="swatch" style="background:${carColor(i)}"></span>A${i + 1}</span>`).join('');
  document.getElementById('legend').innerHTML = `${carItems}<span class="sep"></span>
    <span class="item">Yolcu rengi = kaç kez atlandı:</span>
    <span class="item"><span class="swatch" style="background:${skipColor(0)}"></span>0–1</span>
    <span class="item"><span class="swatch" style="background:${skipColor(2)}"></span>2–3</span>
    <span class="item"><span class="swatch" style="background:${skipColor(4)}"></span>4 (sınır)</span>
    <span class="item"><span class="swatch" style="background:${skipColor(5)}"></span>5+ kısıt ihlali</span>`;
  document.getElementById('buildinginfo').textContent =
    `S-Ring · ${info.config}: ${info.floors} kat, ${info.cars} asansör, p = ${info.p}, ${info.nodes} düğüm`;
  document.getElementById('cfginfo').textContent =
    `${info.config}: ${info.floors} kat · ${info.cars} asansör · p = ${info.p} · optimizasyon bütçesi ${info.budget.toLocaleString('tr-TR')} değerlendirme`;
}

// ---------------------------------------------------------------- grafikler
function canvasCtx(cv) {
  const dpr = devicePixelRatio || 1, w = cv.clientWidth, h = cv.clientHeight;
  if (cv.width !== Math.round(w * dpr)) { cv.width = Math.round(w * dpr); cv.height = Math.round(h * dpr); }
  const g = cv.getContext('2d');
  g.setTransform(dpr, 0, 0, dpr, 0, 0);
  g.clearRect(0, 0, w, h);
  return { g, w, h };
}
const niceMax = raw => { const m = Math.pow(10, Math.floor(Math.log10(raw))); return [1, 2, 2.5, 5, 10].map(k => k * m).find(v => v >= raw); };

let paretoGeom = null;
function drawPareto(s) {
  const { g, w, h } = canvasCtx(document.getElementById('pareto'));
  const front = s.front ? s.front.F : [];
  const live = s.job && s.job.running && s.job.config === s.config && s.job.scenario === s.scenario ? s.job.F : [];
  const cur = [s.metrics.f1, s.metrics.f2];
  const pts = [...front, ...live, ...(s.cycle > 50 ? [cur] : [])];
  const padL = 50, padB = 26, padT = 8, padR = 8;
  g.font = '10px ui-monospace, Menlo, monospace'; g.fillStyle = '#6b7480';
  if (!pts.length) {
    g.fillText('Cephe yok', w / 2 - 25, h / 2);
    paretoGeom = null;
    return;
  }
  let x0 = Math.min(...pts.map(p => p[0])), x1 = Math.max(...pts.map(p => p[0]));
  let y0 = Math.min(...pts.map(p => p[1])), y1 = Math.max(...pts.map(p => p[1]));
  const dx = Math.max(x1 - x0, 1e-3) * 0.12, dy = Math.max(y1 - y0, 1e-3) * 0.12;
  x0 = Math.max(0, x0 - dx); x1 += dx; y0 = Math.max(0, y0 - dy); y1 += dy;
  const X = v => padL + (v - x0) / (x1 - x0) * (w - padL - padR);
  const Y = v => h - padB - (v - y0) / (y1 - y0) * (h - padB - padT);
  g.strokeStyle = 'rgba(255,255,255,0.06)';
  for (let i = 0; i <= 3; i++) {
    const yv = y0 + (y1 - y0) * i / 3, xv = x0 + (x1 - x0) * i / 3;
    g.beginPath(); g.moveTo(padL, Y(yv)); g.lineTo(w - padR, Y(yv)); g.stroke();
    g.fillText(yv.toFixed(3), 14, Y(yv) + 3);
    g.fillText(xv.toFixed(3), Math.min(X(xv) - 14, w - 36), h - 12);
  }
  g.fillStyle = '#9aa3ad'; g.fillText('f1 → (bekleme)', w - 92, h - 1); g.save();
  g.translate(8, h - padB - 4); g.rotate(-Math.PI / 2); g.fillText('f2 → (durma)', 0, 0); g.restore();
  // canlı optimizasyon noktaları (gri)
  g.fillStyle = 'rgba(154,163,173,0.55)';
  live.forEach(p => { g.beginPath(); g.arc(X(p[0]), Y(p[1]), 2.5, 0, 7); g.fill(); });
  // cephe: basamak çizgisi + noktalar
  if (front.length) {
    g.strokeStyle = '#338ced'; g.lineWidth = 1.5; g.beginPath();
    front.forEach((p, i) => { if (!i) g.moveTo(X(p[0]), Y(p[1])); else { g.lineTo(X(p[0]), Y(front[i - 1][1])); g.lineTo(X(p[0]), Y(p[1])); } });
    g.stroke();
    front.forEach((p, i) => {
      const sel = s.policy === 'NSGA-II cephesinden' && i === s.front.selected;
      g.fillStyle = sel ? '#ffffff' : '#338ced';
      g.beginPath(); g.arc(X(p[0]), Y(p[1]), sel ? 5.5 : 3.5, 0, 7); g.fill();
      if (sel) { g.strokeStyle = '#338ced'; g.lineWidth = 2; g.stroke(); }
    });
  }
  // şu an çalışan politikanın canlı değeri
  if (s.cycle > 50) {
    g.strokeStyle = '#3ccf8e'; g.lineWidth = 2;
    g.beginPath(); g.arc(X(cur[0]), Y(cur[1]), 6, 0, 7); g.stroke();
    g.fillStyle = '#3ccf8e'; g.fillText('çalışan', X(cur[0]) + 8, Y(cur[1]) + 3);
  }
  paretoGeom = { X, Y, front };
  // test ve hata ayıklama için: i. cephe noktasının ekran konumu
  window.paretoPoint = i => { const r = document.getElementById('pareto').getBoundingClientRect(); return [r.left + X(front[i][0]), r.top + Y(front[i][1])]; };
}
function onParetoClick(e) {
  if (!paretoGeom || !paretoGeom.front.length) return;
  const r = e.target.getBoundingClientRect(), mx = e.clientX - r.left, my = e.clientY - r.top;
  let best = 0, bd = Infinity;
  paretoGeom.front.forEach((p, i) => {
    const d = Math.hypot(paretoGeom.X(p[0]) - mx, paretoGeom.Y(p[1]) - my);
    if (d < bd) { bd = d; best = i; }
  });
  if (bd < 60) post({ select: best });
}
function drawStrip(s) {
  const { g, w, h } = canvasCtx(document.getElementById('strip'));
  const X = c => c / info.cycles * w;
  g.font = '600 10px -apple-system, system-ui, sans-serif'; g.textBaseline = 'middle';
  info.segments.forEach(([a, b, t]) => {
    g.fillStyle = TYPE_COLORS[t] || '#3a414b';
    g.fillRect(X(a) + 1, 4, X(b) - X(a) - 2, h - 8);
    g.fillStyle = '#d7dce2';
    if (X(b) - X(a) > 34) g.fillText(t, X(a) + 6, h / 2);
  });
  const x = X(s.cycle);
  g.fillStyle = '#ffffff'; g.fillRect(x - 1, 0, 2, h);
}
function drawH1() {
  const { g, w, h } = canvasCtx(document.getElementById('chart-h1'));
  const padL = 32, padB = 4;
  if (history.length < 2) return;
  const ymax = niceMax(Math.max(0.02, ...history.map(p => p[1])) * 1.1);
  const X = c => padL + c / info.cycles * (w - padL - 4), Y = v => h - padB - v / ymax * (h - padB - 6);
  g.font = '10px ui-monospace, Menlo, monospace'; g.fillStyle = '#6b7480'; g.strokeStyle = 'rgba(255,255,255,0.06)';
  for (const v of [0, ymax / 2, ymax]) { g.beginPath(); g.moveTo(padL, Y(v)); g.lineTo(w, Y(v)); g.stroke(); g.fillText(v.toFixed(2), 2, Math.max(Y(v) + 3, 9)); }
  g.strokeStyle = '#338ced'; g.lineWidth = 1.8; g.beginPath();
  history.forEach(([c, v], i) => i ? g.lineTo(X(c), Y(v)) : g.moveTo(X(c), Y(v)));
  g.stroke();
}

// ---------------------------------------------------------------- veri
let polling = false;
async function poll(force = false) {
  if (polling && !force) return;
  polling = true;
  try {
    const s = await (await fetch(`api/sring/state?ev=${evFrom}&h=${histFrom}`)).json();
    if (s.version !== version) {
      const old = info;
      info = await (await fetch('api/sring/info')).json();
      buildUI();
      if (!old || old.floors !== info.floors || old.cars !== info.cars) buildScene();
      version = s.version; evFrom = 0; histFrom = 0; history = []; recentEvents.length = 0;
      cars.forEach(c => (c.seen = false));
      document.getElementById('loading').style.display = 'none';
      polling = false;
      return poll(true);
    }
    history.push(...s.history);
    histFrom = s.h_from + s.history.length;
    evFrom = s.ev_total;
    state = s;
    apply(s);
  } catch (e) {
    document.getElementById('loading').style.display = 'grid';
    document.getElementById('loading').textContent = 'Sunucuya bağlanılamıyor — terminalde "python gorsel3d.py" çalışıyor mu?';
  } finally { polling = false; }
}
setInterval(poll, 80);

const fmt = (v, d = 4) => Number(v).toFixed(d);
function apply(s) {
  document.getElementById('clock').textContent = `Çevrim ${Math.floor(s.cycle).toLocaleString('tr-TR')} / ${info.cycles.toLocaleString('tr-TR')}`;
  const st = document.getElementById('status');
  st.className = 'pill' + (s.status === 'Çalışıyor' ? ' run' : s.status === 'Bitti' ? ' done' : '');
  st.lastElementChild.textContent = s.status;
  document.querySelector('#daybar > div').style.width = `${(s.progress * 100).toFixed(1)}%`;
  const tp = document.getElementById('typepill');
  tp.textContent = s.type; tp.style.background = TYPE_COLORS[s.type] || '';
  document.getElementById('c-type').textContent = s.type;
  document.getElementById('btn-run').textContent = s.running ? 'Durdur' : (s.status === 'Bitti' ? 'Yeniden' : 'Başlat');
  setActive('configs', s.config); setActive('scenarios', s.scenario); setActive('policies', s.policy); setActive('speeds', s.speed);
  document.getElementById('policynote').textContent = s.message || '';
  const lp = document.getElementById('libpref');
  lp.style.display = s.policy === 'Politika kütüphanesi' && s.library_ready ? 'block' : 'none';
  if (document.activeElement !== document.getElementById('libq')) document.getElementById('libq').value = Math.round(s.lib_q * 100);

  const m = s.metrics;
  document.getElementById('k-f1').textContent = fmt(m.f1);
  document.getElementById('k-f2').textContent = fmt(m.f2);
  const ks = document.getElementById('k-skip');
  ks.textContent = m.max_skips; ks.className = 'value ' + (m.max_skips > 4 ? 'bad' : 'ok');
  const kv = document.getElementById('k-viol');
  kv.innerHTML = `${m.violation_pct.toFixed(2)}<small>%</small>`; kv.className = 'value ' + (m.violations > 0 ? 'bad' : '');
  document.getElementById('k-served').textContent = m.served.toLocaleString('tr-TR');
  document.getElementById('k-wait').innerHTML = `${m.waiting}<small>/ ${info.nodes}</small>`;
  const last = history.length ? history[history.length - 1][1] : 0;
  document.getElementById('c-h1').textContent = last.toFixed(3);

  // optimizasyon durumu
  const j = s.job, bar = document.getElementById('jobbar'), msg = document.getElementById('jobmsg');
  const busy = j && j.running;
  document.getElementById('btn-nsga').disabled = busy; document.getElementById('btn-lib').disabled = busy;
  document.getElementById('btn-cancel').style.display = busy ? 'block' : 'none';
  if (j) {
    bar.style.width = `${(j.progress * 100).toFixed(1)}%`;
    msg.textContent = busy
      ? `${j.kind === 'nsga2' ? 'NSGA-II' : 'Kütüphane'} · ${j.config} · ${j.evals.toLocaleString('tr-TR')} / ${j.budget.toLocaleString('tr-TR')} değerlendirme · ${j.elapsed.toFixed(0)} s${j.msg ? ' · ' + j.msg : ''}`
      : j.msg;
  }
  const hv = document.getElementById('hvinfo');
  if (s.front) {
    hv.innerHTML = `${s.front.F.length} çözüm · HV = <b>${s.front.hv.toFixed(3)}</b>` +
      (s.paper_hv != null ? ` · makale (Tablo 5, NSGA-II): ${s.paper_hv.toFixed(2)}` : ' · dinamik senaryo için optimize edildi') +
      `<br>Yeşil halka: şu an çalışan politikanın canlı (f1, f2) değeri.`;
  } else if (!busy) {
    hv.textContent = 'Henüz cephe yok. Soldan "NSGA-II ile Pareto cephesi bul".';
  } else {
    hv.textContent = 'Optimizasyon sürüyor: gri noktalar şu ana kadar bulunan uygun çözümler.';
  }
  drawPareto(s); drawStrip(s); drawH1();

  // asansörler
  const byId = new Map(s.cars.map(([id, node, floor, dir]) => [id, { floor, dir }]));
  cars.forEach((car, i) => {
    const c = byId.get(i);
    if (!c) return;
    car.target = c.floor; car.dir = c.dir;
    if (!car.seen) { car.pos = c.floor; car.seen = true; }
  });
  // olaylar: kapı ve rozet animasyonu + kayıt
  for (const [cyc, car, floor, dir, kind, sk] of s.events) {
    if (car >= 0 && cars[car]) {
      cars[car].flash = 0.7; cars[car].flashKind = kind;
      if (kind !== 0) cars[car].door = 1;
    }
    recentEvents.unshift({ cyc, car, floor, dir, kind, sk });
  }
  if (recentEvents.length > 5) recentEvents.length = 5;
  renderEvents();
  // yolcular
  const waiting = new Map(s.customers.map(([node, f, d, sk, age]) => [node, { sk, age }]));
  people.forEach((p, k) => {
    const w = waiting.get(k);
    p.grp.visible = !!w;
    // büyük binada kalabalık olmasın: etiket yalnızca 2+ kez atlanmış yolcularda
    p.lbl.visible = !!w && (info.floors <= 8 || w.sk >= 2);
    if (w) {
      p.mat.color.set(skipColor(w.sk));
      const [f, d] = nodeFloorDir(k);
      p.lbl.element.innerHTML = `${d > 0 ? '▲' : '▼'} ${w.sk} atlama · ${w.age} çevrim`;
      p.lbl.element.style.color = skipColor(w.sk);
      p.lbl.element.style.borderColor = w.sk >= 4 ? skipColor(w.sk) : '';
    }
  });
}
let lastEventsKey = null;
function renderEvents() {
  const key = JSON.stringify(recentEvents);
  if (key === lastEventsKey) return;          // değişmediyse yeniden çizme (belirme animasyonu baştan başlamasın)
  lastEventsKey = key;
  const txt = { 0: 'GEÇ', 1: 'DUR', 2: 'DUR (önü dolu)' }, cls = { 0: 'ev-skip', 1: 'ev-stop', 2: 'ev-forced' };
  document.getElementById('events').innerHTML = recentEvents.length ? recentEvents.map(e =>
    `<li class="${cls[e.kind]}"><time>${Math.floor(e.cyc)}</time><span class="swatch" style="background:${e.car >= 0 ? carColor(e.car) : '#666'}"></span>
     <span>A${e.car + 1} · ${e.floor === 0 ? 'Zemin' : 'Kat ' + e.floor} ${e.dir > 0 ? '▲' : '▼'}</span>
     <b>${txt[e.kind]}</b>${e.kind === 0 ? `<span>(${e.sk}. atlama)</span>` : ''}</li>`).join('')
    : '<li>Başlat\'a basınca her dur / geç kararı burada görünür.</li>';
}

// ---------------------------------------------------------------- animasyon
const clk = new THREE.Clock();
function animate() {
  requestAnimationFrame(animate);
  const dt = Math.min(clk.getDelta(), 0.1);
  if (camTween) {
    camTween.k = Math.min(camTween.k + dt / 0.9, 1);
    const e = 1 - Math.pow(1 - camTween.k, 3);
    camera.position.lerpVectors(camTween.from.p, camTween.to.p, e);
    controls.target.lerpVectors(camTween.from.t, camTween.to.t, e);
    if (camTween.k >= 1) camTween = null;
  }
  if (info && cars.length) {
    const a = 1 - Math.exp(-dt * 10);
    cars.forEach((car, c) => {
      car.pos += (car.target - car.pos) * a;
      car.g.position.y = car.pos * FH;
      car.flash = Math.max(0, car.flash - dt);
      car.door = Math.max(0, car.door - dt * 1.6);
      const open = Math.min(car.door * 1.6, 1) * (DW / 2 - 0.04);
      car.dL.position.x = -DW / 4 - open; car.dR.position.x = DW / 4 + open;
      const f = Math.round(car.pos);
      for (let ff = 0; ff < info.floors; ff++) {
        const ld = landing[ff][c], o = ff === f ? open : 0;
        ld.L.position.x = ld.x - DW / 4 - o; ld.R.position.x = ld.x + DW / 4 + o;
      }
      const act = car.flash > 0 ? (car.flashKind === 0 ? '<span class="act" style="color:#f2a600">GEÇ</span>' : '<span class="act" style="color:#3ccf8e">DUR</span>') : '';
      const html = `<span class="id" style="background:${carColor(c)}">A${c + 1}</span>${car.dir > 0 ? '▲' : '▼'} ${f === 0 ? 'Zemin' : 'Kat ' + f} ${act}`;
      if (car.badge.element.innerHTML !== html) car.badge.element.innerHTML = html;
      car.badge.element.classList.toggle('flash-stop', car.flash > 0 && car.flashKind !== 0);
      car.badge.element.classList.toggle('flash-skip', car.flash > 0 && car.flashKind === 0);
    });
  }
  controls.update();
  renderer.render(scene, camera);
  labelRenderer.render(scene, camera);
}
animate();
addEventListener('resize', () => {
  fitView();
  renderer.setSize(innerWidth, innerHeight);
  labelRenderer.setSize(innerWidth, innerHeight);
  if (state) apply(state);
});
addEventListener('keydown', e => {
  if (e.code === 'Space' && e.target === document.body) { e.preventDefault(); post({ action: 'toggle' }); }
});
poll(true);
