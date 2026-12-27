// 3D asansör simülasyonu görselleştirmesi (Three.js).
// Python sunucusundan (/api/state) durumu alır ve sahneyi çizer.
import * as THREE from 'three';
import { OrbitControls } from './vendor/OrbitControls.js';
import { CSS2DRenderer, CSS2DObject } from './vendor/CSS2DRenderer.js';
import { RoomEnvironment } from './vendor/RoomEnvironment.js';

// ---------------------------------------------------------------- sabitler
const CAR_COLORS = ['#338ced', '#e76624', '#00a888', '#d28e05', '#e24d8b', '#0aac23', '#9887ef', '#eb6263'];
const FH = 3.4;        // kat yüksekliği
const SP = 3.3;        // kuyu aralığı
const SW = 2.6;        // kuyu genişliği
const SD = 2.4;        // kuyu derinliği
const CW = 2.1, CH = 2.55, CD = 2.0;   // kabin
const DW = 1.5, DH = 2.3;              // kapı açıklığı
const LD = 3.8;        // lobi (bekleme alanı) derinliği
const MAXQ = 10;       // kat başına yön başına çizilen en fazla figür
const STATE_TR = { IDLE: 'boşta', MOVING: 'hareket', DOORS: 'kapı açık' };

let info = null, state = null, version = -1;
let histFrom = 0, history = [];
const events = [];

// ---------------------------------------------------------------- render kurulumu
const container = document.getElementById('scene');
const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
renderer.setSize(window.innerWidth, window.innerHeight);
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.0;
container.appendChild(renderer.domElement);

const labelRenderer = new CSS2DRenderer({ element: document.getElementById('labels') });
labelRenderer.setSize(window.innerWidth, window.innerHeight);

const scene = new THREE.Scene();
scene.background = new THREE.Color('#15191e');
scene.fog = new THREE.Fog('#15191e', 120, 320);
// stüdyo ortam ışığı: metal yüzeylerin gerçekçi yansıması için
const pmrem = new THREE.PMREMGenerator(renderer);
scene.environment = pmrem.fromScene(new RoomEnvironment(renderer), 0.04).texture;

const camera = new THREE.PerspectiveCamera(38, window.innerWidth / window.innerHeight, 0.1, 600);
const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.dampingFactor = 0.08;
controls.maxPolarAngle = Math.PI * 0.495;
controls.minDistance = 4;
controls.maxDistance = 220;

// ışıklar
scene.add(new THREE.HemisphereLight('#d6e2f0', '#3a342e', 0.7));
const sun = new THREE.DirectionalLight('#ffffff', 1.3);
sun.castShadow = true;
sun.shadow.mapSize.set(2048, 2048);
sun.shadow.bias = -0.0004;
scene.add(sun, sun.target);
const fill = new THREE.DirectionalLight('#9fb8ff', 0.35);
fill.position.set(-30, 20, -20);
scene.add(fill);

// zemin + Gazebo tarzı ızgara
const ground = new THREE.Mesh(new THREE.PlaneGeometry(600, 600),
  new THREE.MeshStandardMaterial({ color: '#1b2026', roughness: 0.95 }));
ground.rotation.x = -Math.PI / 2;
ground.position.y = -0.12;
ground.receiveShadow = true;
scene.add(ground);
const grid = new THREE.GridHelper(300, 150, '#2f3742', '#232a32');
grid.position.y = -0.11;
scene.add(grid);

// ---------------------------------------------------------------- malzemeler
const M = {
  slab: new THREE.MeshStandardMaterial({ color: '#7a838e', roughness: 0.8, metalness: 0.0 }),
  slabEdge: new THREE.MeshStandardMaterial({ color: '#a7b0ba', roughness: 0.5 }),
  wall: new THREE.MeshStandardMaterial({ color: '#4b535e', roughness: 0.85 }),
  glass: new THREE.MeshStandardMaterial({ color: '#9cc3e6', transparent: true, opacity: 0.07,
    roughness: 0.1, metalness: 0.0, depthWrite: false, side: THREE.DoubleSide }),
  frame: new THREE.MeshStandardMaterial({ color: '#8d96a1', roughness: 0.35, metalness: 0.8 }),
  door: new THREE.MeshStandardMaterial({ color: '#c9d0d8', roughness: 0.22, metalness: 0.9,
    transparent: true, opacity: 0.45, depthWrite: false }),
  cabin: new THREE.MeshStandardMaterial({ color: '#d4dae1', roughness: 0.3, metalness: 0.75 }),
  cabinGlass: new THREE.MeshStandardMaterial({ color: '#cfe3f5', transparent: true, opacity: 0.22,
    roughness: 0.05, depthWrite: false }),
  floorIn: new THREE.MeshStandardMaterial({ color: '#3b3f45', roughness: 0.6 }),
  cable: new THREE.MeshStandardMaterial({ color: '#20252b', roughness: 0.5, metalness: 0.6 }),
  roof: new THREE.MeshStandardMaterial({ color: '#3d4550', roughness: 0.7 }),
  person: new THREE.MeshStandardMaterial({ roughness: 0.55, metalness: 0.05 }),
};

// ---------------------------------------------------------------- sahne nesneleri
let building = null;
const cars = [];          // {group, doorL, doorR, light, badge, calls:[mesh], pos, door}
const landing = [];       // landing[f][c] = {L, R}
const hallLabels = [];    // hallLabels[f] = {up: CSS2DObject, down: ...}
let bodies = null, heads = null;
const tmpM = new THREE.Matrix4(), tmpC = new THREE.Color();

const shaftX = c => (c - (info.cars - 1) / 2) * SP;
const floorY = f => f * FH;

function label(html, cls) {
  const el = document.createElement('div');
  el.className = cls;
  el.innerHTML = html;
  return new CSS2DObject(el);
}

function box(w, h, d, mat, x = 0, y = 0, z = 0, shadow = true) {
  const m = new THREE.Mesh(new THREE.BoxGeometry(w, h, d), mat);
  m.position.set(x, y, z);
  m.castShadow = shadow; m.receiveShadow = true;
  return m;
}

function buildScene() {
  if (building) {
    scene.remove(building);
    building.traverse(o => { if (o.isCSS2DObject) o.element.remove(); });
  }
  cars.length = 0; landing.length = 0; hallLabels.length = 0;
  building = new THREE.Group();
  scene.add(building);

  const F = info.floors, C = info.cars;
  const width = C * SP + 2.4;
  const height = F * FH;
  const zFront = SD / 2;

  // arka duvar (kuyuların arkası)
  building.add(box(width, height + 0.4, 0.3, M.wall, 0, height / 2 - 0.2, -SD / 2 - 0.35));
  // makine dairesi
  building.add(box(width, 1.6, SD + 0.8, M.roof, 0, height + 0.8, -0.1));

  for (let f = 0; f < F; f++) {
    const y = floorY(f);
    // kat döşemesi (lobi) + ön kenar
    building.add(box(width, 0.22, LD, M.slab, 0, y - 0.11, zFront + LD / 2));
    building.add(box(width, 0.22, 0.12, M.slabEdge, 0, y - 0.11, zFront + LD + 0.06, false));
    // kuyular arası döşeme şeridi
    for (let c = 0; c <= C; c++) {
      const x = (c - C / 2) * SP;
      building.add(box(SP - SW, 0.22, SD, M.slab, x, y - 0.11, 0));
    }
    // kat etiketi
    const fl = label(f === 0 ? 'Z' : String(f), 'floor-label');
    fl.position.set(-width / 2 - 0.9, y + 1.2, zFront + 0.4);
    building.add(fl);

    landing[f] = [];
    for (let c = 0; c < C; c++) {
      const x = shaftX(c);
      // kapı çerçevesi
      const jambs = new THREE.Group();
      jambs.add(box(0.12, DH + 0.12, 0.14, M.frame, x - DW / 2 - 0.06, y + DH / 2, zFront + 0.05, false));
      jambs.add(box(0.12, DH + 0.12, 0.14, M.frame, x + DW / 2 + 0.06, y + DH / 2, zFront + 0.05, false));
      jambs.add(box(DW + 0.24, 0.12, 0.14, M.frame, x, y + DH + 0.06, zFront + 0.05, false));
      building.add(jambs);
      // kat kapıları (iki kanat)
      const L = box(DW / 2, DH, 0.05, M.door, x - DW / 4, y + DH / 2, zFront + 0.09, false);
      const R = box(DW / 2, DH, 0.05, M.door, x + DW / 4, y + DH / 2, zFront + 0.09, false);
      building.add(L, R);
      landing[f][c] = { L, R, x };
    }
    // salon çağrı etiketleri (▲ / ▼)
    hallLabels[f] = {};
    for (const d of ['up', 'down']) {
      const hl = label('', 'hall-label');
      hl.visible = false;
      building.add(hl);
      hallLabels[f][d] = hl;
    }
  }
  // en üst kat tavanı
  building.add(box(width, 0.22, LD, M.slab, 0, height - 0.11 + 0.0, zFront + LD / 2));

  // cam kuyular
  for (let c = 0; c < C; c++) {
    const x = shaftX(c);
    const shaft = new THREE.Mesh(new THREE.BoxGeometry(SW, height, SD), M.glass);
    shaft.position.set(x, height / 2, 0);
    building.add(shaft);
    const edges = new THREE.LineSegments(new THREE.EdgesGeometry(shaft.geometry),
      new THREE.LineBasicMaterial({ color: '#5c6b7a', transparent: true, opacity: 0.55 }));
    edges.position.copy(shaft.position);
    building.add(edges);
    // kılavuz raylar
    for (const sx of [-1, 1]) {
      building.add(box(0.08, height, 0.08, M.frame, x + sx * (CW / 2 + 0.12), height / 2, -0.2, false));
    }
  }

  // kabinler
  for (let c = 0; c < C; c++) {
    const color = new THREE.Color(CAR_COLORS[c]);
    const g = new THREE.Group();
    // taban, tavan, arka duvar (metal), yan duvarlar (cam)
    // kabin gövdesi kimlik renginde: hangi kutunun hangi asansör olduğu uzaktan bile okunur
    const body = new THREE.MeshStandardMaterial({ color, roughness: 0.38, metalness: 0.35 });
    g.add(box(CW, 0.12, CD, M.floorIn, 0, 0.06, 0));
    g.add(box(CW, 0.14, CD, body, 0, CH - 0.07, 0));
    g.add(box(CW, CH, 0.06, body, 0, CH / 2, -CD / 2 + 0.03));
    for (const sx of [-1, 1]) {
      const side = box(0.05, CH - 0.2, CD, M.cabinGlass, sx * (CW / 2 - 0.025), CH / 2, 0, false);
      g.add(side);
      g.add(box(0.09, CH, 0.09, body, sx * (CW / 2 - 0.045), CH / 2, CD / 2 - 0.045));
      g.add(box(0.09, CH, 0.09, body, sx * (CW / 2 - 0.045), CH / 2, -CD / 2 + 0.045));
    }
    // kimlik rengi bant + tavan ışığı
    const band = box(CW + 0.02, 0.16, CD + 0.02,
      new THREE.MeshStandardMaterial({ color, emissive: color, emissiveIntensity: 0.35, roughness: 0.4 }), 0, CH - 0.25, 0, false);
    g.add(band);
    const light = box(CW * 0.6, 0.06, CD * 0.5,
      new THREE.MeshStandardMaterial({ color, emissive: color, emissiveIntensity: 0.2 }), 0, CH + 0.03, 0, false);
    g.add(light);
    // kabin kapıları
    const doorMat = new THREE.MeshStandardMaterial({ color: '#c3cad3', metalness: 0.85, roughness: 0.25 });
    const doorL = box(DW / 2, DH - 0.05, 0.04, doorMat, -DW / 4, DH / 2, CD / 2 - 0.02, false);
    const doorR = box(DW / 2, DH - 0.05, 0.04, doorMat, DW / 4, DH / 2, CD / 2 - 0.02, false);
    g.add(doorL, doorR);
    // halat
    const cable = new THREE.Mesh(new THREE.CylinderGeometry(0.035, 0.035, 1, 6), M.cable);
    building.add(cable);
    // rozet
    const badge = label('', 'car-badge');
    badge.position.set(0, CH + 0.75, 0.3);
    g.add(badge);
    g.position.set(shaftX(c), 0, 0);
    building.add(g);

    // kabin içi hedef katları (sağ arka köşede parlayan noktalar)
    const calls = [];
    for (let f = 0; f < F; f++) {
      const dot = new THREE.Mesh(new THREE.SphereGeometry(0.13, 12, 10),
        new THREE.MeshStandardMaterial({ color, emissive: color, emissiveIntensity: 1.2 }));
      dot.position.set(shaftX(c) + SW / 2 - 0.22, floorY(f) + FH * 0.5, -SD / 2 + 0.25);
      dot.visible = false;
      building.add(dot);
      calls.push(dot);
    }
    cars.push({ group: g, doorL, doorR, band, light, badge, cable, calls, color,
      pos: 0, door: 0, target: 0, targetDoor: 0, state: 'IDLE', dir: 0, load: 0, initialized: false });
  }

  // insan figürleri (instanced)
  const maxPeople = F * 2 * MAXQ + C * (info.capacity + 2);
  const bodyGeo = new THREE.CapsuleGeometry(0.19, 0.78, 4, 10);
  const headGeo = new THREE.SphereGeometry(0.16, 14, 12);
  bodies = new THREE.InstancedMesh(bodyGeo, M.person, maxPeople);
  heads = new THREE.InstancedMesh(headGeo, new THREE.MeshStandardMaterial({ color: '#e9d7c3', roughness: 0.6 }), maxPeople);
  bodies.castShadow = true; heads.castShadow = true;
  bodies.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
  heads.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
  building.add(bodies, heads);

  // ışık ve gölge kutusu binaya göre
  sun.position.set(width * 1.2 + 20, height + 30, LD + 40);
  sun.target.position.set(0, height / 2, 0);
  const s = Math.max(width, height) * 0.8 + 10;
  Object.assign(sun.shadow.camera, { left: -s, right: s, top: s, bottom: -s, near: 1, far: 400 });
  sun.shadow.camera.updateProjectionMatrix();

  setCamera('Genel', true);
}

// ---------------------------------------------------------------- kamera
const CAMS = ['Genel', 'Önden', 'Lobi', 'Yukarıdan'];
let camTween = null;
function camPreset(name) {
  const H = info.floors * FH, W = info.cars * SP;
  const a = freeArea();
  const frac = Math.max((a.y1 - a.y0) / a.H, 0.4);            // ekranın sahneye kalan kısmı
  const fit = (H + 4) / (2 * Math.tan(THREE.MathUtils.degToRad(camera.fov / 2))) / frac;
  const dist = Math.max(fit * 1.02, W * 2.2) + 4;
  switch (name) {
    case 'Önden': return { p: [0, H * 0.5, dist], t: [0, H * 0.5, 0] };
    case 'Lobi': return { p: [W * 0.45, 3.6, 11 + W * 0.5], t: [0, 2.2, SD / 2] };
    case 'Yukarıdan': return { p: [dist * 0.3, H * 0.5 + dist * 0.6, dist * 0.8], t: [0, H * 0.5, 0] };
    default: return { p: [dist * 0.42, H * 0.56, dist * 0.92], t: [0, H * 0.48, 0] };
  }
}
function setCamera(name, instant = false) {
  fitView();
  const { p, t } = camPreset(name);
  const to = { p: new THREE.Vector3(...p), t: new THREE.Vector3(...t) };
  if (instant) {
    camera.position.copy(to.p); controls.target.copy(to.t); controls.update(); return;
  }
  camTween = { from: { p: camera.position.clone(), t: controls.target.clone() }, to, k: 0 };
  document.querySelectorAll('#cams .chip').forEach(b => b.classList.toggle('active', b.dataset.v === name));
}

// ---------------------------------------------------------------- UI
async function post(data) {
  await fetch('api/control', { method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(data) });
  poll(true);
}

function buildUI() {
  document.getElementById('buildinginfo').textContent =
    `${info.floors} kat · ${info.cars} asansör · ${info.capacity} kişi kapasite`;
  const mk = (id, items, cls, onClick, fmt = x => x) => {
    const host = document.getElementById(id);
    host.innerHTML = '';
    for (const it of items) {
      const b = document.createElement('button');
      b.className = cls; b.dataset.v = it; b.textContent = fmt(it);
      b.onclick = () => onClick(it);
      host.appendChild(b);
    }
  };
  mk('policies', info.policies, 'opt', v => post({ policy: v }));
  mk('scenarios', info.scenarios, 'opt', v => post({ scenario: v }));
  mk('speeds', info.speeds, 'chip', v => post({ speed: v }), v => `${v}×`);
  mk('cams', CAMS, 'chip', v => setCamera(v));
  document.querySelector('#cams .chip').classList.add('active');
  document.getElementById('btn-run').onclick = () => post({ action: 'toggle' });
  document.getElementById('btn-reset').onclick = () => post({ action: 'reset' });

  const legend = document.getElementById('legend');
  legend.innerHTML = info.policies.length ? '' : '';
  const carItems = Array.from({ length: info.cars }, (_, c) =>
    `<span class="item"><span class="swatch" style="background:${CAR_COLORS[c]}"></span>A${c + 1}</span>`).join('');
  legend.innerHTML = `${carItems}<span class="sep"></span>
    <span class="item"><span class="swatch" style="background:${CAR_COLORS[0]}"></span>Renkli figür: bu kişiyi alacak asansör</span>
    <span class="item"><span class="swatch" style="background:#e8eaed"></span>Beyaz figür: kabindeki yolcu</span>
    <span class="item">● Kuyudaki nokta: kabinin gideceği kat</span>
    <span class="item">▲▼ çağrı yönü</span>`;
}

function setActive(id, value) {
  document.querySelectorAll(`#${id} button`).forEach(b =>
    b.classList.toggle('active', String(b.dataset.v) === String(value)));
}

// ---------------------------------------------------------------- grafikler
function drawChart(canvas, points, opts) {
  const dpr = window.devicePixelRatio || 1;
  const w = canvas.clientWidth, h = canvas.clientHeight;
  if (canvas.width !== w * dpr) { canvas.width = w * dpr; canvas.height = h * dpr; }
  const g = canvas.getContext('2d');
  g.setTransform(dpr, 0, 0, dpr, 0, 0);
  g.clearRect(0, 0, w, h);
  const padL = 26, padB = 16, padT = 6, padR = 4;
  const x0 = info.t_start, x1 = info.t_end;
  const raw = Math.max(opts.minMax, ...points.map(p => p[1])) * 1.1;
  const mag = Math.pow(10, Math.floor(Math.log10(raw)));
  const ymax = [1, 2, 2.5, 5, 10].map(k => k * mag).find(v => v >= raw);
  const X = t => padL + (t - x0) / (x1 - x0) * (w - padL - padR);
  const Y = v => h - padB - v / ymax * (h - padB - padT);
  // ızgara + eksen yazıları
  g.font = '10px ui-monospace, Menlo, monospace';
  g.fillStyle = '#6b7480'; g.strokeStyle = 'rgba(255,255,255,0.06)'; g.lineWidth = 1;
  for (const v of [0, ymax / 2, ymax]) {
    const y = Y(v);
    g.beginPath(); g.moveTo(padL, y); g.lineTo(w - padR, y); g.stroke();
    g.fillText(Number.isInteger(v) ? v : v.toFixed(1), 2, Math.max(y + 3, 9));
  }
  const span = x1 - x0, step = span > 4 ? 2 : span > 1.5 ? 0.5 : 1 / 6;
  const first = Math.ceil(x0 / step - 1e-6);
  for (let i = first; i * step <= x1 + 1e-6; i++) {
    const t = i * step, x = X(t);
    if (x > w - padR - 26) continue;            // sağ kenara taşan etiketi atla
    g.fillText(clockStr(Math.round(t * 3600)).slice(0, 5), Math.max(x - 13, padL - 4), h - 3);
  }
  if (points.length > 1) {
    g.beginPath();
    points.forEach(([t, v], i) => i ? g.lineTo(X(t), Y(v)) : g.moveTo(X(t), Y(v)));
    if (opts.fill) {
      g.lineTo(X(points[points.length - 1][0]), Y(0)); g.lineTo(X(points[0][0]), Y(0)); g.closePath();
      g.fillStyle = opts.fill; g.fill();
      g.beginPath(); points.forEach(([t, v], i) => i ? g.lineTo(X(t), Y(v)) : g.moveTo(X(t), Y(v)));
    }
    g.strokeStyle = opts.color; g.lineWidth = 2; g.lineJoin = 'round'; g.stroke();
  }
  if (opts.now != null) {
    const x = X(opts.now);
    g.strokeStyle = '#eceef1'; g.lineWidth = 1; g.setLineDash([3, 3]);
    g.beginPath(); g.moveTo(x, padT); g.lineTo(x, h - padB); g.stroke(); g.setLineDash([]);
  }
}
const clockStr = s => {
  s = Math.floor(s) % 86400;
  const p = n => String(n).padStart(2, '0');
  return `${p(Math.floor(s / 3600))}:${p(Math.floor(s % 3600 / 60))}:${p(s % 60)}`;
};

// ---------------------------------------------------------------- veri akışı
let polling = false;
async function poll(force = false) {
  if (polling && !force) return;
  polling = true;
  try {
    const r = await fetch(`api/state?h=${histFrom}`);
    const s = await r.json();
    if (s.version !== version) {
      info = await (await fetch('api/info')).json();
      const rebuild = !building || building.userData.F !== info.floors || building.userData.C !== info.cars;
      if (rebuild) { buildUI(); buildScene(); building.userData = { F: info.floors, C: info.cars }; }
      version = s.version; histFrom = 0; history = []; events.length = 0;
      renderEvents();
      cars.forEach(c => (c.initialized = false));
      document.getElementById('loading').style.display = 'none';
      polling = false;
      return poll(true);
    }
    history.push(...s.history);
    histFrom = s.hist_from + s.history.length;
    state = s;
    applyState(s);
  } catch (e) {
    document.getElementById('loading').style.display = 'grid';
    document.getElementById('loading').textContent = 'Sunucuya bağlanılamıyor — terminalde "python gorsel3d.py" çalışıyor mu?';
  } finally {
    polling = false;
  }
}
setInterval(poll, 80);

function applyState(s) {
  // üst bar
  document.getElementById('clock').textContent = s.clock;
  const st = document.getElementById('status');
  st.className = 'pill' + (s.status === 'Çalışıyor' ? ' run' : s.status === 'Bitti' ? ' done' : '');
  st.lastElementChild.textContent = s.status;
  document.querySelector('#daybar > div').style.width = `${(s.progress * 100).toFixed(1)}%`;
  document.getElementById('tp-policy').textContent = s.policy;
  document.getElementById('tp-rate').textContent = `${s.metrics.rate} yolcu/dk`;
  document.getElementById('btn-run').textContent = s.running ? 'Durdur' : (s.status === 'Bitti' ? 'Yeniden' : 'Başlat');
  setActive('policies', s.policy); setActive('scenarios', s.scenario); setActive('speeds', s.speed);

  // ölçümler
  const m = s.metrics, set = (id, v, unit) =>
    (document.getElementById(id).innerHTML = `${v}<small>${unit}</small>`);
  set('k-avg', m.avg_wait.toFixed(1), 's'); set('k-max', m.max_wait, 's');
  set('k-wait', m.waiting_now, 'kişi'); set('k-ride', m.riding, 'kişi');
  set('k-done', m.delivered, 'kişi'); set('k-energy', m.energy_kwh.toFixed(2), 'kWh');
  document.getElementById('c-rate').textContent = `${m.rate} yolcu/dk`;
  const last = history.length ? history[history.length - 1][1] : 0;
  document.getElementById('c-wait').textContent = `${last.toFixed(1)} kişi`;
  drawChart(document.getElementById('chart-traffic'), info.traffic,
    { color: '#8a96a3', fill: 'rgba(138,150,163,0.16)', minMax: 5, now: s.t / 3600 });
  drawChart(document.getElementById('chart-wait'), history, { color: '#338ced', minMax: 4 });

  // kabin hedefleri
  s.cars.forEach((c, i) => {
    const car = cars[i];
    car.target = c.pos; car.targetDoor = c.door; car.state = c.state; car.dir = c.dir; car.load = c.load;
    if (!car.initialized) { car.pos = c.pos; car.door = c.door; car.initialized = true; }
    const calls = new Set(c.calls);
    car.calls.forEach((dot, f) => (dot.visible = calls.has(f)));
    const arrow = c.dir > 0 ? '▲' : c.dir < 0 ? '▼' : '•';
    car.badge.element.innerHTML =
      `<span class="id" style="background:${CAR_COLORS[i]}">A${i + 1}</span>${arrow} ${c.load}/${info.capacity}` +
      ` <span class="st">${STATE_TR[c.state]}</span>`;
  });

  // politikanın son kararları (sunucu kaydediyor, hiçbiri kaçmaz)
  events.length = 0;
  s.decisions.slice(0, 7).forEach(([t, f, d, car]) => events.push({ t, f, d, car }));
  renderEvents();
  updatePeople(s);
}

let lastEventsKey = '';
function renderEvents() {
  const ul = document.getElementById('events');
  const key = JSON.stringify(events);
  if (key === lastEventsKey) return;     // değişmediyse yeniden çizme (animasyon tekrarlanmasın)
  lastEventsKey = key;
  ul.innerHTML = events.length ? events.map(e =>
    `<li><time>${e.t}</time><span>${e.f === 0 ? 'Zemin' : 'Kat ' + e.f} ${e.d > 0 ? '▲' : '▼'}</span>
     <span>→</span><span class="swatch" style="background:${CAR_COLORS[e.car]}"></span><b>A${e.car + 1}</b></li>`).join('')
    : '<li>Henüz karar yok — Başlat\'a bas.</li>';
}

// ---------------------------------------------------------------- figürler
function placePerson(i, x, y, z, color, scale = 1) {
  tmpM.makeScale(scale, scale, scale);
  tmpM.setPosition(x, y + 0.58 * scale, z);
  bodies.setMatrixAt(i, tmpM);
  tmpM.setPosition(x, y + 1.32 * scale, z);
  heads.setMatrixAt(i, tmpM);
  bodies.setColorAt(i, tmpC.set(color));
}

function updatePeople(s) {
  if (!bodies) return;
  let n = 0;
  const F = info.floors, zFront = SD / 2;
  const assigned = new Map(s.hall.map(([f, d, car]) => [`${f},${d}`, car]));
  for (let f = 0; f < F; f++) {
    for (const [di, d, key] of [[0, 1, 'up'], [1, -1, 'down']]) {
      const count = s.waiting[f][di];
      const lbl = hallLabels[f][key];
      const car = assigned.has(`${f},${d}`) ? assigned.get(`${f},${d}`) : -1;
      const x0 = car >= 0 ? shaftX(car) : 0;
      const side = d > 0 ? -1 : 1;
      const color = car >= 0 ? CAR_COLORS[car] : '#f2f2f2';
      const shown = Math.min(count, MAXQ);
      for (let i = 0; i < shown; i++) {
        const col = i % 2, row = Math.floor(i / 2);
        placePerson(n++, x0 + side * (0.45 + col * 0.52), floorY(f), zFront + 1.0 + row * 0.62, color);
      }
      lbl.visible = count > 0;
      if (count > 0) {
        lbl.position.set(x0 + side * 0.72, floorY(f) + 2.25, zFront + 1.0);
        const target = car >= 0 ? `→ A${car + 1}` : '→ ?';
        lbl.element.innerHTML = `${d > 0 ? '▲' : '▼'} ${count} ${target}`;
        lbl.element.style.borderColor = color;
        lbl.element.style.color = color;
        lbl.element.classList.toggle('hot', count >= 6);
      }
    }
  }
  // kabindeki yolcular: konumları animate() içinde güncellenir
  bodies.userData.waitingCount = n;
  bodies.count = heads.count = n;
  bodies.instanceMatrix.needsUpdate = heads.instanceMatrix.needsUpdate = true;
  if (bodies.instanceColor) bodies.instanceColor.needsUpdate = true;
}

function updateRiders() {
  if (!bodies || !state) return;
  let n = bodies.userData.waitingCount || 0;
  cars.forEach(car => {
    const k = Math.min(car.load, info.capacity);
    const x0 = car.group.position.x, y = car.group.position.y + 0.12;
    for (let i = 0; i < k; i++) {
      const col = i % 4, row = Math.floor(i / 4);
      placePerson(n++, x0 - 0.66 + col * 0.44, y, -0.62 + row * 0.42, '#e8eaed', 0.82);
    }
  });
  bodies.count = heads.count = n;
  bodies.instanceMatrix.needsUpdate = heads.instanceMatrix.needsUpdate = true;
  if (bodies.instanceColor) bodies.instanceColor.needsUpdate = true;
}

// ---------------------------------------------------------------- animasyon
const clock = new THREE.Clock();
function animate() {
  requestAnimationFrame(animate);
  const dt = Math.min(clock.getDelta(), 0.1);
  if (camTween) {
    camTween.k = Math.min(camTween.k + dt / 0.9, 1);
    const e = 1 - Math.pow(1 - camTween.k, 3);
    camera.position.lerpVectors(camTween.from.p, camTween.to.p, e);
    controls.target.lerpVectors(camTween.from.t, camTween.to.t, e);
    if (camTween.k >= 1) camTween = null;
  }
  if (info && cars.length) {
    const a = 1 - Math.exp(-dt * 12);
    const H = info.floors * FH;
    cars.forEach((car, c) => {
      car.pos += (car.target - car.pos) * a;
      car.door += (car.targetDoor - car.door) * a;
      const y = car.pos * FH;
      car.group.position.y = y;
      const open = car.door * (DW / 2 - 0.04);
      car.doorL.position.x = -DW / 4 - open;
      car.doorR.position.x = DW / 4 + open;
      // kat kapıları: kabin o kattaysa onunla birlikte açılır
      const f = Math.round(car.pos);
      for (let ff = 0; ff < info.floors; ff++) {
        const ld = landing[ff][c];
        const o = (ff === f && Math.abs(car.pos - f) < 0.05) ? open : 0;
        ld.L.position.x = ld.x - DW / 4 - o;
        ld.R.position.x = ld.x + DW / 4 + o;
      }
      // halat: kabin tavanından makine dairesine
      const top = H + 0.1, bottom = y + CH;
      car.cable.scale.y = Math.max(top - bottom, 0.01);
      car.cable.position.set(car.group.position.x, (top + bottom) / 2, 0);
      // hareket ederken tavan ışığı parlar
      car.light.material.emissiveIntensity = car.state === 'MOVING' ? 1.6 : car.state === 'DOORS' ? 0.9 : 0.15;
    });
    updateRiders();
  }
  controls.update();
  renderer.render(scene, camera);
  labelRenderer.render(scene, camera);
}
animate();

// paneller arasındaki boş alan (sahnenin görüneceği bölge)
function freeArea() {
  const W = window.innerWidth, H = window.innerHeight;
  const r = id => document.getElementById(id).getBoundingClientRect();
  return { W, H, x0: r('left').right, x1: r('right').left, y0: r('topbar').bottom, y1: r('legend').top };
}
function fitView() {
  const a = freeArea();
  camera.aspect = a.W / a.H;
  // sahneyi paneller arasındaki boşluğun ortasına kaydır
  camera.setViewOffset(a.W, a.H, a.W / 2 - (a.x0 + a.x1) / 2, a.H / 2 - (a.y0 + a.y1) / 2, a.W, a.H);
  camera.updateProjectionMatrix();
}
window.addEventListener('resize', () => {
  fitView();
  renderer.setSize(window.innerWidth, window.innerHeight);
  labelRenderer.setSize(window.innerWidth, window.innerHeight);
  if (state) applyState(state);
});
window.addEventListener('keydown', e => {
  if (e.code === 'Space' && e.target === document.body) { e.preventDefault(); post({ action: 'toggle' }); }
});
poll(true);
