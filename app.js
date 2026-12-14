import { FilesetResolver, HandLandmarker } from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/vision_bundle.mjs";

const META = {
  classes: 24, clips: 455, train: 315, val: 67, test: 73,
  epochs: 150, trainAcc: 1.0, valAcc: 0.9254, testAcc: 0.8904
};

const T = 18, DIM = 128;
const $ = (id) => document.getElementById(id);

let model = null, landmarker = null, classes = [];
let buffers = { live: [], practice: [] };
let lastPred = { live: null, practice: null };
let rafId = null, lastVideoTime = -1, fpsAvg = 0, frameCount = 0, tPrev = 0;

/* ---------- weights ---------- */
function b64ToF32(s) {
  const bin = atob(s), len = bin.length, bytes = new Uint8Array(len);
  for (let i = 0; i < len; i++) bytes[i] = bin.charCodeAt(i);
  return new Float32Array(bytes.buffer);
}

async function loadModel() {
  const res = await fetch("models/model.json");
  const raw = await res.json();
  classes = raw.classes;
  const W = {};
  for (const k in raw.weights) W[k] = b64ToF32(raw.weights[k]);
  model = { W, demo: raw.demo.map(d => ({ label: d.label, seq: b64ToF32(d.seq) })) };
  buildSamples();
  renderStats();
}

/* ---------- inference ---------- */
function conv1d(x, w, b, C, Tn, O) {
  const xp = new Float32Array(C * (Tn + 2));
  for (let c = 0; c < C; c++) {
    const src = c * Tn, dst = c * (Tn + 2) + 1;
    xp.set(x.subarray(src, src + Tn), dst);
  }
  const y = new Float32Array(O * Tn);
  for (let o = 0; o < O; o++) {
    const wo = o * C * 3, bo = b[o];
    for (let t = 0; t < Tn; t++) {
      let s = bo;
      for (let c = 0; c < C; c++) {
        const base = c * (Tn + 2) + t, wi = wo + c * 3;
        s += w[wi] * xp[base] + w[wi + 1] * xp[base + 1] + w[wi + 2] * xp[base + 2];
      }
      y[o * Tn + t] = s > 0 ? s : 0;
    }
  }
  return y;
}

function forward(seq) {
  // seq: Float32Array(T*DIM) row-major (t, dim) -> transpose to (dim, t)
  const x = new Float32Array(DIM * T);
  for (let t = 0; t < T; t++) for (let d = 0; d < DIM; d++) x[d * T + t] = seq[t * DIM + d];
  const W = model.W;
  let h = conv1d(x, W.c1, W.b1, 128, T, 96);
  h = conv1d(h, W.c2, W.b2, 96, T, 96);
  h = conv1d(h, W.c3, W.b3, 96, T, 128);
  const feat = new Float32Array(256);
  for (let o = 0; o < 128; o++) {
    let s = 0, m = -Infinity;
    for (let t = 0; t < T; t++) { const v = h[o * T + t]; s += v; if (v > m) m = v; }
    feat[o] = s / T; feat[128 + o] = m;
  }
  const logits = new Float32Array(classes.length);
  for (let o = 0; o < classes.length; o++) {
    let s = W.fc_b[o];
    const wo = o * 256;
    for (let i = 0; i < 256; i++) s += W.fc_w[wo + i] * feat[i];
    logits[o] = s;
  }
  let mx = -Infinity;
  for (const v of logits) if (v > mx) mx = v;
  let sum = 0;
  const p = new Float32Array(logits.length);
  for (let i = 0; i < logits.length; i++) { p[i] = Math.exp(logits[i] - mx); sum += p[i]; }
  for (let i = 0; i < p.length; i++) p[i] /= sum;
  const order = [...p.keys()].sort((a, b) => p[b] - p[a]);
  return { probs: p, top: order.slice(0, 3).map(i => ({ label: classes[i], p: p[i] })) };
}

/* ---------- landmarks -> features ---------- */
function handFeatures(lm) {
  const n = lm.length, pts = new Float32Array(n * 3);
  const wx = lm[0].x, wy = lm[0].y, wz = lm[0].z;
  let mx = 1e-6;
  for (let i = 0; i < n; i++) {
    pts[i * 3] = lm[i].x - wx; pts[i * 3 + 1] = lm[i].y - wy; pts[i * 3 + 2] = lm[i].z - wz;
  }
  for (let i = 0; i < pts.length; i++) { const a = Math.abs(pts[i]); if (a > mx) mx = a; }
  let cx = 0;
  for (let i = 0; i < n; i++) { pts[i * 3] /= mx; pts[i * 3 + 1] /= mx; pts[i * 3 + 2] /= mx; cx += pts[i * 3]; }
  return { pts, cx: cx / n };
}

function frameFeature(result) {
  const out = new Float32Array(DIM);
  const hands = (result.handLandmarks || []).map(handFeatures).sort((a, b) => a.cx - b.cx);
  for (let i = 0; i < Math.min(2, hands.length); i++) {
    out.set(hands[i].pts, i * 63);
    out[126 + i] = 1;
  }
  return out;
}

/* ---------- drawing ---------- */
const CONN = [[0,1],[1,2],[2,3],[3,4],[0,5],[5,6],[6,7],[7,8],[5,9],[9,10],[10,11],[11,12],
  [9,13],[13,14],[14,15],[15,16],[13,17],[17,18],[18,19],[19,20],[0,17]];

function drawHands(canvas, video, result) {
  const ctx = canvas.getContext("2d");
  canvas.width = video.videoWidth || 640; canvas.height = video.videoHeight || 480;
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  if (!result || !result.handLandmarks) return;
  const w = canvas.width, h = canvas.height;
  ctx.strokeStyle = "rgba(233,161,59,.85)"; ctx.lineWidth = 3;
  ctx.fillStyle = "rgba(242,237,227,.95)";
  for (const lm of result.handLandmarks) {
    for (const [a, b] of CONN) {
      ctx.beginPath(); ctx.moveTo(lm[a].x * w, lm[a].y * h); ctx.lineTo(lm[b].x * w, lm[b].y * h); ctx.stroke();
    }
    for (const p of lm) { ctx.beginPath(); ctx.arc(p.x * w, p.y * h, 3.2, 0, Math.PI * 2); ctx.fill(); }
  }
}

/* ---------- ui ---------- */
function setStatus(text) { $("statusText").textContent = text; }

function showPrediction(view, res) {
  if (view === "live") {
    const top = res.top[0];
    const w = $("signWord");
    w.classList.remove("is-idle");
    w.textContent = top.label.replace(/_/g, " ");
    $("confFill").style.width = Math.round(top.p * 100) + "%";
    $("confNum").textContent = Math.round(top.p * 100) + "%";
    $("alts").innerHTML = res.top.map(t =>
      `<li><b>${t.label.replace(/_/g, " ")}</b><span>${(t.p * 100).toFixed(1)}%</span></li>`).join("");
  }
}

function renderStats() {
  const pct = (v) => (v * 100).toFixed(1) + "%";
  const items = [
    [pct(META.testAcc), "held-out accuracy"],
    [META.classes, "signs"],
    [META.clips, "clips"],
    [META.epochs, "epochs"],
    [pct(META.trainAcc), "train accuracy"],
    [pct(META.valAcc), "validation accuracy"]
  ];
  $("stats").innerHTML = items.map(([v, l]) => `<div class="stat"><b>${v}</b><span>${l}</span></div>`).join("");
  $("source").textContent = `Split: ${META.train} train / ${META.val} validation / ${META.test} held-out clips, stratified by sign. ` +
    `Trained on one CPU, ${META.epochs} epochs. Landmark extraction by MediaPipe Hand Landmarker; classifier trained from scratch.`;
}

function buildSamples() {
  const box = $("sampleChips");
  box.innerHTML = "";
  for (const d of model.demo) {
    const b = document.createElement("button");
    b.className = "chip";
    b.textContent = d.label.replace(/_/g, " ");
    b.addEventListener("click", () => {
      const res = forward(d.seq);
      showPrediction("live", res);
      $("liveHint").textContent = `Recorded clip of "${d.label.replace(/_/g, " ")}" — model says "${res.top[0].label.replace(/_/g, " ")}".`;
      $("recBadge").classList.remove("is-on");
    });
    box.appendChild(b);
  }
}

/* ---------- camera ---------- */
async function initLandmarker() {
  const fileset = await FilesetResolver.forVisionTasks(
    "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm");
  landmarker = await HandLandmarker.createFromOptions(fileset, {
    baseOptions: { modelAssetPath: "models/hand_landmarker.task", delegate: "GPU" },
    runningMode: "VIDEO", numHands: 2,
    minHandDetectionConfidence: 0.4, minHandPresenceConfidence: 0.4, minTrackingConfidence: 0.4
  });
}

async function startCamera(which) {
  const video = which === "live" ? $("cam") : $("cam2");
  const stream = await navigator.mediaDevices.getUserMedia({ video: { width: 1280, height: 720, facingMode: "user" }, audio: false });
  video.srcObject = stream;
  await video.play();
  (which === "live" ? $("frameEmpty") : $("frameEmpty2")).classList.add("is-hidden");
  if (which === "live") {
    $("recBadge").classList.add("is-on");
    $("liveHint").textContent = "Sign, and hold the shape for a second.";
  } else {
    $("capture").disabled = false;
    $("capture").textContent = "Capture this sign";
  }
  if (!landmarker) await initLandmarker();
  loop(which);
}

function loop(which) {
  const video = which === "live" ? $("cam") : $("cam2");
  const canvas = which === "live" ? $("overlay") : $("overlay2");
  const tick = () => {
    if (video.readyState >= 2 && video.currentTime !== lastVideoTime) {
      lastVideoTime = video.currentTime;
      const res = landmarker.detectForVideo(video, performance.now());
      drawHands(canvas, video, res);
      const f = frameFeature(res);
      const buf = buffers[which];
      buf.push(f);
      if (buf.length > T) buf.shift();
      const hands = (res.handLandmarks || []).length;
      const hs = which === "live" ? $("handState") : $("handState2");
      hs.textContent = hands === 0 ? "no hands" : hands + (hands > 1 ? " hands" : " hand");
      if (which === "live" && buf.length === T) {
        const now = performance.now();
        if (now - tPrev > 140) {
          tPrev = now;
          const flat = new Float32Array(T * DIM);
          for (let i = 0; i < T; i++) flat.set(buf[i], i * DIM);
          showPrediction("live", forward(flat));
          frameCount++;
          const dt = now - (fpsAvg || now - 100);
          fpsAvg = now;
          $("fps").textContent = "client-side inference";
        }
      }
    }
    rafId = requestAnimationFrame(tick);
  };
  cancelAnimationFrame(rafId);
  tick();
}

/* ---------- practice ---------- */
const state = { target: null, attempts: 0, correct: 0, streak: 0, best: 0, busy: false };

function newTarget() {
  const pool = classes.filter(c => c !== state.target);
  state.target = pool[Math.floor(Math.random() * pool.length)];
  $("targetWord").textContent = state.target.replace(/_/g, " ");
  $("verdict").className = "verdict";
  $("verdict").textContent = "Hold the sign for a moment when you are ready.";
}

async function capture() {
  if (state.busy || !landmarker) return;
  state.busy = true;
  const btn = $("capture");
  btn.disabled = true;
  for (const n of ["3", "2", "1"]) {
    $("countdown").textContent = n;
    $("countdown").classList.add("is-on");
    await new Promise(r => setTimeout(r, 420));
  }
  $("countdown").classList.remove("is-on");
  const frames = [];
  const video = $("cam2");
  await new Promise((resolve) => {
    const grab = () => {
      if (video.readyState >= 2) {
        const res = landmarker.detectForVideo(video, performance.now());
        frames.push(frameFeature(res));
      }
      if (frames.length >= T) resolve(); else requestAnimationFrame(grab);
    };
    grab();
  });
  const flat = new Float32Array(T * DIM);
  for (let i = 0; i < T; i++) flat.set(frames[i], i * DIM);
  scoreFlat(flat);
  state.busy = false;
  btn.disabled = false;
  setTimeout(newTarget, 1600);
}

function scoreFlat(flat) {
  const res = forward(flat);
  const pTarget = res.probs[classes.indexOf(state.target)];
  const guess = res.top[0];
  const hit = guess.label === state.target || pTarget > 0.5;
  state.attempts++;
  if (hit) { state.correct++; state.streak++; } else { state.streak = 0; }
  state.best = Math.max(state.best, state.streak);
  $("lastScore").textContent = Math.round(Math.max(pTarget, hit ? guess.p : pTarget) * 100) + "%";
  $("streak").textContent = state.streak;
  $("accuracy").textContent = Math.round((state.correct / state.attempts) * 100) + "%";
  $("verdict").className = "verdict " + (hit ? "good" : "bad");
  $("verdict").textContent = hit
    ? `Correct. The model read "${guess.label.replace(/_/g, " ")}" at ${Math.round(guess.p * 100)}% confidence.`
    : `Not this time. It read "${guess.label.replace(/_/g, " ")}" (${Math.round(guess.p * 100)}%), with ${Math.round(pTarget * 100)}% on "${state.target.replace(/_/g, " ")}". Try a bigger, slower sign.`;
}

/* ---------- boot ---------- */
document.querySelectorAll(".tab").forEach(tab => {
  tab.addEventListener("click", () => {
    document.querySelectorAll(".tab").forEach(t => t.classList.toggle("is-active", t === tab));
    document.querySelectorAll(".view").forEach(v => v.classList.toggle("is-active", v.id === "view-" + tab.dataset.view));
  });
});
$("startCam").addEventListener("click", () => startCamera("live").catch(err => {
  setStatus("camera blocked");
  $("liveHint").textContent = "Camera permission was refused. The recorded clips below still run the model end to end.";
}));
$("startCam2").addEventListener("click", () => startCamera("practice").catch(() => {
  $("verdict").textContent = "Camera permission was refused, so practice mode needs a browser that allows the camera.";
}));
$("capture").addEventListener("click", capture);
$("skip").addEventListener("click", newTarget);
$("demoAttempt").addEventListener("click", () => {
  const d = model.demo.find(x => x.label === state.target) || model.demo[0];
  scoreFlat(d.seq);
});

(async () => {
  try {
    await loadModel();
    $("signWord").classList.add("is-idle");
    $("signWord").textContent = "Ready when you are";
    setStatus("model ready");
    newTarget();
  } catch (e) {
    setStatus("model failed");
    console.error(e);
  }
})();
