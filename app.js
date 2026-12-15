import { FilesetResolver, HandLandmarker } from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/vision_bundle.mjs";

const META = {
  classes: 24, clips: 455, train: 315, val: 67, test: 73,
  epochs: 150, trainAcc: 1.0, valAcc: 0.9254, testAcc: 0.8904
};

const T = 18, DIM = 128;
// The model was trained on 18 frames sampled evenly across a whole ~2.5s clip. The live
// path has to feed it the same shape of input: 18 samples spread over the last couple of
// seconds of video, not 18 consecutive frames (which cover well under a second and read
// as the wrong sign).
const WINDOW_MS = 2200, MIN_MS = 1400, MOTION_MIN = 0.02, INFER_MS = 110;
const $ = (id) => document.getElementById(id);

let model = null, landmarker = null, classes = [];
const lastFeat = {};

// MediaPipe's HandLandmarkerResult exposes `landmarks` / `handedness`; normalise so the
// rest of the pipeline always sees `handLandmarks` / `handedness`.
const work = document.createElement("canvas");
work.width = 480; work.height = 270;
const wctx = work.getContext("2d");

function workFrame(video) {
  // fit the frame inside 480x270 without stretching it. Training clips were 16:9 and
  // resized to exactly this size, so a 16:9 camera fills it and a 4:3 camera gets bars
  // rather than a squashed hand.
  const vw = video.videoWidth || 640, vh = video.videoHeight || 480;
  const sc = Math.min(480 / vw, 270 / vh);
  const w = Math.round(vw * sc), h = Math.round(vh * sc);
  if (w !== 480 || h !== 270) { wctx.fillStyle = "#000"; wctx.fillRect(0, 0, 480, 270); }
  wctx.drawImage(video, Math.round((480 - w) / 2), Math.round((270 - h) / 2), w, h);
  return work;
}

function detect(source, ts) {
  const r = landmarker.detectForVideo(source, ts) || {};
  const out = { handLandmarks: r.landmarks || r.handLandmarks || [], handedness: r.handedness || r.handednesses || [] };
  // features must come from the coordinates in the image the model saw (the crop),
  // before remap() rewrites x/y into video space
  out.feat = frameFeature(out);
  return out;
}
let buffers = { live: [], practice: [] };

/* ---------- debug readout: add ?debug=1 to the URL, or press d ---------- */
let DEBUG = /[?&]debug=1/.test(location.search);
let dbgEl = null, dbgT = 0;
const frameTimes = [];
let lastTop2 = null, lastMotion = 0, lastSpan = 0, lastBufLen = 0, lastHands = 0;
function debugPanel() {
  if (!dbgEl) {
    dbgEl = document.createElement("pre");
    dbgEl.id = "debug";
    dbgEl.style.cssText = "position:fixed;left:10px;bottom:10px;z-index:99;margin:0;padding:10px 12px;" +
      "background:rgba(12,14,16,.93);color:#cfe3cf;font:12px/1.55 ui-monospace,SFMono-Regular,Menlo,monospace;" +
      "border:1px solid rgba(255,255,255,.16);border-radius:8px;white-space:pre;pointer-events:none";
    document.body.appendChild(dbgEl);
  }
  dbgEl.style.display = DEBUG ? "block" : "none";
  return dbgEl;
}
function fpsNow() {
  const now = performance.now();
  while (frameTimes.length && now - frameTimes[0] > 1000) frameTimes.shift();
  return frameTimes.length;
}
function debugRender(video) {
  if (!DEBUG || !video) return;
  const el = debugPanel(), now = performance.now();
  if (now - dbgT < 200) return;
  dbgT = now;
  const vw = video.videoWidth || 0, vh = video.videoHeight || 0;
  const ratio = vw && vh ? vw / vh : 0;
  const shape = ratio ? (Math.abs(ratio - 16 / 9) < 0.02 ? "16:9" : Math.abs(ratio - 4 / 3) < 0.03 ? "4:3 (letterboxed)" : ratio.toFixed(2) + ":1 (letterboxed)") : "no signal";
  const fill = Math.min(100, Math.round(100 * lastSpan / WINDOW_MS));
  const t2 = lastTop2 ? lastTop2.map((x) => x.label.replace(/_/g, " ") + " " + (x.p * 100).toFixed(0) + "%").join("   ") : "-";
  el.textContent =
    "fps      " + fpsNow() + "  (camera " + vw + "x" + vh + ", " + shape + ")\n" +
    "buffer   " + lastBufLen + " frames, " + (lastSpan / 1000).toFixed(2) + "s of " + (WINDOW_MS / 1000).toFixed(1) + "s  " + fill + "%\n" +
    "hands    " + lastHands + "   motion " + lastMotion.toFixed(3) + (lastMotion < MOTION_MIN ? " (still)" : "") + "\n" +
    "top-2    " + t2;
}

/* ---------- window sampling: DOM-free, kept testable ---------- */
function pushFrame(buf, t, f) {
  buf.push({ t: t, f: f });
  const cut = t - (WINDOW_MS + 600);
  while (buf.length > 1 && buf[0].t < cut) buf.shift();
}

// 18 samples evenly spaced in time across the window, nearest captured frame for each.
function sampleWindow(buf, nowT, windowMs) {
  const seq = new Float32Array(T * DIM);
  if (!buf.length) return seq;
  const start = Math.max(buf[0].t, nowT - windowMs);
  const end = buf[buf.length - 1].t;
  const span = Math.max(1, end - start);
  let j = 0;
  for (let i = 0; i < T; i++) {
    const target = start + (span * i) / (T - 1);
    while (j < buf.length - 1 && Math.abs(buf[j + 1].t - target) <= Math.abs(buf[j].t - target)) j++;
    seq.set(buf[j].f, i * DIM);
  }
  return seq;
}

// How much the hands moved across the sampled clip. A still hand means there is no sign
// to read, and the model answers badly on a frozen sequence.
function motionOf(seq) {
  let s = 0;
  for (let i = 1; i < T; i++) {
    let d = 0;
    for (let k = 0; k < 126; k++) d += Math.abs(seq[i * DIM + k] - seq[(i - 1) * DIM + k]);
    s += d / 126;
  }
  return s / (T - 1);
}
let lastPred = { live: null, practice: null };
let rafId = null, lastVideoTime = -1, fpsAvg = 0, frameCount = 0, tPrev = 0, lastHandT = 0;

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
    const name = top.label.replace(/_/g, " ");
    if (w.classList.contains("is-idle") || w.textContent !== name) {
      w.classList.remove("is-idle");
      w.textContent = name;
      w.classList.remove("swap"); void w.offsetWidth; w.classList.add("swap");
    }
    $("confFill").style.width = Math.round(top.p * 100) + "%";
    $("confNum").textContent = Math.round(top.p * 100) + "%";
    $("alts").innerHTML = res.top.map(t =>
      `<li><b>${t.label.replace(/_/g, " ")}</b>` +
      `<span class="meter"><i style="width:${Math.max(1, t.p * 100).toFixed(1)}%"></i></span>` +
      `<span class="pct">${(t.p * 100).toFixed(1)}%</span></li>`).join("");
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
      captionLock = true;
      const cap = $("idleCaption");
      if (cap) { cap.querySelector("span").textContent = "recorded clip"; cap.querySelector("b").textContent = d.label.replace(/_/g, " "); }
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
  const stream = await navigator.mediaDevices.getUserMedia({ video: { width: { ideal: 1280 }, height: { ideal: 720 }, facingMode: "user" }, audio: false });
  video.srcObject = stream;
  await video.play();
  const frame = $(which === "live" ? "frameLive" : "framePractice");
  if (frame) frame.classList.add("is-live");
  if (which === "live") {
    $("recBadge").classList.add("is-on");
    $("liveHint").textContent = "Make the sign over about two seconds. It reads the last two seconds of video.";
  } else {
    $("capture").disabled = false;
    $("capture").textContent = "Capture this sign (2s)";
  }
  if (!landmarker) await initLandmarker();
  loop(which);
}

function loop(which) {
  const video = which === "live" ? $("cam") : $("cam2");
  const canvas = which === "live" ? $("overlay") : $("overlay2");
  const hs = which === "live" ? $("handState") : $("handState2");
  const tick = () => {
    if (video.readyState >= 2 && video.currentTime !== lastVideoTime) {
      lastVideoTime = video.currentTime;
      let res;
      // Features must come from the same geometry the model was trained on: whole-frame
      // landmarks. The crop is used only as a fallback so a small or distant hand is still
      // found, and for drawing.
      res = detect(workFrame(video), performance.now());
      if (!(res.handLandmarks || []).length) {
        const c = grabCrop(video, { x: 0.18, y: 0.02, w: 0.64, h: 0.72 });
        res = detect(crop, performance.now());
        remap(res, c);
      }
      const hands = res.handLandmarks || [];
      const det = (res.handedness && res.handedness[0] && res.handedness[0][0]) ? res.handedness[0][0].score : 0;
      if (hands.length) { const bb = bboxOf(hands[0]); bb.ok = true; bb.miss = 0; track = bb; }
      else { track.miss++; if (track.miss > 6) track.ok = false; }
      drawHands(canvas, video, res);
      let f = res.feat || frameFeature(res);
      // a momentary detection miss should not empty the clip window: hold the last frame
      if (!hands.length && lastFeat[which] && track.miss < 10) f = lastFeat[which];
      else lastFeat[which] = f;
      const now = performance.now();
      frameTimes.push(now);
      const buf = buffers[which];
      // a hand that comes back after a gap must not be read together with the frames from
      // before the gap
      if (hands.length) { if (now - lastHandT > 500) buf.length = 0; lastHandT = now; }
      pushFrame(buf, now, f);
      hs.textContent = hands.length === 0 ? "no hands" : hands.length + (hands.length > 1 ? " hands" : " hand");
      lastHands = hands.length;
      if (which === "live") {
        const span = buf.length > 1 ? buf[buf.length - 1].t - buf[0].t : 0;
        lastSpan = span; lastBufLen = buf.length;
        if (!hands.length) { setLiveState("No hand in frame"); ema = null; stable = 0; lastTop = null; if (track.miss > 10) buf.length = 0; }
        else if (det < 0.5) { setLiveState("Hold steady"); ema = null; stable = 0; lastTop = null; }
        else if (span < MIN_MS) {
          if (!committed) setLiveState("Reading…");
        } else if (now - tPrev > INFER_MS) {
          tPrev = now;
          const seq = sampleWindow(buf, now, Math.min(WINDOW_MS, span));
          const moved = motionOf(seq);
          lastMotion = moved;
          // hold a still hand: keep the sign already read instead of predicting on a frozen clip
          if (moved < MOTION_MIN && committed) {
            $("liveHint").textContent = "Holding \"" + committed.replace(/_/g, " ") + "\". Make the next sign when you are ready.";
          } else {
            const pred = forward(seq);
            commitPrediction(pred);
            lastTop2 = pred.top.slice(0, 2);
            frameCount++;
          }
        }
      }
    }
    debugRender(video);
    setTimeout(tick, 33);
  };
  tick();
}

/* ---------- practice ---------- */
const state = { target: null, attempts: 0, correct: 0, streak: 0, best: 0, busy: false };

function newTarget() {
  const pool = classes.filter(c => c !== state.target);
  state.target = pool[Math.floor(Math.random() * pool.length)];
  $("targetWord").textContent = state.target.replace(/_/g, " ");
  $("verdict").className = "verdict";
  $("verdict").textContent = "When the countdown ends, make the sign slowly across about two seconds.";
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
  const t0 = performance.now();
  await new Promise((resolve) => {
    const grab = () => {
      if (video.readyState >= 2) {
        // same whole-frame geometry as the live path and as training
        const res = detect(workFrame(video), performance.now());
        const lm = res.handLandmarks || [];
        const f = lm.length ? frameFeature(res) : (frames.length ? frames[frames.length - 1].f : frameFeature(res));
        frames.push({ t: performance.now() - t0, f: f });
      }
      if (performance.now() - t0 >= WINDOW_MS) resolve(); else setTimeout(grab, 33);
    };
    grab();
  });
  scoreFlat(sampleWindow(frames, frames[frames.length - 1].t, WINDOW_MS));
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


/* ---------- idle hero: real recorded clips drawn as skeletons ---------- */
function handPresence(seq, f, h) {
  return seq[f * DIM + 126 + h] > 0.5;
}
function bestFrame(seq) {
  for (let f = Math.floor(T / 2); f < T; f++) if (handPresence(seq, f, 0)) return f;
  for (let f = 0; f < T; f++) if (handPresence(seq, f, 0)) return f;
  return -1;
}
function drawSkeleton(ctx, seq, fA, fB, mix, W, H, t) {
  const R = Math.min(W, H) * 0.31 * (1 + 0.02 * Math.sin(t / 850));
  ctx.lineWidth = Math.max(1.4, 2.2 * (W / 900));
  ctx.lineCap = "round";
  ctx.strokeStyle = "rgba(233,161,59,.82)";
  ctx.fillStyle = "rgba(243,238,228,.95)";
  ctx.shadowColor = "rgba(233,161,59,.35)";
  ctx.shadowBlur = 18 * (W / 900);
  let drawn = 0;
  for (let h = 0; h < 2; h++) {
    const hasA = handPresence(seq, fA, h), hasB = handPresence(seq, fB, h);
    if (!hasA && !hasB) continue;
    const ox = W * 0.5 + (h === 0 ? -0.16 : 0.16) * W;
    const oy = H * 0.52;
    const pt = (k) => {
      const i = h * 63 + k * 3;
      const ax = seq[fA * DIM + i] || 0, ay = seq[fA * DIM + i + 1] || 0;
      const bx = seq[fB * DIM + i] || 0, by = seq[fB * DIM + i + 1] || 0;
      return [ox + (ax + (bx - ax) * mix) * R, oy + (ay + (by - ay) * mix) * R];
    };
    for (const pair of CONN) {
      const A = pt(pair[0]), B = pt(pair[1]);
      ctx.beginPath(); ctx.moveTo(A[0], A[1]); ctx.lineTo(B[0], B[1]); ctx.stroke();
    }
    for (let k = 0; k < 21; k++) {
      const P = pt(k);
      ctx.beginPath(); ctx.arc(P[0], P[1], Math.max(1.6, 2.6 * (W / 900)), 0, Math.PI * 2); ctx.fill();
    }
    drawn++;
  }
  ctx.shadowBlur = 0;
  return drawn;
}

let captionLock = false;

function startIdle(canvas, captionEl) {
  if (!canvas || !model) return;
  const ctx = canvas.getContext("2d");
  const CLIP_MS = 3000;
  let i = 0, t0 = Date.now(), best = model.demo.map(d => bestFrame(d.seq));
  const fit = () => {
    const r = canvas.getBoundingClientRect();
    canvas.width = Math.max(2, Math.round(r.width * (devicePixelRatio || 1)));
    canvas.height = Math.max(2, Math.round(r.height * (devicePixelRatio || 1)));
  };
  fit();
  window.addEventListener("resize", fit);
  const tick = () => {
    try {
      const r = canvas.getBoundingClientRect();
      if (canvas.width !== Math.round(r.width * (devicePixelRatio || 1))) fit();
      const W = canvas.width, H = canvas.height;
      const now = Date.now();
      let u = (now - t0) / CLIP_MS;
      if (u >= 1) { u = 0; t0 = now; i = (i + 1) % model.demo.length; }
      const d = model.demo[i];
      ctx.clearRect(0, 0, W, H);
      const ease = u < 0.18 ? u / 0.18 : u > 0.82 ? (1 - u) / 0.18 : 1;
      ctx.globalAlpha = 0.35 + 0.65 * ease;
      const fpos = u * (T - 1);
      let fA = Math.round(fpos), fB = Math.min(T - 1, fA + 1), mix = 0;
      if (!handPresence(d.seq, fA, 0) && !handPresence(d.seq, fA, 1)) {
        fA = best[i] >= 0 ? best[i] : 0; fB = fA; mix = 0;
      }
      const n = drawSkeleton(ctx, d.seq, fA, fB, mix, W, H, now);
      if (n === 0) drawSkeleton(ctx, model.demo[0].seq, best[0] >= 0 ? best[0] : 0, best[0] >= 0 ? best[0] : 0, 0, W, H, now);
      ctx.globalAlpha = 1;
      if (captionEl && !captionLock) {
        const b = captionEl.querySelector("b");
        const nm = d.label.replace(/_/g, " ");
        if (b && b.textContent !== nm) b.textContent = nm;
      }
    } catch (err) {
      console.error("idle", err && err.message);
    }
    setTimeout(tick, 45);
  };
  tick();
}


/* ---------- hand-region pipeline: crop, normalise, infer on the crop ---------- */
const crop = document.createElement("canvas");
crop.width = 480; crop.height = 480;
const cctx = crop.getContext("2d", { willReadFrequently: true });
let track = { ok: false, x: 0, y: 0, w: 1, h: 1, miss: 0 };
let ema = null, stable = 0, lastTop = null, committed = null;

function bboxOf(lms) {
  let x0 = 1, y0 = 1, x1 = 0, y1 = 0;
  for (const p of lms) { if (p.x < x0) x0 = p.x; if (p.y < y0) y0 = p.y; if (p.x > x1) x1 = p.x; if (p.y > y1) y1 = p.y; }
  const pad = Math.max(0.06, 0.42 * Math.max(x1 - x0, y1 - y0));
  return { x: x0 - pad, y: y0 - pad, w: (x1 - x0) + 2 * pad, h: (y1 - y0) + 2 * pad };
}

function grabCrop(video, region) {
  const r = region || track;
  const vw = video.videoWidth || 640, vh = video.videoHeight || 480;
  const side = Math.min(vw, vh);
  const cx = (r.x + r.w / 2) * vw, cy = (r.y + r.h / 2) * vh;
  const want = Math.max(r.w * vw, r.h * vh) * 1.6;
  const s = Math.min(side, Math.max(side * 0.35, want));
  const x0 = Math.max(0, Math.min(vw - s, cx - s / 2));
  const y0 = Math.max(0, Math.min(vh - s, cy - s / 2));
  cctx.drawImage(video, x0, y0, s, s, 0, 0, 480, 480);
  const d = cctx.getImageData(0, 0, 480, 480).data;
  let sum = 0, n = 0;
  for (let i = 0; i < d.length; i += 40) { sum += d[i] * 0.299 + d[i + 1] * 0.587 + d[i + 2] * 0.114; n++; }
  const mean = sum / Math.max(1, n);
  const gain = Math.max(0.8, Math.min(2.2, 130 / Math.max(32, mean)));
  cctx.filter = "brightness(" + gain.toFixed(2) + ") contrast(1.06)";
  cctx.drawImage(video, x0, y0, s, s, 0, 0, 480, 480);
  cctx.filter = "none";
  return { x0: x0, y0: y0, s: s, vw: vw, vh: vh };
}

function remap(res, c) {
  for (const lm of res.handLandmarks || []) {
    for (const p of lm) {
      p.x = (c.x0 + p.x * c.s) / c.vw;
      p.y = (c.y0 + p.y * c.s) / c.vh;
    }
  }
}

function setLiveState(text) {
  const w = $("signWord");
  w.classList.remove("swap");
  w.classList.add("is-idle");
  if (w.textContent !== text) w.textContent = text;
  $("confFill").style.width = "0%";
  $("confNum").textContent = "—";
  $("alts").innerHTML = "";
}

function commitPrediction(res) {
  const p = res.probs;
  if (!ema) ema = Float32Array.from(p);
  else for (let i = 0; i < p.length; i++) ema[i] = ema[i] * 0.62 + p[i] * 0.38;
  let bi = 0;
  for (let i = 1; i < ema.length; i++) if (ema[i] > ema[bi]) bi = i;
  const label = classes[bi], conf = ema[bi];
  if (label === lastTop && conf > 0.55) stable++; else { stable = 0; lastTop = label; }
  const ordered = Array.from(ema, (v, i) => ({ label: classes[i], p: v })).sort((x, y) => y.p - x.p);
  if (stable >= 4) {
    committed = label;
    showPrediction("live", { top: ordered.slice(0, 3), probs: ema });
    $("liveHint").textContent = "Holding \"" + label.replace(/_/g, " ") + "\" — the last few frames agree.";
  } else {
    const w = $("signWord");
    w.classList.remove("swap");
    w.classList.add("is-idle");
    if (w.textContent !== "Reading…") w.textContent = "Reading…";
    $("confNum").textContent = Math.round(conf * 100) + "%";
    $("confFill").style.width = Math.round(conf * 100) + "%";
  }
}

/* ---------- cursor ---------- */
function initCursor() {
  if (window.matchMedia("(pointer: coarse)").matches) return;
  const ring = document.createElement("div");
  ring.className = "cursor";
  document.body.appendChild(ring);
  let x = innerWidth / 2, y = innerHeight / 2, tx = x, ty = y;
  addEventListener("mousemove", (e) => { tx = e.clientX; ty = e.clientY; ring.style.opacity = 1; });
  document.querySelectorAll("button, .chip, a").forEach((el) => {
    el.addEventListener("mouseenter", () => ring.classList.add("is-hot"));
    el.addEventListener("mouseleave", () => ring.classList.remove("is-hot"));
  });
  const loop = () => {
    x += (tx - x) * 0.18; y += (ty - y) * 0.18;
    ring.style.transform = `translate3d(${x - 10}px, ${y - 10}px, 0)`;
    requestAnimationFrame(loop);
  };
  requestAnimationFrame(loop);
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
addEventListener("keydown", (e) => {
  if (e.key === "d" || e.key === "D") { DEBUG = !DEBUG; debugPanel(); }
});
$("capture").addEventListener("click", capture);
$("skip").addEventListener("click", newTarget);
$("demoAttempt").addEventListener("click", () => {
  const d = model.demo.find(x => x.label === state.target) || model.demo[0];
  scoreFlat(d.seq);
});

(async () => {
  try {
    await loadModel();
    if (DEBUG) debugPanel();
    $("signWord").classList.add("is-idle");
    $("signWord").textContent = "Ready when you are";
    startIdle($("idleCanvas"), $("idleCaption"));
    startIdle($("idleCanvas2"), null);
    initCursor();
    setStatus("model ready");
    newTarget();
    if (/[?&]cam=1/.test(location.search)) startCamera("live").catch(() => {});
  } catch (e) {
    setStatus("model failed");
    console.error(e);
  }
})();
