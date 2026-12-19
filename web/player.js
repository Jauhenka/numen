const body = document.body;
const params = new URLSearchParams(location.search);
const mask = document.querySelector("#mask"),
  canvas = document.querySelector("#sculpture");
const caption = document.querySelector("#caption"),
  debug = document.querySelector("#debug");
const ctx = mask.getContext("2d");
const limit = Math.min(2160, Math.max(240, Number(params.get("height")) || 1080));
const idle = {
  expression: "idle",
  intensity: 0.5,
  gaze: { x: 0, y: 0, active: false },
  mouth: 0,
  status: "idle",
  caption: "",
  sequence: 0,
  epoch: 0,
};
let state = idle,
  pose = { x: 0, y: 0, mouth: 0 },
  textEnd = 0,
  received = 0,
  activeSocket;
let selected,
  head,
  generation = 0,
  renderer,
  lastDraw = 0,
  frames = 0,
  fps = 0,
  since = 0;
debug.hidden = params.get("debug") !== "1";
caption.hidden = params.get("captions") === "0";
const clamp = (n, lo, hi) => Math.min(hi, Math.max(lo, n));
function resize() {
  const ratio = Math.min(devicePixelRatio, limit / innerHeight, 2560 / innerWidth);
  mask.width = Math.round(innerWidth * ratio);
  mask.height = Math.round(innerHeight * ratio);
  renderer?.resize(mask.width, mask.height);
}
async function select(mode) {
  const id = ++generation;
  if (mode === "head") {
    try {
      head ??= import("/stage.js").then((m) => m.create(canvas, body.dataset.avatar));
      renderer = await head;
    } catch {
      mode = "face";
      body.dataset.fallback = "webgl";
    }
  }
  if (id !== generation) return;
  body.dataset.view = selected = mode;
  mask.hidden = mode !== "face";
  canvas.hidden = mode !== "head";
  resize();
  if (manual) window.seekDemo(elapsed);
}
function apply(next) {
  if (next.epoch !== state.epoch || next.status !== "speaking") pose.mouth = 0;
  if (next.segment_id !== state.segment_id || next.caption !== state.caption) {
    caption.textContent = next.caption;
    textEnd = performance.now() + Math.max(4500, next.caption.length * 75);
  }
  if (isDemo || next.segment_id !== state.segment_id || next.sample_at_s !== state.sample_at_s) {
    received = performance.now();
  }
  state = next;
  body.dataset.status = state.status;
}
function connect() {
  const ws = new WebSocket("ws://" + location.host + "/events");
  activeSocket = ws;
  let run = null;
  ws.onopen = () =>
    ws.send(JSON.stringify({ type: "hello", schema_version: 1, token: location.hash.slice(1) }));
  ws.onmessage = (e) => {
    if (ws !== activeSocket) return;
    const msg = JSON.parse(e.data);
    if (msg.schema_version !== 1 || (!run && msg.type !== "snapshot")) return ws.close();
    if (run && (run !== msg.run_id || msg.sequence <= state.sequence || msg.epoch < state.epoch))
      return;
    run = msg.run_id;
    body.dataset.connection = "live";
    apply(msg);
  };
  ws.onclose = (e) => {
    if (ws !== activeSocket) return;
    apply(idle);
    body.dataset.connection = "offline";
    if (e.code !== 1008) setTimeout(connect, 1000);
  };
}

// Reproducible, silent visual score. All times are seconds from the start.
function demo(time) {
  const t = time % 12;
  const speaking = t >= 4 && t < 7.5;
  const expression =
    t < 1
      ? "idle"
      : t < 2.5
        ? "curiosity"
        : t < 4
          ? "surprise"
          : t < 7.5
            ? "joy"
            : t < 9
              ? "listening"
              : t < 11
                ? "sadness"
                : "idle";
  return {
    ...idle,
    expression,
    intensity: 0.92,
    status: speaking ? "speaking" : expression === "listening" ? "listening" : "idle",
    gaze: {
      active: true,
      x: t < 1 ? 0 : t < 2.5 ? -0.83 : t < 4 ? 0.84 : t < 7.5 ? 0 : t < 9 ? -0.74 : 0,
      y: t < 2.5 ? 0.05 : t < 4 ? -0.4 : t < 9 ? 0 : 0.42,
    },
    mouth: speaking ? 0.12 + 0.85 * Math.abs(Math.sin(t * 12) * Math.cos(t * 4.2)) : 0,
    caption: speaking ? "Серебро помнит каждую клятву." : "",
    epoch: t >= 7.5 ? 1 : 0,
  };
}

function simple(p, t) {
  const w = mask.width,
    h = mask.height,
    k = Math.min(w, h) * 0.29;
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  ctx.clearRect(0, 0, w, h);
  ctx.translate(w / 2, h * 0.47 + Math.sin(t * 1.3) * k * 0.018);
  ctx.scale(k, k);
  const path = (d, fill, line, width = 0.012) => {
    const curve = new Path2D(d);
    if (fill) {
      ctx.fillStyle = fill;
      ctx.fill(curve);
    }
    if (line) {
      ctx.strokeStyle = line;
      ctx.lineWidth = width;
      ctx.stroke(curve);
    }
  };
  const gold = "#deb577",
    teal = "#96ffed";
  for (let i = 0; i < 120; i++) {
    ctx.rotate(Math.PI / 60);
    path("M0 -1.44V" + (i % 10 === 0 ? "-1.29" : "-1.40"), null, i % 10 === 0 ? gold : "#655342");
  }
  ctx.translate(0.1 * p.x, 0.08 * p.y);
  const gradient = ctx.createLinearGradient(0, -1, 0, 1);
  gradient.addColorStop(0, "#214660");
  gradient.addColorStop(1, "#080f20");
  path("M0 -1.24 C1.6 -1.04 .96 .82 0 1.19 C-.96 .82 -1.6 -1.04 0 -1.24", gradient, gold);
  path("M0 -1.18L.15 -.75L0 -.48L-.15 -.75Z", null, gold);
  path("M0 -1.01L.06 -.77L0 -.64L-.06 -.77Z", teal);
  for (const sign of [-1, 1]) {
    ctx.save();
    ctx.scale(sign, 1);
    path("M.04 .42 L.38 .72 L.69 .38 L.81 -.44 L.27 -.83 L.13 -.43 L.2 -.35", null, "#977953");
    ctx.translate(0.405, -0.08);
    ctx.save();
    ctx.scale(1, Math.max(0.02, (1 - p.blink) * (1 + 0.52 * (p.surprise + p.fear) - 0.35 * p.anger)));
    path("M-.28 0 Q-.06 -.27 .286 -.067 Q.004 .225 -.28 0", teal);
    ctx.beginPath();
    ctx.ellipse(sign * p.x * 0.103, p.y * 0.04 - 0.02, 0.067, 0.11, 0, 0, 7);
    ctx.fillStyle = "#0b1d2c";
    ctx.fill();
    ctx.restore();
    ctx.translate(0, -0.27 - 0.15 * (p.surprise + p.fear) - 0.08 * p.anger - 0.105 * p.curious * sign);
    ctx.rotate(0.15 + (p.sad + p.fear) * 0.5 - p.anger * 0.7 - p.joy * 0.2);
    path("M-.25 .03 Q.03 -.1 .29 0", null, gold, 0.045);
    ctx.restore();
  }
  const corner = 0.61 - 0.11 * p.joy + 0.09 * (p.sad + p.anger + p.fear);
  path(
    "M-.27 " +
      corner +
      " Q0 .68 .27 " +
      corner +
      " Q0 " +
      (0.71 + 0.35 * p.mouth) +
      " -.27 " +
      corner,
    "#03070b",
    gold,
    0.019,
  );
}
const isDemo = params.has("demo");
// The camera faces the viewer. Only live mirror targets need left/right reversal.
const gazeDirection = !isDemo && body.dataset.avatar === "mirror" ? -1 : 1;
const manual = isDemo && params.has("time");
let elapsed = Number(params.get("time")) || 0;
if (manual)
  window.seekDemo = (t, mouth) => {
    elapsed = t;
    const sample = demo(t);
    if (mouth !== undefined) sample.mouth = mouth;
    // Ease from the preceding cue without depending on the last requested frame.
    const now = performance.now();
    const edge = [11, 9, 7.5, 4, 2.5, 1, 0].find((v) => v <= t % 12);
    const u = clamp(((t % 12) - edge) / 0.4, 0, 1);
    updatePose(demo(edge + 12 - 0.001), 1);
    apply(sample);
    render(now, t, u * u * (3 - 2 * u));
  };
let start = 0,
  nextDraw = 0;
function draw(now) {
  if (manual || !selected || now < nextDraw) return;
  // Advance the deadline on a 30 Hz grid. Skip missed slots without bursts.
  const step = 1000 / 30;
  if (now - nextDraw >= step) nextDraw = now;
  nextDraw += step;
  start ||= now;
  const dt = Math.min((now - lastDraw) / 1000, 0.15);
  lastDraw = now;
  const t = (now - start) / 1000;
  if (isDemo) apply(demo(t));
  render(now, t, 1 - Math.exp(-dt * 8));
  if (!since) since = now;
  else frames++;
  if (now - since > 1000) {
    fps = (1000 * frames) / (now - since);
    frames = 0;
    since = now;
  }
}
function updatePose(state, blend) {
  const gaze = state.gaze;
  pose.x += ((gaze.active ? gazeDirection * gaze.x : 0) - pose.x) * blend;
  pose.y += ((gaze.active ? gaze.y : 0) - pose.y) * blend;
  for (const [name, expr] of Object.entries({
    joy: "joy",
    sad: "sadness",
    fear: "fear",
    anger: "anger",
    surprise: "surprise",
    curious: "curiosity",
    listen: "listening",
    think: "thinking",
  })) {
    const target = state.expression === expr ? 0.45 + 0.55 * state.intensity : 0;
    pose[name] = (pose[name] || 0) + (target - (pose[name] || 0)) * blend;
  }
}
function render(now, t, blend) {
  if (state.status !== "speaking" && now > textEnd && caption.textContent) caption.textContent = "";
  updatePose(state, blend);
  pose.mouth = state.status === "speaking" && now - received < 230 ? state.mouth : 0;
  pose.blink = clamp(1 - Math.abs((t % 4.7) - 3.38) / 0.115, 0, 1);
  if (selected === "face") simple(pose, t);
  if (selected === "head") renderer.draw(pose, t);
  if (!debug.hidden)
    debug.textContent = [
      "NUMEN   /   " + selected.toUpperCase() + "    " + body.dataset.connection,
      state.status + "    " + state.expression + "    " + fps.toFixed(1) + " fps",
      "gaze   " +
        pose.x.toFixed(2) +
        "   " +
        pose.y.toFixed(2) +
        "     mouth   " +
        pose.mouth.toFixed(2),
      "1 mask   2 head   3 text   C captions   F full   D hide",
    ].join("\n");
}
addEventListener("resize", resize);
addEventListener("keydown", (e) => {
  if (e.repeat) return;
  const key = e.key.toLowerCase();
  if (key === "d") debug.hidden = !debug.hidden;
  if (key === "c") caption.hidden = !caption.hidden;
  if (key === "f")
    document.fullscreenElement
      ? document.exitFullscreen()
      : document.documentElement.requestFullscreen();
  if (["1", "2", "3"].includes(key)) select(["face", "head", "terminal"][+key - 1]);
});
addEventListener("dblclick", () => document.documentElement.requestFullscreen());
if (isDemo) body.dataset.connection = "demo";
else connect();
select(body.dataset.initial);

// Some headless displays expose requestAnimationFrame without a working vsync.
// Both paths share the same cap and neither queues work while the tab is hidden.
let sync = performance.now();
function refresh(t) {
  sync = performance.now();
  if (!document.hidden) draw(t);
  requestAnimationFrame(refresh);
}
requestAnimationFrame(refresh);
setInterval(() => {
  const now = performance.now();
  if (!document.hidden && now - sync > 70) draw(now);
}, 34);
