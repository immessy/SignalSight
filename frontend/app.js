/* SignalSight frontend: plain JS, same-origin API. */
"use strict";

const MAX_SIDE = 1600;          // photos are resized in the browser before upload
const MAX_CLIP_MB = 20;
const MAX_CLIP_SECONDS = 15;
const POSITION = { red: "Top lamp lit", yellow: "Middle lamp lit", green: "Bottom lamp lit" };

const $ = (id) => document.getElementById(id);
const store = {
  get token() { try { return localStorage.getItem("ss_token"); } catch { return null; } },
  set token(v) { try { v ? localStorage.setItem("ss_token", v) : localStorage.removeItem("ss_token"); } catch {} },
  get autoSpeak() { try { return localStorage.getItem("ss_speak") !== "0"; } catch { return true; } },  // on by default
  set autoSpeak(v) { try { localStorage.setItem("ss_speak", v ? "1" : "0"); } catch {} },
};

/* ---------- API ---------- */
class ApiError extends Error {
  constructor(status, code, hint) { super(hint); this.status = status; this.code = code; this.hint = hint; }
}

async function api(path, { method = "GET", json, form } = {}) {
  const headers = {};
  if (store.token) headers.Authorization = "Bearer " + store.token;
  let body;
  if (json) { headers["Content-Type"] = "application/json"; body = JSON.stringify(json); }
  if (form) body = form;
  let res;
  try {
    res = await fetch(path, { method, headers, body });
  } catch {
    throw new ApiError(0, "network", "No connection to the server. Check your internet and try again.");
  }
  let data = null;
  try { data = await res.json(); } catch {}
  if (!res.ok) {
    const err = new ApiError(res.status, data?.error || "server_error", data?.hint || "Something went wrong. Please try again.");
    if (res.status === 401 && !path.startsWith("/auth/")) { store.token = null; location.hash = "#/login"; }
    throw err;
  }
  return data;
}

/* ---------- routing ---------- */
const VIEWS = ["auth", "scan", "history", "about"];
function route() {
  const name = (location.hash.replace(/^#\/?/, "") || "scan").split("?")[0];
  const loggedIn = !!store.token;
  let view = name === "login" ? "auth" : name;
  if (!VIEWS.includes(view)) view = "scan";
  if (!loggedIn && view !== "about") view = "auth";
  if (loggedIn && view === "auth") view = "scan";
  VIEWS.forEach((v) => { $("view-" + v).hidden = v !== view; });
  $("nav").hidden = !loggedIn;
  document.querySelectorAll("#nav a").forEach((a) => {
    a.toggleAttribute("aria-current", a.dataset.route === view);
    if (a.dataset.route === view) a.setAttribute("aria-current", "page");
  });
  if (view === "history") loadHistory();
  const h1 = $("view-" + view).querySelector("h1");
  document.title = (h1 ? h1.textContent + " · " : "") + "SignalSight";
}
window.addEventListener("hashchange", route);

/* ---------- auth ---------- */
let mode = "login";
function setMode(m) {
  mode = m;
  $("tab-login").setAttribute("aria-selected", m === "login");
  $("tab-register").setAttribute("aria-selected", m === "register");
  $("auth-submit").textContent = m === "login" ? "Log in" : "Create account";
  $("password").autocomplete = m === "login" ? "current-password" : "new-password";
  $("auth-error").hidden = true;
}
$("tab-login").onclick = () => setMode("login");
$("tab-register").onclick = () => setMode("register");

$("auth-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const email = $("email").value.trim(), password = $("password").value;
  const errBox = $("auth-error");
  errBox.hidden = true;
  if (!/^[^@\s]+@[^@\s]+\.[^@\s]+$/.test(email)) { showAuthErr("Enter a valid email address."); return; }
  if (password.length < 8) { showAuthErr("Password must be at least 8 characters."); return; }
  $("auth-submit").disabled = true;
  try {
    const data = await api(mode === "login" ? "/auth/login" : "/auth/register", { method: "POST", json: { email, password } });
    store.token = data.token;
    $("password").value = "";
    location.hash = "#/scan";
    route();
  } catch (err) {
    showAuthErr(err.code === "email_taken" ? "An account with this email already exists. Log in instead." : err.hint);
  } finally {
    $("auth-submit").disabled = false;
  }
  function showAuthErr(msg) { errBox.textContent = msg; errBox.hidden = false; }
});

$("logout").onclick = () => { store.token = null; camStop(); resetScan(); location.hash = "#/login"; route(); };

/* ---------- scan ---------- */
let currentPredictionId = null;

function resetScan() {
  ["busy", "scan-error", "result"].forEach((id) => { $(id).hidden = true; });
  $("placeholder").hidden = false;
}
const isPhone = () => window.matchMedia("(max-width: 959px)").matches;
function reveal(el) { if (isPhone()) el.scrollIntoView({ behavior: "smooth", block: "start" }); }

function setBusy(on, text) {
  $("busy").hidden = !on;
  if (on) { $("placeholder").hidden = true; reveal($("busy")); }
  if (text) $("busy-text").textContent = text;
  document.querySelectorAll("#view-scan input[type=file]").forEach((i) => { i.disabled = on; });
}

function showError(code, hint) {
  $("scan-error").hidden = false;
  $("placeholder").hidden = true;
  $("err-title").textContent = {
    no_signal_found: "No traffic signal found",
    low_confidence: "Signal not clear enough",
    clip_too_long: "Clip is too long",
    clip_unreadable: "Clip could not be read",
    unsupported_type: "File type not supported",
    file_too_large: "File is too large",
    rate_limited: "Too many requests",
    network: "No connection",
    camera: "Camera not available",
    server_busy: "Server busy",
  }[code] || "Could not read the signal";
  $("err-hint").textContent = hint;
  $("err-code").textContent = code;
  speakIfAuto(hint);
  reveal($("scan-error"));
}

async function resizeImage(file) {
  try {
    const bmp = await createImageBitmap(file, { imageOrientation: "from-image" });
    const scale = Math.min(1, MAX_SIDE / Math.max(bmp.width, bmp.height));
    const canvas = document.createElement("canvas");
    canvas.width = Math.round(bmp.width * scale);
    canvas.height = Math.round(bmp.height * scale);
    canvas.getContext("2d").drawImage(bmp, 0, 0, canvas.width, canvas.height);
    const blob = await new Promise((r) => canvas.toBlob(r, "image/jpeg", 0.9));
    return blob ? new File([blob], "photo.jpg", { type: "image/jpeg" }) : file;
  } catch {
    return file; // let the server decide (e.g. it returns unsupported_type)
  }
}

function clipDuration(file) {
  return new Promise((resolve) => {
    const v = document.createElement("video");
    const url = URL.createObjectURL(file);
    const done = (d) => { URL.revokeObjectURL(url); resolve(d); };
    v.preload = "metadata";
    v.onloadedmetadata = () => done(isFinite(v.duration) ? v.duration : null);
    v.onerror = () => done(null);
    setTimeout(() => done(null), 4000);
    v.src = url;
  });
}

async function handleFile(file, kind) {
  if (!file) return;
  resetScan();
  const form = new FormData();
  if (kind === "image") {
    setBusy(true, "Preparing photo…");
    form.append("file", await resizeImage(file));
  } else {
    if (file.size > MAX_CLIP_MB * 1024 * 1024) { showError("file_too_large", `The clip is over ${MAX_CLIP_MB} MB. Record a shorter clip (2–5 seconds is enough).`); return; }
    const d = await clipDuration(file);
    if (d && d > MAX_CLIP_SECONDS + 0.5) { showError("clip_too_long", `The clip is ${Math.round(d)} s. Record ${MAX_CLIP_SECONDS} seconds or less.`); return; }
    form.append("file", file);
  }
  setBusy(true, kind === "image" ? "Analysing photo…" : "Analysing clip… this can take a few seconds");
  try {
    const data = await api(kind === "image" ? "/predict" : "/predict-clip", { method: "POST", form });
    showResult(data, kind);
  } catch (err) {
    showError(err.code, err.hint);
  } finally {
    setBusy(false);
  }
}

[["in-photo", "image"], ["in-photo-file", "image"], ["in-clip", "clip"], ["in-clip-file", "clip"]].forEach(([id, kind]) => {
  $(id).addEventListener("change", (e) => { const f = e.target.files[0]; e.target.value = ""; handleFile(f, kind); });
});

function showResult(d, kind) {
  currentPredictionId = d.prediction_id;
  const state = d.state;
  $("result").hidden = false;
  $("placeholder").hidden = true;
  $("res-kind").textContent = (kind === "image" ? "Photo" : "Clip") + " result" + (d.is_stub ? " · demo model" : "");
  $("lamp").dataset.state = state;
  const st = $("res-state");
  st.textContent = state === "uncertain" ? "Uncertain" : state;
  st.className = "state " + state;
  $("res-position").textContent = POSITION[state] || "Frames disagree";
  const lv = $("res-level");
  lv.textContent = d.level === "ok" ? "Clear" : "Unclear";
  lv.className = "badge " + d.level;
  $("res-message").textContent = d.message;
  const pct = Math.round(d.confidence * 100);
  $("res-bar").style.width = pct + "%";
  $("res-conf").textContent = `Confidence ${pct}%`;
  $("res-image").src = d.annotated_image;
  $("res-meta").textContent = `Processed in ${(d.latency_ms / 1000).toFixed(1)} s · result #${d.prediction_id}`;

  const ci = $("clip-info");
  ci.hidden = kind !== "clip";
  if (kind === "clip") {
    $("clip-summary").textContent = `${d.frames_with_signal} of ${d.frames_analyzed} frames had a signal · agreement ${Math.round(d.agreement * 100)}%`;
    const votes = $("votes");
    votes.replaceChildren();
    const total = Math.max(1, d.frames_with_signal);
    for (const s of ["red", "yellow", "green"]) {
      const row = document.createElement("div"); row.className = "vote";
      const name = document.createElement("span"); name.className = "chip " + s; name.textContent = s;
      const bar = document.createElement("div"); bar.className = "bar";
      const fill = document.createElement("i");
      fill.style.width = (100 * d.votes[s] / total) + "%"; fill.style.background = `var(--${s})`;
      bar.append(fill);
      const n = document.createElement("span"); n.textContent = d.votes[s];
      row.append(name, bar, n); votes.append(row);
    }
  }
  // feedback reset
  document.querySelectorAll("[data-fb]").forEach((b) => { b.disabled = false; });
  $("fb-note-wrap").hidden = true; $("fb-done").hidden = true; $("fb-note").value = "";
  speakIfAuto(d.message);
  reveal($("result"));
  $("res-state").focus?.();
}

/* live camera (getUserMedia): needs HTTPS or localhost */
const cam = { stream: null, facing: "environment", recorder: null, mode: "photo" };

async function camStart(mode) {
  camStop();
  if (mode) cam.mode = mode;
  try {
    cam.stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: { ideal: cam.facing }, width: { ideal: 1280 }, height: { ideal: 720 } }, audio: false });
    $("cam-video").srcObject = cam.stream;
    $("cam-panel").hidden = false;
    $("cam-status").textContent = cam.mode === "clip"
      ? "Point at the signal, hold steady, then press Record."
      : "Point at the signal and keep it inside the box, then press Capture.";
    $("cam-shot").classList.toggle("primary", cam.mode !== "clip");
    $("cam-rec").classList.toggle("primary", cam.mode === "clip");
    $("cam-panel").scrollIntoView({ behavior: "smooth", block: "center" });
    return true;
  } catch (e) {
    const msg = e && e.name === "NotAllowedError"
      ? "Camera permission was blocked. Allow camera access for this site in your browser settings, or use 'upload a photo'."
      : "Could not open the camera here. Use 'upload a photo' or 'use phone camera app'.";
    showError("camera", msg);
    return false;
  }
}
function camStop() {
  if (cam.recorder && cam.recorder.state === "recording") cam.recorder.stop();
  if (cam.stream) cam.stream.getTracks().forEach((t) => t.stop());
  cam.stream = null;
  $("cam-panel").hidden = true;
  $("cam-panel").classList.remove("recording");
}
function camButtons(on) { ["cam-shot", "cam-rec", "cam-flip"].forEach((id) => { $(id).disabled = !on; }); }

// Take photo / Record clip use the in-page camera: the page stays open, so phones with little memory
// do not kill it while a separate camera app is running (which caused "low memory" errors).
const hasLiveCam = !!(navigator.mediaDevices && navigator.mediaDevices.getUserMedia) && window.isSecureContext;
$("btn-photo").onclick = () => { resetScan(); hasLiveCam ? camStart("photo") : $("in-photo").click(); };
$("btn-clip").onclick = () => { resetScan(); hasLiveCam ? camStart("clip") : $("in-clip").click(); };
$("btn-native").onclick = () => { camStop(); $("in-photo").click(); };
$("cam-close").onclick = camStop;
$("cam-flip").onclick = () => { cam.facing = cam.facing === "environment" ? "user" : "environment"; camStart(); };

$("cam-shot").onclick = async () => {
  const v = $("cam-video");
  if (!v.videoWidth) return;
  const scale = Math.min(1, MAX_SIDE / Math.max(v.videoWidth, v.videoHeight));
  const c = document.createElement("canvas");
  c.width = Math.round(v.videoWidth * scale); c.height = Math.round(v.videoHeight * scale);
  c.getContext("2d").drawImage(v, 0, 0, c.width, c.height);
  const blob = await new Promise((r) => c.toBlob(r, "image/jpeg", 0.9));
  camStop(); // free the camera (and memory) while the photo is analysed
  if (blob) handleFile(new File([blob], "camera.jpg", { type: "image/jpeg" }), "image");
};

$("cam-rec").onclick = () => {
  if (!window.MediaRecorder || !cam.stream) { showError("camera", "This browser cannot record video here. Use Record clip instead."); return; }
  const type = ["video/webm;codecs=vp8", "video/webm", "video/mp4"].find((t) => MediaRecorder.isTypeSupported(t));
  if (!type) { showError("camera", "This browser cannot record video here. Use Record clip instead."); return; }
  const chunks = [];
  const rec = new MediaRecorder(cam.stream, { mimeType: type, videoBitsPerSecond: 2_500_000 });
  cam.recorder = rec;
  rec.ondataavailable = (e) => { if (e.data.size) chunks.push(e.data); };
  rec.onstop = () => {
    $("cam-panel").classList.remove("recording"); camButtons(true);
    const base = type.split(";")[0];
    const blob = new Blob(chunks, { type: base });
    camStop();
    if (blob.size) handleFile(new File([blob], base === "video/mp4" ? "camera.mp4" : "camera.webm", { type: base }), "clip");
  };
  camButtons(false);
  $("cam-panel").classList.add("recording");
  let left = 4;
  $("cam-status").textContent = `Recording… ${left}s — hold steady`;
  const tick = setInterval(() => {
    left -= 1;
    if (left > 0) $("cam-status").textContent = `Recording… ${left}s — hold steady`;
    else { clearInterval(tick); $("cam-status").textContent = "Processing…"; if (rec.state === "recording") rec.stop(); }
  }, 1000);
  rec.start(250);
};
window.addEventListener("hashchange", () => { if (!location.hash.startsWith("#/scan")) camStop(); });
document.addEventListener("visibilitychange", () => { if (document.hidden) camStop(); });
camStop();

/* speech: results are read aloud automatically (toggle below the result).
   Mobile browsers only allow speech after a user tap, so "unlock" it on the first tap. */
let speechUnlocked = false;
function unlockSpeech() {
  if (speechUnlocked || !("speechSynthesis" in window)) return;
  const u = new SpeechSynthesisUtterance(" ");
  u.volume = 0;
  speechSynthesis.speak(u);
  speechUnlocked = true;
}
document.addEventListener("pointerdown", unlockSpeech, { capture: true });
document.addEventListener("keydown", unlockSpeech, { capture: true });

function speak(text) {
  if (!("speechSynthesis" in window) || !text) return;
  speechSynthesis.cancel();
  const u = new SpeechSynthesisUtterance(text);
  u.rate = 0.95;
  speechSynthesis.speak(u);
}
function speakIfAuto(text) { if (store.autoSpeak) speak(text); }
$("speak").onclick = () => speak($("res-message").textContent);
$("auto-speak").checked = store.autoSpeak;
$("auto-speak").onchange = (e) => { store.autoSpeak = e.target.checked; };
if (!("speechSynthesis" in window)) { $("speak").hidden = true; $("auto-speak").closest("label").hidden = true; }

/* feedback */
async function sendFeedback(isCorrect, note) {
  if (!currentPredictionId) return;
  try {
    await api("/feedback", { method: "POST", json: { prediction_id: currentPredictionId, is_correct: isCorrect, note: note || null } });
    $("fb-done").hidden = false; $("fb-note-wrap").hidden = true;
    document.querySelectorAll("[data-fb]").forEach((b) => { b.disabled = true; });
  } catch (err) {
    $("fb-done").hidden = false; $("fb-done").textContent = "Could not save feedback: " + err.hint;
  }
}
document.querySelectorAll("[data-fb]").forEach((b) => {
  b.onclick = () => {
    if (b.dataset.fb === "true") sendFeedback(true);
    else { $("fb-note-wrap").hidden = false; $("fb-note").focus(); }
  };
});
$("fb-send").onclick = () => sendFeedback(false, $("fb-note").value.trim());

/* ---------- history ---------- */
function ago(iso) {
  const s = (Date.now() - new Date(iso).getTime()) / 1000;
  if (s < 60) return "just now";
  if (s < 3600) return Math.floor(s / 60) + " min ago";
  if (s < 86400) return Math.floor(s / 3600) + " h ago";
  return new Date(iso).toLocaleDateString();
}

async function loadHistory() {
  const list = $("hist-list"), err = $("hist-error");
  err.hidden = true;
  try {
    const items = await api("/history");
    list.replaceChildren();
    $("hist-empty").hidden = items.length > 0;
    for (const it of items) {
      const li = document.createElement("li");
      const img = document.createElement("img");
      img.src = it.thumbnail; img.alt = `${it.kind} thumbnail, ${it.state}`;
      const info = document.createElement("div");
      const chip = document.createElement("span"); chip.className = "chip " + it.state; chip.textContent = it.state;
      const meta = document.createElement("div"); meta.className = "meta";
      meta.textContent = `${it.kind === "clip" ? "Clip" : "Photo"} · ${Math.round(it.confidence * 100)}% · ${ago(it.created_at)} · ${(it.latency_ms / 1000).toFixed(1)} s`;
      info.append(chip, meta);
      const del = document.createElement("button");
      del.className = "del"; del.type = "button"; del.textContent = "Delete";
      del.setAttribute("aria-label", `Delete ${it.state} ${it.kind} from ${ago(it.created_at)}`);
      del.onclick = async () => {
        if (!confirm("Delete this item from your history?")) return;
        try { await api(`/history/${it.id}`, { method: "DELETE" }); li.remove(); $("hist-empty").hidden = list.children.length > 0; }
        catch (e) { err.textContent = e.hint; err.hidden = false; }
      };
      li.append(img, info, del);
      list.append(li);
    }
  } catch (e) {
    err.textContent = e.hint; err.hidden = false;
  }
}
$("refresh").onclick = loadHistory;

route();
