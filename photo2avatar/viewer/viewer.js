// photo2avatar viewer: photo | statue | talking avatar. Served by `photo2avatar view`.
import * as THREE from "three";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { MeshoptDecoder } from "three/addons/libs/meshopt_decoder.module.js";
import { TalkingHead } from "talkinghead";

const $ = id => document.getElementById(id);
const SAMPLE = {
  en: "Hello! I was made from a single photo. Now I can talk and blink.",
  tr: "Merhaba! Tek bir fotoğraftan yapıldım. Artık konuşabiliyor ve göz kırpabiliyorum.",
};
const state = window.viewer = { ready: false, speaking: false, errors: [] };

const info = await (await fetch("info.json")).json();
$("name").textContent = info.name;
$("facts").textContent = info.facts.join(" · ");
document.title = `photo2avatar · ${info.name}`;
if (info.photo) $("photo").src = info.photo;
$("text").value = SAMPLE.en;
$("lang").addEventListener("change", () => {
  const other = Object.values(SAMPLE).includes($("text").value);
  if (other) $("text").value = SAMPLE[$("lang").value];
});

// --- statue: a plain turntable --------------------------------------------------------------------------
function statueView(el, url) {
  const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
  renderer.setPixelRatio(window.devicePixelRatio);
  el.appendChild(renderer.domElement);
  const scene = new THREE.Scene();
  scene.add(new THREE.HemisphereLight(0xffffff, 0x666666, 2.2));
  const sun = new THREE.DirectionalLight(0xffffff, 1.6);
  sun.position.set(1, 2, 2);
  scene.add(sun);
  const camera = new THREE.PerspectiveCamera(30, 1, 0.01, 50);
  const controls = new OrbitControls(camera, renderer.domElement);
  controls.autoRotate = true;
  controls.autoRotateSpeed = 1.5;
  controls.enableDamping = true;
  const resize = () => {
    const w = el.clientWidth, h = el.clientHeight;
    renderer.setSize(w, h);
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
  };
  new ResizeObserver(resize).observe(el);
  resize();
  const loader = new GLTFLoader().setMeshoptDecoder(MeshoptDecoder);
  loader.load(url, gltf => {
    const obj = gltf.scene;
    scene.add(obj);
    const box = new THREE.Box3().setFromObject(obj);
    const c = box.getCenter(new THREE.Vector3()), size = box.getSize(new THREE.Vector3());
    controls.target.copy(c);
    camera.position.set(c.x, c.y + size.y * 0.05, c.z + size.y * 2.1);
    controls.update();
  });
  renderer.setAnimationLoop(() => { controls.update(); renderer.render(scene, camera); });
}
if (info.statue) statueView($("statue"), info.statue);
else $("statue").innerHTML = '<p class="status">no statue</p>';

// --- avatar ---------------------------------------------------------------------------------------------
const full = info.body === "full";
const head = new TalkingHead($("avatar"), {
  ttsEndpoint: "none", lipsyncModules: ["en", "tr"], cameraView: full ? "full" : "head", avatarMood: "neutral",
  // white and softer than TalkingHead's default, whose strong blue rim light turned hair and clothes purple
  lightDirectColor: 0xffffff, lightDirectIntensity: 10, lightAmbientIntensity: 1.5 });
// TalkingHead's standing poses put the hips at 1.0 m (its sample avatars are ~1.75 m tall): scale that to this
// avatar's own hip height so a shorter or taller person stands on the floor
if (full && info.hips_y) {
  for (const p of Object.values(head.poseTemplates)) {
    const hp = p.props?.["Hips.position"];
    if (hp) p.props["Hips.position"] = { ...hp, y: hp.y * info.hips_y };
  }
  // the constructor already built the current pose from the unscaled templates
  head.poseBase = head.poseFactory(head.poseCurrentTemplate);
  head.poseTarget = head.poseFactory(head.poseCurrentTemplate);
}
try {
  await head.showAvatar({ url: info.avatar, body: "M", lipsyncLang: "en", avatarMood: "neutral" },
                        ev => { if (ev.lengthComputable) $("status").textContent = `loading ${Math.round(100 * ev.loaded / ev.total)}%`; });
  $("status").remove();
  for (let i = 0; i < 100 && !(head.lipsync?.en && head.lipsync?.tr); i++) await new Promise(r => setTimeout(r, 100));
  state.ready = true;
} catch (e) {
  $("status").textContent = `could not load the avatar: ${e.message}`;
  state.errors.push(String(e));
}
if (full) $("view").value = "full";
$("view").addEventListener("change", () => head.setView($("view").value));

// --- motions: our own clips inside the GLB (idle, wave, turn), plus TalkingHead's gestures for full bodies --
// TalkingHead plays clips through its own mixer (playAnimation); a clip registered in its cache under a key
// plays without loading a file. The pose is left empty, so TalkingHead's standing pose stays underneath.
// three.js's mixer writes a value only when it changed since the last frame, while TalkingHead rewrites every
// bone from its pose each frame: a held value (the raised upper arm while the forearm waves) would sink back
// into TalkingHead's pose. So after the mixer, the clip's current values are written again.
let playing = null;                                      // { clip, tracks: [[object, property, interpolant]] }
function playClip(name) {
  const clip = (head.animations || []).find(a => a.name === name);
  if (!clip) return false;
  const key = `glb:${name}`;
  if (!head.animClips.find(x => x.url === `${key}-0`)) head.animClips.push({ url: `${key}-0`, clip, pose: { props: {} } });
  head.playAnimation(key, null, clip.duration, 0);
  playing = { clip, tracks: clip.tracks.map(t => {
    const [bone, prop] = t.name.split(".");
    return [head.armature.getObjectByName(bone), prop, t.createInterpolant()];
  }).filter(([o]) => o) };
  return true;
}
const q = new THREE.Quaternion();
head.opt.update = () => {
  const action = playing && head.mixer?.existingAction(playing.clip);
  if (!action) { playing = null; return; }
  const w = action.getEffectiveWeight();
  for (const [o, prop, interp] of playing.tracks) {
    const v = interp.evaluate(action.time);
    if (prop === "quaternion") o.quaternion.slerp(q.fromArray(v), w);
    else if (prop === "position") o.position.lerp(new THREE.Vector3().fromArray(v), w);
  }
};
const GESTURES = full ? ["handup", "thumbup", "shrug", "namaste"] : [];
const clips = (head.animations || []).map(a => a.name).filter(n => n !== "idle");
state.motions = [...clips, ...GESTURES];
if (state.motions.length) {
  for (const n of state.motions) $("motion").add(new Option(GESTURES.includes(n) ? `${n} (gesture)` : n, n));
  $("motion").hidden = $("play").hidden = false;
  $("play").addEventListener("click", () => state.play($("motion").value));
}
state.play = name => {
  if (clips.includes(name)) return playClip(name);
  if (GESTURES.includes(name)) { head.stopAnimation(); head.playGesture(name, 3); return true; }
  return false;
};

// Word timings: syllables (vowel groups) at a speaking pace, stretched to the audio when its length is known.
function timings(text, lang, totalMs = null) {
  const words = text.replace(/[^\p{L}\p{N}'\s-]/gu, " ").split(/\s+/).filter(Boolean);
  const vowels = lang === "tr" ? /[aeıioöuüâîû]+/giu : /[aeiouy]+/giu;
  const syl = words.map(w => Math.max(1, (w.match(vowels) || []).length));
  const perSyl = 210, gap = 60;
  let t = 0;
  const wtimes = [], wdurations = [];
  syl.forEach(s => { wtimes.push(t); wdurations.push(s * perSyl); t += s * perSyl + gap; });
  if (totalMs && t > 0) {
    const k = (totalMs * 0.97) / t;
    for (let i = 0; i < words.length; i++) { wtimes[i] *= k; wdurations[i] *= k; }
    t = totalMs;
  }
  return { words, wtimes, wdurations, total: t };
}

// Chrome lists its voices only after "voiceschanged"
const voicesReady = !("speechSynthesis" in window) || speechSynthesis.getVoices().length ? Promise.resolve()
  : new Promise(r => { speechSynthesis.addEventListener("voiceschanged", r, { once: true }); setTimeout(r, 1500); });

function pickVoice(lang) {
  const voices = speechSynthesis.getVoices();
  const want = lang === "tr" ? "tr" : "en";
  return voices.find(v => v.lang.toLowerCase().startsWith(want) && v.localService)
      || voices.find(v => v.lang.toLowerCase().startsWith(want)) || null;
}

function silent(ms) {
  const sr = head.audioCtx.sampleRate;
  return head.audioCtx.createBuffer(1, Math.max(1, Math.ceil(sr * (ms / 1000 + 0.3))), sr);
}

async function speak(text, lang, audio = null) {
  if (!state.ready || !text.trim()) return;
  head.audioCtx.resume?.();
  const t = timings(text, lang, audio ? audio.duration * 1000 : null);
  const job = { audio: audio || silent(t.total), words: t.words, wtimes: t.wtimes, wdurations: t.wdurations };
  // a new sentence replaces the one being spoken: voice and lips both start over
  head.stopSpeaking();
  if ("speechSynthesis" in window) speechSynthesis.cancel();
  state.speaking = true;
  clearTimeout(state.speakTimer);
  state.speakTimer = setTimeout(() => { state.speaking = false; }, t.total + 500);
  if (audio || !("speechSynthesis" in window)) {
    head.speakAudio(job, { lipsyncLang: lang });
    $("hint").textContent = audio ? "" : "no speech synthesis in this browser: lips only";
    return;
  }
  const u = new SpeechSynthesisUtterance(text);
  u.lang = lang === "tr" ? "tr-TR" : "en-US";
  await voicesReady;
  const voice = pickVoice(lang);
  if (voice) u.voice = voice;
  $("hint").textContent = voice ? `voice: ${voice.name} (browser)` : `no ${u.lang} voice installed: lips only`;
  let started = false;
  const go = () => { if (!started) { started = true; head.speakAudio(job, { lipsyncLang: lang }); } };
  u.onstart = go;
  u.onerror = go;                          // no voice at all: lips only
  setTimeout(go, voice ? 1500 : 300);      // a first utterance can take a while to start; some never fire onstart
  speechSynthesis.speak(u);
}

$("talk").addEventListener("submit", ev => { ev.preventDefault(); speak($("text").value, $("lang").value); });
$("audio").addEventListener("change", async ev => {
  const f = ev.target.files[0];
  if (!f) return;
  try {
    const buf = await head.audioCtx.decodeAudioData(await f.arrayBuffer());
    $("hint").textContent = `${f.name}: lips follow the text above, spread over ${buf.duration.toFixed(1)} s`;
    speak($("text").value, $("lang").value, buf);
  } catch (e) { $("hint").textContent = `could not read ${f.name}: ${e.message}`; }
  ev.target.value = "";
});
state.speak = speak;
