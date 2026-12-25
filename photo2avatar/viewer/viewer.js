// photo2avatar viewer: photo | statue | talking avatar. Served by `photo2avatar view`.
import * as THREE from "three";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { MeshoptDecoder } from "three/addons/libs/meshopt_decoder.module.js";
import { MOODS, Player } from "./player/player.js";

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
const player = window.player = new Player($("avatar"));
try {
  await player.load(info.avatar, ev => {
    if (ev.lengthComputable) $("status").textContent = `loading ${Math.round(100 * ev.loaded / ev.total)}%`;
  });
  $("status").remove();
  state.ready = true;
} catch (e) {
  $("status").textContent = `could not load the avatar: ${e.message}`;
  state.errors.push(String(e));
}
$("view").value = player.viewName ?? "head";
$("view").addEventListener("change", () => player.view($("view").value));
for (const m of Object.keys(MOODS)) $("mood").add(new Option(m, m));
$("mood").addEventListener("change", () => player.mood($("mood").value));

state.motions = player.motions;
state.play = name => player.play(name);
if (state.motions.length) {
  for (const n of state.motions) $("motion").add(new Option(n, n));
  $("motion").hidden = $("play").hidden = false;
  $("play").addEventListener("click", () => state.play($("motion").value));
}

async function speak(text, lang, audio = null) {
  if (!state.ready || !text.trim()) return;
  const over = player.say(text, { lang, audio });
  state.speaking = true;
  setTimeout(() => {
    if (!audio && player.job) {
      $("hint").textContent = player.job.voice ? `voice: ${player.job.voice} (browser)`
        : `no ${lang === "tr" ? "Turkish" : "English"} voice in this browser: lips only`;
    }
  }, 1700);
  await over;
  state.speaking = player.speaking;
}

$("talk").addEventListener("submit", ev => { ev.preventDefault(); speak($("text").value, $("lang").value); });
$("audio").addEventListener("change", async ev => {
  const f = ev.target.files[0];
  if (!f) return;
  try {
    const buf = await player.audio.decodeAudioData(await f.arrayBuffer());
    $("hint").textContent = `${f.name}: the lips follow the text above, over the parts of the sound that speak`;
    speak($("text").value, $("lang").value, buf);
  } catch (e) { $("hint").textContent = `could not read ${f.name}: ${e.message}`; }
  ev.target.value = "";
});
state.speak = speak;
