// photo2avatar player: shows an avatar GLB, keeps it alive (breathing, blinks, gaze), plays the motions inside
// the file and lets it talk. Needs three.js only.
//
//   import { Player } from "./player.js";
//   const p = new Player(document.getElementById("stage"));
//   await p.load("avatar.glb");
//   p.say("Merhaba!", { lang: "tr" });     // the browser's voice; or { audio: AudioBuffer }
//   p.play("wave");  p.view("full");  p.mood("happy");
//   await p.walkTo(1, 0.5);  await p.tap(point);     // full bodies: go there, touch something
//
// The avatar moves in layers, each frame from the bottom up: the rest pose, the looping "idle" clip, motions
// fading in and out over it, then the head's own small turns. A motion touches only the bones it has tracks for.
import * as THREE from "three";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { RoomEnvironment } from "three/addons/environments/RoomEnvironment.js";
import { MeshoptDecoder } from "three/addons/libs/meshopt_decoder.module.js";
import { LipTrack, listen, place, split } from "./lips.js";

const FADE = 0.3;                                             // s, motions in and out
const EYE_RANGE = 30, HEAD_YAW = 14, HEAD_PITCH = 8;          // degrees
const both = (k, v) => ({ [k + "Left"]: v, [k + "Right"]: v });
export const MOODS = {
  neutral: {},
  happy: { ...both("mouthSmile", 0.5), ...both("cheekSquint", 0.25), ...both("eyeSquint", 0.12), browInnerUp: 0.1 },
  sad: { ...both("mouthFrown", 0.45), browInnerUp: 0.5, ...both("eyeSquint", 0.1) },
  angry: { ...both("browDown", 0.7), ...both("mouthPress", 0.3), ...both("noseSneer", 0.2) },
  surprised: { browInnerUp: 0.7, ...both("browOuterUp", 0.6), ...both("eyeWide", 0.5), jawOpen: 0.12 },
};
const clamp = (x, a, b) => Math.min(b, Math.max(a, x));
const smooth = x => { x = clamp(x, 0, 1); return x * x * (3 - 2 * x); };
const RAD = Math.PI / 180;
const TOUCH = 0.45;                                           // share of the tap at which the finger is there
const TURN = 5;                                               // rad/s, turning while walking
const turned = a => Math.atan2(Math.sin(a), Math.cos(a));     // the short way round

/** A small repeatable random source: the same seed gives the same blinks (for recordings and tests). */
function dice(seed) {
  let s = seed >>> 0 || 1;
  return () => { s ^= s << 13; s ^= s >>> 17; s ^= s << 5; return (s >>> 0) / 4294967296; };
}

/** One clip of the file, sampled by us: bone -> value at a time. */
class Motion {
  constructor(clip, root) {
    this.name = clip.name;
    this.duration = clip.duration;
    this.tracks = clip.tracks.map(t => {
      const cut = t.name.lastIndexOf("."), bone = root.getObjectByName(t.name.slice(0, cut));
      return { bone, kind: t.name.slice(cut + 1), curve: t.createInterpolant() };
    }).filter(t => t.bone && (t.kind === "quaternion" || t.kind === "position"));
  }

  apply(time, weight) {
    for (const { bone, kind, curve } of this.tracks) {
      const v = curve.evaluate(time);
      if (kind === "quaternion") bone.quaternion.slerp(Motion.q.fromArray(v).normalize(), weight);
      else bone.position.lerp(Motion.p.fromArray(v), weight);
    }
  }
}
Motion.q = new THREE.Quaternion();
Motion.p = new THREE.Vector3();

export class Player {
  /** options: background (css colour, default see-through), controls (true), manual (false: runs by itself;
   *  true: call tick(seconds)), seed, light {key, fill, rim, room, exposure}, pixelRatio */
  constructor(stage, options = {}) {
    this.stage = stage;
    this.opt = { controls: true, manual: false, seed: (Math.random() * 1e9) | 0, pixelRatio: window.devicePixelRatio, ...options };
    const light = { key: 2.3, fill: 1.0, rim: 0.7, room: 0.95, exposure: 1.2, ...options.light };
    this.random = dice(this.opt.seed);
    const r = this.renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, preserveDrawingBuffer: !!this.opt.manual });
    r.setPixelRatio(this.opt.pixelRatio);
    r.toneMapping = THREE.NeutralToneMapping;                 // keeps the photo's colours; film curves shift them
    r.toneMappingExposure = light.exposure;
    stage.appendChild(r.domElement);
    this.scene = new THREE.Scene();
    if (this.opt.background) this.scene.background = new THREE.Color(this.opt.background);
    const pmrem = new THREE.PMREMGenerator(r);
    this.scene.environment = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
    this.scene.environmentIntensity = light.room;
    pmrem.dispose();
    // a window in front and to one side, its bounce from the other, a weak edge light from behind
    for (const [name, x, y, z] of [["key", 1.2, 1.4, 2.4], ["fill", -2, 0.4, 1.6], ["rim", -0.8, 1.6, -2]]) {
      const l = new THREE.DirectionalLight(0xffffff, light[name]);
      l.position.set(x, y, z);
      this.scene.add(l);
    }
    this.camera = new THREE.PerspectiveCamera(20, 1, 0.05, 60);
    this.camera.position.set(0, 1.6, 3);
    if (this.opt.controls) {
      this.controls = new OrbitControls(this.camera, r.domElement);
      this.controls.enableDamping = true;
      this.controls.addEventListener("start", () => { this.move = null; });
    }
    this.watch = new ResizeObserver(() => this.resize());
    this.watch.observe(stage);
    this.resize();
    this.time = 0;
    this.active = [];
    this.face = {};
    this.moodNow = {};
    this.moodName = "neutral";
    this.motions = [];
    this.speaking = false;
    if (!this.opt.manual) {
      let last = performance.now();
      r.setAnimationLoop(now => { this.tick(Math.min(0.1, (now - last) / 1000)); last = now; });
    }
  }

  resize() {
    const w = this.stage.clientWidth || 1, h = this.stage.clientHeight || 1;
    this.renderer.setSize(w, h);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    if (this.avatar) this.view(this.viewName, 0);
  }

  async load(url, onProgress) {
    const gltf = await new GLTFLoader().setMeshoptDecoder(MeshoptDecoder).loadAsync(url, onProgress);
    if (this.avatar) this.scene.remove(this.avatar, this.shadow);
    this.stop();
    const root = this.avatar = gltf.scene;
    this.scene.add(root);
    this.bones = {};
    this.rest = [];
    this.meshes = [];
    root.traverse(o => {
      if (o.isBone) { this.bones[o.name] = o; this.rest.push([o, o.quaternion.clone(), o.position.clone()]); }
      if (o.isMesh) o.frustumCulled = false;                 // a skinned mesh leaves its rest-pose box
      if (o.morphTargetDictionary) this.meshes.push(o);
    });
    this.keys = new Set(this.meshes.flatMap(m => Object.keys(m.morphTargetDictionary)));
    this.clips = Object.fromEntries(gltf.animations.map(c => [c.name, new Motion(c, root)]));
    this.motions = Object.keys(this.clips).filter(n => n !== "idle");
    this.trip?.done(false);
    this.trip = null;
    this.focus = null;                                       // a point to look at instead of the camera
    this.stride = { t: 0, weight: 0, speed: 0, pace: 1 };
    this.active = [];
    root.updateMatrixWorld(true);
    const at = n => this.bones[n]?.getWorldPosition(new THREE.Vector3());
    const box = new THREE.Box3();                            // tiny meshes only mark the floor under a bust
    root.traverse(o => { if (o.isMesh && o.geometry.attributes.position.count > 50) box.expandByObject(o); });
    const eyes = [at("LeftEye"), at("RightEye")].filter(Boolean);
    this.size = { box, eyes: eyes.length ? eyes[0].clone().add(eyes[eyes.length - 1]).multiplyScalar(0.5) : at("Head"),
                  hips: at("Hips"), neck: at("Neck") };
    const feet = at("LeftFoot");
    this.full = !!feet && Math.abs(feet.y - box.min.y) < 0.25 * (this.size.eyes.y - box.min.y);
    this.shadow = this.floor();
    this.scene.add(this.shadow);
    this.nextBlink = this.time + 1.5;
    this.gaze = { yaw: 0, pitch: 0, toYaw: 0, toPitch: 0, next: 0, head: [0, 0] };
    this.view(this.full ? "full" : "head", 0);
    this.headTurn();                                         // remembers how the head stands before anybody walks
    if (this.clips.walk) this.stride.speed = this.footSpeed(this.clips.walk);
    this.pose(0);
    return this;
  }

  /** A soft dark spot under the feet, so a standing avatar does not float. */
  floor() {
    const c = document.createElement("canvas");
    c.width = c.height = 128;
    const g = c.getContext("2d"), shade = g.createRadialGradient(64, 64, 4, 64, 64, 64);
    shade.addColorStop(0, "rgba(0,0,0,.42)");
    shade.addColorStop(0.5, "rgba(0,0,0,.14)");
    shade.addColorStop(1, "rgba(0,0,0,0)");
    g.fillStyle = shade;
    g.fillRect(0, 0, 128, 128);
    const m = new THREE.Mesh(new THREE.PlaneGeometry(0.95, 0.75),
      new THREE.MeshBasicMaterial({ map: new THREE.CanvasTexture(c), transparent: true, depthWrite: false, toneMapped: false }));
    m.rotation.x = -Math.PI / 2;
    const f = this.bones.LeftFoot?.getWorldPosition(new THREE.Vector3()), h = this.size.hips;
    m.position.set(h?.x ?? 0, this.size.box.min.y + 0.002, (f?.z ?? 0) + 0.05);
    m.visible = this.full;
    m.userData.at = m.position.clone();
    return m;
  }

  /** Camera: "head", "upper" or "full"; or { target, height } in metres. `seconds` for the way there. */
  view(name, seconds = 0.8) {
    this.viewName = name;
    const { box, eyes, hips } = this.size, top = box.max.y;
    const [low, high] = typeof name === "object" ? [name.target[1] - name.height / 2, name.target[1] + name.height / 2]
      : name === "full" ? [box.min.y - 0.06, top + 0.08]
      : name === "upper" ? [Math.max(box.min.y, (hips?.y ?? box.min.y) - 0.05), top + 0.1]
      : [eyes.y - 0.3, Math.max(top + 0.05, eyes.y + 0.2)];
    const h = high - low, wide = name === "full" ? 0.9 : name === "upper" ? 0.75 : 0;
    const d = Math.max(h, wide / this.camera.aspect) / 2 / Math.tan(this.camera.fov * RAD / 2);
    const x = typeof name === "object" ? name.target[0] : eyes.x, z = eyes.z - 0.08;
    const target = new THREE.Vector3(x, (low + high) / 2, z);
    const from = this.controls?.target ?? this.aim ?? target;
    this.move = { t: 0, seconds, target, position: new THREE.Vector3(x, name === "head" ? eyes.y : target.y, z + d),
                  target0: from.clone(), position0: this.camera.position.clone() };
    if (!seconds) this.moveCamera(0);
  }

  moveCamera(dt) {
    const m = this.move;
    if (m) {
      m.t += dt;
      const k = m.seconds ? smooth(m.t / m.seconds) : 1;
      this.camera.position.lerpVectors(m.position0, m.position, k);
      this.aim = m.target0.clone().lerp(m.target, k);
      if (this.controls) this.controls.target.copy(this.aim); else this.camera.lookAt(this.aim);
      if (k >= 1) this.move = null;
    }
    this.controls?.update();
  }

  /** Play a motion of the file; it fades in over what is playing. Returns false for an unknown name. */
  play(name) {
    const m = this.clips?.[name];
    if (!m || name === "idle") return false;
    for (const a of this.active) a.leave ??= a.t;
    this.active.push({ motion: m, t: 0, leave: null });
    return true;
  }

  /** Metres per second at which the planted foot of the walk goes back: the pace that does not slide. */
  footSpeed(walk) {
    const z = [0.15, 0.4].map(k => {
      walk.apply(k * walk.duration, 1);
      this.avatar.updateMatrixWorld(true);
      return this.bones.LeftFoot.getWorldPosition(new THREE.Vector3()).z;
    });
    return (z[0] - z[1]) / (0.25 * walk.duration);
  }

  /** Walk to (x, z) on the floor, then turn: `face` is a heading in radians (0 looks along +z), null keeps the last one;
   *  `pace` 1.5 is half as fast again.
   *  Resolves to true on arrival, to false if another walk or stop() came first. A file without "walk" jumps there. */
  walkTo(x, z, { face = 0, pace = 1 } = {}) {
    this.trip?.done(false);
    this.trip = null;
    if (!this.clips?.walk) {
      this.avatar.position.set(x, this.avatar.position.y, z);
      if (face !== null) this.avatar.rotation.y = face;
      this.follow();
      return Promise.resolve(true);
    }
    return new Promise(done => { this.trip = { x, z, face, pace, done }; });
  }

  /** Touch a point (THREE.Vector3) with the right index finger; without one, whatever is in front of the shoulder.
   *  Resolves at the touch, to false for a file without "tap". */
  tap(point = null) {
    if (!this.play("tap")) return Promise.resolve(false);
    const a = this.active[this.active.length - 1];
    a.point = point;
    return new Promise(done => { a.touch = done; });
  }

  /** One step of the way. The walk's weight is also its pace, so the feet stay where they are put. */
  travel(dt) {
    const s = this.stride, p = this.avatar.position, trip = this.trip;
    let want = 0, turn = 0;
    if (trip) {
      s.pace = trip.pace;
      const dx = trip.x - p.x, dz = trip.z - p.z, far = Math.hypot(dx, dz);
      if (!trip.there && far > 0.03) {
        const off = turned(Math.atan2(dx, dz) - this.avatar.rotation.y);
        turn = off;
        want = Math.abs(off) > 1.2 ? 0.35 : clamp(far / (0.35 * s.speed), 0.3, 1);
        const step = Math.min(far, s.speed * smooth(s.weight) * s.pace * dt * Math.max(0, Math.cos(off)));
        p.x += dx / far * step;
        p.z += dz / far * step;
      } else {
        trip.there = true;
        turn = trip.face === null ? 0 : turned(trip.face - this.avatar.rotation.y);
        want = Math.abs(turn) > 0.25 ? 0.35 : 0;              // small steps while turning on the spot
        if (Math.abs(turn) < 0.02) { this.trip = null; trip.done(true); }
      }
      this.avatar.rotation.y += clamp(turn * 8 * dt, -TURN * dt, TURN * dt);
      this.follow();
    }
    s.weight += clamp(want - s.weight, -dt / 0.25, dt / 0.25);
    if (s.weight > 0) {
      s.t = (s.t + dt * s.pace) % this.clips.walk.duration;
      this.clips.walk.apply(s.t, smooth(s.weight));
    } else s.t = 0;
  }

  /** The shadow goes where the avatar goes. */
  follow() {
    this.shadow.position.copy(this.shadow.userData.at).applyAxisAngle(THREE.Object3D.DEFAULT_UP, this.avatar.rotation.y)
      .add(this.avatar.position);
  }

  /** Turn the arm so that the finger of a tap points at its point. */
  point(at, weight) {
    const arm = this.bones.RightArm, tip = this.bones.RightHandIndex4;
    if (!arm || !tip) return;
    this.avatar.updateMatrixWorld(true);
    const from = arm.getWorldPosition(new THREE.Vector3());
    const now = tip.getWorldPosition(new THREE.Vector3()).sub(from).normalize();
    const q = new THREE.Quaternion().setFromUnitVectors(now, at.clone().sub(from).normalize());
    const parent = arm.parent.getWorldQuaternion(new THREE.Quaternion());
    q.premultiply(parent.clone().invert()).multiply(parent);
    arm.quaternion.premultiply(new THREE.Quaternion().slerp(q, weight));
  }

  /** Stop motions, walking and speech. */
  stop() {
    this.trip?.done(false);
    this.trip = null;
    for (const a of this.active) a.leave ??= a.t;
    this.hush();
  }

  mood(name) {
    if (!(name in MOODS)) return false;
    this.moodName = name;
    return true;
  }

  // --- speech -------------------------------------------------------------------------------------------
  /** Say a text. options: lang "en" | "tr"; audio: an AudioBuffer of the text being spoken; words: exact timings
   *  [[word, start, end], ...] in seconds; mute: lips only. Resolves when it is over; `voice` names the voice used. */
  say(text, { lang = "en", audio = null, words = null, mute = false } = {}) {
    this.hush();
    const list = words ? words.flatMap(([w, a, b]) => split(w, lang).slice(0, 1).map(x => ({ ...x, start: a, end: b })))
      : split(text, lang);
    if (!list.length) return Promise.resolve({ voice: null });
    let heard = null;
    if (audio && !words) {
      heard = listen(audio.getChannelData(0), audio.sampleRate);
      place(list, audio.duration, heard.spans);
    } else if (!words) place(list);
    const job = this.job = { track: new LipTrack(list, heard?.loud), list, t: 0, running: false, voice: null, beats: this.beats(list) };
    this.speaking = true;
    const over = new Promise(r => { job.done = r; });
    if (audio) this.playSound(job, audio);
    else if (mute || !("speechSynthesis" in window)) job.running = true;
    else this.browserVoice(job, text, lang);
    return over;
  }

  /** Stop talking at once; the mouth closes softly. */
  hush() {
    const job = this.job;
    if (!job) return;
    this.job = null;
    this.speaking = false;
    try { job.source?.stop(); } catch { /* it was over already */ }
    if (job.utterance) speechSynthesis.cancel();
    job.done?.({ voice: job.voice });
  }

  get audio() { return this.context ??= new AudioContext(); }

  playSound(job, buffer) {
    const c = this.audio;
    c.resume();
    job.source = c.createBufferSource();
    job.source.buffer = buffer;
    job.source.connect(c.destination);
    job.source.start();
    const t0 = c.currentTime;
    job.clock = () => c.currentTime - t0 - (c.outputLatency || 0);          // the lips follow what is heard
    job.running = true;
  }

  async browserVoice(job, text, lang) {
    const synth = speechSynthesis;
    if (!synth.getVoices().length) {                                        // Chrome lists them a moment later
      await new Promise(r => { synth.addEventListener("voiceschanged", r, { once: true }); setTimeout(r, 1500); });
    }
    if (this.job !== job) return;
    const fits = synth.getVoices().filter(v => v.lang.toLowerCase().startsWith(lang));
    const voice = fits.find(v => v.localService) ?? fits[0];
    if (!voice) { job.running = true; return; }                             // lips only
    job.voice = voice.name;
    const u = job.utterance = new SpeechSynthesisUtterance(text);
    u.lang = voice.lang;
    u.voice = voice;
    const go = () => { if (this.job === job) job.running = true; };
    u.onstart = go;
    u.onerror = go;
    // the voice says where it is at each word: jump there, and keep its pace for the words to come
    u.onboundary = e => {
      if (this.job !== job || (e.name && e.name !== "word")) return;
      const w = job.list.find(x => x.at + x.text.length > e.charIndex);
      if (w) { job.running = true; job.shift = w.start - job.t; }
    };
    u.onend = () => { if (this.job === job) job.t = Math.max(job.t, job.track.end); };
    setTimeout(go, 1500);                                                   // some voices never report a start
    synth.speak(u);
  }

  /** Small nods on some words: a talking head is never still. */
  beats(list) {
    const out = [];
    let last = -1;
    for (const w of list) {
      if (w.start - last < 0.7 || w.phones.length < 3 || this.random() < 0.35) continue;
      out.push([w.start, (w.end - w.start) * 0.5 + 0.25, (0.6 + 0.6 * this.random()) * 2.4, (this.random() - 0.5) * 3]);
      last = w.start;
    }
    return out;
  }

  // --- every frame ----------------------------------------------------------------------------------------
  tick(dt) {
    this.time += dt;
    if (this.avatar) {
      this.pose(dt);
      this.expression(dt);
    }
    this.moveCamera(dt);
    this.renderer.render(this.scene, this.camera);
  }

  pose(dt) {
    for (const [bone, q, p] of this.rest) { bone.quaternion.copy(q); bone.position.copy(p); }
    const idle = this.clips.idle;
    if (idle) idle.apply(this.time % idle.duration, 1);
    if (this.clips.walk) this.travel(dt);
    for (const a of this.active) {
      a.t += dt;
      const end = a.motion.duration, out = a.leave === null ? (end - a.t) / FADE : 1 - (a.t - a.leave) / FADE;
      a.weight = smooth(a.t / FADE) * smooth(out);
      if (a.weight > 0) a.motion.apply(Math.min(a.t, end), a.weight);
      if (a.point) this.point(a.point, a.weight * smooth((a.t - 0.2) / 0.3) * smooth((end - 0.2 - a.t) / 0.4));
      if (a.touch && (a.leave !== null || a.t > TOUCH * end)) { a.touch(a.leave === null); a.touch = null; }
    }
    this.active = this.active.filter(a => a.t < a.motion.duration && (a.leave === null || a.t - a.leave < FADE));
  }

  expression(dt) {
    const want = {}, add = (k, v) => { want[k] = (want[k] ?? 0) + v; };
    // mood, moving slowly to a new one; less of it around the mouth while talking
    const mood = MOODS[this.moodName];
    for (const k of new Set([...Object.keys(mood), ...Object.keys(this.moodNow)])) {
      const v = this.moodNow[k] = (this.moodNow[k] ?? 0) + ((mood[k] ?? 0) - (this.moodNow[k] ?? 0)) * (1 - Math.exp(-dt * 4));
      if (v > 1e-3) add(k, this.job?.running && /^(mouth|jaw)/.test(k) ? v * 0.5 : v);
    }
    // lips
    let nod = 0, tilt = 0;
    const job = this.job;
    if (job?.running) {
      if (job.clock) job.t = job.clock();
      else {
        const s = clamp(job.shift ?? 0, -0.6 * dt, 2 * dt);                 // catch up with the voice, no jumps
        job.t += dt + s;
        job.shift = (job.shift ?? 0) - s;
      }
      for (const [k, v] of Object.entries(job.track.at(job.t))) add(k, v);
      for (const [start, long, deg, side] of job.beats) {
        const x = (job.t - start) / long;
        if (x > 0 && x < 1) { nod += deg * Math.sin(Math.PI * x) ** 2; tilt += side * Math.sin(Math.PI * x) ** 2; }
      }
      if (nod > 0) add("browInnerUp", nod * 0.05);
      if (job.t > job.track.end) this.hush();
    }
    this.look(dt, add, nod, tilt);
    this.blink(add);
    // the mouth follows fast, everything else a little softer
    for (const k of this.keys) {
      const v = clamp(want[k] ?? 0, 0, 1), old = this.face[k] ?? 0;
      const rate = k.startsWith("eyeBlink") ? Infinity : k.startsWith("viseme") ? 38 : 22;
      this.face[k] = Math.abs(v - old) < 1e-4 ? v : old + (v - old) * (1 - Math.exp(-dt * rate));
    }
    for (const m of this.meshes) {
      for (const k in m.morphTargetDictionary) m.morphTargetInfluences[m.morphTargetDictionary[k]] = this.face[k];
    }
  }

  blink(add) {
    if (this.time >= this.nextBlink) {
      this.blinkAt = this.time;
      this.nextBlink = this.time + (this.random() < 0.15 ? 0.35 : 2 + 3.5 * this.random());
    }
    const t = this.time - (this.blinkAt ?? -9);
    const lid = t < 0.08 ? smooth(t / 0.08) : t < 0.12 ? 1 : 1 - smooth((t - 0.12) / 0.16);
    if (lid > 0) { add("eyeBlinkLeft", lid); add("eyeBlinkRight", lid); }
  }

  /** Eyes on the camera when it is in front, with small jumps; the head follows part of the way. */
  look(dt, add, nod, tilt) {
    const head = this.bones.Head, g = this.gaze;
    if (!head) return;
    this.avatar.updateMatrixWorld(true);
    // where the head looks, from the bones (its rest pose looks along +z)
    const q = this.headTurn(), from = this.eyePoint();
    const to = (this.focus ?? this.camera.position).clone().sub(from).applyQuaternion(q.clone().invert());
    let yaw = Math.atan2(to.x, to.z) / RAD, pitch = Math.atan2(to.y, Math.hypot(to.x, to.z)) / RAD;
    if (Math.abs(yaw) > 55 || Math.abs(pitch) > 40) yaw = pitch = 0;                     // behind it: look ahead
    if (this.time >= g.next) {
      const away = this.random() < 0.18;                                                // a short glance aside
      g.toYaw = (this.random() - 0.5) * (away ? 16 : 2.5);
      g.toPitch = (this.random() - 0.5) * (away ? 8 : 2);
      g.next = this.time + (away ? 0.5 + 0.5 * this.random() : 0.8 + 2.2 * this.random());
    }
    const snap = 1 - Math.exp(-dt * 45);
    g.yaw += (g.toYaw - g.yaw) * snap;
    g.pitch += (g.toPitch - g.pitch) * snap;
    const slow = 1 - Math.exp(-dt * 3);
    g.head[0] += (clamp(yaw * 0.45, -HEAD_YAW, HEAD_YAW) - g.head[0]) * slow;
    g.head[1] += (clamp(pitch * 0.4, -HEAD_PITCH, HEAD_PITCH) - g.head[1]) * slow;
    const drift = Math.sin(this.time * 0.53) * 0.8 + Math.sin(this.time * 0.31 + 1) * 0.7;
    this.turnHead(g.head[0] + drift, nod - g.head[1] + Math.sin(this.time * 0.41) * 0.5, tilt + Math.sin(this.time * 0.27) * 0.8);
    const ey = clamp((yaw - g.head[0] + g.yaw) / EYE_RANGE, -1, 1), ep = clamp((pitch - g.head[1] + g.pitch) / EYE_RANGE, -1, 1);
    add(ey > 0 ? "eyeLookOutLeft" : "eyeLookInLeft", Math.abs(ey));
    add(ey > 0 ? "eyeLookInRight" : "eyeLookOutRight", Math.abs(ey));
    for (const s of ["Left", "Right"]) add((ep > 0 ? "eyeLookUp" : "eyeLookDown") + s, Math.abs(ep));
  }

  eyePoint() {
    const e = ["LeftEye", "RightEye"].map(n => this.bones[n]).filter(Boolean);
    const p = new THREE.Vector3(), v = new THREE.Vector3();
    if (!e.length) return this.bones.Head.getWorldPosition(p);
    for (const b of e) p.add(b.getWorldPosition(v));
    return p.divideScalar(e.length);
  }

  /** World rotation of the head away from its rest pose. */
  headTurn() {
    const head = this.bones.Head, now = head.getWorldQuaternion(new THREE.Quaternion());
    if (!this.headRest) this.headRest = new Map();
    if (!this.headRest.has(this.avatar)) {
      let q = new THREE.Quaternion();                          // the chain of rest rotations up to the scene
      for (let o = head; o; o = o.parent) {
        const r = this.rest.find(([b]) => b === o);
        q = (r ? r[1].clone() : o.quaternion.clone()).multiply(q);
      }
      this.headRest.set(this.avatar, q.invert());
    }
    return now.multiply(this.headRest.get(this.avatar));
  }

  /** Turn head and neck by degrees about the avatar's own axes, on top of the pose. */
  turnHead(yaw, pitch, roll) {
    const body = this.headTurn();
    for (const [name, share] of [["Neck", 0.4], ["Head", 0.6]]) {
      const b = this.bones[name];
      if (!b) continue;
      const d = new THREE.Quaternion().setFromEuler(new THREE.Euler(pitch * share * RAD, yaw * share * RAD, roll * share * RAD));
      const world = body.clone().multiply(d).multiply(body.clone().invert());            // about the head's own axes
      const parent = b.parent.getWorldQuaternion(new THREE.Quaternion());
      b.quaternion.premultiply(parent.clone().invert().multiply(world).multiply(parent));
      b.updateWorldMatrix(false, true);
    }
  }

  dispose() {
    this.hush();
    this.watch.disconnect();
    this.renderer.setAnimationLoop(null);
    this.controls?.dispose();
    this.scene.traverse(o => { o.geometry?.dispose(); [o.material].flat().forEach(m => { m?.map?.dispose(); m?.dispose(); }); });
    this.renderer.dispose();
    this.renderer.domElement.remove();
    this.context?.close();
  }
}
