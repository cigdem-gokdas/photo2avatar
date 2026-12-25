// Close-ups of an avatar's face in our player's light: blinks, visemes and expressions, several angles.
//   (uses the packages of scripts/player_check: run npm install there first)
//   node run.mjs path/to/avatar.glb outdir [--look clay|parts] [--only blink,aa] [--light '{"key":3}']
import { mkdir, writeFile } from "node:fs/promises";
import { resolve } from "node:path";
import { openStage } from "../player_check/stage.mjs";

const argv = process.argv.slice(2);
const val = n => { const i = argv.indexOf(n); return i < 0 ? null : argv.splice(i, 2)[1]; };
const look = val("--look"), light = val("--light"), only = val("--only")?.split(",");
const [glb, out] = argv;
if (!glb || !out) { console.error("usage: node run.mjs avatar.glb outdir"); process.exit(2); }
const both = (k, v) => ({ [k + "Left"]: v, [k + "Right"]: v });
const SHOTS = [
  ["rest", {}, "face", 0], ["rest35", {}, "face", 35], ["rest-35", {}, "face", -35], ["rest75", {}, "face", 75],
  ["neck", {}, "neck", 0], ["neck30", {}, "neck", 30],
  ["eyes", {}, "eyes", 0], ["blink30", both("eyeBlink", 0.3), "eyes", 0], ["blink60", both("eyeBlink", 0.6), "eyes", 0],
  ["blink", both("eyeBlink", 1), "eyes", 0], ["blink_35", both("eyeBlink", 1), "eyes", 35],
  ["wide", { ...both("eyeWide", 1), browInnerUp: 0.8 }, "eyes", 0],
  ["squint", { ...both("eyeSquint", 1), ...both("browDown", 0.8) }, "eyes", 0],
  ["mouth", {}, "mouth", 0], ["aa50", { viseme_aa: 0.5 }, "mouth", 0], ["aa", { viseme_aa: 1 }, "mouth", 0],
  ["aa_30", { viseme_aa: 1 }, "mouth", 30], ["O", { viseme_O: 1 }, "mouth", 0], ["U", { viseme_U: 1 }, "mouth", 0],
  ["E", { viseme_E: 1 }, "mouth", 0], ["I", { viseme_I: 1 }, "mouth", 0], ["FF", { viseme_FF: 1 }, "mouth", 0],
  ["PP", { viseme_PP: 1 }, "mouth", 0], ["jaw", { jawOpen: 0.7 }, "mouth", 0],
  ["smile", both("mouthSmile", 0.8), "mouth", 0], ["smile_face", { ...both("mouthSmile", 0.7), ...both("eyeSquint", 0.3) }, "face", 0],
  ["talk", { viseme_aa: 0.7, ...both("eyeBlink", 1) }, "face", 0], ["talk35", { viseme_aa: 0.7, ...both("eyeBlink", 1) }, "face", 35],
];
const { page, close } = await openStage(glb, { width: 480, height: 480, opt: light ? { light: JSON.parse(light) } : {} });
const parts = await page.evaluate(mode => {
  // clay: no textures, only shape and shading; parts: one colour per mesh
  const colours = [0xd8a080, 0x4060ff, 0x20c040, 0xf0f020, 0xff30c0, 0x30e0e0, 0xff8020, 0x8040c0], parts = {};
  let n = 0;
  if (mode) player.avatar.traverse(o => { if (o.isMesh) {
    const c = mode === "clay" ? 0x907060 : colours[n++ % colours.length];
    parts[o.name] = c.toString(16);
    o.material = new THREE.MeshStandardMaterial({ color: c, roughness: 0.8, side: o.material.side }); } });
  for (const [b, q, p] of player.rest) { b.quaternion.copy(q); b.position.copy(p); }
  const cam = new THREE.PerspectiveCamera(20, 1, 0.02, 20), root = player.avatar;
  // look: "face" | "eyes" | "mouth" | "neck"; yaw in degrees (positive: camera to the avatar's left)
  window.shot = (morphs, look, yaw) => {
    for (const m of player.meshes) for (const [k, i] of Object.entries(m.morphTargetDictionary)) m.morphTargetInfluences[i] = morphs[k] ?? 0;
    root.updateMatrixWorld(true);
    const e = ["LeftEye", "RightEye"].map(n => player.bones[n].getWorldPosition(new THREE.Vector3()));
    const c = e[0].clone().add(e[1]).multiplyScalar(0.5), ipd = e[0].distanceTo(e[1]);
    const span = { face: 4.4, eyes: 2.1, mouth: 1.9, neck: 7 }[look] * ipd;
    c.y -= { face: 0.75, eyes: 0, mouth: 1.15, neck: 2 }[look] * ipd;
    const d = span / 2 / Math.tan(Math.PI / 18), a = yaw * Math.PI / 180;
    cam.position.set(c.x + d * Math.sin(a), c.y, c.z + d * Math.cos(a));
    cam.lookAt(c); cam.updateMatrixWorld();
    player.renderer.render(player.scene, cam);
    return player.renderer.domElement.toDataURL("image/png");
  };
  return parts;
}, look);
await mkdir(out, { recursive: true });
if (look) console.log(parts);
for (const [name, morphs, view, yaw] of SHOTS.filter(s => !only || only.includes(s[0]))) {
  const url = await page.evaluate(a => window.shot(...a), [morphs, view, yaw]);
  await writeFile(resolve(out, `${name}.png`), Buffer.from(url.split(",")[1], "base64"));
}
await close();
console.log("WROTE", out);
