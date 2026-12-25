// Renders the README's talking frames: each avatar speaks in our player (headless Chromium, SwiftShader).
// The player's clock advances 80 ms per screenshot, so the animation is a true 12.5 fps.
//   cd scripts/player_check && npm install && npx playwright install chromium
//   node ../readme_media/make_media.mjs [--out /tmp/readme_frames] [--only ayla] [--shots]   (reads out/NAME/avatar.glb)
//   ../../.venv/bin/python -I ../readme_media/assemble.py /tmp/readme_frames   (writes talking.gif, avatar/*.jpg, before_after.jpg)
// --shots keeps a single PNG per avatar.
import { mkdir, writeFile } from "node:fs/promises";
import { resolve, dirname } from "node:path";
import { fileURLToPath } from "node:url";
import { openStage } from "../player_check/stage.mjs";

const argv = process.argv.slice(2), val = (n, d) => { const i = argv.indexOf(n); return i < 0 ? d : argv[i + 1]; };
const outDir = resolve(val("--out", "/tmp/readme_frames")), only = val("--only", null), shots = argv.includes("--shots");
const root = resolve(dirname(fileURLToPath(import.meta.url)), "../..");
const names = only ? [only] : ["ayla", "deniz", "kerem"], FRAMES = shots ? 1 : 60, STEP = 0.08;
// Each avatar says something different, starting at a different time, so they do not move in lockstep.
const SAYS = {
  ayla: [["hello", 0.15, 0.6], ["I", 0.7, 0.9], ["am", 0.95, 1.2], ["your", 1.3, 1.6], ["new", 1.7, 2.05], ["talking", 2.15, 2.7], ["avatar", 2.8, 3.45]],
  deniz: [["nice", 0.9, 1.25], ["to", 1.3, 1.5], ["meet", 1.55, 1.95], ["you", 2, 2.45], ["I", 2.7, 2.9], ["can", 3, 3.3], ["talk", 3.4, 3.85]],
  kerem: [["good", 0.4, 0.75], ["morning", 0.8, 1.4], ["everyone", 1.5, 2.15], ["let", 2.4, 2.65], ["us", 2.7, 2.95], ["begin", 3, 3.6]],
};

await mkdir(outDir, { recursive: true });
const openness = {};
await Promise.all(names.map(async name => {
  const { page, close } = await openStage(resolve(root, "out", name, "avatar.glb"), { width: 400, height: 400, opt: { background: "#fff" } });
  await page.evaluate(w => {                                  // head and shoulders, camera at eye height
    const e = player.size.eyes;
    player.view({ target: [e.x, e.y - 0.1], height: 0.62 }, 0);
    run(1.5);
    player.say("", { words: w, mute: true });
  }, SAYS[name]);
  openness[name] = [];
  for (let f = 0; f < FRAMES; f++) {
    openness[name].push(await page.evaluate(s => {
      run(s, s / 3);
      const f = player.face;                                  // how far the mouth is open, and the eyes shut
      return [+Math.max(f.jawOpen ?? 0, f.viseme_aa ?? 0, 0.6 * (f.viseme_O ?? 0)).toFixed(3), +f.eyeBlinkLeft.toFixed(3)];
    }, STEP));
    await page.screenshot({ path: `${outDir}/${name}_${String(f).padStart(3, "0")}.png` });
  }
  await close();
}));
await writeFile(`${outDir}/openness.json`, JSON.stringify(openness));
console.log(`wrote ${FRAMES} frames per avatar to ${outDir}`);
