// Renders the README's talking frames: each avatar speaks in TalkingHead (headless Chromium, SwiftShader).
// The page clock is paused and advanced 80 ms per screenshot, so the animation is a true 12.5 fps.
//   cd scripts/readme_media && npm install && npx playwright install chromium
//   node make_media.mjs [--out /tmp/readme_frames] [--only ayla] [--shots]   (reads ../../out/NAME/avatar.glb)
//   ../../.venv/bin/python -I assemble.py /tmp/readme_frames     (writes talking.gif, avatar/*.jpg, before_after.jpg)
// --shots keeps a single 400x400 PNG per avatar for tuning the camera without the whole sequence.
import { createServer } from "node:http";
import { readFile, mkdir, writeFile } from "node:fs/promises";
import { resolve, dirname } from "node:path";
import { fileURLToPath } from "node:url";
import { chromium } from "playwright";

const argv = process.argv.slice(2), val = (n, d) => { const i = argv.indexOf(n); return i < 0 ? d : argv[i + 1]; };
const outDir = resolve(val("--out", "/tmp/readme_frames")), only = val("--only", null), shots = argv.includes("--shots");
const here = dirname(fileURLToPath(import.meta.url)), root = resolve(here, "../..");
const names = (only ? [only] : ["ayla", "deniz", "kerem"]);
const FRAMES = shots ? 1 : 60, STEP = 80, WARMUP = 20;
// Camera: head and shoulders, camera at each avatar's eye height (see media.html): span = visible height in m.
const CAM = JSON.parse(process.env.CAM || '{"span":0.84,"below":0}');
const LIGHT = JSON.parse(process.env.LIGHT || '{"lightAmbientIntensity":0.8,"lightDirectIntensity":10}');
// Each avatar says something different, starting at a different time, so they do not move in lockstep.
const SAYS = {
  ayla: [["hello", 150, 450], ["I", 700, 200], ["am", 950, 250], ["your", 1300, 300], ["new", 1700, 350], ["talking", 2150, 550], ["avatar", 2800, 650]],
  deniz: [["nice", 900, 350], ["to", 1300, 200], ["meet", 1550, 400], ["you", 2000, 450], ["I", 2700, 200], ["can", 3000, 300], ["talk", 3400, 450]],
  kerem: [["good", 400, 350], ["morning", 800, 600], ["everyone", 1500, 650], ["let", 2400, 250], ["us", 2700, 250], ["begin", 3000, 600]],
};

const server = createServer(async (req, res) => {
  const p = new URL(req.url, "http://x").pathname;
  const m = p.match(/^\/glb\/(\w+)$/);
  const f = p === "/media.html" ? [resolve(here, "media.html"), "text/html"]
    : m ? [resolve(root, "out", m[1], "avatar.glb"), "model/gltf-binary"] : null;
  if (!f) { res.writeHead(404); res.end(); return; }
  try { const b = await readFile(f[0]); res.writeHead(200, { "Content-Type": f[1] }); res.end(b); }
  catch { res.writeHead(404); res.end(); }
}).listen(0, "127.0.0.1");
await new Promise(r => server.once("listening", r));
const base = `http://127.0.0.1:${server.address().port}`;

const browser = await chromium.launch({ args: ["--use-angle=swiftshader", "--enable-unsafe-swiftshader"] });
await mkdir(outDir, { recursive: true });
const pages = [];
for (const name of names) {
  const page = await browser.newPage({ viewport: { width: 400, height: 560 } });
  page.on("pageerror", e => console.error(name, "pageerror:", e.message));
  await page.clock.install();
  const q = `glb=/glb/${name}&cam=${encodeURIComponent(JSON.stringify(CAM))}&light=${encodeURIComponent(JSON.stringify(LIGHT))}`;
  await page.goto(`${base}/media.html?${q}`);
  if (!await page.evaluate(() => window.ready)) throw new Error(`${name}: ${await page.evaluate(() => window.errors.join("\n"))}`);
  pages.push(page);
}
// Freeze the clocks (all avatars advance in lockstep), let the camera settle, then start talking.
for (const p of pages) await p.clock.pauseAt(await p.evaluate(() => Date.now()) + 1000);
const advance = async ms => { for (const p of pages) await p.clock.runFor(ms); };
await advance(6000);                                   // camera move + idle pose
if (!shots) { for (let i = 0; i < WARMUP; i++) await advance(STEP); }
for (const [i, p] of pages.entries()) await p.evaluate(w => window.say(w, 5), SAYS[names[i]]);
const openness = Object.fromEntries(names.map(n => [n, []]));
for (let f = 0; f < FRAMES; f++) {
  if (f) await advance(STEP);
  for (const [i, name] of names.entries()) {
    openness[name].push(await pages[i].evaluate(() => {   // how far the mouth is open right now
      let o = 0, b = 0;
      head.armature.traverse(m => { const d = m.morphTargetDictionary; if (!d) return;
        const g = k => m.morphTargetInfluences[d[k]] ?? 0;
        o = Math.max(o, g("jawOpen"), g("viseme_aa")); b = Math.max(b, g("eyeBlinkLeft")); });
      return [+o.toFixed(3), +b.toFixed(3)]; }));
    await pages[i].bringToFront();                       // a tab in the background is not painted
    await pages[i].screenshot({ clip: { x: 0, y: 130, width: 400, height: 400 }, path: `${outDir}/${name}_${String(f).padStart(3, "0")}.png` });
  }
}
await writeFile(`${outDir}/openness.json`, JSON.stringify(openness));
console.log(`wrote ${FRAMES} frames per avatar to ${outDir}`);
await browser.close(); server.close();
