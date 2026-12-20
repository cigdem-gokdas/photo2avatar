// Headless check that an avatar works in TalkingHead: loads, lip-syncs, blinks.
//   cd scripts/talkinghead_check && npm install && npx playwright install chromium
//   node run.mjs path/to/avatar.glb [screenshot.png]
//   node run.mjs path/to/avatar.glb out.png --full [--hips 0.76] [--body F]   (full body: out_<pose>.png + geometry checks)
import { createServer } from "node:http";
import { readFile } from "node:fs/promises";
import { resolve, dirname } from "node:path";
import { fileURLToPath } from "node:url";
import { chromium } from "playwright";

const argv = process.argv.slice(2), flag = n => { const i = argv.indexOf(n); return i < 0 ? null : argv.splice(i, 1)[0]; };
const val = n => { const i = argv.indexOf(n); return i < 0 ? null : argv.splice(i, 2)[1]; };
const full = !!flag("--full"), hips = val("--hips") ?? "1", body = val("--body") ?? "M";
const [glb, shot = "talkinghead.png"] = argv;
if (!glb) { console.error("usage: node run.mjs avatar.glb [screenshot.png]"); process.exit(2); }
const here = dirname(fileURLToPath(import.meta.url));
const files = { "/check.html": [resolve(here, "check.html"), "text/html"], "/avatar.glb": [resolve(glb), "model/gltf-binary"] };
const server = createServer(async (req, res) => {
  const f = files[new URL(req.url, "http://x").pathname];
  if (!f) { res.writeHead(404); res.end(); return; }
  res.writeHead(200, { "Content-Type": f[1] });
  res.end(await readFile(f[0]));
}).listen(0, "127.0.0.1");
await new Promise(r => server.once("listening", r));
const url = `http://127.0.0.1:${server.address().port}/check.html?glb=/avatar.glb` + (full ? `&full=1&hips=${hips}&body=${body}` : "");

const browser = await chromium.launch({ args: ["--use-angle=swiftshader", "--enable-unsafe-swiftshader",
                                               "--autoplay-policy=no-user-gesture-required"] });
const page = await browser.newPage({ viewport: { width: 600, height: 600 } });
const logs = [];
page.on("pageerror", e => logs.push(e.message));
page.on("console", m => { if (m.type() === "error" || m.type() === "warning") logs.push(m.text()); });
await page.goto(url);
if (full) await fullBody();
async function fullBody() {
  await page.waitForFunction(() => window.result?.done, null, { timeout: 120000 });
  const r = await page.evaluate(() => window.result);
  const base = shot.replace(/\.png$/, "");
  r.poses = {};
  for (const pose of ["rest", "handup", "thumbup", "shrug", "namaste"]) {
    if (pose !== "rest") await page.evaluate(g => { head.stopGesture(0); head.playGesture(g, 30); }, pose);
    await page.waitForTimeout(pose === "rest" ? 1500 : 3000);
    r.poses[pose] = await page.evaluate(() => window.analyze());
    await page.screenshot({ path: `${base}_${pose}.png` });
  }
  r.warnings = logs;
  const ps = Object.values(r.poses);
  r.checks = {
    stretch: ps.every(p => p.stretchP995 < 2.5),
    floor: ps.every(p => Math.abs(p.lowest) < 0.05),
    hands: ps.every(p => p.leftHandDist < 0.08 && p.rightHandDist < 0.08) };
  const ok = !r.errors.length && Object.values(r.checks).every(Boolean);
  await browser.close(); server.close();
  console.log(JSON.stringify({ ok, ...r }, null, 1));
  process.exit(ok ? 0 : 1);
}
await page.waitForFunction(() => window.result?.speaking || window.result?.done, null, { timeout: 120000 });
await page.screenshot({ path: shot });
await page.waitForFunction(() => window.result?.done, null, { timeout: 120000 });
const r = await page.evaluate(() => window.result);
await browser.close();
server.close();

r.warnings = logs;
const ok = !r.errors.length && r.visemes === 15 && r.visemePeak > 0.3 && r.blinkPeak > 0.5 && !logs.length;
console.log(JSON.stringify({ ok, ...r, screenshot: shot }, null, 1));
process.exit(ok ? 0 : 1);
