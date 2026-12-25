// Plain three.js check (without our player): Mixamo bones, ARKit + Oculus morphs, morphs and arm rotation move vertices.
//   cd scripts/threejs_check && npm install && npx playwright install chromium
//   node run.mjs path/to/avatar.glb [screenshot.png] [--full]   (--full: also require the arm rotation to move the mesh;
//   busts have almost no arm geometry, so their arm movement is only reported)
import { createServer } from "node:http";
import { readFile } from "node:fs/promises";
import { resolve, dirname } from "node:path";
import { fileURLToPath } from "node:url";
import { chromium } from "playwright";

const argv = process.argv.slice(2), full = argv.includes("--full");
const [glb, shot = "threejs.png"] = argv.filter(a => a !== "--full");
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

const browser = await chromium.launch({ args: ["--use-angle=swiftshader", "--enable-unsafe-swiftshader"] });
const page = await browser.newPage({ viewport: { width: 500, height: 700 } });
const logs = [];
page.on("pageerror", e => logs.push(e.message));
page.on("console", m => { if (m.type() === "error") logs.push(m.text()); });
await page.goto(`http://127.0.0.1:${server.address().port}/check.html?glb=/avatar.glb`);
await page.waitForFunction(() => window.result?.done, null, { timeout: 120000 });
await page.screenshot({ path: shot });
const r = await page.evaluate(() => window.result);
await browser.close();
server.close();

r.warnings = logs;
const ok = !r.errors.length && !logs.length && !r.missingBones.length && !r.missingMorphs.length && r.rendered
  && (!full || r.armMove?.max > 0.1) && r.morphMove?.max > 0.002
  && (r.waveHandAboveHead === undefined || r.waveHandAboveHead > -0.1)
  && (r.turnHalfway === undefined || r.turnHalfway > 2.5)
  && (r.nodAngle === undefined || r.nodAngle > 0.2)
  && (r.okTipGap === undefined || r.okTipGap < 0.025);
console.log(JSON.stringify({ ok, ...r, screenshot: shot }, null, 1));
process.exit(ok ? 0 : 1);
