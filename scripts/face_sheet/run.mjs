// Close-ups of an avatar's face in TalkingHead's light: blinks, visemes and expressions, several angles.
//   (uses the packages of scripts/talkinghead_check: run npm install there first)
//   node run.mjs path/to/avatar.glb outdir [--look clay|parts] [--only blink,aa] [--opt '{"lightDirectIntensity":10}']
import { createServer } from "node:http";
import { createRequire } from "node:module";
import { mkdir, readFile, writeFile } from "node:fs/promises";
import { resolve, dirname } from "node:path";
import { fileURLToPath } from "node:url";

const here = dirname(fileURLToPath(import.meta.url));
const { chromium } = createRequire(resolve(here, "../talkinghead_check/run.mjs"))("playwright");
const argv = process.argv.slice(2);
const val = n => { const i = argv.indexOf(n); return i < 0 ? null : argv.splice(i, 2)[1]; };
const look = val("--look"), opt = val("--opt"), only = val("--only")?.split(",");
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
const files = { "/sheet.html": [resolve(here, "sheet.html"), "text/html"], "/avatar.glb": [resolve(glb), "model/gltf-binary"] };
const server = createServer(async (req, res) => {
  const f = files[new URL(req.url, "http://x").pathname];
  if (!f) { res.writeHead(404); res.end(); return; }
  res.writeHead(200, { "Content-Type": f[1] });
  res.end(await readFile(f[0]));
}).listen(0, "127.0.0.1");
await new Promise(r => server.once("listening", r));
const browser = await chromium.launch({ args: ["--use-angle=swiftshader", "--enable-unsafe-swiftshader"] });
const page = await browser.newPage({ viewport: { width: 480, height: 480 } });
await page.goto(`http://127.0.0.1:${server.address().port}/sheet.html?${new URLSearchParams({ ...(look && { look }), ...(opt && { opt }) })}`);
await page.waitForFunction(() => window.state?.ready || window.state?.error, null, { timeout: 120000 });
const err = await page.evaluate(() => window.state.error);
if (err) { console.error(err); process.exit(1); }
await mkdir(out, { recursive: true });
if (look) console.log(await page.evaluate(() => window.state.parts));
for (const [name, morphs, view, yaw] of SHOTS.filter(s => !only || only.includes(s[0]))) {
  const url = await page.evaluate(a => window.shot(...a), [morphs, view, yaw]);
  await writeFile(resolve(out, `${name}.png`), Buffer.from(url.split(",")[1], "base64"));
}
await browser.close();
server.close();
console.log("WROTE", out);
