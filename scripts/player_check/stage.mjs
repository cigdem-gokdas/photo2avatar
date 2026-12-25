// Opens an avatar in our player in headless Chromium, with the clock under our control (stage.html).
// Shared by player_check, face_sheet and readme_media.
import { createServer } from "node:http";
import { readFile } from "node:fs/promises";
import { resolve, dirname } from "node:path";
import { fileURLToPath } from "node:url";
import { chromium } from "playwright";

const here = dirname(fileURLToPath(import.meta.url)), player = resolve(here, "../../photo2avatar/player");

export async function openStage(glb, { width = 600, height = 600, opt = {} } = {}) {
  const files = { "/stage.html": [resolve(here, "stage.html"), "text/html"], "/avatar.glb": [resolve(glb), "model/gltf-binary"],
    "/player/player.js": [resolve(player, "player.js"), "text/javascript"], "/player/lips.js": [resolve(player, "lips.js"), "text/javascript"] };
  const server = createServer(async (req, res) => {
    const f = files[new URL(req.url, "http://x").pathname];
    if (!f) { res.writeHead(404); res.end(); return; }
    res.writeHead(200, { "Content-Type": f[1] });
    res.end(await readFile(f[0]));
  }).listen(0, "127.0.0.1");
  await new Promise(r => server.once("listening", r));
  const browser = await chromium.launch({ args: ["--use-angle=swiftshader", "--enable-unsafe-swiftshader"] });
  const page = await browser.newPage({ viewport: { width, height } }), logs = [];
  page.on("pageerror", e => logs.push(e.message));
  page.on("console", m => { if (["error", "warning"].includes(m.type()) && !/GPU stall|favicon/.test(m.text() + m.location().url)) logs.push(m.text()); });
  const close = async () => { await browser.close(); server.close(); };
  await page.goto(`http://127.0.0.1:${server.address().port}/stage.html?${new URLSearchParams({ opt: JSON.stringify(opt) })}`);
  await page.waitForFunction(() => window.state?.ready || window.state?.error, null, { timeout: 120000 });
  const error = await page.evaluate(() => window.state.error);
  if (error) { await close(); throw new Error(error); }
  return { page, logs, close };
}
