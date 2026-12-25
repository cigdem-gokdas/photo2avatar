// Headless check of an avatar in our player: it loads, talks, blinks, and every motion keeps its shape.
//   cd scripts/player_check && npm install && npx playwright install chromium
//   node run.mjs path/to/avatar.glb [outdir]      (writes rest.png, talk.png and one picture per motion)
import { mkdir } from "node:fs/promises";
import { resolve } from "node:path";
import { openStage } from "./stage.mjs";

const [glb, out] = process.argv.slice(2);
if (!glb) { console.error("usage: node run.mjs avatar.glb [outdir]"); process.exit(2); }
const { page, logs, close } = await openStage(glb);
if (out) await mkdir(out, { recursive: true });
const shot = name => out && page.screenshot({ path: resolve(out, `${name}.png`) });
const r = { full: await page.evaluate(() => player.full), poses: {} };
r.poses.rest = await page.evaluate(() => analyze());
await shot("rest");
await page.evaluate(() => { player.view("head", 0); player.say("Hello, I was made from one photo.", { mute: true }); run(0.9); });
await shot("talk");
Object.assign(r, await page.evaluate(() => {
  run(8);
  const names = [...player.keys], v = names.filter(k => k.startsWith("viseme_"));
  return { morphs: names.length, visemes: v.length, visemePeak: Math.max(...v.map(k => peak[k])),
    blinkPeak: Math.min(peak.eyeBlinkLeft, peak.eyeBlinkRight), stillTalking: player.speaking };
}));
for (const name of await page.evaluate(() => { player.view(player.full ? "full" : "upper", 0); return player.motions; })) {
  // the middle of a gesture is where it is held
  await page.evaluate(n => { player.play(n); run(player.clips[n].duration * 0.5); }, name);
  r.poses[name] = await page.evaluate(() => analyze());
  await shot(name);
  await page.evaluate(n => run(player.clips[n].duration * 0.5 + 0.6), name);
}
const ps = Object.values(r.poses);
r.checks = {
  face: r.visemes === 15 && r.visemePeak > 0.3 && r.blinkPeak > 0.9 && !r.stillTalking,
  stretch: ps.every(p => p.stretchP995 < 2.5),
  floor: !r.full || ps.every(p => Math.abs(p.lowest) < 0.05),
  hands: !r.full || ps.every(p => p.leftHand < 0.08 && p.rightHand < 0.08),
  quiet: !logs.length,
};
await close();
const ok = Object.values(r.checks).every(Boolean);
console.log(JSON.stringify({ ok, ...r, logs }, null, 1));
process.exit(ok ? 0 : 1);
