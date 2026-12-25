// Text -> mouth shapes, for Turkish and English. No dependencies; runs in the browser and in Node.
//
//   const words = split(text, "tr")                 // [{ text, at, phones: [[viseme, length], ...] }]
//   place(words, seconds, spans)                    // gives every word a start and an end
//   const track = new LipTrack(words); track.at(t)  // { viseme_aa: 0.6, ... } at second t
//
// A "phone" is one mouth shape and its relative length. Turkish is written as it is spoken, so each letter
// has its shape; English goes through a short list of spelling rules, good enough for lips.

const V = { aa: 0.72, E: 0.62, I: 0.55, O: 0.8, U: 0.8 };                    // vowels and how far they open
const C = { PP: 1, FF: 0.9, TH: 0.7, DD: 0.55, kk: 0.5, CH: 0.75, SS: 0.7, nn: 0.5, RR: 0.55 };
export const STRENGTH = { ...V, ...C };
const isVowel = v => v in V;

// --- Turkish --------------------------------------------------------------------------------------------
const TR = {
  a: "aa", â: "aa", e: "E", ı: "I", i: "I", î: "I", o: "O", ö: "O", u: "U", ü: "U", û: "U",
  b: "PP", p: "PP", m: "PP", f: "FF", v: "FF", w: "FF", t: "DD", d: "DD", l: "DD", n: "nn",
  k: "kk", g: "kk", q: "kk", c: "CH", ç: "CH", j: "CH", ş: "CH", s: "SS", z: "SS", r: "RR", y: "I", x: "SS",
};
function turkish(word) {
  const out = [];
  for (const ch of word) {
    if (ch === "ğ") { if (out.length) out[out.length - 1][1] += 0.5; continue; }      // lengthens the vowel
    if (ch === "h") { if (out.length) out[out.length - 1][1] += 0.2; continue; }      // no shape of its own
    const v = TR[ch];
    if (!v) continue;
    out.push([v, ch === "y" ? 0.45 : isVowel(v) ? 1 : 0.6]);
  }
  return out;
}

// --- English: [spelling, shapes, needs before, needs after]; the first rule that fits is taken ------------
const EN = [
  ["through", "TH RR U"], ["who", "U"], ["alk", "O kk"], ["wor", "U RR"], ["tion", "CH nn", /[a-z]/], ["sion", "CH nn", /[a-z]/], ["ture", "CH RR", /[a-z]/], ["ough", "O"], ["augh", "O"],
  ["igh", "aa I"], ["eigh", "E I"], ["tch", "CH"], ["dge", "CH"], ["sch", "SS kk"], ["you", "I U"], ["eau", "O"],
  ["are", "E RR", /[a-z]/, /^$/], ["are", "aa RR", /^$/, /^$/], ["one", "U aa nn", /^$/, /^$/], ["the", "TH aa", /^$/, /^$/],
  ["th", "TH"], ["sh", "CH"], ["ch", "CH"], ["ph", "FF"], ["wh", "U"], ["ck", "kk"], ["ng", "kk"], ["qu", "kk U"],
  ["wr", "RR", /^$/], ["kn", "nn", /^$/], ["gh", "", /[a-z]/], ["mb", "PP", null, /^$/],
  ["ee", "I"], ["ea", "I"], ["oo", "U"], ["ou", "aa U"], ["ow", "aa U", /[a-z]/, /[a-z]/], ["ow", "O"], ["oi", "O I"], ["oy", "O I"],
  ["ai", "E I"], ["ay", "E I"], ["ey", "I", /[a-z]/, /^$/], ["ei", "E I"], ["ie", "I"], ["oa", "O"], ["au", "O"], ["aw", "O"],
  ["ue", "U"], ["ui", "U"], ["ew", "U"], ["er", "RR"], ["ir", "RR"], ["ur", "RR"], ["or", "O RR"], ["ar", "aa RR"],
  ["es", "SS", /[a-z]{2}/, /^$/], ["ed", "DD", /[a-z]{2}/, /^$/], ["e", "", /[aeiouy][a-z]*[^aeiou]$/, /^$/],
  ["a", "E I", null, /^[^aeiouwy]e$/], ["i", "aa I", null, /^[^aeiouwy]e$/], ["o", "O U", null, /^[^aeiouwy]e$/],
  ["u", "U", null, /^[^aeiouwy]e$/], ["i", "aa I", /^$/, /^$/], ["y", "aa I", /^[^aeiou]{1,2}$/, /^$/], ["y", "I"],
  ["ce", "SS", null, /^$/], ["c", "SS", null, /^[eiy]/], ["g", "CH", null, /^[ey]/], ["x", "kk SS"],
  ["a", "aa"], ["e", "E"], ["i", "I"], ["o", "O"], ["u", "aa"],
  ["b", "PP"], ["p", "PP"], ["m", "PP"], ["f", "FF"], ["v", "FF"], ["w", "U"], ["t", "DD"], ["d", "DD"], ["l", "DD"],
  ["n", "nn"], ["k", "kk"], ["g", "kk"], ["c", "kk"], ["q", "kk"], ["j", "CH"], ["s", "SS"], ["z", "SS"], ["r", "RR"], ["h", ""],
];
function english(word) {
  const w = word.replace(/[^a-z]/g, ""), out = [];
  for (let i = 0; i < w.length;) {
    const before = w.slice(0, i), rule = EN.find(([s, , b, a]) => w.startsWith(s, i)
      && (!b || b.test(before)) && (!a || a.test(w.slice(i + s.length))));
    if (!rule) { i++; continue; }
    const shapes = rule[1] ? rule[1].split(" ") : [];
    for (const v of shapes) {
      if (out.length && out[out.length - 1][0] === v && !isVowel(v)) { out[out.length - 1][1] += 0.1; continue; }  // "ll"
      out.push([v, isVowel(v) ? (shapes.length > 1 ? 0.7 : 1) : 0.6]);
    }
    i += rule[0].length;
  }
  return out;
}

// --- numbers are read out ---------------------------------------------------------------------------------
const NUM = {
  tr: { ones: "sıfır bir iki üç dört beş altı yedi sekiz dokuz".split(" "),
        tens: " on yirmi otuz kırk elli altmış yetmiş seksen doksan".split(" "), hundred: "yüz", thousand: "bin" },
  en: { ones: ("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen "
               + "seventeen eighteen nineteen").split(" "),
        tens: "  twenty thirty forty fifty sixty seventy eighty ninety".split(" "), hundred: "hundred", thousand: "thousand" },
};
export function spell(n, lang) {
  const { ones, tens, hundred, thousand } = NUM[lang] ?? NUM.en, tr = lang === "tr", out = [];
  if (n >= 1e6) return [...String(n)].map(d => ones[+d]).join(" ");
  if (n >= 1000) {
    const k = Math.floor(n / 1000);
    out.push(tr && k === 1 ? thousand : `${spell(k, lang)} ${thousand}`);
    n %= 1000;
    if (!n) return out.join(" ");
  }
  if (n >= 100) {
    const k = Math.floor(n / 100);
    out.push(tr && k === 1 ? hundred : `${ones[k]} ${hundred}`);
    n %= 100;
    if (!n) return out.join(" ");
  }
  if (n < ones.length) out.push(ones[n]);
  else { out.push(tens[Math.floor(n / 10)]); if (n % 10) out.push(ones[n % 10]); }
  return out.join(" ");
}

/** Words of `text` with their mouth shapes, the place they start at and the pause after them. */
export function split(text, lang = "en") {
  const out = [];
  for (const m of text.matchAll(/[\p{L}\p{M}'’]+|\d+/gu)) {
    const raw = /^\d/.test(m[0]) ? spell(+m[0], lang) : m[0];
    const low = raw.toLocaleLowerCase(lang === "tr" ? "tr" : "en").normalize("NFC");
    const phones = low.split(/\s+/).flatMap(w => lang === "tr" ? turkish(w) : english(w));
    const after = text.slice(m.index + m[0].length).match(/^[^\p{L}\p{M}\d]*/u)[0];
    const pause = /[.!?…]/.test(after) ? 3 : /[,;:–—()\n]/.test(after) ? 1.6 : 0.15;
    out.push({ text: m[0], at: m.index, phones: phones.length ? phones : [["aa", 0.6]], pause });
  }
  if (out.length) out[out.length - 1].pause = 0;
  return out;
}

const PHONE_S = 0.105;                                    // seconds a phone of length 1 takes at speaking pace
const length = w => w.phones.reduce((s, p) => s + p[1], 0) + 0.3;

/** Give each word a start and an end (seconds). Without `total` at speaking pace. With it, spread over the
 *  sound: over `spans` ([start, end] where something is heard) when they are known, so pauses stay pauses. */
export function place(words, total = null, spans = null) {
  let t = 0;
  for (const w of words) {
    w.start = t;
    w.end = t += length(w) * PHONE_S;
    t += w.pause * PHONE_S;
  }
  if (!total || !words.length) return t;
  if (!spans?.length) spans = [[0, total]];
  const heard = spans.reduce((s, [a, b]) => s + b - a, 0);
  const said = words.reduce((s, w) => s + w.end - w.start, 0);
  const real = x => {                                     // seconds of speech -> seconds of the recording
    for (const [a, b] of spans) { if (x <= b - a + 1e-9) return a + x; x -= b - a; }
    return spans[spans.length - 1][1];
  };
  let x = 0;
  for (const w of words) {
    const d = (w.end - w.start) * heard / said;
    w.start = real(x + 1e-6);
    w.end = Math.max(w.start + 0.04, real(x + d));
    x += d;
  }
  return total;
}

/** Loudness of a recording in 10 ms steps, 0..1, and the spans where something is heard. */
export function listen(samples, rate) {
  const step = Math.round(rate / 100), n = Math.floor(samples.length / step), loud = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    let s = 0;
    for (let k = i * step; k < (i + 1) * step; k++) s += samples[k] * samples[k];
    loud[i] = Math.sqrt(s / step);
  }
  const top = Float32Array.from(loud).sort()[Math.floor(n * 0.95)] || 1;
  for (let i = 0; i < n; i++) loud[i] = Math.min(1, loud[i] / top);
  const spans = [];
  for (let i = 0; i < n; i++) {
    if (loud[i] < 0.08) continue;
    const last = spans[spans.length - 1];
    if (last && i / 100 - last[1] < 0.18) last[1] = (i + 1) / 100;       // a gap within a word
    else spans.push([i / 100, (i + 1) / 100]);
  }
  return { loud, spans: spans.filter(([a, b]) => b - a > 0.05) };
}

const EASE_IN = 0.07, EASE_OUT = 0.09;                    // the mouth gets ready before a sound and relaxes after it
const ramp = x => x <= 0 ? 0 : x >= 1 ? 1 : x * x * (3 - 2 * x);

export class LipTrack {
  constructor(words, loud = null) {
    this.loud = loud;
    this.keys = [];
    for (const w of words) {
      const total = w.phones.reduce((s, p) => s + p[1], 0);
      let t = w.start;
      for (const [v, len] of w.phones) {
        const d = (w.end - w.start) * len / total;
        this.keys.push([v, t, t + d]);
        t += d;
      }
    }
    this.end = words.length ? words[words.length - 1].end + EASE_OUT : 0;
    this.from = 0;
  }

  at(t) {
    const out = {};
    if (this.from && this.keys[this.from - 1][1] > t) this.from = 0;               // the clock went back
    while (this.from < this.keys.length && this.keys[this.from][2] + EASE_OUT < t) this.from++;
    let shut = 0;
    for (let i = this.from; i < this.keys.length; i++) {
      const [v, a, b] = this.keys[i];
      if (a - EASE_IN > t) break;
      // short sounds never reach their full shape, except the ones that must close the lips
      const reach = v === "PP" || v === "FF" ? 1 : Math.min(1, 0.55 + (b - a) * 5);
      const w = ramp((t - a + EASE_IN) / EASE_IN) * ramp((b + EASE_OUT - t) / EASE_OUT) * STRENGTH[v] * reach;
      out[v] = Math.max(out[v] ?? 0, w);
      if (v === "PP" || v === "FF") shut = Math.max(shut, w);
    }
    let sum = 0;
    for (const v in out) {
      if (v !== "PP" && v !== "FF") out[v] *= 1 - 0.85 * shut;                    // lips closed: no open vowel
      if (isVowel(v) && this.loud) out[v] *= 0.45 + 0.65 * (this.loud[Math.floor(t * 100)] ?? 0);
      sum += out[v];
    }
    const k = sum > 1 ? 1 / sum : 1, named = {};
    for (const v in out) named[`viseme_${v}`] = out[v] * k;
    return named;
  }
}
