"""The player's text-to-lips module, run in Node (skipped where there is none)."""

import json
import shutil
import subprocess
from pathlib import Path

import pytest

LIPS = Path(__file__).resolve().parents[1] / "photo2avatar" / "player" / "lips.js"
needs_node = pytest.mark.skipif(shutil.which("node") is None, reason="needs Node.js")


def js(code: str):
    script = f'import * as lips from "{LIPS.as_uri()}"; const out = await (async () => {{ {code} }})();' \
             "console.log(JSON.stringify(out));"
    r = subprocess.run(["node", "--input-type=module", "-e", script], capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout.splitlines()[-1])


def shapes(text, lang):
    return js(f"return lips.split({json.dumps(text)}, '{lang}').map(w => w.phones.map(p => p[0]).join(' '))")


@needs_node
def test_turkish_is_read_as_it_is_written():
    assert shapes("Merhaba, dağ IŞIK İzmir", "tr") == ["PP E RR aa PP aa", "DD aa", "I CH I kk", "I SS PP I RR"]


@needs_node
def test_english_spelling_rules():
    assert shapes("this photo made the phone", "en") == ["TH I SS", "FF O DD O", "PP E I DD", "TH aa", "FF O U nn"]


@needs_node
def test_numbers_are_spelled_out():
    assert js("return [lips.spell(1453, 'tr'), lips.spell(100, 'tr'), lips.spell(342, 'en'), lips.spell(0, 'en')]") == [
        "bin dört yüz elli üç", "yüz", "three hundred forty two", "zero"]


@needs_node
def test_words_go_where_the_recording_speaks():
    """1 s of silence, 1 s of sound, 1 s of silence, 1 s of sound: no word lies in the silence."""
    out = js("""
      const rate = 8000, s = new Float32Array(4 * rate);
      for (const a of [1, 3]) for (let i = 0; i < rate; i++) s[a * rate + i] = Math.sin(i / 3);
      const { spans } = lips.listen(s, rate), words = lips.split("one two three four five six", "en");
      lips.place(words, 4, spans);
      return { spans, words: words.map(w => [w.start, w.end]) };""")
    assert [[round(a), round(b)] for a, b in out["spans"]] == [[1, 2], [3, 4]]
    for a, b in out["words"]:
        assert 0.95 <= a < b <= 4.05 and not 2.05 < a < 2.95
    assert out["words"] == sorted(out["words"])


@needs_node
def test_lips_close_on_a_bilabial():
    out = js("""
      const words = lips.split("aba", "tr"); lips.place(words);
      const track = new lips.LipTrack(words), n = 60;
      const f = Array.from({ length: n }, (_, i) => track.at(words[0].end * i / n));
      const sum = x => Object.values(x).reduce((a, b) => a + b, 0);
      return { shut: Math.max(...f.map(x => x.viseme_PP ?? 0)), sum: Math.max(...f.map(sum)),
               open: Math.min(...f.filter(x => (x.viseme_PP ?? 0) > 0.8).map(x => x.viseme_aa ?? 0)) };""")
    assert out["shut"] > 0.8 and out["sum"] < 1.001 and out["open"] < 0.15
