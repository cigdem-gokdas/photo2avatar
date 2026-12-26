# ruff: noqa
"""Draws the README pictures, English in art/ and Turkish in art/tr: READMATH=... python3 tools/readme_art.py"""
import os
from pathlib import Path
os.chdir(Path(__file__).resolve().parent.parent)
from readme_style import *
from readmath.maths import Scene, bezier, box, circle, ellipse, polygon, segment


def talking(t=1):
    """A face that leans out of its photo and starts to talk."""
    s = Scene((-1, -1.02, 1, .98), gap=.025)
    s.put(box(1.5, 1.72, 0, .02, .04), 6, shade=.95); s.put(box(1.34, 1.42, 0, .1, .02), 5, shade=1, gap=.01)
    s.put(ellipse(.5, .6, 0, .2), 2, .25); s.put(box(.94, .72, 0, -.14, .2), 2, .2)
    s.put(polygon([(-.8, -1.1), (-.66, -.72), (-.2, -.56), (.2, -.56), (.66, -.72), (.8, -1.1)], .05), 0, .2); s.put(box(.22, .36, 0, -.52, .08), 4, .1)
    s.put(ellipse(.36, .46, 0, .1), 4, .28)
    s.put(bezier((-.4, .06), (-.38, .6), (.1, .58), .11, .09), 2, .1); s.put(bezier((.4, .06), (.39, .56), (.08, .56), .1, .07), 2, .1)
    for k in (-1, 1): s.put(ellipse(.048, .062, k * .145, .13), 5, shade=.9, gap=.01)
    s.put(ellipse(.1, .02 + .06 * t, 0, -.15), 1, shade=1, gap=.01)
    if t > .5:
        for r in (.62, .76, .9)[:1 + round(2 * t)]:
            for k in (-1, 1): s.put(bezier((k * r * .95, .06), (k * r * 1.1, -.14), (k * r * .95, -.34), .024), 1, shade=1, gap=.012)
    return s


T = {"en": dict(line="One photo in. A 3D avatar that talks, blinks and moves out.", note="runs on your own computer",
                alt="photo2avatar. One photo in, a 3D avatar that talks, blinks and moves out. Runs on your own computer. A face made of dots leans out of its photo and speaks.",
                steps="Photo, cut-out, statue, talking avatar.", steps_alt="Four steps for the same person: the photo, the person cut out, the grey 3D statue, and the finished avatar with its mouth open",
                body="Whole bodies stand, wave and turn.", body_alt="Two full-body photos and their avatars standing, waving, shrugging and greeting",
                view="Type a sentence and watch it talk.", view_alt="The viewer page: photo, statue and the waving avatar side by side, with a text box, language, mood and motion",
                same="Photo and avatar, side by side.", same_alt="Three photos, each next to its avatar",
                like="How far is the avatar's face from the photo's?", like_note="face landmarks, lower is closer", two="two different people", warn="warning from 5 %", pct="{} %",
                like_alt="Difference between photo and avatar: Ayla 1.1 %, Deniz 1.8 %, Kerem 3.2 %. Two different people: 5.9 %. A build warns from 5 %.",
                flow=(("Photo", "one person"), ("Cut-out", "BiRefNet"), ("Statue", "TripoSG"), ("Texture, face", "Blender"), ("Skeleton", "ten motions"), ("avatar.glb", "about 2 MB")),
                flow_alt="From the photo to the file: photo, cut-out with BiRefNet, statue with TripoSG, texture and face shapes in Blender, skeleton with motions, avatar.glb of about 2 MB"),
     "tr": dict(line="Bir fotoğraf ver, konuşan, göz kırpan ve hareket eden 3B avatarını al.", note="kendi bilgisayarında çalışır",
                alt="photo2avatar. Bir fotoğraf ver, konuşan, göz kırpan ve hareket eden 3B avatarını al. Kendi bilgisayarında çalışır. Noktalardan oluşan bir yüz fotoğrafından dışarı eğilip konuşuyor.",
                steps="Fotoğraf, kesim, heykel, konuşan avatar.", steps_alt="Aynı kişi için dört adım: fotoğraf, arka plandan kesilmiş kişi, gri 3B heykel ve ağzı açık avatar",
                body="Tam boy avatarlar durur, el sallar, döner.", body_alt="İki tam boy fotoğraf ve ayakta duran, el sallayan, omuz silken, selam veren avatarları",
                view="Bir cümle yaz, konuşmasını izle.", view_alt="İzleme sayfası: fotoğraf, heykel ve el sallayan avatar yan yana; metin kutusu, dil, ruh hâli ve hareket seçimi",
                same="Fotoğraf ve avatar yan yana.", same_alt="Üç fotoğraf, her birinin yanında avatarı",
                like="Avatarın yüzü fotoğraftan ne kadar uzak?", like_note="yüz noktaları, düşük olan daha yakın", two="iki farklı kişi", warn="uyarı sınırı %5", pct="%{}",
                like_alt="Fotoğraf ile avatar arasındaki fark: Ayla %1,1, Deniz %1,8, Kerem %3,2. İki farklı kişi: %5,9. Uyarı sınırı %5.",
                flow=(("Fotoğraf", "tek kişi"), ("Kesim", "BiRefNet"), ("Heykel", "TripoSG"), ("Doku, yüz", "Blender"), ("İskelet", "on hareket"), ("avatar.glb", "yaklaşık 2 MB")),
                flow_alt="Fotoğraftan dosyaya: fotoğraf, BiRefNet ile kesim, TripoSG ile heykel, Blender'da doku ve yüz şekilleri, hareketli iskelet, yaklaşık 2 MB'lık avatar.glb")}


def likeness(w, tr):
    def draw(s):
        night(s); s.text(w["like"], 28, 44, 17 if s.mobile else 20, CREAM, "bold", limit=s.w - 56, on=NIGHT); s.text(w["like_note"], 28, 68, 14, LILAC, on=NIGHT)
        x0 = 28 if s.mobile else 210; full = s.w - x0 - 90; step = 58 if s.mobile else 40; y = 108
        for name, v, c in (("Ayla", 1.1, PETAL[1]), ("Deniz", 1.8, PETAL[1]), ("Kerem", 3.2, PETAL[1]), (w["two"], 5.9, SAFFRON[0])):
            s.text(name, 28, y - 8 if s.mobile else y + 13, 15, CREAM, on=NIGHT)
            s.rect(x0, y, full * v / 6, 16, c, 8); s.text(w["pct"].format(str(v).replace(".", "," if tr else ".")), x0 + full * v / 6 + 10, y + 13, 15, CREAM, "bold", on=NIGHT); y += step
        x = x0 + full * 5 / 6; s.line(x, 96, x, y - 6 - (18 if s.mobile else 0), LILAC, 1.5, dash="4 4"); s.text(w["warn"], x, y + 12, 14, LILAC, "body", "middle" if not s.mobile else "end", on=NIGHT)
    return draw


for lang, w in T.items():
    out = "art" if lang == "en" else "art/tr"; Path(out).mkdir(parents=True, exist_ok=True)
    save(hero("photo2avatar", w["line"], talking, w["note"], frames=5), "hero", (860, 300), (440, 530), w["alt"], out)
    pic("examples/pipeline.jpg", "steps", w["steps"], w["steps_alt"], 260 / 1160, out=out); pic("examples/full_body_wide.jpg", "body", w["body"], w["body_alt"], 492 / 880, False, out)
    pic("examples/viewer.jpg", "viewer", w["view"], w["view_alt"], 830 / 1300, False, out); pic("examples/before_after.jpg", "likeness-photos", w["same"], w["same_alt"], 260 / 1626, out=out)
    save(likeness(w, lang == "tr"), "likeness", (860, 296), (440, 372), w["like_alt"], out)
    k = "abcdef"; n = {k[i]: (*x, "main" if i == 5 else "step") for i, x in enumerate(w["flow"])}
    save(diagram(n, list(zip(k, k[1:]))), "flow", (860, 130), (440, 620), w["flow_alt"], out)
