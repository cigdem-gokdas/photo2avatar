# photo2avatar

**Tek bir fotoğraftan iskeletli, yüz ifadeleri olan ve konuşabilen 3B avatar.**

[![CI](https://github.com/cigdem-gokdas/photo2avatar/actions/workflows/ci.yml/badge.svg)](https://github.com/cigdem-gokdas/photo2avatar/actions/workflows/ci.yml)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/cigdem-gokdas/photo2avatar/blob/main/notebooks/colab.ipynb)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

![TalkingHead'de konuşan üç avatar](examples/talking.gif)

![Fotoğraf ve avatar yan yana](examples/before_after.jpg)

> Durum: geliştirme aşamasında. `build` tek fotoğraftan TalkingHead'de konuşan ve göz kırpan bir GLB
> üretiyor, `view` onu Türkçe ya da İngilizce konuşturuyor; bir Claude Code eklentisi ikisini de yönetiyor.

Açık görüntüden-3B modelleri (TripoSG, Hunyuan3D, TRELLIS) güzel bir *heykel* üretir; iskeleti, yüz
ifadesi yoktur, konuşamaz. photo2avatar bu heykeli kullanılabilir bir avatara çevirir: Mixamo adlı iskelet,
52 ARKit + 15 Oculus viseme şekli ve [TalkingHead](https://github.com/met4citizen/TalkingHead) ile
doğrudan konuşan bir GLB.

```bash
photo2avatar doctor           # GPU, CUDA, Blender, MPFB, disk ve RAM kontrolü
photo2avatar prep selfie.jpg  # kişiyi ayır, nesneleri maskele, gözleri hizala, kare kırp
photo2avatar build selfie.jpg # -> out/selfie/avatar.glb (~3 MB, iskeletli, 52 ARKit + 15 viseme)
photo2avatar view out/selfie  # fotoğraf, heykel ve konuşan avatar tarayıcıda (Türkçe / İngilizce)
```

## Arka uçlar ve lisanslar

photo2avatar'ın kendisi MIT lisanslıdır. Model ağırlıkları bu repoda **yoktur**, ilk çalıştırmada ayrıca iner
ve kendi lisanslarına tabidir:

| Arka uç | Çıktı | VRAM (yaklaşık) | Ağırlıklar | Çalıştırma kodu |
|---|---|---|---|---|
| **TripoSG** (varsayılan) | şekil | 8 GB | MIT | **photo2avatar'ın kendi yazımı (MIT)**, aşağıya bakın |
| Hunyuan3D-2.1 (yalnız `--where hf`) | şekil + PBR doku | şekil 10 GB, doku 21 GB | Tencent Hunyuan Community: **AB, Birleşik Krallık ve Güney Kore'de geçersiz** | aynı, yazarların Space'inde çalışır |
| TRELLIS (yalnız `--where hf`) | şekil + doku | 16 GB | MIT | MIT, topluluk Space'inde çalışır |

Her arka uçtan yalnızca şekil alınır; doku her zaman sizin fotoğrafınızdan gelir.

GPU'su olmayanlar için: [notebooks/colab.ipynb](notebooks/colab.ipynb) ücretsiz T4'te her şeyi kurar ve
çalıştırır; `--where hf` (deneysel) şekli modelin herkese açık Hugging Face Space'inde üretir. Bu, hazırlanan
fotoğrafı üçüncü taraf bir hizmete **yükler**; anonim kota günde birkaç dakikadır, `HF_TOKEN` ile artar.

TripoSG'nin yayımlanan çalıştırma kodu kısmen Tencent Hunyuan / FlashVDM Community lisanslıdır (AB, Birleşik
Krallık ve Güney Kore'de geçersiz). photo2avatar bu kodu kullanmaz: `photo2avatar/backends/tsg` ağları,
örnekleyiciyi ve yüzey çıkarımını makaleden, MIT ağırlıkların ayar ve tensör adlarından ve orijinal modüllerin
kara kutu olarak gözlenen giriş/çıkışlarından yola çıkarak yeniden yazar (orijinal kaynaktan değil). Aynı
görüntü ve tohumla her adım orijinalle fp16 hassasiyetinde (~1e-3) aynı; 50 adımda farklar büyür ve son
şekiller boyutlarının ~%0,4'ü kadar ayrışır. Bu bir mühendislik notudur, hukuki görüş değildir.

**Claude Code eklentisi**: `/plugin install photo2avatar --marketplace cigdem-gokdas/photo2avatar` ile
kurulur; sonra "~/Resimler/ben.jpg'den konuşan bir avatar yap" demek yeter. Eklenti bir beceri (makineyi
denetle, üret, önizle, hata olursa ne yapılır) ve dört araçlı küçük bir MCP sunucusu getirir:
`check_setup`, `install`, `build_avatar`, `preview_avatar`. `sudo` gerektiren kurulumlar her zaman size
bırakılır.

Diğer modeller ve varlıklar: BiRefNet (MIT), MediaPipe (Apache-2.0), MakeHuman / MPFB varlıkları (CC0),
TalkingHead'in MPFB iskeleti ve ağırlıkları (CC0, Mika Suominen; kemik eksen tablosu MIT lisanslı eklentiden
okunur), sıkıştırma için glTF-Transform (MIT, `npx` ile çalışır).

Yüz kalıptan gelir: MPFB insanı (CC0) MediaPipe'ın 478 noktasıyla heykelin yüzüne uydurulur; saç ve
giysi heykelin kendi yüzeyidir. Ayrıntılar İngilizce README'de ("Face rig and skeleton").

Lisans: MIT. Ayrıntılar için [README.md](README.md).
