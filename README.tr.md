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
git clone https://github.com/cigdem-gokdas/photo2avatar && cd photo2avatar
uv sync --extra triposg            # Linux + NVIDIA GPU (8 GB); Windows'ta WSL2 ile de çalışır
uv run photo2avatar doctor         # neyin eksik olduğu ve nasıl düzeltileceği
uv run photo2avatar build examples/inputs/ayla.jpg   # -> out/ayla/avatar.glb (~3 MB), yaklaşık 3 dakika
uv run photo2avatar view out/ayla  # fotoğraf | heykel | konuşan avatar, tarayıcıda (Türkçe / İngilizce)
```

GPU yok mu? `--where hf` ya da Colab kullanın.

## Tüm vücut (ilk sürüm)

Baştan ayağa çekilmiş bir fotoğraf (kollar yanlardan biraz açık) tüm vücut avatarı verir: TalkingHead'in
ayakta duruş pozlarını alır, el kaldırma, başparmak, omuz silkme ve namaste jestlerini oynar. Eklemler
MediaPipe Pose ile fotoğraftan, derinlikleri heykelin kesitinden bulunur; heykel Blender'ın ısı ağırlıklarıyla
iskelete bağlanır, kollar ve bacaklar A-pozuna çevrilip dinlenme pozu yapılır. Üretilen eller kesilip yerine
şablonun parmaklı elleri takılır, rengi ön kollardan alınır. Fotoğrafta gövdeye ya da eteğe değen kollar
uyarı verir; avatar yine çıkar ama değdiği yerde dokuda iz kalabilir. Henüz zayıf: etek ve uzun dökümlü saç
hareketi. Ayrıntılar İngilizce README'de.

![Tam boy fotoğraflar ve TalkingHead'deki avatarları](examples/full_body.jpg)

## Hareketler

Her avatarın GLB dosyasında kendi animasyonları var, Blender'da o avatarın ölçülerine göre üretilir: herkes
için `idle` (nefes ve hafif salınım), `nod` (evet, baş sallama) ve `shake` (hayır), tam vücutlar için `wave`
(sağ el yukarıda, avuç önde, el sallama), `turn` (küçük adımlarla kendi etrafında bir tur) ve `ok` (baş ve işaret
parmağı halka). Tam vücutlar A-pozunda kurulur; animasyonlar kolları gövdenin yanına indirir. Bunlar sıradan glTF animasyonları: three.js, model-viewer,
Blender ya da bir oyun motoru doğrudan oynatır. Görüntüleyicideki hareket menüsü bunları TalkingHead içinde,
onun kendi jestlerinin yanında oynatır.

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

**Claude Code eklentisi**: önce `/plugin marketplace add cigdem-gokdas/photo2avatar`, sonra
`/plugin install photo2avatar@photo2avatar` ile kurulur; sonra "~/Resimler/ben.jpg'den konuşan bir avatar yap" demek yeter. Eklenti bir beceri (makineyi
denetle, üret, önizle, hata olursa ne yapılır) ve dört araçlı küçük bir MCP sunucusu getirir:
`check_setup`, `install`, `build_avatar`, `preview_avatar`. `sudo` gerektiren kurulumlar her zaman size
bırakılır.

Diğer modeller ve varlıklar: BiRefNet (MIT), MediaPipe (Apache-2.0), MakeHuman / MPFB varlıkları (CC0),
TalkingHead'in MPFB iskeleti ve ağırlıkları (CC0, Mika Suominen; kemik eksen tablosu MIT lisanslı eklentiden
okunur), sıkıştırma için glTF-Transform (MIT, `npx` ile çalışır).

Yüz kalıptan gelir: MPFB insanı (CC0) MediaPipe'ın 478 noktasıyla heykelin yüzüne uydurulur; saç ve
giysi heykelin kendi yüzeyidir. Ayrıntılar İngilizce README'de ("Face rig and skeleton").

Lisans: MIT. Ayrıntılar için [README.md](README.md).
