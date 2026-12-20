# photo2avatar

**Tek bir fotoğraftan iskeletli, yüz ifadeleri olan ve konuşabilen 3B avatar.**

> Durum: geliştirme aşamasında. `build` tek fotoğraftan TalkingHead'de konuşan ve göz kırpan bir GLB
> üretiyor; görüntüleyici, diğer arka uçlar ve Claude Code eklentisi sırada.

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

photo2avatar'ın kendisi MIT lisanslıdır. Arka uçların ağırlıkları ve çalıştırma kodu bu repoda **yoktur**,
ilk çalıştırmada ayrıca iner ve kendi lisanslarına tabidir:

| Arka uç | Çıktı | VRAM (yaklaşık) | Ağırlıklar | Çalıştırma kodu |
|---|---|---|---|---|
| **TripoSG** (varsayılan) | şekil | 8 GB | MIT | kısmen Tencent Hunyuan / FlashVDM Community lisanslı: **AB, Birleşik Krallık ve Güney Kore'de geçersiz**; ilk çalıştırmada ayrıca iner |
| Hunyuan3D-2.1 | şekil + PBR doku | şekil 10 GB, doku 21 GB | Tencent Hunyuan Community: **AB, Birleşik Krallık ve Güney Kore'de geçersiz** | aynı |
| TRELLIS | şekil + doku | 16 GB | MIT | MIT |

Diğer modeller ve varlıklar: BiRefNet (MIT), MediaPipe (Apache-2.0), MakeHuman / MPFB varlıkları (CC0),
TalkingHead'in MPFB iskeleti ve ağırlıkları (CC0, Mika Suominen; kemik eksen tablosu MIT lisanslı eklentiden
okunur), sıkıştırma için glTF-Transform (MIT, `npx` ile çalışır).

Yüz kalıptan gelir: MPFB insanı (CC0) MediaPipe'ın 478 noktasıyla heykelin yüzüne uydurulur; saç ve
giysi heykelin kendi yüzeyidir. Ayrıntılar İngilizce README'de ("Face rig and skeleton").

Lisans: MIT. Ayrıntılar için [README.md](README.md).
