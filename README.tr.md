# photo2avatar

**Tek bir fotoğraftan iskeletli, yüz ifadeleri olan ve konuşabilen 3B avatar.**

> Durum: geliştirme aşamasında. `doctor`, `prep` ve `build`'in ilk yarısı (fotoğraf -> TripoSG ile ham ağ)
> çalışıyor; temizleme, yüz düzeneği ve iskelet sırada.

Açık görüntüden-3B modelleri (TripoSG, Hunyuan3D, TRELLIS) güzel bir *heykel* üretir; iskeleti, yüz
ifadesi yoktur, konuşamaz. photo2avatar bu heykeli kullanılabilir bir avatara çevirir: Mixamo adlı iskelet,
52 ARKit + 15 Oculus viseme şekli ve [TalkingHead](https://github.com/met4citizen/TalkingHead) ile
doğrudan konuşan bir GLB.

```bash
photo2avatar doctor           # GPU, CUDA, Blender, MPFB, disk ve RAM kontrolü
photo2avatar prep selfie.jpg  # kişiyi ayır, nesneleri maskele, gözleri hizala, kare kırp
photo2avatar build selfie.jpg # şimdilik: out/selfie/triposg/raw.glb + views.png
```

## Arka uçlar ve lisanslar

photo2avatar'ın kendisi MIT lisanslıdır. Arka uçların ağırlıkları ve çalıştırma kodu bu repoda **yoktur**,
ilk çalıştırmada ayrıca iner ve kendi lisanslarına tabidir:

| Arka uç | Çıktı | VRAM (yaklaşık) | Ağırlıklar | Çalıştırma kodu |
|---|---|---|---|---|
| **TripoSG** (varsayılan) | şekil | 8 GB | MIT | kısmen Tencent Hunyuan / FlashVDM Community lisanslı: **AB, Birleşik Krallık ve Güney Kore'de geçersiz**; ilk çalıştırmada ayrıca iner |
| Hunyuan3D-2.1 | şekil + PBR doku | şekil 10 GB, doku 21 GB | Tencent Hunyuan Community: **AB, Birleşik Krallık ve Güney Kore'de geçersiz** | aynı |
| TRELLIS | şekil + doku | 16 GB | MIT | MIT |

Hazırlıkta kullanılan diğer modeller: BiRefNet (MIT), MediaPipe (Apache-2.0), MakeHuman / MPFB varlıkları (CC0).

Lisans: MIT. Ayrıntılar için [README.md](README.md).
