# photo2avatar

**Tek bir fotoğraftan iskeletli, yüz ifadeleri olan ve konuşabilen 3B avatar.**

> Durum: geliştirme aşamasında. Şimdilik `photo2avatar doctor` ve `photo2avatar prep` çalışıyor.

Açık görüntüden-3B modelleri (TripoSG, Hunyuan3D, TRELLIS) güzel bir *heykel* üretir; iskeleti, yüz
ifadesi yoktur, konuşamaz. photo2avatar bu heykeli kullanılabilir bir avatara çevirir: Mixamo adlı iskelet,
52 ARKit + 15 Oculus viseme şekli ve [TalkingHead](https://github.com/met4citizen/TalkingHead) ile
doğrudan konuşan bir GLB.

```bash
photo2avatar doctor           # GPU, CUDA, Blender, MPFB, disk ve RAM kontrolü
photo2avatar prep selfie.jpg  # kişiyi ayır, nesneleri maskele, gözleri hizala, kare kırp
```

Varsayılan arka uç **TripoSG**'dir (MIT, ~8 GB VRAM). Hunyuan3D-2.1'in lisansı AB, Birleşik Krallık
ve Güney Kore'de geçerli değildir.

Lisans: MIT. Ayrıntılar için [README.md](README.md).
