<picture>
  <source media="(max-width: 600px)" srcset="art/tr/hero-mobile.svg">
  <img src="art/tr/hero.svg" width="860" alt="photo2avatar. Bir fotoğraf ver, konuşan, göz kırpan ve hareket eden 3B avatarını al. Kendi bilgisayarında çalışır. Noktalardan oluşan bir yüz fotoğrafından dışarı eğilip konuşuyor.">
</picture>

# photo2avatar

[English](README.md)

Açık görüntüden-3B modelleri fotoğraftan güzel bir heykel çıkarır: kemiği, mimiği ve sesi yoktur. photo2avatar o heykeli kendi bilgisayarında canlandırır ve sana sıradan tek bir `.glb` dosyası verir.

![Göz kırpan ve konuşan üç sentetik avatar](examples/talking.gif)

<picture>
  <source media="(max-width: 600px)" srcset="art/tr/steps-mobile.svg">
  <img src="art/tr/steps.svg" width="860" alt="Aynı kişi için dört adım: fotoğraf, arka plandan kesilmiş kişi, gri 3B heykel ve ağzı açık avatar">
</picture>

| Ne alıyorsun? | |
|---|---|
| **Konuşan bir yüz** | 52 ARKit şekli, 15 ağız şekli, Türkçe ve İngilizce dudak uyumu |
| **Hareket eden bir gövde** | parmaklı ve gözlü kendi iskeletimiz; tam boyda on, büstte üç hareket |
| **Gerçek parçalar** | saç, gözlük, göz, diş ve dil ayrı birer nesne |
| **Her yerde açılan dosya** | three.js, Blender, oyun motorları ya da içindeki küçük web oynatıcısı |

<img src="art/tr/body.svg" width="424" alt="İki tam boy fotoğraf ve ayakta duran, el sallayan, omuz silken, selam veren avatarları"> <img src="art/tr/viewer.svg" width="424" alt="İzleme sayfası: fotoğraf, heykel ve el sallayan avatar yan yana; metin kutusu, dil, ruh hâli ve hareket seçimi">

*Bu sayfadaki herkes sentetiktir. Repoda gerçek bir kişinin fotoğrafı yoktur.*

## Dene

| | Gereken | Fotoğrafın | Başla |
|---|---|---|---|
| **Colab** | tarayıcı | kendi Colab oturumuna gider | [defteri aç](https://colab.research.google.com/github/cigdem-gokdas/photo2avatar/blob/main/notebooks/colab.ipynb) |
| **Kendi bilgisayarın** | Linux ya da WSL2, 8 GB NVIDIA kart, [uv](https://docs.astral.sh/uv/) | sende kalır | aşağıdaki komutlar |
| **Claude Code** | aynı bilgisayar | sende kalır | "ben.jpg'den konuşan bir avatar yap" |
| **Hugging Face** (deneysel) | büyük GPU gerekmez | kesilmiş hâli herkese açık bir Space'e gider | [`--where hf`](docs/rehber.md#büyük-gpu-yoksa) |

```bash
git clone https://github.com/cigdem-gokdas/photo2avatar && cd photo2avatar
uv sync --extra triposg
uv run photo2avatar doctor           # neyin eksik olduğunu ve çözümünü söyler
uv run photo2avatar build ben.jpg    # -> out/ben/avatar.glb
uv run photo2avatar view out/ben     # bir cümle yaz, konuşmasını izle
```

İlk üretim birkaç GB model ağırlığı indirir. Claude Code'da:

```text
/plugin marketplace add cigdem-gokdas/photo2avatar
/plugin install photo2avatar@photo2avatar
```

**Sonucu en çok fotoğraf belirler:** tek kişi, net, yüzü kameraya dönük, dengeli ışıkta, koyu gözlüksüz. [Fotoğraf ve seçenekler](docs/rehber.md)

## Kişiye benziyor mu?

<picture>
  <source media="(max-width: 600px)" srcset="art/tr/likeness-photos-mobile.svg">
  <img src="art/tr/likeness-photos.svg" width="860" alt="Üç fotoğraf, her birinin yanında avatarı">
</picture>

<picture>
  <source media="(max-width: 600px)" srcset="art/tr/likeness-mobile.svg">
  <img src="art/tr/likeness.svg" width="860" alt="Fotoğraf ile avatar arasındaki fark: Ayla %1,1, Deniz %1,8, Kerem %3,2. İki farklı kişi: %5,9. Uyarı sınırı %5.">
</picture>

Her üretim bunu ölçer ve yüz fotoğraftan fazla uzaksa seni uyarır.

| RTX 4060'ta (8 GB) ölçüldü | |
|---|---|
| Üretim süresi | yaklaşık 3 dakika, [isteğe bağlı kafa modeliyle](docs/rehber.md#yandan-daha-çok-benzesin) 6 dakika |
| En yüksek GPU belleği | 3,4 GB |
| Avatar dosyası | yaklaşık 2 MB |

## Nasıl çalışır?

<picture>
  <source media="(max-width: 600px)" srcset="art/tr/flow-mobile.svg">
  <img src="art/tr/flow.svg" width="860" alt="Fotoğraftan dosyaya: fotoğraf, BiRefNet ile kesim, TripoSG ile heykel, Blender&#x27;da doku ve yüz şekilleri, hareketli iskelet, yaklaşık 2 MB&#x27;lık avatar.glb">
</picture>

[Fotoğraftan iskelete bütün adımlar (İngilizce)](docs/how-it-works.md)

## Teknolojiler

| Bölüm | Teknoloji | Burada ne yapıyor? |
|---|---|---|
| Kesim | BiRefNet, ONNX Runtime | kişiyi arka plandan ayırır |
| Şekil | TripoSG ağırlıkları, PyTorch, kendi MIT ağ kodumuz | görünmeyen tarafıyla birlikte heykeli üretir |
| Yüz | MediaPipe, isteğe bağlı GNM | yüz noktaları, benzerlik ölçümü, kafanın derinliği |
| İskelet ve doku | Blender ve MPFB | iskelet, yüz şekilleri, fotoğraftan doku |
| Dosya | glTF-Transform | küçük bir GLB |
| Oynatıcı | three.js | tarayıcıda konuşma, göz kırpma, bakış ve hareket |
| Claude | skill ve MCP sunucusu | bilgisayarı denetler, üretir, gösterir |

## Henüz yapamadıkları

- Tek fotoğraf tek yönü gösterir: profil ve arka taraf olası bir tahmindir.
- Yandan gelen sert ışık ve gölge renklerde kısmen kalır.
- Etek ve uzun saç gövdeyle birlikte hareket eder, kendi başına değil.
- Koyu güneş gözlüğünün arkasındaki gözler uydurulur.

## Devamı

Fotoğraf ve seçenekler için [Rehber](docs/rehber.md), kendi web sayfan için [Oynatıcı](docs/player.md), kurulum ve testler için [Katkı](CONTRIBUTING.md), [Değişiklikler](CHANGELOG.md).

## Lisans

photo2avatar [MIT](LICENSE) lisanslıdır. Modeller ilk kullanımda iner ve kendi lisanslarını korur:

| Şekil modeli | Nerede çalışır? | Ağırlıklar |
|---|---|---|
| **TripoSG** (varsayılan) | kendi kartında, 8 GB | MIT |
| TRELLIS, TRELLIS.2 (denenmedi) | `--where hf` | MIT |
| Hunyuan3D-2.1 | `--where hf` | Tencent Community: **AB, Birleşik Krallık ve Güney Kore'de lisanslı değil** |

Ayrıca: GNM ve MediaPipe (Apache-2.0), BiRefNet, glTF-Transform ve three.js (MIT), MakeHuman / MPFB varlıkları (CC0). [Ayrıntılar](docs/how-it-works.md#models-and-assets)
