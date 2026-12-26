# photo2avatar

**Bir fotoğraf ver, konuşan, göz kırpan ve hareket eden 3B avatarını al.**

[![CI](https://github.com/cigdem-gokdas/photo2avatar/actions/workflows/ci.yml/badge.svg)](https://github.com/cigdem-gokdas/photo2avatar/actions/workflows/ci.yml)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/cigdem-gokdas/photo2avatar/blob/main/notebooks/colab.ipynb)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[English](README.md)

![Konuşan üç avatar](examples/talking.gif)

## Neden

Açık görüntüden-3B modelleri fotoğraftan güzel bir *heykel* çıkarır. Heykelin kemiği, mimiği ve sesi yoktur.
photo2avatar o heykeli kendi bilgisayarında canlandırır ve sana sıradan tek bir `.glb` dosyası verir.

![Fotoğraftan kesime, şekle ve konuşan avatara](examples/pipeline.jpg)

| Ne alıyorsun | |
|---|---|
| **Konuşan bir yüz** | 52 ARKit şekli, 15 ağız şekli, Türkçe ve İngilizce dudak uyumu |
| **Hareket eden bir gövde** | parmaklı ve gözlü kendi iskeletimiz; tam boyda on, büstte üç hareket |
| **Gerçek parçalar** | saç, gözlük, göz, diş ve dil ayrı birer nesne |
| **Her yerde açılan dosya** | three.js, Blender, oyun motorları ya da içindeki küçük web oynatıcısı |

## Dene

| | Gereken | Fotoğrafın | Başla |
|---|---|---|---|
| **Colab** | tarayıcı | kendi Colab oturumuna gider | [defteri aç](https://colab.research.google.com/github/cigdem-gokdas/photo2avatar/blob/main/notebooks/colab.ipynb) |
| **Kendi bilgisayarın** | Linux ya da WSL2, 8 GB NVIDIA kart | sende kalır | aşağıdaki komutlar |
| **Claude Code** | aynı bilgisayar | sende kalır | "ben.jpg'den konuşan bir avatar yap" |
| **Hugging Face** (deneysel) | büyük GPU gerekmez | kesilmiş hali herkese açık bir Space'e gider | [`--where hf`](docs/rehber.md#büyük-gpu-yoksa) |

```bash
git clone https://github.com/cigdem-gokdas/photo2avatar && cd photo2avatar
uv sync --extra triposg
uv run photo2avatar doctor           # neyin eksik olduğunu ve çözümünü söyler
uv run photo2avatar build ben.jpg    # -> out/ben/avatar.glb
uv run photo2avatar view out/ben     # bir cümle yaz, konuşmasını izle
```

Claude Code'da: `/plugin marketplace add cigdem-gokdas/photo2avatar`, sonra `/plugin install photo2avatar@photo2avatar`.

**Sonucu en çok fotoğraf belirler:** tek kişi, net, yüzü kameraya dönük, ışığı dengeli, koyu gözlüksüz.
[Fotoğraf ve seçenekler](docs/rehber.md)

## Kişiye benziyor mu?

![Fotoğraf ve avatar yan yana](examples/before_after.jpg)

Her üretim bunu ölçer: fotoğraftaki yüz noktaları, biten avatarınkilerle karşılaştırılır. Fark büyükse uyarır.

![Fotoğraf ile avatar arasındaki fark: Ayla %1,1, Deniz %1,8, Kerem %3,2; iki ayrı kişi %5,9; uyarı sınırı %5](examples/likeness.svg)

| RTX 4060'ta (8 GB) ölçüldü | |
|---|---|
| Üretim süresi | yaklaşık 3 dakika, [isteğe bağlı kafa modeliyle](docs/rehber.md#yandan-daha-çok-benzesin) 6 dakika |
| En yüksek GPU belleği | 3,4 GB |
| Avatar dosyası | yaklaşık 2 MB |

## Tam boy da olur

![Tam boy fotoğraflar ve avatarları](examples/full_body.jpg)

Kollar kavuşmuş ya da el belde mi? Avatar fotoğraftaki duruşu korur; yalnız yüz, baş ve gövde hareket eder.

*Bu sayfadaki herkes sentetiktir. Repoda gerçek bir kişinin fotoğrafı yoktur.*

## Henüz yapamadıkları

- Tek fotoğraf tek yönü gösterir: profil ve arka taraf olası bir tahmindir.
- Yandan gelen sert ışık ve gölge renklerde kısmen kalır.
- Etek ve uzun saç gövdeyle birlikte hareket eder, kendi başına değil.
- Koyu güneş gözlüğünün arkasındaki gözler uydurulur.

## Devamı

| | |
|---|---|
| [Rehber](docs/rehber.md) | fotoğraf, seçenekler, tam boy, büyük GPU yoksa, Claude Code |
| [Oynatıcı](docs/player.md) (İngilizce) | kendi web sayfanda avatar, dudak uyumu, hareketler |
| [Nasıl çalışıyor](docs/how-it-works.md) (İngilizce) | fotoğraftan iskelete her adım |
| [Katkı](CONTRIBUTING.md) (İngilizce) | kurulum, testler, fikirler |

## Lisans

photo2avatar [MIT](LICENSE) lisanslıdır. Modeller ilk kullanımda iner ve kendi lisanslarına bağlıdır:

| Şekil modeli | Çalıştığı yer | Ağırlıklar |
|---|---|---|
| **TripoSG** (varsayılan) | senin kartında, 8 GB, [kendi MIT kodumuzla](docs/how-it-works.md#triposg-without-its-restricted-code) | MIT |
| TRELLIS | `--where hf` | MIT |
| TRELLIS.2 | `--where hf`, denenmedi | MIT |
| Hunyuan3D-2.1 | `--where hf` | Tencent Community: **AB, Birleşik Krallık ve Güney Kore'de geçersiz** |

Ayrıca: GNM ve MediaPipe (Apache-2.0), BiRefNet, glTF-Transform ve three.js (MIT), MakeHuman / MPFB varlıkları (CC0).
[Ayrıntılar](docs/how-it-works.md#models-and-assets)
