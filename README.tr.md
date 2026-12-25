# photo2avatar

**Tek bir fotoğraftan iskeletli, yüz ifadeleri olan ve konuşabilen 3B avatar.**

[![CI](https://github.com/cigdem-gokdas/photo2avatar/actions/workflows/ci.yml/badge.svg)](https://github.com/cigdem-gokdas/photo2avatar/actions/workflows/ci.yml)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/cigdem-gokdas/photo2avatar/blob/main/notebooks/colab.ipynb)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

![Konuşan üç avatar](examples/talking.gif)

![Fotoğraf ve avatar yan yana](examples/before_after.jpg)

> Durum: geliştirme aşamasında. `build` tek fotoğraftan konuşan, göz kırpan ve hareket eden bir GLB üretiyor,
> `view` onu Türkçe ya da İngilizce konuşturuyor; bir Claude Code eklentisi ikisini de yönetiyor.

Açık görüntüden-3B modelleri (TripoSG, Hunyuan3D, TRELLIS) güzel bir *heykel* üretir; iskeleti, yüz
ifadesi yoktur, konuşamaz. photo2avatar bu heykeli kullanılabilir bir avatara çevirir:

- kişiye oturtulmuş, parmaklı ve gözlü **kendi iskeletimiz** (Mixamo kemik adlarıyla)
- 52 ARKit yüz şekli + konuşma için 15 ağız şekli
- dosyanın içinde on hareket: nefes, baş sallama, el sallama, kendi etrafında dönme, OK, başparmak, omuz silkme, namaste ...
- **kendi web oynatıcımız**: Türkçe ve İngilizce dudak senkronu, göz kırpma, bakış, ruh hali (yalnız three.js ister)

```bash
git clone https://github.com/cigdem-gokdas/photo2avatar && cd photo2avatar
uv sync --extra triposg            # Linux + NVIDIA GPU (8 GB); Windows'ta WSL2 ile de çalışır
uv run photo2avatar doctor         # neyin eksik olduğu ve nasıl düzeltileceği
uv run photo2avatar build examples/inputs/ayla.jpg   # -> out/ayla/avatar.glb (~3 MB), yaklaşık 3 dakika
uv run photo2avatar view out/ayla  # fotoğraf | heykel | konuşan avatar, tarayıcıda (Türkçe / İngilizce)
```

Yandan da daha çok benzesin istersen bir kez `uv run photo2avatar setup-head` çalıştır (modellerle birlikte yaklaşık
5 GB disk). [GNM](https://github.com/google/GNM) (Google, kodu ve ağırlıkları Apache-2.0) fotoğrafa bir kafa oturtur;
yüzün derinliği tipik bir kafadan değil senin fotoğrafından gelir. Her üretim işlemcide 2 dakika uzar, 6 GB RAM ister.
Kuruluysa kendiliğinden kullanılır (`--head auto|gnm|template`), tutmazsa tipik kafaya döner.

GPU yok mu? `--where hf` ya da Colab kullanın.

## Kendi avatarını yap, adım adım

1. **Kurulum** (bir kez; Linux ya da Windows'ta WSL2, NVIDIA ekran kartı):
   ```bash
   git clone https://github.com/cigdem-gokdas/photo2avatar && cd photo2avatar
   uv sync --extra triposg
   uv run photo2avatar doctor
   ```
   `doctor` çıktısı `0 problem(s)` ile bitmeli; eksik olan her satır nasıl düzeltileceğini söyler. İlk üretimde
   model ağırlıkları da iner (birkaç GB).
2. **Fotoğrafı seç** (JPEG ya da PNG; iPhone'un HEIC dosyasını JPEG olarak dışa aktar). Tek kişi, net, yüzü kameraya dönük. Arka plan ne olursa olsun kişi kesilip alınır.
   - Tam boy: baştan ayağa kadrajda, ayaklar görünür, kollar gövdeden biraz açık, önünde eşya yok. Telefonu
     göğüs hizasında dik tut; kişi karenin yüksekliğinin çoğunu doldursun. Yüzdeki ayrıntı, yüzün kaç piksel
     olduğuna bağlıdır (`prep` 120 pikselin altında uyarır).
   - Büst: baş ve omuzlar, yüz en az 300 piksel genişlikte.
   - Işık dengeli olsun: yandan vuran sert güneş ya da lamba dokuda kalır. Gölgede kalan yüz koyu çıkar;
     `--light 2` renkleri aydınlatır.
3. **Önce kesimi denetle** (yaklaşık 20 saniye):
   ```bash
   uv run photo2avatar prep ben.jpg         # -> out/ben/prep/preview.jpg ve fotoğrafla ilgili uyarılar
   ```
   `preview.jpg` dosyasında kişi eksiksiz olmalı, arka plandan parça kalmamalı. Öyle değilse başka bir fotoğraf
   dene; sonraki adımlar bunu düzeltemez.
4. **Üret** (8 GB'lık kartta 3-4 dakika):
   ```bash
   uv run photo2avatar build ben.jpg        # -> out/ben/avatar.glb, önizleme: out/ben/avatar/views.png
   ```
   Ekran kartını ya da çok bellek kullanan programları kapat; üretim yaklaşık 6 GB RAM ister. Şeklin kendisi
   garip çıktıysa `--seed 7` ile başka bir şekil dene.
5. **Bak ve konuştur:**
   ```bash
   uv run photo2avatar view out/ben         # http://127.0.0.1:8765/ : bir cümle yaz, hareketleri dene
   ```
6. **Kullan:** `out/ben/avatar.glb` tek bir dosyadır; kendi oynatıcımızda, three.js, Blender ya da oyun motorunda açılır.
   Kodu güncelledikten sonra `uv run python scripts/rebuild.py out/ben` şekli koruyup dokuyu ve iskeleti
   yaklaşık bir dakikada yeniler.

Fotoğrafın bilgisayarında kalır (`--where hf` seçmezsen) ve `out/` klasörü git'e girmez.

## Tüm vücut (ilk sürüm)

Baştan ayağa çekilmiş bir fotoğraf (kollar yanlardan biraz açık) ayakta duran, dönen ve el hareketleri yapan bir
tüm vücut avatarı verir. Eklemler
MediaPipe Pose ile fotoğraftan, derinlikleri heykelin kesitinden bulunur; heykel Blender'ın ısı ağırlıklarıyla
iskelete bağlanır, kollar ve bacaklar A-pozuna çevrilip dinlenme pozu yapılır. Üretilen eller kesilip yerine
şablonun parmaklı elleri takılır, rengi ön kollardan alınır. Kollar gövdeye, el eteğe
değiyorsa ya da bacaklar çaprazsa avatar fotoğraftaki duruşunu olduğu gibi korur; yüz, baş ve gövde hareket eder.
`--pose free` kolları ve bacakları yine de ayırıp hareketlendirir (deneysel, yırtık kalabilir); `--pose keep` duruşu
her tam boy fotoğrafta korur. Yüz, fotoğraftaki oranlara göre biçimlendirilir. Henüz zayıf: etek ve uzun dökümlü saç
hareketi. Ayrıntılar İngilizce README'de.

![Tam boy fotoğraflar ve avatarları](examples/full_body.jpg)

## Hareketler

Her avatarın GLB dosyasında kendi animasyonları var, Blender'da o avatarın ölçülerine göre üretilir: herkes için
`idle` (nefes ve hafif salınım), `nod` (evet) ve `shake` (hayır); tam vücutlar için `wave` (el sallama), `turn` (küçük
adımlarla kendi etrafında bir tur), `ok`, `handup` (el kaldırma), `thumbsup` (başparmak), `shrug` (omuz silkme) ve
`namaste`. Bunlar sıradan glTF animasyonları: three.js, model-viewer, Blender ya da bir oyun motoru doğrudan oynatır.

## Oynatıcı

Oynatıcı kendi sayfanıza koyabileceğiniz küçük bir modüldür (`photo2avatar/player/`: `player.js` ve `lips.js`);
sayfada three.js'den başka bir şey istemez:

```js
import { Player } from "./player/player.js";
const p = new Player(document.getElementById("stage"));
await p.load("avatar.glb");
p.say("Merhaba!", { lang: "tr" });      // tarayıcının sesi ya da { audio: birAudioBuffer }
p.play("wave");  p.mood("happy");  p.view("upper");
```

Türkçe yazıldığı gibi, harf harf okunur; İngilizce için yazım kuralları var; sayılar yazıya çevrilir. p, b ve m'de
dudaklar gerçekten kapanır. Ses dosyası verirseniz kelimeler yalnız ses duyulan yerlere yerleşir. Ayrıntılar
İngilizce README'de.

Kemik ve şekil adları yaygın düzene uyar; dosya [TalkingHead](https://github.com/met4citizen/TalkingHead) gibi başka
oynatıcılarda da kullanılabilir.

## Arka uçlar ve lisanslar

photo2avatar'ın kendisi MIT lisanslıdır. Model ağırlıkları bu repoda **yoktur**, ilk çalıştırmada ayrıca iner
ve kendi lisanslarına tabidir:

| Arka uç | Çıktı | VRAM (yaklaşık) | Ağırlıklar | Çalıştırma kodu |
|---|---|---|---|---|
| **TripoSG** (varsayılan) | şekil | 8 GB | MIT | **photo2avatar'ın kendi yazımı (MIT)**, aşağıya bakın |
| Hunyuan3D-2.1 (yalnız `--where hf`) | şekil + PBR doku | şekil 10 GB, doku 21 GB | Tencent Hunyuan Community: **AB, Birleşik Krallık ve Güney Kore'de geçersiz** | aynı, yazarların Space'inde çalışır |
| TRELLIS (yalnız `--where hf`) | şekil + doku | 16 GB | MIT | MIT, topluluk Space'inde çalışır |
| TRELLIS.2 (`--where hf --backend trellis2`) | şekil + doku | 24 GB | MIT | denenmedi: Space'i ücretsiz hesabın verdiğinden uzun GPU süresi istiyor |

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

Diğer modeller ve varlıklar: GNM kafa modeli (Apache-2.0, isteğe bağlı, `setup-head` indirir), BiRefNet (MIT), MediaPipe (Apache-2.0), MakeHuman / MPFB varlıkları (CC0),
sıkıştırma için glTF-Transform (MIT, `npx` ile çalışır), web oynatıcısında three.js (MIT). İskelet, deri ağırlıkları,
hareketler, dudak senkronu ve oynatıcı photo2avatar'ın kendisinindir.

Yüz kalıptan gelir: MPFB insanı (CC0) MediaPipe'ın 478 noktasıyla heykelin yüzüne uydurulur; giysi heykelin
kendi yüzeyidir. Saç uzunluğunu, dış çizgisini ve rengini heykelden alır ama tutam tutam yeniden kurulur. Gözlük
fotoğraftan silinip ayrı bir nesne olarak yapılır; koyu camlı gözlüğün arkasındaki gözler tahmindir. Sakal ve şapka da
tanınır; şapkanın altında heykelin kendi saçı kalır. Ayrıntılar İngilizce README'de ("Face rig and skeleton").

Lisans: MIT. Ayrıntılar için [README.md](README.md).
