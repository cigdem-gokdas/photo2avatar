# Rehber

[README'ye dön](../README.tr.md) · [English](guide.md)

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
   - Boydan fotoğrafta yüz küçük kalır. `--face yakin.jpg` yüzü aynı kişinin aynı yönden çekilmiş ikinci bir
     fotoğrafından alır; saç, kıyafet ve beden ilk fotoğraftan gelir.
3. **Önce kesimi denetle** (yaklaşık 20 saniye):
   ```bash
   uv run photo2avatar prep ben.jpg         # -> out/ben/prep/preview.jpg ve fotoğrafla ilgili uyarılar
   ```
   `preview.jpg` dosyasında kişi eksiksiz olmalı, arka plandan parça kalmamalı. Öyle değilse başka bir fotoğraf
   dene; sonraki adımlar bunu düzeltemez.
4. **Üret** (8 GB'lık kartta yaklaşık 3, kafa modeliyle 6 dakika):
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

## Yandan daha çok benzesin

Yandan da daha çok benzesin istersen bir kez `uv run photo2avatar setup-head` çalıştır (modellerle birlikte yaklaşık
5 GB disk). [GNM](https://github.com/google/GNM) (Google, kodu ve ağırlıkları Apache-2.0) fotoğrafa bir kafa oturtur;
yüzün derinliği tipik bir kafadan değil senin fotoğrafından gelir. Her üretim işlemcide 2 dakika uzar, 6 GB RAM ister.
Kuruluysa kendiliğinden kullanılır (`--head auto|gnm|template`), tutmazsa tipik kafaya döner.

## Tam boy
Baştan ayağa çekilmiş bir fotoğraf (kollar yanlardan biraz açık) ayakta duran, dönen ve el hareketleri yapan bir
tüm vücut avatarı verir. Eklemler
MediaPipe Pose ile fotoğraftan, derinlikleri heykelin kesitinden bulunur; heykel Blender'ın ısı ağırlıklarıyla
iskelete bağlanır, kollar ve bacaklar A-pozuna çevrilip dinlenme pozu yapılır. Üretilen eller kesilip yerine
şablonun parmaklı elleri takılır, rengi ön kollardan alınır. Kollar gövdeye, el eteğe
değiyorsa ya da bacaklar çaprazsa avatar fotoğraftaki duruşunu olduğu gibi korur; yüz, baş ve gövde hareket eder.
`--pose free` kolları ve bacakları yine de ayırıp hareketlendirir (deneysel, yırtık kalabilir); `--pose keep` duruşu
her tam boy fotoğrafta korur. Yüz, fotoğraftaki oranlara göre biçimlendirilir. Henüz zayıf: etek ve uzun dökümlü saç
hareketi. [Ayrıntılar (İngilizce)](how-it-works.md#full-bodies)

![Tam boy fotoğraflar ve avatarları](../examples/full_body.jpg)

## Büyük GPU yoksa

[notebooks/colab.ipynb](../notebooks/colab.ipynb) ücretsiz T4'te her şeyi kurar ve
çalıştırır; `--where hf` (deneysel) şekli modelin herkese açık Hugging Face Space'inde üretir. Bu, hazırlanan
fotoğrafı üçüncü taraf bir hizmete **yükler**; anonim kota günde birkaç dakikadır, `HF_TOKEN` ile artar.

## Claude Code eklentisi

Önce `/plugin marketplace add cigdem-gokdas/photo2avatar`, sonra
`/plugin install photo2avatar@photo2avatar` ile kurulur; sonra "~/Resimler/ben.jpg'den konuşan bir avatar yap" demek yeter. Eklenti bir beceri (makineyi
denetle, üret, önizle, hata olursa ne yapılır) ve dört araçlı küçük bir MCP sunucusu getirir:
`check_setup`, `install`, `build_avatar`, `preview_avatar`. `sudo` gerektiren kurulumlar her zaman size
bırakılır.
