---
title: birdil Chat
emoji: 🐦
colorFrom: blue
colorTo: green
sdk: gradio
sdk_version: 4.x
app_file: app.py
pinned: false
license: mit
short_description: TR/EN yes-no-unsure text classifier demo
---

# birdil Chat

Türkçe ve İngilizce metinleri üç sınıfa ayıran küçük Transformer'ın
tarayıcıda çalışan demosu: **evet / hayır / bilmiyorum**.

Model ağırlıkları: [tbagriyanik/birdil-small-lm](https://huggingface.co/tbagriyanik/birdil-small-lm)
(~576K parametre, karakter tokenizer, MIT lisansı)

Canlı demo: https://birdil.onrender.com

Matematik ifadeleri, birim dönüşümleri ve kelime soruları modelden önce
deterministik çözücülerle yanıtlanır. Güven eşiği altındaki tahminler
`bilmiyorum/unsure` olarak gösterilir.

Web ve CLI ayarları `runs/small_lm/settings.json` dosyasını paylaşır. Web
geri bildirimleri otomatik eğitim verisine dönüştürülmez; insan incelemesi
bekleyen ayrı bir havuzda tutulur. Web API model durumunu `/api/health`,
değerlendirme ve A/B özetini `/api/model-metrics` ile sağlar.

Site simgesi (`/favicon.ico`) `icon.svg` ile sunulur. Bilinmeyen sayfa
istekleri `index.html` (SPA) ile karşılaşılarak istemci tarafı
yönlendirme çalışır; `/offline` sayfası ana sayfa ile aynı stil
(`app.css`, favicon, tema rengi) kullanır.

## Son eğitim (v20270102-161118)

| Alan | Değer |
|---|---|
| Cihaz | CUDA |
| Eğitim / validation / calibration / test | 19,436 / 1,391 / 1,391 / 1,391 örnek |
| Vocab | 102 |
| Sınıflar | 0 evet/yes, 1 hayır/no, 2 bilmiyorum/unsure |
| Parametre | 576,515 |
| Mimari | d_model=128, layers=4, ff=256, heads=8 |
| En iyi validation acc | 0.8728 |
| Ayrı test acc | 0.8907 (loss=0.4329, Brier=0.1595, ECE=0.0358) |
| Kalibrasyon | temperature=1.119, min_confidence=0.44 |

**Sınıf başına metrikler (test, n=1391):**

| Sınıf | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| evet / yes | 0.79 | 0.84 | 0.81 | 402 |
| hayır / no | 0.89 | 0.86 | 0.87 | 638 |
| bilmiyorum / unsure | 0.92 | 0.91 | 0.92 | 351 |

**Kalibrasyon (önce → sonra):**

| Metrik | Önce | Sonra |
|---|---:|---:|
| ECE | 0.0269 | 0.0261 |
| Brier | 0.1704 | 0.1688 |
| NLL | 0.3289 | 0.3251 |

**Hold-out değerlendirme:** realistic `0.746`, adversarial `0.789`, long `0.417`, long_real `0.856`, user_curated `0.547`, user_synthetic `0.503` accuracy. Kullanıcı kümeleri ayrı raporlanır; sentetik küme gerçek kullanıcı verisinin yerine geçmez.

## Çalıştırma

Space, `tbagriyanik/birdil-small-lm` deposunu `snapshot_download` ile indirip
CPU'da yükler. Girdi 64 karakteri aşarsa kelime sınırında bölünüp olasılıklar
karakter ağırlığıyla ortalanır.

## Sınırlamalar

Bu küçük bir demo modelidir; üretim için daha büyük, çeşitli veri kümeli bir
model önerilir.
