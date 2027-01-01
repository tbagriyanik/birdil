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
(~3,3M parametre, karakter tokenizer, MIT lisansı)

Canlı demo: https://birdil.onrender.com

Matematik ifadeleri, birim dönüşümleri ve kelime soruları modelden önce
deterministik çözücülerle yanıtlanır. Güven eşiği altındaki tahminler
`bilmiyorum/unsure` olarak gösterilir.

## Çalıştırma

Space, `tbagriyanik/birdil-small-lm` deposunu `snapshot_download` ile indirip
CPU'da yükler. Girdi 64 karakteri aşarsa kelime sınırında bölünüp olasılıklar
karakter ağırlığıyla ortalanır.

## Sınırlamalar

Bu küçük bir demo modelidir; üretim için daha büyük, çeşitli veri kümeli bir
model önerilir.
