# birdil

Türkçe ve İngilizce metinleri üç sınıfa ayıran küçük bir Transformer uygulaması:

- `evet / yes`
- `hayır / no`
- `bilmiyorum / unsure`

birdil; tarayıcı arayüzü, PWA kurulumu ve terminal arayüzüyle çalışır. Model dosyaları `runs/small_lm/` klasöründen yüklenir.

**Canlı demo:** https://birdil.onrender.com — Render ücretsiz planında çalışır; uzun süre kullanılmazsa uyur ve ilk istekte ~30-60 saniye açılması sürebilir.

![birdil ekran görüntüsü](ekran.png)

## Kurulum

```bash
cd c:\\birdil
python -m pip install -r requirements.txt
```

Hazır model varsa doğrudan Web UI’ı başlatabilirsiniz. Model yoksa önce eğitim yapın:

```bash
python train.py --device auto
```

`auto`, CUDA kullanılabiliyorsa GPU’yu; değilse CPU’yu seçer.

## Web UI — önerilen kullanım

Sunucuyu başlatın:

```bash
python run_web.py
```

Tarayıcıda şu adresi açın:

```text
http://127.0.0.1:8080
```

Web arayüzünde Türkçe veya İngilizce soru gönderebilir; olasılık dağılımını, minimum güven eşiğini, konuşma hafızasını, dili ve CPU/GPU cihazını yönetebilirsiniz. Minimum güven eşiğinin altındaki tahminler otomatik olarak `bilmiyorum/unsure` sonucuna çevrilir. Hafıza göstergesi mevcut kayıt/kapasite değerini gösterir.

Matematik ifadeleri (`2+3 = 5 midir?`, `sin(pi/2) kaç?`), uzunluk/kütle/zaman/hacim birim dönüşümleri (`2 km kaç metre?`, `5 kg kaç gram?`), temel hız ve yoğunluk hesapları (`100 m / 20 s`, `200 g / 50 ml`) ve kelime soruları (`merhaba kelimesinde kaç harf/sesli harf var?`, `hello 2nd letter`) Transformer’a gönderilmeden güvenli çözücülerle yanıtlanır. Hesaplanan sonuç ve işlem ayrıntıları web ve CLI’da gösterilir. Desteklenmeyen veya geçersiz işlemler için model tahmini/`bilmiyorum` kullanılır.

### PWA olarak yükleme

Web UI; manifest, simge, tema rengi ve service worker içerir. Desteklenen Chrome, Edge veya Android tarayıcılarında üst menüdeki **Uygulamayı yükle / Install app** düğmesine basarak masaüstüne ya da ana ekrana ekleyebilirsiniz.

PWA temel arayüzü çevrimdışı açabilir; model tahmini için Python sunucusunun çalışması gerekir.

PWA kaynakları:

```text
/manifest.webmanifest
/sw.js
/icon.svg
```

## Terminal arayüzü

![birdil CLI ekran görüntüsü](ekranCLI.png)

```bash
python run_cli.py --device auto
```

Cihazı doğrudan seçmek için:

```bash
python run_cli.py --device cpu
python run_cli.py --device cuda
python run_cli.py --device gpu
```

CLI komutları:

| Komut | Açıklama |
|---|---|
| `/help` | Yardım menüsünü gösterir |
| `/status` | Model, cihaz ve hafıza durumunu gösterir |
| `/memory` | Son soru-cevap geçmişini gösterir |
| `/reset` | Konuşma hafızasını temizler |
| `/settings` | Ayarları gösterir |
| `/set` | `/settings` kısaltmasıdır |
| `q`, `quit` | Uygulamadan çıkar |

CLI ayarları:

| Komut | Açıklama |
|---|---|
| `/settings 1 true` | Olasılık dağılımını gösterir |
| `/settings 1 false` | Olasılık dağılımını gizler |
| `/settings 2 0.5` | Minimum güveni `0.5` yapar |
| `/settings 3 20` | Hafıza boyutunu 20 yapar |
| `/settings 4 tr` | Türkçe arayüz |
| `/settings 4 en` | İngilizce arayüz |
| `/settings 5 auto` | Otomatik cihaz seçimi |
| `/settings 5 cpu` | CPU kullanımı |
| `/settings 5 gpu` | CUDA GPU kullanımı |
| `/settings 6 true` | Model `bilmiyorum` dediğinde evet/hayır tahminini zorlar |
| `/settings 6 false` | Zorunlu tahmini kapatır |

## CPU / GPU eğitimi

```bash
python train.py --device auto
python train.py --device cpu
python train.py --device cuda
```

Ek eğitim seçenekleri:

```bash
python train.py --device cuda --epochs 60 --batch-size 32 --lr 0.001 --patience 12
```

Eğitimde sınıf ağırlıkları, mixed precision, gradient clipping, pin-memory ve early stopping kullanılır.

### Son eğitim

`train.py` CUDA ile son çalıştırması:

| Alan | Değer |
|---|---|
| Cihaz | CUDA — NVIDIA GeForce RTX 3050 |
| Eğitim / iç eval | 11,470 / 360 örnek |
| Vocab | 102 |
| Sınıflar | 0 evet/yes, 1 hayır/no, 2 bilmiyorum/unsure |
| Parametre | 576,515 |
| Mimari | d_model=128, layers=4, ff=256, heads=8 |

Not: 360 örnek `train.py` içi eval split'idir; `evaluate.py`nin 114 örneklik seti ayrıdır.

## Web API

| Method | Endpoint | Açıklama |
|---|---|---|
| `GET` | `/` | Web UI |
| `GET` | `/api/settings` | Mevcut ayarlar |
| `POST` | `/api/settings` | Ayarları günceller |
| `GET` | `/api/memory` | Konuşma hafızası |
| `POST` | `/api/chat` | Soru sınıflandırma |
| `POST` | `/api/reset` | Hafızayı temizleme |

Örnek istek:

```bash
curl -X POST http://127.0.0.1:8080/api/chat ^
  -H "Content-Type: application/json" ^
  -d "{\"message\":\"Hava güzel mi?\"}"
```

## Değerlendirme

`evaluate.py`, eğitim şablonlarıyla çakışmayan iki ayrı set ile uzun girdi setini ölçer; accuracy, macro-F1, kalibrasyon (ECE/Brier) ve hataları raporlar:

```bash
python evaluate.py
python evaluate.py --json runs/eval_report.json
python evaluate.py --set adversarial --fail-under 0.80
```

- `realistic`: günlük ve olgusal TR/EN soruları.
- `adversarial`: olumsuzluk, parçacık, case/boşluk/typo ve cümle değil ifade kalıpları.
- `long`: 64 karakter sınırını aşan girdiler; model girdiyi kelime sınırında bölüp olasılıkları karakter ağırlığıyla ortalar.

Rapor, sınıf başına precision/recall/F1 ve karışım matrisini de verir. Eşik altında kalan tahminler `bilmiyorum/unsure` olarak düzeltilir; `force_prediction` bunu override eder. Değerlendirme LM'yi doğrudan ölçer; matematik çözücü ayrı taraftadır.

### Mevcut ölçümler

`runs/small_lm` (en iyi deneme) ile:

| Set | Doğru | Accuracy | Macro-F1 | ECE |
|---|---:|---:|---:|---:|
| realistic (67) | 56 | 0.836 | 0.837 | 0.116 |
| adversarial (41) | 24 | 0.585 | 0.575 | 0.329 |
| long (6) | 2 | 0.333 | 0.300 | 0.530 |
| **toplam (114)** | **82** | **0.719** | — | — |

Kurgusal bu set, eğitim şablonlarından ayrı olduğu için iç 360 örneklik değerlendirme kümesinden (≈0.85) daha düşük görünür. Kalan hatalar ağırlıklı olarak olumsuz factual sorular, Dünya bilgisi ve "cümle değil soru" ayrımındadır; uzun girdiler hâlâ zayıftır. Bu nedenle modeli üretken kullanımdan önce bu setlerde iyileştirmek gerekir.

## Veri kümesi ve model

Eğitilmiş model Hugging Face Hub'da yayınlanmıştır:
https://huggingface.co/tbagriyanik/birdil-small-lm (MIT lisansı)

- Türkçe ve İngilizce örnekler içerir.
- Noktalama ve boşluk varyasyonlarıyla güçlendirilir.
- Türkçe soru parçacıklarının `mı`, `mi`, `mu`, `mü`, `mıdır`, `midir`, `mudur`, `müdür`, `mıydı`, `miydi`, `muydu`, `müydü` biçimlerini kapsar.
- Train/eval metin çakışması kontrol edilir.
- Eval kümesi sınıf başına dengeli tutulur.
- Karakter tabanlı tokenizer harici tokenizer gerektirmez.
- Model 4 katmanlı Transformer encoder ve 3 sınıflı linear head kullanır.

## Dosya yapısı

```text
birdil/
├── data/dataset.py       # Veri kümesi ve veri üretimi
├── data/eval_sets.py     # Şablondan bağımsız değerlendirme setleri
├── model/small_lm.py     # Tokenizer, model, kayıt/yükleme ve cihaz seçimi
├── model/normalize.py    # Ortak metin normalizasyonu
├── model/predict.py      # Uzun girdi chunking ve tahmin yardımcı programı
├── model/math_solver.py  # Matematik/birim/kelime çözücüsü
├── runs/small_lm/        # Model, tokenizer ve kalıcı ayarlar
├── train.py              # Eğitim
├── evaluate.py           # Hold-out/ajversarial değerlendirme
├── run_cli.py            # Terminal arayüzü
├── run_web.py            # Web UI ve PWA sunucusu
├── tests/                # Birim ve entegrasyon testleri
├── requirements.txt
└── README.md
```

## Sorun giderme

### Model bulunamadı

```bash
python train.py --device cpu
```

### CUDA bulunamadı

CUDA destekli PyTorch ve NVIDIA sürücüsünün kurulu olduğundan emin olun. GPU yoksa:

```bash
python run_web.py
python run_cli.py --device cpu
```

### Port 8080 kullanılıyor

PowerShell:

```powershell
$env:PORT=8090
python run_web.py
```

Sonra `http://127.0.0.1:8090` adresini açın.

## Not

Bu proje küçük bir demo modelidir. Üretim kullanımı için daha büyük ve çeşitli bir veri kümesiyle, tercihen çok dilli önceden eğitilmiş bir model kullanılması önerilir.
