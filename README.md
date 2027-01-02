# birdil

<p align="center">
  <img src="static/icon.svg" alt="birdil ikonu" width="96">
</p>

Türkçe ve İngilizce metinleri üç sınıfa ayıran küçük bir Transformer uygulaması:

- `evet / yes`
- `hayır / no`
- `bilmiyorum / unsure`

birdil; tarayıcı arayüzü, PWA kurulumu ve terminal arayüzüyle çalışır. Model dosyaları `runs/small_lm/` klasöründen yüklenir.

**Canlı demo:** https://birdil.onrender.com — Render ücretsiz planında çalışır; uzun süre kullanılmazsa uyur ve ilk istekte ~30-60 saniye açılması sürebilir.

![birdil ana ekran](ekran-ana.png)

![birdil ayarlar ve sonuç ekranı](ekran-ayarlar.png)

## Kurulum

```bash
cd C:\\birdil
python -m pip install -r requirements.txt
```

Venv kullanıyorsan önce ortamı aktive et ve `python -m pip install -r requirements.txt` çalıştır; `py` yerine `python` kullanmak aktif ortamı kullanmayı garanti eder.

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

**Hafıza modeli:** Her tarayıcı sekmesi kendi `X-Session-Id` kimliğini `localStorage`'da tutar; sunucu bu kimliğe özel bir `ConversationContext` bağlar, böylece bir kullanıcının hafızası (ve devam eden matematik işlemi) başka oturumlara sızmaz. Oturumlar 30 dakika hareketsizlikte sona erer ve en fazla 500 oturum saklanır (LRU). Ayarlardaki **Kalıcı hafıza** (`persistent_memory`) açıkken her oturumun son mesajları `runs/small_lm/memory.json` içine oturum kimliğiyle yazılır; kapalıyken her şey yalnızca RAM'dedir. Web sunucusu tek iş parçacıklıdır — istekler sırayla işlenir; bu aynı zamanda bazı CUDA build'lerinde threaded inference'ın segfault vermesini de önler. Web araştırması ise ayrı bir iş kuyruğunda (`GET /api/web_research` ile sonuçlar alınır), kısa süreli önbellek ve toplam zaman aşımı sınırıyla çalışır; yavaş bir ağ isteği diğer sohbet isteklerini bloklamaz. `BIRDIL_DEVICE` ortam değişkeni kalıcı ayarı geçersiz kılar (test/CI için).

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

![birdil CLI ekran görüntüsü](ekran-cli.png)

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
| `/copy answer` | Son cevabı panoya kopyalar (`/copy question` soru, `/copy both` ikisi) |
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
| `/settings 5 true` | Model `bilmiyorum` dediğinde evet/hayır tahminini zorlar |
| `/settings 5 false` | Zorunlu tahmini kapatır |
| `/settings 6 true` | Model emin olamadığında DuckDuckGo web araştırma sonuçlarını gösterir |
| `/settings 6 false` | Web araştırmayı kapatır |
| `/settings 7 true` | Her cevaptan sonra cevabı otomatik panoya kopyalar |
| `/settings 7 false` | Otomatik kopyalamayı kapatır |
| `/settings 8 true` veya `/settings 9 true` | Son mesajları `runs/small_lm/memory.json` içine kalıcı yazar (9 geriye dönük alias) |
| `/settings 8 false` veya `/settings 9 false` | Kalıcı hafızayı kapatır |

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

### Sürümleme ve raporlar

Her `train.py` çalışması `runs/small_lm/version.json` içine sürüm kimliği (varsayılan: zaman damgalı `vYYYYMMDD-HHMMSS`, `--version` ile değiştirilebilir), git SHA'sı, eğitim argümanları, epoch geçmişi, en iyi validation metriği, kalibrasyon ve ayrı tutulan test seti sonuçlarını yazar. Ayrıca `runs/reports/` altına JSON + Markdown eğitim raporu bırakır. `--archive` verilirse artifact'ler (`model.pt`, `tokenizer.json`, `config.json`, `calibration.json`, `aggregator.pt`) ayrıca `runs/versions/<version>/` altına kopyalanır; eski sürümler `evaluate.py --model runs/versions/<version>` ile ölçülebilir. CLI `/status` ve web `/api/settings` yanıtı model sürümünü gösterir.

### Son eğitim

`train.py` CUDA ile en son çalıştırması (`v20270102-140420`, 2027-01-02):

| Alan | Değer |
|---|---|
| Cihaz | CUDA |
| Sürüm | `v20270102-140420` (`runs/small_lm/version.json`) |
| Eğitim / validation / calibration / test | 19,436 / 1,391 / 1,391 / 1,391 örnek |
| Vocab | 102 |
| Sınıflar | 0 evet/yes, 1 hayır/no, 2 bilmiyorum/unsure |
| Parametre | 576,515 |
| Mimari | d_model=128, layers=4, ff=256, heads=8 |
| En iyi validation acc | 0.8728 |
| Ayrı test acc | 0.8907 (loss=0.4329, Brier=0.1595, ECE=0.0358) |
| Kalibrasyon | temperature=1.119, min_confidence=0.44 (acc=0.8900, coverage=0.996, answered_acc=0.891) |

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

Not: Veri kümesi artık dördüne ayrılmıştır — **validation** erken durdurma ve model seçimi için, **calibration** sıcaklık ve güven eşiği uyarlaması için, **test** ise hiçbir eğitim veya tuning adımında kullanılmayan ayrı bir hold-out setidir. `evaluate.py`nin hold-out setleri (realistic/adversarial/long/user) bu iç splits'den bağımsızdır. Bu çalıştırma negasyon/fiil/argo/yazım-hatası üreticileri eklenmiş ~23K'lık veri kümesiyle yapıldı.

## Web API

| Method | Endpoint | Açıklama |
|---|---|---|
| `GET` | `/` | Web UI (SPA) |
| `GET` | `/favicon.ico` | Site simgesi (`icon.svg`) |
| `GET` | `/api/health` | Sunucu sağlık durumu (model, cihaz, port, pid) |
| `GET` | `/api/model-metrics` | Model metrikleri (doğruluk, kalibrasyon, kuyruk) |
| `GET` | `/api/settings` | Mevcut ayarlar |
| `POST` | `/api/settings` | Ayarları günceller |
| `GET` | `/api/memory` | Konuşma hafızası |
| `POST` | `/api/chat` | Soru sınıflandırma |
| `POST` | `/api/feedback` | Geri bildirim kaydı (olumlu/olumsuz) |
| `GET` | `/api/web_research` | Web araştırma işi durumu (`job_id` parametreli) |
| `POST` | `/api/reset` | Hafızayı temizleme |

Bilinmeyen sayfa istekleri (`/api/` dışındaki) `index.html` (SPA) ile karşılaşılarak
istemci tarafı yönlendirme çalışır; API rotaları JSON `404` yanıtı verir.
`/offline` sayfası ana sayfa ile aynı stil (`app.css`, favicon, tema rengi) kullanır.

Örnek istek:

```bash
curl -X POST http://127.0.0.1:8080/api/chat ^
  -H "Content-Type: application/json" ^
  -d "{\"message\":\"Hava güzel mi?\"}"
```

Hafıza oturum kapsamlıdır: `X-Session-Id` başlığı gönderilirse `/api/chat`, `/api/memory`, `/api/reset` ve `/api/settings` yanıtındaki `memory_size` o oturumun özel `ConversationContext`'ini kullanır. Başlık yoksa paylaşılan varsayılan bağlama düşer. `POST /api/chat` gövdesinde `session_id` alanı da kabul edilir.

## Değerlendirme

`evaluate.py`, eğitim şablonlarıyla çakışmayan iki ayrı set ile uzun girdi setini ölçer; accuracy, macro-F1, kalibrasyon (ECE/Brier) ve hataları raporlar:

```bash
python evaluate.py
python evaluate.py --json runs/eval_report.json
python evaluate.py --md runs/eval_report.md
python evaluate.py --report          # runs/reports/ altına JSON+Markdown
python evaluate.py --set adversarial --fail-under 0.80
```

`--report` çıktısı modelin `version.json` kaydını (varsa) içerir; böylece aynı raporun hangi sürüme ait olduğu takip edilebilir.

- `realistic`: günlük ve olgusal TR/EN soruları.
- `adversarial`: olumsuzluk, parçacık, case/boşluk/typo ve cümle değil ifade kalıpları.
- `long`: 64 karakter sınırını aşan girdiler; model girdiyi cümle sınırlarında böler, her parçaya önceki parçadan kısa bir bağlam öneki ekler ve parça olasılıklarını `aggregator.pt` içindeki öğrenilmiş birleştirme katmanıyla birleştirir (dosya yoksa karakter ağırlıklı ortalamaya düşer).
- `user`: gerçek kullanıcı tarzı sorular — yazım hataları, eksik noktalama, argo, karışık TR/EN ve matematik içeren günlük girdiler.

Rapor, sınıf başına precision/recall/F1 ve karışım matrisini de verir. Eşik altında kalan tahminler `bilmiyorum/unsure` olarak düzeltilir; `force_prediction` bunu override eder. Değerlendirme LM'yi doğrudan ölçer; matematik çözücü ayrı taraftadır.

### Veri kalitesi denetimi

`data/similarity.py`, her değerlendirme örneğinin aynı etiketli en yakın eğitim komşusuyla karakter 4-gram Jaccard benzerliğini ölçer; `python -m data.similarity` tüm setler için rapor basar. `tests/test_similarity.py` bu skoru guardrail olarak sınırlar (kurgusal setler <0.90, iç eval split <0.95; adversarial "variant" probları kasti olarak eğitim şablonlarının üstünde durduğu için muaftır). Tam eşleşme dışındaki anlamsal sızıntıları yakalamak için bu kontrol her veri kümesi değişikliğinden sonra çalıştırılmalıdır.

### Güven kalibrasyonu

`train.py` eğitim sonunda ayrı tutulan calibration split'i üzerinde `runs/small_lm/calibration.json` üretir:

- **Temperature scaling:** Calibration logitleri üzerinde NLL'i minimize eden tek bir sıcaklık `T` öğrenilir; çıkarımda olasılıklar `softmax(logits / T)` ile hesaplanır (model dosyasına dokunulmaz). ECE/Brier/NLL önce/sonra metrikleri dosyada saklanır.
- **Güven eşiği:** `min_confidence` varsayılanı calibration setinden seçilir — cevaplanan (eşik üstü) tahminlerin doğruluğu `%85` hedefine ulaşan en düşük eşik, kapsama `%50` altına düşmeyecek şekilde. Eşik altı tahminler çalışma zamanında `bilmiyorum/unsure` sınıfına yönlendirilir.
- **Ayrı tutma:** Model seçimi (validation) ve kalibrasyon (calibration) farklı veri bölümleri üzerinden yapıldığı için kalibrasyon sonuçları model seçimine iyimser bir şekilde bağlı kalmaz. Test seti ise hiçbir eğitim veya tuning adımında kullanılmaz.
- **Varsayılan eşitleme:** CLI, Web UI ve Space aynı `calibration.json` değerini varsayılan olarak kullanır (`model/calibration.py::default_min_confidence`); kullanıcı `settings.json` veya arayüzden ezebilir.

### Mevcut ölçümler

Güncel `runs/small_lm` modeliyle (`py evaluate.py` çıktısı):

| Set | N | Accuracy | Macro-F1 | ECE | Brier |
|---|---:|---:|---:|---:|---:|
| realistic (TR/EN) | 67 | 0.746 | 0.751 | 0.166 | 0.387 |
| adversarial | 48 | 0.833 | 0.834 | 0.136 | 0.285 |
| long | 6 | 0.500 | 0.389 | 0.494 | 0.961 |
| long_real | 400 | 0.860 | 0.860 | 0.160 | 0.187 |
| user | 50 | 0.540 | 0.523 | 0.267 | 0.701 |
| **overall** | **571** | **0.813** | — | — | — |

Uzun metinlerde soru işareti taşıyan son soru cümlesi filler metinden ayrılıp modele kısa giriş olarak yeniden verilir; soru işareti bulunmayan metinler mevcut aggregator yolunu kullanır.

Kurgusal bu setler, eğitim şablonlarından ayrı olduğu için iç validation setinden daha düşük görünür. Kalan hatalar ağırlıklı olarak olgusal evet/hayır karışıklığı (model gerçek bilgiye göre değil soru biçimine göre cevap veriyor), tag-question ve `...değil mi` kalıpları, açık uçlu WH sorularının yes/no'ya kayması ve gerçek kullanıcı girdilerindeki (`user` seti) doğal dil varyasyonlarıdır. Uzun girdilerde tek cümlelik koşuşturmalar hâlâ zorlayıcıdır. Bu nedenle modeli üretim kullanımından önce bu setlerde iyileştirmek gerekir.

### Uzun girdi birleştirme katmanı

`train.py` ile modeli yeniden eğittiğinizde birleştirme katmanını da tazeleyin:

```bash
python train_aggregator.py --device auto
```

Script, `TRAIN_DATA` örneklerini dolgu cümleleri ve çeldirici sorularla sararak sentetik uzun metinler üretir, taban modelin parça olasılıklarını hesaplar ve küçük bir MLP'yi (`model/aggregator.py`) eğitir. Sonuç `runs/small_lm/aggregator.pt` olarak kaydedilir; `load_model` dosyayı otomatik yükler, `predict_text` yoksa karakter ağırlıklı ortalamaya döner.

## Akıllı cevap motoru

Model çağrılmadan önce dört deterministik katman çalışır (`core/pipeline.py`):

0. **Takip sorusu çözümleme** (`core/references.py`): "ya yarın?", "what about tomorrow?", "peki ya o?" gibi bağlamsız devam soruları, oturum hafızasındaki önceki soruya göre tam bir soruya yeniden yazılır; tüm sonraki katmanlar ve model çözümlenmiş sorguyu görür, kullanıcıya özgün metin gösterilir.
1. **Soru türü tespiti** (`core/question_type.py`): `math`, `unit`, `text`, `live_data`, `yes_no`, `open`, `statement`, `unknown` etiketlerinden birini üretir. CLI cevabın altında gri renkte gösterir.
2. **Belirsizlik algılama** (`core/uncertainty.py`): Hava, döviz, borsa, altın fiyatı, maç skoru, haber, trafik, deprem gibi gerçek zamanlı bilgi gerektiren sorular ile "olabilir mi?", "acaba", "belki" gibi varsayımsal kalıplar modele hiç sorulmadan `bilmiyorum/unsure` olarak yanıtlanır. Canlı veri soruları `needs_web` işaretlenir; `/settings 7` açıkken bu durumda web araştırma sonuçları da listelenir, salt belirsiz sorularda gösterilmez.
3. **Matematik ve metin motoru** (`model/math/` paketi): Sayı listesi işlemleri (ortalama, toplam, fark, çarpım, en küçük/büyük, ortanca), sayı özellikleri (kare, küp, karekök, faktöriyel, yarısı/çeyreği/üçte biri vb., EBOB, EKOK), oran-orantı (`2:3 = 4:x`, "100 TL'yi 2:3 oranında paylaş"), indirim/zam (`%20 indirim`), saat aritmetiği (`14:30'dan 45 dakika sonra`) ve metin analizleri (kelime sayısı, ilk/son harf, harf sıklığı, harf içerme, ters çevirme, palindrom, büyük harf sayısı) desteklenir. Motor `model/math/` altındaki modüllere ayrılmıştır (parser, arithmetic, equations, percentages, fractions, geometry, physics, units, text_analysis); `solve_math_text` ve `expand_math_continuation` eski `model/math_solver.py` konumundan olduğu gibi kullanılmaya devam eder. `... 25 midir?` biçimindeki doğrulama sorularında hesaplanan değer iddia edilenle karşılaştırılıp evet/hayır döner.

## Veri kümesi ve model

Eğitilmiş model Hugging Face Hub'da yayınlanmıştır:
https://huggingface.co/tbagriyanik/birdil-small-lm (MIT lisansı)

- Türkçe ve İngilizce örnekler içerir.
- Noktalama ve boşluk varyasyonlarıyla güçlendirilir.
- Türkçe soru parçacıklarının `mı`, `mi`, `mu`, `mü`, `mıdır`, `midir`, `mudur`, `müdür`, `mıydı`, `miydi`, `muydu`, `müydü` biçimlerini kapsar.
- Olumsuzluk + soru parçacığı kombinasyonları üreticilerle kapsanır: `değil mi/midir/miydi`, `hiç ... değil mi`, `-ebilir/-amaz` olasılık kalıpları (`olabilir mi` → unsure, `olamaz mı` → hayır), `ya`/`ki` vurgu ekleri ve kişi ekli fiil olumsuzları (`gelmiyor musun`, `bilmiyor muyuz` gibi 6 kişi kalıbı).
- Yazım hatası ve günlük konuşma çeşitliliği için deterministik augmentasyon vardır: ünlü kaybı (`güzel→guzel`), `ı/i` karışıklığı, bitişik parçacık (`güzelmi?`), BÜYÜK HARF, kesme işareti kaybı (`dont`, `isnt`) ve argo/greeting listeleri (`eyw`, `tmm kanka`, `nbr naber`, `i dunno tbh`, `hard pass`).
- Train/eval metin çakışması ve anlamsal benzerlik (`data/similarity.py`) kontrol edilir.
- Eval kümesi sınıf başına dengeli tutulur; `realistic`, `adversarial`, `long` ve gerçek kullanıcı tarzı `user` setleri ayrıdır.
- Karakter tabanlı tokenizer harici tokenizer gerektirmez.
- Model 6 katmanlı Transformer encoder ve 3 sınıflı linear head kullanır.

## Dosya yapısı

```text
birdil/
├── core/                 # Ortak pipeline, soru türü, belirsizlik algılama, takip-sorusu çözümleme, konuşma bağlamı, kalıcı hafıza deposu, ayarlar, pano, web araştırma ve rapor yazıcıları
├── data/dataset.py       # Veri kümesi ve veri üretimi (şablon + olumsuzluk/fiil/argo/yazım-hatası üreticileri)
├── data/eval_sets.py     # Şablondan bağımsız değerlendirme setleri (realistic/adversarial/long/user)
├── data/similarity.py    # Train/eval anlamsal benzerlik denetimi
├── model/small_lm.py     # Tokenizer, model, kayıt/yükleme ve cihaz seçimi
├── model/calibration.py  # Temperature scaling ve güven eşiği seçimi
├── model/versioning.py   # version.json, sürüm arşivi ve git bilgisi
├── model/normalize.py    # Ortak metin normalizasyonu
├── model/predict.py      # Uzun girdi chunking, bağlam öneki ve tahmin yardımcı programı
├── model/aggregator.py   # Öğrenilmiş parça-birleştirme katmanı
├── model/math/           # Matematik motoru (modüllere ayrılmış)
│   ├── __init__.py       # solve_math_text ve expand_math_continuation
│   ├── parser.py         # Ortak ayrıştırma yardımcıları ve sonuç yapıları
│   ├── arithmetic.py     # İfadeliler, sayı listeleri/özellikleri, oran, indirim, saat
│   ├── equations.py      # Tek değişkenli doğrusal ve kare denklemler
│   ├── percentages.py    # Yüzde ve faiz hesaplamaları
│   ├── fractions.py      # Kesirler
│   ├── geometry.py       # Düzlem ve cisim geometrisi
│   ├── physics.py        # Fizik formülleri ve bilimsel hesaplamalar
│   ├── units.py          # Birim ve sıcaklık dönüşümü
│   └── text_analysis.py  # Kelime metin analizi
├── runs/small_lm/        # Model, tokenizer ve kalıcı ayarlar
├── runs/versions/        # --archive ile saklanan sürüm anlık görüntüleri
├── runs/reports/         # Eğitim ve değerlendirme raporları (üretilir, git'e girmez)
├── train.py              # Eğitim
├── train_aggregator.py   # Uzun-girdi birleştirici eğitimi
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
