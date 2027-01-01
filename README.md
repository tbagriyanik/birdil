# Birdil

Türkçe ve İngilizce metinleri üç sınıfa ayıran küçük bir Transformer uygulaması:

- `evet / yes`
- `hayır / no`
- `bilmiyorum / unsure`

Birdil; tarayıcı arayüzü, PWA kurulumu ve terminal arayüzüyle çalışır. Model dosyaları `runs/small_lm/` klasöründen yüklenir.

![Birdil ekran görüntüsü](ekran.png)

## Kurulum

```bash
cd D:\\birdil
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

Matematik ifadeleri (`2+3 = 5 midir?`, `Is 12 * 4 equal to 48?`) Transformer’a gönderilmeden güvenli hesaplayıcıyla çözülür. Geçersiz işlem veya sıfıra bölme `bilmiyorum/unsure` döndürür.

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

![Birdil CLI ekran görüntüsü](ekranCLI.png)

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

## Veri kümesi ve model

- Türkçe ve İngilizce örnekler içerir.
- Noktalama ve boşluk varyasyonlarıyla güçlendirilir.
- Türkçe soru parçacıklarının `mı`, `mi`, `mu`, `mü`, `mıdır`, `midir`, `mudur`, `müdür`, `mıydı`, `miydi`, `muydu`, `müydü` biçimlerini kapsar.
- Train/eval metin çakışması kontrol edilir.
- Eval kümesi sınıf başına dengeli tutulur.
- Karakter tabanlı tokenizer harici tokenizer gerektirmez.
- Model 3 katmanlı Transformer encoder ve 3 sınıflı linear head kullanır.

## Dosya yapısı

```text
birdil/
├── data/dataset.py       # Veri kümesi ve veri üretimi
├── model/small_lm.py     # Tokenizer, model, kayıt/yükleme ve cihaz seçimi
├── runs/small_lm/        # Model, tokenizer ve kalıcı ayarlar
├── train.py              # Eğitim
├── run_cli.py            # Terminal arayüzü
├── run_web.py            # Web UI ve PWA sunucusu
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
