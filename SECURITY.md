# Güvenlik Politikası

## Desteklenen sürüm

Yalnızca `main` dalındaki en güncel sürüm güvenlik düzeltmeleri için desteklenir.

## Açık bildirme

Güvenlik açığını herkese açık issue olarak paylaşmayın. Ayrıntıları ve yeniden
üretme adımlarını depo yöneticisine özel bir kanaldan iletin. Yanıtı 7 gün
içinde vermeyi, doğrulanan açıklar için düzeltme yayımlamayı hedefliyoruz.

Lütfen hassas kullanıcı verilerini, erişim anahtarlarını veya canlı sistem
bilgilerini rapora eklemeyin.

## Bilinen güvenlik sınırları

- **Oturum kimliği (`X-Session-Id`):** İstemci tarafından gönderilen rastgele
  kimlik yalnızca oturum içi konuşma hafızasını birbirinden ayırmak içindir;
  kimlik doğrulama veya yetkilendirme sağlamaz. Gerçek kullanıcı izolasyonu
  gereken dağıtımlarda sunucu taraflı imzalı oturum veya kimlik doğrulama
  katmanı eklenmelidir.
- **Hız sınırlama:** `/api/chat` ve `/api/feedback` uç noktaları aynı IP
  tabanlı hız sınırına tabidir (`429 Rate limit exceeded`).
- **Ters vekil / IP başlığı:** [render.yaml](render.yaml) içinde
  `BIRDIL_CLIENT_IP_HEADER=X-Forwarded-For` tanımlıdır. Bu ayar yalnızca
  güvenilir bir ters vekil (Render vb.) arkasında kullanılmalı ve canlı
  ortamda proxy başlık davranışı doğrulanmalıdır.
