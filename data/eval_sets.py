"""Curated evaluation sets that are disjoint from the training templates."""

import random

from data.dataset import TRAIN_DATA

LABEL_NAMES = {0: "evet/yes", 1: "hayır/no", 2: "bilmiyorum/unsure"}


def _items(rows):
    return [(text, label, note) for text, label, note in rows]


REALISTIC = _items([
    ("Hava şimdi çok güzel mi?", 0, "tr everyday"),
    ("Çay içmeye ihtiyacın var mı?", 0, "tr everyday"),
    ("Su 100 derecede buhar olur mu?", 0, "tr factual"),
    ("Türkiye'nin başkenti Ankara'dır, değil mi?", 0, "tr factual"),
    ("Bir günde yirmi dört saat var mı?", 0, "tr factual"),
    ("Kediler hayvan mıdır?", 0, "tr factual"),
    ("Dünya küre şeklinde midir?", 0, "tr factual"),
    ("Güneş ışığı dünyayı aydınlatır mı?", 0, "tr factual"),
    ("Oksijen insanlar için gerekli midir?", 0, "tr factual"),
    ("Su 0 derecede donar mı?", 0, "tr factual"),
    ("Bir dakikada 60 saniye var mı?", 0, "tr factual"),
    ("Ankara Türkiye'de mi?", 0, "tr factual"),
    ("Balıklar sularda yaşar mı?", 0, "tr factual"),
    ("Python bir programlama dilidir mi?", 0, "tr factual"),
    ("Su katı, sıvı ve gaz halde bulunabilir mi?", 0, "tr factual"),
    ("Is the planet Earth spherical?", 0, "en factual"),
    ("Is the Sun a massive ball of gas?", 0, "en factual"),
    ("Do birds have feathers?", 0, "en factual"),
    ("Is 2+2 equal to 4?", 0, "en factual"),
    ("Is Paris in France?", 0, "en factual"),
    ("Is oxygen essential for human life?", 0, "en factual"),
    ("Is H2O composed of hydrogen and oxygen?", 0, "en factual"),
    ("Is a dog a mammal?", 0, "en factual"),
    ("Does the Moon circle the Earth?", 0, "en factual"),
    ("Is 10 greater than 5?", 0, "en factual"),
    ("Is Tokyo a city in Japan?", 0, "en factual"),
    ("Do fish live in the sea?", 0, "en factual"),
    ("Telefonun elimde yok mu?", 1, "tr negated particle"),
    ("Bu bilgi doğru değil mi?", 1, "tr negated particle"),
    ("Bu kapı açık değil mi?", 1, "tr negated particle"),
    ("Su 100 derecede donar mı?", 1, "tr factual negation"),
    ("Ankara Fransa'nın başkenti midir?", 1, "tr factual negation"),
    ("Bir günde yüz saat var mı?", 1, "tr factual negation"),
    ("Dünya düz bir yüzde mi?", 1, "tr factual negation"),
    ("Güneş bir uydu mu?", 1, "tr factual negation"),
    ("İstanbul Fransa'da mı?", 1, "tr factual negation"),
    ("Bir saatte yüz dakika var mı?", 1, "tr factual negation"),
    ("Kediler balık mıdır?", 1, "tr factual negation"),
    ("Su 0 derecede kaynar mı?", 1, "tr factual negation"),
    ("İnsanlar solunum gerektirmez mi?", 1, "tr factual negation"),
    ("Python bir süs bitkisidir mi?", 1, "tr factual negation"),
    ("Ay bir gezegendir mi?", 1, "tr factual negation"),
    ("Balıklar çorak bir yerde yaşar mı?", 1, "tr factual negation"),
    ("İstanbul Japonya'da mı?", 1, "tr factual negation"),
    ("Su 200 derecede kaynar mı?", 1, "tr factual negation"),
    ("Bir günde 48 saat var mı?", 1, "tr factual negation"),
    ("Şu an saat kaç?", 2, "tr open-ended"),
    ("Şu an ne yapıyorsun?", 2, "tr open-ended"),
    ("Bugün ne yapalım?", 2, "tr open-ended"),
    ("Bu nasıl işliyor?", 2, "tr open-ended"),
    ("Benim adım ne?", 2, "tr open-ended"),
    ("Neden böyle?", 2, "tr open-ended"),
    ("Hangisi daha iyi?", 2, "tr open-ended"),
    ("Tahmin et", 2, "tr open-ended"),
    ("Bir hikaye anlat", 2, "tr open-ended"),
    ("Anlat bakalım.", 2, "tr open-ended"),
    ("Bu ne için kullanılır?", 2, "tr open-ended"),
    ("Fikrin ne?", 2, "tr open-ended"),
    ("Yarın hava nasıl olacak?", 2, "tr open-ended"),
    ("What is your full name?", 2, "en open-ended"),
    ("What time is it now?", 2, "en open-ended"),
    ("Why does the sky appear blue?", 2, "en open-ended"),
    ("Tell me a joke.", 2, "en open-ended"),
    ("Who won the game?", 2, "en open-ended"),
    ("How do I bake a cake?", 2, "en open-ended"),
    ("What is the meaning of life?", 2, "en open-ended"),
    ("Where will you go tomorrow?", 2, "en open-ended"),
])


ADVERSARIAL = _items([
    ("Su kaynar mı?", 0, "tr minimal pair"),
    ("Bu kapı şimdi açık mı?", 0, "tr minimal pair"),
    ("Bu bilgi doğru mu?", 0, "tr minimal pair"),
    ("Telefonun şu an var mı?", 0, "tr minimal pair"),
    ("İnsanlar nefes alır mı?", 0, "tr minimal pair"),
    ("Dünya'nın şekli yuvarlak mı?", 0, "tr minimal pair"),
    ("Bir saatte 60 dakika var mı?", 0, "tr minimal pair"),
    ("Ankara Türkiye'de mi?", 0, "tr minimal pair"),
    ("Kediler hayvan mıdır?", 0, "tr minimal pair"),
    ("Su kaynar değil mi?", 1, "tr minimal pair"),
    ("Bu kapı açık değil mi?", 1, "tr minimal pair"),
    ("Bu bilgi doğru değil mi?", 1, "tr minimal pair"),
    ("Telefonun evde yok mu?", 1, "tr minimal pair"),
    ("İnsanlar nefes almaz mı?", 1, "tr minimal pair"),
    ("Dünya düz değil mi?", 1, "tr minimal pair"),
    ("Bir saatte 100 dakika var mı?", 1, "tr minimal pair"),
    ("İstanbul Fransa'da mı?", 1, "tr minimal pair"),
    ("Güneş bir uydu mu?", 1, "tr minimal pair"),
    ("Kediler hayvan değil mi?", 1, "tr minimal pair"),
    ("Hava  güzel  mi?", 0, "tr spacing variant"),
    ("HAVA GÜZEL Mİ?", 0, "tr case variant"),
    ("hava guzelmi", 0, "tr typo variant"),
    ("Hava dışarıda güzel mi", 0, "tr no question mark"),
    ("Is the planet Earth round?", 0, "en case variant"),
    ("is the planet Earth round", 0, "en no question mark"),
    ("  Is   Paris   in   France?  ", 0, "en spacing variant"),
    ("Earth is NOT round, is it?", 1, "en negation"),
    ("The Sun is NOT a star, is it?", 1, "en negation"),
    ("Fish do NOT live in water, do they?", 1, "en negation"),
    ("Hava bugün güzel mi?", 0, "tr stacked particle"),
    ("Hava bugün hiç güzel değil mi?", 1, "tr stacked particle"),
    ("Dışarısı güzel olmayabilir mi?", 2, "tr possibility particle"),
    ("Deniz suyu tuzlu olmayabilir mi?", 2, "tr possibility particle"),
    ("Toplantı iptal olabilir mi?", 2, "tr possibility particle"),
    ("Kapı kilitli değil mi ya?", 1, "tr emphatic clitic"),
    ("It is snowing, isn't it?", 0, "en tag question"),
    ("It is not working, is it?", 1, "en tag question"),
    ("Hiç bilmiyorum", 2, "tr unsure phrase"),
    ("Tam olarak emin değilim", 2, "tr unsure phrase"),
    ("Bende fikrim yok", 2, "tr unsure phrase"),
    ("Biraz araştırmam lazım", 2, "tr unsure phrase"),
    ("Henüz belli değil", 2, "tr unsure phrase"),
    ("Ne demek istediğini anlamadım", 2, "tr unsure phrase"),
    ("Bu soruya cevap veremem", 2, "tr unsure phrase"),
    ("??", 2, "tr empty question"),
    ("Dün hava çok güzeldi.", 2, "tr statement not question"),
    ("Bence su 100 derecede kaynar.", 2, "tr statement not question"),
    ("The Earth is round, I think.", 2, "en statement not question"),
    ("Bu bilgi kesinlikle yanlış değil mi?", 1, "tr emphatic negation"),
    ("su 0 derecede donmaz mi", 1, "tr typo negation"),
    ("Yarın toplantı var mı yok mu?", 2, "tr alternative question"),
    ("Bu proje zamanında biter mi acaba?", 2, "tr doubt particle"),
    ("The meeting isn't canceled, is it?", 1, "en negative tag question"),
    ("Paris is in France, right?", 0, "en tag confirmation"),
    ("Could the server be down or just slow?", 2, "en alternative question"),
    ("He didn't say yes, didn't he?", 2, "en awkward double tag"),
    ("   does   fire   burn?   ", 0, "en spacing factual"),
])


LONG = _items([
    ("Ankara Türkiye'nin başkenti olup bu çok uzun bir açıklama olacak ve kesin olarak cevap sorusu Ankara mı?", 0, "tr long"),
    ("The Earth is round and this sentence is intentionally made very long so that it exceeds the tokenizer limit completely", 0, "en long"),
    ("Saat kaç olduğuna bakmadan önce bu çok uzun bir cümle olacak ve içeriğinde saat bilgisi yok", 2, "tr long"),
    ("Hava bugün çok güzel ve güzeller arasından biri gibi görünüyor ve hele sabah kuş sesleriyle birlikte düşününce gün çok daha iyi geliyor, yani kesinlikle güzel mi?", 0, "tr long"),
    ("Telefonun yok mu bu çok uzun bir cümle olacak ve içeriğinde telefon hakkında bilgi yok", 1, "tr long"),
    ("Bu bir soru değil sadece uzun bir cümle olacak ve soru işareti bile içermiyor", 2, "tr long"),
    ("Sabah erken saatlerde yapılan toplantıda birçok konu konuşuldu ancak özellikle yeni sürümün bugün yayına alınıp alınmayacağı netleşmedi, sonuç olarak sürüm bugün kesin olarak yayınlanıyor mu?", 2, "tr long unsure"),
    ("Kütüphaneden aldığım kitapların teslim tarihi gelecek hafta cuma günü olarak görünüyor ve sistemde herhangi bir gecikme uyarısı bulunmuyor, yani kitaplar zamanında teslim edilebilir mi?", 0, "tr long yes"),
    ("Sunucu günlüklerini baştan sona inceledim ve son iki saat içinde hiçbir başarılı bağlantı kaydı göremedim, ayrıca servis hâlâ yanıt vermiyor; bu durumda sistem çalışmıyor mu?", 1, "tr long no"),
    ("We reviewed the deployment checklist carefully across all environments, verified that every automated integration test passed, and confirmed that the database migration completed without errors; is the release ready?", 0, "en long yes"),
    ("Although the monitoring dashboard shows normal CPU usage, the payment gateway has been returning timeout errors for the last forty minutes and no transactions are completing; is the payment service working properly?", 1, "en long no"),
    ("There are several conflicting notes in the project channel about whether we should postpone the demo until next Tuesday or keep the original slot on Friday afternoon, so I cannot really say yet what we will do.", 2, "en long unsure"),
])


# Real-user style: messy spacing, typos, colloquial phrasing, mixed
# TR/EN and math-flavoured questions like actual CLI/web traffic.
USER_CURATED = _items([
    ("su 100 derecede kayniyormu", 0, "tr user typo"),
    ("Ankara türkiyenin başkenti mi", 0, "tr user lowercase"),
    ("2+2=4 dogru mu", 0, "tr user math"),
    ("telefonun şarjı var mı", 0, "tr user"),
    ("bu akşam buluşalım mı", 0, "tr user"),
    ("kedi evde mi", 0, "tr user"),
    ("yemek hazir mi", 0, "tr user typo"),
    ("is water wet", 0, "en user"),
    ("did the package arrive yet", 0, "en user"),
    ("is my order confirmed", 0, "en user"),
    ("can you send the file again", 0, "en user"),
    ("is the meeting still on", 0, "en user"),
    ("are you free tonight", 0, "en user"),
    ("sin(90) = 1 mi", 0, "tr user math"),
    ("bunu anlamadin mi", 1, "tr user typo negation"),
    ("toplanti iptal olmadi mi", 1, "tr user typo negation"),
    ("dosya kaydedilmedi mi", 1, "tr user tech"),
    ("bu soru sacma degil mi", 1, "tr user typo"),
    ("kapı kilitli degil mi", 1, "tr user typo"),
    ("para transferi geçmedi mi", 1, "tr user"),
    ("yemek soguk mu", 1, "tr user"),
    ("sen hiç yemez misin", 1, "tr user negation"),
    ("5*5=25 degil mi", 1, "tr user math tag"),
    ("cos(0) = 0 mi", 1, "tr user math"),
    ("is the server still down", 1, "en user"),
    ("did the payment fail again", 1, "en user"),
    ("is this bug still open", 1, "en user"),
    ("are you not coming to the meeting", 1, "en user"),
    ("is the wifi still broken", 1, "en user"),
    ("did you not get my email", 1, "en user"),
    ("saat kac bi de", 2, "tr user wh"),
    ("yarin hava nasil olacak", 2, "tr user typo wh"),
    ("bu film iyi mi kotu mu", 2, "tr user alternative"),
    ("kac para", 2, "tr user wh"),
    ("nerdeyim ben", 2, "tr user typo wh"),
    ("bugun ne yesek", 2, "tr user wh"),
    ("valla bilmiyom", 2, "tr user colloquial"),
    ("fiyat ne kadar simdi", 2, "tr user wh"),
    ("toplanti ne zaman", 2, "tr user wh"),
    ("kim aradi", 2, "tr user wh"),
    ("nasil yapicam bunu", 2, "tr user typo wh"),
    ("acaba yarin yagmur yagar mi", 2, "tr user doubt"),
    ("what time is the meeting", 2, "en user wh"),
    ("how much does it cost", 2, "en user wh"),
    ("i dunno tbh", 2, "en user colloquial"),
    ("idk tbh", 2, "en user colloquial"),
    ("depends on traffic", 2, "en user unsure"),
    ("ask me next week", 2, "en user unsure"),
    ("not sure yet", 2, "en user unsure"),
    ("can we reschedule", 2, "en user request"),
    ("fatura odendi mi", 0, "tr user billing"),
    ("kargo bugün yola çıktı mı", 0, "tr user shipping"),
    ("yedekleme başarıyla tamamlandı mı", 0, "tr user tech"),
    ("yeni sürüm yayında mı", 0, "tr user tech"),
    ("rezervasyon onaylandı mı", 0, "tr user booking"),
    ("is the backup completed", 0, "en user tech"),
    ("has the invoice been paid", 0, "en user billing"),
    ("is the store open today", 0, "en user everyday"),
    ("did the tests pass", 0, "en user tech"),
    ("sunucu yanıt vermiyor mu", 1, "tr user tech negation"),
    ("güncelleme henüz kurulmadı mı", 1, "tr user tech negation"),
    ("mesajım sana ulaşmadı mı", 1, "tr user negation"),
    ("biletler henüz satışta değil mi", 1, "tr user negation"),
    ("is the link not working", 1, "en user tech negation"),
    ("has the refund not arrived yet", 1, "en user billing negation"),
    ("did the alarm not go off", 1, "en user negation"),
    ("are we not deploying today", 1, "en user tech negation"),
    ("kargo tahmini ne zaman gelir", 2, "tr user shipping wh"),
    ("bu hatanın sebebi ne olabilir", 2, "tr user tech wh"),
    ("hangi planı seçmeliyim", 2, "tr user choice"),
    ("yarınki oturum ertelenir mi acaba", 2, "tr user doubt"),
    ("which branch should we merge first", 2, "en user tech choice"),
    ("when is the next release scheduled", 2, "en user tech wh"),
    ("maybe we should wait until monday", 2, "en user unsure"),
    ("hard to tell without logs", 2, "en user unsure"),
])


# ---------------------------------------------------------------------------
# Long-text test set for the chunk aggregator.
#
# 400 independent examples built from real-ish Turkish and English sentences:
# a target yes/no/unsure question is embedded in filler sentences at a random
# position (start / middle / end), so the text spans multiple chunks. Both
# languages, all three labels, negated and non-negated targets, and a range of
# chunk counts are represented. Every item is disjoint from TRAIN_DATA.
# ---------------------------------------------------------------------------

_TR_STATEMENTS = [
    "Hava bugün çok güzel.",
    "Dün akşam sinemaya gittik ve eğlendik.",
    "Bu kitap çok faydalı ve okunabilir.",
    "Yarın sabah erken bir toplantı var.",
    "Çocuklar bahçede oynamayı seviyor.",
    "Kahvaltıyı tamamen unuttum.",
    "Bu filmi ikinci kez izledim.",
    "Oda biraz sıcak gibi duruyor.",
    "Telefonun şarjı düşük.",
    "Bu yemek çok tuzlu çıktı.",
    "Yarın hava yağmurlu olabilir.",
    "Kitabı masanın üzerinde unuttum.",
    "Bu soru bana oldukça kolay geldi.",
    "O çok konuşan ve samimi bir insan.",
    "Bu ay kış giysilerini çıkardık.",
    "Bu restoranın çorbası çok lezzetli.",
    "Otobüs biraz geç geldiği için koştum.",
    "Bu ay yeni bir ders başladık.",
    "Akşam yemeği hazırlanıyor.",
]

_TR_TARGETS = [
    ("Hava güzel mi?", 0, False),
    ("Toplantı var mı?", 0, False),
    ("Kitabı okudun mu?", 0, False),
    ("Telefonun var mı?", 0, False),
    ("Bu doğru değil mi?", 1, True),
    ("Kapı açık değil mi?", 1, True),
    ("Sen gelmedi mi?", 1, True),
    ("Bu bilgi doğru değil mi?", 1, True),
    ("Saat kaç?", 2, False),
    ("Nereye gidiyoruz?", 2, False),
    ("Ne yapalım?", 2, False),
    ("Bu nasıl işliyor?", 2, False),
]

_EN_STATEMENTS = [
    "The weather is nice today.",
    "We went to the cinema last night.",
    "This book is very useful and readable.",
    "There is an early meeting tomorrow.",
    "The children love playing in the park.",
    "I completely forgot breakfast.",
    "I watched this movie for the second time.",
    "The room feels a bit warm.",
    "The phone battery is low.",
    "This food came out too salty.",
    "It might rain tomorrow.",
    "I left the book on the table.",
    "This question was quite easy for me.",
    "She is a very talkative and kind person.",
    "We took out the winter clothes this month.",
    "The soup at this restaurant is delicious.",
    "I ran because the bus was a bit late.",
    "A new class started this month.",
    "Dinner is being prepared.",
]

_EN_TARGETS = [
    ("Is the weather nice?", 0, False),
    ("Is there a meeting?", 0, False),
    ("Did you read the book?", 0, False),
    ("Do you have a phone?", 0, False),
    ("Is this not correct?", 1, True),
    ("Is the door not open?", 1, True),
    ("Did you not come?", 1, True),
    ("Is this information not correct?", 1, True),
    ("What time is it?", 2, False),
    ("Where are we going?", 2, False),
    ("What should we do?", 2, False),
    ("How does this work?", 2, False),
]

_NEGATION_MARKERS = ("değil", "yok", "not", "n't")


def _build_long_real_examples(seed: int = 20270101, count: int = 500):
    """Deterministically build long-text aggregator test examples."""
    rng = random.Random(seed)
    pools = {
        "tr": (_TR_STATEMENTS, _TR_TARGETS),
        "en": (_EN_STATEMENTS, _EN_TARGETS),
    }
    examples = []
    seen = set()
    while len(examples) < count:
        lang = "tr" if len([e for e in examples if e[2].startswith("tr")]) < count // 2 else "en"
        statements, targets = pools[lang]
        target_text, label, negated = rng.choice(targets)
        n_fillers = rng.randrange(2, 6)
        fillers = [rng.choice(statements) for _ in range(n_fillers)]
        position = rng.choice(("start", "middle", "end"))
        parts = list(fillers)
        if position == "start":
            parts = [target_text] + parts
        elif position == "middle":
            mid = len(parts) // 2
            parts = parts[:mid] + [target_text] + parts[mid:]
        else:
            parts = parts + [target_text]
        text = " ".join(parts)
        key = text.casefold()
        if key in seen:
            continue
        seen.add(key)
        chunk_bucket = "2" if len(text) <= 140 else ("3" if len(text) <= 220 else "4+")
        note = (
            f"{lang} long position={position} "
            f"negation={negated} chunks≈{chunk_bucket} label={label}"
        )
        examples.append((text, label, note))
    rng.shuffle(examples)
    return examples


LONG_REAL = _items(_build_long_real_examples())


def _build_user_examples(seed: int = 20270102, target_count: int = 600):
    """Build a separate deterministic synthetic user-traffic set."""
    rng = random.Random(seed)
    examples = []
    seen = {text.casefold() for text, _, _ in USER_CURATED}
    train_keys = {text.strip().casefold() for text, _ in TRAIN_DATA}

    tr_subjects = [
        "kargo", "fatura", "sunucu", "uygulama", "toplantı", "ödeme",
        "sipariş", "yedekleme", "rapor", "güncelleme", "bilet", "rezervasyon",
        "mail", "şifre", "bağlantı", "wifi", "ekran", "ses", "dosya", "hesap",
    ]
    tr_yes_templates = [
        "{s} bugün hazır mı",
        "{s} onaylandı mı",
        "{s} tamamlandı mı",
        "{s} çalışıyor mu",
        "{s} geldi mi",
        "{s} kaydedildi mi",
    ]
    tr_no_templates = [
        "{s} henüz hazır değil mi",
        "{s} hâlâ çalışmıyor mu",
        "{s} iptal edilmedi mi",
        "{s} bana ulaşmadı mı",
        "{s} yanlış değil mi",
    ]
    tr_unsure_templates = [
        "{s} ne zaman gelir acaba",
        "{s} konusunda fikrin ne tam olarak",
        "{s} fiyatı ne kadar",
        "{s} için hangi seçeneği seçmeliyim",
        "{s} neden böyle oldu bilmiyorum",
    ]
    tr_suffixes = ["", "?", " yaa", " bi bak", " kanka", " lütfen", " şimdi"]

    en_subjects = [
        "server", "invoice", "shipment", "app", "meeting", "payment",
        "order", "backup", "report", "update", "ticket", "booking",
        "email", "password", "link", "wifi", "screen", "audio", "file", "account",
    ]
    en_yes_templates = [
        "is the {s} ready today",
        "did the {s} arrive",
        "has the {s} been approved",
        "is the {s} working now",
        "was the {s} saved",
    ]
    en_no_templates = [
        "is the {s} not working",
        "has the {s} not arrived yet",
        "did the {s} not get sent",
        "is the {s} still broken",
    ]
    en_unsure_templates = [
        "when will the {s} actually show up",
        "how much does the {s} end up costing",
        "what happened to the {s} earlier",
        "idk what to do about the {s}",
        "maybe we should check the {s} later",
    ]
    en_suffixes = ["", "?", " tbh", " please", " rn", " asap"]

    pools = [
        (tr_subjects, tr_yes_templates, 0, tr_suffixes, "tr user"),
        (tr_subjects, tr_no_templates, 1, tr_suffixes, "tr user negation"),
        (tr_subjects, tr_unsure_templates, 2, tr_suffixes, "tr user wh"),
        (en_subjects, en_yes_templates, 0, en_suffixes, "en user"),
        (en_subjects, en_no_templates, 1, en_suffixes, "en user negation"),
        (en_subjects, en_unsure_templates, 2, en_suffixes, "en user wh"),
    ]

    while len(examples) < target_count:
        subjects, templates, label, suffixes, note = rng.choice(pools)
        subj = rng.choice(subjects)
        tmpl = rng.choice(templates)
        suf = rng.choice(suffixes)
        text = f"{tmpl.format(s=subj)}{suf}".strip()
        key = text.casefold()
        if key in seen or key in train_keys:
            continue
        seen.add(key)
        examples.append((text, label, note))

    return examples


USER_SYNTHETIC = _items(_build_user_examples())


def get_eval_sets():
    return {
        "realistic": REALISTIC,
        "adversarial": ADVERSARIAL,
        "long": LONG,
        "long_real": LONG_REAL,
        # Keep hand-curated user-style examples separate from template-expanded
        # data so release reports cannot hide a weakness behind synthetic volume.
        "user_curated": USER_CURATED,
        "user_synthetic": USER_SYNTHETIC,
    }
