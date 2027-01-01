"""Shared varied response templates for CLI and web UI."""

import re

RESPONSE_TEMPLATES = {
    0: {  # evet / yes
        "tr": ["Evet", "Olur", "Tamam", "Doğru", "Kesinlikle", "Tabii ki",
               "Elbette", "Peki", "Tamamdır", "Evet, doğru", "Olabilir"],
        "en": ["Yes", "Sure", "Okay", "Absolutely", "Certainly", "Of course",
               "Definitely", "I agree", "I accept", "Yeah", "Yeah, okay"],
    },
    1: {  # hayır / no
        "tr": ["Hayır", "Yok", "Değil", "Olmaz", "Kesinlikle hayır",
               "Tabii ki değil", "Hayır, yok", "Değil mi?", "Hayır değil",
               "Hayır, teşekkürler"],
        "en": ["No", "Nope", "Not really", "I disagree",
               "I don't think so", "Absolutely not", "Of course not", "No way",
               "Not at all", "No, thank you"],
    },
    2: {  # bilmiyorum / unsure
        "tr": ["Bilmiyorum", "Emin değilim", "Şüpheleniyorum", "Belki",
               "Belki de", "Kesin bilmiyorum", "Fikrim yok", "Bilmiyorum, belki",
               "Eminsem de değilim", "Şüpheliyim", "Biraz emin değilim"],
        "en": ["I don't know", "Not sure", "Maybe", "Perhaps", "I'm not sure",
               "I have no idea", "Unsure", "Could be", "I don't know, maybe",
               "Not really sure", "I am unsure", "I have no clue"],
    },
}

# Track last used index per (label, language) to cycle through varied responses
_last_response_idx = {(0, "tr"): -1, (0, "en"): -1,
                      (1, "tr"): -1, (1, "en"): -1,
                      (2, "tr"): -1, (2, "en"): -1}


def is_turkish(text: str) -> bool:
    """Detect Turkish, including ASCII-only keyboard spellings.

    Turkish users often omit diacritics (``nasıl`` -> ``nasil``).  A small
    stop-word/suffix vocabulary is safer here than treating every ASCII word
    as Turkish, which would misclassify English responses.
    """
    tr_chars = set("çğıöşüÇĞİÖŞÜ")
    if any(ch in tr_chars for ch in text):
        return True
    value = (text or "").casefold()
    ascii_words = {
        "mi", "mı", "mu", "mü", "nasil", "neden", "ne", "nerede",
        "hangi", "hangisi", "kac", "kim", "var", "yok", "degil",
        "evet", "hayir", "bilmiyorum", "emin", "acaba", "bugun",
        "yarin", "simdi", "saat", "turkiye", "ankara", "istanbul",
    }
    words = set(re.findall(r"[a-zçğıöşü]+", value))
    return bool(words & ascii_words)


def get_varied_response(label_idx: int, text: str = "") -> str:
    """Return a varied human-like response for the predicted label."""
    lang = "tr" if is_turkish(text) else "en"
    options = RESPONSE_TEMPLATES[label_idx][lang]
    key = (label_idx, lang)
    idx = _last_response_idx[key]
    idx = (idx + 1) % len(options)
    _last_response_idx[key] = idx
    return options[idx]
