"""Word and text analysis: counts, letters, frequency, reverse, palindrome."""

import re
from typing import Optional

from .parser import (
    _text_result, _bool_result, _analysis_target,
)

_CHAR_MAP = str.maketrans({
    "ç": "c", "ğ": "g", "ı": "i", "ö": "o", "ş": "s", "ü": "u",
})
_WORD_COUNT_RE = re.compile(
    r"^(?P<word>.+?)\s+(?:kelimesinde|kelimesinin|kelimesindeki)\s*"
    r"(?P<operation>kaç(?:\s+adet)?\s+(?:sesli\s+|ünsüz\s+)?harf|"
    r"kaçıncı\s+harf|harf\s+sayısı|harf\s+say|sesli\s+harf\s+say|"
    r"ünsüz\s+harf\s+say).*$",
    re.IGNORECASE,
)
_POSITION_RE = re.compile(
    r"^(?P<word>.+?)\s+(?P<index>\d+)\s*\.?\s*harf(?:i|ı|u|ü)?\s*$",
    re.IGNORECASE,
)


def _word_letters(text: str, ascii_only: bool = True) -> str:
    letters = "".join(char for char in text if char.isalpha())
    if ascii_only:
        letters = letters.translate(_CHAR_MAP)
    return letters


def _is_palindrome(letters: str) -> bool:
    folded = letters.casefold()
    return len(folded) > 1 and folded == folded[::-1]


def _solve_word_question(normalized: str, english: bool, raw: str = "") -> Optional[dict]:
    is_english = english or bool(re.search(r"\b(letter|letters|word)\b", normalized))
    if is_english:
        match = re.match(r"^(?P<word>.+?)\s+(?P<index>\d+)(?:st|nd|rd|th)\s+letter$", normalized)
        if match:
            word = match.group("word").strip(" \t'\"“”‘’. ,?!")
            letters = [char for char in word if char.isalpha()]
            index = int(match.group("index"))
            if 1 <= index <= len(letters):
                return _text_result(normalized, letters[index - 1], f"letter {index}", english,
                                    {"word": word, "letter_count": len(letters),
                                     "requested_index": index,
                                     "counted_letters": letters})
            return _text_result(normalized, "Not found", "Position is outside the word",
                                english, {"word": word, "letter_count": len(letters),
                                          "requested_index": index,
                                          "counted_letters": letters})
    if is_english or normalized.lower().startswith("how many "):
        match = re.match(
            r"^(?P<word>.+?)\s+(?:how\s+many\s+letters|letter\s+count).*$",
            normalized,
        )
        if match:
            word = match.group("word").strip(" \t'\"“”‘’. ,?!")
            count = sum(char.isalpha() for char in word)
            return _text_result(normalized, str(count), f"{count} letters", english,
                                {"word": word, "letter_count": count})
        match = re.match(
            r"^how\s+many\s+(?:letters|vowels|consonants)\s+are\s+in\s+(.+?)\s*\??$",
            normalized,
        )
        if match:
            word = match.group(1).strip(" \t'\"“”‘’. ,?!")
            letters = [char for char in word if char.isalpha()]
            kind = re.search(r"how\s+many\s+(\w+)", normalized).group(1)
            vowels = set("aeiou")
            if kind == "vowels":
                count = sum(char.lower() in vowels for char in letters)
            elif kind == "consonants":
                count = sum(char.isalpha() and char.lower() not in vowels
                            for char in letters)
            else:
                count = len(letters)
            return _text_result(normalized, str(count), f"{count} {kind}", english,
                                {"word": word, "letter_count": len(letters),
                                 "count": count, "kind": kind})
        match = re.match(r"^(?P<word>.+?)\s+(?P<index>\d+)(?:st|nd|rd|th)\s+letter$", normalized)
        if match:
            word = match.group("word").strip(" \t'\"“”‘’. ,?!")
            letters = [char for char in word if char.isalpha()]
            index = int(match.group("index"))
            if 1 <= index <= len(letters):
                return _text_result(normalized, letters[index - 1],
                                    f"letter {index}", english,
                                    {"word": word, "letter_count": len(letters),
                                     "requested_index": index,
                                     "counted_letters": letters})
            return _text_result(normalized, "Not found",
                                "Position is outside the word", english,
                                {"word": word, "letter_count": len(letters),
                                 "requested_index": index})
        match = re.match(
            r"^(?P<index>\d+)(?:st|nd|rd|th)\s+letter\s+of\s+the\s+word\s+(?P<word>.+)$",
            normalized,
        )
        if match:
            word = match.group("word").strip(" \t'\"“”‘’. ,?!")
            letters = [char for char in word if char.isalpha()]
            index = int(match.group("index"))
            if 1 <= index <= len(letters):
                return _text_result(normalized, letters[index - 1],
                                    f"letter {index}", english,
                                    {"word": word, "letter_count": len(letters),
                                     "requested_index": index})
            return _text_result(normalized, "Not found",
                                "Position is outside the word", english,
                                {"word": word, "letter_count": len(letters),
                                 "requested_index": index})
    match = _WORD_COUNT_RE.match(normalized)
    if match:
        word = match.group("word").strip(" \t'\"“”‘’. ,?!")
        ascii_text = word.translate(_CHAR_MAP)
        letters = [char for char in ascii_text if char.isalpha()]
        operation = match.group("operation")
        vowels = set("aeiou")
        if "sesli" in operation or "vowel" in operation:
            count = sum(char.lower() in vowels for char in letters)
            kind = "sesli harf" if not english else "vowel"
        elif "ünsüz" in operation or "consonant" in operation:
            count = sum(char.isalpha() and char.lower() not in vowels
                        for char in letters)
            kind = "ünsüz harf" if not english else "consonant"
        else:
            count = len(letters)
            kind = "harf" if not english else "letters"
        return _text_result(
            normalized, str(count),
            f"{len(letters)} {kind}" if count == len(letters) else f"{count} {kind}",
            english, {"word": word, "letter_count": len(letters),
                      "counted_letters": letters, "count": count, "kind": kind},
        )

    match = _POSITION_RE.match(normalized)
    if match:
        raw_match = _POSITION_RE.match(raw) if raw else None
        source_word = (raw_match.group("word") if raw_match else match.group("word"))
        word = source_word.strip(" \t'\"“”‘’. ,?!")
        letters = [char for char in word if char.isalpha()]
        index = int(match.group("index"))
        if 1 <= index <= len(letters):
            return _text_result(
                normalized, letters[index - 1],
                f"{index}. harf" if not english else f"letter {index}",
                english, {"word": word, "letter_count": len(letters),
                          "requested_index": index, "counted_letters": letters},
            )
        return _text_result(
            normalized, "Bulunamadı" if not english else "Not found",
            "Harf sırası kelime uzunluğunun dışında" if not english
            else "Position is outside the word",
            english, {"word": word, "letter_count": len(letters), "requested_index": index},
        )
    return None


def _solve_text_analysis(normalized: str, english: bool,
                         raw: str = "") -> Optional[dict]:
    """Word-count, first/last letter, letter frequency, reverse, palindrome."""
    target = _analysis_target(normalized, raw)

    # ---- how many words -------------------------------------------------
    if re.search(r"\bkaç\s+kelime\b", normalized) or re.search(
            r"how\s+many\s+words\b", normalized):
        if target:
            source = target
        else:
            match = re.search(
                r"(?:içinde|içerisinde|metninde|cümlesinde|in|of)\s+(.+?)\s*$",
                normalized)
            source = match.group(1) if match else ""
        source = source.strip(" ?.!\"'“”‘’")
        # Self-referential questions ("how many words are in this sentence?")
        # must count the whole question, not just the words after "in/of".
        # Single-word targets like "this" are ambiguous (the word itself vs
        # the sentence), so only multi-word phrases trigger whole-sentence
        # counting.
        if not target and source.lower() in (
                "this sentence", "this cümle", "bu cümle", "bu sentence",
                "this text", "this metin", "bu metin"):
            source = normalized
        if source:
            count = len(source.split())
            return _text_result(
                normalized, str(count), f"{count} kelime" if not english
                else f"{count} words", english,
                {"text": source, "word_count": count, "kind": "word_count"})

    # ---- first / last letter -------------------------------------------
    pos_match = re.search(r"\b(ilk|son|first|last)\s+harf", normalized)
    en_pos = re.search(r"\b(first|last)\s+letter\b", normalized)
    position = None
    if pos_match:
        position = "first" if pos_match.group(1) in ("ilk", "first") else "last"
    elif en_pos:
        position = "first" if en_pos.group(1) == "first" else "last"
    if position:
        letters = _word_letters(target or "", ascii_only=False)
        if letters:
            letter = letters[0] if position == "first" else letters[-1]
            return _text_result(
                normalized, letter,
                f"{position} letter" if english else f"{position} harf",
                english, {"word": target or "", "letter": letter,
                          "position": position})
        return None

    # ---- specific letter frequency --------------------------------------
    freq_match = re.search(
        r"(?:kelimesinde|kelimesi|kelimesindeki|içinde|in)\s*"
        r"['\"‘’]?\s*([a-zA-ZçğıöşüÇĞİÖŞÜ])\s*['\"’]?\s*"
        r"harf[ıi]?\s+(?:kaç\s+(?:kez|defa|tane)|kaç)\b", normalized)
    en_freq = re.search(
        r"how\s+many\s+(?:times\s+)?(?:does\s+)?['\"]?([a-z])['\"]?\s+"
        r"(?:appear|occur|show up)\s+in\b", normalized)
    freq = freq_match or en_freq
    if freq:
        letter = freq.group(1).lower()
        letters = _word_letters(target or "", ascii_only=False)
        haystack = letters.casefold()
        needle = letter.translate(_CHAR_MAP).casefold()
        count = sum(1 for ch in haystack
                    if ch.translate(_CHAR_MAP).casefold() == needle)
        return _text_result(
            normalized, str(count),
            f"'{letter}' {count} kez" if not english
            else f"'{letter}' {count} times", english,
            {"word": target or "", "letter": letter, "count": count,
             "kind": "letter_frequency"})

    # ---- contains letter -> yes/no --------------------------------------
    contains = re.search(
        r"(?:(?P<word>\w+)\s+)?(?:kelimesinde|kelimesi|kelimesindeki)\s*"
        r"['\"‘’]?\s*([a-zA-ZçğıöşüÇĞİÖŞÜ])\s*['\"’]?\s*harf[ıi]?\s+"
        r"(?:var|yok)\s*m[ıiuü]\b", normalized)
    en_contains = re.search(
        r"\bdoes\b\s+(?P<eword>\w+)\s+\bcontain\b.+?['\"]?([a-z])['\"]?",
        normalized)
    if contains or en_contains:
        if en_contains:
            letter = en_contains.group(2).lower()
            if not target:
                target = en_contains.group("eword")
        else:
            letter = contains.group(2).lower()
            if not target:
                target = contains.group("word")
        letters = _word_letters(target or "", ascii_only=False)
        haystack = letters.casefold()
        needle = letter.translate(_CHAR_MAP).casefold()
        found = any(ch.translate(_CHAR_MAP).casefold() == needle
                    for ch in haystack)
        # "harf yok mu" flips the expected polarity.
        if contains and re.search(r"yok\s*m[ıiuü]", contains.group(0)):
            found = not found
        return _bool_result(
            found, f"'{letter}' içeriyor mu" if not english
            else f"contains '{letter}'", english,
            {"word": target or "", "letter": letter, "found": found})

    # ---- reverse --------------------------------------------------------
    if re.search(r"ters(?:i|ine| çevir| çevirir|i çevir)", normalized) or \
            re.search(r"\b(?:reverse|backwards?)\b", normalized):
        letters = _word_letters(target or "", ascii_only=False)
        if letters:
            reversed_text = letters[::-1]
            return _text_result(
                normalized, reversed_text,
                "tersi" if not english else "reversed", english,
                {"word": target or "", "reversed": reversed_text,
                 "kind": "reverse"})

    # ---- palindrome -----------------------------------------------------
    if re.search(r"palindrom\s+m[ıiuü]\b", normalized) or re.search(
            r"\bpalindrome\b", normalized):
        letters = _word_letters(target or "", ascii_only=False)
        if letters:
            ok = _is_palindrome(letters)
            return _bool_result(
                ok, f"palindrom: {letters}" if not english
                else f"palindrome: {letters}", english,
                {"word": target or "", "letters": letters})

    # ---- uppercase letter count (needs raw, normalization lowercases) ---
    if re.search(r"büyük\s+harf", normalized) and raw:
        count = sum(1 for ch in raw if ch.isalpha() and ch.isupper())
        return _text_result(
            normalized, str(count),
            f"{count} büyük harf" if not english
            else f"{count} uppercase letters", english,
            {"text": raw, "count": count, "kind": "uppercase_count"})

    return None
