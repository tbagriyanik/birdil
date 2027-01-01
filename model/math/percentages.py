"""Percent and interest calculations."""

import math
import re
from typing import Optional

from .parser import (_NUM_PATTERN, _NUM_TOKEN_RE, _parse_number, _text_result,
                     _decimal, _claim_result)


def _solve_percent(normalized: str, english: bool) -> Optional[dict]:
    if re.search(r"faiz|interest", normalized):
        return None
    num = _NUM_PATTERN
    base = pct = value = None
    percent_value = False
    reason_override = None
    detail = {}

    match = re.match(rf"what\s+is\s+({num})\s*(?:%|percent)\s+of\s+({num})", normalized)
    if match:
        pct_n, base_n = (_parse_number(match.group(1)), _parse_number(match.group(2)))
        base, pct, value = base_n, pct_n, base_n * pct_n / 100
        reason_override = f"{pct_n:g}% of {base_n:g} = {value:g}"
    if value is None:
        match = re.match(rf"({num})\s*(?:%|percent)\s+of\s+({num})\b", normalized)
        if match:
            pct_n, base_n = (_parse_number(match.group(1)), _parse_number(match.group(2)))
            base, pct, value = base_n, pct_n, base_n * pct_n / 100
            reason_override = f"{pct_n:g}% of {base_n:g} = {value:g}"
    if value is None:
        match = re.match(rf"what\s+percent\s+of\s+({num})\s+is\s+({num})", normalized) or \
            re.match(rf"({num})\s+is\s+what\s+percent\s+of\s+({num})", normalized)
        if match:
            groups = match.groups()
            part, whole = (_parse_number(groups[1]), _parse_number(groups[0])) \
                if "what percent of" in normalized else (_parse_number(groups[0]), _parse_number(groups[1]))
            if whole:
                base, value = whole, part / whole * 100
                percent_value = True
    if value is None:
        match = re.match(
            rf"(?:increase|decrease)\s+({num})\s+by\s+({num})\s*(?:%|percent)", normalized)
        if match:
            base, pct = _parse_number(match.group(1)), _parse_number(match.group(2))
            factor = 1 + pct / 100 if normalized.startswith("increase") else 1 - pct / 100
            value = base * factor
    if value is None:
        match = re.match(
            rf"^({num})\s*['’]?\s*(?:nin|nın|nun|nün|in|ın|un|ün|den|dan|ten|tan)?\s*"
            rf"(?:yüzde|%)\s*({num})\s*['’]?\s*(?:si|sı|i|ı|u|ü)?\s*(?P<tail>.*)$",
            normalized,
        )
        if match:
            base, pct = _parse_number(match.group(1)), _parse_number(match.group(2))
            tail = match.group("tail")
            if re.search(r"artır|artir|yükselt|zam|fazla", tail):
                value = base * (1 + pct / 100)
            elif re.search(r"azalt|eksilt|düşür|indirim|eksi", tail):
                value = base * (1 - pct / 100)
            else:
                value = base * pct / 100
    if value is None:
        match = re.match(
            rf"^(?:%|yüzde)\s*({num})\s*['’]?\s*(?:si|sı|i|ı|u|ü)?\s*({num})\s*"
            rf"(?:olan|edecek|eder|olur|karşılık\s+gelen)?\s*(?:sayı|tutar|değer)?.*$",
            normalized,
        )
        if match:
            pct, found = _parse_number(match.group(1)), _parse_number(match.group(2))
            if pct:
                base, value = found * 100 / pct, found * 100 / pct
                reason_override = f"%{_decimal(pct)} karşılığı {_decimal(found)} → sayı = {_decimal(value)}"
    if value is None:
        match = re.match(
            rf"^({num})\s*,?\s*({num})\s*['’]?\s*"
            rf"(?:nin|nın|nun|nün|in|ın|un|ün)?\s*yüzde\s*kaçı?.*$",
            normalized,
        )
        if match:
            part, whole = _parse_number(match.group(1)), _parse_number(match.group(2))
            if whole:
                base, value = whole, part / whole * 100
                percent_value = True
    if value is None:
        return None
    detail = {"base": base, "percent": pct, "value": value}
    if percent_value:
        answer = f"{_decimal(value)}%"
        reason = f"{_decimal(value)}%"
    else:
        answer = _decimal(value)
        reason = reason_override or (
            f"%{_decimal(pct)} of {_decimal(base)} = {_decimal(value)}" if english
            else f"{_decimal(base)}'nin %{_decimal(pct)}'si = {_decimal(value)}"
        )
    claim = _claim_result(normalized, value, english)
    if claim is not None:
        return claim
    return _text_result(normalized, answer, reason, english, detail)


def _solve_interest(normalized: str, english: bool) -> Optional[dict]:
    if not re.search(r"faiz|interest", normalized):
        return None
    num = _NUM_PATTERN
    rate_match = re.search(rf"(?:yüzde|percent|%)\s*['’]?\s*({num})", normalized)
    if rate_match is None:
        rate_match = re.search(rf"({num})\s*(?:yüzde|percent|%)", normalized)
    if rate_match is None:
        return None
    rate = _parse_number(rate_match.group(1))

    year_match = re.search(rf"({num})\s*(?:yıllık|yıl|sene|yıllar|years?|yrs?)\b", normalized)
    if year_match is None:
        month_match = re.search(rf"({num})\s*ay\b", normalized)
        if month_match is None:
            return None
        years = _parse_number(month_match.group(1)) / 12
    else:
        years = _parse_number(year_match.group(1))

    principal = None
    currency = re.search(
        rf"({num})\s*(?:tl|₺|lira|dolar|euro|usd|eur|para|anapara|principal)\b", normalized)
    if currency:
        principal = _parse_number(currency.group(1))
    else:
        skip_spans = {rate_match.span(1)}
        if year_match:
            skip_spans.add(year_match.span(1))
        for number in _NUM_TOKEN_RE.finditer(normalized):
            if any(number.start() >= s and number.end() <= e for s, e in skip_spans):
                continue
            principal = _parse_number(number.group(0))
            break
    if principal is None:
        return None

    compound = bool(re.search(r"bileşik|bilesik|compound", normalized))
    if compound:
        total = principal * (1 + rate / 100) ** years
    else:
        total = principal * (1 + rate / 100 * years)
    interest = total - principal
    wants_total = bool(re.search(
        r"toplam|total|birikim|final|son\s+tutar|kaç\s+para|ne\s+kadar\s+para", normalized))
    value = total if wants_total else interest
    label = "toplam" if wants_total else "faiz"
    claim = _claim_result(normalized, value, english)
    if claim is not None:
        return claim
    return _text_result(
        normalized, _decimal(value),
        f"P={_decimal(principal)}, r=%{_decimal(rate)}, t={_decimal(years)} yıl → "
        f"{'bileşik' if compound else 'basit'} {label} = {_decimal(value)}",
        english,
        {"principal": principal, "rate": rate, "years": years,
         "compound": compound, "interest": interest, "total": total,
         "requested": "total" if wants_total else "interest"},
    )
