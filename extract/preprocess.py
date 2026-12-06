"""M3: hand-written Persian preprocessing (pure `re` + `unicodedata`).

Normalization (Arabic glyph variants, digits, ZWNJ, diacritics), tokenization
with a manual Persian stop-word list, Jalali date / number normalization and
clause / article / tabsera splitting. No external NLP library is used.
"""
from __future__ import annotations

import re
import unicodedata

from schema import jalali_month_length

FA_DIGITS = "۰۱۲۳۴۵۶۷۸۹"
AR_DIGITS = "٠١٢٣٤٥٦٧٨٩"
ZWNJ = "\u200c"

# Arabic glyph variants -> Persian canonical forms.
_CHAR_MAP = {
    "\u064a": "\u06cc",  # ي -> ی
    "\u0649": "\u06cc",  # ى -> ی
    "\u0643": "\u06a9",  # ك -> ک
    "\u0624": "\u0648",  # ؤ -> و
    "\u0626": "\u06cc",  # ئ -> ی
    "\u0629": "\u0647",  # ة -> ه
    "\u0671": "\u0627",  # ٱ -> ا
}
# Tatweel + harakat/diacritics are stripped (meaning-preserving for search).
_STRIP_CHARS = frozenset(
    ["\u0640"]  # tatweel
    + [chr(c) for c in range(0x064B, 0x0653)]  # fathatan..sukun
    + ["\u0670"]  # superscript alef
    + [chr(c) for c in range(0x06D6, 0x06EE)]  # Quranic annotation marks
    + ["\u200e", "\u200f", "\ufeff"]  # LRM / RLM / BOM
)
# أ إ آ are kept: they are distinct Persian letters and folding them would
# corrupt replacement text («تأیید» must stay «تأیید»).

_DIGIT_MAP = {ord(f): str(i) for i, f in enumerate(FA_DIGITS)}
_DIGIT_MAP.update({ord(a): str(i) for i, a in enumerate(AR_DIGITS)})

# Hand-written Persian stop-word list (function words, copulas, auxiliaries).
PERSIAN_STOP_WORDS = frozenset("""
از به با برای در را که و یا اما ولی اگر تا بر هر این آن او ما شما ایشان
است هست نیست بود بودند باشد باشند شده شد شدند کرد کردند کرده کند کنند
شود شوند گردد گردند گشت نماید نمایند داد دهند دهد گیرند گیرد یابد یابند
رسد برسد آید آیند رود روند می نمی ها های ان ای یک هم نیز همه تمام هیچ
چه چون زیرا كي کجا چگونه چرا لطفا جهت نحو روی زیر پیش پس ضمن بین لدى
علاوه سایر غیر مثل مانند طور نحو گونه نحو please the of and
""".split())

_WORD_RE = re.compile(r"[^\W_]+", re.UNICODE)
_DATE_RE = re.compile(r"(\d{4})[/\-.](\d{1,2})[/\-.](\d{1,2})")
_NUMBER_RE = re.compile(r"\d+")
_CLAUSE_HEADING_RE = re.compile(r"(?:^|(?<=[.\n]))\s*(بند|ماده|تبصره)\s+(\d+)\s*[:\-–]?\s*")
_SENTENCE_END = ".!?؟\n"


def normalize_chars(text: str) -> str:
    """Fold Arabic glyph variants to Persian, strip tatweel and diacritics."""
    out = []
    for ch in text:
        if ch in _STRIP_CHARS:
            continue
        out.append(_CHAR_MAP.get(ch, ch))
    return "".join(out)


def to_latin_digits(text: str) -> str:
    """Persian/Arabic digits -> Latin digits (canonical internal form)."""
    return text.translate(_DIGIT_MAP)


def to_persian_digits(text: str) -> str:
    return "".join(FA_DIGITS[int(c)] if c.isascii() and c.isdigit() else c for c in text)


def normalize_zwnj(text: str) -> str:
    """Canonical ZWNJ: no adjacent spaces, no runs, none at word edges."""
    text = re.sub(r"[ \t]*\u200c[ \t]*", ZWNJ, text)
    text = re.sub(r"\u200c{2,}", ZWNJ, text)
    text = re.sub(r"(^|\s)\u200c|\u200c(?=\s|$)", r"\1", text)
    return text


def normalize(text: str) -> str:
    """Full normalization pipeline: chars, digits, ZWNJ, whitespace, NFC."""
    text = unicodedata.normalize("NFC", text)
    text = normalize_chars(text)
    text = to_latin_digits(text)
    text = normalize_zwnj(text)
    return re.sub(r"\s+", " ", text).strip()


def normalize_match(text: str) -> str:
    """Like `normalize`, but ZWNJ becomes a space so regex matching is
    insensitive to ZWNJ/space drift (S14: «بخشنامه‌شماره» ~ «بخشنامه شماره»)."""
    return re.sub(r"\s+", " ", normalize(text).replace(ZWNJ, " ")).strip()


def tokenize(text: str, remove_stopwords: bool = True, stem: bool = False) -> list[str]:
    """Whitespace/punctuation tokenizer; ZWNJ becomes a space so that
    «می‌شود» and noisy «می شود» yield identical tokens (S14 robustness)."""
    text = normalize(text).replace(ZWNJ, " ").lower()
    tokens = _WORD_RE.findall(text)
    if remove_stopwords:
        tokens = [t for t in tokens if t not in PERSIAN_STOP_WORDS]
    if stem:
        tokens = [light_stem(t) for t in tokens]
    return tokens


def normalize_jalali_date(text: str) -> str | None:
    """Canonical 'YYYY/MM/DD' from any digit script / separator; None if invalid."""
    m = _DATE_RE.search(to_latin_digits(normalize_chars(text)))
    if not m:
        return None
    y, mo, d = (int(g) for g in m.groups())
    if not 1 <= mo <= 12:
        return None
    if not 1 <= d <= jalali_month_length(y, mo):
        return None
    return f"{y:04d}/{mo:02d}/{d:02d}"


def extract_jalali_dates(text: str) -> list[str]:
    """All Jalali dates in a text, normalized, deduplicated, in order."""
    seen: dict[str, None] = {}
    for m in _DATE_RE.finditer(to_latin_digits(normalize_chars(text))):
        date = normalize_jalali_date(m.group(0))
        if date:
            seen.setdefault(date)
    return list(seen)


def extract_numbers(text: str) -> list[str]:
    return _NUMBER_RE.findall(to_latin_digits(text))


def split_sentences(text: str) -> list[str]:
    """Split on sentence enders, never inside «...» quotes."""
    sentences: list[str] = []
    depth = 0
    buf: list[str] = []
    for ch in text:
        if ch == "«":
            depth += 1
        elif ch == "»":
            depth = max(0, depth - 1)
        if ch in _SENTENCE_END and depth == 0:
            s = "".join(buf).strip()
            if s:
                sentences.append(s)
            buf = []
        else:
            buf.append(ch)
    tail = "".join(buf).strip()
    if tail:
        sentences.append(tail)
    return sentences


def split_clauses(text: str) -> list[dict]:
    """Regex splitter for بند / ماده / تبصره headings.

    Returns [{"clause_type", "number", "text"}]; a text without headings is
    returned as a single بند شماره 1 chunk.
    """
    normalized = normalize_match(text)
    matches = list(_CLAUSE_HEADING_RE.finditer(normalized))
    if not matches:
        return [{"clause_type": "بند", "number": "1", "text": normalized}]
    chunks: list[dict] = []
    for i, m in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(normalized)
        body = normalized[m.end():end].strip()
        chunks.append({"clause_type": m.group(1), "number": m.group(2), "text": body})
    return chunks


_PLURAL_SUFFIXES = ("های", "ها", "ان", "ات", "ین", "ون")
_COMPARATIVE_SUFFIXES = ("ترین", "تر")


def light_stem(word: str) -> str:
    """Optional lightweight suffix stripper (plurals, comparatives, indefinite ی).

    Deliberately conservative: never reduces a word below 3 characters.
    """
    if len(word) <= 3:
        return word
    for suffix in _COMPARATIVE_SUFFIXES + _PLURAL_SUFFIXES:
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            return word[: -len(suffix)]
    if word.endswith("ی") and len(word) >= 5:
        return word[:-1]
    return word


__all__ = [
    "FA_DIGITS", "AR_DIGITS", "ZWNJ", "PERSIAN_STOP_WORDS",
    "normalize_chars", "to_latin_digits", "to_persian_digits", "normalize_zwnj",
    "normalize", "normalize_match", "tokenize", "normalize_jalali_date", "extract_jalali_dates",
    "extract_numbers", "split_sentences", "split_clauses", "light_stem",
]