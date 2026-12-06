"""M3 unit tests: Persian preprocessing (hand-written normalizer & friends)."""
import random

import pytest

from data_gen import templates as T
from extract import preprocess as P


class TestCharacterNormalization:
    def test_arabic_yeh_to_persian(self):
        assert P.normalize_chars("كتابي") == "کتابی"

    def test_arabic_kaf_to_persian(self):
        assert P.normalize_chars("ك") == "ک"

    def test_alef_maqsura_to_yeh(self):
        assert P.normalize_chars("علي") == "علی"

    def test_tatweel_removed(self):
        assert P.normalize_chars("مـــتن") == "متن"

    def test_diacritics_removed(self):
        assert P.normalize_chars("مَتنِ کُتاب") == "متن کتاب"

    def test_hamza_forms_folded(self):
        assert P.normalize_chars("مؤسسه") == "موسسه"
        assert P.normalize_chars("قهوة") == "قهوه"

    def test_meaningful_hamza_kept(self):
        assert P.normalize_chars("تأیید") == "تأیید"
        assert P.normalize_chars("آیین") == "آیین"

    def test_rlm_lrm_bom_removed(self):
        assert P.normalize_chars("\u200fمتن\u200e\ufeff") == "متن"


class TestDigits:
    def test_persian_to_latin(self):
        assert P.to_latin_digits("۱۴۰۱/۰۳") == "1401/03"

    def test_arabic_to_latin(self):
        assert P.to_latin_digits("١٤٠١/٠٣") == "1401/03"

    def test_mixed_scripts(self):
        assert P.to_latin_digits("۱٤0١") == "1401"

    def test_latin_to_persian(self):
        assert P.to_persian_digits("1401") == "۱۴۰۱"

    def test_normalize_uses_latin(self):
        assert P.normalize("شماره ۱۴۰۱/٠٣") == "شماره 1401/03"


class TestZwnj:
    def test_spaces_around_zwnj_removed(self):
        assert P.normalize("می‌ شود") == "می‌شود"

    def test_zwnj_runs_collapsed(self):
        assert P.normalize("می\u200c\u200cشود") == "می‌شود"

    def test_edge_zwnj_removed(self):
        assert P.normalize("\u200cمتن\u200c") == "متن"

    def test_normalize_match_zwnj_to_space(self):
        assert P.normalize_match("بخشنامه‌شماره") == "بخشنامه شماره"

    def test_tokenize_zwnj_insensitive(self):
        assert P.tokenize("تسهیلات‌بانکی") == P.tokenize("تسهیلات بانکی")


class TestTokenize:
    def test_stopwords_removed(self):
        tokens = P.tokenize("این متن را برای بررسی است")
        assert "را" not in tokens and "برای" not in tokens and "است" not in tokens
        assert "متن" in tokens and "بررسی" in tokens

    def test_stopwords_kept_when_disabled(self):
        assert "را" in P.tokenize("این را", remove_stopwords=False)

    def test_punctuation_split(self):
        assert P.tokenize("وام، تسهیلات؛ سود") == ["وام", "تسهیلات", "سود"]

    def test_latin_lowercased(self):
        assert P.tokenize("Bank وام") == ["bank", "وام"]

    def test_stopword_list_is_manual_frozenset(self):
        assert isinstance(P.PERSIAN_STOP_WORDS, frozenset)
        assert len(P.PERSIAN_STOP_WORDS) >= 50
        assert "از" in P.PERSIAN_STOP_WORDS

    def test_stem_option(self):
        assert P.tokenize("کتابها", stem=True) == [P.light_stem("کتابها")]


class TestJalaliHelpers:
    def test_normalize_persian_date(self):
        assert P.normalize_jalali_date("۱۴۰۱/۳/۵") == "1401/03/05"

    def test_normalize_arabic_date(self):
        assert P.normalize_jalali_date("١٤٠١/٠٣/٠٥") == "1401/03/05"

    def test_normalize_dash_separator(self):
        assert P.normalize_jalali_date("1401-3-5") == "1401/03/05"

    def test_invalid_month(self):
        assert P.normalize_jalali_date("1401/13/01") is None

    def test_invalid_day_non_leap_esfand(self):
        assert P.normalize_jalali_date("1402/12/30") is None

    def test_valid_leap_esfand(self):
        assert P.normalize_jalali_date("1403/12/30") == "1403/12/30"

    def test_no_date(self):
        assert P.normalize_jalali_date("متن بدون تاریخ") is None

    def test_extract_dates_dedup_ordered(self):
        text = "مورخ ۱۴۰۱/۰۳/۰۵ و سپس ١٤٠٠/٠١/٠١ و دوباره 1401/03/05"
        assert P.extract_jalali_dates(text) == ["1401/03/05", "1400/01/01"]

    def test_extract_numbers(self):
        assert P.extract_numbers("سقف ۵۰۰ میلیون و ١٢ روز") == ["500", "12"]


class TestSplitters:
    def test_sentences_not_split_inside_quotes(self):
        text = "بند ۱ اصلاح می‌شود: «سقف ۳۰ روز است. متن جدید». پایان."
        sentences = P.split_sentences(text)
        assert len(sentences) == 2
        assert "«سقف ۳۰ روز است. متن جدید»" in sentences[0]

    def test_sentences_split_on_persian_question_mark(self):
        assert len(P.split_sentences("آیا معتبر است؟ بله معتبر است.")) == 2

    def test_clause_splitter_three_types(self):
        text = "ماده ۱: متن الف. بند ۲: متن ب. تبصره ۱: متن ج."
        chunks = P.split_clauses(text)
        assert [(c["clause_type"], c["number"]) for c in chunks] == [
            ("ماده", "1"), ("بند", "2"), ("تبصره", "1"),
        ]
        assert chunks[0]["text"].startswith("متن الف")

    def test_clause_splitter_persian_digits(self):
        chunks = P.split_clauses("بند ۳: متن نمونه.")
        assert chunks[0]["number"] == "3"

    def test_clause_splitter_no_heading(self):
        chunks = P.split_clauses("متن ساده بدون شماره.")
        assert len(chunks) == 1
        assert chunks[0]["clause_type"] == "بند" and chunks[0]["number"] == "1"


class TestStemmer:
    @pytest.mark.parametrize("word,expected", [
        ("کتابها", "کتاب"),
        ("کتابهای", "کتاب"),
        ("بزرگتر", "بزرگ"),
        ("بزرگترین", "بزرگ"),
        ("خوب", "خوب"),
        ("وام", "وام"),
    ])
    def test_light_stem(self, word, expected):
        assert P.light_stem(word) == expected

    def test_never_below_three_chars(self):
        assert len(P.light_stem("ها")) >= 2
        assert P.light_stem("تر") == "تر"


class TestS14NoiseRecovery:
    @pytest.mark.parametrize("seed", [1, 7, 42, 1404])
    def test_noisy_tokens_equal_clean_tokens(self, seed):
        rng = random.Random(seed)
        for topic in T.TOPICS[:4]:
            clean = T.render_body(random.Random(seed), topic)
            noisy = T.apply_orthographic_noise(clean, rng)
            assert P.tokenize(noisy) == P.tokenize(clean)

    def test_noisy_reference_still_normalized(self):
        rng = random.Random(3)
        ref = T.clause_ref_phrase("بند", "2", "1400/201", "1400/02/02")
        noisy = T.apply_orthographic_noise(ref, rng)
        assert "1400/201" in P.normalize_match(noisy)
        assert P.extract_jalali_dates(noisy) == ["1400/02/02"]