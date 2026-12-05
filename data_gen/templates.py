"""Persian text templates, topics, digit helpers and orthographic noise (S14).

Pure data + rendering helpers. No inference logic lives here (anti-circularity).
"""
from __future__ import annotations

import random

FA_DIGITS = "۰۱۲۳۴۵۶۷۸۹"
AR_DIGITS = "٠١٢٣٤٥٦٧٨٩"
ZWNJ = "\u200c"

# 12 realistic institutional topics with keyword pools and clause body templates.
TOPICS: list[dict] = [
    {
        "key": "bank_loans",
        "fa": "تسهیلات بانکی",
        "terms": ["وام", "تسهیلات", "سود", "اقساط", "ضامن"],
        "bodies": [
            "سقف تسهیلات {amount} میلیون ریال برای متقاضیان واجد شرایط تعیین می‌شود.",
            "نرخ سود تسهیلات {percent} درصد و بازپرداخت آن حداکثر {days} ماه است.",
            "ارائه {count} ضامن معتبر برای دریافت وام الزامی است.",
        ],
    },
    {
        "key": "hr_leave",
        "fa": "مرخصی کارکنان",
        "terms": ["مرخصی", "استحقاقی", "کارکنان", "استعلاجی"],
        "bodies": [
            "سقف مرخصی استحقاقی سالانه کارکنان {days} روز کاری است.",
            "مرخصی استعلاجی بیش از {days} روز منوط به تأیید کمیسیون پزشکی است.",
            "درخواست مرخصی باید {count} روز پیش از شروع به تصویب مدیر برسد.",
        ],
    },
    {
        "key": "academic_rules",
        "fa": "مقررات آموزشی",
        "terms": ["دانشجو", "واحد", "مشروط", "ترم", "حذف و اضافه"],
        "bodies": [
            "حداکثر واحد قابل اخذ در هر ترم {count} واحد درسی است.",
            "دانشجوی با معدل کمتر از {percent} مشروط محسوب می‌شود.",
            "مهلت حذف و اضافه درس‌ها {days} روز پس از شروع ترم است.",
        ],
    },
    {
        "key": "research_grants",
        "fa": "گرنت پژوهشی",
        "terms": ["گرنت", "پژوهش", "طرح", "هیئت علمی"],
        "bodies": [
            "سقف گرنت پژوهشی سالانه اعضای هیئت علمی {amount} میلیون ریال است.",
            "گزارش پیشرفت طرح باید هر {days} روز یک‌بار ارائه شود.",
            "حداکثر {count} طرح پژوهشی هم‌زمان برای هر عضو هیئت علمی مجاز است.",
        ],
    },
    {
        "key": "procurement",
        "fa": "تدارکات و خرید",
        "terms": ["مناقصه", "خرید", "تدارکات", "پیمانکار"],
        "bodies": [
            "خریدهای بالای {amount} میلیون ریال باید از طریق مناقصه عمومی انجام شود.",
            "ارزیابی پیمانکاران هر {days} روز یک‌بار بازنگری می‌شود.",
            "حداقل {count} پیشنهاد قیمت برای خریدهای متوسط الزامی است.",
        ],
    },
    {
        "key": "payroll",
        "fa": "حقوق و دستمزد",
        "terms": ["حقوق", "دستمزد", "اضافه‌کاری", "مزایا"],
        "bodies": [
            "سقف اضافه‌کاری ماهانه کارکنان {days} ساعت است.",
            "افزایش سالانه حقوق {percent} درصد اعمال می‌شود.",
            "حق مسکن ماهانه {amount} هزار ریال تعیین می‌گردد.",
        ],
    },
    {
        "key": "disciplinary",
        "fa": "مقررات انضباطی",
        "terms": ["انضباطی", "تخلف", "کمیته", "توبیخ"],
        "bodies": [
            "رسیدگی به تخلفات انضباطی حداکثر ظرف {days} روز انجام می‌شود.",
            "کمیته انضباطی با حضور {count} عضو رسمیت می‌یابد.",
            "توبیخ کتبی با درج در پرونده برای تخلف سطح {count} اعمال می‌شود.",
        ],
    },
    {
        "key": "tax",
        "fa": "مالیات",
        "terms": ["مالیات", "اظهارنامه", "مودی", "بخشودگی"],
        "bodies": [
            "مهلت تسلیم اظهارنامه مالیاتی {days} روز پس از پایان سال مالی است.",
            "جریمه تأخیر پرداخت مالیات {percent} درصد مبلغ اصلی است.",
            "بخشودگی جرایم تا سقف {amount} میلیون ریال تفویض می‌شود.",
        ],
    },
    {
        "key": "it_security",
        "fa": "امنیت فناوری اطلاعات",
        "terms": ["امنیت", "رمز عبور", "سامانه", "دسترسی"],
        "bodies": [
            "رمز عبور سامانه‌ها باید هر {days} روز یک‌بار تغییر کند.",
            "حداقل طول رمز عبور {count} نویسه است.",
            "دسترسی سطح {count} تنها با تأیید مدیر فناوری اطلاعات مجاز است.",
        ],
    },
    {
        "key": "welfare",
        "fa": "رفاه و بیمه",
        "terms": ["بیمه", "رفاه", "درمان", "بازنشستگی"],
        "bodies": [
            "سقف پوشش بیمه درمان تکمیلی {amount} میلیون ریال در سال است.",
            "حق بیمه سهم کارمند {percent} درصد حقوق مبنا است.",
            "بازنشستگی با حداقل {days} ماه سابقه پرداخت بیمه ممکن است.",
        ],
    },
    {
        "key": "promotion",
        "fa": "ارتقای اعضای هیئت علمی",
        "terms": ["ارتقا", "مرتبه", "مقاله", "پایه"],
        "bodies": [
            "برای ارتقا به مرتبه بالاتر حداقل {count} مقاله علمی-پژوهشی لازم است.",
            "بررسی پرونده ارتقا هر {days} روز یک‌بار در کمیته انجام می‌شود.",
            "افزایش پایه سالانه {percent} درصد برای اعضای واجد شرایط اعمال می‌شود.",
        ],
    },
    {
        "key": "student_transfer",
        "fa": "نقل و انتقال دانشجویی",
        "terms": ["انتقال", "میهمان", "دانشجو", "واحد"],
        "bodies": [
            "حداکثر {count} واحد درسی برای دانشجوی میهمان قابل پذیرش است.",
            "درخواست انتقال باید {days} روز پیش از شروع ترم ثبت شود.",
            "معدل کل متقاضی انتقال نباید کمتر از {percent} باشد.",
        ],
    },
]

IMPLICIT_PHRASE = "کلیه مقررات مغایر با این بخشنامه ملغی است."


def to_persian_digits(text: str) -> str:
    return "".join(FA_DIGITS[int(c)] if c.isdigit() else c for c in text)


def to_arabic_digits(text: str) -> str:
    return "".join(AR_DIGITS[int(c)] if c.isdigit() else c for c in text)


def render_params(rng: random.Random) -> dict:
    return {
        "amount": rng.randint(50, 9000),
        "percent": rng.randint(4, 23),
        "days": rng.randint(10, 365),
        "count": rng.randint(2, 12),
    }


def render_body(rng: random.Random, topic: dict) -> str:
    template = rng.choice(topic["bodies"])
    return template.format(**render_params(rng))


def clause_ref_phrase(clause_type: str, number: str, doc_number: str, date: str) -> str:
    """Human-facing reference: «بند ۲ بخشنامه شماره ۱۴۰۱/۲۰۴ مورخ ۱۴۰۱/۰۵/۱۰»."""
    return (
        f"{clause_type} {to_persian_digits(number)} بخشنامه شماره "
        f"{to_persian_digits(doc_number)} مورخ {to_persian_digits(date)}"
    )


def doc_ref_phrase(doc_number: str, date: str) -> str:
    return f"بخشنامه شماره {to_persian_digits(doc_number)} مورخ {to_persian_digits(date)}"


def repeal_clause_sentence(ref: str) -> str:
    return f"{ref} به‌طور کامل لغو می‌گردد."


def repeal_doc_sentence(ref: str) -> str:
    return f"{ref} و کلیه بندهای آن به‌طور کامل لغو می‌گردد."


def amend_sentence(ref: str, new_text: str) -> str:
    return f"{ref} به شرح زیر اصلاح می‌شود: «{new_text}»"


def supersede_sentence(ref: str) -> str:
    return f"این بند جایگزین {ref} می‌گردد و متن آن را به‌طور کامل نسخ می‌کند."


def supplement_sentence(ref: str) -> str:
    return f"این بند به‌عنوان الحاقیه به {ref} اضافه می‌شود و اعتبار آن را تغییر نمی‌دهد."


def exception_sentence(ref: str) -> str:
    return f"{ref} از شمول لغو مستثنا است و همچنان معتبر باقی می‌ماند."


def render_doc_title(rng: random.Random, topic: dict, doc_number: str) -> str:
    lead = rng.choice(["بخشنامه", "دستورالعمل", "آیین‌نامه"])
    return f"{lead} شماره {to_persian_digits(doc_number)} درباره {topic['fa']}"


def apply_orthographic_noise(text: str, rng: random.Random) -> str:
    """S14 noise: Arabic glyph variants, ZWNJ drift, mixed digits, light diacritics.

    Meaning is preserved; M3 normalization must recover the original forms.
    """
    out: list[str] = []
    for ch in text:
        r = rng.random()
        if ch == "ی" and r < 0.45:
            out.append("ي")
        elif ch == "ک" and r < 0.45:
            out.append("ك")
        elif ch == ZWNJ and r < 0.5:
            out.append(" ")
        elif ch == " " and r < 0.06:
            out.append(ZWNJ)
        elif ch.isdigit():
            out.append(rng.choice([ch, FA_DIGITS[int(ch)], AR_DIGITS[int(ch)]]))
        else:
            out.append(ch)
            if ch.isalpha() and rng.random() < 0.03:
                out.append(rng.choice(["َ", "ِ", "ُ"]))
    return "".join(out)