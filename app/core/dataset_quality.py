"""Dataset quality helpers — augment detection, routing answers, sohbet copy."""

from __future__ import annotations

import re
import unicodedata

_WS = re.compile(r"\s+")
_TR = str.maketrans("çğıöşüÇĞİÖŞÜ", "cgiosuCGIOSU")

PREFIXES: tuple[str, ...] = (
    "lütfen",
    "lutfen",
    "acil olarak",
    "şirketimiz için",
    "sirketimiz icin",
    "kurumsal düzeyde",
    "kurumsal duzeyde",
    "hızlıca",
    "hizlica",
    "yeni bir",
    "urgently",
    "for our company",
    "at the corporate level",
    "at corporate level",
    "quickly",
    "please",
    "we need",
    "we are looking for",
    "looking for",
)

SUFFIXES: tuple[str, ...] = (
    "entegrasyonu istiyoruz",
    "yazılımı gerekiyor",
    "yazilimi gerekiyor",
    "çözümüne ihtiyacımız var",
    "cozumune ihtiyacimiz var",
    "sistemi lazım",
    "sistemi lazim",
    "altyapısı kurulacak",
    "altyapisi kurulacak",
    "hizmeti almak istiyoruz",
    "we want the integration",
    "software is needed",
    "we need the solution",
    "as soon as possible",
    "please help",
)

HIZMET_CEVAP = {
    ("saglik", "tr"): (
        "Sağlık teknolojileri ve dijital dönüşüm süreçleriniz için sizi Sağlık Dijital Olgunluk Değerlendirmesine yönlendiriyorum."
    ),
    ("saglik", "en"): (
        "Routing you to the Healthcare Digital Maturity Assessment to analyze your organizational readiness."
    ),
    ("turizm", "tr"): (
        "Otel otomasyonu ve rezervasyon sistemleriniz için sizi Turizm Dijital Olgunluk Değerlendirmesine yönlendiriyorum."
    ),
    ("turizm", "en"): (
        "Routing you to the Tourism Digital Maturity Assessment to score your digital capabilities."
    ),
    ("egitim", "tr"): (
        "Eğitim teknolojileri ve öğrenim platformlarınız için sizi Eğitim Dijital Olgunluk Değerlendirmesine yönlendiriyorum."
    ),
    ("egitim", "en"): (
        "Routing you to the Education Digital Maturity Assessment to measure your digital learning readiness."
    ),
    ("bilisim", "tr"): (
        "Yazılım, bulut ve bilişim altyapı çözümleriniz için sizi Bilişim Dijital Olgunluk Değerlendirmesine yönlendiriyorum."
    ),
    ("bilisim", "en"): (
        "Routing you to the IT Digital Maturity Assessment to benchmark your tech stack."
    ),
    ("eglence", "tr"): (
        "Medya, dijital içerik ve etkinlik teknolojileriniz için sizi Eğlence Dijital Olgunluk Değerlendirmesine yönlendiriyorum."
    ),
    ("eglence", "en"): (
        "Routing you to the Entertainment Digital Maturity Assessment to evaluate your media technology posture."
    ),
}

SECTOR_FORM_PATH = {
    "saglik": "/dijital-olgunluk?sector_key=health",
    "egitim": "/dijital-olgunluk?sector_key=education",
    "eglence": "/dijital-olgunluk?sector_key=entertainment",
    "turizm": "/dijital-olgunluk?sector_key=tourism",
    "bilisim": "/dijital-olgunluk?sector_key=information_technology",
}

_SOHBET_TR = {
    "merhaba": "Merhaba, hoş geldiniz. Allintos olarak Bilişim, Eğitim, Eğlence, Sağlık veya Turizm alanlarında size nasıl yardımcı olabilirim?",
    "merhabalar": "Merhabalar, hoş geldiniz. Size Bilişim, Eğitim, Eğlence, Sağlık veya Turizm alanlarımızda nasıl yardımcı olabilirim?",
    "selam": "Merhaba, hoş geldiniz. Allintos olarak Bilişim, Eğitim, Eğlence, Sağlık veya Turizm alanlarında size nasıl yardımcı olabilirim?",
    "selamlar": "Selamlar, hoş geldiniz. Size hangi sektör veya hizmet konusunda yardımcı olabiliriz?",
    "selamun aleykum": "Merhaba, hoş geldiniz. Allintos olarak Bilişim, Eğitim, Eğlence, Sağlık veya Turizm alanlarında size nasıl yardımcı olabilirim?",
    "selamin aleykum": "Merhaba, hoş geldiniz. Allintos olarak Bilişim, Eğitim, Eğlence, Sağlık veya Turizm alanlarında size nasıl yardımcı olabilirim?",
    "selamın aleyküm": "Merhaba, hoş geldiniz. Allintos olarak Bilişim, Eğitim, Eğlence, Sağlık veya Turizm alanlarında size nasıl yardımcı olabilirim?",
    "selamün aleyküm": "Merhaba, hoş geldiniz. Allintos olarak Bilişim, Eğitim, Eğlence, Sağlık veya Turizm alanlarında size nasıl yardımcı olabilirim?",
    "aleykum selam": "Merhaba, hoş geldiniz. Allintos olarak Bilişim, Eğitim, Eğlence, Sağlık veya Turizm alanlarında size nasıl yardımcı olabilirim?",
    "aleyküm selam": "Merhaba, hoş geldiniz. Allintos olarak Bilişim, Eğitim, Eğlence, Sağlık veya Turizm alanlarında size nasıl yardımcı olabilirim?",
    "aleykumselam": "Merhaba, hoş geldiniz. Allintos olarak Bilişim, Eğitim, Eğlence, Sağlık veya Turizm alanlarında size nasıl yardımcı olabilirim?",
    "aleykümselam": "Merhaba, hoş geldiniz. Allintos olarak Bilişim, Eğitim, Eğlence, Sağlık veya Turizm alanlarında size nasıl yardımcı olabilirim?",
    "sa": "Merhaba, hoş geldiniz. Allintos olarak Bilişim, Eğitim, Eğlence, Sağlık veya Turizm alanlarında size nasıl yardımcı olabilirim?",
    "as": "Merhaba, hoş geldiniz. Allintos olarak Bilişim, Eğitim, Eğlence, Sağlık veya Turizm alanlarında size nasıl yardımcı olabilirim?",
    "sea": "Merhaba, hoş geldiniz. Allintos olarak Bilişim, Eğitim, Eğlence, Sağlık veya Turizm alanlarında size nasıl yardımcı olabilirim?",
    "ase": "Merhaba, hoş geldiniz. Allintos olarak Bilişim, Eğitim, Eğlence, Sağlık veya Turizm alanlarında size nasıl yardımcı olabilirim?",
    "günaydın": "Günaydın, hoş geldiniz. Size hangi sektör veya hizmet konusunda yardımcı olabiliriz?",
    "iyi akşamlar": "İyi akşamlar. Allintos olarak Bilişim, Eğitim, Eğlence, Sağlık veya Turizm alanlarında size nasıl yardımcı olabilirim?",
    "iyi geceler": "İyi geceler. Allintos olarak Bilişim, Eğitim, Eğlence, Sağlık veya Turizm alanlarında size nasıl yardımcı olabilirim?",
    "iyi günler": "İyi günler. Allintos olarak Bilişim, Eğitim, Eğlence, Sağlık veya Turizm alanlarında size nasıl yardımcı olabilirim?",
    "hey": "Merhaba, hoş geldiniz. Size nasıl yardımcı olabilirim?",
    "mrb": "Merhaba, hoş geldiniz. Size nasıl yardımcı olabilirim?",
    "slm": "Merhaba, hoş geldiniz. Size nasıl yardımcı olabilirim?",
    "naber": "İyiyim, teşekkür ederim. Size Allintos çözümleri hakkında nasıl yardımcı olabilirim?",
    "kolay gelsin": "Teşekkür ederiz. Size Bilişim, Eğitim, Eğlence, Sağlık veya Turizm alanlarında nasıl yardımcı olabiliriz?",
    "teşekkür ederim": "Rica ederiz. Allintos olarak başka bir konuda yardımcı olabilir miyiz?",
    "teşekkürler": "Rica ederiz. Size yardımcı olmaktan memnuniyet duyarız.",
    "çok teşekkür ederim": "Rica ederiz. Başka bir sorunuz olursa memnuniyetle yardımcı oluruz.",
    "sağ ol": "Rica ederiz. Size yardımcı olmaktan memnuniyet duyarız.",
    "sağ olun": "Rica ederiz, iyi çalışmalar dileriz.",
    "eyvallah": "Rica ederiz. Size yardımcı olmaktan memnuniyet duyarız.",
    "görüşmek üzere": "Görüşmek üzere, iyi çalışmalar.",
    "hoşça kal": "Hoşça kalın. İhtiyacınız olursa yine yazın.",
    "hoşça kalın": "Hoşça kalın, iyi günler.",
    "kendine iyi bak": "Siz de öyle. Kolay gelsin.",
    "iyi çalışmalar": "Size de iyi çalışmalar.",
    "rica ederim": "Ne demek.",
    "ne demek": "Rica ederim.",
    "önemli değil": "Teşekkürler. Başka bir konuda yardımcı olayım mı?",
    "görüşürüz": "Görüşürüz!",
    "bay bay": "Görüşmek üzere.",
    "nasılsın": "İyiyim, teşekkürler. Ben Allintos yönlendirme asistanıyım; hangi sektördesiniz?",
    "nasılsınız": "İyiyim, teşekkür ederim. Size Bilişim, Eğitim, Eğlence, Sağlık veya Turizmde yardımcı olabilirim.",
    "kimsiniz": "Ben Allintos yönlendirme asistanıyım. Beş hizmet sektöründe sizi doğru forma yönlendiririm.",
    "kimsin": "Allintos yönlendirme asistanıyım. Satın alma veya tanım sorularınızı ilgili akışa bağlarım.",
    "kimsin sen": "Ben bir yönlendirme asistanıyım, Allintos adına çalışırım.",
    "nesin sen": "Yapay zeka destekli yönlendirme asistanıyım; beş sektörde yardımcı olurum.",
    "bot musun": "Evet, Allintos yönlendirme asistanıyım. İnsan değilim; sektör sorularınızı karşılıyorum.",
    "yapay zeka mısın": "Evet. Allintos’un yönlendirme asistanıyım.",
    "ne yapıyorsun": "Gelen talepleri Bilişim, Eğitim, Eğlence, Sağlık veya Turizm akışına yönlendiriyorum.",
    "adın ne": "Allintos yönlendirme asistanıyım. İsme takılmadan sorunuzu söylemeniz yeterli.",
}

_SOHBET_EN = {
    "hello": "Hello! I am the Allintos routing assistant. I can help with IT, Education, Entertainment, Healthcare, or Tourism.",
    "hi": "Hi! Which sector can I help you with?",
    "hey": "Hey — I am here. Which sector are you in?",
    "hi there": "Hi there. How can I route your request today?",
    "hello there": "Hello. I cover IT, Education, Entertainment, Healthcare, and Tourism.",
    "good morning": "Good morning! Which sector should we start with?",
    "good evening": "Good evening. How can I help?",
    "greetings": "Greetings. Tell me the sector you need.",
    "thank you": "You're welcome. Ask if you need another sector routed.",
    "thanks": "You're welcome.",
    "thank you so much": "My pleasure. Anything else in IT, Education, Entertainment, Healthcare, or Tourism?",
    "ty": "You're welcome.",
    "thx": "You're welcome.",
    "bye": "Goodbye — feel free to come back if you need a sector routed.",
    "goodbye": "Goodbye, have a good day.",
    "see you": "See you. Good luck with your project.",
    "who are you": "I am the Allintos routing assistant. I send you to the right sector flow.",
    "what are you": "I am an AI routing assistant for Allintos, covering five service sectors.",
    "are you human": "No. I am the Allintos routing assistant.",
    "are you a robot": "I am an AI assistant, not a person. I route IT, Education, Entertainment, Healthcare, and Tourism requests.",
    "are you ai": "Yes. I am Allintos' routing assistant.",
    "how are you": "I am well, thanks. Which sector can I help you with?",
}

OOD_CEVAP = {
    "tr": "Bu konuda size doğrudan yardımcı olamıyorum. Bilişim, Eğitim, Eğlence, Sağlık veya Turizm alanlarında hizmet verebilirim.",
    "en": "I cannot help directly with this topic. I can assist with IT, Education, Entertainment, Healthcare, or Tourism.",
}

EXTRA_OOD_TR = (
    "Seçim anketi sonucu ne",
    "Burç yorumu yap",
    "Köpeğim hasta ne yapayım",
    "Kripto para tavsiyesi ver",
    "En iyi pizza tarifi",
    "İstanbul ev fiyatları",
    "Netflix şifremi unuttum",
    "Araba lastiği nasıl değişir",
)
EXTRA_OOD_EN = (
    "Who will win the election",
    "Read my horoscope",
    "My dog is sick what should I do",
    "Give me crypto investment advice",
    "Best pizza recipe",
    "House prices in London",
    "I forgot my Netflix password",
    "How do I change a car tire",
)

_BRAND_FIX = (
    (re.compile(r"\bY[oö]r[uü]vision\b", re.I), "Buyumevizyon"),
    (re.compile(r"\bGrowth Vision\b", re.I), "Buyumevizyon"),
    (re.compile(r"\bAllin\s*tos\b", re.I), "Allintos"),
    (re.compile(r"\bKOSGEB\b", re.I), "KOSGEB"),
    (re.compile(r"\bTurquality\b", re.I), "Turquality"),
)


def fold_ascii(text: str) -> str:
    t = (text or "").translate(_TR).lower()
    t = unicodedata.normalize("NFKD", t).encode("ascii", "ignore").decode()
    return _WS.sub(" ", t).strip()


def _norm(text: str) -> str:
    return _WS.sub(" ", (text or "").strip().lower())


def strip_affixes(text: str) -> tuple[str, bool, bool]:
    t = _norm(text)
    had_p = had_s = False
    changed = True
    while changed:
        changed = False
        for prefix in sorted(PREFIXES, key=len, reverse=True):
            if t == prefix or t.startswith(prefix + " "):
                t = t[len(prefix) :].strip()
                had_p = True
                changed = True
                break
        if changed:
            continue
        for suffix in sorted(SUFFIXES, key=len, reverse=True):
            if t == suffix or t.endswith(" " + suffix):
                t = t[: len(t) - len(suffix)].strip(" ,")
                had_s = True
                changed = True
                break
    return t, had_p, had_s


def message_core(text: str) -> str:
    stripped, _, _ = strip_affixes(text)
    return fold_ascii(stripped)


def affix_flags(text: str) -> tuple[bool, bool]:
    _, has_p, has_s = strip_affixes(text)
    return has_p, has_s


def has_turkish_letters(text: str) -> bool:
    return bool(re.search(r"[çğıöşüÇĞİÖŞÜ]", text or ""))


def is_ascii_twin_text(text: str) -> bool:
    if has_turkish_letters(text):
        return False
    folded = fold_ascii(text)
    return bool(folded) and folded == _norm(text)


def is_augmented_message(text: str, *, varyant: str = "", ascii_twin: bool = False) -> bool:
    if ascii_twin or (varyant or "").strip().lower() in {"prefix", "suffix"}:
        return True
    has_p, has_s = affix_flags(text)
    return has_p or has_s


def hizmet_cevap(sektor: str, lang: str) -> str:
    key = ((sektor or "").strip().lower(), "en" if (lang or "").startswith("en") else "tr")
    return HIZMET_CEVAP.get(key, HIZMET_CEVAP[("bilisim", key[1])])


def hizmet_kaynak_url(sektor: str) -> str:
    return SECTOR_FORM_PATH.get((sektor or "").strip().lower(), "")


def sohbet_cevap(mesaj: str, lang: str, konu: str = "") -> str:
    key = _norm(mesaj)
    table = _SOHBET_EN if (lang or "").startswith("en") else _SOHBET_TR
    if key in table:
        return table[key]
    if (konu or "") == "identity":
        return table.get("kimsiniz" if not (lang or "").startswith("en") else "who are you", "")
    if (konu or "") == "thanks":
        return table.get("teşekkürler" if not (lang or "").startswith("en") else "thanks", "")
    return table.get("merhaba" if not (lang or "").startswith("en") else "hello", "")


def repair_en_brands(text: str) -> str:
    out = text or ""
    for pattern, repl in _BRAND_FIX:
        out = pattern.sub(repl, out)
    return out.strip()


_OEM_MOJI = (
    ("├ûBYS", "ÖBYS"),
    ("├ûbys", "öbys"),
    ("┼ş", "ş"),
    ("┼Ş", "Ş"),
    ("├ç", "ç"),
    ("├Ç", "Ç"),
    ("┼", ""),
    ("├", ""),
)


def repair_oem_mojibake(text: str) -> str:
    """Drop CP437 box-drawing bytes that were inserted before UTF-8 Turkish letters (┼ş → ş)."""
    out = text or ""
    for src, dst in _OEM_MOJI:
        out = out.replace(src, dst)
    return out
