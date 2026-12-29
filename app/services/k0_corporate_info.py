"""K0 — kurumsal bilgi fast-path (tanım kalıbı + terim sözlüğü)."""

from __future__ import annotations

import json
import re
import unicodedata
from functools import lru_cache
from pathlib import Path
from typing import Any

from app.core.config import get_allintos_site_url, get_k0_data_source, normalize_corporate_public_url
from app.core.record_types import KAYIT_TIPI_KURUMSAL
from app.services.fallback_service import normalize_reply_lang

ROOT = Path(__file__).resolve().parents[2]
PREPARED_PATH = ROOT / "data" / "raw" / "chatbot_dataset.json"

_DEFINITION_TR = re.compile(
    r"\b(nedir|ne demek|ne anlama|kısaca|kisaca|açıkla|acikla|anlat|tanım|tanim|fark|farkı|farki|neden|niçin|nicin|nerede|neredesiniz|neredeyiz)\b",
    re.IGNORECASE,
)
_DEFINITION_EN = re.compile(
    r"\b(what is|what's|who is|explain|tell me about|meaning of|can you explain|difference|diff|between|why|why choose|why work with|where is|where are|where)\b",
    re.IGNORECASE,
)

# canonical_key → surface aliases (lowercase)
CORPORATE_TERM_ALIASES: dict[str, tuple[str, ...]] = {
    "ddx_plus": ("ddx+", "ddx plus"),
    "ddx": ("ddx", "d.d.x.", "d.d.x", "dijital dönüşüm indeksi", "digital transformation index"),
    "tubitak": ("tübitak", "tubitak", "tübitak'ın", "tubitak'in"),
    "tusside": ("tüsside", "tusside", "tüsside'nin", "tusside'nin"),
    "allintos": (
        "allintos", "alintos", "alientos", "intelligence of technologies", "intelligence of technology",
        "allintos anlamı", "allintos açılımı", "allintos ne demek", "allintos nedir", "allintos hakkında"
    ),
    "neden_allintos": (
        "neden sizinle çalışmalı", "neden sizinle calismali", "şirketim neden sizinle çalışmalı",
        "sirketim neden sizinle calismali", "neden allintos", "neden allintosu seçmeliyim",
        "neden sizi tercih etmeliyiz", "neden sizi secmeliyiz", "neden siz", "avantajlarınız neler",
        "avantajlariniz neler", "farkınız nedir", "farkiniz nedir", "bize ne kazandırırsınız",
        "bize ne kazandirirsiniz", "neden çalışmalıyız", "neden calismaliyiz", "why allintos",
        "why choose allintos", "why work with allintos", "why should we work with you", "what makes you different"
    ),
    "hizmetler": (
        "hangi alanlarda", "hangi konularda", "yardımcı olabilirsin", "yardimci olabilirsin",
        "yardımcı olabilirsiniz", "yardimci olabilirsiniz", "neler yapabilirsin", "neler yapıyorsunuz",
        "ne yapabilirsin", "faaliyet alanları", "faaliyet alanlarınız", "hizmetleriniz", "hizmetler",
        "what can you do", "how can you help", "what services", "capabilities"
    ),
    "buyumevizyon": ("buyumevizyon", "büyümevizyon", "buyume vizyon", "vizyon", "vizyonumuz", "vizyonunuz", "misyon", "misyonumuz", "misyonunuz", "vision", "our vision", "mission", "our mission"),
    "trl": ("trl", "technology readiness level", "teknoloji hazırlık seviyesi", "teknoloji hazirlik"),
    "turquality": ("turquality", "tur quality", "turqality", "turqalite", "turkalite"),
    "e_turquality": ("e-turquality", "e turquality", "eturquality", "e-turqality", "e turqality", "eturquality"),
    "dijital_olgunluk": (
        "dijital olgunluk", "dijital olgunluk testi", "digital maturity",
        "5 sektörlü olgunluk testi", "beş sektörlü olgunluk testi",
        "5 sektorlu olgunluk testi", "bes sektorlu olgunluk testi"
    ),
    "kosgeb": ("kosgeb", "kosgeb dijital dönüşüm", "kosgeb dijital donusum"),
    "tesvik": ("teşvik", "tesvik", "teşvik türleri", "tesvik turleri", "yatırım teşvik", "yatirim tesvik"),
    "globallesme": ("globalleşme", "globallesme", "globalization"),
    "ai_danisman": ("ai danışman", "ai danisman", "ai danışmanlık", "ai consultant"),
    "kvkk": ("kvkk", "kişisel veriler", "kisiel veriler"),
    "dijital_donusum": ("dijital dönüşüm", "dijital donusum", "digital transformation"),
    "metodoloji": ("allintos metodolojisi", "metodoloji"),
    "yol_haritasi": ("yol haritası", "yol haritasi", "road map", "roadmap"),
    "oncelikli_gelisim_alani": ("öncelikli gelişim alanı", "oncelikli gelisim alani", "priority development area"),
    "sektorel_on_degerlendirme": ("sektörel ön değerlendirme", "sektorel on degerlendirme", "sectoral preliminary assessment"),
    "on_analiz": ("ön analiz", "on analiz", "ai ön analiz", "ai on analiz", "önanaliz", "onanaliz", "preliminary analysis"),
    "uzman_gorusmesi": ("uzman görüşmesi", "uzman gorusmesi", "uzman görüşmeleri", "expert meeting"),
    "iletisim": (
        "iletişim", "iletisim", "iletişim bilgileri", "iletisim bilgileri", "iletişim bilgisi", "iletisim bilgisi",
        "iletişim kurmak", "iletisim kurmak", "ulaşmak istiyorum", "ulasmak istiyorum", "nasıl ulaşabilirim",
        "nasil ulasabilirim", "nasıl görüşebilirim", "nasil gorusebilirim", "telefon numarası", "telefon numarasi",
        "telefonunuz", "telefon", "adres", "adresiniz", "bize ulaşın", "bize ulasin", "ofis", "ofisiniz",
        "neredesiniz", "konum", "konumunuz", "contact", "contact us", "contact info", "contact information",
        "reach out", "get in touch", "phone number", "address", "office", "where are you"
    ),
    "blog": ("blog", "blogumuz", "blog yazıları", "allintos blog", "allintos blogu"),
    "dijital_donusum_destekleri": ("dijital dönüşüm destekleri", "dijital donusum destekleri", "dijital dönüşüm teşvikleri", "dijital donusum tesvikleri", "dijital dönüşüm hibeleri"),
    "hbys": ("hbys",),
    "lms": ("lms",),
    "crm": ("crm",),
    "erp": ("erp",),
    "api": ("api",),
    "devops": ("devops",),
    "bulut": ("bulut bilişim", "cloud computing"),
}

# Tanım kalıbı olmadan K0 — yalnızca net kurumsal terimler (B2B jargon değil)
TERM_ONLY_KEYS = frozenset({
    "ddx",
    "ddx_plus",
    "tubitak",
    "tusside",
    "allintos",
    "neden_allintos",
    "hizmetler",
    "iletisim",
    "buyumevizyon",
    "trl",
    "turquality",
    "e_turquality",
    "dijital_olgunluk",
    "kosgeb",
    "tesvik",
    "globallesme",
    "ai_danisman",
    "kvkk",
    "dijital_donusum",
    "metodoloji",
    "yol_haritasi",
    "oncelikli_gelisim_alani",
    "sektorel_on_degerlendirme",
    "on_analiz",
    "uzman_gorusmesi",
    "blog",
    "dijital_donusum_destekleri",
})

_BUILTIN_CORPORATE_RECORDS: list[dict[str, Any]] = [
    {
        "konu": "kurumsal_c_ddx",
        "mesaj": "ddx nedir",
        "normalize_mesaj": "ddx nedir ddx hakkinda bilgi ddx ne demek ddx",
        "cevap": "DDX (Dijital Dönüşüm Endeksi); işletmelerin dijital olgunluk seviyesini objektif ve bütüncül bir yaklaşımla değerlendiren, TÜBİTAK TÜSSİDE metodolojisine dayanan bir analiz modelidir. Şirketinizin süreçlerini, teknoloji altyapısını ve kurumsal yetkinliklerini analiz ederek mevcut olgunluk seviyenizi ve gelişim alanlarınızı ortaya koyar.",
        "lang": "tr",
        "kaynak_url": "/dijital-donusum",
    },
    {
        "konu": "kurumsal_c_ddx",
        "mesaj": "what is ddx",
        "normalize_mesaj": "what is ddx explain ddx ddx meaning",
        "cevap": "DDX is a digital maturity index, based on TÜSSİDE methodology, that evaluates a company's digital transformation level with an objective and holistic approach. It analyzes your company's processes, technology infrastructure, and organizational readiness to reveal your current maturity level and areas for improvement.",
        "lang": "en",
        "kaynak_url": "/dijital-donusum",
    },
    {
        "konu": "kurumsal_c_ddx_plus",
        "mesaj": "ddx plus nedir",
        "normalize_mesaj": "ddx plus nedir ddx+ hakkinda bilgi ddx plus ne demek",
        "cevap": "DDX+, standart DDX değerlendirmesinin daha kapsamlı ve derinlemesine versiyonudur. Şirketinizin dijital olgunluğunu ek analiz katmanları, sektörel kıyaslamalar ve detaylı iyileştirme önerileriyle değerlendirir.",
        "lang": "tr",
        "kaynak_url": "/dijital-donusum",
    },
    {
        "konu": "kurumsal_c_ddx_plus",
        "mesaj": "what is ddx plus",
        "normalize_mesaj": "what is ddx plus",
        "cevap": "DDX+ is an extended version of the standard DDX assessment, providing deeper analysis layers, sector benchmarking, and strategic recommendations.",
        "lang": "en",
        "kaynak_url": "/dijital-donusum",
    },
    {
        "konu": "kurumsal_c_turquality",
        "mesaj": "turquality nedir",
        "normalize_mesaj": "turquality nedir turquality hakkinda bilgi turquality programi",
        "cevap": "Turquality ve Marka Destek Programı; Türk markalarının uluslararası pazarlarda rekabet gücünü, kurumsal altyapısını ve küresel marka değerini artırmayı hedefleyen devlet destekli stratejik bir teşvik programıdır.",
        "lang": "tr",
        "kaynak_url": "/globallesme/turquality",
    },
    {
        "konu": "kurumsal_c_e_turquality",
        "mesaj": "e-turquality nedir",
        "normalize_mesaj": "e-turquality nedir e turquality hakkinda bilgi eturquality nedir",
        "cevap": "E-Turquality (Bilişimin Yıldızları); yazılım, bilişim, yapay zekâ, oyun, bulut teknolojileri ve telekomünikasyon sektörlerinde faaliyet gösteren teknoloji şirketlerinin yurt dışına açılmasını ve küresel pazarlarda büyümesini destekleyen özel bir teşvik programıdır.",
        "lang": "tr",
        "kaynak_url": "/globallesme/e-turquality",
    },
    {
        "konu": "kurumsal_c_turquality",
        "mesaj": "what is turquality",
        "normalize_mesaj": "what is turquality",
        "cevap": "Turquality and the Brand Support Program is a state-backed strategic incentive program designed to enhance the global brand value, competitive strength, and corporate infrastructure of Turkish enterprises.",
        "lang": "en",
        "kaynak_url": "/globallesme/turquality",
    },
    {
        "konu": "kurumsal_c_e_turquality",
        "mesaj": "what is e-turquality",
        "normalize_mesaj": "what is e-turquality what is e turquality",
        "cevap": "E-Turquality is a dedicated internationalization program supporting software, IT, artificial intelligence, gaming, and technology companies entering global markets.",
        "lang": "en",
        "kaynak_url": "/globallesme/e-turquality",
    },
    {
        "konu": "kurumsal_neden_allintos",
        "mesaj": "şirketim neden sizinle çalışmalı",
        "normalize_mesaj": "sirketim neden sizinle calismali",
        "cevap": "Allintos; derin sektörel uzmanlığı (Bilişim, Eğitim, Eğlence, Sağlık, Turizm), TÜBİTAK/TÜSSİDE onaylı DDX dijital olgunluk metodolojisi, yapay zeka destekli ön analiz araçları ve uçtan uca Turquality / E-Turquality danışmanlığı ile şirketinize ölçülebilir dijital dönüşüm, küresel büyüme ve teşvik optimizasyonu sağlar. İhtiyaçlarınıza özel stratejik yol haritasını birlikte belirlemek için uzman görüşmesi planlayabilir veya ön analiz formumuzu doldurabilirsiniz.",
        "lang": "tr",
        "kaynak_url": "/#hakkimizda",
    },
    {
        "konu": "kurumsal_neden_allintos",
        "mesaj": "why should we work with you",
        "normalize_mesaj": "why should we work with you",
        "cevap": "Allintos provides measurable digital transformation, global scaling, and incentive optimization through deep sector expertise (IT, Education, Entertainment, Healthcare, Tourism), TÜBİTAK/TÜSSİDE-approved DDX assessment methodology, AI-driven preliminary analysis, and end-to-end Turquality / E-Turquality consulting. You can schedule an expert consultation or start our preliminary assessment to tailor a roadmap for your business.",
        "lang": "en",
        "kaynak_url": "/en/#about",
    },
    {
        "konu": "kurumsal_hizmetler",
        "mesaj": "hangi alanlarda yardımcı olabilirsin",
        "normalize_mesaj": "hangi alanlarda yardimci olabilirsin",
        "cevap": "Allintos olarak Bilişim, Eğitim, Eğlence, Sağlık ve Turizm sektörlerinde dijital dönüşüm, DDX olgunluk değerlendirmesi, Turquality ve E-Turquality akreditasyon danışmanlığı ile büyüme stratejileri alanlarında hizmet veriyoruz. İlgilendiğiniz sektör veya konu hakkında detaylı bilgi almak için dilediğinizi sorabilirsiniz.",
        "lang": "tr",
        "kaynak_url": "/#hizmetler",
    },
    {
        "konu": "kurumsal_hizmetler",
        "mesaj": "how can you help",
        "normalize_mesaj": "how can you help",
        "cevap": "As Allintos, we provide digital transformation, DDX maturity assessment, Turquality & E-Turquality consulting, and growth strategies across IT, Education, Entertainment, Healthcare, and Tourism sectors. How can I assist you today?",
        "lang": "en",
        "kaynak_url": "/en/#services",
    },
    {
        "konu": "kurumsal_allintos",
        "mesaj": "intelligence of technologies",
        "normalize_mesaj": "intelligence of technologies",
        "cevap": "Allintos (Intelligence of Technologies), işletmelerin dijital dönüşüm, DDX değerlendirmesi ve Turquality / E-Turquality süreçlerini yapay zeka ve uzman danışmanlıkla yöneten yeni nesil bir teknoloji ve danışmanlık platformudur.",
        "lang": "tr",
        "kaynak_url": "/#hakkimizda",
    },
    {
        "konu": "kurumsal_allintos",
        "mesaj": "intelligence of technologies",
        "normalize_mesaj": "intelligence of technologies",
        "cevap": "Allintos (Intelligence of Technologies) is a next-generation technology and consultancy platform that empowers businesses in digital transformation, DDX assessments, and Turquality / E-Turquality programs through AI-driven methodologies and expert guidance.",
        "lang": "en",
        "kaynak_url": "/en/#about",
    },
    {
        "konu": "kurumsal_iletisim",
        "mesaj": "iletişim bilgileri",
        "normalize_mesaj": "iletisim bilgileri",
        "cevap": "Allintos uzman ekibiyle iletişime geçmek, danışmanlık randevusu almak veya projeleriniz için destek talep etmek için İletişim sayfamızdaki formu doldurabilir veya bizimle doğrudan irtibat kurabilirsiniz.",
        "lang": "tr",
        "kaynak_url": "/iletisim",
    },
    {
        "konu": "kurumsal_iletisim",
        "mesaj": "contact information",
        "normalize_mesaj": "contact information",
        "cevap": "To get in touch with the Allintos expert team, schedule a consultation, or request project support, please visit our Contact page or submit the contact form.",
        "lang": "en",
        "kaynak_url": "/en/contact",
    }
]

_SERVICE_INTENT = re.compile(
    r"\b("
    r"istiyoruz|istiyorum|istiyor|ihtiyacımız|ihtiyacimiz|ihtiyacım|ihtiyacim|"
    r"almak istiyoruz|almak istiyorum|başlatmak istiyoruz|baslatmak istiyoruz|"
    r"danışmanlık istiyoruz|danismanlik istiyoruz|danışmanlık almak|danismanlik almak|"
    r"danışmanlık|danismanlik|hizmeti almak|hizmet almak|hizmet istiyoruz|"
    r"lazım|lazim|arıyoruz|ariyoruz|arayış|platform|sistem|"
    r"yazılım|yazilim|entegrasyon|randevu|rezervasyon|hastane|hastanel|otel|oteller|"
    r"okul|üniversite|universite|kurulum|demo|teklif|fiyat|başvurusu|basvurusu|"
    r"need|looking for|software|integration|hospital|hotel|we want|we need"
    r")\b",
    re.IGNORECASE,
)

_EN_DEF = re.compile(r"\b(what is|what's|how do|explain|tell me about)\b", re.IGNORECASE)

# Kurumsal cevap metninin sonundaki gömülü path/URL kuyrukları (dataset'ten gelir)
_CEVAP_URL_TAIL = re.compile(
    r"\s*(?:"
    r"Detayl[ıi]\s+bilgi|Daha\s+fazla\s+bilgi|"
    r"Detailed\s+(?:info|information)|More\s+(?:info|information)"
    r")\s*:\s*(?:https?://\S+|/\S+)\s*$",
    re.IGNORECASE,
)


def _fold(text: str) -> str:
    t = unicodedata.normalize("NFKD", (text or "").lower())
    return "".join(c for c in t if not unicodedata.combining(c))


@lru_cache(maxsize=2)
def _load_records_cached(source: str) -> tuple[dict[str, Any], ...]:
    records: list[dict[str, Any]] = list(_BUILTIN_CORPORATE_RECORDS)
    if source == "allintos":
        try:
            from app.services.k0_knowledge_loader import load_allintos_k0_records

            remote = load_allintos_k0_records()
            if remote:
                records.extend(remote)
                return tuple(records)
        except Exception as exc:
            print(f"[K0] Allintos knowledge yuklenemedi, yerel fallback: {exc}", flush=True)

    if PREPARED_PATH.exists():
        data = json.loads(PREPARED_PATH.read_text(encoding="utf-8"))
        local = [
            rec
            for rec in (data.get("kayitlar") or [])
            if isinstance(rec, dict) and rec.get("kayit_tipi") == KAYIT_TIPI_KURUMSAL
        ]
        if local:
            records.extend(local)
            return tuple(records)

    return tuple(records)


def invalidate_k0_records_cache() -> None:
    _load_records_cached.cache_clear()


def _load_records() -> list[dict[str, Any]]:
    source = get_k0_data_source()
    return list(_load_records_cached(source))


def _compact(text: str) -> str:
    return re.sub(r"[.\s\-_]+", "", _fold(text))


def _try_compact_term_key(query: str) -> str | None:
    """d.d.x. → ddx gibi noktalı kısaltmaları terim anahtarına çevir."""
    qc = _compact(query)
    if not qc:
        return None
    best_key: str | None = None
    best_len = 0
    for key, aliases in CORPORATE_TERM_ALIASES.items():
        for alias in aliases:
            ac = _compact(alias)
            if ac and ac == qc and len(ac) > best_len:
                best_key = key
                best_len = len(ac)
    return best_key


def _resolve_kaynak_url(raw: str | None, *, term_key: str | None = None) -> str:
    u = (raw or "").strip()
    if not u or u == "/":
        return ""
    if u.startswith("http://") or u.startswith("https://"):
        return normalize_corporate_public_url(u, term_key=term_key)
    base = get_allintos_site_url()
    absolute = f"{base}{u}" if u.startswith("/") else f"{base}/{u.lstrip('/')}"
    return normalize_corporate_public_url(absolute, term_key=term_key)


def sanitize_corporate_cevap(text: str) -> str:
    """Kurumsal/BILGI cevabından gömülü kaynak URL kuyruğunu temizle."""
    t = (text or "").strip()
    prev = None
    while t and t != prev:
        prev = t
        t = _CEVAP_URL_TAIL.sub("", t).strip()
    return t


def _has_definition_pattern(q: str) -> bool:
    return bool(_DEFINITION_TR.search(q) or _DEFINITION_EN.search(q))


def _detect_term_key(q_folded: str) -> str | None:
    q = (q_folded or "").strip()
    if not q:
        return None

    compact = _try_compact_term_key(q)
    if compact:
        return compact

    tokens = q.split()
    # Tek kelime: birebir alias eşleşmesi (substring false-positive önleme)
    if len(tokens) == 1:
        t = tokens[0]
        for key, aliases in CORPORATE_TERM_ALIASES.items():
            for alias in aliases:
                if _fold(alias) == t:
                    return key

    best_key: str | None = None
    best_len = 0
    for key, aliases in CORPORATE_TERM_ALIASES.items():
        for alias in aliases:
            af = _fold(alias)
            if not af:
                continue
            pattern = rf"(?:\b|^){re.escape(af)}(?:\b|$)"
            if re.search(pattern, q) and len(af) > best_len:
                best_key = key
                best_len = len(af)
    return best_key


def _konu_term_score(term_key: str, rec: dict[str, Any]) -> int:
    konu = _fold(rec.get("konu_etiketi") or "")
    tk = term_key.replace("_", "")
    kn = konu.replace("_", "")

    # E-Turquality vs Turquality ayrımı (kurumsal_e_turquality ≠ kurumsal_e_e_turquality)
    if term_key == "e_turquality":
        if "e_e_turquality" in konu:
            return 100
        if konu == "kurumsal_e_turquality":
            return 20
    if term_key == "turquality":
        if "e_e_turquality" in konu:
            return 15
        if konu == "kurumsal_e_turquality":
            return 100

    if konu in (f"kurumsal_{term_key}", f"kurumsal_c_{term_key}") or konu.endswith(f"_{term_key}"):
        return 100
    if f"_{term_key}_genel" in konu or konu.endswith(f"_{term_key}_genel"):
        return 90
    if f"_{term_key}_form" in konu:
        return 35
    if tk in kn:
        return 50
    return 0


_EN_COMMON_WORDS = frozenset({
    "the", "is", "are", "of", "and", "to", "in", "that", "with", "for", "as", "on", "by",
    "consists", "methodology", "overall", "main", "stages", "both", "digital", "transformation",
    "services", "provides", "providing", "analysis", "strategy", "implementation", "roadmap",
    "determines", "determining", "support", "practice", "framework", "what", "which", "how",
    "when", "where", "who", "from", "at", "an", "allintos", "technology", "consultancy", "firm"
})

_TR_COMMON_WORDS = frozenset({
    "ve", "veya", "ile", "bir", "için", "icin", "bu", "şu", "su", "olan", "olarak", "genel",
    "aşama", "asama", "aşamasından", "hizmet", "danışmanlık", "danismanlik", "oluşur", "olusur",
    "sağlar", "saglar", "yönelik", "yonelik", "firması", "firmasi", "şirketi", "sirketi",
    "değerlendirme", "degerlendirme", "tespiti", "yol", "haritası", "haritasi", "önceliklendirme",
    "onceliklendirme", "uygulama", "çerçevesini", "cercevesini", "oluşturur", "olusturur"
})


def detect_text_language(text: str) -> str:
    """Metnin Türkçe mi İngilizce mi olduğunu güvenilir şekilde tespit eder."""
    if not text:
        return "tr"
    words = [w.lower() for w in re.findall(r"[a-zA-ZçğıöşüÇĞİÖŞÜ]+", text)]
    if not words:
        return "tr"
    en_matches = sum(1 for w in words if w in _EN_COMMON_WORDS)
    tr_matches = sum(1 for w in words if w in _TR_COMMON_WORDS)
    if en_matches >= 2 and en_matches > tr_matches:
        return "en"
    if re.search(r"[çğıöşüÇĞİÖŞÜ]", text):
        return "tr"
    if en_matches > tr_matches:
        return "en"
    return "tr"


def _record_lang(rec: dict[str, Any]) -> str:
    """Kayıt dili — dataset lang alanı veya mesaj/cevap heuristiği."""
    raw = (rec.get("lang") or "").strip().lower()
    if raw.startswith("en"):
        return "en"
    if raw.startswith("tr"):
        return "tr"
    cevap = rec.get("cevap") or ""
    if cevap:
        return detect_text_language(cevap)
    msg = rec.get("mesaj") or ""
    return detect_text_language(msg)


def _reply_lang_score(rec: dict[str, Any], reply_lang: str) -> int:
    """Sayfa/istek dili ile kayıt dili eşleşmesi — birincil tie-breaker."""
    target = normalize_reply_lang(reply_lang)
    return 100 if _record_lang(rec) == target else -100


def _msg_term_score(term_key: str, query_folded: str, rec: dict[str, Any]) -> int:
    msg = _fold(rec.get("mesaj") or "")
    if not msg:
        return 0
    if msg == query_folded:
        return 100
    aliases = [_fold(a) for a in CORPORATE_TERM_ALIASES.get(term_key, ())]
    if query_folded in aliases and msg in aliases:
        return 95
    for af in sorted(aliases, key=len, reverse=True):
        if msg == af:
            return 90
        if msg.startswith(af + " ") or (len(af) >= 4 and msg.startswith(af)):
            return 70
        if len(af) >= 3 and af in msg:
            return 40 + min(len(af), 15)
    return 0


def _pick_record(term_key: str, query_folded: str, reply_lang: str = "tr") -> dict[str, Any] | None:
    records = _load_records()
    if not records:
        return None

    exact: list[dict[str, Any]] = []
    for rec in records:
        msg = _fold(rec.get("normalize_mesaj") or rec.get("mesaj") or "")
        if msg and msg == query_folded:
            exact.append(rec)
    if exact:
        target = normalize_reply_lang(reply_lang)
        for rec in exact:
            if _record_lang(rec) == target:
                return rec
        return exact[0]

    best_rec: dict[str, Any] | None = None
    best_score = (-999, -999, -999)
    for rec in records:
        ks = _konu_term_score(term_key, rec)
        ms = _msg_term_score(term_key, query_folded, rec)
        ls = _reply_lang_score(rec, reply_lang)
        if ks == 0 and ms == 0:
            continue
        score = (ks, ls, ms)
        if score > best_score:
            best_score = score
            best_rec = rec

    return best_rec


def pick_kurumsal_hit_for_lang(hits: list[Any], reply_lang: str) -> Any | None:
    """K2 kurumsal fallback — sayfa diline uygun adayı seç."""
    if not hits:
        return None
    target = normalize_reply_lang(reply_lang)
    for h in hits:
        meta = getattr(h, "record_meta", None) or {}
        lang = _record_lang(meta)
        if lang.startswith(target):
            return h
    # If no hit matched the exact language, look for a record with matching topic in target language
    for h in hits:
        meta = getattr(h, "record_meta", None) or {}
        konu = meta.get("konu") or meta.get("konu_etiketi") or ""
        for rec in _BUILTIN_CORPORATE_RECORDS:
            if rec.get("konu") == konu and rec.get("lang") == target:
                import copy
                cloned = copy.copy(h)
                cloned_meta = dict(meta)
                cloned_meta["cevap"] = rec["cevap"]
                cloned_meta["lang"] = target
                cloned_meta["kaynak_url"] = rec.get("kaynak_url") or cloned_meta.get("kaynak_url")
                cloned.record_meta = cloned_meta
                return cloned
    return hits[0]


def _has_strong_service_signal(query: str) -> bool:
    """Güçlü hizmet/sektör niyeti — term-only K0'ı engeller."""
    from app.core.k1_guardrails import match_any_sector, match_strict_sector

    if _has_definition_pattern(query or ""):
        return False
    if match_strict_sector(query) or match_any_sector(query):
        return True
    return bool(_SERVICE_INTENT.search(query or ""))


def _collapse_repeated_chars(text: str) -> str:
    """Ardışık harf tekrarlarını teke indirir (örn: dddxxx -> dx, dijitalll -> dijital)."""
    if not text:
        return ""
    res = []
    prev = None
    for char in text:
        if char != prev:
            res.append(char)
            prev = char
    return "".join(res)


def _collapse(text: str) -> str:
    return _collapse_repeated_chars(text)


def _match_corporate_term(query: str, reply_lang: str = "tr") -> dict[str, Any] | None:
    """Ortak eşleştirme — tanım veya term-only yol."""
    q_raw = (query or "").strip()
    if not q_raw:
        return None

    # Güçlü hizmet niyeti — tanım kalıbı olsa bile K0'ı atla (K1/K2 sektör akışı)
    if _has_strong_service_signal(q_raw):
        return None

    compact_term = _try_compact_term_key(q_raw)
    if compact_term and compact_term in TERM_ONLY_KEYS:
        rec = _pick_record(compact_term, _fold(q_raw), reply_lang=reply_lang)
        if rec:
            cevap = sanitize_corporate_cevap((rec.get("cevap") or "").strip())
            if cevap:
                return {
                    "kayit_tipi": KAYIT_TIPI_KURUMSAL,
                    "cevap": cevap,
                    "kaynak_url": _resolve_kaynak_url(
                        rec.get("kaynak_url"), term_key=compact_term
                    ),
                    "konu_etiketi": rec.get("konu_etiketi") or "",
                    "source_id": str(rec.get("id") or ""),
                    "matched_term": compact_term,
                    "layer": "k0",
                    "k0_mode": "term_only",
                    "k0_source": rec.get("k0_source") or get_k0_data_source(),
                }

    q_folded = _fold(q_raw)
    
    # Kelimelere bölüp noktalama işaretlerini atalım (+ işareti korunur, ddx+ için gerekli)
    words_raw = re.findall(r"[\w\+]+", q_folded)
    if not words_raw:
        return None

    # Her kelimenin collapsed (tekrar karakterleri atılmış) halini çıkaralım
    collapsed_words = [_collapse(w) for w in words_raw]

    matched_term_key = None
    matched_word_indices = []

    # En uzun alias'tan en kısaya doğru eşleştirme yapalım
    # (Örn: "dijital dönüşüm" önce, "dijital" sonra elenmeli)
    all_aliases: list[tuple[str, str, list[str]]] = []
    for key, aliases in CORPORATE_TERM_ALIASES.items():
        for alias in aliases:
            alias_folded = _fold(alias)
            alias_collapsed = _collapse(alias_folded)
            alias_words = alias_collapsed.split()
            all_aliases.append((key, alias_collapsed, alias_words))

    # Kelime sayısına ve karakter uzunluğuna göre büyükten küçüğe sırala
    all_aliases.sort(key=lambda x: (len(x[2]), len(x[1])), reverse=True)

    # Sıralı eşleştirme kontrolü
    for key, alias_collapsed, alias_words in all_aliases:
        n_alias = len(alias_words)
        n_query = len(collapsed_words)
        found = False
        for i in range(n_query - n_alias + 1):
            if collapsed_words[i : i + n_alias] == alias_words:
                matched_term_key = key
                matched_word_indices = list(range(i, i + n_alias))
                found = True
                break
        if found:
            break

    if not matched_term_key:
        return None

    # Eşleşen kelimeleri query'den çıkaralım
    remaining_collapsed = [collapsed_words[i] for i in range(len(collapsed_words)) if i not in matched_word_indices]

    # Eğer geriye hiçbir kelime kalmadıysa (örn: "dddxxx" -> "ddx" teriminin kendisi girilmiş)
    if not remaining_collapsed:
        if matched_term_key not in TERM_ONLY_KEYS:
            return None
        has_def = False
    else:
        # Kalan kelimeler varsa, tanım kalıbı içermesini şart koşuyoruz
        has_def = _has_definition_pattern(q_raw)
        if not has_def:
            return None
        
        # Ve kalan kelimelerin SADECE izin verilen tanım/soru kalıplarından ibaret olmasını zorunlu tutuyoruz
        # (örn: "nedir", "ne demek", "tanımı" gibi kelimeler dışında "analizi", "süreçleri" varsa K0 atlanır)
        allowed_def_collapsed = {
            _collapse("nedir"), _collapse("ne"), _collapse("demek"), _collapse("anlama"), 
            _collapse("gelir"), _collapse("geliyor"), _collapse("kısaca"), _collapse("kisaca"), 
            _collapse("açıkla"), _collapse("acikla"), _collapse("anlat"), _collapse("tanım"), 
            _collapse("tanim"), _collapse("tanımı"), _collapse("tanimi"), 
            _collapse("what"), _collapse("is"), _collapse("whats"), _collapse("who"), 
            _collapse("explain"), _collapse("about"), _collapse("meaning"),
            _collapse("fark"), _collapse("farkı"), _collapse("farki"), _collapse("farklar"),
            _collapse("arasındaki"), _collapse("arasindaki"), _collapse("ile"), _collapse("ve"),
            _collapse("difference"), _collapse("diff"), _collapse("between"), _collapse("and"),
            _collapse("hakkinda"), _collapse("bilgi"), _collapse("alabilir"), _collapse("miyim"),
            _collapse("ogrenebilir"), _collapse("verir"), _collapse("misiniz"), _collapse("almak"),
            _collapse("istiyorum"), _collapse("istiyoruz"), _collapse("nasil"), _collapse("nelerdir"),
            _collapse("ddx"), _collapse("ddxplus"), _collapse("ddx+"),
            _collapse("nerede"), _collapse("neredesiniz"), _collapse("where")
        }
        for cw in remaining_collapsed:
            if cw not in allowed_def_collapsed:
                return None  # Tanım kalıpları dışı kelime var, K2 (vektör/BM25) aramasına bırak.

    rec = _pick_record(matched_term_key, q_folded, reply_lang=reply_lang)
    if not rec:
        return None

    cevap = sanitize_corporate_cevap((rec.get("cevap") or "").strip())
    if not cevap:
        return None

    return {
        "kayit_tipi": KAYIT_TIPI_KURUMSAL,
        "cevap": cevap,
        "kaynak_url": _resolve_kaynak_url(
            rec.get("kaynak_url"), term_key=matched_term_key
        ),
        "konu_etiketi": rec.get("konu_etiketi") or "",
        "source_id": str(rec.get("id") or ""),
        "matched_term": matched_term_key,
        "layer": "k0",
        "k0_mode": "definition" if has_def else "term_only",
        "k0_source": rec.get("k0_source") or get_k0_data_source(),
    }


def try_k0_corporate_info(query: str, reply_lang: str | None = None) -> dict[str, Any] | None:
    """
    Tanım kalıbı + bilinen terim → {cevap, kaynak_url, ...}.
    reply_lang: widget/API sayfa dili (tr|en) — cevap dili buna göre seçilir.
    """
    return _match_corporate_term(query, reply_lang=normalize_reply_lang(reply_lang))


__all__ = [
    "CORPORATE_TERM_ALIASES",
    "try_k0_corporate_info",
    "sanitize_corporate_cevap",
    "pick_kurumsal_hit_for_lang",
    "invalidate_k0_records_cache",
    "_resolve_kaynak_url",
]
