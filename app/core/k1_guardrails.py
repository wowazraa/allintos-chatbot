"""B2B Intent Router — K1 Regex Guardrails + strict decision threshold.

Single source of truth for router_server.py and v2_pipeline.py:
  STEP 2 Clause Parse (extract_active_clause)   -> completed/rejected action
         clause'ları at, yalnızca aktif talebi bırak
  STEP 3 Hard OOD Blocklist (check_restricted_domain) -> Legal/Real Estate/
         Finance/Defense/Energy/Food-Hospitality -> her zaman REJECT
         (teknik jargon eşlik etse bile)
  IF   K1_Regex_Match (sector)   -> ACCEPT (confidence 1.00, <5ms, no embedding call)
  ELIF OOD_Fast_Reject (B2C/chat)-> REJECT (<1ms, no embedding call)
  ELIF BGE_M3_Raw_Score >= 0.65  -> ACCEPT
  ELSE                           -> REJECT ("Sektör Belirsiz")

No reranker / cross-encoder / fusion step anywhere in this decision.
"""

from __future__ import annotations

import re

DECISION_THRESHOLD = 0.65

# STOPGAP (Asama 2 yanlış-pozitif düzeltmesi):
# 'yazilim', 'sistem', 'platform', 'otomasyon', 'altyapi' sektörler arası jenerik kelimeler —
# bunları bare B2B_MODIFIERS fallback'ten çıkardık; sadece K2/BGE-M3'e bırakıyoruz.
# Asama 3'te bağlam-farkında K1 ile geri getirilecek.
B2B_MODIFIERS = re.compile(
    r'\b(saas|api|cloud|portal|portalı|ağ\s*yönetimi|network\s*yönetimi|e-öğrenme|lms\s*platform|devops|ci\/cd|sızma\s*testi)\b',
    re.IGNORECASE
)

SECTOR_MAP: dict[str, str] = {
    "sağlık": "saglik", "saglik": "saglik", "health": "saglik",
    "turizm": "turizm", "tourism": "turizm",
    "eğitim": "egitim", "egitim": "egitim", "education": "egitim",
    "bilişim": "bilisim", "bilisim": "bilisim",
    "eğlence": "eglence", "eglence": "eglence",
}

STRICT_SECTOR_REGEX: dict[str, re.Pattern[str]] = {
    "saglik": re.compile(
        r"\b("
        r"hastane\w*|hastne\w*|hospital\w*|healthcare|hbys|poliklinik\w*|klinik\w*|clinic\w*|"
        r"hekim\w*|doktor\w*|medikal\w*|sağlık\w*|saglik\w*|sğlk\w*|sgl\w*|hl7|fhir|pacs|lis|"
        r"randevu\w*|takvim\w*|tahlil\w*|reçete\w*|recete\w*|klinik\s*otomasyon\w*|poliklinik\s*otomasyon\w*"
        r")\b",
        re.IGNORECASE,
    ),
    "egitim": re.compile(
        r"\b("
        r"öbs\w*|obs\w*|lms\w*|okul\w*|üniversite\w*|universite\w*|university\w*|akademik\w*|"
        r"eğitim\w*|egitim\w*|egtm\w*|öğrenci\w*|ogrenci\w*|ders\w*|kurs\w*|akademi\w*|müfredat\w*|mufredat\w*|"
        r"ldap|sso|kampüs\s*bilgi\w*|kampus\s*bilgi\w*|"
        r"üniversite\s*otomasyon\w*|universite\s*otomasyon\w*|eğitim\s*platformu\w*|okul\s*otomasyonu\w*"
        r")\b",
        re.IGNORECASE,
    ),
    "turizm": re.compile(
        r"\b("
        r"pms\w*|otel\w*|hotel\w*|rezervasyon\w*|acente\w*|turizm\w*|trzm\w*|konaklama\w*|booking\w*|"
        r"tatil\w*|uçak\s*bileti\w*|bilet\s*rezervasyonu\w*|uçuş\w*|ucus\w*|check-?in|channel\s*manager|gds|kanal\s*yöneticisi\w*|kanal\s*yoneticisi\w*|"
        r"otel\s*zinciri\w*"
        r")\b",
        re.IGNORECASE,
    ),
    "bilisim": re.compile(
        r"\b("
        # Spesifik/kesin teknik terimler ve sektör adı
        r"bilişim\w*|bilisim\w*|bişim\w*|bisim\w*|blsm\w*|bilgi\s*teknolojileri\w*|"
        r"api\w*|sdk\w*|saas\w*|bulut\w*|cloud\w*|entegrasyon\w*|crm\w*|erp\w*|"
        r"siber\s*güvenlik\w*|siber\s*guvenlik\w*|veritabanı\w*|veritabani\w*|kodlama\w*|sunucu\w*|server\w*|"
        r"yazılım\w*|yazilim\w*|network\w*|ağ\s*yönetimi\w*|ag\s*yonetimi\w*|"
        r"dashboard\w*|bi\s*tool\w*|powerbi|business\s*intelligence|"
        r"bulut\s*altyapı\w*|bulut\s*altyapisi\w*|devops\s*otomasyon\w*|ci\/cd\s*boru\w*|sızma\s*testi\w*|güvenlik\s*duvarı\w*|"
        r"iso\s*27001|iso\w*|27001|altyapı\w*|altyapisi\w*|altyapısını\w*"
        r")\b",
        re.IGNORECASE,
    ),
    "eglence": re.compile(
        r"\b("
        r"ott|streaming|yayıncılık\w*|yayincilik\w*|canlı\s*yayın\w*|canli\s*yayin\w*|"
        r"oyun\w*|unity|unreal|render\w*|"
        r"oyun\s*geliştirme\w*|oyun\s*gelistirme\w*|metacast|medya\w*|etkinlik\w*|konser\w*|biletleme\w*|tiyatro\w*|gösteri\w*|gosteri\w*|"
        r"bilet\s*sistemi\w*|bilet\s*satış\w*|bilet\s*satis\w*|etkinlik\s*yönetimi\w*|etkinlik\s*yonetimi\w*|festival\s*geçiş\w*|festival\s*gecis\w*"
        r")\b",
        re.IGNORECASE,
    ),
}


def match_strict_sector(query: str) -> str | None:
    """Tek sektör jargonu (HBYS, OBS, otel, ERP…) — 2-anchor şartı yok.

    Bilişim ile alan-spesifik terim çakışırsa alan kazanır
    (HBYS entegrasyonu → sağlık).
    """
    if check_restricted_domain(query):
        return None

    try:
        from app.core.regex_rewriter import _extract_negated_sectors
        from app.core.intent_contract import map_sector
        negated = _extract_negated_sectors(query)
        negated_slugs = [map_sector(s) for s in negated]
    except Exception:
        negated_slugs = []

    matched = [sector for sector, rx in STRICT_SECTOR_REGEX.items() if rx.search(query or "") and sector not in negated_slugs]
    if not matched:
        return None
    if len(matched) == 1:
        return matched[0]
    domain = [s for s in matched if s != "bilisim"]
    if len(domain) == 1:
        return domain[0]
    return domain[0] if domain else matched[0]


SECTOR_ANCHORS: dict[str, list[str]] = {
    "bilisim": [
        # Spesifik/Teknik terimler — kurumsal/marka terimleri K0/K2 kurumsal_bilgi yolunda
        "api", "saas", "bulut", "sunucu", "veri tabanı", "siber güvenlik", "yazılım", "kod", "lisanslama", "entegrasyon",
        "it altyapı", "it altyapısı",
        "dashboard", "bi tool", "powerbi", "business intelligence",
        # Bileşik kalıplar — güvenli, spesifik bağlam taşıyor
        "bulut altyapı", "devops otomasyon", "ci/cd boru hattı", "sızma testi", "güvenlik duvarı",
        # Adım 2 İyileştirmesi: Bağlam-farkında K1 N-gramları
        "otomasyon yazılımı", "altyapı çözümleri", "sistem yazılımı"
    ],
    "saglik": ["hasta", "hastane", "randevu", "tahlil", "klinik", "hekim", "doktor", "reçete", "poliklinik", "tıbbi", "takvim"],
    "egitim": ["kurs", "uzaktan eğitim", "okul", "sınav", "öğrenci", "ders", "eğitmen", "devamsızlık", "müfredat", "l&d", "kurumsal akademi", "akademi", "akademisi", "akademisinde", "e-öğrenme", "öğrenme", "eğitim platformu", "okul otomasyonu"],
    "turizm": ["otel", "rezervasyon", "uçak bileti", "acente", "tur", "konaklama", "uçuş", "tatil"],
    "eglence": ["konser", "tiyatro", "etkinlik", "bilet", "organizasyon", "mekan", "koltuk seçimi", "gösteri", "bilet sistemi", "bilet satış", "etkinlik yönetimi", "festival geçiş"],
}


def check_regex_match(query: str, sector: str) -> bool:
    """Sorguda ilgili sektörün anchor kelimelerinden en az 2 tanesi geçiyor mu?"""
    q = (query or "").lower()
    keywords = SECTOR_ANCHORS.get(sector)
    if not keywords:
        return False
    hits = 0
    for kw in keywords:
        escaped_kw = re.escape(kw)
        pattern = rf"\b{escaped_kw}\b" if " " in kw else rf"\b{escaped_kw}\w*\b"
        if re.search(pattern, q, re.IGNORECASE):
            hits += 1
    return hits >= 2


def match_any_sector(query: str) -> str | None:
    """
    Aynı sektör kümesinden EN AZ 2 kelime geçiyorsa ve çakışma yoksa doğrudan o sektörü döner.
    Kurumsal/marka terimleri (DDX, Turquality, Kosgeb vb.) K0/K2 kurumsal_bilgi yoluna bırakılır.
    Aksi takdirde None döner (K2/V2 pipeline'ına devreder).
    """
    q = (query or "").lower()
    
    # 1. Önce Hard OOD / Kısıtlı alan kelimesi var mı kontrol et!
    if check_restricted_domain(query):
        return None

    # 1.5. EXACT MATCH (Birebir Eşleşme) - Kullanıcı sadece sektör adı yazarsa doğrudan ata
    q_clean = re.sub(r"[^\w\s]", "", q).strip()
    
    # Sektör belirten ek kelimeleri cümlenin sonundan temizle
    suffix_pattern = r"(?:\s+(?:sektörü|sektoru|sektöründe|sektörüyle|sektoruyla|alanı|alani|sector|industry|hizmeti|hizmetleri))?(?:\s+(?:hakkında\s*bilgi|hakkinda\s*bilgi|bilgi\s*almak|bilgi\s*istiyorum|ile\s*ilgileniyorum|ile\s*ilgileniyoruz|ilgileniyorum|ilgileniyoruz|arıyoruz|ariyoruz|istiyoruz|istiyorum))?$"
    q_stripped = re.sub(suffix_pattern, "", q_clean, flags=re.IGNORECASE).strip()

    exact_map = {
        "saglik": "saglik", "sağlık": "saglik", "health": "saglik", "healthcare": "saglik", "sğlk": "saglik", "sgl": "saglik",
        "turizm": "turizm", "tourism": "turizm", "trzm": "turizm",
        "egitim": "egitim", "eğitim": "egitim", "education": "egitim", "egtm": "egitim",
        "bilisim": "bilisim", "bilişim": "bilisim", "yazilim": "bilisim", "yazılım": "bilisim", "it": "bilisim", "software": "bilisim", "information technology": "bilisim", "technology": "bilisim", "blsm": "bilisim",
        "eglence": "eglence", "eğlence": "eglence", "entertainment": "eglence"
    }
    if q_stripped in exact_map:
        return exact_map[q_stripped]

    # Hizmet niyeti — tek-kelime IT/SaaS satıcı kalıpları (kurumsal marka terimleri hariç)
    if re.search(
        r"\b(saas\s+vendor|custom\s+crm|crm\s+platform|it\s+altyapı|it\s+altyapısı)\b",
        q,
        re.IGNORECASE,
    ):
        return "bilisim"

    sector_hits = {}
    for sector, keywords in SECTOR_ANCHORS.items():
        hits = 0
        for kw in keywords:
            escaped_kw = re.escape(kw)
            pattern = rf"\b{escaped_kw}\b" if " " in kw else rf"\b{escaped_kw}\w*\b"
            if re.search(pattern, q, re.IGNORECASE):
                hits += 1
        if hits >= 2:
            sector_hits[sector] = hits

    if len(sector_hits) == 1:
        return list(sector_hits.keys())[0]
    elif len(sector_hits) > 1:
        return max(sector_hits, key=sector_hits.get)

    # 3. Hiçbir sektör >= 2 hit almadıysa ama B2B modifiyeri varsa bilisim'e yönlendir (Fallback)
    if B2B_MODIFIERS.search(q):
        return "bilisim"

    # 4. FUZZY MATCH (Yazım hatası toleransı — tüm sektörler ve dinamik sektörler için)
    fuzzy_sector = fuzzy_match_sector(query)
    if fuzzy_sector:
        return fuzzy_sector

    return None


import difflib
import unicodedata
import time

def _fold_term(text: str) -> str:
    if not text:
        return ""
    t = unicodedata.normalize("NFKD", str(text).lower())
    return "".join(c for c in t if not unicodedata.combining(c)).replace("ı", "i")

_SECTOR_KEYWORDS_BASE: dict[str, list[str]] = {
    "saglik": ["saglik", "sağlık", "health", "healthcare", "hastane", "hekim", "medikal", "klinik", "poliklinik", "hbys", "randevu"],
    "turizm": ["turizm", "tourism", "otel", "hotel", "konaklama", "rezervasyon", "acente", "tatil", "pms"],
    "egitim": ["egitim", "eğitim", "education", "ogrenci", "öğrenci", "okul", "universite", "üniversite", "obs", "lms", "akademi", "akademik", "mufredat", "kurs"],
    "bilisim": ["bilisim", "bilişim", "yazilim", "yazılım", "it", "software", "teknoloji", "technology", "bulut", "cloud", "api", "entegrasyon", "crm", "erp", "siber", "sunucu", "server", "kodlama"],
    "eglence": ["eglence", "eğlence", "entertainment", "oyun", "yayincilik", "yayıncılık", "streaming", "medya", "etkinlik", "konser", "bilet", "tiyatro"]
}

_DYNAMIC_SECTOR_CACHE = {
    "time": 0.0,
    "sectors": dict(_SECTOR_KEYWORDS_BASE)
}

def get_all_sector_keywords() -> dict[str, list[str]]:
    """Veritabanındaki dinamik sektörler dahil tüm sektör anahtar kelimelerini döner."""
    now = time.time()
    if now - _DYNAMIC_SECTOR_CACHE["time"] < 60.0:
        return _DYNAMIC_SECTOR_CACHE["sectors"]
    
    sectors = {k: list(v) for k, v in _SECTOR_KEYWORDS_BASE.items()}
    try:
        from app.db.database import get_chat_db
        db_gen = get_chat_db()
        db = next(db_gen)
        from sqlalchemy import text
        rows = db.execute(text("SELECT sector_key, sector_name_tr, sector_name_en FROM sectors WHERE is_active = true")).fetchall()
        for r in rows:
            s_key = str(r[0]).strip().lower()
            s_tr = str(r[1]).strip().lower()
            s_en = str(r[2]).strip().lower()
            if s_key not in sectors:
                sectors[s_key] = [s_key, s_tr, s_en]
            else:
                for word in (s_key, s_tr, s_en):
                    if word and word not in sectors[s_key]:
                        sectors[s_key].append(word)
        _DYNAMIC_SECTOR_CACHE["sectors"] = sectors
        _DYNAMIC_SECTOR_CACHE["time"] = now
    except Exception:
        _DYNAMIC_SECTOR_CACHE["sectors"] = sectors
        _DYNAMIC_SECTOR_CACHE["time"] = now
        
    return _DYNAMIC_SECTOR_CACHE["sectors"]


def fuzzy_match_sector(query: str) -> str | None:
    """Tüm sektörler ve dinamik sektörler için yazım hatası / fuzzy eşleştirme."""
    if not query:
        return None
    if check_restricted_domain(query):
        return None

    words = re.findall(r"\w+", query)
    all_sectors = get_all_sector_keywords()
    
    # 1. Birebir veya katı eşleşme kontrolü
    for w in words:
        wf = _fold_term(w)
        if len(wf) < 3:
            continue
        for sector, kws in all_sectors.items():
            for kw in kws:
                kwf = _fold_term(kw)
                if wf == kwf:
                    return sector
                    
    # 2. Fuzzy / Benzerlik kontrolü (sadece kısa aramalardaki yazım hataları için: örn. "egtim", "saglk")
    # Cümle içindeki alakasız fiil ve kelimelerin ("gittim" -> "egitim" gibi) yanlış eşleşmesini engeller
    if len(words) > 3:
        return None

    non_sector_words = frozenset({
        "iletisim", "ulasim", "tanitim", "danismanlik", "danisman", "gorusme", "randevu",
        "bilgi", "destek", "yardim", "fiyat", "ucret", "teklif", "surec", "basvuru", "hakkinda"
    })
    
    best_sector = None
    best_ratio = 0.0
    for w in words:
        wf = _fold_term(w)
        if len(wf) < 4 or wf in non_sector_words:
            continue
        for sector, kws in all_sectors.items():
            for kw in kws:
                kwf = _fold_term(kw)
                # Yazım hatasında ilk harfin aynı olması ve uzunluk farkının en fazla 1 olması gerekir
                if len(kwf) < 4 or wf[0] != kwf[0] or abs(len(wf) - len(kwf)) > 1:
                    continue
                ratio = difflib.SequenceMatcher(None, wf, kwf).ratio()
                if ratio >= 0.85 and ratio > best_ratio:
                    best_ratio = ratio
                    best_sector = sector

    if best_sector and best_ratio >= 0.85:
        return best_sector
        
    return None


def check_any_regex_match(query: str) -> bool:
    return match_any_sector(query) is not None


# ─────────────────────────────────────────────────────────────────────────────
# OOD Fast-Reject — B2C / chit-chat guardrail (checked after K1 sector regex,
# before BGE-M3). Eşleşme -> anında REJECT, embedding çağrılmaz.
# Amaç: "bugün hava nasıl" gibi genel sorguların yüksek BGE skoruyla
# yanlışlıkla ACCEPT edilmesini önlemek.
# ─────────────────────────────────────────────────────────────────────────────
OOD_FAST_REJECT_REGEX: re.Pattern[str] = re.compile(
    r"\b("
    r"hava\s*durumu|hava\s*nasil|hava\s*nasıl|hava\s*sicakligi|hava\s*sıcaklığı|"
    r"fikra|fıkra|saka\s*yap|şaka\s*yap|komik\s*bir\s*sey|"
    r"agri\s*kesici|ağrı\s*kesici|parasetamol|aspirin|"
    r"yks|lgs|kpss|dgs|tyt|ayt|taban\s*puan\w*|burs\s*imkan\w*|burs\s*basvuru\w*|"
    r"burc|burç|astroloji|fal\s*bak|"
    r"mac\s*sonucu|maç\s*sonucu|"
    r"kac\s*yasindasin|kaç\s*yaşındasın|seni\s*kim\s*yapti|seni\s*kim\s*yaptı|"
    r"komuta\s*kontrol|kontrol\s*mekanizma\w*|komuta\s*zinciri|randevu\s*almak|"
    r"turistik\s+bir\s+bölge\w*|turistik\s+bir\s+bolge\w*|otel\s+konforunda\w*|eğitimli\s+personel\w*|egitimli\s+personel\w*|hastane\s+köşelerinde\w*|hastane\s+koselerinde\w*|"
    r"cildiye|muayene\s*ücreti|muayene\s*ucreti|"
    r"(?:^|\b)otel\s*rezervasyon(?!\s*(?:yazilim|yazılım|sistemi|sistem|platform|yazilimi|software|modül|modul|entegrasyon))(?=\s|$|\b(?:yap|iptal|almak|için\s*tarih|değiştir|sorgula|numara)\b)|"
    r"şifremi\s*unuttum|sifremi\s*unuttum|"
    r"gecelik\s+ne\s+kadar|gecelik\s+fiyat|\w+\s+gecelik\s+ne"
    r")\b",
    re.IGNORECASE,
)



def check_ood_reject(query: str) -> bool:
    """B2C/chit-chat guardrail eşleşiyor mu? True → anında REJECT."""
    return bool(OOD_FAST_REJECT_REGEX.search(query or ""))


# ─────────────────────────────────────────────────────────────────────────────
# STEP 2 — Clause Boundary & Action-State Parsing (tamamlanmış/reddedilen eylem
# temizliği). Sorgu noktalama/bağlaçlara göre clause'lara bölünür;
# COMPLETION_TRIGGER_REGEX içeren clause'lar atılır, yalnızca aktif/bekleyen
# talep STEP 3 ve K2 vektör aramasına bırakılır.
# Örn: "Poliklinik hallettik, kantin için teklif istiyoruz"
#      -> "Poliklinik hallettik" atılır -> "kantin için teklif istiyoruz" kalır.
# ─────────────────────────────────────────────────────────────────────────────
COMPLETION_TRIGGER_REGEX: re.Pattern[str] = re.compile(
    r"\b("
    r"hallettik|zaten\s*aldık|zaten\s*aldik|istemiyoruz|istemiyorum|"
    r"tamamladık|tamamladik|çözdük|cozduk|çözüldü|cozuldu|bitti|bittik|"
    r"var\s*zaten|artık\s*gerekmiyor|gerekmiyor|"
    r"already\s*(bought|have|got|taken|purchased|handled|solved|sorted)|"
    r"sorted\s*out|dealt\s*with|taken\s*care\s*of|took\s*care\s*of|"
    r"we\s*(already|have|don.t\s*need)|we.ve\s*(already|got|handled|sorted|dealt)|"
    r"no\s*longer|not\s*(looking|interested|relevant)"
    r")\b",
    re.IGNORECASE,
)

_CLAUSE_SPLIT_REGEX: re.Pattern[str] = re.compile(
    r",|;|\bama\b|\bfakat\b|\blakin\b|\bancak\b|\bbut\b|\balthough\b|\bhowever\b",
    re.IGNORECASE,
)


def extract_active_clause(query: str) -> str:
    """
    STEP 2: Sorguyu noktalama/bağlaçlara göre clause'lara böl, tamamlanmış/
    reddedilen eylem içeren clause'ları at, yalnızca aktif talebi döndür.
    Tüm clause'lar atılırsa (aşırı temizlik riski) orijinal sorgu korunur.
    """
    q = (query or "").strip()
    if not q:
        return q
    clauses = [c.strip() for c in _CLAUSE_SPLIT_REGEX.split(q) if c.strip()]
    if not clauses:
        return q
    active = [c for c in clauses if not COMPLETION_TRIGGER_REGEX.search(c)]
    if not active:
        return q
    return " ".join(active)


# ─────────────────────────────────────────────────────────────────────────────
# STEP 3 — Hard Blocklist: Restricted & Out-of-Scope Domains. Legal, Real
# Estate, Finance/Banking, Defense/Military, Energy, Auxiliary Food/Hospitality
# (Kantin/Cafeteria/Catering). Teknik jargonla (yazılım/software/platform/
# automation/portal/system) birlikte geçse bile HER ZAMAN OOD.
# STEP 2'nin aktif clause'u üzerinde çalışır — tamamlanmış eylemler içindeki
# yasaklı kelimeler (ör. "hallettik" clause'undaki "poliklinik") saymaz.
# ─────────────────────────────────────────────────────────────────────────────
RESTRICTED_DOMAIN_TERMS: list[str] = [
    # Legal / Hukuk
    "avukat", "lawyer", "hukuk", "legal", "dava", "mevzuat", "mahkeme", "court",
    "noterlik", "notary", "icra", "tahkim", "arbitration", "içtihat", "ictihat",
    # Real Estate / Gayrimenkul / Emlak
    "gayrimenkul", "real estate", "emlak", "tapu", "property listing",
    "kira sözleşmesi", "kira sozlesmesi", "lease contract", "ev", "evim", "evler", "konut", "daire",
    # Finance & Banking / Finans
    "bankacılık", "bankacilik", "banka", "banking", "borsa", "hisse", "finans",
    "finance", "finansal", "finansman", "kredi", "sigorta", "insurance",
    "yatırım", "yatirim", "investment", "fraud detection",
    "pos güvenliği", "pos guvenligi", "pos security",
    # Defense & Military / Savunma
    "savunma", "defense", "defence", "askeri", "military", "silah", "weapon",
    "iha", "uav",
    # Energy & Utilities / Enerji
    "enerji", "energy", "petrol", "oil", "rüzgar türbin", "ruzgar turbin",
    "wind turbine", "power analytics",
    # Auxiliary Food/Hospitality / İkincil Hizmetler
    "kantin", "yemekhane", "cafeteria", "catering",
    # Car Rental / Araç Kiralama / Filo
    "araç kiralama", "arac kiralama", "filo kiralama", "araba kiralama", "car rental", "vehicle rental", "kiralama", "filo", "filosu", "kiralık", "kiralik", "ev", "konut", "tir",
]

_RESTRICTED_TERM_PATTERNS: list[re.Pattern[str]] = [
    re.compile(
        rf"\b{re.escape(term)}\b" if len(term) <= 3 else rf"\b{re.escape(term)}\w*\b",
        re.IGNORECASE,
    )
    for term in RESTRICTED_DOMAIN_TERMS
]


def check_restricted_domain_raw(query: str) -> bool:
    """Yasaklı domain kontrolünü modifiyere bakmaksızın yalın olarak gerçekleştirir."""
    active_clause = extract_active_clause(query)
    
    # FORM / ASSESSMENT EXCEPTION: Form, anket, değerlendirme, test veya olgunluk talepleri asla OOD sayılmaz
    form_regex = re.compile(r"\b(form|formu|formun|formunu|formlar|değerlendirme|degerlendirme|olgunluk|anket|analiz|test|testi)\b", re.IGNORECASE)
    if form_regex.search(active_clause):
        return False

    # SERVICE EXCEPTION: "askeri personele uzaktan eğitim/prosedür eğitimi/hastane" gibi desteklenen hizmet talepleri
    svc_regex = re.compile(r"\b(uzaktan\s+eğitim|uzaktan\s+egitim|prosedür\s+eğitimi|prosedur\s+egitimi|eğitim\s+platformu|okul|hastane|klinik|otel|rezervasyon)\b", re.IGNORECASE)
    if svc_regex.search(active_clause):
        return False

    # NEGATION FIX: "savunma değil", "askeri birlik değiliz", "çalışmıyoruz" gibi durumları OOD'den kurtar
    neg_regex = re.compile(r"\b(savunma|askeri|komuta\s*kontrol)\b(?:\s+\w+){0,10}?\s*(değil|değiliz|olmayan|yerine|çalışmıyoruz|ilgilenmiyoruz)\b", re.IGNORECASE)
    active_clause = neg_regex.sub("", active_clause)
    
    return any(p.search(active_clause) for p in _RESTRICTED_TERM_PATTERNS)


def check_restricted_domain(query: str) -> bool:
    """STEP 3: Aktif clause'da yasaklı sektör terimi var mı? True → kesin OOD.
    Eğer aktif clause'da B2B modifiyeri bulunuyorsa engeli kaldırır (Stage 2 Override).
    Ancak masa, sandalye, koltuk, mobilya gibi fiziksel eşyalar her zaman OOD'dir."""
    active_clause = extract_active_clause(query)
    
    # Fiziki mobilya vb. doğrudan engellenir
    if re.search(r"\b(masa|sandalye|koltuk|mobilya)\b", active_clause, re.IGNORECASE):
        return True
        
    # B2B modifiyeri varsa OOD kısıtlamasını baypas et (Stage 2 Override)
    if B2B_MODIFIERS.search(active_clause):
        return False
        
    return check_restricted_domain_raw(query)
