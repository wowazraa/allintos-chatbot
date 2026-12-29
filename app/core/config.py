"""Ortak ayarlar — .env, router corpus/index yolları."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[2]
PROJECT_ROOT = ROOT.parent
DB_PKG = (
    PROJECT_ROOT
    / "veritabani_kurgusu_test_seneryolari"
    / "veritabani_kurgusu_test_seneryolari"
)

CONFIG_PATH = ROOT / "config" / "router_config.json"

_DEFAULTS: dict[str, Any] = {
    "active_dataset": "legacy_augmented",
    "corpus_path": "data/processed/chatbot_dataset_augmented.json",
    "vector_index_path": "data/processed/embeddings.npz",
    "metadata_path": "data/processed/index_meta.json",
    "index_dir": "data/processed",
}
_POSTGRESQL_DLL_DIRECTORY_HANDLE = None


def load_dotenv() -> None:
    try:
        from dotenv import load_dotenv as _load
    except ImportError:
        return
    if (DB_PKG / ".env").exists():
        _load(DB_PKG / ".env")
    _load(ROOT / ".env", override=True)


def database_url_from_environment() -> str | None:
    """Backend ile ayni mantik: DATABASE_URL veya POSTGRES_* birlesimi."""
    load_dotenv()
    direct = (os.getenv("DATABASE_URL") or "").strip()
    if direct:
        return direct
    values = {
        "user": (os.getenv("POSTGRES_USER") or "").strip(),
        "password": os.getenv("POSTGRES_PASSWORD") or "",
        "host": (os.getenv("POSTGRES_HOST") or "").strip(),
        "port": (os.getenv("POSTGRES_PORT") or "").strip(),
        "database": (os.getenv("POSTGRES_DB") or "").strip(),
    }
    if not all(values.values()):
        return None
    return (
        "postgresql+psycopg2://{user}:{password}@{host}:{port}/{database}".format(
            **values
        )
    )


def get_database_url() -> str:
    url = database_url_from_environment()
    if not url:
        raise RuntimeError(
            "DATABASE_URL veya POSTGRES_* yok. .env olusturun "
            "(proje kokunden: cp .env.example .env)."
        )
    return url


def configure_windows_pg_dll() -> None:
    global _POSTGRESQL_DLL_DIRECTORY_HANDLE
    if sys.platform != "win32":
        return
    configured = (os.getenv("POSTGRESQL_BIN_PATH") or "").strip()
    if not configured:
        return
    pg_bin = Path(configured).expanduser()
    if not pg_bin.is_dir():
        return
    try:
        _POSTGRESQL_DLL_DIRECTORY_HANDLE = os.add_dll_directory(
            str(pg_bin.resolve())
        )
    except OSError:
        pass


def _resolve(rel: str) -> Path:
    p = Path(rel)
    return p if p.is_absolute() else (ROOT / p)


def load_router_config() -> dict[str, Any]:
    if not CONFIG_PATH.exists():
        return dict(_DEFAULTS)
    raw = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    cfg = dict(_DEFAULTS)
    cfg.update(raw)
    return cfg


def save_router_config(cfg: dict[str, Any]) -> None:
    CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    CONFIG_PATH.write_text(
        json.dumps(cfg, ensure_ascii=False, indent=4) + "\n",
        encoding="utf-8",
    )


def active_paths() -> dict[str, Any]:
    cfg = load_router_config()
    return {
        "corpus": _resolve(cfg["corpus_path"]),
        "vectors": _resolve(cfg["vector_index_path"]),
        "metadata": _resolve(cfg["metadata_path"]),
        "index_dir": _resolve(cfg.get("index_dir", "data/processed")),
        "active_dataset": cfg.get("active_dataset", "unknown"),
    }


# Allintos dijital olgunluk formu — bootstrap/seed intent URL'leri (runtime DB'den okunur).
_SECTOR_DIGITAL_MATURITY_KEYS: dict[str, str] = {
    "saglik": "health",
    "egitim": "education",
    "eglence": "entertainment",
    "turizm": "tourism",
    "bilisim": "information_technology",
}


def use_allintos_chat_db() -> bool:
    """Oturum/mesaj kaliciligi Sinem DB uzerinde mi?"""
    load_dotenv()
    explicit = (os.getenv("ALLINTOS_CHAT_DB") or "").strip().lower()
    if explicit in ("local", "false", "0"):
        return False
    from app.db.allintos_db import get_allintos_write_url

    if explicit in ("allintos", "true", "1"):
        return bool(get_allintos_write_url())
    return bool(get_allintos_write_url())


def allintos_local_fallback_enabled() -> bool:
    """Allintos okuma basarisiz olursa yerel vector_index/NPZ."""
    load_dotenv()
    flag = (os.getenv("ALLINTOS_LOCAL_FALLBACK") or "true").strip().lower()
    return flag not in ("0", "false", "no", "off")


def get_k0_data_source() -> str:
    """
    K0 kurumsal kaynak:
      allintos — knowledge_documents (varsayilan, readonly URL varsa)
      local    — data/external/kurumsal_326_prepared.json
    """
    load_dotenv()
    explicit = (os.getenv("ALLINTOS_K0_SOURCE") or "").strip().lower()
    if explicit in ("allintos", "local"):
        return explicit
    from app.db.allintos_db import is_allintos_readonly_configured

    return "allintos" if is_allintos_readonly_configured() else "local"


def get_allintos_retrieval_mode() -> str:
    """
    Vektor arama kaynagi:
      local   — yerel vector_index / NPZ (varsayilan)
      primary — Sinem qa_embeddings (readonly)
      shadow  — local cevap + arka planda karsilastirma (chat.py)
    """
    load_dotenv()
    mode = (os.getenv("ALLINTOS_RETRIEVAL_MODE") or "local").strip().lower()
    if mode not in ("local", "primary", "shadow"):
        return "local"
    return mode


def get_allintos_site_url() -> str:
    """Tarayıcıdan erişilebilir Allintos kök URL (form/yönlendirme linkleri)."""
    load_dotenv()
    public = (os.getenv("ALLINTOS_PUBLIC_SITE_URL") or "").strip().rstrip("/")
    if public and not public.startswith(("http://localhost", "https://localhost", "http://127.0.0.1", "http://web:", "https://web:")):
        return public

    site = (os.getenv("ALLINTOS_SITE_URL") or "").strip().rstrip("/")
    if site and not site.startswith(("http://web:", "https://web:", "http://web/", "https://web/", "http://localhost", "https://localhost", "http://127.0.0.1")):
        return site

    return ""


def publicize_browser_url(url: str | None) -> str | None:
    """İç network ve localhost URL'lerini public URL'ye dönüştür veya bağıntılı (relative) path yap."""
    if not url:
        return url

    url = url.strip()
    public_base = get_allintos_site_url().rstrip("/")
    for internal_prefix in (
        "http://web:5000",
        "https://web:5000",
        "http://web",
        "https://web",
        "http://localhost:5000",
        "https://localhost:5000",
        "http://127.0.0.1:5000",
        "https://127.0.0.1:5000",
        "http://localhost",
        "https://localhost",
        "http://127.0.0.1",
    ):
        if url.startswith(internal_prefix):
            suffix = url[len(internal_prefix):]
            if suffix and not suffix.startswith("/"):
                suffix = f"/{suffix}"
            return f"{public_base}{suffix}" if public_base else (suffix or "/")

    if not url.startswith(("http://", "https://", "/")):
        return f"/{url}"

    return url


# Tarayıcıda gerçekten var olan sayfalar — chatbot yalnızca bunlara link verir.
ALLOWED_PUBLIC_PATHS: frozenset[str] = frozenset({
    "/",
    "/blog",
    "/dijital-donusum",
    "/dijital-olgunluk",
    "/globallesme",
    "/globallesme/turquality",
    "/globallesme/e-turquality",
    "/iletisim",
})

# Tanım cevaplarında link gösterilmeyecek kurumsal terimler.
CORPORATE_TERMS_WITHOUT_LINK: frozenset[str] = frozenset({
    "ddx",
    "ddx_plus",
    "tubitak",
})


def normalize_corporate_public_url(
    url: str | None,
    *,
    term_key: str | None = None,
) -> str:
    """Kurumsal (K0) cevaplar — tüm path'lere izin verilir."""
    if term_key and term_key in CORPORATE_TERMS_WITHOUT_LINK:
        return ""

    raw = (publicize_browser_url(url) or "").strip()
    if not raw:
        return ""

    parsed = urlsplit(raw)
    if parsed.scheme in ("http", "https"):
        return raw

    path = parsed.path or ""
    if path and not path.startswith("/"):
        path = f"/{path}"
    
    path = path.rstrip("/") or "/"
    base = get_allintos_site_url().rstrip("/")
    if not base:
        return f"{path}?{parsed.query}" if parsed.query else path
    return f"{base}{path}?{parsed.query}" if parsed.query else (base if path == "/" else f"{base}{path}")


# Geriye dönük alias — yalnızca kurumsal (K0) linkler için.
normalize_public_redirect_url = normalize_corporate_public_url


def sector_digital_maturity_url(sector: str) -> str:
    """Sektör slug → dijital olgunluk form URL (bootstrap / intents seed)."""
    sector_key = _SECTOR_DIGITAL_MATURITY_KEYS.get((sector or "").strip().lower())
    if not sector_key:
        return ""
    base = get_allintos_site_url()
    return f"{base}/dijital-olgunluk?sector_key={sector_key}" if base else f"/dijital-olgunluk?sector_key={sector_key}"


def intent_form_urls() -> dict[str, str]:
    """Intent code → form URL (seed / intents tablosu ile hizalı)."""
    base = get_allintos_site_url()
    sector_url = f"{base}/dijital-olgunluk" if base else "/dijital-olgunluk"
    return {
        "health_appointment": sector_digital_maturity_url("saglik"),
        "tourism_hotel": sector_digital_maturity_url("turizm"),
        "education_enrollment": sector_digital_maturity_url("egitim"),
        "bilisim_integration": sector_digital_maturity_url("bilisim"),
        "eglence_streaming": sector_digital_maturity_url("eglence"),
        "sector_form_request": sector_url,
    }
