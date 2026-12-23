"""API yapılandırması.

`src.config.Settings` (chunking, retrieval, model ayarları) genişletilir; böylece
çekirdek RAG fonksiyonları API ayarlarını doğrudan kabul eder.
"""

from __future__ import annotations

import re
from functools import lru_cache
from typing import Literal

from pydantic import Field, SecretStr, field_validator, model_validator

from src.config import Settings

_IDENTIFIER_RE = re.compile(r"^[a-z_][a-z0-9_]{0,62}$")
# Yalnızca yerel geliştirme içindir; üretimde bu parolalarla açılış reddedilir
_DEV_PASSWORDS = ("rag_app_password", "rag_admin_password")


class ApiSettings(Settings):
    # ------------------------------------------------------------ Uygulama
    app_name: str = Field(default="Kurumsal RAG API", alias="APP_NAME")
    environment: Literal["development", "test", "production"] = Field(default="development", alias="ENVIRONMENT")
    api_v1_prefix: str = "/api/v1"
    cors_origins: list[str] = Field(default_factory=list, alias="CORS_ORIGINS")
    log_level: str = Field(default="INFO", alias="LOG_LEVEL")

    # ------------------------------------------------------------ Veritabanı
    # Uygulama, RLS'e tabi olan ve superuser OLMAYAN rolle bağlanır (ör. rag_app).
    database_url: str = Field(
        default="postgresql+asyncpg://rag_app:rag_app_password@localhost:5432/rag", alias="DATABASE_URL"
    )
    # Migration'lar tablo sahibi rolle çalışır; boşsa DATABASE_URL kullanılır.
    database_migration_url: str | None = Field(default=None, alias="DATABASE_MIGRATION_URL")
    db_pool_size: int = Field(default=10, ge=1, alias="DB_POOL_SIZE")
    db_max_overflow: int = Field(default=10, ge=0, alias="DB_MAX_OVERFLOW")
    db_pool_timeout: float = Field(default=30.0, gt=0, alias="DB_POOL_TIMEOUT")
    db_echo: bool = Field(default=False, alias="DB_ECHO")
    # Bağlantı ayrıcalıklı bir rolle açılıyorsa (ör. PgBouncer arkasında ortak kullanıcı),
    # her transaction'da `SET LOCAL ROLE` ile RLS'e tabi role geçilir.
    db_session_role: str | None = Field(default=None, alias="DB_SESSION_ROLE")
    db_app_role: str = Field(default="rag_app", alias="DB_APP_ROLE")
    db_dispose_timeout: float = Field(default=5.0, gt=0, alias="DB_DISPOSE_TIMEOUT")
    # pgvector >= 0.8: filtreli HNSW sorgularında eksik sonuç dönmesini önler
    pgvector_iterative_scan: bool = Field(default=True, alias="PGVECTOR_ITERATIVE_SCAN")

    # ------------------------------------------------------------ Redis / rate limit
    redis_url: str | None = Field(default="redis://localhost:6379/0", alias="REDIS_URL")
    rate_limit_per_minute: int = Field(default=60, ge=0, alias="RATE_LIMIT_PER_MINUTE")  # 0 = kapalı
    # Yapay zekâ servisi 429 verdiğinde /chat/query ve /agent/query isteği bu kadar kez daha dener (üstel bekleme)
    upstream_retry_attempts: int = Field(default=2, ge=0, le=5, alias="UPSTREAM_RETRY_ATTEMPTS")
    upstream_retry_base_seconds: float = Field(default=2.0, ge=0.0, le=30.0, alias="UPSTREAM_RETRY_BASE_SECONDS")

    # ------------------------------------------------------------ Güvenlik
    admin_api_key: SecretStr | None = Field(default=None, alias="ADMIN_API_KEY")

    # ------------------------------------------------------------ Kullanıcı oturumları
    session_ttl_hours: int = Field(default=12, ge=1, le=168, alias="SESSION_TTL_HOURS")
    session_idle_minutes: int = Field(default=120, ge=5, le=1440, alias="SESSION_IDLE_MINUTES")
    invitation_ttl_hours: int = Field(default=72, ge=1, le=720, alias="INVITATION_TTL_HOURS")
    login_max_failures: int = Field(default=5, ge=1, le=50, alias="LOGIN_MAX_FAILURES")
    login_lockout_minutes: int = Field(default=15, ge=1, le=1440, alias="LOGIN_LOCKOUT_MINUTES")
    # Kayıt/giriş/davet kabulü için IP başına dakikalık sınır (Redis varsa)
    auth_rate_limit_per_minute: int = Field(default=10, ge=0, alias="AUTH_RATE_LIMIT_PER_MINUTE")
    allow_signup: bool = Field(default=True, alias="ALLOW_SIGNUP")

    # ------------------------------------------------------------ Sağlayıcılar
    embedding_provider: Literal["gemini", "hashing"] = Field(default="gemini", alias="EMBEDDING_PROVIDER")
    offline_extract: bool = Field(default=False, alias="OFFLINE_EXTRACT")
    llm_provider: Literal["gemini", "none"] = Field(default="gemini", alias="LLM_PROVIDER")

    # ------------------------------------------------------------ Arama
    bm25_cache_size: int = Field(default=32, ge=1, alias="BM25_CACHE_SIZE")
    bm25_max_chunks: int = Field(default=50_000, ge=100, alias="BM25_MAX_CHUNKS")
    max_question_chars: int = Field(default=2000, ge=10, alias="MAX_QUESTION_CHARS")

    # ------------------------------------------------------------ Analitik (Text-to-SQL)
    # Üretilen SQL'ler yalnızca SELECT yetkili bu rolle, READ ONLY transaction'da çalışır
    analytics_readonly_role: str = Field(default="rag_readonly", alias="ANALYTICS_READONLY_ROLE")
    analytics_max_rows: int = Field(default=500, ge=1, le=10_000, alias="ANALYTICS_MAX_ROWS")
    analytics_statement_timeout_ms: int = Field(default=5000, ge=100, alias="ANALYTICS_STATEMENT_TIMEOUT_MS")
    analytics_max_attempts: int = Field(default=3, ge=1, le=5, alias="ANALYTICS_MAX_ATTEMPTS")
    # Demo satış verisi üretme uç noktası (üretimde kapalı tutun)
    enable_demo_data: bool = Field(default=True, alias="ENABLE_DEMO_DATA")

    @field_validator("db_session_role", "db_app_role", "analytics_readonly_role", mode="after")
    @classmethod
    def _valid_identifier(cls, v: str | None) -> str | None:
        # Rol adı SQL'e tanımlayıcı olarak gömülür → sıkı doğrulama
        if v is not None and not _IDENTIFIER_RE.match(v):
            raise ValueError(f"Geçersiz PostgreSQL rol adı: {v!r}")
        return v

    @model_validator(mode="after")
    def _check_providers(self) -> ApiSettings:
        needs_key = self.embedding_provider == "gemini" or self.llm_provider == "gemini"
        if needs_key and not self.api_key and self.environment != "test":
            raise ValueError(
                "GOOGLE_API_KEY tanımlı değil. Gemini kullanmak için anahtarı ekleyin ya da geliştirme için "
                "EMBEDDING_PROVIDER=hashing ve LLM_PROVIDER=none ayarlayın."
            )
        return self

    # ------------------------------------------------------------ WhatsApp (iskelet, varsayılan kapalı)
    # Meta WhatsApp Cloud API. Gelen mesaj → bu şirketin bilgi tabanında RAG → yanıt.
    whatsapp_enabled: bool = Field(default=False, alias="WHATSAPP_ENABLED")
    whatsapp_verify_token: SecretStr | None = Field(default=None, alias="WHATSAPP_VERIFY_TOKEN")
    whatsapp_app_secret: SecretStr | None = Field(default=None, alias="WHATSAPP_APP_SECRET")
    whatsapp_access_token: SecretStr | None = Field(default=None, alias="WHATSAPP_ACCESS_TOKEN")
    whatsapp_phone_number_id: str | None = Field(default=None, alias="WHATSAPP_PHONE_NUMBER_ID")
    whatsapp_api_version: str = Field(default="v21.0", alias="WHATSAPP_API_VERSION")
    whatsapp_tenant_api_key: SecretStr | None = Field(default=None, alias="WHATSAPP_TENANT_API_KEY")
    whatsapp_departments: list[str] = Field(default_factory=lambda: ["Genel"], alias="WHATSAPP_DEPARTMENTS")

    # ------------------------------------------------------------ Paraşüt (iskelet, varsayılan kapalı)
    parasut_enabled: bool = Field(default=False, alias="PARASUT_ENABLED")
    parasut_base_url: str = Field(default="https://api.parasut.com", alias="PARASUT_BASE_URL")
    parasut_company_id: str | None = Field(default=None, alias="PARASUT_COMPANY_ID")
    parasut_client_id: str | None = Field(default=None, alias="PARASUT_CLIENT_ID")
    parasut_client_secret: SecretStr | None = Field(default=None, alias="PARASUT_CLIENT_SECRET")
    parasut_username: str | None = Field(default=None, alias="PARASUT_USERNAME")
    parasut_password: SecretStr | None = Field(default=None, alias="PARASUT_PASSWORD")

    @model_validator(mode="after")
    def _check_production_secrets(self) -> ApiSettings:
        if self.environment != "production":
            return self
        urls = [self.database_url, self.database_migration_url or ""]
        if any(f":{pw}@" in u for u in urls for pw in _DEV_PASSWORDS):
            raise ValueError("Üretimde geliştirme parolasıyla veritabanı bağlantısı kullanılamaz (DATABASE_URL).")
        admin = self.admin_api_key.get_secret_value() if self.admin_api_key else ""
        if admin and (len(admin) < 32 or admin.startswith("change-me")):
            raise ValueError("Üretimde ADMIN_API_KEY en az 32 karakterlik rastgele bir değer olmalıdır.")
        return self

    @model_validator(mode="after")
    def _check_whatsapp(self) -> ApiSettings:
        if not self.whatsapp_enabled:
            return self
        required = {
            "WHATSAPP_VERIFY_TOKEN": self.whatsapp_verify_token,
            "WHATSAPP_APP_SECRET": self.whatsapp_app_secret,
            "WHATSAPP_ACCESS_TOKEN": self.whatsapp_access_token,
            "WHATSAPP_PHONE_NUMBER_ID": self.whatsapp_phone_number_id,
            "WHATSAPP_TENANT_API_KEY": self.whatsapp_tenant_api_key,
        }
        missing = [k for k, v in required.items() if not (v.get_secret_value() if isinstance(v, SecretStr) else v)]
        # Boş liste "tüm departmanlar" demektir; numarayı bilen herkese bütün şirket belgelerini açmasın
        if not any(d.strip() for d in self.whatsapp_departments):
            missing.append("WHATSAPP_DEPARTMENTS")
        if missing:
            raise ValueError(f"WHATSAPP_ENABLED=true için eksik ayarlar: {', '.join(missing)}")
        return self

    @property
    def migration_url(self) -> str:
        return self.database_migration_url or self.database_url


@lru_cache(maxsize=1)
def get_api_settings() -> ApiSettings:
    return ApiSettings()
