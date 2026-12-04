"""Dil modeli istemcisi (Google GenAI).

`LLM` protokolü sayesinde RAG motoru somut sağlayıcıya bağlı değildir;
testlerde sahte model enjekte edilir. İki model kullanılır:

* ``model``      — nihai yanıt üretimi (kalite öncelikli)
* ``fast_model`` — sorgu yeniden yazma ve reranking (gecikme öncelikli)

Dayanıklılık: her istek ``timeout`` saniyede (varsayılan 30) kesilir. Geçici hatalar (429/5xx/ağ) üstel
beklemeyle tekrar denenir; ana model buna rağmen 503 / "overloaded" / zaman aşımı verirse istek
``fast_model`` ile tekrarlanır (``fallback_to_fast``). Zaman aşımında aynı model tekrar beklenmez.
"""

from __future__ import annotations

import logging
import random
import re
import time
from collections.abc import Callable, Iterator, Sequence
from typing import Protocol, TypeVar, runtime_checkable

from pydantic import BaseModel, ConfigDict

from src.rate_guard import RATE_GUARD

logger = logging.getLogger(__name__)

T = TypeVar("T")
M = TypeVar("M", bound=BaseModel)

Message = tuple[str, str]  # ("user" | "assistant", metin)


class LLMError(Exception):
    """Dil modeli çağrısı başarısız oldu.

    ``user_message`` son kullanıcıya gösterilecek Türkçe açıklamadır (ham API hatası değil);
    ``code`` HTTP durum kodu (biliniyorsa), ``retryable`` geçici bir hata olup olmadığı.
    """

    def __init__(self, message: str, *, code: int | None = None, user_message: str | None = None,
                 timed_out: bool = False, retryable: bool | None = None, quota_exhausted: bool = False,
                 retry_after: float | None = None):
        super().__init__(message)
        self.code = code
        self.timed_out = timed_out
        # Günlük (ücretsiz katman vb.) kota doldu: saniyeler içinde açılmaz → tekrar denenmez, yedek modele geçilir
        self.quota_exhausted = quota_exhausted
        self.retry_after = retry_after  # sağlayıcının önerdiği bekleme (sn), biliniyorsa
        self.retryable = False if quota_exhausted else (is_retryable(code) if retryable is None else retryable)
        self.user_message = user_message or (DAILY_QUOTA_MESSAGE if quota_exhausted
                                             else friendly_error(code, timed_out=timed_out))

    @property
    def overloaded(self) -> bool:
        """503 Service Unavailable veya mesajında "overloaded/unavailable" geçen sunucu yoğunluğu."""
        return self.code == 503 or bool(_OVERLOAD_RE.search(str(self)))

    @property
    def should_fallback(self) -> bool:
        """Ana model yerine fast_model denenmeli mi? Yoğunluk, zaman aşımı veya ana modelin GÜNLÜK kotasının
        dolması (kota model başınadır; fast_model'in ayrı kotası vardır). Dakikalık 429 ve 4xx değil."""
        return self.overloaded or self.timed_out or self.quota_exhausted


def _strip_schema_defaults(schema: dict) -> None:
    for prop in (schema.get("properties") or {}).values():
        if isinstance(prop, dict):
            prop.pop("default", None)


class StructuredOutput(BaseModel):
    """`generate_json` yanıt şemalarının tabanı.

    Gemini API yanıt şemasında ``default`` kabul etmez ("Default value is not supported in the response schema
    for the Gemini API"); varsayılanlar doğrulamada korunur (eksik alan tolere edilir) ama JSON şemasında
    ilan edilmez. Tüm yapısal çıktı modelleri bu sınıftan türemelidir (bkz. tests/test_gemini_contract.py).
    """

    model_config = ConfigDict(json_schema_extra=_strip_schema_defaults)


RETRYABLE_CODES = frozenset({408, 429, 500, 502, 503, 504})
_OVERLOAD_RE = re.compile(r"overload|\bunavailable\b", re.IGNORECASE)
MAX_BACKOFF_SECONDS = 8.0


def is_retryable(code: int | None) -> bool:
    """429 (hız sınırı), 5xx (sunucu yoğunluğu) ve ağ hataları (code=None) geçicidir."""
    return code is None or code in RETRYABLE_CODES


DAILY_QUOTA_MESSAGE = (
    "Yapay zekâ servisinin günlük kullanım kotası doldu. Kota genellikle 24 saat içinde yenilenir; "
    "kesintisiz kullanım için Gemini API'de ücretli plana geçilmesi gerekir."
)
# 429 gövdesinde günlük kota işaretleri (ör. quotaId "GenerateRequestsPerDayPerProjectPerModel-FreeTier")
_DAILY_QUOTA_RE = re.compile(r"PerDay|per day", re.IGNORECASE)
_RETRY_DELAY_RE = re.compile(r"retryDelay\W{1,6}(\d+(?:\.\d+)?)s")
DAILY_QUOTA_MIN_RETRY_SECONDS = 300.0


def quota_details(text: str) -> tuple[bool, float | None]:
    """429 metninden (günlük kota mı?, önerilen bekleme sn) çıkarır."""
    m = _RETRY_DELAY_RE.search(text)
    retry_after = float(m.group(1)) if m else None
    daily = bool(_DAILY_QUOTA_RE.search(text)) or (retry_after is not None and retry_after >= DAILY_QUOTA_MIN_RETRY_SECONDS)
    return daily, retry_after


def friendly_error(code: int | None, *, timed_out: bool = False) -> str:
    """HTTP koduna göre kullanıcıya gösterilecek Türkçe mesaj."""
    if timed_out:
        return ("Yapay zekâ servisi zamanında yanıt vermedi (zaman aşımı). Servis yoğun olabilir; "
                "birkaç saniye sonra tekrar deneyin.")
    if code == 429:
        return ("Yapay zekâ servisinin istek sınırına ulaşıldı (429). Birkaç saniye bekleyip "
                "soruyu tekrar gönderin.")
    if code in (500, 502, 503, 504):
        return (f"Yapay zekâ servisi şu anda yoğun veya geçici olarak erişilemiyor ({code}). "
                "Birkaç saniye sonra tekrar deneyin.")
    if code in (401, 403):
        return "Gemini API anahtarı geçersiz veya yetkisiz. Yöneticinizden GOOGLE_API_KEY ayarını kontrol etmesini isteyin."
    if code == 404:
        return "Yapılandırılan Gemini modeli bulunamadı (404). LLM_MODEL / FAST_LLM_MODEL ayarlarını kontrol edin."
    if code == 400:
        return "Yapay zekâ servisi isteği reddetti (400). Soruyu kısaltıp tekrar deneyin."
    if code is None:
        return "Yapay zekâ servisine bağlanılamadı (ağ hatası). Bağlantınızı kontrol edip tekrar deneyin."
    return f"Yapay zekâ servisi beklenmeyen bir hata döndürdü ({code}). Lütfen tekrar deneyin."


# HTTP istemci kütüphaneleri sürümden sürüme değişir (google-genai 3.x `httpx2` kullanır; eski sürümler `httpx`,
# async yol `aiohttp`). İstisnalar sınıf adı + kök modülle tanınır: yeni bir istemci kütüphanesinde de zaman aşımı
# "servis yoğun" (yedek modele geçiş), bağlantı hatası "ağ hatası" (tekrar dene) olur, ham istisna sızmaz.
_HTTP_LIBRARIES = frozenset({"httpx", "httpx2", "httpcore", "httpcore2", "aiohttp", "requests", "urllib3"})
_TIMEOUT_NAMES = frozenset({
    "TimeoutException", "ReadTimeout", "WriteTimeout", "ConnectTimeout", "PoolTimeout", "Timeout",
    "ReadTimeoutError", "ConnectTimeoutError", "ServerTimeoutError", "SocketTimeoutError", "ConnectionTimeoutError",
})
_NETWORK_NAMES = frozenset({
    "TransportError", "NetworkError", "ConnectError", "ReadError", "WriteError", "CloseError", "ProtocolError",
    "RemoteProtocolError", "LocalProtocolError", "ProxyError", "ClientConnectionError", "ClientConnectorError",
    "ClientOSError", "ClientPayloadError", "ServerDisconnectedError", "ConnectionError", "ChunkedEncodingError",
    "IncompleteRead", "NewConnectionError", "MaxRetryError",
})


def _http_library_classes(exc: BaseException) -> set[str]:
    return {c.__name__ for c in type(exc).__mro__ if c.__module__.split(".")[0] in _HTTP_LIBRARIES}


def is_timeout_error(exc: BaseException) -> bool:
    """Zaman aşımı mı? (yerleşik TimeoutError veya herhangi bir HTTP kütüphanesinin zaman aşımı sınıfı)"""
    return isinstance(exc, TimeoutError) or bool(_http_library_classes(exc) & _TIMEOUT_NAMES)


def is_network_error(exc: BaseException) -> bool:
    """Geçici ağ/taşıma hatası mı? (zaman aşımı dahil)"""
    if isinstance(exc, ConnectionError | TimeoutError):
        return True
    return bool(_http_library_classes(exc) & (_TIMEOUT_NAMES | _NETWORK_NAMES))


def _classify(exc: BaseException, what: str) -> LLMError:
    """google-genai / ağ istisnasını `LLMError`'a çevirir (zaman aşımı ayrıca işaretlenir)."""
    if is_timeout_error(exc):
        return LLMError(f"{what}: zaman aşımı ({type(exc).__name__}: {exc})", code=None, timed_out=True)
    code = getattr(exc, "code", None)
    code = code if isinstance(code, int) and code else None
    if code == 429:
        daily, retry_after = quota_details(str(exc))
        if daily:
            return LLMError(f"{what} (429, günlük kota doldu): {exc}", code=code, quota_exhausted=True,
                            retry_after=retry_after)
        return LLMError(f"{what} ({code}): {exc}", code=code, retry_after=retry_after)
    return LLMError(f"{what} ({code}): {exc}", code=code)


def _reason(failure: LLMError) -> str:
    if failure.timed_out:
        return "zaman aşımı"
    return "günlük kota doldu" if failure.quota_exhausted else str(failure.code)


def backoff_delay(attempt: int, base_delay: float) -> float:
    """Üstel bekleme (1, 2, 4… × base) + %0–25 rastgele sapma, en çok MAX_BACKOFF_SECONDS."""
    return min(base_delay * 2 ** (attempt - 1), MAX_BACKOFF_SECONDS) * (1 + random.random() * 0.25)


def _is_llm_failure(exc: BaseException, api_error: type[BaseException]) -> bool:
    return isinstance(exc, api_error) or is_network_error(exc)


def _unexpected(exc: Exception, what: str) -> LLMError:
    """SDK'dan beklenmeyen istisna (yeni sürümde değişen yanıt yapısı, şema/istek kurma hatası…): ham istisna
    sohbeti çökertmez; tekrar denenmeyen, Türkçe mesajlı `LLMError` olur ve iz kaydı loglanır."""
    if isinstance(exc, ValueError | TypeError):
        user = "Yapay zekâ servisine gönderilecek istek oluşturulamadı. Yöneticinize bildirin."
    else:
        user = "Yapay zekâ servisinden beklenmeyen bir yanıt alındı. Lütfen tekrar deneyin."
    logger.error("%s: beklenmeyen hata (%s)", what, type(exc).__name__, exc_info=exc)
    return LLMError(f"{what}: beklenmeyen hata ({type(exc).__name__}: {exc})", retryable=False, user_message=user)


def call_with_retry(fn: Callable[[], T], *, attempts: int = 3, base_delay: float = 1.0, what: str = "LLM",
                    fail_fast_on_timeout: bool = False, rate_limited: bool = True) -> T:
    """Geçici hatalarda (429/5xx/ağ) üstel bekleme + rastgele sapmayla tekrar dener.

    Kalıcı hatalar (400/401/403/404) beklemeden `LLMError` olarak yükselir. `fail_fast_on_timeout=True`
    ise zaman aşımı aynı modelde tekrar beklenmez (çağıran yedek modele geçer).
    """
    from google.genai import errors

    for attempt in range(1, attempts + 1):
        if rate_limited:  # dakikalık tavan + 429 sonrası ortak soğuma; embedding'in kotası ayrı → False
            RATE_GUARD.acquire()
        try:
            return fn()
        except Exception as exc:
            if not _is_llm_failure(exc, errors.APIError):
                raise _unexpected(exc, what) from exc
            failure = _classify(exc, f"{what} hatası")
        delay = backoff_delay(attempt, base_delay)
        if failure.code == 429 and failure.retryable and rate_limited:
            # Aynı anda çalışan diğer çağrılar (öneri, yeniden yazma, Denetçi) da bu süre boyunca bekler.
            # Günlük kota dolduysa ortak soğuma yok: kota model başına, diğer modeller çalışabilir.
            RATE_GUARD.note_rate_limited(delay)
        if not failure.retryable or attempt == attempts or (failure.timed_out and fail_fast_on_timeout):
            raise failure
        logger.warning("%s geçici hata (%s), %.1fs sonra tekrar (%d/%d)…", what, failure.code, delay,
                       attempt, attempts - 1)
        time.sleep(delay)
    raise AssertionError("unreachable")  # pragma: no cover


def http_options(types: object, timeout: float) -> object:
    """İstek başına zaman aşımı (google-genai milisaniye alır). Tekrar denemeyi biz yönetiriz: SDK sürümü
    kendi tekrar mekanizmasını destekliyorsa tek denemeye sabitlenir (çift tekrar → gecikme katlanmasın)."""
    kwargs: dict = {"timeout": int(timeout * 1000)}
    retry_cls = getattr(types, "HttpRetryOptions", None)
    if retry_cls is not None and "retry_options" in (getattr(types.HttpOptions, "model_fields", None) or {}):
        try:
            kwargs["retry_options"] = retry_cls(attempts=1)
        except (TypeError, ValueError):  # alan adı değişmiş bir SDK sürümü: SDK varsayılanı kalır
            pass
    return types.HttpOptions(**kwargs)


@runtime_checkable
class LLM(Protocol):
    def stream(
        self, messages: Sequence[Message], *, system: str | None = None, temperature: float | None = None
    ) -> Iterator[str]: ...

    def generate_json(
        self, prompt: str, schema: type[M], *, system: str | None = None, fast: bool = True
    ) -> M: ...


class GeminiLLM:
    def __init__(
        self,
        api_key: str | None,
        model: str = "gemini-3.5-flash",
        fast_model: str = "gemini-3.5-flash-lite",
        temperature: float = 0.1,
        *,
        timeout: float = 30.0,
        fallback_to_fast: bool = True,
        max_rpm: int = 0,
    ):
        if not api_key:
            raise LLMError("GOOGLE_API_KEY tanımlı değil.")
        RATE_GUARD.configure(max_rpm)  # LLM_MAX_RPM: süreç genelinde dakikalık istek tavanı (0 = kapalı)
        from google import genai
        from google.genai import types

        self._client = genai.Client(api_key=api_key, http_options=http_options(types, timeout))
        self.model = model
        self.fast_model = fast_model
        self.temperature = temperature
        self.timeout = timeout
        self.fallback_to_fast = fallback_to_fast
        self.last_model: str | None = None  # son başarılı çağrıyı yanıtlayan model (gözlem/log için)

    # ------------------------------------------------------------ yardımcılar
    retry_attempts = 3
    retry_base_delay = 1.0  # sn; testlerde 0'a çekilir

    def _retry(self, fn: Callable[[], T], *, fail_fast_on_timeout: bool = False) -> T:
        return call_with_retry(fn, attempts=self.retry_attempts, base_delay=self.retry_base_delay,
                               fail_fast_on_timeout=fail_fast_on_timeout)

    def _exhausted_error(self, model: str) -> LLMError:
        """Günlük kotası dolduğu bilinen model: API'ye gitmeden aynı Türkçe hatayı üretir."""
        return LLMError(f"{model}: günlük kota doldu (hatırlanan)", code=429, quota_exhausted=True,
                        retry_after=RATE_GUARD.exhausted_remaining(model) or None)

    def _route(self, model: str) -> str:
        """Kotası dolu olduğu bilinen ana model yerine doğrudan yedek model (boşuna 429 çağrısı yok)."""
        if model != self.fast_model and self.fallback_to_fast and RATE_GUARD.is_exhausted(model):
            return self.fast_model
        return model

    def _remember(self, model: str, failure: LLMError) -> None:
        if failure.quota_exhausted:
            RATE_GUARD.mark_exhausted(model, failure.retry_after)

    def _fallback_for(self, model: str, failure: LLMError) -> str | None:
        """Ana model yoğun/zaman aşımındaysa fast_model'e geçilir (zaten fast_model ise geçiş yok)."""
        if self.fallback_to_fast and model != self.fast_model and failure.should_fallback:
            return self.fast_model
        return None

    def _call_with_fallback(self, op: Callable[[str], T], model: str) -> T:
        """`op(model)`'i tekrar denemelerle çağırır; başarısız olursa uygun durumda fast_model'e geçer."""
        model = self._route(model)
        if RATE_GUARD.is_exhausted(model):
            raise self._exhausted_error(model)
        can_fallback = self.fallback_to_fast and model != self.fast_model
        try:
            result = self._retry(lambda: op(model), fail_fast_on_timeout=can_fallback)
            self.last_model = model
            return result
        except LLMError as failure:
            self._remember(model, failure)
            fallback = self._fallback_for(model, failure)
            if fallback is None:
                raise
            logger.warning("%s kullanılamıyor (%s); yedek model %s ile deneniyor.", model, _reason(failure), fallback)
        if RATE_GUARD.is_exhausted(fallback):
            raise self._exhausted_error(fallback)
        try:
            result = self._retry(lambda: op(fallback))
        except LLMError as failure:
            self._remember(fallback, failure)
            raise
        self.last_model = fallback
        return result

    @staticmethod
    def _contents(messages: Sequence[Message]):
        from google.genai import types

        return [
            types.Content(role="model" if role == "assistant" else "user", parts=[types.Part(text=text)])
            for role, text in messages
        ]

    # ------------------------------------------------------------ API
    def stream(
        self, messages: Sequence[Message], *, system: str | None = None, temperature: float | None = None
    ) -> Iterator[str]:
        """Akışlı yanıt. İlk parça gelmeden oluşan geçici hatalar (429/503…) tekrar denenir; akış
        başladıktan sonraki hata tekrar denenmez (kullanıcı yarım metni iki kez görmesin).

        Ana model ilk parçadan önce 503/overloaded/zaman aşımı ile tükenirse yanıt fast_model'den akar.
        """
        from google.genai import types

        config = types.GenerateContentConfig(
            system_instruction=system,
            temperature=self.temperature if temperature is None else temperature,
        )
        contents = self._contents(messages)
        state = {"started": False}
        model = self._route(self.model)
        if RATE_GUARD.is_exhausted(model):
            raise self._exhausted_error(model)
        try:
            yield from self._stream_model(model, contents, config, state)
            self.last_model = model
            return
        except LLMError as failure:
            self._remember(model, failure)
            fallback = None if state["started"] else self._fallback_for(model, failure)
            if fallback is None:
                raise
            logger.warning("%s akışı kullanılamıyor (%s); yedek model %s ile deneniyor.", model,
                           _reason(failure), fallback)
        if RATE_GUARD.is_exhausted(fallback):
            raise self._exhausted_error(fallback)
        try:
            yield from self._stream_model(fallback, contents, config, state)
        except LLMError as failure:
            self._remember(fallback, failure)
            raise
        self.last_model = fallback

    def _stream_model(self, model: str, contents, config, state: dict) -> Iterator[str]:
        from google.genai import errors

        fail_fast = self.fallback_to_fast and model != self.fast_model
        for attempt in range(1, self.retry_attempts + 1):
            RATE_GUARD.acquire()
            try:
                for chunk in self._client.models.generate_content_stream(
                    model=model, contents=contents, config=config
                ):
                    if chunk.text:
                        state["started"] = True
                        yield chunk.text
                return
            except Exception as exc:
                if not _is_llm_failure(exc, errors.APIError):
                    raise _unexpected(exc, "Yanıt üretilemedi") from exc
                failure = _classify(exc, "Yanıt üretilemedi")
            delay = backoff_delay(attempt, self.retry_base_delay)
            if failure.code == 429 and failure.retryable:
                RATE_GUARD.note_rate_limited(delay)
            if (state["started"] or not failure.retryable or attempt == self.retry_attempts
                    or (failure.timed_out and fail_fast)):
                raise failure
            logger.warning("LLM akışı geçici hata (%s), %.1fs sonra tekrar…", failure.code, delay)
            time.sleep(delay)

    def generate_json(self, prompt: str, schema: type[M], *, system: str | None = None, fast: bool = True) -> M:
        from google.genai import types

        config = types.GenerateContentConfig(
            system_instruction=system,
            temperature=0.0,
            response_mime_type="application/json",
            response_schema=schema,
        )
        # SDK isteği kuramazsa (ör. desteklenmeyen şema alanı) `call_with_retry` bunu tekrar denenmeyen LLMError'a
        # çevirir; çağıranlar sezgisel yedeğe düşer (yeniden yazma/rerank/öneri/Denetçi sohbeti çökertmez)
        response = self._call_with_fallback(
            lambda model: self._client.models.generate_content(model=model, contents=prompt, config=config),
            self.fast_model if fast else self.model,
        )
        try:
            return schema.model_validate_json(response.text or "")
        except ValueError as exc:
            raise LLMError(f"Model geçersiz JSON döndürdü: {exc}") from exc
