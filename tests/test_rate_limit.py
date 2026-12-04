"""429 (istek sınırı) koruması: süreç genelinde RPM tavanı ve 429 sonrası ortak soğuma, "Bunu mu sormak
istediniz?" önerisinde akıllı model atlama ve vitrinde ardışık sorular arası bekleme."""

from __future__ import annotations

import time

import pytest

import src.llm as llm_mod
from src.local_engine import GEMINI_MODE, LocalWorkspace
from src.rate_guard import RATE_GUARD, RateGuard
from src.suggestions import QuerySuggester
from tests.test_query_suggestion import FakeSuggestLLM, _hint, _reply, ws  # noqa: F401 — fikstür
from tests.test_robustness import _APIError, _llm, fake_genai  # noqa: F401 — fikstür


class FakeClock:
    def __init__(self) -> None:
        self.t = 1000.0
        self.slept: list[float] = []

    def __call__(self) -> float:
        return self.t

    def sleep(self, d: float) -> None:
        self.slept.append(d)
        self.t += d


# ====================================================================== RateGuard
def test_rpm_cap_waits_for_window_slot():
    c = FakeClock()
    g = RateGuard(2, max_wait=120.0, clock=c, sleep=c.sleep)
    assert g.acquire() == 0 and g.acquire() == 0
    c.t += 10
    assert g.acquire() == pytest.approx(50.0)  # ilk çağrı 60 sn pencereden çıkana kadar
    assert c.slept == [pytest.approx(50.0)]


def test_rpm_wait_is_capped():
    c = FakeClock()
    g = RateGuard(1, max_wait=5.0, clock=c, sleep=c.sleep)
    g.acquire()
    assert g.acquire() == pytest.approx(5.0)  # sonsuz bekleme yok; sınırda yine gönderilir


def test_disabled_cap_never_waits():
    c = FakeClock()
    g = RateGuard(0, clock=c, sleep=c.sleep)
    assert all(g.acquire() == 0 for _ in range(500))


def test_cooldown_after_429_is_shared():
    c = FakeClock()
    g = RateGuard(0, clock=c, sleep=c.sleep)
    g.note_rate_limited(4.0)
    assert g.in_cooldown() and g.cooldown_remaining() == pytest.approx(4.0)
    assert g.acquire() == pytest.approx(4.0) and not g.in_cooldown()
    g.note_rate_limited(0.0)  # temel gecikme 0 (testler) → soğuma yok
    assert not g.in_cooldown() and g.limited_count == 2
    g.note_rate_limited(1000.0)
    assert g.cooldown_remaining() == pytest.approx(60.0)  # en çok 60 sn


def test_configure_only_tightens():
    g = RateGuard(0)
    g.configure(30)
    g.configure(0)
    g.configure(60)
    assert g.max_rpm == 30
    g.configure(12)
    assert g.max_rpm == 12


# ====================================================================== Gemini entegrasyonu
def test_gemini_429_starts_shared_cooldown(fake_genai, monkeypatch):
    monkeypatch.setattr(llm_mod.time, "sleep", lambda d: None)
    monkeypatch.setattr(RATE_GUARD, "sleep", lambda d: None)
    llm, calls = _llm([[_APIError(429)], ["Merhaba"]])
    llm.retry_base_delay = 1.0
    assert "".join(llm.stream([("user", "soru")])) == "Merhaba"
    assert calls["stream"] == 2 and RATE_GUARD.limited_count == 1 and RATE_GUARD.in_cooldown()


def test_gemini_llm_configures_rpm_cap(fake_genai):
    from src.llm import GeminiLLM

    GeminiLLM("test-key", max_rpm=12)
    assert RATE_GUARD.max_rpm == 12


def test_rpm_cap_applies_to_every_gemini_call(fake_genai, monkeypatch):
    c = FakeClock()
    monkeypatch.setattr(RATE_GUARD, "clock", c)
    monkeypatch.setattr(RATE_GUARD, "sleep", c.sleep)
    RATE_GUARD.max_rpm = 2
    monkeypatch.setattr(RATE_GUARD, "max_wait", 120.0)
    llm, _ = _llm([["a"], ["b"], ["c"]])
    for _ in range(3):
        list(llm.stream([("user", "soru")]))
    assert c.slept and c.slept[0] == pytest.approx(60.0)


# ====================================================================== öneride akıllı atlama
LONG_TYPO = "Fazla mesay ücreti normal saatlik ücretin yüzde kaçı olarak hesaplanır ve ne zaman ödenir?"


def test_long_corporate_question_skips_model(ws):  # noqa: F811
    llm = FakeSuggestLLM(_reply("olmamalı"))
    out = QuerySuggester(llm).suggest(LONG_TYPO, _hint(ws))
    assert not llm.calls and out.method == "heuristic:long"
    assert out.has_suggestion and "mesai" in out.suggested_query  # yazım düzeltmesi yine yapılır


def test_similar_question_within_10_seconds_skips_model(ws):  # noqa: F811
    c = FakeClock()
    llm = FakeSuggestLLM(_reply("Yıllık izin kaç gündür?"))
    sug = QuerySuggester(llm, clock=c)
    sug.suggest("izn", _hint(ws), scope=("t",))
    second = sug.suggest("izn ne", _hint(ws), scope=("t",))
    assert len(llm.calls) == 1 and second.method == "heuristic:recent"
    assert sug.suggest("izn ne", _hint(ws), scope=("başka",)).method == "llm"  # kapsam ayrı
    c.t += 11
    assert sug.suggest("izn hakkı", _hint(ws), scope=("t",)).method == "llm"  # süre geçti
    assert len(llm.calls) == 3


def test_cooldown_skips_model_and_is_not_cached(ws):  # noqa: F811
    llm = FakeSuggestLLM(_reply("Yıllık izin kaç gündür?"))
    sug = QuerySuggester(llm)
    RATE_GUARD.note_rate_limited(30.0)
    assert sug.suggest("izn", _hint(ws)).method == "heuristic:throttled" and not llm.calls
    RATE_GUARD.reset()
    assert sug.suggest("izn", _hint(ws)).method == "llm" and len(llm.calls) == 1


# ====================================================================== vitrin: ardışık soru temposu
@pytest.fixture
def app_test(monkeypatch):
    st_testing = pytest.importorskip("streamlit.testing.v1")
    try:
        import pyarrow  # noqa: F401
    except ImportError:
        import streamlit.dataframe_util as du

        monkeypatch.setattr(du, "convert_anything_to_arrow_bytes", lambda *a, **k: b"")
    from pathlib import Path

    at = st_testing.AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=90)
    at.session_state["stream_delay"] = 0.0
    at.session_state["demo_delay"] = 0.0
    return at.run()


def test_gemini_mode_paces_consecutive_questions(app_test):
    at = app_test
    ws = at.session_state["workspaces"]["Örnek Holding A.Ş."]
    ws.mode = GEMINI_MODE  # motor çevrimdışı kalır; yalnızca tempo kuralı Gemini moduna göre çalışır
    at.session_state["llm_min_gap"] = 0.6
    t0 = time.monotonic()
    at.button(key="sample_0").click().run()
    at.chat_input[0].set_value("Fazla mesai ücreti nasıl hesaplanır?").run()
    assert not at.exception, at.exception
    assert time.monotonic() - t0 >= 0.6
    assert len(at.session_state["chats"]["Örnek Holding A.Ş."]) == 4


def test_offline_mode_is_not_paced(app_test):
    at = app_test
    at.session_state["llm_min_gap"] = 5.0
    t0 = time.monotonic()
    at.button(key="sample_0").click().run()
    at.chat_input[0].set_value("Fazla mesai ücreti nasıl hesaplanır?").run()
    assert not at.exception, at.exception
    assert time.monotonic() - t0 < 5.0


# ====================================================================== günlük kota (ücretsiz katman)
DAILY_429 = (
    "429 RESOURCE_EXHAUSTED. {'error': {'code': 429, 'message': 'You exceeded your current quota... Generate content "
    "requests per day limit exceeded on Free Tier.', 'details': [{'quotaId': "
    "'GenerateRequestsPerDayPerProjectPerModel-FreeTier'}, {'@type': 'type.googleapis.com/google.rpc.RetryInfo', "
    "'retryDelay': '75188s'}]}}"
)


def test_quota_details_parsing():
    from src.llm import quota_details

    assert quota_details(DAILY_429) == (True, 75188.0)
    assert quota_details("429 RESOURCE_EXHAUSTED {'retryDelay': '12s'} per minute") == (False, 12.0)
    assert quota_details("429 Too Many Requests") == (False, None)
    assert quota_details("{'retryDelay': '3600s'}")[0] is True  # çok uzun bekleme = günlük kota sayılır


def test_daily_quota_on_main_model_falls_back_to_fast_without_retries(fake_genai):
    llm, calls = _llm([[_APIError(429, DAILY_429)], ["Yedek", " yanıt"]])
    assert "".join(llm.stream([("user", "soru")])) == "Yedek yanıt"
    assert calls["stream"] == 2  # ana modelde tekrar deneme yok, doğrudan yedek
    assert calls["models"][0] != calls["models"][1] and llm.last_model == calls["models"][1]
    assert RATE_GUARD.limited_count == 0 and not RATE_GUARD.in_cooldown()  # diğer modeller beklemez


def test_daily_quota_on_both_models_fails_fast_with_turkish_message(fake_genai):
    from src.llm import DAILY_QUOTA_MESSAGE, LLMError

    llm, calls = _llm([[_APIError(429, DAILY_429)], [_APIError(429, DAILY_429)]])
    with pytest.raises(LLMError) as info:
        list(llm.stream([("user", "soru")]))
    err = info.value
    assert calls["stream"] == 2 and err.quota_exhausted and not err.retryable
    assert err.user_message == DAILY_QUOTA_MESSAGE and err.retry_after == 75188.0
    assert "RESOURCE_EXHAUSTED" not in err.user_message


def test_daily_quota_in_structured_calls_falls_back(fake_genai):
    from src.llm import StructuredOutput

    class Out(StructuredOutput):
        ok: bool

    llm, calls = _llm([_APIError(429, DAILY_429), '{"ok": true}'])
    assert llm.generate_json("p", Out, fast=False).ok is True
    assert calls["json"] == 2 and calls["models"][0] != calls["models"][1]


# ====================================================================== dolu kotayı hatırlama
def test_exhausted_main_model_is_skipped_on_next_calls(fake_genai):
    llm, calls = _llm([[_APIError(429, DAILY_429)], ["bir"], ["iki"], ["üç"]])
    main, fast = llm.model, llm.fast_model
    for expected in ("bir", "iki", "üç"):
        assert "".join(llm.stream([("user", "soru")])) == expected
    assert calls["models"] == [main, fast, fast, fast]  # ana model yalnızca bir kez denendi
    assert RATE_GUARD.is_exhausted(main) and not RATE_GUARD.is_exhausted(fast)


def test_both_models_exhausted_fail_without_api_calls(fake_genai):
    from src.llm import DAILY_QUOTA_MESSAGE, LLMError

    llm, calls = _llm([[_APIError(429, DAILY_429)], [_APIError(429, DAILY_429)], ["olmamalı"]])
    with pytest.raises(LLMError):
        list(llm.stream([("user", "soru")]))
    with pytest.raises(LLMError) as info:
        list(llm.stream([("user", "soru")]))
    assert calls["stream"] == 2  # ikinci soru Google'a hiç gitmedi
    assert info.value.quota_exhausted and info.value.user_message == DAILY_QUOTA_MESSAGE


def test_exhausted_memory_expires_with_provider_delay(fake_genai, monkeypatch):
    c = FakeClock()
    monkeypatch.setattr(RATE_GUARD, "clock", c)
    llm, calls = _llm([[_APIError(429, DAILY_429.replace("75188s", "120s"))], ["yedek"], ["ana"]])
    main = llm.model
    "".join(llm.stream([("user", "soru")]))
    assert RATE_GUARD.is_exhausted(main) and RATE_GUARD.exhausted_remaining(main) == pytest.approx(120.0)
    c.t += 121
    assert "".join(llm.stream([("user", "soru")])) == "ana" and calls["models"][-1] == main


def test_exhausted_memory_defaults_and_caps():
    c = FakeClock()
    g = RateGuard(clock=c, sleep=c.sleep)
    g.mark_exhausted("m", None)
    assert g.exhausted_remaining("m") == pytest.approx(3600.0)
    g.mark_exhausted("m", 10 * 24 * 3600)
    assert g.exhausted_remaining("m") == pytest.approx(24 * 3600.0)
    g.reset()
    assert not g.is_exhausted("m")


# ====================================================================== embedding RPM tavanına girmez
def test_embedding_calls_bypass_rpm_cap(fake_genai, monkeypatch):
    from src.llm import call_with_retry

    c = FakeClock()
    monkeypatch.setattr(RATE_GUARD, "clock", c)
    monkeypatch.setattr(RATE_GUARD, "sleep", c.sleep)
    RATE_GUARD.max_rpm = 1
    for _ in range(5):
        call_with_retry(lambda: "vektör", what="Embedding API", rate_limited=False)
    assert c.slept == []  # tavan dolu olsa da embedding beklemedi
    call_with_retry(lambda: "ok", what="LLM")
    call_with_retry(lambda: "ok", what="LLM")
    assert c.slept  # sohbet modeli çağrıları tavana tabi
