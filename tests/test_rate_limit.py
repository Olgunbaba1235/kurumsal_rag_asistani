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
