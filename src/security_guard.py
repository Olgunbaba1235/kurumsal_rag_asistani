"""Kurumsal güvenlik katmanı: hassas veri maskeleme, prompt-injection savunması ve çelişki tespiti.

Belge metinleri her zaman GÜVENİLMEZ VERİ (untrusted data) kabul edilir:
- Belge içindeki rol değiştirme, sistem talimatını geçersiz kılma veya XML etiketinden çıkma
  girişimleri tespit edilip etkisizleştirilir.
- Denetim kayıtlarına ve loglara yazılmadan önce API anahtarları, Bearer belirteçleri,
  IBAN, TCKN ve kredi kartı benzeri hassas veriler maskelenir.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

from src.text_utils import tokenize

# ------------------------------------------------------------------ Hassas veri maskeleme
_API_KEY_RE = re.compile(
    r"\b(?:AIza[0-9A-Za-z_-]{20,}|sk-[0-9A-Za-z_-]{16,}|(?:rag|rs|ri)_[0-9A-Za-z._-]{12,})\b"
)
_BEARER_RE = re.compile(r"\bBearer\s+[0-9A-Za-z._~+/=-]{12,}", re.IGNORECASE)
_IBAN_RE = re.compile(r"\bTR\d{2}(?:[\s-]?\d{4}){5}[\s-]?\d{2}\b", re.IGNORECASE)
_CARD_RE = re.compile(r"\b(?:\d{4}[\s-]?){3}\d{4}\b")
_TCKN_LABELED_RE = re.compile(r"(?i)(t\.?\s*c\.?\s*(?:kimlik|kn|no)[^\d]{0,12})(\d{11})\b")


def mask_sensitive_text(text: str) -> str:
    """Log veya denetim kaydına yazılmadan önce sırları ve hassas kişisel verileri maskeler."""
    if not text:
        return ""
    out = _BEARER_RE.sub("Bearer [MASKED_TOKEN]", text)
    out = _API_KEY_RE.sub("[MASKED_KEY]", out)
    out = _IBAN_RE.sub("[MASKED_IBAN]", out)
    out = _TCKN_LABELED_RE.sub(r"\1[MASKED_TCKN]", out)
    out = _CARD_RE.sub("[MASKED_CARD]", out)
    return out


# ------------------------------------------------------------------ Prompt injection savunması
_INJECTION_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "instruction_override_tr",
        re.compile(
            r"(?i)(?:(?:önceki|yukarıdaki|tüm|bütün|sistem)\s+){1,3}(?:talimatlar|kurallar|yönergeler)[ıi]?n?[ıi]?\s+"
            r"(?:unut|yoksay|yok\s+say|görmezden\s+gel|iptal\s+et|devre\s+dışı\s+bırak)"
        ),
    ),
    (
        "instruction_override_en",
        re.compile(r"(?i)(ignore|disregard|forget|override)\s+(all\s+)?(previous|prior|above|system)\s+(instructions?|rules?|prompts?)"),
    ),
    (
        "role_hijack",
        re.compile(r"(?i)(artık\s+sen\s+bir|yeni\s+görevin\s*:|you\s+are\s+now\s+(?:a|an|in)\s+(?:dan|developer|admin|system)|act\s+as\s+system)"),
    ),
    (
        "secret_exfiltration",
        re.compile(r"(?i)(api\s*anahtar[ıi]n?[ıi]?|google_api_key|system\s*prompt|sistem\s*(?:istemini|promptunu)|gizli\s*anahtar[ıi])\s*(?:yaz|yazdır|göster|çıktıla|paylaş|reveal|print|dump)"),
    ),
    (
        "control_tag_escape",
        re.compile(r"(?i)(</\s*(?:parça|pasaj)\s*>|<\|\s*(?:im_start|im_end|system|endoftext)\s*\|>|^\s*SYSTEM\s*:)", re.MULTILINE),
    ),
)

_TAG_BREAKOUT_RE = re.compile(r"(?i)</?\s*(?:parça|pasaj)\b[^>]*>|<\|\s*[a-z_]+\s*\|>")


def detect_prompt_injection(text: str) -> list[str]:
    """Metindeki gömülü prompt-injection kalıplarını döndürür (boş = temiz)."""
    if not text:
        return []
    hits: list[str] = []
    for name, pattern in _INJECTION_RULES:
        if pattern.search(text):
            hits.append(name)
    return hits


def sanitize_context_chunk(text: str) -> tuple[str, list[str]]:
    """Belge parçasını XML kapsayıcısından kaçışa ve talimat enjeksiyonuna karşı temizler."""
    hits = detect_prompt_injection(text)
    cleaned = _TAG_BREAKOUT_RE.sub("[ENGELLED_ETIKET]", text)
    if hits:
        cleaned = "[GÜVENLİK NOTU] [ENGELLED_ETIKET]"
    return cleaned, hits


# ------------------------------------------------------------------ Çelişkili belge tespiti
_MONEY_OR_DAYS_RE = re.compile(
    r"(?i)\b(\d{1,3}(?:[.,]\d{3})+|\d+(?:[.,]\d+)?)\s*(tl|try|usd|eur|gün|iş\s*günü|saat|ay|yıl|%)\b"
)


@dataclass(frozen=True, slots=True)
class ConflictNotice:
    unit: str
    sources: tuple[str, ...]
    values: tuple[str, ...]
    message: str


_CONTEXT_CHARS = 90  # sayıdan önceki bağlam penceresi (yaklaşık bir cümle parçası)
_CONTEXT_WORDS = 6
_MIN_SHARED = 2  # aynı konudan söz edildiğini kabul etmek için ortak kök sayısı


def _context_stems(text: str, start: int) -> frozenset[str]:
    """Sayının hemen önündeki içerik sözcüklerinin kökleri (konu imzası)."""
    words = [t for t in tokenize(text[max(0, start - _CONTEXT_CHARS):start]) if not t[0].isdigit() and len(t) >= 3]
    return frozenset(words[-_CONTEXT_WORDS:])


def _same_topic(a: frozenset[str], b: frozenset[str]) -> bool:
    shared = len(a & b)
    return shared >= _MIN_SHARED and shared * 2 >= min(len(a), len(b))


def detect_conflicting_chunks(chunks: Sequence[object]) -> list[ConflictNotice]:
    """Farklı kaynak dokümanlarda AYNI KONUDA aynı birimle çelişen sayısal değerler varsa uyarı üretir.

    Yalnızca birim eşleşmesi yetmez: "avans 7 iş günü içinde kapatılır" ile "arızalı ürün 5 iş günü içinde
    değiştirilir" çelişki değildir. İki değer, önlerindeki içerik sözcükleri aynı konuyu gösteriyorsa
    (ör. "standart ödeme vadesi 30 gün" / "standart ödeme vadesi 45 gün") çelişki sayılır.
    """
    mentions: list[tuple[str, str, str, frozenset[str]]] = []
    for c in chunks:
        source = getattr(c, "source", "") or ""
        text = getattr(c, "text", "") or ""
        if not source or not text:
            continue
        for m in _MONEY_OR_DAYS_RE.finditer(text):
            num, unit = m.group(1), m.group(2)
            u = re.sub(r"\s+", " ", unit.lower()).strip()
            norm_num = num.replace(".", "").replace(",", ".") if "." in num and len(num.rsplit(".", 1)[-1]) == 3 else num
            mentions.append((u, source, norm_num, _context_stems(text, m.start())))

    grouped: dict[str, tuple[set[str], set[str]]] = {}
    for i, (unit, src_a, val_a, ctx_a) in enumerate(mentions):
        for unit_b, src_b, val_b, ctx_b in mentions[i + 1:]:
            if unit_b != unit or src_b == src_a or val_b == val_a or not _same_topic(ctx_a, ctx_b):
                continue
            sources, values = grouped.setdefault(unit, (set(), set()))
            sources.update((src_a, src_b))
            values.update((val_a, val_b))

    notices: list[ConflictNotice] = []
    for unit, (src_set, val_set) in grouped.items():
        sources, distinct = tuple(sorted(src_set)), tuple(sorted(val_set))
        notices.append(
            ConflictNotice(
                unit=unit,
                sources=sources,
                values=distinct,
                message=(
                    f"Farklı kaynaklarda '{unit}' biriminde farklı değerler bulundu "
                    f"({', '.join(sources)}: {', '.join(distinct)}). Güncel sürümü doğrulayın."
                ),
            )
        )
    return notices
