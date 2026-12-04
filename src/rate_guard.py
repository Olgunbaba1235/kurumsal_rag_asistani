"""Süreç genelinde LLM istek hızı koruması (429 önleme).

İki mekanizma, tüm LLM/embedding çağrılarının ortak geçiş noktasında (``call_with_retry`` ve akış döngüsü)
uygulanır:

1. **Dakikalık tavan (``LLM_MAX_RPM``)**: son 60 sn'deki istek sayısı tavana ulaştıysa yeni istek, pencereden bir
   slot boşalana kadar bekler (en çok ``max_wait`` sn; sonra yine gönderilir — sonsuz bekleme yok). 0 = kapalı.
2. **429 soğuma süresi**: herhangi bir çağrı 429 aldığında tüm iş parçacıkları için ortak bir soğuma başlar.
   Böylece aynı anda çalışan öneri / yeniden yazma / yanıt / Denetçi çağrıları sınırı birlikte dövmez; isteğe
   bağlı yardımcılar (``in_cooldown``) soğuma sırasında modeli hiç çağırmaz.

Saat ve uyku işlevleri enjekte edilebilir (testler gerçek zaman beklemez).
"""

from __future__ import annotations

import threading
import time
from collections import deque
from collections.abc import Callable

WINDOW_SECONDS = 60.0
DEFAULT_COOLDOWN = 5.0
MAX_COOLDOWN = 60.0
DEFAULT_EXHAUSTED_SECONDS = 3600.0
MAX_EXHAUSTED_SECONDS = 24 * 3600.0


class RateGuard:
    def __init__(
        self,
        max_rpm: int = 0,
        *,
        max_wait: float = 20.0,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ):
        self.max_rpm = max(0, int(max_rpm))
        self.max_wait = max_wait
        self.clock = clock
        self.sleep = sleep
        self._calls: deque[float] = deque()
        self._cooldown_until = 0.0
        self._exhausted: dict[str, float] = {}  # model → günlük kotanın yenileneceği an (monotonic)
        self.limited_count = 0  # alınan 429 sayısı (gözlem)
        self._lock = threading.Lock()

    def configure(self, max_rpm: int | None) -> None:
        """Tavanı değiştirir (yalnızca daha sıkı veya ilk kez; birden çok istemci aynı süreçte yaşar)."""
        if max_rpm is None:
            return
        rpm = max(0, int(max_rpm))
        with self._lock:
            if rpm and (self.max_rpm == 0 or rpm < self.max_rpm):
                self.max_rpm = rpm

    # ------------------------------------------------------------ çağrı öncesi
    def _wait_needed(self, now: float) -> float:
        while self._calls and now - self._calls[0] >= WINDOW_SECONDS:
            self._calls.popleft()
        wait = max(0.0, self._cooldown_until - now)
        if self.max_rpm and len(self._calls) >= self.max_rpm:
            wait = max(wait, WINDOW_SECONDS - (now - self._calls[0]))
        return wait

    def acquire(self) -> float:
        """Gerekirse bekler, sonra slotu kaydeder. Toplam beklenen süreyi döndürür."""
        waited = 0.0
        while True:
            with self._lock:
                need = self._wait_needed(self.clock())
                if need <= 0 or waited >= self.max_wait:
                    self._calls.append(self.clock())
                    return waited
            step = min(need, self.max_wait - waited)
            self.sleep(step)
            waited += step

    # ------------------------------------------------------------ 429 sonrası
    def note_rate_limited(self, delay: float | None = None) -> None:
        """429 alındı: ``delay`` sn boyunca (None → varsayılan 5 sn; en çok 60 sn) tüm çağrılar bekler."""
        delay = DEFAULT_COOLDOWN if delay is None else min(MAX_COOLDOWN, max(0.0, delay))
        with self._lock:
            self.limited_count += 1
            self._cooldown_until = max(self._cooldown_until, self.clock() + delay)

    def in_cooldown(self) -> bool:
        with self._lock:
            return self.clock() < self._cooldown_until

    def cooldown_remaining(self) -> float:
        with self._lock:
            return max(0.0, self._cooldown_until - self.clock())

    # ------------------------------------------------------------ günlük kota hafızası (model başına)
    def mark_exhausted(self, model: str, retry_after: float | None) -> None:
        """Modelin günlük kotası doldu: sağlayıcının verdiği süre (yoksa 1 sa, en çok 24 sa) boyunca o model
        hiç çağrılmaz; çağıran doğrudan yedek modele geçer."""
        seconds = min(MAX_EXHAUSTED_SECONDS, retry_after if retry_after and retry_after > 0 else DEFAULT_EXHAUSTED_SECONDS)
        with self._lock:
            self._exhausted[model] = self.clock() + seconds

    def is_exhausted(self, model: str) -> bool:
        with self._lock:
            until = self._exhausted.get(model)
            if until is None:
                return False
            if self.clock() >= until:
                del self._exhausted[model]
                return False
            return True

    def exhausted_remaining(self, model: str) -> float:
        with self._lock:
            return max(0.0, self._exhausted.get(model, 0.0) - self.clock())

    def reset(self) -> None:
        with self._lock:
            self._calls.clear()
            self._cooldown_until = 0.0
            self.limited_count = 0
            self._exhausted.clear()


# Süreç genelinde tek koruyucu: vitrinde tüm oturumlar, API'de tüm istekler aynı Gemini kotasını paylaşır
RATE_GUARD = RateGuard()
