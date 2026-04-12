import time


class FPSCounter:
    def __init__(self, smoothing: int = 30):
        self._smoothing = smoothing
        self._times = []
        self._last = time.perf_counter()

    def tick(self) -> float:
        now = time.perf_counter()
        self._times.append(now - self._last)
        self._last = now
        if len(self._times) > self._smoothing:
            self._times.pop(0)
        avg_dt = sum(self._times) / len(self._times)
        return 1.0 / avg_dt if avg_dt > 0 else 0.0
