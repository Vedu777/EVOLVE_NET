"""Rate limit for live progress posts."""
import time


class Throttle:
    def __init__(self, interval_seconds=2.0, clock=time.monotonic):
        self.interval, self.clock, self.last = float(interval_seconds), clock, None

    def ready(self):
        now = self.clock()
        if self.last is not None and now - self.last < self.interval:
            return False
        self.last = now
        return True
