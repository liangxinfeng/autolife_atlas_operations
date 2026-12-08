"""Read the same vendor joint stream as the control centre before handover."""
import time
from .feedback_state import FeedbackNotReady, checked_snapshot


class PoseFeedbackRead:
    def __init__(self, node):
        self.node = node
        self.started = time.monotonic()

    def poll(self):
        try:
            return checked_snapshot(self.node)
        except FeedbackNotReady:
            if time.monotonic() - self.started >= 6.:
                raise
            return None

    def close(self):
        pass
