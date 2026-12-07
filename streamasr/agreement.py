"""LocalAgreement-n commit policy.

Whisper is not a streaming model, so we re-run it on a growing audio
buffer and only emit ("commit") words that the last n hypotheses agree
on. This is the policy from Macháček et al. (2023), "Turning Whisper into
Real-Time Transcription System", reimplemented here for the dissertation.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class Word:
    text: str
    start: float  # seconds, absolute stream time
    end: float

    def key(self):
        return self.text.strip().lower().strip(".,?!")


class LocalAgreement:
    def __init__(self, n: int = 2):
        if n < 2:
            raise ValueError("n must be at least 2")
        self.n = n
        self.history: list[list[Word]] = []
        self.committed: list[Word] = []

    def _uncommitted(self, hyp: list[Word]) -> list[Word]:
        # drop words that end before the last committed word, they belong
        # to audio we already emitted
        if not self.committed:
            return hyp
        cut = self.committed[-1].end - 0.1
        return [w for w in hyp if w.start > cut]

    def update(self, hyp: list[Word]) -> list[Word]:
        """Feed a new hypothesis, get back the newly committed words."""
        self.history.append(self._uncommitted(hyp))
        self.history = self.history[-self.n :]
        if len(self.history) < self.n:
            return []
        new = []
        for words in zip(*self.history):
            if len({w.key() for w in words}) != 1:
                break
            new.append(words[-1])  # latest timestamps are usually the best
        self.committed += new
        for i, h in enumerate(self.history):
            self.history[i] = h[len(new) :]
        return new

    def flush(self) -> list[Word]:
        """End of stream: commit whatever the last hypothesis says."""
        rest = self.history[-1] if self.history else []
        self.committed += rest
        self.history = []
        return rest
