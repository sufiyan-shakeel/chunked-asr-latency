import unittest

import numpy as np

from streamasr.agreement import LocalAgreement, Word
from streamasr.stream import SR, StreamingASR

SCRIPT = [("we", 0.2, 0.4), ("met", 0.5, 0.8), ("at", 0.9, 1.0), ("the", 1.1, 1.2), ("station", 1.3, 1.9),
          ("in", 2.1, 2.2), ("glasgow", 2.3, 2.9)]


def fake_transcriber(audio, prompt=""):
    """The test audio is a ramp where each sample holds its own stream time,
    so the fake can tell which part of the stream it was given (like the
    real model, it only sees the trimmed buffer). Returns words fully inside
    the buffer, with times relative to the buffer, and gets the last word
    wrong when it is close to the edge, the way Whisper often does."""
    t0, t1 = float(audio[0]), float(audio[-1]) + 1 / SR
    out = [Word(t, s - t0, e - t0) for t, s, e in SCRIPT if s >= t0 - 0.05 and e <= t1]
    if out and t1 - (out[-1].end + t0) < 0.3:
        out[-1] = Word(out[-1].text + "x", out[-1].start, out[-1].end)
    return out


class AgreementTest(unittest.TestCase):
    def test_needs_two_matching_hypotheses(self):
        la = LocalAgreement(2)
        self.assertEqual(la.update([Word("hello", 0, 0.5)]), [])
        got = la.update([Word("Hello,", 0, 0.5), Word("there", 0.6, 1.0)])
        self.assertEqual([w.text for w in got], ["Hello,"])

    def test_disagreement_stops_commit(self):
        la = LocalAgreement(2)
        la.update([Word("a", 0, 1), Word("b", 1, 2)])
        got = la.update([Word("a", 0, 1), Word("c", 1, 2)])
        self.assertEqual([w.text for w in got], ["a"])

    def test_flush(self):
        la = LocalAgreement(2)
        la.update([Word("x", 0, 1)])
        self.assertEqual([w.text for w in la.flush()], ["x"])


class StreamTest(unittest.TestCase):
    def test_full_transcript_and_latency(self):
        audio = (np.arange(int(3.5 * SR)) / SR).astype(np.float32)
        words, events, _ = StreamingASR(fake_transcriber, chunk_s=0.5, max_buffer_s=1.5).run(audio)
        self.assertEqual([w.text for w in words], [t for t, _, _ in SCRIPT])
        for e in events:
            self.assertGreaterEqual(e["committed_at"], e["word_end"])


if __name__ == "__main__":
    unittest.main()
