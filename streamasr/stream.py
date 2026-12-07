"""Chunked streaming loop around any transcriber.

A transcriber is a callable (audio: float32 ndarray at 16 kHz, prompt: str)
-> list[Word] with times relative to the start of `audio`.
"""
import time

import numpy as np

from streamasr.agreement import LocalAgreement, Word

SR = 16_000


class StreamingASR:
    def __init__(self, transcriber, chunk_s=1.0, max_buffer_s=15.0, agree_n=2):
        self.transcribe = transcriber
        self.chunk = int(chunk_s * SR)
        self.max_buffer = max_buffer_s
        self.agree_n = agree_n

    def run(self, audio: np.ndarray, realtime=True):
        """Simulate a live stream over `audio`.

        Returns (committed words, events) where each event records when a
        word was committed on a simulated wall clock. The clock moves at
        audio speed, and any time the model is slower than the audio, the
        backlog carries over to the next chunk.
        """
        policy = LocalAgreement(self.agree_n)
        buf_start = 0.0  # stream time of buffer[0]
        buf = np.zeros(0, dtype=np.float32)
        clock = 0.0
        events = []
        compute = []

        for pos in range(0, len(audio), self.chunk):
            piece = audio[pos : pos + self.chunk]
            buf = np.concatenate([buf, piece])
            audio_time = (pos + len(piece)) / SR
            clock = max(clock, audio_time) if realtime else clock

            prompt = " ".join(w.text.strip() for w in policy.committed[-30:])
            t0 = time.perf_counter()
            hyp = self.transcribe(buf, prompt)
            dt = time.perf_counter() - t0
            compute.append(dt)
            clock += dt

            hyp = [Word(w.text, w.start + buf_start, w.end + buf_start) for w in hyp]
            for w in policy.update(hyp):
                events.append({"word": w.text, "word_end": w.end, "committed_at": clock})

            # trim the buffer at the last committed word once it gets long,
            # otherwise every chunk re-decodes the whole utterance
            if (len(buf) / SR) > self.max_buffer and policy.committed:
                cut = policy.committed[-1].end - buf_start
                if cut > 0:
                    buf = buf[int(cut * SR) :]
                    buf_start += cut

        for w in policy.flush():
            events.append({"word": w.text, "word_end": w.end, "committed_at": clock})

        return policy.committed, events, compute
