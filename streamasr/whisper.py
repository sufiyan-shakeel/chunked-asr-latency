from faster_whisper import WhisperModel

from streamasr.agreement import Word


class FasterWhisper:
    def __init__(self, size="small.en", device="cuda", compute_type="float16", beam=1):
        self.model = WhisperModel(size, device=device, compute_type=compute_type)
        self.beam = beam

    def __call__(self, audio, prompt=""):
        segments, _ = self.model.transcribe(
            audio,
            language="en",
            beam_size=self.beam,
            initial_prompt=prompt or None,
            word_timestamps=True,
            condition_on_previous_text=False,
            vad_filter=False,
        )
        return [Word(w.word, w.start, w.end) for s in segments for w in (s.words or [])]
