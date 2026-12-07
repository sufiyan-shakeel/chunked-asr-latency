# chunked-asr-latency

Code from my MSc dissertation at the University of Strathclyde (2026): *streaming speech recognition for accented English on a single GPU*.

## Overview

Whisper only works on complete audio segments. A common way to stream it is to re-transcribe a growing buffer every chunk and only output words that consecutive runs agree on (LocalAgreement, from Macháček et al., 2023). The dissertation asked two questions:

1. How much latency does that add, as a function of chunk size and model size, on one consumer-class GPU?
2. Does the error rate degrade evenly across accents, or do some speaker groups pay more for streaming than others?

This repository is the measurement harness. It does not include the write-up.

## Layout

```
streamasr/agreement.py   LocalAgreement-n commit policy
streamasr/stream.py      chunk loop with a simulated wall clock and buffer trimming
streamasr/whisper.py     faster-whisper wrapper returning word timestamps
bench.py                 runs a model/chunk setting over EdAcc and writes one CSV row per utterance
tests/test_stream.py     policy and loop tests with a fake transcriber (no model needed)
```

## Method

- Audio is fed in fixed chunks (0.5, 1 and 2 s in the dissertation). After each chunk the whole buffer is decoded with the committed text as the prompt.
- A word is committed when the last n hypotheses (n=2 by default) agree on it.
- The simulated clock advances at audio speed and also by the actual decode time, so a model that is slower than real time builds up a backlog the way it would live.
- **Commit latency** for a word is the clock time at commit minus the word's end time in the audio. Reported per utterance as p50 and p90.
- Once the buffer passes 15 s it is cut at the end of the last committed word.
- WER is computed after stripping punctuation and lower-casing. EdAcc's `l1` field is kept on each row for grouping.

## Running

```
pip install -r requirements.txt
python -m unittest discover tests
python bench.py --model small.en --chunk 1.0 --limit 200 --out results/small_1s.csv
```

EdAcc is downloaded from the Hugging Face hub on first run. Needs a CUDA GPU for anything bigger than `base.en`; pass `--device cpu` to try it without one.

## Limitations

- Word timestamps from Whisper are approximate, which puts some noise on per-word latency.
- No VAD in front of the model, so long silences are decoded too.
- EdAcc conversations are split into utterances by the dataset; a live system would have to find those boundaries itself.
