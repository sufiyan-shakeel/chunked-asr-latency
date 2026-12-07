"""Latency and WER of chunked streaming Whisper on accented English.

Uses EdAcc (Edinburgh International Accents of English Corpus) from the
Hugging Face hub. Results are written per utterance so they can be grouped
by the speaker's L1 afterwards.

    python bench.py --model small.en --chunk 1.0 --limit 200 --out results/small_1s.csv
"""
import argparse
import csv
import os

import numpy as np
from datasets import Audio, load_dataset

from streamasr.stream import StreamingASR
from streamasr.whisper import FasterWhisper


def word_errors(ref, hyp):
    r, h = ref.lower().split(), hyp.lower().split()
    prev = list(range(len(h) + 1))
    for i, a in enumerate(r, 1):
        cur = [i]
        for j, b in enumerate(h, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (a != b)))
        prev = cur
    return prev[-1], len(r)


def clean(t):
    return " ".join("".join(c if c.isalnum() or c in " '" else " " for c in t).split())


def main():
    parser = argparse.ArgumentParser(description="Streaming Whisper latency/WER on EdAcc")
    parser.add_argument("--model", default="small.en")
    parser.add_argument("--chunk", type=float, default=1.0)
    parser.add_argument("--agree", type=int, default=2)
    parser.add_argument("--limit", type=int, default=200)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--out", default="results/run.csv")
    args = parser.parse_args()

    ds = load_dataset("edinburghcstr/edacc", split="test").cast_column("audio", Audio(sampling_rate=16_000))
    ds = ds.filter(lambda r: 3.0 < len(r["audio"]["array"]) / 16_000 < 30.0).select(range(args.limit))

    asr = StreamingASR(FasterWhisper(args.model, device=args.device), chunk_s=args.chunk, agree_n=args.agree)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    rows = []
    for ex in ds:
        audio = np.asarray(ex["audio"]["array"], dtype=np.float32)
        words, events, compute = asr.run(audio)
        hyp = clean(" ".join(w.text for w in words))
        errs, n = word_errors(clean(ex["text"]), hyp)
        lat = [e["committed_at"] - e["word_end"] for e in events]
        rows.append({
            "l1": ex.get("l1", ""),
            "accent": ex.get("accent", ""),
            "dur_s": round(len(audio) / 16_000, 2),
            "errors": errs,
            "ref_words": n,
            "lat_p50": round(float(np.median(lat)), 3) if lat else "",
            "lat_p90": round(float(np.percentile(lat, 90)), 3) if lat else "",
            "rtf": round(sum(compute) / (len(audio) / 16_000), 3),
        })

    cols = list(rows[0].keys())
    with open(args.out, "w", newline="") as fh:
        out = csv.writer(fh)
        out.writerow(cols)
        for r in rows:
            out.writerow([r[c] for c in cols])

    tot_e = sum(r["errors"] for r in rows)
    tot_n = sum(r["ref_words"] for r in rows)
    p50 = np.median([r["lat_p50"] for r in rows if r["lat_p50"] != ""])
    print(f"{len(rows)} utterances  WER {tot_e / tot_n:.3f}  median commit latency {p50:.2f}s")


if __name__ == "__main__":
    main()
