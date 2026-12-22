"""Paired frame-rate replay of the two cached front-view AUTO20 validation shards."""
import argparse
import csv
import hashlib
import io
from pathlib import Path
import sys
import tarfile
from collections import Counter

import numpy as np
import torch
import auto20

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "deployment/pbl6-vsl-gloss-sentence-flow/slr-m2"),
                str(ROOT / "handoff/auto20-c1-pi4")]
from deployment.m1.common import DEFAULT_BUNDLE
from deployment.m1.live_tcn import LiveTCN, KEYS
from deployment.m1.phase_segmenter import PhaseArms, PhaseSegmenter
from serve_c1_pair import C1Pair

FILES = {"val-front-000000.tar", "val-front-001792.tar"}


def replay(a, fps, pair, label):
    n = len(a["xy"])
    # Repeat the original edge poses for 18 and 25 source frames as in the first replay.
    # Fixed target clock, nearest source index with half ties rounded forward.
    k = np.arange(((n + 43) * fps + 24) // 25)
    timestamps = k / fps
    ids = np.clip((2 * k * 25 + fps) // (2 * fps) - 18, 0, n - 1)
    model, decoder = LiveTCN(), PhaseSegmenter()
    events = []
    for t, j in zip(timestamps, ids):
        ticks = model.push(float(t), {key: a[key][j:j+1] for key in KEYS})
        events.extend(decoder.feed(float(t), PhaseArms([], ticks)))
    events.extend(decoder.finish())
    clips = [e for e in events if e.get("status") == "complete"]
    row = dict(segments=len(clips), incomplete="|".join(
        e["reason"] for e in events if e.get("status") == "incomplete"),
        start="", end="", finalized="", frames="", prediction="", score="", rejection="",
        outcome="miss" if not clips else "multiple")
    if len(clips) != 1:
        return row
    seg = clips[0]
    sel = (timestamps >= seg["start"]) & (timestamps <= seg["end"])
    window = {key: v[ids[sel]] for key, v in a.items()}
    window.update(timestamps=timestamps[sel], frame_indices=np.arange(sel.sum()))
    result = pair.infer_from_arrays(window)
    pred = result.get("top1_id")
    row.update(start=seg["start"], end=seg["end"], finalized=seg["finalized_at"],
               frames=sel.sum(), prediction=result.get("top1_id", ""),
               score=result.get("confidence", ""), rejection=result.get("rejection_reason", ""),
               outcome="reject" if result.get("rejection_reason") else
               "correct" if pred == label else "wrong")
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("fps", type=int, choices=[25, 20, 15, 10])
    args = parser.parse_args()
    torch.set_num_threads(2)
    bundle = ROOT / "outputs/c1_precision/bundle"
    pair = C1Pair(bundle/"auto20-c1-fp32", DEFAULT_BUNDLE, graph_dir=bundle/"c1-qdq-int8")
    out = bundle.parent / "replays" / f"front_dtw_v1_{args.fps}fps.csv"
    rows = []
    for shard in auto20.catalog(args.cache)["val"]:
        if Path(shard["file"]).name not in FILES:
            continue
        path = args.cache / shard["file"]
        assert hashlib.sha256(path.read_bytes()).hexdigest() == shard["sha256"]
        with tarfile.open(path) as archive:
            for sample in shard["samples"]:
                sid = sample["sample_id"]
                raw = archive.extractfile(sid + ".npz").read()
                with np.load(io.BytesIO(raw), allow_pickle=False) as data:
                    result = replay(dict(data), args.fps, pair, sample["label_id"])
                rows.append(dict(sample_id=sid, label=sample["label_id"], fps=args.fps, **result))
                if len(rows) % 128 == 0:
                    print(args.fps, len(rows), Counter(r["outcome"] for r in rows), flush=True)
    assert len(rows) == len({r["sample_id"] for r in rows}) == 512
    out.parent.mkdir(exist_ok=True, parents=True)
    with out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
