"""Paired C1 resampling experiment using replay_fps.py's fixed segment windows."""
import argparse
import csv
import hashlib
import io
import tarfile
from collections import Counter
from types import SimpleNamespace
from pathlib import Path

import numpy as np
import torch
from replay_fps import ROOT, FILES, DEFAULT_BUNDLE, C1Pair, auto20

OUT = ROOT / "outputs/c1_precision/replays"
METHODS = ("native", "nearest", "linear")


def resample(a, fps, method):
    """Sample at 40 ms from the first captured frame, with no extrapolation."""
    if method == "native":
        return a
    n = len(a["xy"])
    np.testing.assert_allclose(np.diff(a["timestamps"]), 1 / fps, atol=1e-8)
    ticks = np.arange((n - 1) * 25 // fps + 1)
    left, frac = divmod(ticks * fps, 25)
    right = left + (frac > 0)
    nearest = left + (frac > 12)
    out = {k: v[nearest] for k, v in a.items()}
    out.update(timestamps=a["timestamps"][0] + ticks / 25, frame_indices=ticks)
    if method == "linear":
        # Resampling is a change of time grid. C1's imputed bit denotes short-gap
        # repair. Preserve endpoint provenance, including mixed repaired tracks.
        valid = a["usable_mask"][left] & a["usable_mask"][right]
        ambiguous = a["association_method"] == "ambiguous"
        invalid = (ambiguous[left] | ambiguous[right]) & (frac[:, None] != 0)
        valid[:, 8:] &= ~np.repeat(invalid, 21, axis=1)
        xy = a["xy"]
        w = (frac / 25).astype(xy.dtype)[:, None, None]
        out["xy"] = np.where(valid[..., None], xy[left] + w * (xy[right] - xy[left]), np.nan)
        out["usable_mask"] = valid
        obs, imp = a["observed_mask"], a["imputed_mask"]
        out["observed_mask"] = obs[left] & obs[right]
        out["imputed_mask"] = (imp[left] | imp[right]) & valid
    assert np.array_equal(np.isfinite(out["xy"]).all(-1), out["usable_mask"])
    return out


def samples(cache):
    for shard in auto20.catalog(cache)["val"]:
        if Path(shard["file"]).name not in FILES:
            continue
        path = cache / shard["file"]
        assert hashlib.sha256(path.read_bytes()).hexdigest() == shard["sha256"]
        with tarfile.open(path) as archive:
            for sample in shard["samples"]:
                sid = sample["sample_id"]
                with np.load(io.BytesIO(archive.extractfile(sid + ".npz").read())) as a:
                    yield sid, sample["label_id"], dict(a)


def window(a, fps, r):
    n = len(a["xy"])
    k = np.arange(((n + 43) * fps + 24) // 25)
    t = k / fps
    sel = (t >= float(r["start"])) & (t <= float(r["end"]))
    ids = np.clip((2 * k[sel] * 25 + fps) // (2 * fps) - 18, 0, n - 1)
    assert len(ids) == int(r["frames"])
    return dict({key: v[ids] for key, v in a.items()}, timestamps=t[sel],
                frame_indices=np.arange(len(ids)))


def run(cache, fps):
    with (OUT / f"front_dtw_v1_{fps}fps.csv").open() as f:
        saved = {r["sample_id"]: r for r in csv.DictReader(f)}
    assert len(saved) == 512
    bundle = OUT.parent / "bundle"
    pair = C1Pair(bundle / "auto20-c1-fp32", DEFAULT_BUNDLE, graph_dir=bundle / "c1-qdq-int8")
    adapter = pair.adapter
    # Use the deployment quality gate on native frames. Only alter the input
    # between the normal short-gap repair and joint/motion feature extraction.
    def make_adapter(method):
        return SimpleNamespace(repair=lambda a: resample(adapter.repair(a), fps, method),
                               features=adapter.features, BoneWindowDataset=adapter.BoneWindowDataset)
    adapters = {m: make_adapter(m) for m in METHODS}
    rows = []
    for sid, label, a in samples(cache):
        r = saved.pop(sid)
        assert int(r["label"]) == label
        clip = window(a, fps, r) if r["segments"] == "1" else None
        for m in METHODS:
            row = dict(sample_id=sid, label=label, fps=fps, method=m, start=r["start"], end=r["end"],
                       native_frames=r["frames"], outcome=r["outcome"], prediction="", score="", rejection="")
            if clip is not None:
                pair.adapter = adapters[m]
                result = pair.infer_from_arrays(clip)
                pred = result.get("top1_id", "")
                reason = result.get("rejection_reason", "")
                row.update(prediction=pred, score=result.get("confidence", ""), rejection=reason,
                           outcome="reject" if reason else "correct" if pred == label else "wrong")
            if m == "native":
                assert all(str(row[k]) == r[k] for k in ("outcome", "prediction", "rejection")), (sid, row, r)
            rows.append(row)
        if len(saved) % 128 == 0:
            print(fps, 512-len(saved), Counter((x["method"],x["outcome"]) for x in rows), flush=True)
    assert not saved
    with (OUT / f"resample_{fps}fps.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def summarize():
    summaries = []
    for fps in [20, 15, 10]:
        with (OUT / f"resample_{fps}fps.csv").open() as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == 512 * len(METHODS)
        groups = {m: {r["sample_id"]: r["outcome"] for r in rows if r["method"] == m}
                  for m in METHODS}
        base = groups["native"]
        assert len(base) == 512
        for method, outcomes in groups.items():
            assert outcomes.keys() == base.keys()
            c = Counter(outcomes.values())
            reasons = Counter(r["rejection"] for r in rows if r["method"] == method)
            accepted = c["correct"] + c["wrong"]
            assert accepted + c["reject"] + c["miss"] == 512
            gains = sum(outcomes[i] == "correct" and base[i] != "correct" for i in base)
            losses = sum(outcomes[i] != "correct" and base[i] == "correct" for i in base)
            summary = dict(fps=fps, method=method, total=512, correct=c["correct"], wrong=c["wrong"],
                           rejected=c["reject"], missed=c["miss"],
                           overall_pct=round(100*c["correct"]/512, 2),
                           accepted_pct=round(100*c["correct"]/accepted, 2),
                           delta_pp=round(100*(gains-losses)/512, 2), gained=gains, lost=losses,
                           low_confidence=reasons["low_confidence"], narrow_margin=reasons["narrow_margin"],
                           hand_tracking_loss=reasons["hand_tracking_loss"], stream_conflict=reasons["stream_conflict"])
            print(*summary.values())
            summaries.append(summary)
    with (OUT / "resample_summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=summaries[0])
        writer.writeheader()
        writer.writerows(summaries)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("fps", type=int, choices=[10, 15, 20], nargs="?",
                        help="Run one rate. Omit to run all three rates and summarize.")
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.fps:
        run(args.cache, args.fps)
    else:
        for fps in (20, 15, 10):
            run(args.cache, fps)
        summarize()
