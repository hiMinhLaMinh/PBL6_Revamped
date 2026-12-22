"""Replay live capture, latest-only pose queue, TCN and C1 on cached AUTO20 clips."""
import argparse
from collections import Counter
import csv
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch

from compare_resampling import samples, OUT as REPLAYS
OUT = REPLAYS / "adaptive"
from replay_fps import C1Pair, DEFAULT_BUNDLE, LiveTCN, KEYS, PhaseArms, PhaseSegmenter
from deployment.m2.pipeline import PoseRateLimit, MAX_PENDING_POSE_FRAMES
from c1_runtime import open_session

# Warm local 640px JPEG -> WebSocket TestClient -> MediaPipe + TCN response
# times (ms), three passes over 014159 excluding the first six frames.
COST = np.array([22.689,28.131,22.192,21.919,22.164,33.809,24.295,23.131,26.045,37.93,23.945,23.621,23.536,23.695,24.031,24.247,32.903,21.591,21.248,22.214,21.093,21.509,42.042,41.551,42.256,32.819,21.491,21.813,22.015,21.403,32.5,21.165,22.477,21.652,21.71,21.506,21.39,21.319,21.705,33.21,22.925,21.37,33.435,22.075,22.039,42.07,16.166,33.158,21.441,21.786,22.096,21.56,21.655,21.996,21.372,21.542,21.282,21.72,22.088,21.574,21.854,21.749,21.384,23.082,32.585,25.344,21.792,23.382,32.922,23.391,23.692,23.37,23.87,23.75,23.206,33.348,21.193,22.309,21.415,21.718,21.135,43.085,42.163,41.77,33.139,21.944,21.404,22.233,21.685,33.543,22.028,21.92,21.554,21.543,21.285,21.506,21.253,21.656,34.173,22.148,24.225,37.256,31.589,31.12,54.59,16.566,33.766,23.189,26.559,25.48,23.236,23.17,28.15,23.478,34.054,27.448,29.283,29.056,26.086,24.347,25.804,24.937,31.395,64.85,34.029,46.766,39.585,35.119,24.088,24.175,26.198,24.957,25.452,24.101,34.668,23.04,22.803,23.828,26.474,23.562,43.496,48.319,43.33,33.09,22.623,25.555,28.968,22.781,33.546,28.57,26.475,23.658,23.823,23.539,23.534,21.604,22.103,33.431,21.975,22.375,33.14,21.726,21.151,42.115,16.452,33.042,21.474,22.194,21.306,21.381,21.265]) / 1000
CONDITIONS = [(25, None, 0, 0), (25, None, 0, 640)] + [
    (camera, 10, jitter, loss) for camera in (25, 23)
    for loss in (0, 640) for jitter in (0, 60, 160)]


def schedule(n, camera, limit, jitter, loss, index):
    """One consumer, one replaceable waiting frame. Keep original capture times."""
    assert MAX_PENDING_POSE_FRAMES == 1
    gate = PoseRateLimit(limit, jitter, loss)
    # Different points in a session. Pair phases, delay draws and cost offsets
    # across settings. Cycle the 3s outage clock uniformly over the 512 clips.
    gate.random.seed(42 + index)
    phase = ((index * 317) % 512) * 3 / 512
    times = [i/camera for i in range(((n + 43)*camera + 24)//25) if gate.accept(i/camera)]
    events = []
    free = 0.
    j = 0
    while j < len(times):
        while j+1 < len(times) and times[j+1] <= free:
            j += 1
        t = times[j]
        delay, missing = gate.simulate(t + phase)
        free = max(free, t) + delay + COST[(index*37 + len(events)) % len(COST)]
        events.append((t, free, missing))
        j += 1
    return events, len(times) - len(events), phase


def replay(a, pair, label, index, camera, limit, jitter, loss, audit=None):
    n = len(a["xy"])
    events, dropped, phase = schedule(n, camera, limit, jitter, loss, index)
    ts, delivery, missing = map(np.asarray, zip(*events))
    ids = np.clip(np.floor(ts*25 + .5).astype(int)-18, 0, n-1)
    clip = {key: v[ids] for key, v in a.items()}
    clip["xy"][missing] = np.nan
    for key in ("usable_mask", "observed_mask", "imputed_mask"):
        clip[key][missing] = False
    clip["association_method"][missing] = "missing"
    clip["normalization_fallback"][missing] = True
    model, decoder = LiveTCN(), PhaseSegmenter()
    decisions, ready = [], None
    captured = reset = False
    for i, t in enumerate(ts):
        ticks = model.push(float(t), {key:clip[key][i:i+1] for key in KEYS})
        decisions.extend(decoder.feed(float(t), PhaseArms([], ticks)))
        if ready is None and decoder.state == "READY":
            ready = delivery[i]
        if not captured and ready is not None and decoder.state == "UNKNOWN":
            reset = True
        captured |= decoder.start is not None
    decisions.extend(decoder.finish())
    complete = [e for e in decisions if e.get("status") == "complete"]
    if audit is not None:
        early = ready is not None and ready <= 1
        audit.update(ready_1s=int(early), reset_before_capture=int(early and reset),
                     captured=int(captured), completed=int(len(complete)==1))
        return
    row = dict(camera=camera, cap=limit or 0, jitter_ms=jitter, loss_ms=loss,
               phase_s=phase, processed=len(ts), dropped=dropped, masked=int(missing.sum()),
               pose_fps=round((len(ts)-1)/(delivery[-1]-delivery[0]),3),
               gaps_over_150ms=int((np.diff(ts) > .15).sum()),
               first_ready_ms="" if ready is None else round(1000*ready,2),
               ready_1s=int(ready is not None and ready <= 1), segments=len(complete),
               incomplete="|".join(e["reason"] for e in decisions if e.get("status")=="incomplete"),
               start="", end="", prediction="", rejection="", score="",
               outcome="miss" if not complete else "multiple")
    if len(complete)==1:
        seg = complete[0]
        sel = (ts >= seg["start"]) & (ts <= seg["end"])
        window = {key:v[sel] for key,v in clip.items()}
        window.update(timestamps=ts[sel],frame_indices=np.arange(sel.sum()))
        result = pair.infer_from_arrays(window)
        pred = result.get("top1_id", "")
        reason = result.get("rejection_reason","")
        row.update(start=seg["start"],end=seg["end"],prediction=pred,rejection=reason,
                   score=result.get("confidence",""),outcome="reject" if reason else
                   "correct" if pred==label else "wrong")
    return row


def run(cache, cases):
    torch.set_num_threads(1)
    OUT.mkdir(exist_ok=True)
    bundle = REPLAYS.parent/"bundle"
    # Limit offline CPU contention. The simulated clock is independent of replay speed.
    with patch("serve_c1_pair.open_session", lambda path, threads: open_session(path, 1)):
        pair = C1Pair(bundle/"auto20-c1-fp32", DEFAULT_BUNDLE,
                      graph_dir=bundle/"c1-qdq-int8", resample_25=True)
    data = list(samples(cache))
    assert len(data) == len({sid for sid,_,_ in data}) == 512
    for case in cases:
        params = CONDITIONS[case]
        rows = [dict(sample_id=sid,label=label,**replay(a,pair,label,i,*params))
                for i,(sid,label,a) in enumerate(data)]
        with (OUT / f"conditions_{case:02d}.csv").open("w",newline="") as f:
            writer = csv.DictWriter(f,fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
        print(case, params, sum(r["ready_1s"] for r in rows), Counter(r["outcome"] for r in rows),flush=True)


def audit_ready(cache):
    OUT.mkdir(exist_ok=True)
    rows = []
    for index, (sid, label, a) in enumerate(samples(cache)):
        for case in (2, 3, 4, 5):
            row = dict(sample_id=sid, case=case)
            replay(a, None, label, index, *CONDITIONS[case], audit=row)
            rows.append(row)
    with (OUT / "conditions_ready.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def summarize():
    summary, details = [], []
    previous = None
    if (REPLAYS / "conditions_summary.csv").exists():
        with (REPLAYS / "conditions_summary.csv").open() as f:
            previous = list(csv.DictReader(f))
    for case, params in enumerate(CONDITIONS):
        with (OUT / f"conditions_{case:02d}.csv").open() as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == 512
        if previous is not None:
            with (REPLAYS / f"conditions_{case:02d}.csv").open() as f:
                old = list(csv.DictReader(f))
            keys = ("sample_id", "label", "camera", "cap", "jitter_ms", "loss_ms",
                    "phase_s", "processed", "dropped", "masked", "pose_fps", "gaps_over_150ms")
            for before, after in zip(old, rows, strict=True):
                assert all(before[k] == after[k] for k in keys), (case, after["sample_id"])
                after["previous_outcome"] = before["outcome"]
        ids = [r["sample_id"] for r in rows]
        if case == 0:
            baseline = rows
            assert len(set(ids)) == 512
        assert ids == [r["sample_id"] for r in baseline]
        details.extend(rows)
        counts = Counter(r["outcome"] for r in rows)
        single = sum(r["segments"] == "1" for r in rows)
        accepted = counts["correct"] + counts["wrong"]
        assert single == accepted + counts["reject"]
        # Measure window drift for matched detections only. No manual gold boundaries.
        paired = [(r, b) for r, b in zip(rows, baseline) if r["segments"] == b["segments"] == "1"]
        def shift(key):
            return round(1000*np.mean([abs(float(r[key])-float(b[key])) for r,b in paired]),1)
        def avg(key):
            return round(np.mean([float(r[key]) for r in rows]),2)
        def pct(n, total=512):
            return round(100*n/total,2) if total else ""
        ready = sum(int(r["ready_1s"]) for r in rows)
        camera, cap, jitter, loss = params
        row = dict(camera=camera,cap=cap or "off",delay_max_ms=jitter,loss_ms=loss,
                   mean_pose_fps=avg("pose_fps"),mean_dropped=avg("dropped"),
                   mean_gaps_over_150ms=avg("gaps_over_150ms"),ready_in_1s=ready,ready_pct=pct(ready),
                   single=single,single_pct=pct(single),miss=counts["miss"],multiple=counts["multiple"],
                   tracking_abort=sum("tracking_loss" in r["incomplete"] for r in rows),
                   correct=counts["correct"],wrong=counts["wrong"],rejected=counts["reject"],
                   overall_pct=pct(counts["correct"]),accepted_pct=pct(counts["correct"],accepted),
                   paired=len(paired),start_mae_ms=shift("start"),end_mae_ms=shift("end"))
        print(*row.values())
        if previous is not None:
            for key in ("ready_in_1s", "single", "correct", "wrong", "rejected", "tracking_abort"):
                row["previous_"+key] = int(previous[case][key])
                row["delta_"+key] = row[key] - int(previous[case][key])
        summary.append(row)
    for name, items in [("summary",summary),("clips",details)]:
        with (OUT / f"conditions_{name}.csv").open("w",newline="") as f:
            writer = csv.DictWriter(f,fieldnames=items[0])
            writer.writeheader()
            writer.writerows(items)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache",type=Path)
    parser.add_argument("cases",nargs="*",type=int)
    args = parser.parse_args()
    run(args.cache,args.cases or range(len(CONDITIONS)))
    if not args.cases:
        summarize()
        audit_ready(args.cache)
