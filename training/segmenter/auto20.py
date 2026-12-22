"""Weak phase labels and streaming features for the published AUTO20 cache."""
import hashlib
import io
import json
import tarfile
from pathlib import Path

import numpy as np

FPS = 25
PHASES = ("REST", "PREPARE", "SIGN", "RETRACT")
EDGES = ("prepare", "sign", "retract", "rest")
INDEX_SHA = "009a08c4926a55c4f68de0717e970cecc0e5b93d763fc84aaf99a3e50c56041b"
# Invalidate prepared shards if feature or pseudo-label semantics change.
VERSION = "v1"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def catalog(root, views=("front",)):
    raw = (Path(root) / "index.json").read_bytes()
    if digest(raw) != INDEX_SHA:
        raise ValueError("Expected the published AUTO20 index.json. Check CACHE_ROOT.")
    index = json.loads(raw)
    if not views or not set(views) <= {"front", "left", "right"}:
        raise ValueError("Select front, left or right")
    out = {"train": [], "val": []}
    owners = {}
    for shard in index["shards"]:
        first = shard["samples"][0]
        split, view = first["split"], first["view"]
        if split not in out or view not in views:
            continue
        for row in shard["samples"]:
            if (row["split"], row["view"]) != (split, view):
                raise ValueError("Mixed shard")
            for key in ("signer_id", "recording_group_id"):
                if owners.setdefault((key, row[key]), split) != split:
                    raise ValueError(f"Split overlap in {key}")
        out[split].append(shard)
    return out


def read_shard(root, shard, only=None):
    data = (Path(root) / shard["file"]).read_bytes()
    if digest(data) != shard["sha256"]:
        raise ValueError(f"Corrupt source shard {shard['file']}")
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:") as archive:
        for row in shard["samples"]:
            if only is not None and row["sample_id"] != only:
                continue
            f = archive.extractfile(row["sample_id"] + ".npz")
            with np.load(io.BytesIO(f.read()), allow_pickle=False) as z:
                yield row, {k: z[k] for k in ("xy", "usable_mask", "observed_mask",
                                              "imputed_mask", "timestamps", "frame_indices")}


def validate(a):
    n = len(a["xy"])
    if a["xy"].shape != (n, 50, 2) or not 1 <= n <= 150:
        raise ValueError("Expected AUTO20 [T,50,2] normalized XY")
    if any(a[k].shape != (n, 50) for k in ("usable_mask", "observed_mask", "imputed_mask")):
        raise ValueError("Unexpected landmark mask shape")
    if not np.array_equal(np.isfinite(a["xy"]).all(-1), a["usable_mask"]):
        raise ValueError("XY / usable mask mismatch")
    if (not np.allclose(np.diff(a["timestamps"]), 1 / FPS, atol=0.001)
            or not np.all(np.diff(a["frame_indices"]) == 1)):
        raise ValueError("Expected consecutive 25 FPS frames")


def wrist_tracks(a):
    # Prefer pose wrists. Hand detections can disappear during preparation.
    pose = a["usable_mask"][:, 4:6]
    hands = a["usable_mask"][:, [8, 29]]
    xy = np.where(pose[..., None], a["xy"][:, 4:6], a["xy"][:, [8, 29]])
    return xy, pose | hands


def velocity(x, valid):
    diff = np.diff(x, axis=0, prepend=x[:1])
    return np.where((valid & np.roll(valid, 1, axis=0))[..., None], diff, 0.)


def stream_features(a):
    """Causal, clip-independent features. Retain one prior frame across live chunks."""
    xy, mask = a["xy"], a["usable_mask"]
    wrist, ok = wrist_tracks(a)
    arms = np.concatenate([xy[:, 2:4], wrist], axis=1)
    valid = np.column_stack([mask[:, 2:4], ok])
    idx = np.array([0, 4, 8, 12, 16, 20])[None, :] + np.array([[8], [29]])
    hand = xy[:, idx]
    local_ok = mask[:, idx[:, 1:]] & mask[:, idx[:, :1]]
    local = hand[:, :, 1:] - hand[:, :, :1]
    articulation = np.linalg.norm(velocity(local, local_ok), axis=-1).mean(-1)
    parts = [arms, 5 * velocity(arms, valid), valid, 3 * local, local_ok,
             10 * articulation, a["observed_mask"][:, idx].mean(-1),
             a["imputed_mask"][:, idx].mean(-1)]
    return np.nan_to_num(np.column_stack([p.reshape(len(xy), -1) for p in parts]),
                         nan=0.).clip(-5, 5).astype(np.float32)


def smooth(x):
    return np.convolve(np.pad(x, (2, 2), mode="edge"), [1, 2, 3, 2, 1], "valid") / 9


def phase_targets(n, cuts, valid):
    """Cuts are zero-based starts. The SIGN interval is [sign, retract)."""
    a, b, c, d = cuts
    if not 0 <= a < b < c < d <= n:
        raise ValueError(f"Expected 0 <= prepare < sign < retract < rest <= {n}")
    y = np.zeros(n, np.int64)
    y[a:b], y[b:c], y[c:d] = 1, 2, 3
    distance = np.abs(np.arange(n)[:, None] - cuts).min(1)
    weight = np.where(distance <= 1, .35, 1.) * valid
    return y, weight.astype(np.float32)


def propose(a):
    """Use edge poses only in the offline teacher. No clock or edge features enter the TCN."""
    validate(a)
    wrist, ok = wrist_tracks(a)
    n = len(ok)
    t = np.arange(n)
    edge = max(3, min(8, n // 9))
    tracks, reliable = [], []
    for j in range(2):
        good = ok[:, j]
        if (good[:edge].sum() < 2 or good[-edge:].sum() < 2 or good.mean() < .65):
            continue
        w = wrist[:, j]
        start = np.median(w[:edge][good[:edge]], axis=0)
        end = np.median(w[-edge:][good[-edge:]], axis=0)
        # Compensate gradual body drift. Interpolation here is for the teacher only.
        dist = np.linalg.norm(w - np.linspace(start, end, n), axis=-1)
        tracks.append(smooth(np.interp(t, t[good], dist[good])))
        reliable.append(j)
    empty = np.zeros(n, bool)
    if n < 16 or not tracks:
        return None, "missing_edges", np.zeros(n), empty

    # Use the union of active hands. An idle hand cannot hide loss of the active wrist.
    peaks = np.percentile(tracks, 90, axis=1)
    active = np.flatnonzero(peaks >= max(.15, .4 * peaks.max()))
    if not len(active):
        return None, "low_excursion", np.max(tracks, axis=0), empty
    valid = ok[:, np.array(reliable)[active]].all(1)
    dist = np.max(np.asarray(tracks)[active], axis=0)
    amp = np.percentile(dist, 90)
    floor = np.percentile(np.r_[dist[:edge], dist[-edge:]], 85)
    low = max(.085, floor + .035, .10 * amp)
    if amp < .25 or low > .40 * amp:
        return None, "unstable_rest", dist, valid
    runs = np.flatnonzero(dist > low)
    sustained = runs[np.isin(runs + 1, runs) & np.isin(runs + 2, runs)]
    if not len(sustained):
        return None, "no_sustained_motion", dist, valid
    left, right = int(sustained[0]), int(sustained[-1] + 3)
    # Locate the end of the first outward sweep, then do the same in reverse.
    # A hold or in-sign reversal never creates another isolated event.
    def arrival(curve):
        above = np.flatnonzero(curve >= .55 * amp)
        k = int(above[0])
        speed = np.diff(curve, append=curve[-1])
        slow = max(.025, .35 * speed[:k + 1].max())
        return int(k + np.flatnonzero((speed[k:] <= slow) | (curve[k:] >= .90 * amp))[0])

    mid = dist[left:right]
    if len(mid) < 9 or mid.max() < .65 * amp:
        return None, "short_excursion", dist, valid
    b = left + max(1, arrival(mid))
    c = right - max(1, arrival(mid[::-1]))
    cuts = (left, b, c, right)
    if c - b < 4 or left < 1 or right >= n:
        return None, "ambiguous_sweeps", dist, valid
    boundaries = np.abs(t[:, None] - cuts).min(1) <= 2
    if valid[left:right].mean() < .8 or not valid[boundaries].all():
        return cuts, "wrist_gap", dist, valid
    if left < 3 or n - right < 3 or c - b < 7 or (dist[b:c] < low).any():
        return cuts, "review", dist, valid
    return cuts, "ok", dist, valid


def atomic_npz(path, **values):
    temp = path.with_suffix(".partial")
    with temp.open("wb") as f:
        np.savez_compressed(f, **values)
    temp.replace(path)


def prepare(root, shard, out):
    """One resumable result per verified TAR. Keep rejected rows for inspection."""
    out = Path(out) / VERSION
    out.mkdir(parents=True, exist_ok=True)
    path = out / (Path(shard["file"]).stem + ".npz")
    if path.exists():
        with np.load(path, allow_pickle=False) as z:
            if str(z["sha"]) == shard["sha256"] and z["ids"].tolist() == shard["keys"]:
                return path
        raise ValueError(f"Prepared shard mismatch {path}")
    xs, cuts, flags, masks = [], [], [], []
    for row, a in read_shard(root, shard):
        try:
            edges, flag, _, valid = propose(a)
        except ValueError as error:
            raise ValueError(f"{row['sample_id']}: {error}") from error
        xs.append(stream_features(a))
        cuts.append(edges or (-1,) * 4)
        flags.append(flag)
        masks.append(valid if edges else wrist_tracks(a)[1].any(1))
    atomic_npz(path, sha=shard["sha256"], ids=shard["keys"], x=np.concatenate(xs),
               cuts=cuts, flags=flags, valid=np.concatenate(masks), lengths=list(map(len, xs)))
    return path


def load_records(paths, shards, edits=None):
    edits = edits or {}
    records = []
    for path, shard in zip(paths, shards, strict=True):
        with np.load(path, allow_pickle=False) as z:
            x, valid = z["x"], z["valid"]
            start = 0
            for row, key, n, cuts, flag in zip(shard["samples"], z["ids"], z["lengths"],
                                              z["cuts"], z["flags"], strict=True):
                if key != row["sample_id"]:
                    raise ValueError("Misaligned samples")
                if key in edits:
                    if edits[key] is None:
                        flag = "excluded"
                    else:
                        cuts, flag = edits[key], "manual"
                end = start + int(n)
                records.append(dict(row, shard=shard["file"], n=int(n), cuts=list(map(int, cuts)),
                                    flag=str(flag), x=x[start:end], valid=valid[start:end]))
                start = end
    return records


def accepted(records):
    return [r for r in records if r["flag"] in ("ok", "manual", "dtw") and r["valid"].any()]
