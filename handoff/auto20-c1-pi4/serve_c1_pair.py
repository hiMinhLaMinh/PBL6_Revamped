"""Run the existing PBL6 split kiosk service with the verified C1 INT8 pair."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys
import threading
import time

import numpy as np

from c1_runtime import forward, make_inputs, open_session, read_json, sha256, use_adapter


MODEL_ID = "c1-joint-joint-motion-int8"
MODEL_HASHES = {
    "joint": "c45296add2bcc9d229811b3ab83bcfe29d20653081a8f5d65aed6604ce45b5db",
    "joint_motion": "09e6a605ab500884be47eb8bce455b857e54ec05a2dca1175d6f8339ed6e4fc2",
}


def nearest_25fps(arrays):
    """Sample repaired landmarks on a 40 ms grid using actual camera timestamps."""
    ts = np.asarray(arrays["timestamps"], dtype=np.float64)
    if (ts.ndim != 1 or not len(ts) or not np.isfinite(ts).all()
            or np.any(np.diff(ts) <= 0)):
        raise ValueError("Expected finite, strictly increasing capture times")
    elapsed = ts - ts[0]
    # Bound allocation to C1's 150-frame input. Allow for rounding at exact ticks.
    count = int(np.floor(elapsed[-1] * 25 + 1e-8)) + 1
    ticks = np.arange(min(count, 150))
    grid = ticks / 25
    midpoints = (elapsed[:-1] + elapsed[1:]) / 2
    indices = np.searchsorted(midpoints, grid, side="left")
    # Copy the whole frame including masks. Motion features expect consecutive
    # target indices even when two ticks select the same source frame.
    sampled = {key: np.asarray(value)[indices] for key, value in arrays.items()
               if key not in ("timestamps", "frame_indices")}
    sampled.update(timestamps=ts[0] + grid, frame_indices=ticks)
    return sampled, count


class C1Pair:
    def __init__(self, release, baseline, *, safeguards=True, graph_dir=None, resample_25=False):
        from deployment.m2.classifier import LOW_CONFIDENCE_THRESHOLD, verify_bundle_utf8
        from deployment.m2.pipeline import load_frozen_config
        from deployment.m2.reliability import RejectionPolicy

        labels = read_json(release / "label_map.json")
        if labels != verify_bundle_utf8(baseline)["labels"]:
            raise ValueError("C1 gloss IDs differ from the kiosk's 07b gloss IDs")
        self.labels = {label_id: gloss for gloss, label_id in labels.items()}
        self.threshold = LOW_CONFIDENCE_THRESHOLD
        self.policy = RejectionPolicy() if safeguards else None
        self.resample_25 = resample_25
        self.config = load_frozen_config()
        self.adapter = use_adapter(release)
        self.lock = threading.Lock()
        self.sessions = {}
        for stream, digest in MODEL_HASHES.items():
            path = (graph_dir or release) / f"c1_{stream}.onnx"
            if sha256(path) != digest:
                raise ValueError(f"C1 graph checksum mismatch: {stream}")
            self.sessions[stream] = open_session(path, threads=4)
        self.identity = {
            "model_id": MODEL_ID, "bundle": str(release), "runtime_backend": "onnx",
            "precision": "INT8 QDQ", "streams": list(MODEL_HASHES),
            "stream_weights": {"joint": 1.0, "joint_motion": 0.5},
            "onnx_sha256_by_stream": MODEL_HASHES,
            "rejection_policy": asdict(self.policy) if self.policy else None,
            "c1_resampling": "nearest_25fps" if resample_25 else "native",
        }

    def infer_from_arrays(self, arrays, inference_executor="pi_local"):
        from deployment.m2.reliability import inspect_landmarks, inspect_prediction

        quality = {}
        if self.policy:
            reason, quality = inspect_landmarks(arrays, self.config, self.policy)
            if reason:
                return {"rejection_reason": reason, "quality": quality, "inference_seconds": 0.0}
        frames = len(arrays["xy"])
        repaired = self.adapter.repair(arrays)
        model_frames = frames
        if self.resample_25:
            repaired, model_frames = nearest_25fps(repaired)
            quality["resampled_frames"] = min(model_frames, 150)
        inputs = make_inputs(repaired, self.sessions, self.adapter, already_repaired=True)
        with self.lock:
            started = time.perf_counter()
            streams, logits = forward(self.sessions, inputs)
            elapsed = time.perf_counter() - started
        if not np.isfinite(logits).all():
            raise ValueError("Non-finite C1 logits")
        scores = np.exp(logits - np.max(logits))
        scores /= scores.sum()
        top5 = [{"label": self.labels[int(i)], "label_id": int(i), "score": float(scores[i])}
                for i in np.argsort(-scores, kind="stable")[:5]]
        best = top5[0]
        if self.policy:
            reason, scores_info = inspect_prediction(
                top5, streams, self.policy, patchy_tracking=quality["patchy_tracking"])
            quality.update(scores_info)
            if reason:
                return {"rejection_reason": reason, "quality": quality, "inference_seconds": elapsed}
        return {
            "quality": quality,
            "top1_label": best["label"], "top1_id": best["label_id"], "confidence": best["score"],
            "low_confidence": best["score"] < self.threshold, "top5": top5,
            "inference_seconds": elapsed, "inference_executor": inference_executor,
            "inference_backend": "onnx", "source_frames": frames,
            "repeated_positions": max(0, 150 - model_frames), "truncated_frames": max(0, model_frames - 150),
        }

    def infer_from_npz_bytes(self, payload, inference_executor="pi_local"):
        from deployment.m2.classifier import deserialize_landmark_arrays

        return self.infer_from_arrays(deserialize_landmark_arrays(payload), inference_executor)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--legacy", action="store_true", help="Use original arms segmentation without guards")
    mode.add_argument("--arms-only", action="store_true", help="Use arms segmentation with both C1 guards")
    parser.add_argument("--resample-25", action="store_true", help="Resample repaired C1 inputs to 25 Hz")
    parser.add_argument("--bundle-root", type=Path, help="Local C1 bundle containing auto20-c1-fp32 and c1-qdq-int8")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--vision-url", default="http://127.0.0.1:8767")
    parser.add_argument("--check", type=Path, help="Only classify the deployment reference NPZ")
    args = parser.parse_args()
    # The kiosk service runs with slr-m2 as its working directory.
    sys.path.insert(0, str(Path.cwd()))
    from deployment.m1.common import DEFAULT_BUNDLE
    from deployment.m2.remote_clients import SplitClassifierClient
    from deployment.m2.server import create_app
    import torch

    torch.set_num_threads(4)
    release = args.bundle_root / "auto20-c1-fp32" if args.bundle_root else Path(__file__).resolve().parent
    graphs = args.bundle_root / "c1-qdq-int8" if args.bundle_root else None
    model = C1Pair(release, DEFAULT_BUNDLE, safeguards=not args.legacy, graph_dir=graphs,
                   resample_25=args.resample_25 and not args.legacy)
    if args.check:
        result = model.infer_from_npz_bytes(args.check.read_bytes())
        print(json.dumps({"model": model.identity, "prediction": result}, ensure_ascii=False))
        if result.get("top1_id") != 95 or result.get("top1_label") != "Dài":
            raise SystemExit("Deployment reference 014159 failed")
        return

    import uvicorn

    vision_url = args.vision_url
    controller = SplitClassifierClient(vision_url, bone_classifier=model, mode="pi-split",
                                       fallback_threshold_seconds=0)
    app = create_app(runtime_controller=controller, inference_mode="pi-split",
                     vision_backend_url=vision_url, utterance_rest=4.0,
                     pose_transport="websocket", pose_max_in_flight=1, recover_tracking=not args.legacy,
                     learned_segmentation=not (args.legacy or args.arms_only))
    uvicorn.run(app, host="127.0.0.1", port=args.port)


if __name__ == "__main__":
    main()
