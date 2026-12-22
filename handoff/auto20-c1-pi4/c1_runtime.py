"""Isolated AUTO20 FP32 inference with the original evaluation adapter."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import onnxruntime as ort


STREAMS = ("joint", "joint_motion", "bone", "bone_motion")
WEIGHTS = (1.0, 0.5, 0.9, 0.5)
INPUT_SHAPE = [1, 150, 28, 8]
OUTPUT_SHAPE = [1, 400]
ATOL = RTOL = 2e-4


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8")


def sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def load_bundle(root):
    manifest = read_json(root / "manifest.json")
    if (manifest["stream_order"] != list(STREAMS)
            or manifest["stream_weights"] != dict(zip(STREAMS, WEIGHTS))):
        raise ValueError("Unexpected stream order or fusion weights")
    for name, expected in manifest["files"].items():
        if sha256(root / name) != expected:
            raise ValueError(f"Bundle checksum mismatch: {name}")
    return manifest


def use_adapter(root):
    sys.path.insert(0, str(root / "src"))
    import data

    return data


def make_inputs(landmarks, streams, adapter, *, already_repaired):
    arrays = landmarks if already_repaired else adapter.repair(landmarks)
    inputs = {}
    for stream in streams:
        item = adapter.features(arrays, stream)
        window = adapter.BoneWindowDataset([item], training=False)[0]
        inputs[stream] = np.ascontiguousarray(window["x"].numpy()[None], dtype=np.float32)
    return inputs


def open_session(path, threads):
    settings = ort.SessionOptions()
    settings.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    settings.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    settings.intra_op_num_threads = threads
    settings.inter_op_num_threads = 1
    session = ort.InferenceSession(str(path), sess_options=settings, providers=["CPUExecutionProvider"])
    if ([(v.name, v.shape, v.type) for v in session.get_inputs()]
            != [("x", INPUT_SHAPE, "tensor(float)")]
            or [(v.name, v.shape, v.type) for v in session.get_outputs()]
            != [("logits", OUTPUT_SHAPE, "tensor(float)")]):
        raise ValueError(f"Unexpected ONNX contract: {path.name}")
    return session


def combine(scores):
    weights = dict(zip(STREAMS, WEIGHTS))
    streams = [stream for stream in STREAMS if stream in scores]
    if len(streams) != len(scores) or not streams:
        raise ValueError("Expected a nonempty subset of C1 streams")
    return np.average([scores[stream] for stream in streams], axis=0,
                      weights=[weights[stream] for stream in streams]).astype(np.float32)


def forward(sessions, inputs):
    scores = {stream: session.run(["logits"], {"x": inputs[stream]})[0][0]
              for stream, session in sessions.items()}
    logits = next(iter(scores.values())) if len(scores) == 1 else combine(scores)
    return scores, logits


def decode(logits, labels):
    if not np.isfinite(logits).all():
        raise ValueError("Non-finite logits")
    index = int(np.argmax(logits))
    exp_scores = np.exp(logits - logits[index])
    return {"label_id": index, "label": labels[index], "confidence": float(1 / exp_scores.sum())}


def assert_parity(expected, actual, context):
    if (not np.isfinite(expected).all() or not np.isfinite(actual).all()
            or not np.allclose(actual, expected, atol=ATOL, rtol=RTOL)
            or actual.argmax() != expected.argmax()):
        raise ValueError(
            f"{context}: expected Top-1 {expected.argmax()}, got {actual.argmax()}, "
            f"max absolute logit error {np.max(np.abs(actual - expected)):.6g}"
        )
    return float(np.max(np.abs(actual - expected)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("npz", type=Path, help="Normalized landmarks")
    parser.add_argument("--bundle", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--already-repaired", action="store_true", help="AUTO20 cached landmarks")
    args = parser.parse_args()
    load_bundle(args.bundle)
    adapter = use_adapter(args.bundle)
    with np.load(args.npz, allow_pickle=False) as source:
        landmarks = {key: source[key] for key in adapter.FIELDS}
    inputs = make_inputs(landmarks, STREAMS, adapter, already_repaired=args.already_repaired)
    sessions = {stream: open_session(args.bundle / f"c1_{stream}.onnx", args.threads)
                for stream in STREAMS}
    _, logits = forward(sessions, inputs)
    labels = {label_id: name for name, label_id in read_json(args.bundle / "label_map.json").items()}
    print(json.dumps(decode(logits, labels), ensure_ascii=False))


if __name__ == "__main__":
    main()
