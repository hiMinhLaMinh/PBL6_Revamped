"""Build the pinned live front_dtw_v1 bundle from the read-only Colab run."""
import argparse
import hashlib
import inspect
import json
from pathlib import Path

import numpy as np
import torch

import auto20
import tcn


CHECKPOINT = "51a11f430214280acf7e0ccb8c2d25dead29fbcc23377243bbe643470a7b0504"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    path = args.run / "best.pt"
    if hashlib.sha256(path.read_bytes()).hexdigest() != CHECKPOINT:
        raise ValueError("Expected front_dtw_v1 epoch 14")
    for module in (auto20, tcn):
        source = Path(module.__file__)
        if source.read_bytes() != (args.run / source.name).read_bytes():
            raise ValueError(f"Training source mismatch for {source.name}")
    state = torch.load(path, weights_only=True, map_location="cpu")
    model = tcn.Segmenter(state["config"]["features"])
    model.load_state_dict(state["model"])
    args.output.mkdir(parents=True, exist_ok=True)
    x = np.random.default_rng(42).normal(size=(63, 56)).astype(np.float32)
    graph = tcn.export_tcn(model, x, args.output)
    manifest = graph.with_suffix(".json")
    spec = json.loads(manifest.read_text())
    spec.update(checkpoint_sha256=CHECKPOINT, epoch=state["epoch"], run="front_dtw_v1",
                sha256=hashlib.sha256(graph.read_bytes()).hexdigest())
    manifest.write_text(json.dumps(spec, indent=2) + "\n")
    # Ship only the NumPy feature functions. No training tree or PyTorch on the serving path.
    sources = [inspect.getsource(f) for f in
               (auto20.wrist_tracks, auto20.velocity, auto20.stream_features)]
    (args.output / "features.py").write_text(
        '"""Generated from training/segmenter/auto20.py by export_live.py."""\n'
        'import numpy as np\n\n\n' + "\n\n".join(sources))
    print(manifest.read_text())


if __name__ == "__main__":
    main()
