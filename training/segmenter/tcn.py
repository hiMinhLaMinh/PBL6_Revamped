"""Four-phase TCN with a separate onset logit and bounded look-ahead."""
import math
import random
from collections import defaultdict

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset
from auto20 import FPS, PHASES, EDGES, VERSION, INDEX_SHA, accepted, phase_targets

LOOKAHEAD = 5
HISTORY = 57  # sum(2*d for d in [1,2,4,8,16]) - 5


class Block(nn.Module):
    def __init__(self, d):
        super().__init__()
        future = d if d in (1, 4) else 0
        self.pad = (2*d - future, future)
        self.conv = nn.Conv1d(64, 64, 3, dilation=d)
        self.norm = nn.LayerNorm(64)
        self.drop = nn.Dropout(.15)

    def forward(self, x):
        z = self.conv(F.pad(x, self.pad)).transpose(1, 2)
        return x + self.drop(F.gelu(self.norm(z))).transpose(1, 2)


class Segmenter(nn.Module):
    def __init__(self, features):
        super().__init__()
        self.net = nn.Sequential(nn.Conv1d(features, 64, 1),
                                 *(Block(d) for d in (1, 2, 4, 8, 16)), nn.Conv1d(64, 5, 1))

    def forward(self, x):
        return self.net(x.transpose(1, 2)).transpose(1, 2)


def example(row, augment=False):
    x, valid, cuts = row["x"], row["valid"], row["cuts"]
    n = len(x)
    y, w = phase_targets(n, cuts, valid)
    onset = np.exp(-.5 * ((np.arange(n) - cuts[1]) / 1.25)**2).astype(np.float32)
    if augment:
        weight = {"manual": 1., "dtw": .9, "ok": .7}[row["flag"]]
        w = w * weight
        valid = valid.astype(np.float32) * weight
        # Change rest and signing tempo independently. Warp all targets together.
        a, b, c, d = cuts
        edges = [0, a, b, c, d, n]
        ix = []
        for j, (lo, hi) in enumerate(zip(edges, edges[1:])):
            if hi == lo:
                continue
            scale = random.uniform(.25, 2.) if j in (0, 4) else random.uniform(.8, 1.6)
            ix.extend(np.linspace(lo, hi - 1, max(1, round(scale * (hi - lo)))).round().astype(int))
        x, y, w, onset, valid = (v[ix] for v in (x, y, w, onset, valid))
    return x, y, w, onset, valid


class Clips(Dataset):
    def __init__(self, rows, train=False, mix=0.):
        self.rows = accepted(rows)
        if not self.rows:
            raise ValueError("No accepted samples")
        self.train, self.mix = train, mix
        self.groups = defaultdict(list)
        for row in self.rows:
            self.groups[row["signer_id"], row["view"]].append(row)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        row = self.rows[i]
        item = example(row, self.train)
        if self.train and random.random() < self.mix:
            # Experimental adjacency, never a claim of real coarticulation.
            other = random.choice(self.groups[row["signer_id"], row["view"]])
            nxt = example(other, True)
            end = np.flatnonzero(item[1] == 3)[0] + random.randint(1, 3)
            start = max(0, np.flatnonzero(nxt[1] == 2)[0] - random.randint(1, 3))
            item = tuple(np.concatenate([v[:end], u[start:]]) for v, u in zip(item, nxt))
            # A synthetic splice is not reliable phase supervision.
            item[2][end-1:end+1] = 0
        return item


def collate(batch):
    return tuple(nn.utils.rnn.pad_sequence([torch.from_numpy(x) for x in col], batch_first=True)
                 for col in zip(*batch))


def loss_for(logits, y, w, onset, valid):
    phase = logits[:, :, :4]
    ce = F.cross_entropy(phase.transpose(1, 2), y, reduction="none",
                         weight=logits.new_tensor([1., 1.7, 1., 1.7]))
    bce = F.binary_cross_entropy_with_logits(logits[:, :, 4], onset, reduction="none",
                                             pos_weight=logits.new_tensor(8.))
    probs = phase.softmax(-1)
    delta = (probs[:, 1:] - probs[:, :-1]).square().sum(-1)
    smooth = (delta * torch.minimum(w[:, 1:], w[:, :-1])).sum()
    return ((ce * w).sum() + .1 * smooth) / w.sum().clamp_min(1) + .4 * (
        bce * valid).sum() / valid.sum().clamp_min(1)


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    matrix = torch.zeros(4, 4, dtype=torch.long, device=device)
    losses, errors = [], []
    for batch in loader:
        x, y, w, onset, valid = (v.to(device) for v in batch)
        z = model(x)
        losses.append(loss_for(z, y, w, onset, valid).item() * len(x))
        pred = z[:, :, :4].argmax(-1)
        matrix += torch.bincount(4*y[w > 0] + pred[w > 0], minlength=16).reshape(4, 4)
        peak = z[:, :, 4].masked_fill(~valid, -torch.inf).argmax(1)
        errors.extend((peak - onset.argmax(1)).abs().cpu().tolist())
    f1 = 2 * matrix.diag() / (matrix.sum(0) + matrix.sum(1)).clamp_min(1)
    return dict(val_loss=sum(losses) / len(errors), macro_f1=f1.mean().item(),
                onset_mae_ms=float(np.mean(errors) * 1000 / FPS),
                **{f"f1_{name}": v for name, v in zip(PHASES, f1.tolist())})


def train_tcn(train_rows, val_rows, out, epochs=15, batch=128, seed=42, mix=0.,
              patience=4, resume=True):
    """Resume only the same data and settings. Use a new run directory after edits."""
    import hashlib
    import json
    from pathlib import Path

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.set_float32_matmul_precision("high")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    tr, va = Clips(train_rows, True, mix), Clips(val_rows)
    for key in ("signer_id", "recording_group_id"):
        if {r[key] for r in tr.rows} & {r[key] for r in va.rows}:
            raise ValueError(f"Train/validation leakage in {key}")
    fingerprint = hashlib.sha256()
    for ds in (tr, va):
        for r in ds.rows:
            fingerprint.update(json.dumps([r["sample_id"], r["cuts"], r["flag"]]).encode())
    features = tr.rows[0]["x"].shape[1]
    config = dict(version=VERSION, cache=INDEX_SHA, dataset=fingerprint.hexdigest(), seed=seed,
                  batch=batch, mix=mix, features=features, fps=FPS, phases=list(PHASES),
                  history=HISTORY, lookahead=LOOKAHEAD, train=len(tr), val=len(va))
    model = Segmenter(features).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.001)
    train_loader = DataLoader(tr, batch_size=batch, shuffle=True, collate_fn=collate)
    val_loader = DataLoader(va, batch_size=batch, collate_fn=collate)
    best, stale, history = -math.inf, 0, []
    last = out / "last.pt"
    if last.exists():
        state = torch.load(last, map_location="cpu", weights_only=True)
        if not resume or state["config"] != config:
            raise ValueError("Choose a new RUN_ID for changed data/settings")
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        best, stale, history = state["best"], state["stale"], state["history"]
    elif (out / "best.pt").exists():
        raise ValueError("Incomplete run, choose a new RUN_ID")

    def save(name, state):
        temp = out / (name + ".tmp")
        torch.save(state, temp)
        temp.replace(out / name)

    print(device, config)
    for epoch in range(len(history), epochs):
        if stale >= patience:
            break
        random.seed(seed + epoch)
        torch.manual_seed(seed + epoch)
        model.train()
        total = 0.
        for data in train_loader:
            x, y, w, onset, valid = (v.to(device) for v in data)
            opt.zero_grad(set_to_none=True)
            loss = loss_for(model(x), y, w, onset, valid)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            opt.step()
            total += loss.item() * len(x)
        metrics = evaluate(model, val_loader, device)
        history.append(dict(epoch=epoch+1, train_loss=total / len(tr), **metrics))
        print(" ".join(f"{k}={v:.4f}" for k, v in history[-1].items()), flush=True)
        checkpoint = dict(config=config, model=model.state_dict(), epoch=epoch+1)
        if metrics["macro_f1"] > best:
            best, stale = metrics["macro_f1"], 0
            save("best.pt", checkpoint)
        else:
            stale += 1
        save("last.pt", dict(**checkpoint, optimizer=opt.state_dict(), best=best,
                             stale=stale, history=history))
        (out / "history.json").write_text(json.dumps(history, indent=2))
    model.load_state_dict(torch.load(out / "best.pt", map_location=device, weights_only=True)["model"])
    return model.cpu().eval(), history


def export_tcn(model, example_x, out):
    import json
    import onnxruntime as ort
    path = out / "segmenter.onnx"
    x = torch.from_numpy(example_x[None])
    model.cpu().eval()
    torch.onnx.export(model, x, str(path), input_names=["features"], output_names=["logits"],
                      dynamic_axes={k: {0: "batch", 1: "frames"} for k in ("features", "logits")},
                      opset_version=17, dynamo=False)
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    for sample in (x, x[:, :max(1, x.shape[1]//2)]):
        actual = session.run(None, {"features": sample.numpy()})[0]
        np.testing.assert_allclose(actual, model(sample).detach().numpy(), atol=1e-4, rtol=1e-4)
    spec = dict(version=VERSION, fps=FPS, input=["batch", "frames", x.size(-1)],
                output=[*PHASES, "SIGN_ONSET"], history=HISTORY, lookahead=LOOKAHEAD,
                activation="softmax first four, sigmoid last", preprocessing="auto20.stream_features")
    path.with_suffix(".json").write_text(json.dumps(spec, indent=2))
    return path
