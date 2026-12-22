"""Offline precision study. Run from project root with PYTHONPATH=src."""

import argparse
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
from scipy import ndimage as ndi
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from pcb_inspect.data import extract_tiles, parse_deeppcb_manifest, split_boards_leak_free
from pcb_inspect.metrics import softmax

ROOT = "data/raw/DeepPCB"
CACHE = Path("data/processed/precision")
MODEL = "artifacts/pcb_inspect_int8_qop.onnx"


def grid(a):
    return a.reshape(10, 64, 10, 64).transpose(0, 2, 1, 3).reshape(100, 64, 64)


def pixels(a):
    return a.reshape(10, 10, 64, 64).transpose(0, 2, 1, 3).reshape(640, 640)


def features(a, b):
    # Compare white/black geometry, suppressing JPEG noise. Compute filters
    # across tile boundaries so a clipped change has context on both sides.
    delta = (a > 127).astype(np.float32) - (b > 127)
    out = []
    for size in (3, 7, 13, 23):
        smooth = ndi.uniform_filter(delta, size)
        for sign in (1, -1):
            g = grid(smooth * sign)
            k = g.reshape(100, -1).argmax(1)
            edge = np.minimum(k % 64, k // 64)
            edge = np.minimum(edge, np.minimum(63 - k % 64, 63 - k // 64))
            out.extend(
                [
                    g.max((1, 2)),
                    edge,
                    g[:, 4:-4, 4:-4].max((1, 2)),
                    g[:, 10:-10, 10:-10].max((1, 2)),
                    (g > 0.22).sum((1, 2)),
                ]
            )
    for sign in (1, -1):
        mask = delta == sign
        out.append(grid(mask).sum((1, 2)))
        # Assign each connected change to the tile containing its midpoint.
        labels, _n = ndi.label(mask, np.ones((3, 3)))
        counts = np.bincount(labels.ravel())
        stats = np.zeros((100, 5))
        for i, sl in enumerate(ndi.find_objects(labels), 1):
            if counts[i] < 6:
                continue
            y, x = sl
            cy, cx = (y.start + y.stop) / 2, (x.start + x.stop) / 2
            j = int(cy // 64) * 10 + int(cx // 64)
            h, w = y.stop - y.start, x.stop - x.start
            stats[j] = np.maximum(
                stats[j],
                [counts[i], min(w, h), max(w, h), counts[i] / max(w, h), counts[i] ** 2 / (h * w)],
            )
        out.extend(stats.T)
    return np.column_stack(out)


def collect(boards, name):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    session = ort.InferenceSession(MODEL, opts, providers=["CPUExecutionProvider"])
    rows = []
    for i, board in enumerate(boards):
        t = extract_tiles([board])
        a, b = t.temp_tiles, t.test_tiles
        x, y = a.astype("f") / 255, b.astype("f") / 255
        logits = session.run(
            None, {session.get_inputs()[0].name: np.stack([x, y, (y - x) * 0.5 + 0.5], 1)}
        )[0]
        score = 1 - softmax(logits)[:, 0]
        f = features(pixels(a), pixels(b))
        rows.append(np.column_stack([t.labels, score, logits, f]))
        if i % 100 == 0:
            print(name, i, flush=True)
    CACHE.mkdir(exist_ok=True, parents=True)
    np.save(CACHE / f"{name}.npy", np.vstack(rows))


def splits():
    return split_boards_leak_free(parse_deeppcb_manifest(ROOT, "trainval.txt"), [], seed=42)[:2]


def overlapping_alerts(v, z):
    fp = (z[:, 0] == 0) & (z[:, 1] >= 0.245)
    return sum(
        any(
            box.x1 < x + 64 and box.y1 < y + 64 and box.x2 > x and box.y2 > y
            for box in v[k // 100].boxes
        )
        for k in np.where(fp)[0]
        for x, y in [(k % 10 * 64, k % 100 // 10 * 64)]
    )


def stats(z, s, cut):
    y = z[:, 0] > 0
    flag = s >= cut
    tp = int((flag & y).sum())
    return {
        "cut": float(cut),
        "precision": tp / int(flag.sum()),
        "recall": tp / int(y.sum()),
        "missed": int(y.sum()) - tp,
        "false_alerts": int(flag.sum()) - tp,
        "boards_flagged": int(flag.reshape(-1, 100).any(1).sum()),
        "boards_with_true_alert": int((flag & y).reshape(-1, 100).any(1).sum()),
    }


def fit(z):
    y = z[:, 0] > 0

    def trees():
        return HistGradientBoostingClassifier(
            max_leaf_nodes=15,
            max_iter=120,
            min_samples_leaf=40,
            l2_regularization=2,
            early_stopping=False,
            random_state=42,
        )

    return {
        "geometry": (9, trees().fit(z[:, 9:], y)),
        "linear_fusion": (
            1,
            make_pipeline(StandardScaler(), LogisticRegression(max_iter=500)).fit(z[:, 1:], y),
        ),
        "tree_fusion": (1, trees().fit(z[:, 1:], y)),
    }


def scores(z, models):
    return {
        "onnx": z[:, 1],
        **{name: m.predict_proba(z[:, start:])[:, 1] for name, (start, m) in models.items()},
    }


def validate(v, z, models):
    result = {"current": stats(z, z[:, 1], 0.245)}
    for name, s in scores(z, models).items():
        positives = np.sort(s[z[:, 0] > 0])
        cut = positives[len(positives) // 100]  # >=99% recall with a small safety margin
        result[name] = stats(z, s, cut)
    print("validation false alerts overlapping annotated boxes", overlapping_alerts(v, z))
    print(json.dumps(result, indent=2))
    return result


def windows(a):
    a = np.pad(a, 32, mode="reflect")
    return np.lib.stride_tricks.sliding_window_view(a, (64, 64))[::32, ::32].reshape(-1, 64, 64)


def context(boards, name):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    session = ort.InferenceSession(MODEL, opts, providers=["CPUExecutionProvider"])
    rows = []
    for i, board in enumerate(boards):
        t = extract_tiles([board])
        x, y = [windows(pixels(a)).astype("f") / 255 for a in (t.temp_tiles, t.test_tiles)]
        inp = np.stack([x, y, (y - x) * 0.5 + 0.5], 1)
        logits = np.vstack(
            [
                session.run(None, {session.get_inputs()[0].name: batch})[0]
                for batch in np.array_split(inp, 5)
            ]
        )
        p = (1 - softmax(logits)[:, 0]).reshape(21, 21)
        g = np.lib.stride_tricks.sliding_window_view(np.pad(p, 1), (5, 5))[::2, ::2].reshape(
            100, 5, 5
        )
        # Rotation-invariant summaries of overlapping windows and their neighbors
        feats = []
        for j in range(4):
            r = np.rot90(g, j, (1, 2))
            feats.append(
                np.column_stack(
                    [
                        r[:, 1, 2],
                        r[:, 0, 2],
                        r[:, 1, 1],
                        r[:, 0, 0],
                        r[:, 1, 2] - r[:, 0, 2],
                        r[:, 1, 1] - r[:, 0, 0],
                        r[:, 1, 1] - np.maximum(r[:, 0, 2], r[:, 2, 0]),
                        r[:, 1, 2] - np.maximum(r[:, 0, 1], r[:, 0, 3]),
                    ]
                )
            )
        rows.append(np.sort(np.stack(feats, 1), axis=1).reshape(100, -1))
        if i % 100 == 0:
            print(name, i, flush=True)
    np.save(CACHE / f"{name}_context.npy", np.vstack(rows))


def tensor(a, b):
    a, b = [(x > 127).astype("f") for x in (a, b)]
    return np.stack([a, b, a - b, abs(a - b)]).reshape(4, 160, 4, 160, 4).mean((2, 4))


def predict(boards, tags):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    sessions = [
        ort.InferenceSession(
            f"artifacts/context_{tag}.onnx", opts, providers=["CPUExecutionProvider"]
        )
        for tag in tags
    ]
    results = []
    for board in boards:
        t = extract_tiles([board])
        x = tensor(pixels(t.temp_tiles), pixels(t.test_tiles))
        views = np.stack([np.rot90(x, i, (1, 2)) for i in range(4)])
        scores = []
        for session in sessions:
            logits = session.run(None, {"views": views})[0][:, 0]
            scores.append(np.mean([np.rot90(g, -i) for i, g in enumerate(logits)], axis=0).ravel())
        results.append(scores)
    return np.concatenate(results, axis=1)


def calibrated(z, s):
    positives = np.sort(s[z[:, 0] > 0])
    return stats(z, s, positives[len(positives) // 100])


def select():
    tr, v = splits()
    train, z = [np.load(CACHE / f"{name}.npy") for name in ("train", "val")]
    result = validate(v, z, fit(train))
    expanded = [
        np.column_stack([data, np.load(CACHE / f"{name}_context.npy")])
        for name, data in [("train", train), ("val", z)]
    ]
    for key, s in scores(expanded[1], fit(expanded[0])).items():
        if key != "onnx":
            result["overlap_" + key] = calibrated(z, s)
    a, b = predict(v, ["cnn", "centers"])
    for tag, s in [("cnn", a), ("centers", b)]:
        diff = np.max(np.abs(s - np.load(CACHE / f"val_{tag}.npy")))
        print(tag, "maximum ONNX conversion difference", diff)
        assert diff < 0.001
    candidates = {"cnn": a, "centers": b, "cnn+centers": (a + b) / 2}
    for name, s in candidates.items():
        result[name] = calibrated(z, s)
    winner = max(candidates, key=lambda name: result[name]["precision"])
    record = {
        "train_images": len(tr),
        "val_images": len(v),
        "overlap_false_alerts": overlapping_alerts(v, z),
        "validation": result,
        "selected": winner,
        "cut": result[winner]["cut"],
    }
    print(json.dumps(record, indent=2))
    Path("reports/precision_selection.json").write_text(json.dumps(record, indent=2) + "\n")


def bootstrap(y, old, new):
    # Resample whole images, retaining the pairing between systems.
    idx = np.random.default_rng(42).integers(0, len(y) // 100, (5000, len(y) // 100))

    def total(mask):
        return mask.reshape(-1, 100).sum(1)[idx].sum(1)

    a, b = total(y & old), total(y & new)

    def interval(d):
        return np.percentile(d * 100, [2.5, 97.5]).tolist()

    return {
        "precision_pp": interval(b / total(new) - a / total(old)),
        "recall_pp": interval((b - a) / total(y)),
    }


def evaluate():
    frozen = json.loads(Path("reports/precision_selection.json").read_text())
    test = parse_deeppcb_manifest(ROOT, "test.txt")
    tr, v = splits()
    assert {b.board_id for b in test}.isdisjoint(b.board_id for b in tr + v)
    tags = frozen["selected"].split("+")
    cut = frozen["cut"]
    s = predict(test, tags).mean(0)
    collect(test, "test")
    z = np.load(CACHE / "test.npy")
    y = z[:, 0] > 0
    old, new = z[:, 1] >= 0.245, s >= cut
    report = {
        "selected": frozen["selected"],
        "test_images": len(test),
        "defective_tiles": int(y.sum()),
        "baseline": stats(z, z[:, 1], 0.245),
        "candidate": stats(z, s, cut),
        "recovered": int((y & ~old & new).sum()),
        "new_misses": int((y & old & ~new).sum()),
        "paired_bootstrap_95": bootstrap(y, old, new),
    }
    print(json.dumps(report, indent=2))
    Path("reports/precision_test.json").write_text(json.dumps(report, indent=2) + "\n")
    np.save(CACHE / "test_scores.npy", s)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["prepare", "select", "evaluate"])
    args = parser.parse_args()
    if args.action == "prepare":
        for boards, name in zip(splits(), ["train", "val"]):
            collect(boards, name)
            context(boards, name)
    elif args.action == "select":
        select()
    else:
        evaluate()
