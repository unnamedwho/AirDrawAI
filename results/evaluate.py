import pandas as pd
import numpy as np
from pathlib import Path

root = Path(__file__).resolve().parent

gt = pd.read_csv(root / "ground_truth.csv")
pred = pd.read_csv(root / "predictions.csv")
val = pd.read_csv(root / "validation_results.csv")
manifest = pd.read_csv(root / "test_images.csv")

assert len(manifest) == 80

coords = ["x1", "y1", "x2", "y2"]

def iou(a, b):
    x1, y1 = np.maximum(a[:2], b[:2])
    x2, y2 = np.minimum(a[2:], b[2:])

    intersection = max(0, x2-x1) * max(0, y2-y1)

    area_a = (a[2]-a[0]) * (a[3]-a[1])
    area_b = (b[2]-b[0]) * (b[3]-b[1])

    return intersection / (area_a + area_b - intersection + 1e-9)

def evaluate(model_name, threshold):

    aps = []
    total_tp = total_fp = total_fn = 0

    for cls in [0, 1, 2]:

        g = gt[gt.class_id == cls]

        p = pred[
            (pred.model == model_name) &
            (pred.class_id == cls)
        ].sort_values("confidence", ascending=False)

        matched = set()
        tp = []

        for _, detection in p.iterrows():

            candidates = g[g.image == detection.image]

            best_iou = 0
            best_id = None

            for idx, target in candidates.iterrows():

                if idx in matched:
                    continue

                score = iou(
                    detection[coords].to_numpy(dtype=float),
                    target[coords].to_numpy(dtype=float)
                )

                if score > best_iou:
                    best_iou = score
                    best_id = idx

            if best_iou >= 0.5:
                tp.append(1)
                matched.add(best_id)
            else:
                tp.append(0)

        tp = np.array(tp, dtype=int)
        fp = 1 - tp

        recall = np.cumsum(tp) / len(g)
        precision = np.cumsum(tp) / (
            np.cumsum(tp) + np.cumsum(fp) + 1e-9
        )

        # 101-point interpolated Average Precision
        ap = np.mean([
            max(precision[recall >= r], default=0)
            for r in np.linspace(0, 1, 101)
        ])

        aps.append(ap)

        # Fixed threshold selected on validation
        keep = p.confidence.to_numpy() >= threshold

        tp_count = int(tp[keep].sum())
        fp_count = int(fp[keep].sum())
        fn_count = len(g) - tp_count

        total_tp += tp_count
        total_fp += fp_count
        total_fn += fn_count

    return {
        "precision": total_tp / max(total_tp + total_fp, 1),
        "recall": total_tp / max(total_tp + total_fn, 1),
        "mAP50": np.mean(aps),
        "TP": total_tp,
        "FP": total_fp,
        "FN": total_fn
    }

rows = []

for row in val.itertuples(index=False):

    name = f"size{int(row.imgsz)}_seed{int(row.seed)}"

    metrics = evaluate(name, row.threshold)

    rows.append({
        "model": name,
        "seed": row.seed,
        "imgsz": row.imgsz,
        "threshold": row.threshold,
        **metrics
    })

results = pd.DataFrame(rows)

results.to_csv(root / "test_results.csv", index=False)

summary = results.groupby("imgsz")["mAP50"].agg(["mean", "std"])

summary.to_csv(root / "summary.csv")

print(results.round(4).to_string(index=False))

print("\nMean and Standard Deviation:")
print(summary.round(4))
