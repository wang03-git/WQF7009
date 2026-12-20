"""Recompute the report checks from the archived run without training.

Run python verify_results.py. To rebuild Figures 3 and 4, supply --images
pointing to the chest_xray directory containing test/NORMAL and test/PNEUMONIA.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

RUN = Path(__file__).resolve().parent / "WANG_TAOWEN_Assignment3_20261220T100625104348Z"


def rows(name):
    with (RUN / f"{name}.csv").open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def check_data():
    audit, data = rows("audit"), rows("manifest")
    assert len(audit) == 5856 and len(data) == 5371
    assert {r["file"] for r in audit if not r["exclusion"]} == {r["file"] for r in data}
    assert len({r["sha256"] for r in data}) == len(data)
    groups = {}
    for r in data:
        assert groups.setdefault(r["group"], r["split"]) == r["split"]
        assert (r["source"] == "test") == (r["split"] == "test")
    for r in rows("split_counts"):
        labels = [int(a["y"]) for a in data if a["split"] == r["split"]]
        assert [labels.count(k) for k in (0, 1)] == [int(r["NORMAL"]), int(r["PNEUMONIA"])]
    return {r["file"]: r for r in data if r["split"] == "test"}


def check_scores(test):
    config = json.loads((RUN / "settings.json").read_text())
    history = rows("history")
    ranked = sorted(history, key=lambda r: (-float(r["val_f1"]), float(r["val_loss"]),
                                           int(r["epoch"]), r["model"]))
    winner = ranked[0]["model"]
    assert winner == config["winner"] == "ResNet18"
    for r in rows("validation_selection"):
        best = next(a for a in ranked if a["model"] == r["model"])
        assert best == r
    predictions = rows("test_predictions")
    assert len(predictions) == len(test) == len({r["file"] for r in predictions})
    assert all(test[r["file"]]["y"] == r["y"] for r in predictions)
    y = np.array([int(r["y"]) for r in predictions])
    ix = np.random.default_rng(7009).integers(0, len(y), (5000, len(y)))
    samples = {}
    for r in rows("test_metrics"):
        model = r["model"]
        scores = np.array([float(p[model]) for p in predictions])
        pred = scores >= config["threshold"]
        tn, fp, fn, tp = np.bincount(2*y + pred, minlength=4).tolist()
        assert [tn, fp, fn, tp] == [int(r[k]) for k in ("TN", "FP", "FN", "TP")]
        f1 = 2*tp / (2*tp + fp + fn)
        diff = scores[y == 1, None] - scores[y == 0]
        auc = (diff > 0).mean() + .5*(diff == 0).mean()
        stats = dict(F1=f1, accuracy=(tp+tn)/len(y), precision=tp/(tp+fp),
                     recall=tp/(tp+fn), specificity=tn/(tn+fp), AUC=auc,
                     macro_F1=(f1 + 2*tn/(2*tn+fp+fn))/2)
        for key, value in stats.items():
            np.testing.assert_allclose(value, float(r[key]), atol=1e-7)
        samples[model] = 2*(y*pred)[ix].sum(1) / (y+pred)[ix].sum(1)
        print(model, "F1", round(f1, 6), "TN FP FN TP", tn, fp, fn, tp)
    for name in ("VGG16", "DenseNet121"):
        delta = samples[winner] - samples[name]
        print(winner, "minus", name, "95% paired percentile interval", np.percentile(delta, [2.5, 97.5]))
    for c in rows("cases"):
        r = next(p for p in predictions if p["file"] == c["file"])
        assert abs(float(r[winner])-float(c["pneumonia"])) < 1e-6
        assert c["target"] == c["predicted"] == ("PNEUMONIA" if float(r[winner]) >= .5 else "NORMAL")
        assert c["true"] == ("PNEUMONIA" if int(r["y"]) else "NORMAL")
        assert c["checkpoint"] == winner + ".pt"


def overlap(a, b):
    masks = []
    for m in (a, b):
        z = (m-m.min()) / np.ptp(m)
        k = int(.15*z.size)
        mask = z >= np.partition(z, -k)[-k]
        if mask.sum() != k:
            return np.nan
        masks.append(mask)
    return (masks[0] & masks[1]).sum() / (masks[0] | masks[1]).sum()


def check_maps(maps):
    print("Case | Grad-CAM vs RISE r | RISE repeat r | raw RISE span")
    for r in rows("xai_comparison"):
        key = r["case"]
        a, b, c = [maps[f"{method}_{key}"].ravel() for method in ("cam", "rise", "repeat")]
        for value, field in [(overlap(a, b), "method_IoU"), (overlap(b, c), "repeat_IoU"),
                             (np.ptp(b), "raw_span")]:
            np.testing.assert_allclose(value, float(r[field] or "nan"), equal_nan=True)
        # Descriptive within-image correlations. Pixels are spatially dependent.
        corr = np.corrcoef([a, b, c])
        print(f"{key} | {corr[0,1]:.3f} | {corr[1,2]:.3f} | {np.ptp(b):.6g}")


def panels(root, output, test, maps):
    import matplotlib.pyplot as plt
    from PIL import Image

    output.mkdir(exist_ok=True, parents=True)
    cases = rows("cases")
    for method, label in [("cam", "Grad-CAM"), ("rise", "RISE")]:
        fig, axes = plt.subplots(len(cases), 3, figsize=(10, 14), layout="constrained")
        for row, c in zip(axes, cases):
            with Image.open(root / c["file"]) as img:
                x = np.asarray(img.resize((224, 224), Image.Resampling.BILINEAR).convert("L"))
            assert hashlib.sha256(x).hexdigest() == test[c["file"]]["sha256"]
            m = maps[method + "_" + c["case"]]
            z = (m - m.min()) / np.ptp(m)
            gray = np.repeat(x[..., None] / 255., 3, axis=2)
            colour = plt.get_cmap("inferno")(z)[..., :3]
            alpha = .65 * z[..., None]
            row[0].imshow(gray)
            heat = row[1].imshow(z, cmap="inferno", vmin=0, vmax=1)
            row[2].imshow(gray*(1-alpha) + colour*alpha)
            row[0].set_title(f"{c['case']} · True {c['true']}\n{Path(c['file']).name}", fontsize=11)
            row[1].set_title(f"{label} · {c['target']}\nRaw span {np.ptp(m):.3g}", fontsize=11)
            row[2].set_title(f"Predicted {c['predicted']}\nPneumonia score {float(c['pneumonia']):.6f}", fontsize=11)
            for ax in row:
                ax.axis("off")
        fig.colorbar(heat, ax=axes[:, 2], shrink=.55, label="Relative support within each image")
        fig.savefig(output / f"{method}.png", dpi=220, bbox_inches="tight")
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path)
    parser.add_argument("--output", type=Path, default=Path("results/report"))
    args = parser.parse_args()
    test = check_data()
    check_scores(test)
    with np.load(RUN / "raw_maps.npz") as maps:
        check_maps(maps)
        if args.images:
            panels(args.images, args.output, test, maps)
