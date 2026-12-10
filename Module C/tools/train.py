"""Fine-tune YOLO26n and evaluate the selected checkpoint on held-out physical passes."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("YOLO_OFFLINE", "true")
os.environ.setdefault("YOLO_CONFIG_DIR", str(Path(tempfile.gettempdir()) / "module-v-yolo"))
os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "module-v-mpl"))
from ultralytics import YOLO, __version__
import torch
from torchvision.ops import box_iou


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def portable_weights(source, target):
    checkpoint = torch.load(source, map_location="cpu", weights_only=False)
    paths = dict(model="model/yolo26n.pt", data="dataset/data.yaml",
                 project="runs", save_dir="runs/boxes")
    checkpoint["train_args"].update(paths)
    if isinstance(getattr(checkpoint["model"], "args", None), dict):
        checkpoint["model"].args.update(paths)
    torch.save(checkpoint, target)


def operating_point(model, folder, split, size, device):
    """Measure per-frame localization, including misses and empty frames at conf 0.25."""
    ious = []
    matched, negatives, false_alarms = 0, 0, 0
    files = sorted((folder / "images" / split).glob("*.jpg"))
    for prediction in model.predict([str(p) for p in files], imgsz=size,
                                    device=device, conf=0.25, batch=8,
                                    verbose=False, stream=True):
        label = folder / "labels" / split / (Path(prediction.path).stem + ".txt")
        rows = label.read_text().splitlines()
        boxes = prediction.boxes.xyxy.cpu()
        if not rows:
            negatives += 1
            false_alarms += int(len(boxes) > 0)
            continue
        if len(rows) != 1:
            raise ValueError(f"Expected one marked package in {label}")
        _, x, y, w, h = map(float, rows[0].split())
        height, width = prediction.orig_shape
        target = torch.tensor([[(x-w/2)*width, (y-h/2)*height,
                                (x+w/2)*width, (y+h/2)*height]])
        best = float(box_iou(target, boxes).max()) if len(boxes) else 0
        ious.append(best)
        matched += int(best >= 0.5)
    return {"confidence": 0.25, "positive_frames": len(ious),
            "class_agnostic_mean_best_IoU_counting_misses": sum(ious) / len(ious),
            "positive_frames_IoU_at_least_0.5": matched,
            "empty_frames": negatives, "empty_frames_with_detections": false_alarms}


def evaluate(weights, data, split, directory, size, batch, device):
    model = YOLO(weights)
    result = model.val(data=str(data), split=split, imgsz=size, batch=batch,
                       device=device, workers=0, plots=False, verbose=False,
                       project=str(directory), name=split)
    classes = {}
    for i, cls in enumerate(result.box.ap_class_index):
        precision, recall, ap50, ap = result.box.class_result(i)
        classes[model.names[int(cls)]] = {
            "instances": int(result.nt_per_class[cls]),
            "precision": float(precision), "recall": float(recall),
            "mAP50": float(ap50), "mAP50-95": float(ap),
        }
    return {"mAP50": float(result.box.map50), "mAP50-95": float(result.box.map),
            "precision": float(result.box.mp), "recall": float(result.box.mr),
            "classes_present": classes,
            "operating_point": operating_point(model, data.parent, split, size, device)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--size", type=int, default=224)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--data", type=Path, default=ROOT / "dataset/data.yaml")
    parser.add_argument("--base", type=Path, default=ROOT / "model/yolo26n.pt")
    parser.add_argument("--output", type=Path, default=ROOT)
    parser.add_argument("--work-dir", type=Path, help="directory for training checkpoints")
    args = parser.parse_args()
    data = args.data.resolve()
    out = args.output.resolve()
    model_dir, metrics = out / "model", out / "metrics"
    model_dir.mkdir(exist_ok=True, parents=True)
    metrics.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(prefix="module-v-train-") as tmp:
        work = (args.work_dir or Path(tmp)).resolve()
        model = YOLO(args.base)
        model.train(data=str(data), imgsz=args.size, epochs=args.epochs,
                    batch=args.batch, device=args.device, seed=2, workers=0,
                    project=str(work), name="boxes", freeze=10,
                    optimizer="AdamW", lr0=0.002, warmup_epochs=1,
                    nbs=16, patience=0, amp=False, plots=False, cache=False,
                    hsv_h=0.008, hsv_s=0.3, hsv_v=0.2, degrees=8.0,
                    translate=0.09, scale=0.18, fliplr=0.5,
                    mosaic=0.15, close_mosaic=3)
        best = model_dir / "best.pt"
        portable_weights(model.trainer.best, best)
        csv_path = metrics / "epochs.csv"
        shutil.copyfile(model.trainer.csv, csv_path)
        with csv_path.open() as stream:
            epochs = list(csv.DictReader(stream))
        report = {"architecture": "YOLO26n", "base_sha256": file_hash(args.base),
                  "weights_sha256": file_hash(best), "seed": 2, "imgsz": args.size,
                  "epochs": len(epochs), "device": args.device,
                  "ultralytics": __version__, "torch": str(torch.__version__),
                  "train_passes": [2, 4, 6, 7], "val_passes": [1, 5],
                  "test_passes": [3, 8]}
        for split in ("val", "test"):
            report[split] = evaluate(best, data, split, work, args.size,
                                     args.batch, args.device)
        (metrics / "evaluation.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n")
        plot_loss(epochs, metrics / "loss.png")
        print(json.dumps(report, indent=2))


def plot_loss(rows, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.9))
    epochs = [int(row["epoch"]) for row in rows]
    for ax, metric, name in zip(axes, ("box_loss", "cls_loss"), ("Границы", "Класс упаковки")):
        for split, label in (("train", "Обучение"), ("val", "Валидация")):
            ax.plot(epochs, [float(row[f"{split}/{metric}"]) for row in rows],
                    linewidth=1.6, label=label)
        ax.set(xlabel="Эпоха", ylabel=metric, title=name)
        ax.grid(alpha=0.25)
        ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)

if __name__ == "__main__":
    main()
