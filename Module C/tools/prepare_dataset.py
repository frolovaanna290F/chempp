"""Rebuild the grouped YOLO corpus from the original photos and the labelled video."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ROI = (48, 78, 381, 394)
SPLITS = {0: "train", 1: "val", 2: "train", 3: "test", 4: "train", 5: "val",
          6: "train", 7: "train", 8: "test"}
EMPTY = {24: 0, 60: 0, 108: 0, 168: 0, 216: 0, 252: 0,
         636: 1, 972: 2, 1284: 3, 2100: 6, 2736: 8, 2796: 8}
NAMES = ["box1", "box2", "box3"]

WHOLE = {
    18: (63, 24, 150, 88), 19: (62, 80, 155, 134),
    20: (60, 61, 154, 127), 21: (60, 80, 153, 135),
    26: (54, 43, 160, 137), 27: (59, 81, 153, 136),
    28: (59, 81, 153, 136), 29: (64, 34, 149, 96),
    30: (60, 81, 154, 135), 31: (58, 68, 158, 133),
    32: (60, 80, 155, 133), 33: (60, 65, 155, 131),
    34: (60, 80, 155, 133), 35: (61, 61, 151, 125),
    36: (60, 80, 154, 134), 37: (60, 80, 154, 134),
    38: (65, 37, 150, 97), 39: (60, 80, 154, 134),
    40: (57, 57, 157, 125), 41: (59, 80, 154, 135),
    42: (59, 80, 154, 135), 43: (59, 80, 154, 135),
    44: (59, 80, 154, 135), 45: (59, 80, 154, 135),
    46: (64, 32, 149, 92), 47: (59, 80, 154, 135),
}
PHOTO_GROUPS = {1: (4, 5, 6, 7, 8), 2: (9, 10, 11, 14, 16, 17),
                3: (18, 19, 20, 21), 4: (22, 23, 24, 25),
                5: (26, 27, 28, 29, 30), 6: (31, 32, 33, 34),
                7: (35, 36, 37, 38, 39), 8: tuple(range(40, 48))}
PASS_CLASS = {1: 2, 2: 0, 3: 1, 4: 1, 5: 0, 6: 2, 7: 1, 8: 0}
PHOTO_FRAME = {4:393, 5:409, 6:427, 7:524, 8:564, 9:679, 10:712, 11:775,
              14:806, 16:838, 17:869, 18:998, 19:1013, 20:1160, 21:1183,
              22:1325, 23:1369, 24:1447, 25:1461, 26:1559, 27:1575, 28:1643,
              29:1688, 30:1702, 31:1822, 32:1834, 33:1980, 34:1998, 35:2151,
              36:2163, 37:2197, 38:2298, 39:2311, 40:2433, 41:2442, 42:2517,
              43:2444, 44:2505, 45:2524, 46:2564, 47:2582}


def yolo_box(xyxy):
    left, top, right, bottom = ROI
    x1, y1, x2, y2 = xyxy
    x1, x2 = max(x1, left), min(x2, right)
    y1, y2 = max(y1, top), min(y2, bottom)
    if x2 <= x1 or y2 <= y1:
        raise ValueError(f"No visible box inside ROI: {xyxy}")
    return ((x1 + x2 - 2 * left) / (2 * (right - left)),
            (y1 + y2 - 2 * top) / (2 * (bottom - top)),
            (x2 - x1) / (right - left), (y2 - y1) / (bottom - top))


def vary_paint(image, group, box, rng):
    """Reduce the correlation of a particular paint colour with a package type."""
    x1, y1, x2, y2 = (int(value) for value in box)
    sample = image.copy()
    patch = sample[y1:y2, x1:x2]
    h, w = patch.shape[:2]
    if group in (6, 7):
        hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
        lo, hi = (35, 100) if group == 6 else (15, 41)
        mask = cv2.inRange(hsv, (lo, 85, 45), (hi, 255, 255))
        mask = cv2.dilate(mask, np.ones((5, 5), np.uint8))
        patch[:] = cv2.inpaint(patch, mask, 5, cv2.INPAINT_TELEA)
        if rng.random() < 0.6:
            return sample
    paint = (74, 164, 8) if rng.random() < 0.5 else (9, 215, 246)
    mask = np.zeros((h, w), np.uint8)
    cx = rng.uniform(0.35, 0.65) * w
    cy = rng.uniform(0.35, 0.60) * h
    for _ in range(5):
        center = (int(cx + rng.uniform(-0.15, 0.15)*w), int(cy + rng.uniform(-0.1, 0.1)*h))
        size = (int(rng.uniform(0.08, 0.19)*w), int(rng.uniform(0.10, 0.22)*h))
        cv2.ellipse(mask, center, size, rng.uniform(-50, 50), 0, 360, 255, -1)
    alpha = cv2.GaussianBlur(mask, (5, 5), 1.3)[..., None] * (rng.uniform(0.70, 0.96) / 255)
    patch[:] = patch * (1 - alpha) + np.array(paint) * alpha
    return sample


def prepare(source, reference, dataset):
    if any((dataset / "images").glob("*/*.jpg")):
        raise ValueError("Choose an empty dataset directory to rebuild the images.")
    for split in set(SPLITS.values()):
        for folder in ("images", "labels"):
            (dataset / folder / split).mkdir(parents=True, exist_ok=True)
    records = []
    seen = {}
    rng = np.random.default_rng(2)
    marker_rows = []
    ref = json.loads(reference.read_text())
    positive = {int(k): v for k, v in ref["frames"].items() if v}
    if not positive:
        raise ValueError("Video reference contains no annotated packages")

    def add(stem, group, image, boxes, source_id):
        split = SPLITS[group]
        image = cv2.resize(image, (640, 480), interpolation=cv2.INTER_AREA)
        left, top, right, bottom = ROI
        crop = image[top:bottom, left:right]
        digest = hashlib.sha256(crop.tobytes()).hexdigest()
        if digest in seen:
            if seen[digest] != split:
                raise ValueError(f"Image in multiple splits: {source_id}")
            return
        seen[digest] = split
        out = dataset / "images" / split / f"{stem}.jpg"
        if not cv2.imwrite(str(out), crop, [cv2.IMWRITE_JPEG_QUALITY, 94]):
            raise OSError(out)
        labels = []
        for cls, xyxy in boxes:
            encoded = " ".join(f"{n:.6f}" for n in yolo_box(xyxy))
            labels.append(f"{cls} {encoded}\n")
        (dataset / "labels" / split / f"{stem}.txt").write_text("".join(labels))
        records.append([stem, split, group, source_id, len(labels), digest])
        if split == "train" and boxes and not stem.startswith("aug_"):
            synthetic = vary_paint(image, group, boxes[0][1], rng)
            add("aug_" + stem, group, synthetic, boxes, "augmentation:" + stem)

    photos = source / "YOLO/original_img_lab"
    for group, numbers in PHOTO_GROUPS.items():
        cls = PASS_CLASS[group]
        for num in numbers:
            stem = f"frame{num}"
            image = cv2.imread(str(photos / "images" / f"{stem}.png"))
            if image is None:
                raise OSError(f"Missing original photo {stem}.png")
            if num in WHOLE:
                xyxy = [value * 2 for value in WHOLE[num]]
                for row in (photos / "labels" / f"{stem}.txt").read_text().splitlines():
                    cls_id, cx, cy, w, h = row.split()
                    if cls_id == "3":
                        marker_rows.append([stem, group, cx, cy, w, h])
            else:
                rows = (photos / "labels" / f"{stem}.txt").read_text().splitlines()
                row = next(row for row in rows if int(row.split()[0]) == cls)
                x, y, w, h = map(float, row.split()[1:])
                xyxy = [(x-w/2)*640, (y-h/2)*480, (x+w/2)*640, (y+h/2)*480]
            match = PHOTO_FRAME[num]
            if match in positive:
                continue
            stable = next(p["stable_s"] for p in ref["passes"] if p["id"] == group)
            for start, end in stable:
                seconds = match / ref["fps"]
                if start <= seconds <= end:
                    same_pose = [i for i in positive if start <= i/ref["fps"] <= end]
                    nearest = min(same_pose, key=lambda i: abs(i-match))
                    xyxy = positive[nearest][0]["bbox"]
                    break
            else:
                if 260 <= xyxy[3] <= 278 and xyxy[1] >= 146:
                    xyxy[3] = 287 if group == 4 else 295
            add(f"photo{num:02}", group, image, [(cls, xyxy)], f"photo:{stem}")
    if hashlib.sha256((source / "video.webm").read_bytes()).hexdigest() != ref["sha256"]:
        raise ValueError("Video bytes differ from the annotated recording")
    video = cv2.VideoCapture(str(source / "video.webm"))
    if not video.isOpened():
        raise ValueError("Cannot open source video.webm")
    try:
        for index in range(max(max(positive), max(EMPTY)) + 1):
            ok, frame = video.read()
            if not ok:
                raise ValueError(f"Missing video frame {index}")
            if index in EMPTY:
                if ref["frames"].get(str(index)) != []:
                    raise ValueError(f"Unverified background frame {index}")
                add(f"video{index:04}", EMPTY[index], frame, [], f"video:{index}")
                continue
            if index not in positive:
                continue
            objects = positive[index]
            group = int(objects[0]["pass_id"])
            if any(int(obj["pass_id"]) != group for obj in objects):
                raise ValueError(f"Mixed physical passes in frame {index}")
            boxes = [(NAMES.index(obj["base_class"]), obj["bbox"]) for obj in objects]
            add(f"video{index:04}", group, frame, boxes, f"video:{index}")
    finally:
        video.release()
    with (dataset / "manifest.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["image", "split", "pass_id", "source", "boxes", "crop_sha256"])
        writer.writerows(records)
    with (dataset / "original_markers.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["source_photo", "pass_id", "full_image_center_x", "full_image_center_y",
                         "full_image_width", "full_image_height"])
        writer.writerows(marker_rows)
    (dataset / "data.yaml").write_text(
        "train: images/train\nval: images/val\ntest: images/test\n"
        "names: [box1, box2, box3]\n")
    for split in ("train", "val", "test"):
        print(split, sum(row[1] == split for row in records))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="directory with YOLO/ and video.webm")
    parser.add_argument("--reference", type=Path, default=ROOT / "reference/video.json")
    parser.add_argument("--out", type=Path, default=ROOT / "dataset")
    args = parser.parse_args()
    prepare(args.source, args.reference, args.out)
