import argparse
import hashlib
import json
import os
import random
import re
import shutil
from collections import defaultdict
from datetime import datetime

import cv2
import numpy as np


STATE_CODES = [
    "AN", "AP", "AR", "AS", "BR", "CG", "CH", "DD", "DL", "DN", "GA", "GJ",
    "HP", "HR", "JH", "JK", "KA", "KL", "LA", "LD", "MH", "ML", "MN", "MP",
    "MZ", "NL", "OD", "PB", "PY", "RJ", "SK", "TG", "TN", "TR", "TS", "UK", "UP",
    "WB",
]
SERIES_LETTERS = "ABCDEFGHJKLMNPQRSTUVWXYZ"
ALNUM = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
PLATE_PATTERNS = [
    re.compile(r"^[A-Z]{2}[0-9]{1,2}[A-Z]{1,3}[0-9]{4}$"),
    re.compile(r"^[A-Z]{2}[0-9]{2}[A-Z]{2}[0-9]{4}$"),
]


def clean_plate(text):
    if text is None:
        return ""
    text = re.sub(r"[^A-Z0-9]", "", str(text).upper())
    if len(text) < 6 or len(text) > 11:
        return ""
    return text


def looks_like_plate(text):
    text = clean_plate(text)
    if not text:
        return False
    return any(p.fullmatch(text) for p in PLATE_PATTERNS)


def sha1_file(path):
    hasher = hashlib.sha1()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


def safe_token(text):
    token = re.sub(r"[^A-Za-z0-9_.-]", "_", str(text))
    token = token.strip("._")
    return token[:80] if token else "x"


def collect_real_samples(events_jsonl, min_support, min_conf):
    samples = []
    if not os.path.exists(events_jsonl):
        return samples

    with open(events_jsonl, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError:
                continue

            plate = clean_plate(payload.get("plate", ""))
            support = float(payload.get("support", 0.0) or 0.0)
            conf = float(payload.get("best_conf", 0.0) or 0.0)
            crop_rel = payload.get("crop_image", "")
            crop_path = os.path.abspath(crop_rel) if crop_rel else ""

            if not plate or not looks_like_plate(plate):
                continue
            if support < min_support or conf < min_conf:
                continue
            if not crop_path or not os.path.exists(crop_path):
                continue

            samples.append(
                {
                    "label": plate,
                    "image_path": crop_path,
                    "source": "real_event",
                    "support": support,
                    "conf": conf,
                    "timestamp": payload.get("timestamp", ""),
                }
            )
    return samples


def parse_low_conf_suggestion(meta_txt_path):
    if not os.path.exists(meta_txt_path):
        return ""
    suggestion = ""
    with open(meta_txt_path, "r", encoding="utf-8") as f:
        for row in f:
            row = row.strip()
            if row.startswith("selected_text="):
                suggestion = row.split("=", 1)[1].strip()
                break
    suggestion = clean_plate(suggestion)
    if looks_like_plate(suggestion):
        return suggestion
    return ""


def build_review_queue(low_conf_dir, out_path):
    if not os.path.isdir(low_conf_dir):
        return 0

    rows = []
    for name in sorted(os.listdir(low_conf_dir)):
        if not name.lower().endswith(".jpg"):
            continue
        img_path = os.path.abspath(os.path.join(low_conf_dir, name))
        txt_path = os.path.splitext(img_path)[0] + ".txt"
        suggestion = parse_low_conf_suggestion(txt_path)
        rows.append((img_path, suggestion))

    if not rows:
        return 0

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("image_path\tsuggested_label\n")
        for img_path, suggestion in rows:
            f.write(f"{img_path}\t{suggestion}\n")
    return len(rows)


def random_plate(rng):
    state = rng.choice(STATE_CODES)
    rto_len = rng.choice([1, 2])
    series_len = rng.choice([1, 2, 3])
    rto = "".join(rng.choice("0123456789") for _ in range(rto_len))
    series = "".join(rng.choice(SERIES_LETTERS) for _ in range(series_len))
    tail = "".join(rng.choice("0123456789") for _ in range(4))
    return f"{state}{rto}{series}{tail}"


def render_synthetic_plate(text, rng):
    w = rng.randint(220, 320)
    h = rng.randint(56, 90)
    plate = np.full((h, w, 3), rng.randint(215, 255), dtype=np.uint8)
    border_color = rng.randint(10, 45)
    cv2.rectangle(plate, (0, 0), (w - 1, h - 1), (border_color, border_color, border_color), 2)

    for _ in range(rng.randint(2, 6)):
        x = rng.randint(2, max(2, w - 4))
        y = rng.randint(2, max(2, h - 4))
        color = rng.randint(180, 255)
        cv2.circle(plate, (x, y), rng.randint(1, 2), (color, color, color), -1)

    font = rng.choice(
        [
            cv2.FONT_HERSHEY_SIMPLEX,
            cv2.FONT_HERSHEY_DUPLEX,
            cv2.FONT_HERSHEY_TRIPLEX,
            cv2.FONT_HERSHEY_COMPLEX,
        ]
    )
    scale = rng.uniform(0.85, 1.25)
    thick = rng.randint(1, 3)
    (tw, th), _ = cv2.getTextSize(text, font, scale, thick)
    x = max(8, (w - tw) // 2 + rng.randint(-10, 10))
    y = max(th + 4, (h + th) // 2 + rng.randint(-4, 6))
    text_color = rng.randint(0, 35)
    cv2.putText(plate, text, (x, y), font, scale, (text_color, text_color, text_color), thick, cv2.LINE_AA)

    canvas_h = rng.randint(96, 164)
    canvas_w = rng.randint(320, 640)
    canvas = np.full((canvas_h, canvas_w, 3), rng.randint(10, 140), dtype=np.uint8)
    px = rng.randint(10, max(10, canvas_w - w - 10))
    py = rng.randint(10, max(10, canvas_h - h - 10))
    canvas[py : py + h, px : px + w] = plate

    pts1 = np.float32(
        [
            [px, py],
            [px + w - 1, py],
            [px + w - 1, py + h - 1],
            [px, py + h - 1],
        ]
    )
    shift = max(4, int(min(w, h) * 0.12))
    pts2 = pts1 + np.float32(
        [
            [rng.randint(-shift, shift), rng.randint(-shift, shift)],
            [rng.randint(-shift, shift), rng.randint(-shift, shift)],
            [rng.randint(-shift, shift), rng.randint(-shift, shift)],
            [rng.randint(-shift, shift), rng.randint(-shift, shift)],
        ]
    )
    mat = cv2.getPerspectiveTransform(pts1, pts2)
    warped = cv2.warpPerspective(canvas, mat, (canvas_w, canvas_h), borderMode=cv2.BORDER_REPLICATE)

    if rng.random() < 0.75:
        k = rng.choice([3, 5])
        warped = cv2.GaussianBlur(warped, (k, k), rng.uniform(0.5, 1.4))
    if rng.random() < 0.40:
        noise = np.random.normal(0, rng.uniform(4, 12), warped.shape).astype(np.float32)
        warped = np.clip(warped.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    if rng.random() < 0.35:
        alpha = rng.uniform(0.65, 1.20)
        beta = rng.uniform(-22, 28)
        warped = cv2.convertScaleAbs(warped, alpha=alpha, beta=beta)

    gx1 = int(max(0, min(canvas_w - 2, pts2[:, 0].min() - 8)))
    gy1 = int(max(0, min(canvas_h - 2, pts2[:, 1].min() - 8)))
    gx2 = int(max(gx1 + 2, min(canvas_w, pts2[:, 0].max() + 8)))
    gy2 = int(max(gy1 + 2, min(canvas_h, pts2[:, 1].max() + 8)))
    crop = warped[gy1:gy2, gx1:gx2]
    if crop.size == 0:
        crop = warped
    return crop


def generate_synth_samples(count, seed):
    rng = random.Random(seed)
    samples = []
    for _ in range(count):
        label = random_plate(rng)
        img = render_synthetic_plate(label, rng)
        samples.append({"label": label, "image": img, "source": "synthetic"})
    return samples


def stratified_split(records, train_ratio, val_ratio, seed):
    rng = random.Random(seed)
    by_label = defaultdict(list)
    for rec in records:
        by_label[rec["label"]].append(rec)

    train, val, test = [], [], []
    for _, rows in sorted(by_label.items()):
        rng.shuffle(rows)
        n = len(rows)
        if n == 1:
            train.extend(rows)
            continue
        n_train = max(1, int(round(n * train_ratio)))
        n_val = int(round(n * val_ratio))
        n_test = n - n_train - n_val
        if n_test < 0:
            n_test = 0
        while (n_train + n_val + n_test) > n:
            if n_val > 0:
                n_val -= 1
            elif n_test > 0:
                n_test -= 1
            else:
                n_train -= 1
        if n_train < 1:
            n_train = 1
        cut1 = n_train
        cut2 = min(n, cut1 + n_val)
        train.extend(rows[:cut1])
        val.extend(rows[cut1:cut2])
        test.extend(rows[cut2:])
    rng.shuffle(train)
    rng.shuffle(val)
    rng.shuffle(test)
    return train, val, test


def write_manifest(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(f"{r['rel_path']}\t{r['label']}\n")


def main():
    parser = argparse.ArgumentParser(
        description="Build CRNN training dataset from ANPR events + optional synthetic data."
    )
    parser.add_argument("--events-jsonl", default="anpr_events.jsonl")
    parser.add_argument("--low-conf-dir", default="low_conf_logs")
    parser.add_argument("--out-dir", default="crnn_dataset")
    parser.add_argument("--min-support", type=float, default=0.70)
    parser.add_argument("--min-conf", type=float, default=0.70)
    parser.add_argument("--max-real-per-plate", type=int, default=150)
    parser.add_argument("--synth-count", type=int, default=3000)
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--clean", action="store_true", help="Delete existing out-dir first")
    args = parser.parse_args()

    out_dir = os.path.abspath(args.out_dir)
    images_real_dir = os.path.join(out_dir, "images", "real")
    images_synth_dir = os.path.join(out_dir, "images", "synth")
    labels_dir = os.path.join(out_dir, "labels")

    if args.clean and os.path.isdir(out_dir):
        shutil.rmtree(out_dir)

    os.makedirs(images_real_dir, exist_ok=True)
    os.makedirs(images_synth_dir, exist_ok=True)
    os.makedirs(labels_dir, exist_ok=True)

    real_samples = collect_real_samples(
        os.path.abspath(args.events_jsonl), args.min_support, args.min_conf
    )
    dedup_hash = set()
    by_plate = defaultdict(list)
    for sample in real_samples:
        try:
            h = sha1_file(sample["image_path"])
        except OSError:
            continue
        if h in dedup_hash:
            continue
        dedup_hash.add(h)
        by_plate[sample["label"]].append(sample)

    rng = random.Random(args.seed)
    selected_real = []
    for label, rows in sorted(by_plate.items()):
        rng.shuffle(rows)
        selected_real.extend(rows[: max(1, args.max_real_per_plate)])

    output_records = []
    real_count = 0
    for idx, sample in enumerate(selected_real, start=1):
        label = sample["label"]
        ext = os.path.splitext(sample["image_path"])[1].lower()
        ext = ext if ext in {".jpg", ".jpeg", ".png", ".bmp", ".webp"} else ".jpg"
        new_name = f"real_{idx:06d}_{safe_token(label)}{ext}"
        dst_abs = os.path.join(images_real_dir, new_name)
        shutil.copy2(sample["image_path"], dst_abs)
        rel = os.path.relpath(dst_abs, out_dir).replace("\\", "/")
        output_records.append(
            {
                "rel_path": rel,
                "label": label,
                "source": "real_event",
            }
        )
        real_count += 1

    synth_records = generate_synth_samples(max(0, int(args.synth_count)), args.seed + 101)
    synth_count = 0
    for idx, sample in enumerate(synth_records, start=1):
        label = sample["label"]
        new_name = f"synth_{idx:06d}_{safe_token(label)}.jpg"
        dst_abs = os.path.join(images_synth_dir, new_name)
        cv2.imwrite(dst_abs, sample["image"])
        rel = os.path.relpath(dst_abs, out_dir).replace("\\", "/")
        output_records.append(
            {
                "rel_path": rel,
                "label": label,
                "source": "synthetic",
            }
        )
        synth_count += 1

    if not output_records:
        raise SystemExit("No samples found. Check anpr_events.jsonl or lower min-support/min-conf.")

    train_ratio = max(0.50, min(0.95, float(args.train_ratio)))
    val_ratio = max(0.01, min(0.30, float(args.val_ratio)))
    train_rows, val_rows, test_rows = stratified_split(
        output_records, train_ratio, val_ratio, args.seed
    )

    all_path = os.path.join(labels_dir, "all.tsv")
    train_path = os.path.join(labels_dir, "train.tsv")
    val_path = os.path.join(labels_dir, "val.tsv")
    test_path = os.path.join(labels_dir, "test.tsv")

    write_manifest(all_path, output_records)
    write_manifest(train_path, train_rows)
    write_manifest(val_path, val_rows)
    write_manifest(test_path, test_rows)

    review_queue_path = os.path.join(labels_dir, "review_queue.tsv")
    review_count = build_review_queue(os.path.abspath(args.low_conf_dir), review_queue_path)

    summary = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "out_dir": out_dir,
        "real_samples": real_count,
        "synthetic_samples": synth_count,
        "total_samples": len(output_records),
        "train_samples": len(train_rows),
        "val_samples": len(val_rows),
        "test_samples": len(test_rows),
        "unique_labels": len({x["label"] for x in output_records}),
        "review_queue_samples": review_count,
        "events_jsonl": os.path.abspath(args.events_jsonl),
        "low_conf_dir": os.path.abspath(args.low_conf_dir),
        "min_support": float(args.min_support),
        "min_conf": float(args.min_conf),
    }
    summary_path = os.path.join(out_dir, "summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    readme_path = os.path.join(out_dir, "README.txt")
    with open(readme_path, "w", encoding="utf-8") as f:
        f.write("CRNN Dataset Build Output\n")
        f.write("=========================\n\n")
        f.write("Files:\n")
        f.write("- labels/all.tsv    -> all image_path<TAB>label\n")
        f.write("- labels/train.tsv  -> train split\n")
        f.write("- labels/val.tsv    -> validation split\n")
        f.write("- labels/test.tsv   -> test split\n")
        f.write("- labels/review_queue.tsv -> low-confidence crops for manual labeling\n")
        f.write("- summary.json\n\n")
        f.write("Note:\n")
        f.write(
            "Real samples are auto-labeled from ANPR events. Please manually verify real labels "
            "before final training.\n"
        )

    print(
        f"Dataset ready at: {out_dir}\n"
        f"real={real_count}, synth={synth_count}, total={len(output_records)}\n"
        f"train={len(train_rows)}, val={len(val_rows)}, test={len(test_rows)}\n"
        f"review_queue={review_count}"
    )


if __name__ == "__main__":
    main()