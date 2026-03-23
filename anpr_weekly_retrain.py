import argparse
import json
import os
import pickle
import random
import re
import time
from datetime import datetime

import cv2
import numpy as np


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CHAR_SVM_PATH = os.path.join(BASE_DIR, "char_opencv_svm.dat")
CHAR_META_PATH = os.path.join(BASE_DIR, "char_opencv_svm_meta.pkl")
CHARSET_CANDIDATES = [
    "char_dataset",
    "char_dataset_1",
    "feedback_charset",
    os.path.join("17. OpenCV ML", "char_dataset"),
    "charset",
]
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
CLASS_BALANCE_CAP = int(os.getenv("ANPR_CLASS_BALANCE_CAP", "900"))
DEFAULT_TARGET_ACC = float(os.getenv("ANPR_TARGET_CHAR_ACC", "0.95"))
DEFAULT_VAL_RATIO = float(os.getenv("ANPR_VAL_RATIO", "0.20"))
DEFAULT_SEED = int(os.getenv("ANPR_TRAIN_SEED", "42"))
DEFAULT_REQUIRE_IMPROVEMENT = os.getenv("ANPR_REQUIRE_MODEL_IMPROVEMENT", "0") == "1"
DEFAULT_MIN_IMPROVEMENT = float(os.getenv("ANPR_MIN_MODEL_IMPROVEMENT", "0.000"))

SZ = 20
BIN_N = 16
AFFINE_FLAGS = cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR


def resolve_path(path):
    if os.path.isabs(path):
        return path
    return os.path.join(BASE_DIR, path)


def deskew(img):
    m = cv2.moments(img)
    if abs(m["mu02"]) < 1e-2:
        return img.copy()
    skew = m["mu11"] / m["mu02"]
    mat = np.float32([[1, skew, -0.5 * SZ * skew], [0, 1, 0]])
    return cv2.warpAffine(img, mat, (SZ, SZ), flags=AFFINE_FLAGS)


def hog(img):
    gx = cv2.Sobel(img, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(img, cv2.CV_32F, 0, 1)
    mag, ang = cv2.cartToPolar(gx, gy)
    bins = np.int32(BIN_N * ang / (2 * np.pi))
    bin_cells = bins[:10, :10], bins[10:, :10], bins[:10, 10:], bins[10:, 10:]
    mag_cells = mag[:10, :10], mag[10:, :10], mag[:10, 10:], mag[10:, 10:]
    hists = [np.bincount(b.ravel(), m.ravel(), BIN_N) for b, m in zip(bin_cells, mag_cells)]
    return np.hstack(hists).astype(np.float32)


def normalize_char_image(char_img):
    if len(char_img.shape) == 3:
        if char_img.shape[2] == 1:
            gray = char_img[:, :, 0]
        else:
            gray = cv2.cvtColor(char_img, cv2.COLOR_BGR2GRAY)
    else:
        gray = char_img

    _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if np.mean(bw) > 127:
        bw = cv2.bitwise_not(bw)

    ys, xs = np.where(bw > 0)
    if len(xs) == 0 or len(ys) == 0:
        return np.zeros((SZ, SZ), dtype=np.uint8)

    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    roi = bw[y0:y1, x0:x1]
    h, w = roi.shape
    if h <= 0 or w <= 0:
        return np.zeros((SZ, SZ), dtype=np.uint8)

    scale = min((SZ - 2) / float(w), (SZ - 2) / float(h))
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    resized = cv2.resize(roi, (new_w, new_h), interpolation=interp)

    canvas = np.zeros((SZ, SZ), dtype=np.uint8)
    x_off = (SZ - new_w) // 2
    y_off = (SZ - new_h) // 2
    canvas[y_off : y_off + new_h, x_off : x_off + new_w] = resized
    return canvas


def img_augmentation(img):
    kernel = np.ones((3, 3), np.uint8)
    h, w = img.shape
    center = (w // 2, h // 2)
    rot_p5 = cv2.getRotationMatrix2D(center, 5, 1.0)
    rot_n5 = cv2.getRotationMatrix2D(center, -5, 1.0)
    shift_r2 = np.float32([[1, 0, 2], [0, 1, 0]])
    shift_l2 = np.float32([[1, 0, -2], [0, 1, 0]])
    shift_r3 = np.float32([[1, 0, 3], [0, 1, 0]])
    shift_l3 = np.float32([[1, 0, -3], [0, 1, 0]])

    out = [
        img,
        cv2.GaussianBlur(img, (3, 3), 0),
        cv2.morphologyEx(img, cv2.MORPH_OPEN, kernel),
        cv2.erode(img, kernel),
        cv2.warpAffine(img, rot_p5, (w, h), borderValue=0),
        cv2.warpAffine(img, rot_n5, (w, h), borderValue=0),
        cv2.warpAffine(img, shift_r2, (w, h), borderValue=0),
        cv2.warpAffine(img, shift_l2, (w, h), borderValue=0),
        cv2.warpAffine(img, shift_r3, (w, h), borderValue=0),
        cv2.warpAffine(img, shift_l3, (w, h), borderValue=0),
    ]
    return out


def find_charset_dirs():
    seen = set()
    found = []
    for entry in CHARSET_CANDIDATES:
        path = resolve_path(entry)
        if not os.path.isdir(path):
            continue
        key = os.path.abspath(path).lower()
        if key in seen:
            continue
        seen.add(key)
        found.append(path)
    if not found:
        raise FileNotFoundError(
            "No charset folder found. Expected one of: " + ", ".join(CHARSET_CANDIDATES)
        )
    return found


def dataset_signature_for_dir(root_dir):
    count = 0
    newest = 0
    for label_name in sorted(os.listdir(root_dir)):
        label_dir = os.path.join(root_dir, label_name)
        if not os.path.isdir(label_dir):
            continue
        for file_name in os.listdir(label_dir):
            ext = os.path.splitext(file_name)[1].lower()
            if ext not in IMG_EXTS:
                continue
            path = os.path.join(label_dir, file_name)
            try:
                stat = os.stat(path)
            except OSError:
                continue
            count += 1
            newest = max(newest, int(stat.st_mtime_ns))
    return f"{count}:{newest}"


def dataset_signature(dataset_dirs):
    parts = []
    for directory in dataset_dirs:
        parts.append(
            f"{os.path.abspath(directory).lower()}:{dataset_signature_for_dir(directory)}"
        )
    return "|".join(parts)


def collect_class_files(dataset_dirs):
    class_files = {}
    for dataset_dir in dataset_dirs:
        for label_name in sorted(os.listdir(dataset_dir)):
            label = label_name.strip().upper()
            if len(label) != 1 or not re.match(r"[A-Z0-9]", label):
                continue
            label_dir = os.path.join(dataset_dir, label_name)
            if not os.path.isdir(label_dir):
                continue
            files = class_files.setdefault(label, [])
            for img_name in sorted(os.listdir(label_dir)):
                ext = os.path.splitext(img_name)[1].lower()
                if ext not in IMG_EXTS:
                    continue
                files.append(os.path.join(label_dir, img_name))
    return class_files


def split_train_val(class_files, val_ratio, seed):
    rng = random.Random(seed)
    train_files = {}
    val_files = {}

    for label, files in sorted(class_files.items()):
        items = [f for f in files if os.path.isfile(f)]
        if not items:
            continue

        rng.shuffle(items)
        if len(items) <= 2:
            train = items
            val = items[:1]
        else:
            val_count = int(round(len(items) * val_ratio))
            val_count = max(1, min(val_count, len(items) - 1))
            val = items[:val_count]
            train = items[val_count:]
        if not train:
            train = items
        if not val:
            val = items[:1]

        train_files[label] = train
        val_files[label] = val

    return train_files, val_files


def feature_from_image(path):
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None
    base = normalize_char_image(img)
    return base


def build_training_features(train_files, class_names, class_balance_cap, seed):
    rng = random.Random(seed)
    per_class = {label: [] for label in class_names}

    for label in class_names:
        for path in train_files.get(label, []):
            base = feature_from_image(path)
            if base is None:
                continue
            for aug in img_augmentation(base):
                per_class[label].append(hog(deskew(aug)))

    counts = [len(per_class[label]) for label in class_names]
    if not counts or min(counts) <= 0:
        raise RuntimeError("One or more character classes are empty in training split.")

    target_per_class = min(class_balance_cap, max(counts))
    samples = []
    labels = []
    for class_idx, label in enumerate(class_names):
        feats = per_class[label]
        if len(feats) >= target_per_class:
            picked = rng.sample(feats, target_per_class)
        else:
            picked = list(feats)
            while len(picked) < target_per_class:
                picked.append(feats[rng.randrange(len(feats))])
        samples.extend(picked)
        labels.extend([class_idx] * len(picked))

    return np.float32(samples), np.int32(labels)


def build_validation_features(val_files, class_names):
    x_val = []
    y_val = []
    for label in class_names:
        for path in val_files.get(label, []):
            base = feature_from_image(path)
            if base is None:
                continue
            x_val.append(hog(deskew(base)))
            y_val.append(label)
    if not x_val:
        raise RuntimeError("Validation split is empty; cannot compute weekly accuracy.")
    return np.float32(x_val), y_val


def train_svm(x_train, y_train):
    svm = cv2.ml.SVM_create()
    svm.setType(cv2.ml.SVM_C_SVC)
    svm.setKernel(cv2.ml.SVM_LINEAR)
    svm.setC(2.67)
    svm.setGamma(5.383)
    svm.setTermCriteria((cv2.TERM_CRITERIA_MAX_ITER, 1000, 1e-6))
    svm.train(x_train, cv2.ml.ROW_SAMPLE, y_train)
    return svm


def evaluate_model(model, labels, x_eval, y_eval):
    if model is None or not labels or x_eval is None or len(x_eval) == 0:
        return 0.0, 0, 0
    _, pred = model.predict(np.float32(x_eval))
    pred_idx = pred.ravel().astype(np.int32).tolist()
    correct = 0
    total = len(y_eval)
    for i, idx in enumerate(pred_idx):
        pred_label = labels[idx] if 0 <= idx < len(labels) else ""
        if pred_label == y_eval[i]:
            correct += 1
    return (correct / float(total)) if total else 0.0, correct, total


def load_existing_model():
    if not (os.path.exists(CHAR_SVM_PATH) and os.path.exists(CHAR_META_PATH)):
        return None, []
    try:
        with open(CHAR_META_PATH, "rb") as f:
            meta = pickle.load(f)
        labels = meta.get("labels", []) if isinstance(meta, dict) else []
        if not isinstance(labels, list):
            labels = []
        model = cv2.ml.SVM_load(CHAR_SVM_PATH)
        return model, labels
    except Exception:
        return None, []


def main():
    parser = argparse.ArgumentParser(
        description="Weekly ANPR character SVM retraining with validation report."
    )
    parser.add_argument("--write-model", type=int, default=1, help="1 to save model, 0 for dry run")
    parser.add_argument("--target-acc", type=float, default=DEFAULT_TARGET_ACC, help="Target char val accuracy")
    parser.add_argument("--val-ratio", type=float, default=DEFAULT_VAL_RATIO, help="Validation split ratio per class")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Random seed")
    parser.add_argument(
        "--require-improvement",
        type=int,
        default=1 if DEFAULT_REQUIRE_IMPROVEMENT else 0,
        help="1: save only when new accuracy is at least old accuracy + min-improvement",
    )
    parser.add_argument(
        "--min-improvement",
        type=float,
        default=DEFAULT_MIN_IMPROVEMENT,
        help="Minimum accuracy delta needed when require-improvement=1",
    )
    parser.add_argument(
        "--report-dir",
        default=os.path.join(BASE_DIR, "training_reports"),
        help="Directory for weekly training reports",
    )
    args = parser.parse_args()

    val_ratio = min(0.50, max(0.05, float(args.val_ratio)))
    write_model = bool(int(args.write_model))
    require_improvement = bool(int(args.require_improvement))
    target_acc = float(args.target_acc)
    min_improvement = float(args.min_improvement)

    dataset_dirs = find_charset_dirs()
    class_files = collect_class_files(dataset_dirs)
    class_names = sorted(class_files.keys())
    if len(class_names) < 2:
        raise RuntimeError("At least 2 character classes are required for training.")

    train_files, val_files = split_train_val(class_files, val_ratio, args.seed)
    x_train, y_train = build_training_features(
        train_files, class_names, CLASS_BALANCE_CAP, args.seed
    )
    x_val, y_val = build_validation_features(val_files, class_names)

    print(
        f"Weekly retrain: classes={len(class_names)}, train_samples={len(x_train)}, "
        f"val_samples={len(x_val)}, val_ratio={val_ratio:.2f}"
    )
    new_model = train_svm(x_train, y_train)
    new_acc, new_correct, new_total = evaluate_model(new_model, class_names, x_val, y_val)

    old_model, old_labels = load_existing_model()
    old_acc, old_correct, old_total = evaluate_model(old_model, old_labels, x_val, y_val)

    should_write = write_model
    write_reason = "write_model=0 (dry run)"
    if write_model:
        write_reason = "model saved"
        if require_improvement and old_total > 0:
            if new_acc < (old_acc + min_improvement):
                should_write = False
                write_reason = (
                    "skipped: new accuracy below required threshold "
                    f"(new={new_acc:.4f}, old={old_acc:.4f}, min_delta={min_improvement:.4f})"
                )

    signature = dataset_signature(dataset_dirs)
    now_ts = int(time.time())
    dataset_abs = [os.path.abspath(d) for d in dataset_dirs]

    if should_write:
        new_model.save(CHAR_SVM_PATH)
        with open(CHAR_META_PATH, "wb") as f:
            pickle.dump(
                {
                    "labels": class_names,
                    "dataset": dataset_abs,
                    "signature": signature,
                    "trained_at": now_ts,
                    "char_val_accuracy": float(new_acc),
                    "old_char_val_accuracy": float(old_acc),
                    "target_char_accuracy": float(target_acc),
                    "trained_by": "anpr_weekly_retrain.py",
                },
                f,
            )

    os.makedirs(args.report_dir, exist_ok=True)
    report = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "dataset_dirs": dataset_abs,
        "dataset_signature": signature,
        "num_classes": len(class_names),
        "target_char_accuracy": target_acc,
        "new_char_accuracy": float(new_acc),
        "new_correct": int(new_correct),
        "new_total": int(new_total),
        "old_char_accuracy": float(old_acc),
        "old_correct": int(old_correct),
        "old_total": int(old_total),
        "target_reached": bool(new_acc >= target_acc),
        "write_model_requested": bool(write_model),
        "model_written": bool(should_write),
        "write_reason": write_reason,
        "require_improvement": bool(require_improvement),
        "min_improvement": float(min_improvement),
        "val_ratio": val_ratio,
    }
    report_name = f"weekly_retrain_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    report_path = os.path.join(args.report_dir, report_name)
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(
        f"New char accuracy: {new_acc:.4f} ({new_correct}/{new_total}) | "
        f"Old: {old_acc:.4f} ({old_correct}/{old_total})"
    )
    print(f"Target {target_acc:.2%} reached: {'yes' if new_acc >= target_acc else 'no'}")
    print(f"Model update: {'written' if should_write else 'skipped'} ({write_reason})")
    print(f"Report: {report_path}")


if __name__ == "__main__":
    main()