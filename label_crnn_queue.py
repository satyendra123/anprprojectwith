import argparse
import os
import re
import shutil

import cv2


PLATE_PATTERNS = [
    re.compile(r"^[A-Z]{2}[0-9]{1,2}[A-Z]{1,3}[0-9]{4}$"),
    re.compile(r"^[A-Z]{2}[0-9]{2}[A-Z]{2}[0-9]{4}$"),
]


def clean_plate(text):
    text = re.sub(r"[^A-Z0-9]", "", str(text).upper())
    return text


def looks_like_plate(text):
    text = clean_plate(text)
    if len(text) < 6 or len(text) > 11:
        return False
    return any(p.fullmatch(text) for p in PLATE_PATTERNS)


def safe_token(text):
    text = re.sub(r"[^A-Za-z0-9_.-]", "_", str(text))
    text = text.strip("._")
    return text[:80] if text else "x"


def load_queue(path):
    rows = []
    if not os.path.exists(path):
        return rows
    with open(path, "r", encoding="utf-8") as f:
        header = f.readline()
        _ = header
        for line in f:
            line = line.rstrip("\n")
            if not line:
                continue
            parts = line.split("\t")
            image_path = parts[0].strip()
            suggestion = parts[1].strip() if len(parts) > 1 else ""
            if image_path:
                rows.append((image_path, suggestion))
    return rows


def append_manifest(path, rel_path, label):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(f"{rel_path}\t{label}\n")


def main():
    parser = argparse.ArgumentParser(description="Manual labeling helper for CRNN review queue.")
    parser.add_argument("--dataset-dir", default="crnn_dataset")
    parser.add_argument("--queue", default="")
    parser.add_argument("--show", type=int, default=0, help="1 to show image preview window")
    args = parser.parse_args()

    dataset_dir = os.path.abspath(args.dataset_dir)
    queue_path = (
        os.path.abspath(args.queue)
        if args.queue
        else os.path.join(dataset_dir, "labels", "review_queue.tsv")
    )
    manual_img_dir = os.path.join(dataset_dir, "images", "manual")
    manual_manifest = os.path.join(dataset_dir, "labels", "manual.tsv")
    all_manifest = os.path.join(dataset_dir, "labels", "all.tsv")

    rows = load_queue(queue_path)
    if not rows:
        print(f"No items found in queue: {queue_path}")
        return

    os.makedirs(manual_img_dir, exist_ok=True)
    labeled = 0
    skipped = 0

    print(
        "Instructions: enter correct plate text, or press Enter to skip, or type q to quit.\n"
        "Only Indian-style plates accepted."
    )

    for idx, (img_path, suggestion) in enumerate(rows, start=1):
        if not os.path.exists(img_path):
            skipped += 1
            continue

        print(f"\n[{idx}/{len(rows)}] image: {img_path}")
        if suggestion:
            print(f"suggested: {suggestion}")

        if int(args.show) == 1:
            img = cv2.imread(img_path)
            if img is not None:
                preview = cv2.resize(img, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
                cv2.imshow("CRNN Label Queue", preview)
                cv2.waitKey(1)

        user = input("label> ").strip()
        if user.lower() == "q":
            break
        if not user:
            skipped += 1
            continue

        label = clean_plate(user)
        if not looks_like_plate(label):
            print("invalid label format; skipped")
            skipped += 1
            continue

        ext = os.path.splitext(img_path)[1].lower()
        ext = ext if ext in {".jpg", ".jpeg", ".png", ".bmp", ".webp"} else ".jpg"
        dst_name = f"manual_{idx:06d}_{safe_token(label)}{ext}"
        dst_abs = os.path.join(manual_img_dir, dst_name)
        shutil.copy2(img_path, dst_abs)

        rel = os.path.relpath(dst_abs, dataset_dir).replace("\\", "/")
        append_manifest(manual_manifest, rel, label)
        append_manifest(all_manifest, rel, label)
        labeled += 1
        print(f"saved: {rel}\t{label}")

    if int(args.show) == 1:
        cv2.destroyAllWindows()

    print(f"\nDone. labeled={labeled}, skipped={skipped}")


if __name__ == "__main__":
    main()