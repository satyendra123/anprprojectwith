import argparse
import json
import os
import random
import time
from dataclasses import dataclass

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from crnn_ocr import CRNN, DEFAULT_CHARSET, clean_label, decode_greedy, make_pack, plate_to_tensor


def edit_distance(a, b):
    n = len(a)
    m = len(b)
    if n == 0:
        return m
    if m == 0:
        return n
    dp = np.zeros((n + 1, m + 1), dtype=np.int32)
    dp[:, 0] = np.arange(n + 1)
    dp[0, :] = np.arange(m + 1)
    for i in range(1, n + 1):
        ca = a[i - 1]
        for j in range(1, m + 1):
            cost = 0 if ca == b[j - 1] else 1
            dp[i, j] = min(
                dp[i - 1, j] + 1,
                dp[i, j - 1] + 1,
                dp[i - 1, j - 1] + cost,
            )
    return int(dp[n, m])


def parse_manifest(manifest_path, dataset_dir, charset):
    rows = []
    with open(manifest_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split("\t")
            if len(parts) < 2:
                continue
            rel, label = parts[0].strip(), clean_label(parts[1], charset)
            if not label:
                continue
            abs_path = rel if os.path.isabs(rel) else os.path.join(dataset_dir, rel)
            if not os.path.exists(abs_path):
                continue
            rows.append((os.path.abspath(abs_path), label))
    return rows


class PlateDataset(Dataset):
    def __init__(self, rows, img_h, img_w, charset, train_mode=False):
        self.rows = list(rows)
        self.img_h = int(img_h)
        self.img_w = int(img_w)
        self.charset = charset
        self.train_mode = bool(train_mode)

    def __len__(self):
        return len(self.rows)

    def _augment(self, img):
        if not self.train_mode:
            return img
        out = img
        if random.random() < 0.35:
            alpha = random.uniform(0.75, 1.25)
            beta = random.uniform(-18, 20)
            out = cv2.convertScaleAbs(out, alpha=alpha, beta=beta)
        if random.random() < 0.30:
            k = random.choice([3, 5])
            out = cv2.GaussianBlur(out, (k, k), random.uniform(0.2, 1.0))
        if random.random() < 0.20:
            noise = np.random.normal(0, random.uniform(3, 10), out.shape).astype(np.float32)
            out = np.clip(out.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        return out

    def __getitem__(self, idx):
        path, label = self.rows[idx]
        image = cv2.imread(path)
        if image is None:
            image = np.full((32, 128, 3), 255, dtype=np.uint8)
        image = self._augment(image)
        tensor = plate_to_tensor(image, img_h=self.img_h, img_w=self.img_w)
        if tensor is None:
            tensor = torch.zeros((1, 1, self.img_h, self.img_w), dtype=torch.float32)
        return tensor.squeeze(0), label, path


@dataclass
class Batch:
    images: torch.Tensor
    targets: torch.Tensor
    target_lengths: torch.Tensor
    labels: list


def make_collate(char2idx):
    def collate(items):
        images = []
        labels = []
        target_seq = []
        target_lengths = []

        for img, label, _ in items:
            images.append(img)
            labels.append(label)
            encoded = [char2idx[ch] for ch in label if ch in char2idx]
            target_seq.extend(encoded)
            target_lengths.append(len(encoded))

        images = torch.stack(images, dim=0).float()
        targets = torch.tensor(target_seq, dtype=torch.long)
        target_lengths = torch.tensor(target_lengths, dtype=torch.long)
        return Batch(images=images, targets=targets, target_lengths=target_lengths, labels=labels)

    return collate


def evaluate(model, loader, charset, device):
    model.eval()
    ctc = nn.CTCLoss(blank=0, zero_infinity=True)

    total_loss = 0.0
    total_samples = 0
    exact_hits = 0
    total_chars = 0
    total_char_errors = 0

    with torch.no_grad():
        for batch in loader:
            images = batch.images.to(device)
            targets = batch.targets.to(device)
            target_lengths = batch.target_lengths.to(device)

            logits = model(images)
            log_probs = logits.log_softmax(2)
            t, bsz, _ = log_probs.shape
            input_lengths = torch.full((bsz,), t, dtype=torch.long, device=device)
            loss = ctc(log_probs, targets, input_lengths, target_lengths)

            total_loss += float(loss.item()) * bsz
            total_samples += bsz

            pred_texts, _ = decode_greedy(logits, charset)
            for pred, gt in zip(pred_texts, batch.labels):
                pred = clean_label(pred, charset)
                gt = clean_label(gt, charset)
                if pred == gt:
                    exact_hits += 1
                ed = edit_distance(pred, gt)
                total_char_errors += ed
                total_chars += max(1, len(gt))

    mean_loss = total_loss / max(1, total_samples)
    exact_acc = exact_hits / max(1, total_samples)
    cer = total_char_errors / max(1, total_chars)
    char_acc = 1.0 - cer
    return mean_loss, exact_acc, char_acc, cer


def train_one_epoch(model, loader, optimizer, ctc, charset, device, grad_clip=5.0):
    model.train()
    total_loss = 0.0
    total_samples = 0

    for batch in loader:
        images = batch.images.to(device)
        targets = batch.targets.to(device)
        target_lengths = batch.target_lengths.to(device)

        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        log_probs = logits.log_softmax(2)
        t, bsz, _ = log_probs.shape
        input_lengths = torch.full((bsz,), t, dtype=torch.long, device=device)
        loss = ctc(log_probs, targets, input_lengths, target_lengths)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()

        total_loss += float(loss.item()) * bsz
        total_samples += bsz

    return total_loss / max(1, total_samples)


def save_checkpoint(path, model, charset, img_h, img_w, epoch, val_exact, val_char_acc, val_cer):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    payload = {
        "state_dict": model.state_dict(),
        "charset": charset,
        "img_h": int(img_h),
        "img_w": int(img_w),
        "epoch": int(epoch),
        "val_exact": float(val_exact),
        "val_char_acc": float(val_char_acc),
        "val_cer": float(val_cer),
        "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "model_type": "crnn_v1",
    }
    torch.save(payload, path)


def main():
    parser = argparse.ArgumentParser(description="Train CRNN OCR model from TSV manifests.")
    parser.add_argument("--dataset-dir", default="crnn_dataset")
    parser.add_argument("--train-manifest", default="")
    parser.add_argument("--val-manifest", default="")
    parser.add_argument("--charset", default=DEFAULT_CHARSET)
    parser.add_argument("--img-h", type=int, default=32)
    parser.add_argument("--img-w", type=int, default=160)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--out-dir", default="crnn_models")
    parser.add_argument("--save-name", default="crnn_ocr_best.pt")
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = "cpu"
    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device

    dataset_dir = os.path.abspath(args.dataset_dir)
    train_manifest = (
        os.path.abspath(args.train_manifest)
        if args.train_manifest
        else os.path.join(dataset_dir, "labels", "train.tsv")
    )
    val_manifest = (
        os.path.abspath(args.val_manifest)
        if args.val_manifest
        else os.path.join(dataset_dir, "labels", "val.tsv")
    )

    charset = "".join(dict.fromkeys(args.charset.strip().upper()))
    if not charset:
        raise SystemExit("Charset cannot be empty.")

    rows_train = parse_manifest(train_manifest, dataset_dir, charset)
    rows_val = parse_manifest(val_manifest, dataset_dir, charset)
    if len(rows_train) < 10:
        raise SystemExit(f"Too few train samples: {len(rows_train)}")
    if len(rows_val) < 1:
        raise SystemExit(f"Validation manifest empty: {val_manifest}")

    pack = make_pack(CRNN(num_classes=len(charset)), charset, args.img_h, args.img_w, device=device)
    model = pack.model.to(device)
    char2idx = pack.char2idx

    train_ds = PlateDataset(rows_train, args.img_h, args.img_w, charset, train_mode=True)
    val_ds = PlateDataset(rows_val, args.img_h, args.img_w, charset, train_mode=False)

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(device != "cpu"),
        collate_fn=make_collate(char2idx),
        drop_last=False,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=max(1, args.batch_size // 2),
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device != "cpu"),
        collate_fn=make_collate(char2idx),
        drop_last=False,
    )

    ctc = nn.CTCLoss(blank=0, zero_infinity=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=2,
        threshold=1e-4,
    )

    out_dir = os.path.abspath(args.out_dir)
    os.makedirs(out_dir, exist_ok=True)
    best_path = os.path.join(out_dir, args.save_name)
    history_path = os.path.join(out_dir, "train_history.json")

    best_exact = -1.0
    best_char_acc = -1.0
    history = []

    print(
        f"Training CRNN on device={device} | train={len(train_ds)} | val={len(val_ds)} | "
        f"charset={len(charset)}"
    )

    for epoch in range(1, args.epochs + 1):
        tr_loss = train_one_epoch(model, train_loader, optimizer, ctc, charset, device)
        val_loss, val_exact, val_char_acc, val_cer = evaluate(model, val_loader, charset, device)
        scheduler.step(val_exact)

        lr = optimizer.param_groups[0]["lr"]
        row = {
            "epoch": epoch,
            "train_loss": float(tr_loss),
            "val_loss": float(val_loss),
            "val_exact": float(val_exact),
            "val_char_acc": float(val_char_acc),
            "val_cer": float(val_cer),
            "lr": float(lr),
        }
        history.append(row)
        print(
            f"epoch {epoch:02d} | train_loss={tr_loss:.4f} | val_loss={val_loss:.4f} | "
            f"val_exact={val_exact:.4f} | val_char_acc={val_char_acc:.4f} | lr={lr:.6f}"
        )

        better = (val_exact > best_exact) or (
            abs(val_exact - best_exact) < 1e-9 and val_char_acc > best_char_acc
        )
        if better:
            best_exact = val_exact
            best_char_acc = val_char_acc
            save_checkpoint(
                best_path,
                model,
                charset,
                args.img_h,
                args.img_w,
                epoch,
                val_exact,
                val_char_acc,
                val_cer,
            )
            print(f"saved best checkpoint -> {best_path}")

        with open(history_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "dataset_dir": dataset_dir,
                    "train_manifest": train_manifest,
                    "val_manifest": val_manifest,
                    "charset": charset,
                    "img_h": args.img_h,
                    "img_w": args.img_w,
                    "epochs": args.epochs,
                    "batch_size": args.batch_size,
                    "lr": args.lr,
                    "device": device,
                    "history": history,
                    "best_exact": best_exact,
                    "best_char_acc": best_char_acc,
                    "best_path": best_path,
                },
                f,
                indent=2,
            )

    print(
        f"Training complete. Best val_exact={best_exact:.4f}, "
        f"best_val_char_acc={best_char_acc:.4f}\nmodel={best_path}\nhistory={history_path}"
    )


if __name__ == "__main__":
    main()