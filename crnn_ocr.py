import os
import re
from dataclasses import dataclass

import cv2
import numpy as np
import torch
import torch.nn as nn


DEFAULT_CHARSET = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"


class CRNN(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 64, 3, 1, 1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(64, 128, 3, 1, 1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(128, 256, 3, 1, 1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, 3, 1, 1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d((2, 1), (2, 1)),
            nn.Conv2d(256, 512, 3, 1, 1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, 3, 1, 1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d((2, 1), (2, 1)),
            nn.Conv2d(512, 512, 2, 1, 0),
            nn.ReLU(inplace=True),
        )
        self.rnn = nn.LSTM(
            input_size=512,
            hidden_size=256,
            num_layers=2,
            bidirectional=True,
            dropout=0.1,
        )
        self.classifier = nn.Linear(512, num_classes + 1)  # +1 for CTC blank

    def forward(self, x):
        feat = self.cnn(x)  # [B, C, H, W]
        if feat.shape[2] != 1:
            feat = torch.mean(feat, dim=2, keepdim=True)
        feat = feat.squeeze(2)  # [B, C, W]
        feat = feat.permute(2, 0, 1)  # [T, B, C]
        seq, _ = self.rnn(feat)  # [T, B, 2H]
        out = self.classifier(seq)  # [T, B, num_classes+1]
        return out


@dataclass
class CRNNPack:
    model: CRNN
    charset: str
    idx2char: dict
    char2idx: dict
    img_h: int
    img_w: int
    device: str


def clean_label(text, charset=DEFAULT_CHARSET):
    text = re.sub(r"[^A-Z0-9]", "", str(text).upper())
    if not text:
        return ""
    keep = set(charset)
    return "".join(ch for ch in text if ch in keep)


def plate_to_tensor(image_bgr, img_h=32, img_w=160):
    if image_bgr is None or getattr(image_bgr, "size", 0) == 0:
        return None
    if len(image_bgr.shape) == 3:
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    else:
        gray = image_bgr.copy()

    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    gray = cv2.equalizeHist(gray)

    h, w = gray.shape[:2]
    if h <= 0 or w <= 0:
        return None
    scale = img_h / float(h)
    new_w = max(16, int(round(w * scale)))
    if new_w > img_w:
        new_w = img_w
    resized = cv2.resize(gray, (new_w, img_h), interpolation=cv2.INTER_CUBIC)

    canvas = np.full((img_h, img_w), 255, dtype=np.uint8)
    x0 = max(0, (img_w - new_w) // 2)
    canvas[:, x0 : x0 + new_w] = resized
    canvas = canvas.astype(np.float32) / 255.0
    canvas = (canvas - 0.5) / 0.5
    tensor = torch.from_numpy(canvas).unsqueeze(0).unsqueeze(0)  # [1, 1, H, W]
    return tensor


def decode_greedy(logits, charset):
    probs = torch.softmax(logits, dim=2)
    max_probs, pred = probs.max(dim=2)  # [T, B]
    pred = pred.permute(1, 0).cpu().numpy()  # [B, T]
    conf = max_probs.permute(1, 0).detach().cpu().numpy()  # [B, T]

    out_texts = []
    out_confs = []
    blank = 0
    for seq, seq_conf in zip(pred, conf):
        prev = blank
        chars = []
        char_confs = []
        for token, p in zip(seq, seq_conf):
            if token != blank and token != prev:
                idx = int(token) - 1
                if 0 <= idx < len(charset):
                    chars.append(charset[idx])
                    char_confs.append(float(p))
            prev = token
        text = "".join(chars)
        score = float(np.mean(char_confs)) if char_confs else 0.0
        out_texts.append(text)
        out_confs.append(score)
    return out_texts, out_confs


def make_pack(model, charset, img_h=32, img_w=160, device="cpu"):
    idx2char = {i + 1: ch for i, ch in enumerate(charset)}
    char2idx = {ch: i + 1 for i, ch in enumerate(charset)}
    return CRNNPack(
        model=model,
        charset=charset,
        idx2char=idx2char,
        char2idx=char2idx,
        img_h=int(img_h),
        img_w=int(img_w),
        device=str(device),
    )


def load_crnn_pack(model_path, device="cpu"):
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"CRNN model not found: {model_path}")
    ckpt = torch.load(model_path, map_location=device)
    charset = ckpt.get("charset", DEFAULT_CHARSET)
    img_h = int(ckpt.get("img_h", 32))
    img_w = int(ckpt.get("img_w", 160))
    model = CRNN(num_classes=len(charset))
    model.load_state_dict(ckpt["state_dict"])
    model.to(device)
    model.eval()
    return make_pack(model, charset, img_h=img_h, img_w=img_w, device=device)


@torch.no_grad()
def predict_plate(pack, image_bgr):
    tensor = plate_to_tensor(image_bgr, img_h=pack.img_h, img_w=pack.img_w)
    if tensor is None:
        return "", 0.0
    tensor = tensor.to(pack.device)
    logits = pack.model(tensor)
    texts, confs = decode_greedy(logits, pack.charset)
    if not texts:
        return "", 0.0
    text = clean_label(texts[0], pack.charset)
    return text, float(confs[0])