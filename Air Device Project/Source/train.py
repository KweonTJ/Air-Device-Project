"""
Air Device Project - 손 제스처(손가락 0~5개) CNN 학습 스크립트

기존 data_preprocessing.py / gesture_model.py / Model_Validation.py 를 하나로 통합.
  - 데이터 로드 및 train/val 분할 (Archive/train), 테스트 (Archive/test)
  - "어떤 손이든" 인식하기 위한 강한 데이터 증강
      * 배경 합성 (YCrCb 피부 마스크로 손 분리 후 임의 배경으로 교체)
      * 피부톤 변화 (손 영역 Hue/Saturation/Value 변화)
      * 회전/확대/이동/좌우반전(왼손·오른손), 블러, 노이즈, 흑백
  - BatchNorm CNN 학습, 최고 검증 정확도 모델 저장
  - TorchScript 모델(C++ 추론용), 학습 그래프, 혼동 행렬, 지표 저장

실행 (프로젝트 루트 = 'Air Device Project' 폴더에서):
    python3 Source/train.py
    python3 Source/train.py --data ../Archive --epochs 60
"""
import argparse
import json
import os
import random
import time

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

NUM_CLASSES = 6
IMG_SIZE = 96          # 모델 입력 크기 (C++ 추론과 동일해야 함)
LOAD_SIZE = 112        # 증강(크롭) 전 로드 크기
MEAN = [0.5, 0.5, 0.5]
STD = [0.25, 0.25, 0.25]


# ============================================================
# 데이터
# ============================================================
def hand_mask(img_bgr):
    """흰 배경 학습 이미지에서 손 영역 마스크(0~1 float) 추출."""
    ycc = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2YCrCb)
    m = (ycc[..., 1] > 135).astype(np.uint8) * 255
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    m = cv2.GaussianBlur(m, (5, 5), 0)
    return m.astype(np.float32) / 255.0


def load_split(root):
    images, masks, labels = [], [], []
    for label in range(NUM_CLASSES):
        folder = os.path.join(root, str(label))
        if not os.path.isdir(folder):
            print(f"[Warning] 폴더 없음: {folder}")
            continue
        for name in sorted(os.listdir(folder)):
            img = cv2.imread(os.path.join(folder, name), cv2.IMREAD_COLOR)
            if img is None:
                print(f"[Warning] 이미지 로드 실패: {name}")
                continue
            img = cv2.resize(img, (LOAD_SIZE, LOAD_SIZE), interpolation=cv2.INTER_AREA)
            images.append(img)
            masks.append(hand_mask(img))
            labels.append(label)
    if not images:
        raise RuntimeError(f"이미지를 불러오지 못했습니다: {root}")
    return np.stack(images), np.stack(masks), np.array(labels, dtype=np.int64)


def random_background(size):
    """임의 배경: 단색 / 그라디언트 / 노이즈 텍스처 / 사각형 장면."""
    kind = random.randint(0, 3)
    if kind == 0:
        bg = np.full((size, size, 3), np.random.randint(0, 256, 3), np.uint8)
    elif kind == 1:
        c1, c2 = np.random.randint(0, 256, (2, 3)).astype(np.float32)
        t = np.linspace(0, 1, size, dtype=np.float32)[:, None, None]
        bg = (c1 * (1 - t) + c2 * t).repeat(size, axis=1).astype(np.uint8)
        if random.random() < 0.5:
            bg = bg.transpose(1, 0, 2).copy()
    elif kind == 2:
        small = np.random.randint(0, 256, (random.randint(2, 16),) * 2 + (3,), dtype=np.uint8)
        bg = cv2.resize(small, (size, size), interpolation=cv2.INTER_CUBIC)
    else:
        bg = np.full((size, size, 3), np.random.randint(0, 256, 3), np.uint8)
        for _ in range(random.randint(2, 6)):
            x1, y1 = np.random.randint(0, size, 2)
            x2, y2 = np.random.randint(0, size, 2)
            cv2.rectangle(bg, (int(x1), int(y1)), (int(x2), int(y2)),
                          tuple(int(v) for v in np.random.randint(0, 256, 3)), -1)
    if random.random() < 0.5:
        noise = np.random.normal(0, random.uniform(3, 20), bg.shape)
        bg = np.clip(bg.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    return bg


def augment(img, mask):
    """학습용 증강. img: BGR uint8 (LOAD_SIZE), mask: float (LOAD_SIZE)."""
    img = img.copy()
    m3 = mask[..., None]

    # 1) 피부톤 변화 (손 영역만)
    if random.random() < 0.8:
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[..., 0] = (hsv[..., 0] + random.uniform(-8, 8)) % 180
        hsv[..., 1] *= random.uniform(0.6, 1.5)
        hsv[..., 2] *= random.uniform(0.45, 1.2)
        shifted = cv2.cvtColor(np.clip(hsv, 0, 255).astype(np.uint8), cv2.COLOR_HSV2BGR)
        img = (shifted * m3 + img * (1 - m3)).astype(np.uint8)

    # 2) 배경 합성
    if random.random() < 0.65:
        bg = random_background(img.shape[0])
        img = (img * m3 + bg * (1 - m3)).astype(np.uint8)

    # 3) 기하 변환: 회전/확대/이동, 좌우반전(왼손/오른손)
    s = img.shape[0]
    angle = random.uniform(-25, 25)
    scale = random.uniform(0.8, 1.2)
    M = cv2.getRotationMatrix2D((s / 2, s / 2), angle, scale)
    M[:, 2] += np.random.uniform(-0.12, 0.12, 2) * s
    img = cv2.warpAffine(img, M, (s, s), borderMode=cv2.BORDER_REFLECT)
    if random.random() < 0.5:
        img = cv2.flip(img, 1)

    # 4) 랜덤 크롭 -> IMG_SIZE
    crop = random.randint(int(s * 0.8), s)
    x, y = random.randint(0, s - crop), random.randint(0, s - crop)
    img = cv2.resize(img[y:y + crop, x:x + crop], (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)

    # 5) 전체 조명/화질 변화
    f = img.astype(np.float32)
    f = f * random.uniform(0.7, 1.3) + random.uniform(-30, 30)           # 대비/밝기
    f += np.random.uniform(-15, 15, 3)                                   # 화이트밸런스
    f = 255.0 * (np.clip(f, 0, 255) / 255.0) ** random.uniform(0.7, 1.4)  # 감마
    img = np.clip(f, 0, 255).astype(np.uint8)
    if random.random() < 0.25:
        k = random.choice([3, 5])
        img = cv2.GaussianBlur(img, (k, k), 0)
    if random.random() < 0.3:
        noise = np.random.normal(0, random.uniform(2, 10), img.shape)
        img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    if random.random() < 0.1:
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        img = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
    return img


def to_tensor(img_bgr):
    """BGR uint8 -> RGB float tensor [3,H,W] (0~1). 정규화는 모델 내부에서 수행."""
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    return torch.from_numpy(rgb).permute(2, 0, 1).float() / 255.0


class GestureDataset(Dataset):
    def __init__(self, images, masks, labels, train, robust=False, seed=0):
        self.images, self.masks, self.labels = images, masks, labels
        self.train, self.robust, self.seed = train, robust, seed

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        img = self.images[i]
        if self.train:
            img = augment(img, self.masks[i])
        elif self.robust:
            # 재현 가능한 강건성 평가: 고정 시드로 배경/피부톤 변화 적용
            st_r, st_n = random.getstate(), np.random.get_state()
            random.seed(self.seed * 100003 + i)
            np.random.seed(self.seed * 100003 + i)
            img = augment(img, self.masks[i])
            random.setstate(st_r)
            np.random.set_state(st_n)
        else:
            img = cv2.resize(img, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
        return to_tensor(img), torch.tensor(self.labels[i])


# ============================================================
# 모델
# ============================================================
def conv_block(cin, cout):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class GestureCNN(nn.Module):
    """입력: [N,3,96,96] RGB 0~1, 출력: [N,6] logits (손가락 0~5개)."""

    def __init__(self, num_classes: int = NUM_CLASSES):
        super().__init__()
        self.register_buffer("mean", torch.tensor(MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(STD).view(1, 3, 1, 1))
        self.features = nn.Sequential(
            conv_block(3, 32),     # 48
            conv_block(32, 64),    # 24
            conv_block(64, 128),   # 12
            conv_block(128, 192),  # 6
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(nn.Flatten(), nn.Dropout(0.3), nn.Linear(192, num_classes))

    def forward(self, x):
        x = (x - self.mean) / self.std
        return self.classifier(self.pool(self.features(x)))


# ============================================================
# 학습 / 평가
# ============================================================
def evaluate(model, loader, device):
    model.eval()
    total_loss, preds, gts = 0.0, [], []
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            out = model(x)
            total_loss += F.cross_entropy(out, y, reduction="sum").item()
            preds.append(out.argmax(1).cpu())
            gts.append(y.cpu())
    preds, gts = torch.cat(preds).numpy(), torch.cat(gts).numpy()
    return total_loss / len(gts), float((preds == gts).mean()), preds, gts


def confusion(preds, gts):
    cm = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    for p, g in zip(preds, gts):
        cm[g, p] += 1
    return cm


def stratified_split(labels, val_ratio, seed):
    rng = np.random.default_rng(seed)
    tr, va = [], []
    for c in range(NUM_CLASSES):
        idx = np.where(labels == c)[0]
        rng.shuffle(idx)
        n_val = int(round(len(idx) * val_ratio))
        va += idx[:n_val].tolist()
        tr += idx[n_val:].tolist()
    return np.array(tr), np.array(va)


def save_plots(history, cm, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ep = range(1, len(history["train_loss"]) + 1)
    fig, ax = plt.subplots(1, 2, figsize=(14, 5))
    ax[0].plot(ep, history["train_acc"], label="Train (augmented)")
    ax[0].plot(ep, history["val_acc"], label="Validation")
    ax[0].set_title("Accuracy"); ax[0].set_xlabel("Epoch"); ax[0].legend(); ax[0].grid(alpha=0.3)
    ax[1].plot(ep, history["train_loss"], label="Train (augmented)")
    ax[1].plot(ep, history["val_loss"], label="Validation")
    ax[1].set_title("Loss"); ax[1].set_xlabel("Epoch"); ax[1].legend(); ax[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "training_validation_graph.png"), dpi=120)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.imshow(cm, cmap="Blues")
    for i in range(NUM_CLASSES):
        for j in range(NUM_CLASSES):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title("Test Confusion Matrix")
    ax.set_xticks(range(NUM_CLASSES)); ax.set_yticks(range(NUM_CLASSES))
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "confusion_matrix.png"), dpi=120)
    plt.close(fig)


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    project = os.path.dirname(here)
    p = argparse.ArgumentParser()
    p.add_argument("--data", default=os.path.join(os.path.dirname(project), "Archive"))
    p.add_argument("--out", default=os.path.join(project, "Model"))
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--val-ratio", type=float, default=0.15)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    os.makedirs(args.out, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"장치: {device}")

    tr_img, tr_mask, tr_lab = load_split(os.path.join(args.data, "train"))
    te_img, te_mask, te_lab = load_split(os.path.join(args.data, "test"))
    tr_idx, va_idx = stratified_split(tr_lab, args.val_ratio, args.seed)
    print(f"train {len(tr_idx)} / val {len(va_idx)} / test {len(te_lab)}")

    def subset(idx):
        return tr_img[idx], tr_mask[idx], tr_lab[idx]

    def worker_init(wid):
        s = torch.initial_seed() % 2**32
        random.seed(s + wid); np.random.seed((s + wid) % 2**32)

    train_loader = DataLoader(GestureDataset(*subset(tr_idx), train=True), batch_size=args.batch,
                              shuffle=True, num_workers=args.workers, worker_init_fn=worker_init,
                              drop_last=True, persistent_workers=args.workers > 0)
    val_loader = DataLoader(GestureDataset(*subset(va_idx), train=False), batch_size=128)
    test_loader = DataLoader(GestureDataset(te_img, te_mask, te_lab, train=False), batch_size=128)
    robust_loader = DataLoader(GestureDataset(te_img, te_mask, te_lab, train=False, robust=True,
                                              seed=args.seed), batch_size=128)

    model = GestureCNN().to(device)
    print(f"파라미터 수: {sum(p.numel() for p in model.parameters()):,}")
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=5e-4)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=args.lr, epochs=args.epochs,
                                                    steps_per_epoch=len(train_loader))
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

    history = {k: [] for k in ("train_loss", "train_acc", "val_loss", "val_acc")}
    best_acc, best_state, best_epoch = -1.0, None, 0
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        loss_sum, correct, total = 0.0, 0, 0
        for x, y in train_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            out = model(x)
            loss = criterion(out, y)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            scheduler.step()
            loss_sum += loss.item() * len(y)
            correct += (out.argmax(1) == y).sum().item()
            total += len(y)
        val_loss, val_acc, _, _ = evaluate(model, val_loader, device)
        history["train_loss"].append(loss_sum / total)
        history["train_acc"].append(correct / total)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        if val_acc >= best_acc:
            best_acc, best_epoch = val_acc, epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        print(f"Epoch [{epoch:3d}/{args.epochs}] train loss {loss_sum / total:.4f} acc {correct / total:.4f} | "
              f"val loss {val_loss:.4f} acc {val_acc:.4f}")

    print(f"학습 시간: {time.time() - t0:.1f}s, 최고 검증 정확도 {best_acc:.4f} (epoch {best_epoch})")
    model.load_state_dict(best_state)
    _, test_acc, preds, gts = evaluate(model, test_loader, device)
    _, robust_acc, _, _ = evaluate(model, robust_loader, device)
    cm = confusion(preds, gts)
    print(f"테스트 정확도 (원본):            {test_acc * 100:.2f}%")
    print(f"테스트 정확도 (배경/피부톤 변형): {robust_acc * 100:.2f}%")
    print("혼동 행렬 (행: 정답, 열: 예측)\n", cm)

    # 저장
    model.eval().to("cpu")
    torch.save(model.state_dict(), os.path.join(args.out, "gesture_cnn.pth"))
    scripted = torch.jit.script(model)
    scripted.save(os.path.join(args.out, "gesture_cnn.pt"))
    save_plots(history, cm, args.out)
    metrics = {
        "input": {"size": IMG_SIZE, "channels": "RGB", "range": "0~1 (정규화는 모델 내부)"},
        "classes": {str(i): f"손가락 {i}개" for i in range(NUM_CLASSES)},
        "data": {"train": int(len(tr_idx)), "val": int(len(va_idx)), "test": int(len(te_lab))},
        "epochs": args.epochs, "best_epoch": best_epoch,
        "best_val_acc": round(best_acc, 4),
        "test_acc": round(test_acc, 4),
        "robust_test_acc": round(robust_acc, 4),
        "confusion_matrix": cm.tolist(),
    }
    with open(os.path.join(args.out, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    print(f"모델 저장 완료: {os.path.join(args.out, 'gesture_cnn.pt')}")


if __name__ == "__main__":
    main()
