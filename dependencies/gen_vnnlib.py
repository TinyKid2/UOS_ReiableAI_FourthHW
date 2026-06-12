"""
α,β-CROWN 검증용 VNNLIB 스펙 생성기.

Assignment #3(Marabou)에서 검증한 것과 **동일한 robustness 속성**을 재현한다:
  - 모델: mnist_cnn.onnx (입력 784=1x28x28, 출력 10 logits)
  - 입력 공간: 정규화 MNIST (mean=0.1307, std=0.3081)  ← ONNX 입력이 이미 정규화 공간
  - 입력 box: 픽셀 i 에 대해 [x_i - eps, x_i + eps] 를 [X_MIN, X_MAX] 로 clip
       X_MIN=(0-mean)/std, X_MAX=(1-mean)/std
  - robustness: true class c 가 항상 argmax 여야 함.
       UNSAFE(반례) 조건을 VNNLIB 로 기술 → 어떤 alt class j!=c 에 대해 Y_j >= Y_c.
       abcrown 이 UNSAT 을 증명하면 'safe'(=robust/verified), SAT 이면 'unsafe'(반례).

A#3 Marabou 는 (logit_true - logit_alt <= 0) 을 alt 9개 개별 쿼리로 풀었지만,
abcrown 은 위 disjunction 을 단일 쿼리로 처리한다(분기한정 BaB). 동일 속성, 더 적은 쿼리.

생성물:
  vnnlib/sample{idx}_eps{eps}.vnnlib  (인스턴스별 스펙)
  instances.csv                       (onnx, vnnlib, timeout) 목록

사용:
  python gen_vnnlib.py [--samples 0 95 1 2 ...] [--eps 0.005 0.01 ...] [--timeout 120]
"""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch
import torchvision
import torchvision.transforms as transforms

from model.model import MNIST_CNN  # A#3 에서 복사한 정의

MNIST_MEAN, MNIST_STD = 0.1307, 0.3081
X_MIN = (0.0 - MNIST_MEAN) / MNIST_STD
X_MAX = (1.0 - MNIST_MEAN) / MNIST_STD

HERE = Path(__file__).resolve().parent
N_INPUT = 28 * 28
N_OUTPUT = 10


def load_model(ckpt: Path) -> MNIST_CNN:
    model = MNIST_CNN()
    model.load_state_dict(torch.load(ckpt, map_location="cpu"))
    model.eval()
    return model


def load_testset(data_root: Path):
    tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((MNIST_MEAN,), (MNIST_STD,)),
    ])
    return torchvision.datasets.MNIST(
        root=str(data_root), train=False, download=True, transform=tf)


def write_vnnlib(path: Path, x_norm: np.ndarray, eps: float, true_c: int) -> None:
    """단일 (sample, eps) 스펙을 VNNLIB 으로 기록."""
    x = x_norm.flatten().astype(np.float64)  # C-order: ONNX [1,1,28,28] 평탄화 순서와 일치
    assert x.size == N_INPUT, x.size

    lines = [f"; MNIST Linf robustness, eps={eps} (normalized), true_class={true_c}", ""]
    for i in range(N_INPUT):
        lines.append(f"(declare-const X_{i} Real)")
    for j in range(N_OUTPUT):
        lines.append(f"(declare-const Y_{j} Real)")
    lines.append("")

    # 입력 box 제약 (정규화 공간, [X_MIN, X_MAX] 로 clip)
    lines.append("; input box (per-pixel Linf ball, clipped to valid normalized range)")
    for i in range(N_INPUT):
        lb = max(x[i] - eps, X_MIN)
        ub = min(x[i] + eps, X_MAX)
        lines.append(f"(assert (>= X_{i} {lb:.8f}))")
        lines.append(f"(assert (<= X_{i} {ub:.8f}))")
    lines.append("")

    # 출력 robustness: UNSAFE 조건 = 어떤 alt j 가 true class 보다 크거나 같음
    lines.append("; unsafe iff some other class logit >= true class logit")
    disjuncts = [f"(and (>= Y_{j} Y_{true_c}))" for j in range(N_OUTPUT) if j != true_c]
    lines.append("(assert (or")
    for d in disjuncts:
        lines.append(f"  {d}")
    lines.append("))")
    lines.append("")

    path.write_text("\n".join(lines), encoding="utf-8")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--samples", type=int, nargs="+",
                   default=[0, 95, 1, 2, 3, 4, 5, 6, 7, 8])
    p.add_argument("--eps", type=float, nargs="+",
                   default=[0.005, 0.01, 0.02, 0.05, 0.1])
    p.add_argument("--timeout", type=int, default=120)
    p.add_argument("--ckpt", default=str(HERE / "model" / "mnist_cnn.pth"))
    p.add_argument("--onnx", default="model/mnist_cnn.onnx")  # instances.csv 에 기록될 상대경로
    p.add_argument("--data-root", default=str(HERE / "data"))
    p.add_argument("--vnnlib-dir", default=str(HERE / "vnnlib"))
    p.add_argument("--csv", default=str(HERE / "instances.csv"))
    args = p.parse_args()

    model = load_model(Path(args.ckpt))
    ds = load_testset(Path(args.data_root))
    vdir = Path(args.vnnlib_dir)
    vdir.mkdir(parents=True, exist_ok=True)

    rows = []
    skipped = []
    for idx in args.samples:
        x_t, label = ds[idx]
        x_norm = x_t.numpy().astype(np.float32)  # [1,28,28]
        with torch.no_grad():
            logits = model(x_t.unsqueeze(0)).numpy().flatten()
        pred = int(np.argmax(logits))
        # 깨끗한 입력을 오분류하면 robustness 가 eps=0 에서도 무의미 → 스킵
        if pred != int(label):
            skipped.append((idx, int(label), pred))
            print(f"[skip] sample {idx}: label={label} but pred={pred} (misclassified)")
            continue
        true_c = pred
        for eps in args.eps:
            tag = f"sample{idx}_eps{eps:g}"
            vpath = vdir / f"{tag}.vnnlib"
            write_vnnlib(vpath, x_norm, eps, true_c)
            rows.append((args.onnx, f"vnnlib/{tag}.vnnlib", args.timeout))
        print(f"[ok]   sample {idx}: true_class={true_c}, "
              f"margin={logits[true_c] - np.partition(logits, -2)[-2]:.3f}, "
              f"{len(args.eps)} eps specs")

    with open(args.csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        for r in rows:
            w.writerow(r)

    print(f"\nGenerated {len(rows)} instances -> {args.csv}")
    if skipped:
        print(f"Skipped {len(skipped)} misclassified samples: {skipped}")


if __name__ == "__main__":
    main()
