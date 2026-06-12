# UOS 신뢰가능 인공지능 — Assignment #4 (α,β-CROWN)

작성자: 김재원 / G202548009

α,β-CROWN(linear bound propagation + branch-and-bound 기반 신경망 검증기)을 탐색하고,
**Assignment #3에서 Marabou로 검증했던 동일한 MNIST CNN을 외부 모델로 가져와** Linf
robustness를 검증한 뒤 두 도구를 직접 비교한 과제다.

## 제출물 위치 (Submission Checklist 매핑)

| 체크리스트 항목 | 파일 |
|---|---|
| ① 의존성/환경 | [`requirements.txt`](requirements.txt), [`environment.yml`](environment.yml) |
| ② test.py | [`test.py`](test.py) |
| ③ 검증용 YAML 설정 | [`config.yaml`](config.yaml) |
| ④ report.pdf (1–2장) | [`report.pdf`](report.pdf) |
| ⑤ README | 본 파일 |
| Exploration report (Problem 1) | [`dependencies/docs/`](dependencies/docs/) |

## 폴더 구성

루트에는 제출 핵심 파일과 실행 스크립트를 두고, 모델·스펙·결과 등 보조 파일은
`dependencies/` 아래에 둔다.

```
.
├── README.md            # 본 파일 (설치·실행·구성)
├── report.pdf           # 분석 보고서 (1–2장)
├── requirements.txt / environment.yml   # 재현 환경
├── config.yaml          # α,β-CROWN 검증 설정 (input_shape, solver/bab/attack)
├── test.py              # 단일 인스턴스 데모 (필수 산출물)
├── run_problem2.py      # 배치 실행 + 결과 파싱/요약
└── dependencies/
    ├── gen_vnnlib.py    # MNIST 샘플 → Linf robustness VNNLIB 스펙 생성
    ├── instances.csv    # (onnx, vnnlib, timeout) 인스턴스 목록
    ├── model/           # 외부 모델: mnist_cnn.onnx(+.data), .pth, model.py (A#3에서 복사)
    ├── vnnlib/          # 생성된 검증 속성 30개 (sample{idx}_eps{e}.vnnlib)
    ├── results/         # summary.csv/md, INSTALL_NOTES.md, EXPERIMENT_LOG.md
    └── docs/            # Problem 1 탐색 보고서 (모델·설정·Marabou 비교) + abcrown README 한글본
```

> α,β-CROWN 본체(`alpha-beta-CROWN/`)는 용량이 커 저장소에 포함하지 않는다. 아래 환경 구성에서
> repo 루트에 직접 clone하면 `test.py`/`run_problem2.py`가 자동으로 찾는다.

## 검증 대상 모델 · 속성

- **모델**: `dependencies/model/mnist_cnn.onnx` (외부 가중치 `mnist_cnn.onnx.data` 분리). 구조
  `Conv(1→32,3)→ReLU→MaxPool2 → Conv(32→64,3)→ReLU→MaxPool2 → Flatten → Linear(1600→128)→ReLU→Dropout → Linear(128→10)`.
  입력 `1×28×28` (정규화 MNIST, mean=0.1307, std=0.3081), 출력 10 logit.
- **속성**: Linf robustness — 정규화 픽셀마다 `[x_i−ε, x_i+ε]`를 `[X_MIN, X_MAX]`로 clip한
  ℓ∞-ball 안에서 true class가 항상 argmax인지 검증. `unsat`→verified(robust), `sat`→falsified(반례).

## 환경 구성 (Windows + CUDA, conda)

```bash
# 1) 새 conda 환경
conda create -n abcrown python=3.11 -y
conda activate abcrown

# 2) PyTorch (CUDA 12.1)
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121

# 3) 나머지 의존성
pip install -r requirements.txt
pip install --no-deps git+https://github.com/Verified-Intelligence/onnx2pytorch.git

# 4) α,β-CROWN 본체 + auto_LiRPA 서브모듈 (repo 루트에 clone)
git clone --recursive https://github.com/Verified-Intelligence/alpha-beta-CROWN.git
pip install --no-deps -e alpha-beta-CROWN/auto_LiRPA
```

> 설치 중 만난 문제와 해결은 [`dependencies/results/INSTALL_NOTES.md`](dependencies/results/INSTALL_NOTES.md),
> 실험 수행 과정의 시행착오는 [`dependencies/results/EXPERIMENT_LOG.md`](dependencies/results/EXPERIMENT_LOG.md) 참고.

## 실행 방법

모두 **repo 루트에서** 실행한다(스크립트가 `dependencies/` 경로를 자동 인식).

```bash
# (a) VNNLIB 스펙 + instances.csv 생성 (A#3 샘플 0·95 포함)
python dependencies/gen_vnnlib.py --samples 0 95 1 2 3 --eps 0.005 0.01 0.015 0.02 0.05 0.1

# (b) 단일 데모 (필수 산출물 test.py)
python test.py --sample 0 --eps 0.005          # VERIFIED 예상

# (c) 전체 배치 검증 + 요약표 생성
python run_problem2.py
#  -> dependencies/results/summary.csv, dependencies/results/summary.md
```

> `test.py`/`run_problem2.py`는 repo 루트에 clone한 `alpha-beta-CROWN/complete_verifier/abcrown.py`를
> 인스턴스별로 호출한다(기본 경로 자동 인식). 다른 위치에 두었다면 `run_problem2.py --abcrown-dir <경로>`로 지정한다.

## 결과 요약

30 인스턴스 → **verified 24 · falsified 1 · timeout 5** (verified 평균 ~1.6s). 동일 모델·속성에서
α,β-CROWN은 Marabou(A#3) 대비 같은 sample 0을 **~28배 빠르게**(46s→1.6s) 검증했고, A#3에서
**OOM**났던 sample 95도 OOM 없이 처리했다. 자세한 분석은 [`report.pdf`](report.pdf) 참고.
