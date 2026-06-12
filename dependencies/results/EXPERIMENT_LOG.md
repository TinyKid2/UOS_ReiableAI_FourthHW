# 실험 일지 — 어떤 파일을 무엇으로 돌렸고, 어떤 시행착오가 있었나

α,β-CROWN으로 외부 모델(A#3 MNIST CNN)을 검증한 **실험 수행 과정**의 기록.
설치 단계에서 겪은 문제(서브모듈, 누락 모듈 등)는 별도 문서
[`INSTALL_NOTES.md`](INSTALL_NOTES.md)에 정리했고, 여기서는 *실험 자체*에 집중한다.

---

## A. 실험 대상 파일 (무엇을 실험했나)

| 파일 | 역할 | 비고 |
|---|---|---|
| `problem2/model/mnist_cnn.onnx` (+ `mnist_cnn.onnx.data`) | 검증 대상 **외부 모델**(ONNX, 외부 가중치 분리) | A#3에서 복사. `models/`에 없는 외부 모델 |
| `problem2/model/mnist_cnn.pth`, `model.py` | 원본 PyTorch 정의/체크포인트 | clean 예측 계산용(gen_vnnlib가 사용) |
| `problem2/gen_vnnlib.py` | MNIST 샘플 → Linf robustness VNNLIB 스펙 생성기 | A#3와 동일 속성 재현 |
| `problem2/vnnlib/sample{idx}_eps{e}.vnnlib` | 생성된 검증 속성 30개 | samples × eps |
| `problem2/instances.csv` | `(onnx, vnnlib, timeout)` 인스턴스 목록 | 배치 입력 |
| `problem2/config.yaml` | α,β-CROWN 실행 설정 | device/conv_mode/attack/bab |
| `problem2/run_problem2.py` | 배치 실행 + stdout 파싱 + 요약표 작성 | 인스턴스마다 `abcrown.py` 1회 호출 |
| `problem2/test.py` | 단일 인스턴스 데모(과제 필수) | sanity check |

- **모델 구조**: `Conv(1→32,3)→ReLU→MaxPool2 → Conv(32→64,3)→ReLU→MaxPool2 → Flatten → Linear(1600→128)→ReLU→Dropout → Linear(128→10)`. 입력 `1×28×28`(정규화 MNIST, mean=0.1307, std=0.3081), 출력 10 logits.
- **실험 행렬**: samples `{0, 1, 2, 3, 95}` × eps `{0.005, 0.01, 0.015, 0.02, 0.05, 0.1}` = **30 인스턴스**. sample 0·95는 A#3와 직접 비교하려고 포함(A#3에서 95는 OOM났던 케이스), eps는 A#3 범위(0.005~0.02)에 큰 값(0.05, 0.1)을 더해 verified/falsified가 섞이도록 확장.

---

## B. 실험 과정에서의 시행착오

실험은 "한 번에 30개를 돌리기"가 아니라, **리스크가 큰 부분을 먼저 단발로 확인하고
넘어가는** 식으로 진행했다. 순서대로 정리한다.

### B-1. ONNX 외부 가중치(.onnx.data) + MaxPool이 abcrown에서 로드되는가 (가장 큰 리스크)
- 이 모델은 (1) 가중치가 `.onnx.data`로 분리되어 있고, (2) **MaxPool**을 포함한다. abcrown은
  외부 ONNX를 `onnx2pytorch`로 PyTorch 그래프로 변환하는데, 이 두 가지가 변환에서 깨질
  위험이 있었다.
- **왜 MaxPool이 리스크인가**: 검증기의 "표준 경로(happy path)"는 Conv+ReLU다. MaxPool은
  이와 달라서 두 단계 모두에서 덜 다져진 경로를 탄다.
  - *변환 단계*: ONNX `MaxPool` 노드의 속성(`kernel_shape/strides/pads/ceil_mode` 등)을
    `nn.MaxPool2d`로 정확히 매핑해야 하는데, 풀링은 Conv/ReLU보다 덜 쓰이는 코드 경로라
    padding·출력 shape 추론에서 변환이 깨지거나 *조용히 잘못된 shape*가 나올 수 있다.
  - *bound 전파 단계*: CROWN은 비선형 연산마다 선형 완화(relaxation)를 적용하는데,
    ReLU `max(0,x)`는 조각이 2개라 완화가 표준화돼 있는 반면 MaxPool `max(x₁,…,x_k)`는
    조각이 k개이고 입력 구간이 겹치면 어느 입력이 최대인지조차 불확실해, 완화가 더
    복잡하고 느슨하다(이 부분의 conv_mode 대응은 B-2 참고).
  - 즉 "MaxPool을 썼다"가 곧 오류는 아니지만, 순수 Conv+ReLU였다면 그냥 돌았을 것을
    **미리 확인하고 설정을 맞춰야 했다**.
- **대응**: 30개 배치를 돌리기 전에 **단발 probe**로 sample 0 / eps 0.005 한 건만 먼저 실행.
  - `.onnx.data`는 `.onnx`와 같은 디렉터리에 두면 자동 로드됨을 확인 → 두 파일을 함께 복사.
  - abcrown 내부 변환 출력의 logits가 A#3 PyTorch 출력과 **동일**(`sample 0 → [-18.21, 0.67, …, 19.42, …]`, argmax=7)함을 확인. 변환이 의미를 보존함을 검증하고 나서야 배치로 넘어갔다.

### B-2. MaxPool 그래프 호환성 — `conv_mode`
- auto_LiRPA의 기본 conv 처리(`patches` 모드)는 conv-only 그래프에 최적화되어 있어,
  MaxPool이 끼면 bound 전파 경로에서 호환성 문제가 날 수 있다.
- **대응**: `config.yaml`에서 `general.conv_mode: matrix`로 설정. patches보다 메모리는 더
  쓰지만 MaxPool 포함 그래프에서 안정적으로 동작한다.

### B-3. ε를 "정규화 공간"으로 맞추기 — VNNLIB 직접 기입
- abcrown은 `epsilon + dataset` 옵션을 주면 내부에서 정규화를 자동 적용하는데, 이 경로는
  "ε가 픽셀 [0,1] 공간 기준인지, 정규화 공간 기준인지"가 모호해서 A#3와 다른 속성이 될
  위험이 있었다.
- **대응**: 자동 정규화 경로를 쓰지 않고, `gen_vnnlib.py`에서 **정규화 공간의 픽셀 bound를
  VNNLIB에 직접** 써넣었다. 박스는 `[max(x_i−ε, X_MIN), min(x_i+ε, X_MAX)]`,
  `X_MIN=(0−mean)/std, X_MAX=(1−mean)/std`. 이로써 A#3 Marabou 속성과 1:1로 일치.

### B-4. 속성 인코딩 차이 — 9개 개별 쿼리 vs 단일 disjunction
- A#3 Marabou는 robustness를 `logit_true − logit_alt ≤ 0`인 **alt 9개 개별 쿼리**로 풀었다.
- abcrown은 "어떤 alt든 `Y_j ≥ Y_true`이면 unsafe"라는 **단일 disjunction**(`(assert (or …))`)을
  BaB로 한 번에 처리한다. 같은 속성을 더 적은 쿼리로 검증. `unsat`이면 verified(robust),
  `sat`이면 falsified(반례).

### B-5. clean 단계에서 오분류되는 샘플 처리
- 깨끗한 입력을 모델이 이미 틀리게 분류하면 ε=0에서도 robustness가 무의미하다.
- **대응**: `gen_vnnlib.py`가 각 샘플의 clean 예측을 먼저 계산해 `pred != label`이면
  `[skip]`으로 건너뛰고 스펙을 만들지 않는다. (선택한 0,1,2,3,95는 모두 정분류라 스킵 없음.)

### B-6. falsified를 빠르게 잡기 — PGD 우선
- 큰 ε에서는 반례가 존재할 수 있는데, BaB로 전체 탐색을 끝까지 돌리면 timeout까지 시간을
  버릴 수 있다.
- **대응**: `attack.pgd_order: before`로 **검증 전에 PGD 공격을 먼저** 돌려 반례를 탐색.
  실제로 sample 95 / eps 0.1이 BaB 없이 **0.45s에 PGD로 반례 발견**(falsified)되었다.

### B-7. 결과 파싱의 시행착오 — abcrown stdout 해석
- abcrown은 결과를 stdout에 텍스트로 출력하므로 러너가 이를 파싱해야 했다. 신뢰성 있게
  뽑기 위해 다음을 처리:
  - `Result:`/`Time:` 정규식에서 **마지막 매치**를 사용(중간 로그에 비슷한 토큰이 섞임).
  - 상태 매핑: `unsat/safe → verified`, `sat/unsafe → falsified`, `timeout/unknown → timeout`.
  - `returncode != 0`이고 결과 토큰도 없으면 `error`로 분류.
  - **매 인스턴스마다 부분 결과를 `summary.csv`에 즉시 저장**(중간에 끊겨도 진행분 보존).
  - 인스턴스별 원시 출력은 `results/raw/<tag>.log`로 남김.

### B-8. abcrown이 만드는 캐시 파일이 git에 끌려옴
- 실행하면 abcrown이 VNNLIB마다 `*.vnnlib.compiled` 바이너리 캐시를 자동 생성한다. 이게
  추적되어 커밋에 섞였다.
- **대응**: `git rm --cached`로 추적 해제하고 `.gitignore`에 `*.vnnlib.compiled`,
  `problem2/results/raw/`, `probe_*.txt` 등을 추가.

> 설치 단계의 시행착오(repo의 Linux 전용 environment.yaml, auto_LiRPA 서브모듈 미초기화,
> graphviz/skl2onnx/gurobipy import 연쇄 누락)는 [`INSTALL_NOTES.md`](INSTALL_NOTES.md) 참고.

---

## C. 실험 결과에서 관찰된 것

전체 결과표는 [`summary.md`](summary.md) 참고. 핵심 관찰:

- **30개 → verified 24 / falsified 1 / timeout 5.**
- 작은 ε(≤0.05)는 거의 전부 **초기 CROWN/α-CROWN만으로 ~1.4–1.6s에 verified**되었다
  (BaB 분기 불필요, "Verified with initial CROWN!"). 즉 쉬운 경우는 bound 전파 한 번으로 끝.
- **sample 95(A#3에서 OOM났던 샘플)의 ε 전이**가 한 샘플 안에서 검증의 본질을 보여준다:
  - ε ≤ 0.02 → **verified** (~1.5–3.4s). A#3 Marabou가 16GB에서 **OOM**났던 구간을 abcrown은
    OOM 없이 통과.
  - ε = 0.05 → **timeout** (120s 초과).
  - ε = 0.1 → **falsified** (PGD가 0.45s에 반례). → `verified → timeout → falsified` 전이.
- **ε = 0.1은 모든 샘플에서 timeout**(125–141s). 큰 perturbation에서는 분기 공간이 폭발해 BaB가
  120s 안에 못 끝낸다 — 검증 문제의 NP-완전성이 드러나는 지점.
- **평균 시간 해석 주의**: `summary.md`의 평균 23.66s는 timeout(120s+) 5건이 끌어올린 값이다.
  verified만 보면 인스턴스당 **~1.6s**. (A#3 Marabou는 같은 sample 0에서 ~46s.)

### 한 줄 요약
같은 모델·같은 속성에서 α,β-CROWN은 GPU bound 전파로 대부분의 인스턴스를 ~1.6s에
verified하고, A#3에서 OOM났던 sample 95도 처리한다. 다만 큰 ε 경계 케이스는 abcrown도
timeout이며, 이때 PGD가 반례를 빠르게 찾아주는 구조가 실험에서 실제로 동작했다.
