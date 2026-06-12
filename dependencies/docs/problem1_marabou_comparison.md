# Problem 1 — How does α,β-Crown's model specification differ from Marabou's?

> **Caveat**: 아래 Marabou 관련 세부(.nnet 포맷, Python API 함수명, SMT 내부)는 일반 지식과 Assignment #3 경험을 기반으로 한다. 제출 전 본인의 A#3 작업 내용과 대조해 확인할 것.

## 핵심 차이 요약

| 구분 | α,β-CROWN | Marabou |
|------|-----------|---------|
| **모델 포맷** | PyTorch `.pth`(권장) 또는 ONNX | ONNX 또는 `.nnet` |
| **모델 구조 정보** | `.pth`는 **가중치만** → 구조를 `model_defs.py`에 별도 정의 필요. (ONNX는 자기완결) | ONNX/.nnet 한 파일에 **구조+가중치 자기완결** |
| **설정 방식** | 선언적 **단일 YAML** (`--config XXX.yaml`) | 명령형 **Python/C++ API** 또는 property 파일 + CLI |
| **속성(spec) 표현** | YAML에 Lp robustness(`norm`+`epsilon`) 직접 기술, 또는 VNNLIB, 또는 custom | 변수 제약(API `setLowerBound`/`setUpperBound`/`addEquation`) 또는 property 파일, 또는 VNNLIB |
| **데이터셋 처리** | 내장 로더(MNIST/CIFAR) + `start`/`end`로 다중 인스턴스 일괄 검증 | 보통 인스턴스(입력 1개) 단위 |
| **지원 연산자 범위** | ResNet, Attention, 다양한 비선형 활성화 함수 지원 (auto_LiRPA 기반) | Fully-Connected, ReLU, Conv 등 Piecewise-linear 구조 중심 |
| **데이터 전처리** | YAML 내 `mean`/`std` 입력으로 자동 수식 통합 | 사용자가 Bound 직접 계산 또는 ONNX 모델 내 임베딩 필요 |
| **내부 기법** | linear bound propagation + branch-and-bound (GPU 가속) | SMT 기반(Reluplex / simplex), 정확 산술 |

## 상세

### 1. 모델 명세 — 구조 분리 vs 자기완결
α,β-CROWN에서 PyTorch checkpoint(`.pth`)는 **가중치(state_dict)만** 담고 있어 네트워크 구조 정보가 없다. 따라서 `model_defs.py`에 동일한 구조를 정의하고 YAML의 `model.name`으로 연결해야 한다.
(`docs/abcrown_usage.md`: *"Pytorch checkpoints do not contain model structure information, so you also need to provide the Pytorch definition of the model."*)
반면 ONNX를 쓰면 구조+가중치가 한 파일에 들어있어 별도 정의가 필요 없다. **Marabou는 ONNX/.nnet을 사용하므로 항상 자기완결적**이라는 점이 가장 큰 차이다.

### 2. 설정 방식 — 선언적 YAML vs 명령형 API
α,β-CROWN은 모델·데이터·스펙·솔버를 **하나의 YAML 파일**에 선언하고 `python abcrown.py --config`로 실행한다 (코드를 거의 작성하지 않음).
Marabou는 일반적으로 Python 스크립트에서 모델을 로드하고 입력/출력 변수에 제약을 거는 **API 호출**(예: `network.setLowerBound`, `network.addInequality`)로 검증을 구성한다. 즉, 설정이 "데이터(YAML)"냐 "코드(API)"냐의 차이가 있다.

### 3. 속성(specification) — Lp robustness 내장 vs 제약 직접 기술
α,β-CROWN은 robustness 검증을 위해 YAML에 `norm`과 `epsilon`만 적으면 ℓ∞/ℓ2 ball 스펙을 자동 생성한다. 더 일반적인 속성은 VNNLIB 파일로 줄 수 있다.
Marabou는 입력/출력 변수에 대한 선형 제약을 직접 명시하는 방식이며, 역시 VNNLIB도 지원한다.

### 4. 공통점 — VNNLIB
**두 도구 모두 VNN-COMP 표준인 VNNLIB(`.vnnlib`) 속성 포맷을 지원**한다 (`docs/read_vnnlib.md`). 따라서 "모델 명세"는 다르지만(PyTorch+구조 / ONNX 자기완결), "속성 명세"는 VNNLIB을 통해 호환 가능하다. A#3에서 만든 VNNLIB 속성을 그대로 α,β-CROWN에 재사용할 수 있다는 점은 Problem 2(동일 모델 비교)에서 활용하기 좋다.

### 5. 연산자(Operator) 및 레이어 지원 범위의 한계
모델 명세(format)가 ONNX 등으로 동일하더라도, 내부적으로 수용 가능한 신경망 구조의 복잡도에서 큰 차이가 난다.
- **α,β-CROWN**: auto_LiRPA 라이브러리 기반이라 CNN·MLP뿐 아니라 ResNet(residual connection), Attention(Transformer), 복잡한 비선형 활성화 함수(Sigmoid, Tanh, Swish 등)까지 광범위하게 모델 명세로 받아들인다.
- **Marabou**: 주로 piecewise-linear 연산(FC, ReLU, Conv2D, MaxPool, Sign)에 최적화되어 있다. 최근 ONNX 지원이 강화되었으나, 조금만 복잡한 비선형 레이어나 특이한 연산자가 들어가면 파싱 단계에서 에러가 나거나 검증이 불가능한 경우가 많다.

> α,β-CROWN은 auto_LiRPA 기반으로 ResNet, Attention 등 복잡한 비선형 구조 명세가 가능한 반면, Marabou는 Reluplex 기반의 특성상 Piecewise-linear(ReLU, MaxPool 등) 중심의 구조 명세에 최적화되어 있다.

### 6. 데이터 전처리(Normalization) 명세 방식
입력 이미지의 Lp robustness를 검증할 때 `[0, 1]` 범위 입력을 모델이 학습한 `mean`, `std`로 정규화하는 과정이 필요하며, 이 전처리를 어디서 명세하느냐에서 차이가 난다.
- **α,β-CROWN**: YAML 설정 파일에 `mean`/`std`를 배열로 주면, 도구가 입력 bound를 계산할 때 전처리 과정을 자동으로 수식에 포함해 검증한다(모델 파일 자체를 건드릴 필요 없음).
- **Marabou**: API 호출 시 입력 변수 각각에 전처리가 반영된 bound(`setLowerBound`/`setUpperBound`)를 사용자가 직접 계산해 입력하거나, ONNX 모델 맨 앞에 전처리 레이어(Normalization layer)가 병합(embed)되어 있어야 한다.

### 7. VNNLIB 속성 매핑의 편의성
두 도구 모두 VNNLIB을 지원하지만, 이를 모델과 연결하는 방식에 미묘한 차이가 있다.
- **α,β-CROWN**: PyTorch DataLoader의 차원(`[C, H, W]`)을 그대로 인식하므로, VNNLIB 이미지 스펙을 다차원 텐서 형태로 자연스럽게 매핑한다.
- **Marabou (Python API 기준)**: VNNLIB을 로드할 때 모델 입력 노드 이름(string)이나 변수 인덱스를 Marabou 내부 변수(variable)와 명시적으로 매핑하는 코드를 작성해야 하는 경우가 많아 스크립트가 비교적 복잡해진다.

## 결론
α,β-CROWN의 모델 명세는 **PyTorch(가중치) + 구조 정의 분리 / ONNX**를 YAML로 묶는 선언적 방식이고, Marabou는 **ONNX·.nnet 자기완결 모델 + API/제약 기반** 명령형 방식이다. 속성 표현은 VNNLIB을 통해 공통 기반을 갖는다.
