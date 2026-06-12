# Problem 1 — What verification configurations (YAML files) are available?

## 위치
검증 설정(YAML)은 `models/`가 **아니라** `complete_verifier/exp_configs/` 디렉터리에 있다 (총 **263개**).
한 개의 YAML이 모델·데이터셋·검증 속성·솔버 파라미터를 모두 기술하며, 다음과 같이 실행한다.

```bash
python abcrown.py --config exp_configs/<...>/XXX.yaml
```

## 하위 폴더별 YAML 개수 & 용도

| 폴더 | 개수 | 용도 |
|------|------|------|
| `tutorial_examples/` | 18 | **입문용 예제(주석 풍부)** — Problem 2 템플릿으로 직접 사용 |
| `beta_crown/` | 27 | β-CROWN(BaB + per-neuron split) 기법 설정 |
| `GCP-CROWN/` | 13 | GCP-CROWN(cutting plane 강화) 설정 |
| `BICCOS/` | 128 | BICCOS(cut 기반 검증) 대규모 설정 모음 |
| `bab_attack/` | 6 | BaB + adversarial attack 조합 설정 |
| `vnncomp21/` | 14 | VNN-COMP 2021 대회 벤치마크 |
| `vnncomp22/` | 27 | VNN-COMP 2022 대회 벤치마크 |
| `vnncomp23/` | 13 | VNN-COMP 2023 대회 벤치마크 |
| `vnncomp24/` | 8 | VNN-COMP 2024 대회 벤치마크 |
| `vnncomp25/` | 9 | VNN-COMP 2025 대회 벤치마크 |
| **합계** | **263** | |

## tutorial_examples 주요 파일 (Problem 2에서 템플릿으로 활용)

| 파일 | 의미 |
|------|------|
| `basic.yaml`, `cifar_resnet_2b.yaml` | 기본 PyTorch 모델 + Linf robustness 예제 |
| `cifar_l2_norm.yaml` | L2 norm 검증 예제 |
| `pytorch_model_with_one_vnnlib.yaml`, `pytorch_model_with_batch_vnnlib.yaml` | **PyTorch 모델 + VNNLIB 스펙** |
| `onnx_with_one_vnnlib.yaml`, `onnx_with_batch_vnnlib.yaml` | **ONNX 모델 + VNNLIB 스펙** |
| `onnx_with_built-in_dataset_linf_bound.yaml` | ONNX 모델 + 내장 데이터셋 + Linf |
| `custom_model.yaml`, `custom_model_data_example.yaml`, `custom_box_data_example.yaml` | 사용자 정의 모델/데이터 로더 |
| `custom_op_example.yaml`, `custom_op_general_activation.yaml` | 사용자 정의 연산/활성화 함수 |
| `custom_specs.yaml` (+ `.vnnlib`, `.csv`) | 사용자 정의 출력 스펙 |
| `mnist_cnn_a_adv.yaml` | MNIST CNN 적대학습 모델 예제 |

→ PyTorch/ONNX × 단일/배치 VNNLIB × custom(model·data·op·spec) 조합을 모두 예시로 제공한다.

## YAML 설정 구조 (한 config의 섹션과 역할)

| 섹션 | 역할 | 주요 키 예시 |
|------|------|------------|
| `general` | 전역(장치·정밀도·검증기 종류) | `device`, `complete_verifier: bab`, `conv_mode` |
| `model` | 모델 지정 | `name`(model_defs.py 함수) · `path`(.pth) · `onnx_path` |
| `data` | 데이터셋·전처리 | `dataset`, `mean`, `std`, `start`, `end` |
| `specification` | **검증 속성** | `norm`(.inf/2/1) · `epsilon` · `vnnlib_path` |
| `solver` | 바운드 솔버 파라미터 | `batch_size`, `alpha-crown`, `beta-crown` |
| `bab` | branch-and-bound | `timeout`, `branching`(babsr/fsb/kfsb) |
| `attack` | PGD 반례 사전 탐색 | `pgd_order`, `pgd_steps`, `pgd_restarts` |

## 공식 레퍼런스

- **`complete_verifier/docs/abcrown_all_params.yaml`** — 모든 옵션과 기본값이 주석과 함께 정리된 **사람이 읽기 좋은 마스터 문서**. 최상위 9개 섹션: `general / model / data / specification / solver / bab / attack / debug / solving`.
- **`complete_verifier/arguments.py`** — 설정 스키마의 코드 원본.
- **`complete_verifier/docs/abcrown_usage.md`** — 사용법·실행 방법 설명.

## 결론

Problem 1-(2)의 답 = **`complete_verifier/exp_configs/` 디렉터리의 263개 YAML 설정 파일**.
각 YAML은 `model / data / specification / solver / bab / attack` 섹션으로 구성되며, 전체 옵션 구조의 근거는 `docs/abcrown_all_params.yaml`이다.
