# Problem 1 — What types of models are provided (architecture, format)?

`complete_verifier/models/` 디렉터리는 대부분 **PyTorch checkpoint(가중치/state_dict만)** 형태로 모델을 제공한다.
`.pth`는 가중치만 담고 있고 실제 네트워크 구조는 `model_defs.py`(및 `resnet.py`, `vnncomp_resnet.py`)에 별도로 정의되어 있다.
(`docs/abcrown_usage.md`: *"Pytorch checkpoints do not contain model structure information."*)

## 폴더별 아키텍처 & format

| 폴더 | 파일 (format) | 아키텍처 (model_defs.py 실측) |
|------|--------------|------------------------------|
| **bab_attack** | `cifar_small_2px.pth` (PyTorch state_dict) | 소형 CIFAR Conv CNN (ReLU, 적대학습 2/255) — BaB+attack 데모용 |
| | `MadryCNN_no_maxpool_tiny.pt` (PyTorch) | Madry식 CNN(Conv 1→32 5×5…), maxpool 제거 tiny 버전 (MNIST) |
| **cifar10_resnet** | `resnet2b.pth` (state_dict) | **ResNet-2B**: 잔차블록 2개 = conv 5 + linear 2 |
| | `resnet4b.pth` (state_dict) | **ResNet-4B**: 잔차블록 4개 = conv 9 + linear 2 |
| | `resnet.py`, `cifar_eval.py` (.py) | ResNet 구조 정의/평가 스크립트 (※ ResNet-18 width2는 config만 있고 가중치는 외부 다운로드) |
| **crown-ibp** | `README.md`만 (가중치는 wget) | CROWN-IBP/IBP 학습 **dm-large conv 네트워크** (다운로드 후 .pth) |
| **custom_op** | `cifar_wide_adv.pth` | `cifar_model_wide` CNN(conv2+fc2)에 **custom masked-ReLU 연산** 적용 — 사용자 정의 op 데모 |
| **custom_specs** | `custom_specs.pth` | `SimpleFeedForward` **MLP**(hidden=32) — custom 출력 spec 데모 |
| **eran** | `mnist_6_100/6_200/9_100/9_200_nat.pth` | **Fully-connected ReLU MLP**: 6층 or 9층 × 100/200 hidden (예: 784→100→…→10) |
| | `mnist_conv_small/big_*.pth` | MNIST Conv CNN — small(conv2+fc2), big(conv4+fc3) |
| | `cifar_conv_small/big_pgd.pth` | CIFAR Conv CNN — small(conv2+fc2), big(conv4+fc3) |
| | `cifar_resnet_8px.pth` | 소형 **ResNet**(`model_resnet`) |
| **l2_norm** | `cifar_l2_4c3f.pth` | "4 conv + 3 fc" CIFAR CNN(`cifar_conv_big`) — **L2 norm** 검증용 |
| **marabou_cifar10** | `cifar_marabou_small/medium/large.pth` | CIFAR-10 Conv CNN 3종 — **Marabou 벤치마크와 동일 모델**(도구 비교용) |
| **non_relu** | `cifar_conv_small_sigmoid.pth` | **Sigmoid** 활성 Conv CNN (비-ReLU) |
| | `cifar_conv_small_sigmoid_masked.pth` | masked-sigmoid 버전 + `generate_masked_model.py` |
| **oval** | `cifar_base/deep/wide.pth` | CIFAR Conv CNN — base(conv2+fc2), deep(conv4+fc2), wide(conv2 채널↑+fc2) |
| | `base_100/deep_100/wide_100/base_l2_norm_cut.pkl` (pickle) | **가중치 아님** — OVAL 검증 문제 인스턴스(property set) 데이터 |
| **sdp** | `cifar_cnn_a_*.model`, `cifar_cnn_b_*.model`, `mnist_cnn_a_adv.model` (PyTorch, `.model`) | **4-layer CNN**(`cnn_4layer`=`cifar_model_wide`, b=ZeroPad+conv2+fc2) — SDP-FO 적대학습 변형들 |
| **toy** | `mnist_2_20.pth` | **초소형 MLP** 784→20→10 (ReLU 1층) — 완전성 테스트용 |
| **vnncomp22** | `cifar100/vnncomp_resnet.py` (.py) + `UNZIP_MODELS_HERE` | VNN-COMP'22 CIFAR-100용 **ResNet** 구조 정의 (가중치는 외부 압축 해제) |

## 요약 — Format

- **대부분 PyTorch checkpoint = 가중치(state_dict)만**: `.pth`(24) · `.pt`(1) · `.model`(8, sdp). → 구조는 `model_defs.py`에 별도 정의.
- **`.pkl`(4, oval)**: 가중치가 아니라 **검증 문제 인스턴스 데이터**(혼동 주의).
- **`.py`(4)**: 아키텍처 정의/스크립트 (`resnet.py`, `vnncomp_resnet.py` 등).
- **일부는 가중치 미포함, 외부 다운로드**: crown-ibp, vnncomp22, resnet18 → README/placeholder만 존재.
- 빌트인 모델 디렉터리에는 **`.onnx`는 없음**(전부 PyTorch). 단 도구 자체는 ONNX 입력을 지원(VNN-COMP에서 사용).

## 요약 — Architecture (4계열)

1. **Fully-connected ReLU MLP** — toy, custom_specs, eran의 `mnist_6/9_100/200`
2. **Convolutional CNN (ReLU)** — eran conv, oval, sdp, marabou, l2_norm, custom_op, bab_attack
3. **ResNet / residual** — cifar10_resnet(2B/4B/18), eran resnet, vnncomp22 resnet
4. **Non-ReLU(Sigmoid) 활성** — non_relu
