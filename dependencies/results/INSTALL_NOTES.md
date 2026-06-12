# 설치 중 만난 이슈와 해결 (Windows 11 + conda)

α,β-CROWN을 새 conda 환경(`abcrown`, Python 3.11, CUDA 12.1 / RTX 4080)에 설치하며
겪은 문제와 해결 과정. (과제 요구: "Document any issues encountered during installation.")

## 1. repo의 environment_*.yaml을 그대로 못 씀 (Linux 빌드)
- `complete_verifier/environment_pyt251.yaml`은 `linux-64` 전용 conda 빌드 해시로 고정되어
  있어 Windows에서 `conda env create -f`가 해결되지 않음.
- **해결**: `conda create -n abcrown python=3.11` 후 pip로 의존성을 수동 설치.
  PyTorch는 공식 휠 인덱스(`--index-url .../cu121`)에서 설치.

## 2. `auto_LiRPA` 서브모듈 미초기화 → `ModuleNotFoundError: auto_LiRPA`
- alpha-beta-CROWN clone 시 `auto_LiRPA/` 디렉터리가 **비어 있음**(git submodule).
  `complete_verifier/auto_LiRPA`는 24바이트 포인터 파일이었음.
- **해결**:
  ```bash
  git -C alpha-beta-CROWN submodule update --init --recursive
  pip install --no-deps -e alpha-beta-CROWN/auto_LiRPA   # auto_LiRPA 0.7.1
  ```

## 3. abcrown import 단계에서 누락 모듈 연쇄
실행 시 단계별로 빠진 패키지가 드러남(요구사항에 없던 import). 차례로 설치:
- `graphviz`  (auto_LiRPA `tools.py`의 `from graphviz import Digraph`)
- `skl2onnx`  (`load_model.py`의 `from skl2onnx.helpers...`)
- `gurobipy`  (`lp_mip_solver/__init__.py`가 모듈 로드 시 `import gurobipy`)
  - 본 실험은 BaB(beta-CROWN)만 사용하므로 Gurobi를 실제로 호출하지 않음. import만
    충족되면 되고, 소형 모델은 free 라이선스로도 동작.

## 4. onnx2pytorch 변환 경고 (무해)
- `UserWarning: The given NumPy array is not writable...` 및
  `Using experimental implementation that allows 'batch_size > 1'`.
- 결과 정확성에 영향 없음. PyTorch eval 출력과 abcrown 내부 출력이 A#3 logits와
  동일함을 확인(예: sample 0 → `[-18.21, 0.67, ..., 19.42, ...]`).

## 5. 검증된 동작
- `torch.cuda.is_available() == True` (RTX 4080).
- 단일 probe: sample 0 / eps 0.005 → `Result: unsat`(verified) in ~1.6s,
  "Verified with initial CROWN!" (BaB 불필요). A#3 Marabou의 UNSAT(46.1s)와 일치.
