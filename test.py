"""
test.py — α,β-CROWN 동작 데모 (Assignment #4 필수 산출물).

외부 모델(A#3 의 mnist_cnn.onnx)에 대해 단일 robustness 인스턴스를 α,β-CROWN 으로
검증하고 결과(verified/falsified/timeout)와 시간을 출력한다.

전제: `conda activate abcrown` (README 의 환경 구성 완료).

사용:
  python test.py                       # 기본: sample 0, eps 0.005 (A#3 와 동일, robust 예상)
  python test.py --sample 95 --eps 0.1 # 다른 인스턴스
"""

import argparse
import re
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent          # repo 루트
DEP = HERE / "dependencies"                       # model/vnnlib/results 등 보조 파일
ABCROWN = HERE / "alpha-beta-CROWN" / "complete_verifier"  # repo 루트에 clone

STATUS_MAP = {"unsat": "VERIFIED (robust)", "safe": "VERIFIED (robust)",
              "sat": "FALSIFIED (counterexample found)", "unsafe": "FALSIFIED (counterexample found)",
              "timeout": "TIMEOUT", "unknown": "TIMEOUT"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", type=int, default=0)
    ap.add_argument("--eps", default="0.005")
    ap.add_argument("--timeout", type=int, default=120)
    args = ap.parse_args()

    vnnlib = DEP / "vnnlib" / f"sample{args.sample}_eps{args.eps}.vnnlib"
    if not vnnlib.exists():
        sys.exit(f"VNNLIB not found: {vnnlib}\n먼저 `python dependencies/gen_vnnlib.py` 로 스펙을 생성하세요.")

    onnx = DEP / "model" / "mnist_cnn.onnx"
    config = HERE / "config.yaml"

    cmd = [sys.executable, "abcrown.py",
           "--config", str(config),
           "--onnx_path", str(onnx),
           "--vnnlib_path", str(vnnlib),
           "--results_file", str(DEP / "results" / "test_demo.result"),
           "--timeout", str(args.timeout)]

    print(f"[test] model = {onnx.name}")
    print(f"[test] property = Linf robustness, sample {args.sample}, eps {args.eps} (normalized)")
    print(f"[test] running α,β-CROWN ...\n")

    t0 = time.time()
    proc = subprocess.run(cmd, cwd=str(ABCROWN), capture_output=True, text=True,
                          encoding="utf-8", errors="replace")
    wall = time.time() - t0

    out = proc.stdout + "\n" + proc.stderr
    results = re.findall(r"Result:\s*(\w+)", out)
    times = re.findall(r"Time:\s*([0-9.]+)", out)
    raw = results[-1].lower() if results else "error"
    status = STATUS_MAP.get(raw, f"ERROR ({raw})")
    atime = times[-1] if times else "?"

    print("=" * 56)
    print(f"  RESULT : {status}")
    print(f"  abcrown raw status : {raw}")
    print(f"  abcrown time : {atime}s   (wall {wall:.1f}s)")
    print("=" * 56)

    if raw in ("unsat", "safe", "sat", "unsafe", "timeout", "unknown"):
        print("\ntest.py: α,β-CROWN ran successfully on the external model.")
        sys.exit(0)
    else:
        print("\ntest.py: abcrown did not return a valid status. See output below:\n")
        print(out[-2000:])
        sys.exit(1)


if __name__ == "__main__":
    main()
