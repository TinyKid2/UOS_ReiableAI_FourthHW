"""
α,β-CROWN 배치 검증 러너 (Problem 2).

instances.csv 의 (onnx, vnnlib, timeout) 인스턴스마다 abcrown.py 를 1회 실행하고
stdout 에서 결과(unsat/sat/timeout)와 시간을 파싱해 요약표를 만든다.

상태 매핑 (abcrown -> 본 과제 용어):
  unsat            -> verified  (robust; 모든 입력에서 속성 성립)
  sat              -> falsified (반례 존재)
  timeout/unknown  -> timeout

산출물:
  results/summary.csv  (인스턴스별 status/time)
  results/summary.md   (사람이 읽는 요약표)
  results/raw/<tag>.log (인스턴스별 abcrown 원시 출력)

사용:
  python run_problem2.py [--abcrown-dir <complete_verifier 경로>] [--limit N]
"""

import argparse
import csv
import re
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent            # repo 루트
DEP = HERE / "dependencies"                         # model/vnnlib/results/instances 등
DEFAULT_ABCROWN = (HERE / "alpha-beta-CROWN" / "complete_verifier")  # repo 루트에 clone

RESULT_RE = re.compile(r"Result:\s*(\w+)")
TIME_RE = re.compile(r"Time:\s*([0-9.]+)")
TAG_RE = re.compile(r"sample(\d+)_eps([0-9.]+)")

STATUS_MAP = {
    "unsat": "verified",
    "safe": "verified",
    "sat": "falsified",
    "unsafe": "falsified",
    "timeout": "timeout",
    "unknown": "timeout",
}


def parse_output(text: str):
    """abcrown stdout 에서 (status, abcrown_time) 추출. 마지막 Result 를 사용."""
    results = RESULT_RE.findall(text)
    times = TIME_RE.findall(text)
    raw = results[-1].lower() if results else "error"
    status = STATUS_MAP.get(raw, raw)
    atime = float(times[-1]) if times else None
    return status, atime, raw


def run_instance(py, abcrown_dir, config, onnx, vnnlib, timeout, raw_dir):
    tag = vnnlib.stem
    cmd = [
        py, "abcrown.py",
        "--config", str(config),
        "--onnx_path", str(onnx),
        "--vnnlib_path", str(vnnlib),
        "--results_file", str(raw_dir / f"{tag}.result"),
        "--timeout", str(timeout),
    ]
    t0 = time.time()
    proc = subprocess.run(cmd, cwd=str(abcrown_dir), capture_output=True, text=True,
                          encoding="utf-8", errors="replace")
    wall = time.time() - t0
    out = proc.stdout + "\n" + proc.stderr
    (raw_dir / f"{tag}.log").write_text(out, encoding="utf-8")
    status, atime, raw = parse_output(out)
    if proc.returncode != 0 and status == "error":
        status = "error"
    return tag, status, atime, wall, raw


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--abcrown-dir", default=str(DEFAULT_ABCROWN))
    p.add_argument("--config", default=str(HERE / "config.yaml"))
    p.add_argument("--instances", default=str(DEP / "instances.csv"))
    p.add_argument("--limit", type=int, default=0, help="앞 N개만 실행(0=전체)")
    args = p.parse_args()

    abcrown_dir = Path(args.abcrown_dir)
    config = Path(args.config)
    raw_dir = DEP / "results" / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    with open(args.instances, newline="", encoding="utf-8") as f:
        rows = [r for r in csv.reader(f) if r]
    if args.limit:
        rows = rows[: args.limit]

    print(f"Running {len(rows)} instances with α,β-CROWN ...\n")
    results = []
    for i, (onnx_rel, vnnlib_rel, timeout) in enumerate(rows, 1):
        onnx = (DEP / onnx_rel).resolve()
        vnnlib = (DEP / vnnlib_rel).resolve()
        m = TAG_RE.search(vnnlib.stem)
        sample, eps = (int(m.group(1)), m.group(2)) if m else (-1, "?")
        tag, status, atime, wall, raw = run_instance(
            sys.executable, abcrown_dir, config, onnx, vnnlib, timeout, raw_dir)
        atime_s = f"{atime:.2f}" if atime is not None else "-"
        print(f"[{i:>2}/{len(rows)}] {tag:<24} -> {status:<10} "
              f"(abcrown {atime_s}s / wall {wall:.1f}s)  raw={raw}")
        results.append({
            "sample": sample, "eps": eps, "tag": tag,
            "status": status, "abcrown_time": atime, "wall_time": round(wall, 2),
            "raw": raw,
        })
        # 부분 결과도 매번 저장(중단 대비)
        write_outputs(results)

    summarize(results)


def write_outputs(results):
    out_csv = DEP / "results" / "summary.csv"
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["sample", "eps", "tag", "status",
                                          "abcrown_time", "wall_time", "raw"])
        w.writeheader()
        w.writerows(results)


def summarize(results):
    n = len(results)
    ver = sum(r["status"] == "verified" for r in results)
    fal = sum(r["status"] == "falsified" for r in results)
    tmo = sum(r["status"] == "timeout" for r in results)
    err = sum(r["status"] not in ("verified", "falsified", "timeout") for r in results)
    times = [r["abcrown_time"] for r in results if r["abcrown_time"] is not None]
    mean_t = sum(times) / len(times) if times else 0.0
    max_t = max(times) if times else 0.0

    lines = ["# α,β-CROWN — Problem 2 결과 요약", "",
             f"- 총 인스턴스: {n}",
             f"- verified(robust): {ver}, falsified: {fal}, timeout: {tmo}, error: {err}",
             f"- abcrown 평균 시간: {mean_t:.2f}s, 최대: {max_t:.2f}s", "",
             "| sample | true_class 기준 ε | status | abcrown time (s) | wall (s) |",
             "|---|---|---|---|---|"]
    for r in sorted(results, key=lambda r: (r["sample"], float(r["eps"]))):
        at = f"{r['abcrown_time']:.2f}" if r["abcrown_time"] is not None else "-"
        lines.append(f"| {r['sample']} | {r['eps']} | {r['status']} | {at} | {r['wall_time']} |")
    (DEP / "results" / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"\n=== Summary: verified={ver} falsified={fal} timeout={tmo} error={err} "
          f"(mean {mean_t:.2f}s, max {max_t:.2f}s) ===")
    print(f"Wrote results/summary.csv and results/summary.md")


if __name__ == "__main__":
    main()
