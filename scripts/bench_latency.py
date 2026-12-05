"""Measure sequential, in-process FastAPI request latency on a fixture model."""

import argparse
import json
import platform
import subprocess
from pathlib import Path
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np
from fastapi.testclient import TestClient

from backend.api.main import app
from backend.tests.score_fixture import APPLICANT, fixture_lifespan

REQUESTS = 500


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", action="store_true", help="Time the legacy recourse endpoint.")
    parser.add_argument("--out", help="write the result as JSON here, e.g. benchmarks/latency.json")
    args = parser.parse_args()
    endpoint = "/api/recourse" if args.baseline else "/score"
    payload = {"applicant": APPLICANT} if args.baseline else APPLICANT
    actions_key = "paths" if args.baseline else "recourse_actions"

    timings = []
    with patch.object(app.router, "lifespan_context", fixture_lifespan), TestClient(app) as client:
        for index in range(REQUESTS + 1):
            start = perf_counter_ns()
            response = client.post(endpoint, json=payload)
            elapsed_ms = (perf_counter_ns() - start) / 1_000_000
            response.raise_for_status()
            if not response.json()[actions_key]:
                raise RuntimeError("Fixture did not exercise recourse ranking")
            if index:
                timings.append(elapsed_ms)

    p50, p95 = np.percentile(timings, [50, 95])
    print(f"POST {endpoint} ({len(timings)} requests): p50={p50:.3f} ms, p95={p95:.3f} ms")
    if args.out:
        result = {"endpoint": endpoint, "requests": len(timings), "p50_ms": round(float(p50), 3),
                  "p95_ms": round(float(p95), 3), "git_rev": _run(["git", "rev-parse", "--short", "HEAD"]),
                  "cpu": _run(["sysctl", "-n", "machdep.cpu.brand_string"]) or platform.processor(),
                  "memory_gb": _memory_gb(),
                  "platform": platform.platform(), "python": platform.python_version(),
                  "client": "FastAPI TestClient, in process, sequential, 1 warm-up request excluded"}
        Path(args.out).write_text(json.dumps(result, indent=2) + "\n")


def _memory_gb():
    out = _run(["sysctl", "-n", "hw.memsize"])  # macOS; elsewhere left blank
    return round(int(out) / 2**30) if out.isdigit() else None


def _run(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


if __name__ == "__main__":
    main()
