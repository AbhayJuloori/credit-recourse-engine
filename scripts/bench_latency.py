"""Measure sequential, in-process FastAPI request latency on a fixture model."""

import argparse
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


if __name__ == "__main__":
    main()
