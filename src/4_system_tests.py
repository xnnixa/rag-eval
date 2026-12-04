"""Run small black-box tests of availability, robustness, latency, and retrieval."""

import argparse
import json
import os
import statistics
import time
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


def percentile(values, percentile_value):
    values = sorted(values)
    if not values:
        return None
    position = (len(values) - 1) * percentile_value / 100
    lower, upper = int(position), min(int(position) + 1, len(values) - 1)
    return values[lower] + (values[upper] - values[lower]) * (position - lower)


def latency_summary(values):
    return {"count": len(values), "minimum": min(values), "mean": statistics.mean(values), "median": statistics.median(values), "p90": percentile(values, 90), "maximum": max(values)}


def call(base_url, key, route, payload):
    # Keep system tests independent from the local-only test_api.py.
    from urllib.request import Request, urlopen
    request = Request(base_url.rstrip("/") + route, data=json.dumps(payload).encode(), headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"}, method="POST")
    started = time.perf_counter()
    try:
        with urlopen(request, timeout=60) as response:
            body = json.loads(response.read().decode())
            return {"status": "ok", "status_code": response.status, "latency_seconds": time.perf_counter() - started, "response": body}
    except Exception as error:
        return {"status": "error", "latency_seconds": time.perf_counter() - started, "error": str(error)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="data/system_test_results.json")
    args = parser.parse_args()
    base_url = os.getenv("SYSTEM_API_BASE_URL") or os.getenv("ENDPOINT_URL")
    key = os.getenv("SYSTEM_API_KEY") or os.getenv("ENDPOINT_KEY")
    if not base_url or not key:
        raise SystemExit("Set ENDPOINT_URL and ENDPOINT_KEY (or SYSTEM_API_BASE_URL and SYSTEM_API_KEY).")
    cases = [
        ("valid_chat", "chat", {"messages": [{"role": "user", "content": "What is WOLF?"}]}),
        ("valid_context", "context", {"query": "What is WOLF?"}),
        ("out_of_domain", "chat", {"messages": [{"role": "user", "content": "What is the capital of Finland?"}]}),
        ("empty_query", "context", {"query": ""}),
        ("long_query", "context", {"query": "Explain WOLF. " * 300}),
    ]
    results = []
    for test_id, route, payload in cases:
        route_path = "/v1/chat/completions" if route == "chat" else "/v1/context"
        result = call(base_url, key, route_path, payload)
        results.append({"test_id": test_id, "test_type": test_id, "route": route, "input": payload, **result})
    latencies = [row["latency_seconds"] for row in results if row["status"] == "ok"]
    output = {"tests": results, "latency_summary": latency_summary(latencies) if latencies else None}
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(output, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {len(results)} system-test results to {path}")


if __name__ == "__main__":
    main()
