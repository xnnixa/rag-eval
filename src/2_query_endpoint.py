"""Query the RAG endpoint once and cache complete responses in JSONL."""

import argparse
import json
import os
import time
import urllib.error
from pathlib import Path
from urllib.request import Request, urlopen

from dotenv import load_dotenv

load_dotenv()


def extract_answer(response):
    choices = response.get("choices", []) if isinstance(response, dict) else []
    if choices:
        message = choices[0].get("message", {})
        return message.get("content") or choices[0].get("text")
    return response.get("answer") if isinstance(response, dict) else None


def extract_context_items(response):
    if not isinstance(response, dict):
        return []
    for key in ("contexts", "context", "documents", "chunks", "results"):
        value = response.get(key)
        if value is not None:
            return value if isinstance(value, list) else [value]
    return []


def extract_contexts(response):
    items = extract_context_items(response)
    result = []
    for item in items:
        if isinstance(item, str):
            result.append(item)
        elif isinstance(item, dict):
            text = item.get("text") or item.get("content") or item.get("chunk")
            if text:
                result.append(text)
    return result


def request_json(base_url, api_key, path, payload, timeout=60, retries=1):
    request = Request(
        base_url.rstrip("/") + path,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        method="POST",
    )
    for attempt in range(retries + 1):
        try:
            with urlopen(request, timeout=timeout) as response:
                return getattr(response, "status", 200), json.loads(response.read().decode("utf-8")), attempt
        except urllib.error.HTTPError as error:
            body = error.read().decode("utf-8", errors="replace")
            if error.code in (429, 502) and attempt < retries:
                time.sleep(3)
                continue
            raise RuntimeError(f"HTTP {error.code}: {body}") from error


def append_jsonl(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        handle.flush()


def existing_question_ids(path):
    if not path.exists():
        return set()
    ids = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            ids.add(json.loads(line)["question_id"])
    return ids


def query_one(record, base_url, api_key):
    result = {"question_id": record["id"], "question": record["question"], **record}
    for name, path, payload in (
        ("chat", "/v1/chat/completions", {"messages": [{"role": "user", "content": record["question"]}]}),
        ("context", "/v1/context", {"query": record["question"]}),
    ):
        started = time.perf_counter()
        try:
            status, response, retries = request_json(base_url, api_key, path, payload)
            result[name] = {"status": "ok", "status_code": status, "latency_seconds": time.perf_counter() - started, "retries": retries, "response": response}
        except Exception as error:  # preserve failed cases for analysis
            result[name] = {"status": "error", "latency_seconds": time.perf_counter() - started, "error": str(error)}
    chat_response = result["chat"].get("response", {})
    context_response = result["context"].get("response", {})
    result["generated_answer"] = extract_answer(chat_response)
    result["retrieved_context"] = extract_contexts(context_response) or extract_contexts(chat_response)
    result["retrieved_items"] = extract_context_items(context_response) or extract_context_items(chat_response)
    result["timestamp_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/testset.json")
    parser.add_argument("--output", default="data/raw_responses.jsonl")
    parser.add_argument("--max-questions", type=int)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    base_url = os.getenv("SYSTEM_API_BASE_URL") or os.getenv("ENDPOINT_URL")
    api_key = os.getenv("SYSTEM_API_KEY") or os.getenv("ENDPOINT_KEY")
    if not base_url or not api_key:
        raise SystemExit("Set ENDPOINT_URL and ENDPOINT_KEY (or SYSTEM_API_BASE_URL and SYSTEM_API_KEY).")
    records = json.loads(Path(args.input).read_text(encoding="utf-8"))
    output = Path(args.output)
    done = set() if args.overwrite else existing_question_ids(output)
    pending = [record for record in records if record["id"] not in done]
    if args.max_questions:
        pending = pending[:args.max_questions]
    if args.overwrite and output.exists():
        output.unlink()
    for record in pending:
        append_jsonl(output, query_one(record, base_url, api_key))
        print(f"Saved {record['id']}")
    print(f"Completed {len(pending)} questions; output: {output}")


if __name__ == "__main__":
    main()
