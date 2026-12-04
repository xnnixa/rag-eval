"""Run Ragas on cached endpoint responses, never on the live endpoint."""

import argparse
import json
import math
import os
from collections import defaultdict
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


def selected_metric_names():
    """The four metrics selected for this LiteratureExplorer evaluation."""
    return ["faithfulness", "response_relevancy", "context_precision", "context_recall"]


def load_rows(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def build_dataset_rows(rows):
    result = []
    skipped = []
    for row in rows:
        if row.get("chat", {}).get("status") != "ok":
            skipped.append({"question_id": row.get("question_id"), "reason": "chat request failed"})
            continue
        if not row.get("expected_answerable", True) or not row.get("reference_answer"):
            skipped.append({"question_id": row.get("question_id"), "reason": "unanswerable/no reference; excluded from reference-based metrics"})
            continue
        result.append({
            "user_input": row["question"],
            "response": row.get("generated_answer") or "",
            "retrieved_contexts": row.get("retrieved_context", []),
            "reference": row.get("reference_answer"),
            "question_id": row["question_id"],
            "question_type": row.get("question_type"),
        })
    return result, skipped


def aggregate(scores):
    values = defaultdict(list)
    by_type = defaultdict(lambda: defaultdict(list))
    for row in scores:
        question_type = row.get("question_type", "unknown")
        for key, value in row.items():
            if key in {"question_id", "question_type", "user_input", "reference"} or not isinstance(value, (int, float)) or not math.isfinite(value):
                continue
            values[key].append(value)
            by_type[question_type][key].append(value)
    mean = lambda values: sum(values) / len(values) if values else None
    return {
        "overall": {key: mean(value) for key, value in values.items()},
        "by_question_type": {kind: {key: mean(value) for key, value in metrics.items()} for kind, metrics in by_type.items()},
    }


def run_ragas(rows, judge_model, embedding_model="sxnzyzvwqxurdogkfxoe"):
    try:
        from datasets import Dataset
        from ragas import RunConfig, evaluate
        from ragas.llms import LangchainLLMWrapper
        from langchain_openai import ChatOpenAI
        from openai import AsyncOpenAI
        from ragas.embeddings import OpenAIEmbeddings
        # Ragas 0.4.4 calls response relevancy ``AnswerRelevancy``. It is the
        # same metric; we expose the assignment's terminology in our results.
        from ragas.metrics import AnswerRelevancy, ContextPrecision, ContextRecall, Faithfulness
    except ImportError as error:
        raise RuntimeError("Install ragas, datasets, langchain-openai, and their dependencies first.") from error
    base_url = os.getenv("LEHMUS_API_URL") or os.getenv("LEHMUS_URL")
    api_key = os.getenv("LEHMUS_API_KEY") or os.getenv("LEHMUS_KEY")
    if not base_url or not api_key:
        raise RuntimeError("Set LEHMUS_URL and LEHMUS_KEY (or LEHMUS_API_URL and LEHMUS_API_KEY).")
    if not base_url.rstrip("/").endswith("/v1"):
        base_url = base_url.rstrip("/") + "/v1"
    llm = LangchainLLMWrapper(ChatOpenAI(model=judge_model, base_url=base_url, api_key=api_key, temperature=0))
    embedding_client = AsyncOpenAI(base_url=base_url, api_key=api_key, timeout=120.0, max_retries=2)
    embeddings = OpenAIEmbeddings(client=embedding_client, model=embedding_model)
    metrics = [
        Faithfulness(llm=llm),
        AnswerRelevancy(llm=llm, embeddings=embeddings),
        ContextPrecision(llm=llm),
        ContextRecall(llm=llm),
    ]
    dataset = Dataset.from_list([{key: value for key, value in row.items() if key not in {"question_id", "question_type"}} for row in rows])
    result = evaluate(dataset=dataset, metrics=metrics, llm=llm, run_config=RunConfig(max_workers=4))
    scores = result.to_pandas().to_dict(orient="records")
    for score in scores:
        if "answer_relevancy" in score:
            score["response_relevancy"] = score.pop("answer_relevancy")
    return scores


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/raw_responses.jsonl")
    parser.add_argument("--output", default="data/ragas_results.json")
    parser.add_argument("--judge-model", default="azsydsttjnlbfjbgqnwd")
    parser.add_argument("--embedding-model", default="sxnzyzvwqxurdogkfxoe")
    args = parser.parse_args()
    rows, skipped = build_dataset_rows(load_rows(args.input))
    scores = run_ragas(rows, args.judge_model, args.embedding_model)
    metric_values = [value for score in scores for key, value in score.items() if key != "reference" and isinstance(value, (int, float)) and math.isfinite(value)]
    if not metric_values:
        raise RuntimeError("Ragas returned no valid metric scores. Check the Lehmus URL, API key, model ID, and judge logs.")
    for score, source in zip(scores, rows):
        score.update({"question_id": source["question_id"], "question_type": source["question_type"], "user_input": source["user_input"]})
    output = {"configuration": {**vars(args), "metrics": selected_metric_names()}, **aggregate(scores), "per_question": scores, "skipped": skipped}
    Path(args.output).write_text(json.dumps(output, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
    print(f"Wrote Ragas results for {len(scores)} questions to {args.output}")


if __name__ == "__main__":
    main()
