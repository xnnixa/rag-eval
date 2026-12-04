# RAG evaluation workflow

Run all commands from the repository root—the directory containing `requirements.txt`, `src/`, and `data/`. The exact path depends on where you downloaded or cloned the project.

The workflow is:

```text
Google Sheet/PDFs -> 1_generate_testset.py -> review -> data/testset.json
data/testset.json -> 2_query_endpoint.py -> data/raw_responses.jsonl
data/raw_responses.jsonl -> 3_run_ragas.py -> data/ragas_results.json
```

The system tests in `4_system_tests.py` run independently against the API.

## 1. Create an environment and install dependencies

Create a virtual environment in the project directory.

On Linux/macOS, use `python3` because some systems do not provide a `python` command:

```bash
python3 -m venv .venv
```

Activate it on macOS/Linux:

```bash
source .venv/bin/activate
```

Activate it in Windows PowerShell:

```powershell
py -3 -m venv .venv
.venv\Scripts\Activate.ps1
```

Then install dependencies and run the tests. After activation, the virtual environment provides the `python` command on all supported platforms:

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

## 2. Configure credentials

Create `.env` in the repository root. Never commit it.

```text
ENDPOINT_URL=your_literatureexplorer_url
ENDPOINT_KEY=your_literatureexplorer_key
LEHMUS_URL=your_lehmus_url
LEHMUS_KEY=your_lehmus_key
LEHMUS_MAX_TOKENS=4096
SHEET_URL=your_docs_url
```

The assignment variable names are also accepted: `SYSTEM_API_BASE_URL`, `SYSTEM_API_KEY`, `LEHMUS_API_URL`, and `LEHMUS_API_KEY`.
The generator loads `SHEET_URL` from this `.env` file by default. You can pass
`--sheet-url` to override it for a single run.
`LEHMUS_MAX_TOKENS` controls the maximum structured-response length for the
Lehmus judge; 4096 is the default and can be increased if responses are
truncated.

## 3. Generate Ragas candidate questions

The generator reads article links from column C of the Google Sheet, starting at row 3. PDFs are downloaded into a temporary directory and deleted after generation.

Start with a small, exploratory sample. This is the recommended starting point for
evaluating the RAG system; you do not need to generate questions from every PDF.
The script automatically samples across categories, so you do not need to select
categories manually. The selection is reproducible with `--seed`.

```bash
python src/1_generate_testset.py \
  --max-articles 5 \
  --testset-size 10 \
  --output data/ragas_candidates.json
```

After the trial, use a larger but still manageable sample for the report. Use
roughly 30--50 articles and generate about 60--100 candidates for manual review.
The script distributes the selected articles across the categories rather than
taking the first N sheet entries. If `--max-articles` is at least the number of
available articles, all articles are processed. This may take up to 30-60 minutes.

```bash
python src/1_generate_testset.py \
  --max-articles 30 \
  --testset-size 100 \
  --output data/ragas_candidates.json
```

Useful options:

```text
--max-articles N       Process at most N articles, balanced across categories
--seed N               Reproduce the category-balanced sample (default: 42)
--max-workers N        Concurrent Lehmus requests (default: 2)
--chunk-chars N        Maximum characters per Ragas chunk (default: 24000)
--category NAME        Optional category restriction; repeatable
--testset-size N       Number of generated candidates
--keep-pdfs            Keep PDFs in data/source_pdfs instead of deleting them
    --judge-model MODEL    Select the Lehmus generation model (default: GPT OSS judge ID azsydsttjnlbfjbgqnwd)
```

Direct PDF links and common article landing pages are supported. For landing pages,
the downloader checks citation PDF metadata and PDF/download links before skipping
the article. Paywalled, blocked, or genuinely unavailable articles are reported in
`data/download_failures.json`.

PDF pages are combined into bounded chunks before Ragas processing. This avoids
one LLM request per page while retaining the source PDF and page range in the
document metadata. The default is 24,000 characters per chunk and two concurrent
Lehmus requests. Embeddings use Ragas' async-compatible OpenAI provider, while
the Lehmus judge remains a separate client for structured LLM generation.

## 4. Review the candidates

Ragas produces candidates, not a final test set. Remove duplicates, unclear questions, incorrect reference answers, trivial questions, and questions concentrated in only one category. Add difficult, multi-hop, unanswerable, out-of-domain, and robustness questions where needed.

Save the reviewed final set as `data/testset.json`. Each record should contain at least:

```json
{
  "id": "q001",
  "question": "What is ...?",
  "question_type": "factoid",
  "source_document": "paper.pdf",
  "reference_answer": "Expected answer...",
  "expected_answerable": true,
  "tags": ["retrieval"]
}
```

Use `factoid`, `comparison`, `multi_hop`, `unanswerable`, or `out_of_domain` for
`question_type`. For unanswerable or out-of-domain questions, use
`expected_answerable: false` and `reference_answer: null`. Generated Ragas
questions are classified into these types, and their source PDF is attributed
from the supporting reference context when available. Entries without source
 document or reference answer may be removed by hand.

Validate the reviewed file:

```bash
python src/1_generate_testset.py \
  --input data/ragas_candidates.json \
  --output data/testset.json
```

## 5. Query the endpoint

The collector calls both `/v1/chat/completions` and `/v1/context` and saves complete responses, extracted fields, errors, retries, timestamps, and latencies.

For a new final test set, collect everything from scratch:

```bash
python src/2_query_endpoint.py \
  --input data/testset.json \
  --output data/raw_responses.jsonl \
  --overwrite
```

The collector is resumable. If it stops, rerun without `--overwrite`; existing question IDs are skipped and missing questions are appended:

```bash
python src/2_query_endpoint.py
```

Use `--overwrite` whenever you change an existing question while retaining its ID, otherwise the old response is reused.

## 6. Run the selected Ragas metrics

The evaluator uses the assignment's larger GPT OSS judge (ID `azsydsttjnlbfjbgqnwd`) and the Lehmus embedding model (ID `sxnzyzvwqxurdogkfxoe`). The assignment labels the larger judge GPT OSS 120B; use the model ID as the authoritative value if the provider displays a different parameter count.

The evaluator uses:

1. Faithfulness
2. Response relevancy
3. Context precision
4. Context recall

Ragas 0.4.x calls response relevancy `AnswerRelevancy` internally; the output is renamed to `response_relevancy`.

Run it against cached responses:

```bash
python src/3_run_ragas.py \
  --input data/raw_responses.jsonl \
  --output data/ragas_results.json \
  --judge-model azsydsttjnlbfjbgqnwd \
  --embedding-model sxnzyzvwqxurdogkfxoe
```

This script does not call LiteratureExplorer and can be rerun safely. Unanswerable questions are excluded from reference-based scoring and should be analyzed separately for abstention behavior.

## 7. Run system tests

```bash
python src/4_system_tests.py \
  --output data/system_test_results.json
```

These tests cover valid requests, empty input, long input, out-of-domain behavior, errors, and latency.

## 8. Analyze the results

Use these files for the report:

```text
data/testset.json
data/raw_responses.jsonl
data/ragas_results.json
data/system_test_results.json
```

Analyze overall scores and scores by question type. Inspect concrete examples of hallucinations, unsupported answers, irrelevant retrieval, difficult questions, out-of-domain behavior, failures, and slow requests. Explain the metric choices, test-set construction, limitations, findings, verdict, and prioritized recommendations.

## Complete workflow

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v

python src/1_generate_testset.py \
  --max-articles 30 \
  --testset-size 60 \
  --output data/ragas_candidates.json

# Review candidates and save the final set as data/testset.json

python src/2_query_endpoint.py --overwrite
python src/3_run_ragas.py
python src/4_system_tests.py
```
