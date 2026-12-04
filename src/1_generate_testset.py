"""Validate a test set or generate Ragas question candidates from the course sheet."""

import argparse
import csv
import html
import io
import json
import os
import random
import re
import tempfile
import urllib.error
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urljoin, urlparse
from urllib.request import Request, urlopen

from dotenv import load_dotenv

load_dotenv()

QUESTION_TYPES = {"factoid", "comparison", "multi_hop", "unanswerable", "out_of_domain"}
DEFAULT_SHEET_URL = os.getenv("SHEET_URL")

# Used only when no --input and no SHEET_URL/--sheet-url are supplied.
SEED_RECORDS = [
    {"id": "q001", "question": "What is WOLF?", "question_type": "factoid", "source_document": "175 - WOLF.pdf", "reference_answer": "WOLF is a multi-agent social deduction benchmark for evaluating deception production and detection in large language models.", "expected_answerable": True, "tags": ["factoid"]},
    {"id": "q002", "question": "What game is WOLF based on?", "question_type": "factoid", "source_document": "175 - WOLF.pdf", "reference_answer": "WOLF is based on the social deduction game Werewolf.", "expected_answerable": True, "tags": ["factoid"]},
    {"id": "q003", "question": "How many participants are in each WOLF game and what are their roles?", "question_type": "factoid", "source_document": "175 - WOLF.pdf", "reference_answer": "Each game has eight participants: four Villagers, two Werewolves, one Seer, and one Doctor.", "expected_answerable": True, "tags": ["factoid"]},
]


def sheet_export_url(url):
    """Convert an edit URL into a public CSV export URL."""
    if "/export?" in url:
        return url
    match = re.search(r"/spreadsheets/d/([^/]+)", url)
    if not match:
        raise ValueError("Not a Google Sheets URL")
    gid_match = re.search(r"[?#&]gid=(\d+)", url)
    gid = gid_match.group(1) if gid_match else "0"
    return f"https://docs.google.com/spreadsheets/d/{match.group(1)}/export?format=csv&gid={gid}"


def parse_sheet_csv(text, start_row=3):
    """Read article records from spreadsheet row numbers, using zero-based CSV rows."""
    rows = list(csv.reader(io.StringIO(text)))
    articles = []
    for row_number, row in enumerate(rows, start=1):
        if row_number < start_row or len(row) < 3:
            continue
        title, url = row[1].strip(), row[2].strip()
        category = row[3].strip() if len(row) > 3 else "Uncategorized"
        if title and url and url.lower().startswith(("http://", "https://")):
            articles.append({"number": row[0].strip(), "title": title, "url": url, "category": category or "Uncategorized"})
    return articles


def select_articles(articles, max_articles=None, seed=42):
    """Select a reproducible, approximately category-balanced article sample."""
    if max_articles is None or max_articles >= len(articles):
        return list(articles)
    if max_articles < 1:
        raise ValueError("max_articles must be at least 1")

    by_category = {}
    for article in articles:
        by_category.setdefault(article.get("category") or "Uncategorized", []).append(article)

    rng = random.Random(seed)
    categories = sorted(by_category)
    for category in categories:
        rng.shuffle(by_category[category])
    rng.shuffle(categories)

    selected = []
    # Round-robin sampling gives each category a chance before any category
    # contributes a second or third article.
    while len(selected) < max_articles:
        added_this_round = False
        for category in categories:
            if by_category[category]:
                selected.append(by_category[category].pop())
                added_this_round = True
                if len(selected) == max_articles:
                    break
        if not added_this_round:
            break
    return selected


def normalize_article_url(url):
    """Resolve common article landing-page URLs to direct PDF URLs where possible."""
    parsed = urlparse(url)
    if parsed.netloc.lower() in {"arxiv.org", "www.arxiv.org"} and "/abs/" in parsed.path:
        identifier = parsed.path.split("/abs/", 1)[1].rstrip("/")
        return f"https://arxiv.org/pdf/{identifier}.pdf"
    return url


def fetch_sheet(url):
    request = Request(sheet_export_url(url), headers={"User-Agent": "rag-eval-coursework/1.0"})
    with urlopen(request, timeout=60) as response:
        return response.read().decode("utf-8-sig")


class PDFLinkParser(HTMLParser):
    """Find common scholarly PDF links and citation_pdf_url metadata."""

    def __init__(self):
        super().__init__()
        self.links = []

    def handle_starttag(self, tag, attrs):
        attributes = {key.lower(): html.unescape(value or "") for key, value in attrs}
        href = attributes.get("href")
        if tag.lower() == "meta" and attributes.get("name", "").lower() == "citation_pdf_url":
            if attributes.get("content"):
                self.links.append(attributes["content"])
        elif tag.lower() in {"a", "link"} and href:
            lowered = href.lower()
            if ".pdf" in lowered or "/pdf" in lowered or "download" in lowered:
                self.links.append(href)


def extract_pdf_links(page, base_url):
    """Return unique PDF-like links discovered in an article landing page."""
    parser = PDFLinkParser()
    parser.feed(page.decode("utf-8", errors="replace"))
    links = []
    for link in parser.links:
        absolute = urljoin(base_url, link)
        if absolute not in links:
            links.append(absolute)
    return links


def safe_filename(article):
    name = re.sub(r"[^A-Za-z0-9._-]+", "_", article["title"]).strip("._")
    return f"{article['number'] or 'article'}_{name[:100]}.pdf"


def download_pdf(article, directory):
    directory.mkdir(parents=True, exist_ok=True)
    destination = directory / safe_filename(article)
    if destination.exists() and destination.stat().st_size > 1000:
        return destination
    landing_url = normalize_article_url(article["url"])
    candidates = [landing_url]
    attempted = set()
    last_error = None
    headers = {
        "User-Agent": "Mozilla/5.0 (compatible; rag-eval-coursework/1.0)",
        "Accept": "application/pdf,text/html;q=0.9,*/*;q=0.8",
    }

    while candidates:
        candidate = candidates.pop(0)
        if candidate in attempted:
            continue
        attempted.add(candidate)
        request = Request(candidate, headers=headers)
        try:
            with urlopen(request, timeout=90) as response:
                content = response.read()
                final_url = response.geturl()
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError) as error:
            last_error = error
            continue

        if content.startswith(b"%PDF"):
            destination.write_bytes(content)
            return destination

        # A successful landing-page response may expose the PDF through
        # citation_pdf_url, a /pdf/ link, or a download link.
        for pdf_link in extract_pdf_links(content, final_url):
            if pdf_link not in attempted and pdf_link not in candidates:
                candidates.append(pdf_link)

    if last_error is not None:
        raise RuntimeError(f"download failed: {last_error}") from last_error
    raise RuntimeError("No PDF found at the article URL or its landing-page links")


def group_page_texts(page_texts, max_chars=24000):
    """Group consecutive PDF pages into bounded chunks for Ragas transforms."""
    if max_chars < 1:
        raise ValueError("max_chars must be at least 1")
    chunks = []
    current = []
    current_chars = 0
    page_start = None
    page_end = None

    def flush():
        nonlocal current, current_chars, page_start, page_end
        if current:
            chunks.append(("\n\n".join(current), page_start, page_end))
        current = []
        current_chars = 0
        page_start = None
        page_end = None

    for page_number, text in page_texts:
        remaining = text
        while remaining:
            available = max_chars - current_chars
            if current and available <= 0:
                flush()
                available = max_chars
            part = remaining[:available]
            remaining = remaining[available:]
            if page_start is None:
                page_start = page_number
            page_end = page_number
            current.append(part)
            current_chars += len(part) + (2 if len(current) > 1 else 0)
            if current_chars >= max_chars:
                flush()
    flush()
    return chunks


def load_pdf_documents(pdf_paths, max_chars=24000):
    try:
        import pymupdf as fitz
    except ModuleNotFoundError as error:
        raise RuntimeError(
            "PyMuPDF is required to read article PDFs. Install it with "
            "'python -m pip install -r requirements.txt' after activating your virtual environment."
        ) from error
    from langchain_core.documents import Document

    documents = []
    for path in pdf_paths:
        pdf = fitz.open(path)
        page_texts = [
            (page_number, page.get_text().strip())
            for page_number, page in enumerate(pdf, start=1)
        ]
        page_texts = [(page_number, text) for page_number, text in page_texts if text]
        for text, page_start, page_end in group_page_texts(page_texts, max_chars):
            documents.append(Document(
                page_content=text,
                metadata={"source": path.name, "page_start": page_start, "page_end": page_end},
            ))
    return documents


def document_transforms(llm, embeddings):
    """Ragas transforms for bounded PDF text chunks."""
    from ragas.testset.graph import NodeType
    from ragas.testset.transforms import (
        CustomNodeFilter,
        EmbeddingExtractor,
        OverlapScoreBuilder,
        Parallel,
        SummaryExtractor,
    )
    from ragas.testset.transforms.extractors.llm_based import NERExtractor, ThemesExtractor
    from ragas.testset.transforms.relationship_builders import CosineSimilarityBuilder

    is_document = lambda node: node.type == NodeType.DOCUMENT
    return [
        SummaryExtractor(llm=llm, filter_nodes=is_document),
        CustomNodeFilter(llm=llm, filter_nodes=is_document),
        Parallel(
            EmbeddingExtractor(
                embedding_model=embeddings,
                property_name="summary_embedding",
                embed_property_name="summary",
                filter_nodes=is_document,
            ),
            ThemesExtractor(llm=llm, filter_nodes=is_document),
            NERExtractor(llm=llm, filter_nodes=is_document),
        ),
        Parallel(
            CosineSimilarityBuilder(
                property_name="summary_embedding",
                new_property_name="summary_similarity",
                threshold=0.7,
                filter_nodes=is_document,
            ),
            OverlapScoreBuilder(threshold=0.01, filter_nodes=is_document),
        ),
    ]


def generate_candidates(pdf_paths, size, judge_model, max_workers=2, chunk_chars=24000):
    from openai import AsyncOpenAI, OpenAI
    from ragas.embeddings import OpenAIEmbeddings
    from ragas.llms import llm_factory
    from ragas.run_config import RunConfig
    from ragas.testset.persona import Persona
    from ragas.testset import TestsetGenerator

    base_url = os.getenv("LEHMUS_API_URL") or os.getenv("LEHMUS_URL")
    api_key = os.getenv("LEHMUS_API_KEY") or os.getenv("LEHMUS_KEY")
    embedding_model = os.getenv("LEHMUS_EMBEDDING_MODEL", "sxnzyzvwqxurdogkfxoe")
    try:
        llm_max_tokens = int(os.getenv("LEHMUS_MAX_TOKENS", "4096"))
    except ValueError as error:
        raise RuntimeError("LEHMUS_MAX_TOKENS must be an integer") from error
    if llm_max_tokens < 1:
        raise RuntimeError("LEHMUS_MAX_TOKENS must be at least 1")
    if not base_url or not api_key:
        raise RuntimeError("Set LEHMUS_URL and LEHMUS_KEY (or their API aliases).")
    if not base_url.rstrip("/").endswith("/v1"):
        base_url = base_url.rstrip("/") + "/v1"
    client = OpenAI(base_url=base_url, api_key=api_key, timeout=600.0, max_retries=2)
    embedding_client = AsyncOpenAI(
        base_url=base_url,
        api_key=api_key,
        timeout=120.0,
        max_retries=2,
    )
    llm = llm_factory(judge_model, client=client, max_tokens=llm_max_tokens)
    embeddings = OpenAIEmbeddings(client=embedding_client, model=embedding_model)
    personas = [
        Persona(name="AI Engineer", role_description="An engineer who builds and evaluates AI systems."),
        Persona(name="AI Researcher", role_description="A researcher who studies methods and results in AI papers."),
        Persona(name="ML Student", role_description="A student learning concepts and techniques from AI literature."),
    ]
    generator = TestsetGenerator(llm=llm, embedding_model=embeddings, persona_list=personas)
    documents = load_pdf_documents(pdf_paths, max_chars=chunk_chars)
    testset = generator.generate_with_langchain_docs(
        documents=documents,
        testset_size=size,
        transforms=document_transforms(llm, embeddings),
        run_config=RunConfig(max_workers=max_workers),
        raise_exceptions=True,
    )
    records = testset.to_pandas().to_dict(orient="records")
    for row in records:
        row["source_document"] = source_document_for_row(row, documents)
    return records


def question_type_for(question, reference, synthesizer=None):
    """Assign a useful question type from its wording and answerability."""
    if not isinstance(reference, str) or not reference.strip():
        return "unanswerable"
    synthesizer_name = str(synthesizer or "").lower()
    if "multi" in synthesizer_name:
        return "multi_hop"
    if "comparison" in synthesizer_name:
        return "comparison"
    text = str(question).lower()
    if any(marker in text for marker in ("outside the", "not covered", "not mentioned", "beyond the document", "unrelated to")):
        return "out_of_domain"
    if any(marker in text for marker in ("compare", "comparison", "difference", " similarit", "versus", " vs ", "whereas", "both")):
        return "comparison"
    if any(marker in text for marker in (" and how", " and why", " in what way", "what led to", "how did", "relationship between", "sequence of")):
        return "multi_hop"
    return "factoid"


def source_document_for_row(row, documents):
    """Attribute a generated question to the PDF whose text supports it."""
    contexts = row.get("reference_contexts") or row.get("contexts") or []
    if isinstance(contexts, str):
        contexts = [contexts]
    normalized_contexts = [
        " ".join(str(context.get("page_content") or context.get("text") or context.get("content") or "").lower().split())
        if isinstance(context, dict) else " ".join(str(context).lower().split())
        for context in contexts if context
    ]
    normalized_contexts = [context for context in normalized_contexts if context]
    if not normalized_contexts:
        return None
    matching_sources = []
    for document in documents:
        content = " ".join(document.page_content.lower().split())
        source = document.metadata.get("source")
        if not source:
            continue
        if any(context in content for context in normalized_contexts):
            matching_sources.append(source)
    return matching_sources[0] if matching_sources else None


def normalize_generated(records):
    """Map Ragas output to the schema consumed by 2_query_endpoint.py."""
    normalized = []
    for index, row in enumerate(records, start=1):
        question = row.get("user_input") or row.get("question")
        if not question:
            continue
        reference = row.get("reference")
        question_type = question_type_for(question, reference, row.get("synthesizer_name"))
        answerable = question_type not in {"unanswerable", "out_of_domain"}
        normalized.append({
            "id": f"q{index:03d}",
            "question": str(question),
            "question_type": question_type,
            "source_document": row.get("source_document"),
            "reference_answer": reference if answerable and isinstance(reference, str) else None,
            "expected_answerable": answerable,
            "tags": [question_type],
        })
    return normalized


def load_records(path=None):
    if path is None:
        return list(SEED_RECORDS)
    source = Path(path)
    with source.open(encoding="utf-8") as handle:
        data = json.load(handle)
    return data["questions"] if isinstance(data, dict) else data


def validate_records(records):
    seen = set()
    for record in records:
        # Drop the retired field so legacy inputs also produce the current schema.
        record.pop("difficulty", None)
        missing = {"id", "question", "question_type", "expected_answerable"} - record.keys()
        if missing:
            raise ValueError(f"Missing fields for record: {sorted(missing)}")
        if record["id"] in seen:
            raise ValueError(f"Duplicate question id: {record['id']}")
        seen.add(record["id"])
        if not str(record["question"]).strip():
            raise ValueError(f"Empty question: {record['id']}")
        if record["question_type"] not in QUESTION_TYPES:
            raise ValueError(f"Unknown question type: {record['question_type']}")
        if record["expected_answerable"] and not str(record.get("reference_answer") or "").strip():
            raise ValueError(f"Answerable question has no reference answer: {record['id']}")
    return records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", help="Existing JSON question file to validate")
    parser.add_argument("--output", default="data/testset.json")
    parser.add_argument(
        "--sheet-url",
        default=DEFAULT_SHEET_URL,
        help="Google Sheets edit or CSV-export URL (defaults to SHEET_URL from .env)",
    )
    parser.add_argument("--documents-dir", default="data/source_pdfs")
    parser.add_argument("--keep-pdfs", action="store_true", help="Keep downloaded PDFs instead of using a temporary directory")
    parser.add_argument("--testset-size", type=int, default=150, help="Ragas candidate count")
    parser.add_argument("--max-articles", type=int, help="Limit articles while sampling across categories")
    parser.add_argument("--seed", type=int, default=42, help="Seed for reproducible category-balanced sampling")
    parser.add_argument("--max-workers", type=int, default=2, help="Concurrent Lehmus requests (default: 2)")
    parser.add_argument("--chunk-chars", type=int, default=24000, help="Maximum characters per Ragas document chunk")
    parser.add_argument("--category", action="append", help="Only download one or more categories")
    # Use the larger Lehmus judge for the final evaluation, as recommended by
    # the assignment. The model ID is authoritative even if the provider's
    # display name differs (the assignment calls it GPT OSS 120B).
    parser.add_argument("--judge-model", default="azsydsttjnlbfjbgqnwd")
    args = parser.parse_args()

    if args.max_workers < 1:
        parser.error("--max-workers must be at least 1")
    if args.chunk_chars < 1:
        parser.error("--chunk-chars must be at least 1")

    if not args.input and args.sheet_url:
        articles = parse_sheet_csv(fetch_sheet(args.sheet_url))
        if args.category:
            articles = [a for a in articles if a["category"] in set(args.category)]
        articles = select_articles(articles, args.max_articles, args.seed)
        failures = []
        temporary_directory = tempfile.TemporaryDirectory(prefix="rag-eval-pdfs-") if not args.keep_pdfs else None
        pdf_directory = Path(args.documents_dir) if args.keep_pdfs else Path(temporary_directory.name)
        try:
            pdf_paths = []
            for article in articles:
                try:
                    pdf_paths.append(download_pdf(article, pdf_directory))
                except RuntimeError as error:
                    failures.append({"title": article["title"], "url": article["url"], "category": article["category"], "error": str(error)})
            if not pdf_paths:
                raise SystemExit("No PDFs downloaded. Check the sheet links or network access.")
            records = normalize_generated(generate_candidates(
                pdf_paths,
                args.testset_size,
                args.judge_model,
                max_workers=args.max_workers,
                chunk_chars=args.chunk_chars,
            ))
        finally:
            if temporary_directory is not None:
                temporary_directory.cleanup()
        print(f"Downloaded {len(pdf_paths)}/{len(articles)} articles; skipped {len(failures)} non-PDF/unavailable links.")
        if failures:
            failure_path = Path(args.output).with_name("download_failures.json")
            failure_path.write_text(json.dumps(failures, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            print(f"Wrote skipped-link report to {failure_path}")
    else:
        records = load_records(args.input)

    records = validate_records(records)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(records, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {len(records)} questions to {output}")


if __name__ == "__main__":
    main()
