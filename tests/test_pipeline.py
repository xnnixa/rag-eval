import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]


def load_script(name):
    path = ROOT / "src" / name
    spec = importlib.util.spec_from_file_location(name.replace(".py", ""), path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


query = load_script("2_query_endpoint.py")
testset = load_script("1_generate_testset.py")
system = load_script("4_system_tests.py")
ragas_runner = load_script("3_run_ragas.py")


class PipelineTests(unittest.TestCase):
    def test_selected_ragas_metrics_match_assignment(self):
        self.assertEqual(
            ragas_runner.selected_metric_names(),
            ["faithfulness", "response_relevancy", "context_precision", "context_recall"],
        )

    def test_parse_sheet_uses_column_c_from_row_three(self):
        csv_text = "title,,,\nNum,Title,URL,Category\n1,Paper,https://example.test/paper.pdf,Agents\n"
        articles = testset.parse_sheet_csv(csv_text)
        self.assertEqual(articles[0]["title"], "Paper")
        self.assertEqual(articles[0]["url"], "https://example.test/paper.pdf")
        self.assertEqual(articles[0]["category"], "Agents")

    def test_arxiv_abs_url_is_normalized_to_pdf(self):
        self.assertEqual(
            testset.normalize_article_url("https://arxiv.org/abs/2402.05120"),
            "https://arxiv.org/pdf/2402.05120.pdf",
        )

    def test_landing_page_pdf_links_are_resolved(self):
        page = b'''
            <html><head>
              <meta name="citation_pdf_url" content="/articles/paper.pdf">
            </head><body>
              <a href="/download/supplement.html">Download page</a>
            </body></html>
        '''
        self.assertEqual(
            testset.extract_pdf_links(page, "https://example.test/article"),
            [
                "https://example.test/articles/paper.pdf",
                "https://example.test/download/supplement.html",
            ],
        )

    def test_article_sampling_is_category_balanced_and_reproducible(self):
        articles = [
            {"title": f"A{i}", "url": f"https://example.test/a{i}.pdf", "category": "A"}
            for i in range(4)
        ] + [
            {"title": f"B{i}", "url": f"https://example.test/b{i}.pdf", "category": "B"}
            for i in range(4)
        ] + [
            {"title": f"C{i}", "url": f"https://example.test/c{i}.pdf", "category": "C"}
            for i in range(4)
        ]
        first = testset.select_articles(articles, max_articles=6, seed=7)
        second = testset.select_articles(articles, max_articles=6, seed=7)
        self.assertEqual(first, second)
        self.assertEqual({article["category"] for article in first}, {"A", "B", "C"})
        self.assertEqual([article["category"] for article in first].count("A"), 2)
        self.assertEqual([article["category"] for article in first].count("B"), 2)
        self.assertEqual([article["category"] for article in first].count("C"), 2)

    def test_page_grouping_reduces_nodes_and_preserves_page_ranges(self):
        chunks = testset.group_page_texts(
            [(1, "a" * 5), (2, "b" * 5), (3, "c" * 5)],
            max_chars=12,
        )
        self.assertEqual(len(chunks), 2)
        self.assertEqual((chunks[0][1], chunks[0][2]), (1, 2))
        self.assertEqual((chunks[1][1], chunks[1][2]), (3, 3))
        self.assertIn("a", chunks[0][0])
        self.assertIn("c", chunks[1][0])

    def test_async_embedding_client_is_supported(self):
        from openai import AsyncOpenAI
        from ragas.embeddings import OpenAIEmbeddings

        embedding = OpenAIEmbeddings(
            client=AsyncOpenAI(api_key="test-key", base_url="https://example.test/v1"),
            model="test-model",
        )
        self.assertTrue(embedding.is_async)

    def test_ragas_row_is_normalized_to_project_schema(self):
        record = testset.normalize_generated([{"user_input": "What is this?", "reference": "An answer."}])[0]
        self.assertEqual(record["id"], "q001")
        self.assertTrue(record["expected_answerable"])

    def test_extract_chat_answer_and_contexts(self):
        response = {
            "choices": [{"message": {"content": "An answer."}}],
            "contexts": [{"text": "Evidence", "source": "paper.pdf", "page": 2}],
        }
        self.assertEqual(query.extract_answer(response), "An answer.")
        self.assertEqual(query.extract_contexts(response), ["Evidence"])

    def test_validate_testset_rejects_missing_reference(self):
        with self.assertRaises(ValueError):
            testset.validate_records([{
                "id": "q1",
                "question": "Question?",
                "question_type": "factoid",
                "expected_answerable": True,
            }])

    def test_validate_testset_accepts_unanswerable_without_reference(self):
        records = [{
            "id": "q1",
            "question": "Unknown?",
            "question_type": "unanswerable",
            "expected_answerable": False,
            "reference_answer": None,
        }]
        self.assertEqual(testset.validate_records(records), records)

    def test_existing_ids_and_append_jsonl_support_resume(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "responses.jsonl"
            path.write_text(json.dumps({"question_id": "q1"}) + "\n", encoding="utf-8")
            self.assertEqual(query.existing_question_ids(path), {"q1"})
            query.append_jsonl(path, {"question_id": "q2"})
            lines = path.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(lines), 2)

    def test_percentile_and_summary_are_deterministic(self):
        self.assertEqual(system.percentile([1, 2, 3, 4], 50), 2.5)
        summary = system.latency_summary([1.0, 2.0, 3.0, 4.0])
        self.assertEqual(summary["count"], 4)
        self.assertEqual(summary["median"], 2.5)

    @patch.object(query, "urlopen")
    def test_request_json_parses_response(self, mocked_urlopen):
        class Response:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def read(self):
                return b'{"ok": true}'

        mocked_urlopen.return_value = Response()
        status, body, retries = query.request_json("https://example.test", "key", "/v1/context", {"query": "x"})
        self.assertEqual((status, body, retries), (200, {"ok": True}, 0))


if __name__ == "__main__":
    unittest.main()
