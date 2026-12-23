"""Offline tests with real SQLite and simulated NVIDIA responses."""
import sqlite3
import unittest
from copy import deepcopy
from io import StringIO
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from agent import solve
from db_utils import SAMPLE, execute, load_csv, prepare
from eval_script import cases, matches


class AgentTests(unittest.TestCase):
    def setUp(self):
        self.frame = load_csv(SAMPLE)
        self.db, self.schema = prepare(self.frame)
        self.addCleanup(self.db.close)

    def test_import(self):
        self.assertEqual(len(self.frame), 50)
        self.assertEqual(len(self.schema["sample_rows"]), 3)
        data = load_csv(StringIO("A b,A-b,2nd\n1,2,3"))
        self.assertEqual(list(data), ["a_b", "a_b_2", "col_2nd"])

    def test_empty_then_success(self):
        with patch("agent.complete", side_effect=["", "  ", "SELECT 42"]), \
             patch("agent.execute", wraps=execute) as run:
            attempts = solve(None, "", self.db, self.schema, "Return 42")
        run.assert_called_once_with(self.db, "SELECT 42")
        self.assertIn("empty", attempts[0].error)
        self.assertEqual(attempts[-1].result.iat[0, 0], 42)

    def test_truncated_response(self):
        from unittest.mock import Mock
        client = Mock()
        choice = Mock(finish_reason="length")
        choice.message.content = "SELECT 1"
        client.chat.completions.create.return_value.choices = [choice]
        with patch("agent.execute") as run:
            attempts = solve(client, "model", self.db, self.schema, "Count orders")
        run.assert_not_called()
        self.assertEqual(len(attempts), 3)

    def test_repair(self):
        history = []
        bad = "SELECT missing FROM data"

        def respond(client, model, messages):
            history.append(deepcopy(messages))
            return bad if len(history) == 1 else "SELECT count(*) FROM data"

        with patch("agent.complete", respond):
            attempts = solve(None, "", self.db, self.schema, "Count orders")
        self.assertEqual(history[1][-2]["content"], bad)
        self.assertIn("no such column: missing", history[1][-1]["content"])
        self.assertEqual(attempts[-1].result.iat[0, 0], 50)

    def test_limit_and_protection(self):
        with patch("agent.complete", return_value="DELETE FROM data"):
            attempts = solve(None, "", self.db, self.schema, "Delete")
        self.assertEqual(len(attempts), 3)
        self.assertTrue(all(a.error for a in attempts))
        for query in ["ATTACH ':memory:' AS other", "PRAGMA query_only=OFF",
                      "SELECT 1; DROP TABLE data"]:
            with self.assertRaises(sqlite3.Error):
                execute(self.db, query)
        self.assertEqual(execute(self.db, "SELECT count(*) FROM data").iat[0, 0], 50)

    def test_benchmark(self):
        queries = [
            "SELECT COUNT(*) FROM data",
            "SELECT SUM(total_sales) FROM data",
            "SELECT region,SUM(total_sales) FROM data GROUP BY region",
            "SELECT category,SUM(units_sold) FROM data GROUP BY category",
            "SELECT COUNT(*) FROM data WHERE units_sold>=8",
            "SELECT product,SUM(total_sales) FROM data GROUP BY product ORDER BY 2 DESC LIMIT 1"
        ]
        for query, (_, expected) in zip(queries, cases(self.frame), strict=True):
            self.assertTrue(matches(execute(self.db, query), expected))
        self.assertFalse(matches(execute(self.db, "SELECT 1"), [(50,)]))

    @patch.dict("os.environ", {"NVIDIA_API_KEY": "offline"})
    def test_ui(self):
        with patch("agent.complete", side_effect=[
            "SELECT wrong FROM data",
            "SELECT region, SUM(total_sales) AS sales FROM data GROUP BY region",
            "Sales vary by region. The table covers four regions."
        ]):
            app = AppTest.from_file("app.py", default_timeout=20).run()
            for field in app.text_input:
                self.assertNotEqual(field.label, "API key")
                if field.label == "Ask a question":
                    field.set_value("Sales by region?")
            app.button[0].click().run()
            self.assertFalse(app.exception)
            self.assertEqual(len(app.code), 2)
            self.assertEqual(len(app.get("plotly_chart")), 1)
            self.assertIn("four regions", app.text[0].value)


if __name__ == "__main__":
    unittest.main()
