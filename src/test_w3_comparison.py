"""Regression checks for W3C type coverage without external executables."""
import unittest
from unittest.mock import patch

from rdflib import Graph, URIRef

from . import w3_conformance_harness as harness
from .oracle_compare import BackendQueryResult


class ComparisonTests(unittest.TestCase):
    def test_same_scope_and_failed_oracle_exclusion(self):
        a, b, other, cls = map(URIRef, ("urn:a", "urn:b", "urn:other", "urn:C"))
        expected = {(a, cls), (b, cls)}
        for name, runner in (("elk", "run_elk_queries"), ("hermit", "run_owlapi_reasoner_queries"),
                             ("konclude", "run_konclude_realization_queries")):
            with self.subTest(name=name), patch.object(harness, runner) as query:
                query.side_effect = [
                    BackendQueryResult(name, 1, {cls: {a, other}}),
                    BackendQueryResult(name, 1, {}, status="timeout"),
                    RuntimeError("backend unavailable"),
                ]
                rows = []
                for found in ({(b, cls), (other, cls)}, set(), set()):
                    result = harness._compare_types(name, Graph(), expected, found, None, None, 10)
                    rows.append({"oracles": {name: result}})
                summary = harness._summarize_comparisons(rows, name)
                self.assertEqual(summary["timeouts"], 1)
                self.assertEqual(summary["errors"], 1)
                self.assertEqual(summary["expected"], 2)
                self.assertEqual(summary["type_recall"], 0.5)
                self.assertEqual(summary["engine_type_recall"], 0.5)
                self.assertEqual(summary["engine_only"], 1)
                self.assertEqual(summary["oracle_only"], 1)
                self.assertEqual(summary["engine_recall_vs_oracle"], 0)
                self.assertIsNone(harness._summarize_comparisons(rows[1:], name)["type_recall"])
