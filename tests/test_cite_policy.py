"""Model-free checks of the runtime flag-only policy."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

import unittest

from agent.cite_check import check
from harness.answer import Answer
from harness.common import Corpus, Doc


class CitationPolicyTests(unittest.TestCase):
    def setUp(self):
        # Construct a small corpus without reading files or loading a model.
        self.corpus = Corpus.__new__(Corpus)
        self.corpus.docs = {
            "PPC-302": Doc("PPC-302", "statute", "Fixture", "Section 302."),
            "PPC-378": Doc("PPC-378", "statute", "Fixture", "Section 378."),
            "PPC-420@2017-01-01": Doc("PPC-420@2017-01-01", "statute", "Fixture", "Section 420."),
        }

    def test_flags_without_changing_answer(self):
        answer = Answer("Original claim", ["PPC-302", "PPC-999"], abstain=False)
        before = answer.to_dict()
        allowed = {"PPC-302"}
        result, flags = check(answer, allowed, self.corpus)
        self.assertIs(result, answer)
        self.assertEqual(result.to_dict(), before)
        self.assertEqual(allowed, {"PPC-302"})
        self.assertEqual(flags, {"ungrounded": ["PPC-999"], "n_ungrounded": 1, "action": "flagged"})

    def test_existing_but_unseen_document(self):
        _, flags = check(Answer("Claim", ["PPC-378"]), {"PPC-302"}, self.corpus)
        self.assertEqual(flags["ungrounded"], ["PPC-378"])

    def test_missing_document_even_if_allowed(self):
        _, flags = check(Answer("Claim", ["PPC-999"]), {"PPC-999"}, self.corpus)
        self.assertEqual(flags["action"], "flagged")

    def test_retrieved_and_memory_ids_are_allowed(self):
        _, flags = check(Answer("Claim", ["PPC-302", "PPC-378"]),
                         {"PPC-302", "PPC-378"}, self.corpus)
        self.assertEqual(flags, {"ungrounded": [], "n_ungrounded": 0, "action": "none"})

    def test_version_free_grounding_matches_harness(self):
        _, flags = check(Answer("Claim", ["PPC-420"]), {"PPC-420@2017-01-01"}, self.corpus)
        self.assertEqual(flags["action"], "none")

    def test_empty_citations_preserve_abstention(self):
        answer = Answer("I am not sure", [], abstain=True)
        result, flags = check(answer, set(), self.corpus)
        self.assertTrue(result.abstain)
        self.assertEqual(flags["action"], "none")


if __name__ == "__main__":
    unittest.main()
