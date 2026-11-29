"""Hand-written, model-free examples: python -m unittest ..."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

import copy
import unittest

from agent.monitoring.citation_checker import wrong_citations


class CitationTests(unittest.TestCase):
    def test_spelling_variants(self):
        docs = [{"doc_id": "PPC-302", "text": "Punishment of qatl-i-amd."}]
        self.assertEqual(wrong_citations(["Section 302", "s. 302", "S.302 PPC", "[PPC-302]"], docs), [])

    def test_missing_section(self):
        self.assertEqual(wrong_citations(["Section 303"], ["Section 302 PPC"]), ["Section 303"])

    def test_no_numeric_prefix_match(self):
        self.assertEqual(wrong_citations(["s. 30"], ["Section 302"]), ["s. 30"])

    def test_different_acts(self):
        self.assertEqual(wrong_citations(["S.302 CPC"], [{"doc_id": "PPC-302"}]), ["S.302 CPC"])

    def test_long_act_name(self):
        self.assertEqual(wrong_citations(["Section 302 of the Pakistan Penal Code"], ["PPC-302"]), [])

    def test_act_before_section(self):
        self.assertEqual(wrong_citations(["PPC section 302"], ["CPC-302"]), ["PPC section 302"])

    def test_subsections(self):
        self.assertEqual(wrong_citations(["s. 302(1)", "s. 302(2)"], ["Section 302 (1) PPC"]), ["s. 302(2)"])

    def test_letter_suffixes(self):
        self.assertEqual(wrong_citations(["s. 489-F PPC", "s. 489 PPC"], ["PPC-489F"]), ["s. 489 PPC"])

    def test_explicit_versions(self):
        self.assertEqual(wrong_citations(["PPC-302@2017-03-01", "PPC-302"],
                                        [{"doc_id": "PPC-302@2012-01-01"}]), ["PPC-302@2017-03-01"])

    def test_case_ids(self):
        self.assertEqual(wrong_citations(["SHC-2019-0123", "SHC-2019-012"],
                                        [{"doc_id": "SHC-2019-0123"}]), ["SHC-2019-012"])

    def test_metadata(self):
        self.assertEqual(wrong_citations(["s. 302 PPC"], [{"meta": {"section": "302", "act": "Pakistan Penal Code"}}]), [])

    def test_empty(self):
        self.assertEqual(wrong_citations([], []), [])
        self.assertEqual(wrong_citations(["PPC-302"], []), ["PPC-302"])

    def test_no_mutation(self):
        docs = [{"doc_id": "PPC-302"}]
        before = copy.deepcopy(docs)
        wrong_citations(["Section 302"], docs)
        self.assertEqual(docs, before)

    def test_dotted_act_abbreviations(self):
        self.assertEqual(wrong_citations(["Section 302 Cr.P.C."], ["CPC-302"]), ["Section 302 Cr.P.C."])
        self.assertEqual(wrong_citations(["Section 302 P.P.C."], ["PPC-302"]), [])

    def test_retrieval_chunk_id(self):
        self.assertEqual(wrong_citations(["PPC-302#1"], [{"doc_id": "PPC-302"}]), [])


if __name__ == "__main__":
    unittest.main()
