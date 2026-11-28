"""Unit checks for the M2 fact memory (agent/memory/m2_facts.py).

Run either way, from the repository root:
    python -m pytest tests/test_m2_memory.py -q
    python tests/test_m2_memory.py
No model and no GPU are needed.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from harness.common import approx_tokens   # noqa: E402
from agent.memory import get_memory        # noqa: E402
from agent.memory.m2_facts import FactMemory, extract_facts, find_dates, is_correction  # noqa: E402

BUDGET = 768


class _Answer:
    """What the bot replied. M2 must never store anything from it."""
    answer = "Section 302 of the Pakistan Penal Code, 1860 covers qatl-i-amd; your neighbour Zubair is liable."
    citations = ["PPC-302"]


def _run(turns, mem=None):
    """Write every turn except the last, then read for the last one (as the graph does)."""
    m = mem or FactMemory()
    m.reset("s")
    for i, u in enumerate(turns[:-1], 1):
        m.write("s", i, u, _Answer(), {})
    return m, m.read("s", turns[-1], BUDGET, approx_tokens)


def _types(facts):
    return {(f.type, f.value) for f in facts}


# ------------------------------------------------------------------ extraction
def test_section_resolves_to_corpus_id():
    facts = extract_facts("I am preparing a case note on section 108 of the Transfer of Property Act, 1882.", 1)
    sections = [f for f in facts if f.type == "section"]
    assert len(sections) == 1 and sections[0].doc_id == "TPA-108"
    assert ("act", "Transfer of Property Act, 1882") in _types(facts)


def test_bare_section_uses_last_act():
    facts = extract_facts("And what about section 34?", 2, last_act="PPC")
    assert [f.doc_id for f in facts if f.type == "section"] == ["PPC-34"]


def test_short_forms():
    facts = extract_facts("My client was charged under s. 302 PPC.", 1)
    assert [f.doc_id for f in facts if f.type == "section"] == ["PPC-302"]


def test_crpc_is_not_the_civil_procedure_code():
    facts = extract_facts("Can I file an FIR under section 154 of the Code of Criminal Procedure?", 1)
    assert not any(f.doc_id for f in facts)
    assert any(f.type == "act" and "Criminal Procedure" in f.value for f in facts)


def test_laws_outside_the_corpus_are_kept_without_an_id():
    facts = extract_facts("Under the Companies Act, 2017, what does section 133 require?", 1)
    assert ("act", "Companies Act, 2017") in _types(facts)
    assert ("section", "section 133 of Companies Act, 2017") in _types(facts)
    assert not any(f.doc_id for f in facts)


def test_date_formats():
    got = [v for v, _ in find_dates("On 3 March 2025, March 4th, 2025, 14.03.2024 and 2025-01-02.")]
    assert set(got) == {"2025-03-03", "2025-03-04", "2024-03-14", "2025-01-02"}


def test_issue_amount_case_party():
    f1 = extract_facts("I need help with a matter about pawnee's right of retainer. It happened on 25 February 2025.", 1)
    assert ("issue", "pawnee's right of retainer") in _types(f1) and ("date", "2025-02-25") in _types(f1)
    f2 = extract_facts("My cousin Imran borrowed Rs 800,000 from me.", 1)
    assert {("amount", "Rs 800,000"), ("party", "cousin"), ("party", "Imran")} <= _types(f2)
    f3 = extract_facts("In Abu Bakar v. First Women Bank Ltd. (I.A. No. 74 of 2014), what was held?", 1)
    assert ("case", "Abu Bakar v. First Women Bank Ltd.") in _types(f3)


def test_everyday_words_reach_legal_terms():
    facts = extract_facts("Someone stole my motorbike from outside my house.", 1)
    event = [f for f in facts if f.type == "event"][0]
    assert "theft" in event.terms


def test_filler_turns_store_no_legal_facts():
    fillers = ["I still have some messages from that time on my phone.", "Please keep your answer short.",
               "I also need the exact citation for my file.", "This is for a moot court preparation.",
               "A few people from the area saw what happened.", "My supervisor asked me to check its history.",
               "We tried to settle it between ourselves but it did not work.", "Sorry to bother you, I have another question."]
    for u in fillers:
        bad = [f for f in extract_facts(u, 2) if f.type in ("section", "act", "issue", "event", "case")]
        assert not bad, (u, bad)


def test_bot_answer_is_never_stored():
    m = FactMemory()
    m.reset("s")
    m.write("s", 1, "Please keep your answer short.", _Answer(), {"hits": ["retrieved text about PPC-302"]})
    assert m.facts["s"] == []   # nothing from the answer, its citations, or retrieved documents


# ------------------------------------------------------------------ corrections
def test_date_correction_replaces_and_keeps_year():
    m, r = _run(["Someone took my mobile phone from my shop on 3 March 2025.",
                 "Sorry, it was 5 March, not 3 March.", "Which law applies?"])
    dates = {f.value: f.superseded for f in m.facts["s"] if f.type == "date"}
    assert dates == {"2025-03-03": True, "2025-03-05": False}
    assert "CORRECTION" in r.text and "corrected in turn 2" in r.text


def test_section_correction():
    m, _ = _run(["I am preparing a case note on section 378 of the Pakistan Penal Code, 1860.",
                 "My mistake, I meant section 379, not 378.", "Has this section been amended?"])
    active = [f.doc_id for f in m.facts["s"] if f.type == "section" and not f.superseded]
    assert active == ["PPC-379"]


def test_party_and_amount_corrections():
    m, _ = _run(["The other person involved is my brother.", "Actually it was my cousin, not my brother.", "?"])
    assert {f.value for f in m.facts["s"] if f.type == "party" and not f.superseded} == {"cousin"}
    m, _ = _run(["My cousin owes me Rs 80,000.", "Correction: the amount is Rs 800,000.", "?"])
    assert {f.value for f in m.facts["s"] if f.type == "amount" and not f.superseded} == {"Rs 800,000"}


def test_name_correction_is_shown_first_class():
    _, r = _run(["I lent Nadia my cello to use for a rehearsal.", "Correction: Sara borrowed it. Nadia only introduced us.",
                 "I kept the messages about the pickup.", "Who was the bailee, based on what I told you?"])
    assert 'CORRECTION: "Correction: Sara borrowed it.' in r.text and "Sara" in r.text


def test_polite_words_are_not_corrections():
    for u in ["Sorry to bother you, I have another question.", "Actually, I also need the exact citation for my file."]:
        assert not is_correction(u, extract_facts(u, 2)), u


# ------------------------------------------------------------------ read side
def test_empty_memory_reads_nothing():
    m = FactMemory()
    m.reset("s")
    r = m.read("s", "What does section 302 say?", BUDGET, approx_tokens)
    assert r.text == "" and r.retrieval_hint == "" and r.doc_ids == []


def test_read_respects_budget_and_keeps_corrections():
    turns = ["My cousin Imran borrowed Rs 800,000 from me on 3 March 2023 under a written loan agreement.",
             "In a letter dated 14 March 2024 he admitted the debt, signed by his manager Khalid as his agent.",
             "My neighbour Bilal also saw him sign it, and my uncle Tariq has a copy.",
             "Correction: the loan date was 5 March 2023, not 3 March.",
             "He also threatened my brother Asif on 2 June 2024 and stole his motorbike."]
    m = FactMemory()
    m.reset("s")
    for i, u in enumerate(turns, 1):
        m.write("s", i, u, None, {})
    for budget in (768, 120, 60):
        r = m.read("s", "Which section of the Limitation Act helps me?", budget, approx_tokens)
        assert approx_tokens(r.text) <= budget
        assert "CORRECTION" in r.text


def test_max_facts_setting():
    m = FactMemory(max_facts=1)
    m.reset("s")
    m.write("s", 1, "My cousin Imran borrowed Rs 800,000 from me on 3 March 2023.", None, {})
    m.write("s", 2, "The other person involved is my neighbour.", None, {})
    r = m.read("s", "What can I do?", BUDGET, approx_tokens)
    assert len([i for i in r.items if "type" in i]) == 1


def test_named_section_counts_as_seen():
    _, r = _run(["I am preparing a case note on section 72 of the Transfer of Property Act, 1882.",
                 "Please keep your answer short.", "Has this section been amended?"])
    assert r.doc_ids == ["TPA-72"]


# ------------------------------------------------------------------ retrieval hint
def test_hint_added_when_message_refers_back():
    _, r = _run(["I am preparing a case note on section 108 of the Transfer of Property Act, 1882.",
                 "This is for a moot court preparation.", "Please keep your answer short.",
                 "Has this section been amended? Which law made the most recent change, and in which year?"])
    assert "section 108" in r.retrieval_hint


def test_hint_picks_the_first_section_when_asked():
    _, r = _run(["I am defending a client charged under section 511 of the Pakistan Penal Code.",
                 "The prosecutor also keeps referring to section 379 for the theft itself.",
                 "Going back to the provision I mentioned first: was it amended?"])
    assert "section 511" in r.retrieval_hint and "section 379" not in r.retrieval_hint


def test_no_hint_for_a_new_self_contained_question():
    _, r = _run(["I need help with a matter about pawnee's right of retainer. It happened on 25 February 2025.",
                 "Which section of the Arms Act, 1878 deals with searching posts at the border?"])
    assert r.retrieval_hint == ""


def test_hint_can_be_switched_off():
    turns = ["Last year Abbu gave me his house as a gift and I accepted it.", "So going back to what I said at the start, which section applies?"]
    _, on = _run(turns, FactMemory(hint=True))
    _, off = _run(turns, FactMemory(hint=False))
    assert "gift" in on.retrieval_hint and off.retrieval_hint == "" and off.text == on.text
    os.environ["QA_M2_HINT"] = "off"
    try:
        assert FactMemory().hint_on is False
    finally:
        del os.environ["QA_M2_HINT"]


# ------------------------------------------------------------------ switching memory off and determinism
def test_m0_and_m2_are_interchangeable():
    assert get_memory("M2").code == "M2" and get_memory("M0").code == "M0"
    from harness.backends import make_backend
    from agent.graph import LegalAgent
    for code in ("M0", "M2"):
        agent = LegalAgent(get_memory(code), make_backend("mock"))
        agent.reset("s")
        ans, info = agent.respond("s", 1, "What does section 379 of the Pakistan Penal Code, 1860 say?")
        assert ans is not None and info["retrieved"]


def test_same_input_same_memory():
    turns = ["My cousin Imran borrowed Rs 800,000 from me on 3 March 2023.", "Correction: it was 5 March.",
             "Based on what I told you, which section helps?"]
    a, b = _run(turns)[1], _run(turns)[1]
    assert a.text == b.text and a.retrieval_hint == b.retrieval_hint


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"PASS {name}")
        except AssertionError as e:
            failed += 1
            print(f"FAIL {name}: {e}")
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)
