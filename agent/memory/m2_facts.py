"""M2: Structured fact memory. Build this only if your group drew M2.

Idea: extract typed case facts from each user message and keep them in a small table,
for example:

    {"type": "offence", "value": "theft of a mobile phone", "turn": 1, "score": 0.82}
    {"type": "date",    "value": "2025-03-03",              "turn": 1, "score": 0.91}
    {"type": "party",   "value": "neighbour",               "turn": 2, "score": 0.64}

What you must decide and document in MEMORY.md:
  - the fact schema (which types you keep);
  - how candidates are scored before they are kept (use the Lecture 10 memory-scoring
    formula: relevance, recency and importance) and what is never kept;
  - how a correction ("sorry, it was 5 March, not 3 March") replaces the old fact;
  - which facts are read back when the budget is tight.

Tip: extraction can use rules, the backbone model (`self.backend.generate`), or both.

G06 design: rule-based extraction (deterministic, no extra model calls), so every run with
the same seed gives the same memory. See MEMORY.md for the full write and read policy.
"""
from __future__ import annotations

import os
import re
from collections import Counter
from dataclasses import asdict, dataclass, field
from functools import lru_cache

from harness.common import Corpus
from harness.retriever import _STOP, _TOKEN

from .base import Memory, MemoryRead

# ---------------------------------------------------------------- fact schema
# Every stored fact is one row of this table. `importance` is fixed by the fact's type;
# relevance and recency are computed at read time (see FactMemory.read).
IMPORTANCE = {
    "section": 1.0,      # a statute section the user named, e.g. TPA-108
    "act": 1.0,          # an Act the user named, e.g. Contract Act, 1872
    "issue": 1.0,        # the legal topic, e.g. "pawnee's right of retainer"
    "correction": 1.0,   # the user's own correction sentence
    "case": 0.9,         # a case name or case number
    "event": 0.9,        # what happened, in the user's words, with its legal terms
    "date": 0.8,         # a date, normalised to YYYY-MM-DD where possible
    "party": 0.6,        # a person or relation: "neighbour", "Sara"
    "amount": 0.6,       # money: "Rs 800,000"
}


@dataclass
class Fact:
    type: str                 # one of IMPORTANCE's keys
    value: str                # human-readable value shown in the prompt
    turn: int                 # user turn (1-based) the fact came from
    terms: list[str] = field(default_factory=list)   # search words for relevance and the hint
    doc_id: str | None = None                        # corpus id, for resolved sections
    superseded: bool = False                         # True once a correction replaced it
    note: str = ""                                   # e.g. "a detail here was corrected in turn 2"

    @property
    def importance(self) -> float:
        return IMPORTANCE[self.type]

    def to_dict(self) -> dict:
        d = asdict(self)
        d["importance"] = self.importance
        return d


# ---------------------------------------------------------------- legal vocabulary
# Words that mark a sentence as carrying a legal fact. Built from the corpus's own
# section titles, so it covers every topic in the seven Acts without a hand-made list.
# Very common title words and everyday words are removed, so filler turns such as
# "I still have some messages on my phone" carry no legal terms.
_MAX_TITLE_DF = 25   # a word used in more than 25 section titles is too general to be useful

_GENERIC = set("""
person persons other others when where certain effect made done part also some time keep short answer
between involved former tried business court courts preparation public power powers right rights case
cases against without making order orders defined omitted pakistan government ordinance punishment
punishable offence offences commit committed causing imprisonment intent false provisions provision
general given thereof therein within upon after before being their there these those than into more
less same said such which while what whom whose every each either neither only matter matters help
happened need needs tell told first start based going back coming thinking message messages file
citation exact note supervisor history family people area phone talked already ourselves settle work
moot please explain simply simple forward reply updates calls trial date next fixed still alive thank
well years year month months days week weeks today yesterday tomorrow last since ever been give given
small over them things thing house office instrument provide putting whatever outside down unless
until cannot taking will free money signed return written letter penal term notes referring wants
statement printed present himself allowing sign open prosecution again rupees later another question
questions bother sorry thanks know knew known
""".split())

# Everyday words people use for a legal idea, mapped to the corpus's own legal words.
# The mapped words are what reach the retriever, so "someone stole my bike" finds theft.
_SYNONYMS = {
    r"\b(stole|stolen|steal|stealing|nicked)\b": "theft",
    r"\btook (?:my|his|her|our|their)\b[^.]{0,40}\bfrom\b": "theft",
    r"\b(snatch\w*|robbed|robbery|mugged)\b": "robbery",
    r"\b(threat\w*|intimidat\w*)\b": "criminal intimidation",
    r"\b(anonymous|unsigned)\b": "anonymous",
    r"\b(killed|murder\w*|shot dead)\b": "qatl",
    r"\b(injur\w*|beat|beaten|assault\w*|attacked)\b": "hurt assault",
    r"\b(cheat\w*|fraud\w*|deceiv\w*|dupe\w*)\b": "cheating",
    r"\b(forg(?:e|ed|ery|eries|ing)|fake documents?)\b": "forgery",
    r"\bcheque\b": "cheque dishonestly",
    r"\b(broke into|break into|broken into|burglar\w*)\b": "house-breaking trespass",
    r"\btrespass\w*\b": "trespass",
    r"\b(borrow\w*|loan\w*)\b": "loan",
    r"\b(lent|lend|lending)\b": "loan bailment",
    r"\b(guarant\w+)\b": "guarantee surety",
    r"\bsurety\b": "surety guarantee",
    r"\b(gift\w*)\b": "gift",
    r"\bmortgag\w*\b": "mortgage mortgagor",
    r"\b(rent|rented|renting|lease\w*)\b": "lease",
    r"\b(sold|sell\w*|bought|buy\w*|purchas\w*)\b": "sale",
    r"\b(pressur\w*|undue influence|forced him|forced her|coerc\w*)\b": "undue influence coercion",
    r"\b(admit\w*|acknowledg\w*)\b": "acknowledgment",
    r"\b(time[- ]barred|limitation)\b": "limitation",
    r"\b(injunction|restrain\w*)\b": "injunction",
    r"\b(weapon\w*|pistol|gun|rifle|firearm\w*|ammunition)\b": "arms",
    r"\b(deposit\w*|pledg\w*|pawn\w*)\b": "pledge pawnee",
    r"\b(agent|on (?:his|her|my) behalf)\b": "agent",
    r"\b(breach\w*|did not perform|refused to perform)\b": "breach performance",
    r"\b(decree|execution)\b": "decree execution",
}
_SYNONYM_RES = [(re.compile(p, re.I), words) for p, words in _SYNONYMS.items()]


def tokens(text: str) -> list[str]:
    """The retriever's own tokenizer, so memory terms match what BM25 searches for."""
    return [t for t in _TOKEN.findall(text.lower()) if t not in _STOP]


@lru_cache(maxsize=1)
def corpus() -> Corpus:
    return Corpus()


@lru_cache(maxsize=1)
def legal_vocabulary() -> frozenset[str]:
    df: Counter = Counter()
    for d in corpus().docs.values():
        if d.kind == "statute":
            df.update({w for w in tokens(d.title) if len(w) >= 4 and not w.isdigit()})
    return frozenset(w for w, n in df.items() if n <= _MAX_TITLE_DF and w not in _GENERIC)


def legal_terms(text: str) -> list[str]:
    """Legal words in a sentence: corpus title words plus mapped everyday words, in order."""
    vocab = legal_vocabulary()
    found = [w for w in tokens(text) if w in vocab]
    for rx, words in _SYNONYM_RES:
        if rx.search(text):
            found.extend(words.split())
    return list(dict.fromkeys(found))   # de-duplicate, keep first-seen order


# ---------------------------------------------------------------- extraction rules
# The seven Acts in the corpus: code -> (official name, pattern that finds it in text).
ACTS = {
    "PPC": ("Pakistan Penal Code, 1860", r"pakistan penal code|penal code|\bppc\b"),
    "CPC": ("Code of Civil Procedure, 1908", r"code of civil procedure|civil procedure code|\bcpc\b"),
    "CA": ("Contract Act, 1872", r"contract act"),
    "LA": ("Limitation Act, 1908", r"limitation act"),
    "SRA": ("Specific Relief Act, 1877", r"specific relief act"),
    "TPA": ("Transfer of Property Act, 1882", r"transfer of property act|\btpa\b"),
    "AA": ("Arms Act, 1878", r"arms act"),
}
_ACT_RES = {code: re.compile(pat, re.I) for code, (_, pat) in ACTS.items()}
# Any other law the user names (not in the corpus), e.g. "Police Order, 2002", "Cr.P.C."
_OTHER_LAW = re.compile(   # the Code of Criminal Procedure is tried first: it is not in the corpus
    r"\b(Code of Criminal Procedure(?:,?\s*\d{4})?|Cr\.?\s?P\.?\s?C\.?)"
    r"|\b((?:[A-Z][\w’'\-]*\s+){0,5}(?:Act|Code|Order|Ordinance|Rules)(?:,?\s*\d{4})?)", re.UNICODE)

_SECTION = re.compile(r"\b(section|sec\.|s\.|article|art\.)\s*(\d+[A-Za-z]?)\b", re.I)

_MONTHS = ["january", "february", "march", "april", "may", "june", "july", "august",
           "september", "october", "november", "december"]
_MON = r"(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
_DATE_PATTERNS = [   # (regex, order of the captured groups)
    (re.compile(rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\s+(?:of\s+)?{_MON},?\s+(\d{{4}})\b", re.I), "dmy"),
    (re.compile(rf"\b{_MON}\s+(\d{{1,2}})(?:st|nd|rd|th)?,?\s+(\d{{4}})\b", re.I), "mdy"),
    (re.compile(r"\b(\d{4})-(\d{1,2})-(\d{1,2})\b"), "iso"),
    (re.compile(r"\b(\d{1,2})[./-](\d{1,2})[./-](\d{4})\b"), "num"),   # Pakistani order: day first
    (re.compile(rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\s+(?:of\s+)?{_MON}\b", re.I), "dm"),   # no year
]
_NEGATED = re.compile(r"\bnot\s+(?:on\s+)?$", re.I)   # "... not 3 March" -> the date is wrong

_AMOUNT = re.compile(
    r"\b(?:rs\.?|pkr|rupees)\s*(\d[\d,]*(?:\.\d+)?)(?:\s*(lakh|lac|crore|million|thousand))?"
    r"|\b(\d[\d,]*(?:\.\d+)?)\s*(rupees|lakh|lac|crore)\b", re.I)

_RELATIONS = (r"neighbou?r|brother-in-law|sister-in-law|brother|sister|cousin|uncle|aunt|father|mother|"
              r"son|daughter|wife|husband|friend|landlord|tenant|employer|employee|business partner|"
              r"partner|manager|client|boss|colleague|driver|servant|nephew|niece|grandfather|"
              r"grandmother|in-laws|bhabi|supplier|buyer|seller|wholesaler|bank|guarantor|debtor|creditor")
_RELATION = re.compile(rf"\bmy\s+(?:former\s+|ex-|elder\s+|younger\s+|late\s+)?({_RELATIONS})\b", re.I)
_FAMILY_WORDS = {"abbu": "father (Abbu)", "ammi": "mother (Ammi)", "abba": "father (Abba)", "amma": "mother (Amma)"}

# Capitalised words that are not names of people.
_NOT_NAMES = set("""
I A An The My Our Your His Her Their He She It We They You This That These Those There Then Now Here
In On At Under Over From For With Without After Before During Since Until If When Where While Because
And But Or So Yet Also Please Sorry Correction Actually Last Next First Second Based Going Coming
Thinking Has Have Had Was Were Is Are Be Can Could Do Does Did Will Would Should Shall May Might Must
What Which Who Whom Whose How Why Yes No Not Someone Somebody Nobody Everyone Anyone Nothing Keep
Give Tell Explain Short Thank God Allah Alhamdulillah Inshallah Mr Mrs Ms Dr Sir Madam Section Article
Act Code Order Ordinance Rules Court High Supreme Sindh Punjab Balochistan Pakistan Federal Government
Penal Civil Criminal Procedure Contract Limitation Specific Relief Transfer Property Arms Islamic
Republic State Bench Appeal Appellate Shariat Bank Ltd Limited Company Police Station Judge Justice
Karachi Lahore Islamabad Rawalpindi Peshawar Quetta Multan Sukkur Hyderabad Larkana Faisalabad
Gujranwala Sialkot Gulshan Iqbal Clifton Defence Malir Saddar Monday Tuesday Wednesday Thursday Friday
Saturday Sunday LLB Abbu Ammi Abba Amma Rs Rupees Moot Muslim Hindu Christian English Urdu Eid Ramzan
Afghan Afghanistan Pakistani Indian India Iran Iranian China Chinese British Royal Majesty Queen King
President Governor Prime Minister Parliament Assembly Senate Constitution Quran Sunnah Islam Holy
""".split()) | {m.capitalize() for m in _MONTHS} | {m[:3].capitalize() for m in _MONTHS}
_NAME = re.compile(r"\b([A-Z][a-z]{2,}(?:\s+[A-Z][a-z]{2,})?)\b")

# Case names "X v. Y" and court case numbers "First Appeal No. 9 of 2019".
_CASE_NAME = re.compile(
    r"\b((?:[A-Z][\w.&’'\-]*)(?:\s+(?:[A-Z][\w.&’'\-]*|&|and|of|the|bin|binte|son|s/o|d/o))*)"
    r"\s+(?:v\.|vs\.?|versus)\s+"
    r"((?:[A-Z][\w.&’'\-]*)(?:\s+(?:[A-Z][\w.&’'\-]*|&|and|of|the|others|another))*)")
_CASE_NO = re.compile(
    r"\b((?:First|Ist|Second|Criminal|Cr\.?|Civil|High Court|Jail)?\s*(?:Appeal|Revision|Revision Application|"
    r"Execution|Suit|Petition|Constitution Petition|Confirmation Case|Conf\.?\s?Case|Bail Application|"
    r"Reference|I\.\s?A\.?|J\.\s?M\.?|C\.\s?P\.?|HCA)\s*(?:No\.?\s*)?\d+\s*(?:of|/)\s*\d{4})", re.I)

# The legal topic in practice-style turns: "I need help with a matter about <topic>."
_ISSUE = re.compile(
    r"\b(?:matter|case|dispute|issue|problem|question|query)\s+"
    r"(?:about|regarding|concerning|relating to|related to|involving)\s+(.+?)(?=\.\s|\.$|\?|$|,\s*(?:it|which|that)\b)",
    re.I)
_THE_ONE_ON = re.compile(r"\bthe one (?:on|about|dealing with)\s+([^.,;?]+)", re.I)

_ABBREVIATIONS = {"v", "vs", "no", "rs", "ltd", "s", "ss", "sec", "cr", "p", "c", "j", "a", "i", "mr", "mrs",
                  "ms", "dr", "st", "art", "ord", "co", "m", "e", "g"}


def split_sentences(text: str) -> list[str]:
    """Split on . ! ? followed by a capital letter, but not after abbreviations like 'v.' or 'No.'."""
    out, start = [], 0
    for m in re.finditer(r"[.!?]+[\"”’)]?\s+(?=[A-Z\"“(])", text):
        prev = re.search(r"([A-Za-z]+)\.?$", text[start:m.start() + 1])
        if text[m.start()] == "." and prev and prev.group(1).lower() in _ABBREVIATIONS:
            continue
        out.append(text[start:m.end()].strip())
        start = m.end()
    if text[start:].strip():
        out.append(text[start:].strip())
    return out


def _month_number(name: str) -> int:
    return [m[:3] for m in _MONTHS].index(name[:3].lower()) + 1


def find_dates(sentence: str) -> list[tuple[str, bool]]:
    """All dates in a sentence as (normalised value, negated). Partial dates keep '--MM-DD'."""
    found, taken = [], []
    for rx, kind in _DATE_PATTERNS:
        for m in rx.finditer(sentence):
            if any(m.start() < e and m.end() > s for s, e in taken):
                continue   # already covered by a fuller pattern
            g = m.groups()
            try:
                if kind == "dmy":
                    y, mo, d = int(g[2]), _month_number(g[1]), int(g[0])
                elif kind == "mdy":
                    y, mo, d = int(g[2]), _month_number(g[0]), int(g[1])
                elif kind == "iso":
                    y, mo, d = int(g[0]), int(g[1]), int(g[2])
                elif kind == "num":
                    y, mo, d = int(g[2]), int(g[1]), int(g[0])
                else:   # "dm": no year given
                    y, mo, d = None, _month_number(g[1]), int(g[0])
            except ValueError:
                continue
            if not (1 <= mo <= 12 and 1 <= d <= 31):
                continue
            value = f"{y:04d}-{mo:02d}-{d:02d}" if y else f"--{mo:02d}-{d:02d}"
            negated = bool(_NEGATED.search(sentence[:m.start()]))
            found.append((value, negated))
            taken.append((m.start(), m.end()))
    return found


def _act_mentions(sentence: str) -> list[tuple[int, str]]:
    """(position, act code) for every corpus Act named in the sentence."""
    hits = []
    for code, rx in _ACT_RES.items():
        hits.extend((m.start(), code) for m in rx.finditer(sentence))
    # "Code of Criminal Procedure" is not the Code of Civil Procedure
    return sorted(h for h in hits if not (h[1] == "CPC" and re.search(r"criminal", sentence[h[0]:h[0] + 30], re.I)))


_LAW_FILLER_WORDS = {"the", "this", "that", "an", "a", "which", "each", "every", "any", "same", "said", "new", "old"}


def _other_law_spans(sentence: str) -> list[tuple[int, int, str]]:
    """(start, end, name) of laws that are not among the seven corpus Acts, e.g. 'Police Order, 2002'.
    Kept so the bot knows the user asked about a law it does not have (and can say it is not sure)."""
    act_spans = [(m.start(), m.end()) for rx in _ACT_RES.values() for m in rx.finditer(sentence)]
    spans = []
    for m in _OTHER_LAW.finditer(sentence):
        name = (m.group(1) or m.group(2) or "").strip()
        if not name:
            continue
        if any(m.start() < e and m.end() > s for s, e in act_spans):
            continue   # part of a corpus Act's name, e.g. "Property Act" inside "Transfer of Property Act"
        words = name.replace(",", " ").split()
        named = [w for w in words if w.lower() not in _LAW_FILLER_WORDS and not w.isdigit()
                 and w not in ("Act", "Code", "Order", "Ordinance", "Rules")]
        if not named and not name.lower().startswith("cr"):
            continue   # "The Act", "this Code": not a name
        while words and words[0].lower() in _LAW_FILLER_WORDS | {"under", "in", "of"}:
            words.pop(0)
        spans.append((m.start(), m.end(), name[name.find(words[0]):] if words else name))
    return spans


def _other_laws(sentence: str) -> list[str]:
    return [name for _, _, name in _other_law_spans(sentence)]


def extract_facts(msg: str, turn: int, last_act: str | None = None) -> list[Fact]:
    """Rule-based fact extraction from ONE user message. Never sees the bot's answer."""
    facts: list[Fact] = []
    sentences = split_sentences(msg)
    act_code = last_act
    for sent in sentences:
        acts = _act_mentions(sent)
        for _, code in acts:
            facts.append(Fact("act", ACTS[code][0], turn, terms=tokens(ACTS[code][0])))
        for name in _other_laws(sent):
            facts.append(Fact("act", name, turn, terms=tokens(name)))
        if acts:
            act_code = acts[-1][1]

        # sections: tie each to the nearest Act named after it, else before it, else the last Act
        for m in _SECTION.finditer(sent):
            num = m.group(2).upper()
            label = "article" if m.group(1).lower().startswith("art") else "section"
            after = [c for p, c in acts if p > m.start()]
            before = [c for p, c in acts if p < m.start()]
            other_after = _other_laws(sent[m.end():])
            other_before = _other_laws(sent[:m.start()])
            if after:
                code = after[0]
            elif other_after:
                code = None
            elif before:
                code = before[-1]
            elif other_before:
                code = None
            else:
                code = act_code
            other = other_after or other_before
            if code:
                doc_id = f"{code}-{num}"
                if doc_id not in corpus().docs:
                    doc_id = None
                value = f"{label} {num} of the {ACTS[code][0]}"
                facts.append(Fact("section", value, turn, terms=[num.lower()] + tokens(ACTS[code][0]), doc_id=doc_id))
            else:
                law = other[0] if other else "an unnamed law"
                facts.append(Fact("section", f"{label} {num} of {law}", turn,
                                  terms=[num.lower()] + tokens(law)))

        for value, negated in find_dates(sent):
            if not negated:
                facts.append(Fact("date", value, turn))

        for m in _AMOUNT.finditer(sent):
            num, unit = (m.group(1), m.group(2)) if m.group(1) else (m.group(3), m.group(4))
            facts.append(Fact("amount", f"Rs {num}" + (f" {unit.lower()}" if unit and unit.lower() != "rupees" else ""), turn))

        for m in _CASE_NAME.finditer(sent):
            first = re.sub(r"^(?:(?:In|The|From|See|Under|Per|And)\s+)+", "", m.group(1).strip())
            value = f"{first} v. {m.group(2).strip()}"
            facts.append(Fact("case", value, turn, terms=tokens(value)))
        # names inside case titles, law names or quotation marks are not people in the story
        skip_spans = [(m.start(), m.end()) for m in _CASE_NAME.finditer(sent)]
        skip_spans += [(s, e) for s, e, _ in _other_law_spans(sent)]
        skip_spans += [(m.start(), m.end()) for m in re.finditer(r"[‘'\"“][^‘'\"“”’]{1,40}[’'\"”]", sent)]
        for m in _CASE_NO.finditer(sent):
            value = re.sub(r"\s+", " ", m.group(1).strip())
            facts.append(Fact("case", value, turn, terms=tokens(value)))

        for m in _RELATION.finditer(sent):
            facts.append(Fact("party", m.group(1).lower(), turn))
        for word, label in _FAMILY_WORDS.items():
            if re.search(rf"\b{word}\b", sent, re.I):
                facts.append(Fact("party", label, turn))
        for m in _NAME.finditer(sent):
            first = m.group(1).split()[0]
            if first in _NOT_NAMES or any(s <= m.start() < e for s, e in skip_spans):
                continue
            if first.lower() in legal_vocabulary():
                continue
            facts.append(Fact("party", m.group(1), turn))

        for rx in (_ISSUE, _THE_ONE_ON):
            for m in rx.finditer(sent):
                value = m.group(1).strip(" \"“”‘’'")
                if value:
                    facts.append(Fact("issue", value, turn, terms=tokens(value)))

        # an event: a statement (not a question) that carries legal words
        if not sent.rstrip().endswith("?"):
            terms = legal_terms(sent)
            if terms:
                facts.append(Fact("event", sent[:220], turn, terms=terms))

    # drop exact duplicates inside the message
    seen, unique = set(), []
    for f in facts:
        key = (f.type, f.value.lower())
        if key not in seen:
            seen.add(key)
            unique.append(f)
    return unique


# ---------------------------------------------------------------- corrections
# Strong markers always mean the user is fixing an earlier fact. Weak markers ("sorry",
# "actually") only count when the message also gives a fact or says "not ...", so
# "Sorry to bother you" is not treated as a correction.
_STRONG_CORRECTION = re.compile(
    r"\b(correction|i meant|i mean\b|my mistake|i was wrong|i got (?:it|that) wrong|i made a mistake|"
    r"let me correct|to correct)\b", re.I)
_WEAK_CORRECTION = re.compile(r"\b(sorry|apologies|actually|oops|wait)\b", re.I)
_NOT_PHRASE = re.compile(r"\bnot\s+([^,.;:?!]{1,40})", re.I)
_REPLACEABLE = ("date", "amount", "party", "section", "case")   # types a correction can replace


def is_correction(msg: str, facts: list[Fact]) -> bool:
    if _STRONG_CORRECTION.search(msg):
        return True
    has_fact = any(f.type in _REPLACEABLE for f in facts)
    return bool(_WEAK_CORRECTION.search(msg) and (has_fact or _NOT_PHRASE.search(msg)))


def negated_text(msg: str) -> str:
    """Everything the user said is wrong: the words after each 'not', lower-cased."""
    return " | ".join(m.group(1).lower() for m in _NOT_PHRASE.finditer(msg))


def _surface_forms(f: Fact) -> list[str]:
    """Ways a stored fact may be written in a correction, e.g. a date as '3 March'."""
    forms = [f.value.lower()]
    if f.type == "date":
        mo, d = int(f.value[-5:-3]), int(f.value[-2:])
        forms += [f"{d} {_MONTHS[mo - 1]}", f"{d} {_MONTHS[mo - 1][:3]}", f"{_MONTHS[mo - 1]} {d}"]
    if f.type == "section":
        forms.append(f.value.split(" of ")[0].split()[-1].lower())   # the bare number, "379"
    return forms


# ---------------------------------------------------------------- read-side settings
W_RELEVANCE, W_RECENCY, W_IMPORTANCE = 0.5, 0.2, 0.3
W_RECENCY_DECAY = 0.85
MEMORY_HEADER = "Facts the user gave earlier in this conversation (a CORRECTION overrides older facts):"
TYPE_ORDER = ["correction", "section", "act", "issue", "case", "event", "date", "party", "amount"]
_LABELS = {"section": "provision named", "act": "law named", "issue": "legal issue", "case": "case",
           "event": "user said", "date": "date", "party": "person", "amount": "amount",
           "correction": "CORRECTION"}


# Phrases showing the new message depends on something said before.
_BACK_REFERENCE = re.compile(
    r"\b(?:this|that|the same|said|above|aforesaid)\s+(?:section|provision|law|act|code|article|rule|case|"
    r"judgment|judgement|order|letter|agreement|contract|matter|transfer|guarantee|incident|offence|deal)\b"
    r"|\bwhat i (?:told|said|mentioned|described|wrote)\b|\bas i (?:said|mentioned|told)\b"
    r"|\b(?:at|from) the (?:start|beginning)\b|\b(?:earlier|previously|before|above)\b"
    r"|\b(?:first|last|previous|earlier) message\b|\bi mentioned\b|\bmentioned (?:first|earlier|before|above)\b"
    r"|\b(?:based on|going back|coming back|thinking back|back to)\b"
    r"|\bmy (?:matter|case|situation|problem|dispute|issue|story|facts)\b"
    r"|\b(?:he|she|they|it) (?:did|was|were)\b|\bwhat (?:he|she|they|my \w+) did\b", re.I)
_EARLIEST = re.compile(r"\b(?:first|start|beginning|initially|originally)\b", re.I)
_HINT_TERMS = 12               # legal words from events when no section is known
_HINT_TERMS_WITH_SECTION = 4   # fewer when a section is known: its number already finds it


def format_fact(f: Fact) -> str:
    """One prompt line per fact, e.g. '- [turn 1] provision named: section 108 of the ... [TPA-108]'."""
    value = f'"{f.value}"' if f.type in ("event", "correction") else f.value
    line = f"- [turn {f.turn}] {_LABELS[f.type]}: {value}"
    if f.doc_id:
        line += f" [{f.doc_id}]"
    if f.note:
        line += f" ({f.note})"
    return line


class FactMemory(Memory):
    code = "M2"
    backend = None
    seed = 13

    def __init__(self, max_facts: int | None = None, hint: bool | None = None):
        self.facts: dict[str, list[Fact]] = {}
        self.last_act: dict[str, str | None] = {}   # the Act most recently named in each session
        self.turns: dict[str, int] = {}             # how many user turns each session has had
        # Settings for the Step 5 experiments; the defaults are what every normal run uses.
        self.max_facts = max_facts if max_facts is not None else int(os.environ.get("QA_M2_MAX_FACTS", "12"))
        self.hint_on = hint if hint is not None else os.environ.get("QA_M2_HINT", "on").lower() != "off"

    def reset(self, session_id):
        self.facts[session_id] = []
        self.last_act[session_id] = None
        self.turns[session_id] = 0

    # ------------------------------------------------------------ read side
    @staticmethod
    def score(fact: Fact, query_terms: set[str], current_turn: int) -> tuple[float, float, float, float]:
        """Lecture 10 memory score: 0.5 relevance + 0.2 recency + 0.3 importance (each 0..1).
        relevance  = share of the fact's search words that appear in the new message
        recency    = 0.85 per turn since the fact was stored (1.0 for the previous turn)
        importance = fixed by the fact's type (IMPORTANCE)"""
        terms = set(fact.terms) or set(tokens(fact.value))
        relevance = len(terms & query_terms) / len(terms) if terms else 0.0
        recency = W_RECENCY_DECAY ** max(0, current_turn - fact.turn - 1)
        total = W_RELEVANCE * relevance + W_RECENCY * recency + W_IMPORTANCE * fact.importance
        return total, relevance, recency, fact.importance

    def read(self, session_id, query, budget_tokens, count_tokens) -> MemoryRead:
        """Called BEFORE the bot answers. Returns the best facts as short lines, within the budget."""
        active = [f for f in self.facts.get(session_id, []) if not f.superseded]
        if not active:
            return MemoryRead()
        current_turn = self.turns.get(session_id, 0) + 1
        query_terms = set(tokens(query)) | set(legal_terms(query))
        scored = sorted(((self.score(f, query_terms, current_turn), f) for f in active),
                        key=lambda x: (x[0][0], x[1].turn, -TYPE_ORDER.index(x[1].type)), reverse=True)
        # corrections always come first: a stale fact without its correction would mislead
        scored.sort(key=lambda x: x[1].type != "correction")

        # keep the best facts while they fit; the lowest-scoring ones are dropped first
        used = count_tokens(MEMORY_HEADER) + 1
        chosen: list[tuple[tuple, Fact]] = []
        for s, f in scored:
            if len(chosen) >= self.max_facts:
                break
            if f.type in ("party", "date", "amount", "act") and any(
                    c.type in ("event", "correction", "section") and
                    any(form in c.value.lower() for form in _surface_forms(f)) for _, c in chosen):
                continue   # already visible inside a kept sentence: do not spend a line on it
            if f.type == "event" and any(c.type == "issue" and c.value.lower() in f.value.lower() for _, c in chosen):
                continue   # "I need help with a matter about X." adds nothing to the issue line "X"
            cost = count_tokens(format_fact(f)) + 1
            if used + cost > budget_tokens:
                continue   # try smaller facts that may still fit
            chosen.append((s, f))
            used += cost

        # show them in the order the user said them, so the conversation reads naturally
        chosen.sort(key=lambda x: (x[1].turn, TYPE_ORDER.index(x[1].type)))
        text = MEMORY_HEADER + "\n" + "\n".join(format_fact(f) for _, f in chosen)
        doc_ids = [f.doc_id for _, f in chosen if f.doc_id]
        items = [{"type": f.type, "value": f.value[:120], "turn": f.turn, "doc_id": f.doc_id,
                  "score": round(s[0], 3), "relevance": round(s[1], 2), "recency": round(s[2], 2),
                  "importance": s[3]} for s, f in chosen]
        hint, why = (self.build_hint(active, query, scored) if self.hint_on else ("", "hint switched off"))
        items.append({"settings": {"max_facts": self.max_facts, "hint": self.hint_on},
                      "active_facts": len(active), "dropped": len(active) - len(chosen),
                      "hint": hint, "hint_reason": why})
        return MemoryRead(text=text, doc_ids=doc_ids, items=items, retrieval_hint=hint)

    # ------------------------------------------------------------ retrieval hint
    @staticmethod
    def build_hint(active: list[Fact], query: str, scored: list) -> tuple[str, str]:
        """Words added to the retriever's query so it can find the law the user described
        earlier. Only legal words go in (sections, Acts, issues, event terms, cases): dates,
        names and amounts would only add noise to the search. Returns (hint, reason)."""
        refers_back = bool(_BACK_REFERENCE.search(query))
        own_section = bool(_SECTION.search(query))
        own_case = bool(_CASE_NAME.search(query) or _CASE_NO.search(query))
        own_act = bool(_act_mentions(query) or _other_laws(query))
        own_topic = len(legal_terms(query)) >= 2
        if not refers_back and (own_section or own_case or own_act or own_topic):
            # a self-contained new question: old facts would only pull the search off topic
            return "", "a new self-contained question (no reference back)"

        parts: list[str] = []
        # one provision: the one the message points to ("first" = earliest), else the best-scoring
        sections = [f for f in active if f.type == "section"]
        if sections and not own_section:
            if _EARLIEST.search(query):
                pick = min(sections, key=lambda f: f.turn)
            else:
                pick = next(f for _, f in scored if f.type == "section")
            num, law = pick.value.split(" of ", 1)
            parts.append(f"{num} {law.removeprefix('the ')}")
            # expand the id the USER named into its official title (a lookup, not a search result):
            # section numbers repeat across Acts, and the title makes the right one rank first
            if pick.doc_id:
                parts.append(corpus().get(pick.doc_id).title)

        for f in active:
            if f.type == "issue":
                parts.append(f.value)
        for f in active:
            if f.type == "case" and not own_case:
                parts.append(f.value)
        if not sections and not _act_mentions(query):
            for f in active:
                if f.type == "act" and any(f.value == name for name, _ in ACTS.values()):
                    parts.append(f.value)

        # legal words from what happened, best-scoring sentences first
        limit = _HINT_TERMS_WITH_SECTION if sections else _HINT_TERMS
        act_words = {w for name, _ in ACTS.values() for w in tokens(name)}   # already covered above
        terms: list[str] = []
        for _, f in scored:
            if f.type in ("event", "correction"):
                terms.extend(t for t in f.terms if t not in terms and t not in act_words)
        if terms:
            parts.append(" ".join(terms[:limit]))

        # each word once: a repeated word would count twice in the BM25 query
        hint = " ".join(dict.fromkeys(" ".join(p for p in parts if p).split()))
        if not hint:
            return "", "no legal facts stored yet"
        return hint, ("the message refers back" if refers_back else "the message names no law of its own")

    def write(self, session_id, turn, user_msg, answer, state):
        """Called AFTER the bot answers. Stores facts from the user's message only:
        the bot's answer, retrieved documents and tool output are never written."""
        stored = self.facts.setdefault(session_id, [])
        self.turns[session_id] = turn
        new = extract_facts(user_msg, turn, self.last_act.get(session_id))
        written = []
        if is_correction(user_msg, new):
            new, changes = self._apply_correction(stored, new, user_msg, turn)
            written.extend(changes)
        for f in new:
            if any(old.type == f.type and old.value.lower() == f.value.lower() and not old.superseded
                   for old in stored):
                continue   # already known; keep the earliest turn
            stored.append(f)
            written.append(f.to_dict())
        acts = [code for f in new if f.type == "act" for code, (name, _) in ACTS.items() if f.value == name]
        if acts:
            self.last_act[session_id] = acts[-1]
        return written

    @staticmethod
    def _apply_correction(stored: list[Fact], new: list[Fact], msg: str, turn: int) -> tuple[list[Fact], list[dict]]:
        """Replace the facts the user corrected. Old facts are marked superseded (kept for the
        trace, never read back). Returns the facts still to store and a log of the changes."""
        changes: list[dict] = []
        negated = negated_text(msg)
        mentioned = msg.lower()
        for ftype in _REPLACEABLE:
            replacements = [f for f in new if f.type == ftype]
            active = [o for o in stored if o.type == ftype and not o.superseded]
            # 1) facts the user explicitly called wrong: "... not 3 March", "not my brother"
            targets = [o for o in active if negated and any(s in negated for s in _surface_forms(o))]
            # 2) otherwise, a new value of the same type replaces the latest one not repeated now
            if not targets and replacements:
                fresh = {r.value.lower() for r in replacements}
                older = [o for o in active if o.value.lower() not in fresh
                         and not any(s in mentioned for s in _surface_forms(o))]
                targets = older[-1:]
            for o in targets:
                o.superseded = True
                changes.append({"action": "superseded", "type": o.type, "value": o.value,
                                "turn": o.turn, "by_turn": turn})
                # an older sentence that still contains the wrong detail is kept for its context,
                # but flagged so the model knows the correction wins
                for ev in stored:
                    if ev.type in ("event", "issue", "correction") and not ev.superseded and \
                            any(s in ev.value.lower() for s in _surface_forms(o)):
                        ev.note = f"a detail here was corrected in turn {turn}"
                # a corrected date without a year takes the year of the date it replaces
                if ftype == "date" and o.value[:4].isdigit():
                    for r in replacements:
                        if r.value.startswith("--"):
                            r.value = o.value[:4] + r.value[1:]
        # values the user just called wrong ("not my brother") are not stored again
        kept = [f for f in new if f.type != "event"
                and not (negated and any(s in negated for s in _surface_forms(f)))]
        # the correction sentence itself is kept, so the model sees what changed and why
        kept.append(Fact("correction", msg.strip()[:220], turn, terms=legal_terms(msg)))
        return kept, changes
