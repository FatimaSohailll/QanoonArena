"""Pure citation-presence check. Presence does not prove legal support."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

import re
from collections.abc import Mapping

_ALIASES = {
    "pakistan penal code": "PPC", "code of criminal procedure": "CRPC",
    "criminal procedure code": "CRPC", "code of civil procedure": "CPC",
    "civil procedure code": "CPC", "transfer of property act": "TPA",
}
_LAW = r"(?:PPC|CRPC|CPC|TPA|QSO|CONSTITUTION)"
_SECTION = r"\d+(?:\s*-?\s*[a-z](?![a-z]))?(?:\s*\(\s*[a-z0-9]+\s*\))*"
_ID = re.compile(rf"\b(?P<law>[a-z][a-z0-9]*)-(?P<section>{_SECTION})(?:@(?P<date>\d{{4}}-\d{{2}}-\d{{2}}))?(?![\w@-])", re.I)
_REF = re.compile(rf"\b(?:sections?|sec\.?|s\.)\s*(?P<section>{_SECTION})(?:\s*(?:of\s+(?:the\s+)?)?(?P<law>{_LAW})\b)?", re.I)


def _text(value):
    text = str(value).replace("–", "-").replace("—", "-").casefold()
    text = re.sub(r"\b(?:cr\s*\.\s*p\s*\.\s*c|p\s*\.\s*p\s*\.\s*c|c\s*\.\s*p\s*\.\s*c)\.?",
                  lambda m: re.sub(r"[\s.]", "", m[0]), text)
    text = re.sub(r"(?<=\w)#\d+\b", "", text)
    for name, abbreviation in _ALIASES.items():
        text = text.replace(name, abbreviation.casefold())
    return text


def _references(text):
    """Return (law or empty, section, explicit version or empty) tuples."""
    text = _text(text)
    refs = set()
    for pattern in (_ID, _REF):
        for match in pattern.finditer(text):
            section = re.sub(r"\s+", "", match["section"]).replace("-", "")
            law = (match["law"] or "").upper()
            if not law and pattern is _REF:
                prefix = text[max(0, match.start() - 25):match.start()]
                before = re.search(rf"\b({_LAW})\s*[,;:]?\s*$", prefix, re.I)
                law = before[1].upper() if before else ""
            refs.add((law, section, match.groupdict().get("date") or ""))
    return refs


def _fields(doc):
    if isinstance(doc, str):
        return [doc]
    if isinstance(doc, Mapping):
        data = dict(doc)
    else:
        data = {k: getattr(doc, k, "") for k in ("doc_id", "title", "text", "meta")}
    meta = data.get("meta") or {}
    fields = [str(data.get(k) or "") for k in ("doc_id", "title", "text")]
    section = data.get("section", meta.get("section"))
    act = data.get("act", meta.get("act", ""))
    if section is not None:
        fields.append(f"Section {section} {act}")
    return fields


def wrong_citations(cited_sections, retrieved_documents):
    """Return original citations absent from the retrieved IDs/text/metadata.

    Accept document strings, dictionaries, or harness Doc/Hit objects. Bare
    sections may match any act; explicit acts and versions must match. Unparsed
    case IDs match as complete identifiers, never as substrings of longer IDs.
    No I/O, model calls, state changes, or mutation of arguments.
    """
    fields = [field for doc in retrieved_documents for field in _fields(doc)]
    present = set().union(*(_references(field) for field in fields)) if fields else set()
    bad = []
    for citation in cited_sections:
        refs = _references(citation)
        if refs:
            found = all(any(section == ds and (not law or law == dl) and (not date or date == dv)
                            for dl, ds, dv in present) for law, section, date in refs)
        else:
            needle = _text(citation).strip().strip("[]")
            found = bool(needle) and any(re.search(r"(?<![\w@-])" + re.escape(needle) +
                                                  r"(?![\w@-])", _text(field)) for field in fields)
        if not found:
            bad.append(citation)
    return bad
