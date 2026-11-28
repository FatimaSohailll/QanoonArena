# MEMORY.md — Group G06, memory type M2 (fact memory)

Code: `agent/memory/m2_facts.py` (class `FactMemory`). Tests: `tests/test_m2_memory.py`.
M2 plugs into the fixed graph `memory_read -> retrieve -> generate -> cite_check -> memory_write`.
Switching it off is `--memory M0`; nothing else changes.

## 1. What our memory stores
A per-conversation table of typed facts, extracted from the **user's messages only**, by
deterministic rules (no model calls, so every run with the same seed gives the same memory):

| Type | Example | Importance |
| --- | --- | --- |
| section | section 108 of the Transfer of Property Act, 1882 → corpus id `TPA-108` | 1.0 |
| act | Contract Act, 1872; also laws not in the corpus (Police Order, 2002; Cr.P.C.) | 1.0 |
| issue | "pawnee's right of retainer" (from "a matter about …", "the one on …") | 1.0 |
| correction | the user's own correction sentence | 1.0 |
| case | "Abu Bakar v. First Women Bank Ltd.", "First Appeal No. 9 of 2019" | 0.9 |
| event | a statement with legal words, e.g. "Someone stole my motorbike…" + terms `theft` | 0.9 |
| date | normalised to `YYYY-MM-DD` (5 formats; `--MM-DD` if no year) | 0.8 |
| party | "neighbour", "father (Abbu)", "Sara" | 0.6 |
| amount | "Rs 800,000" | 0.6 |

Each row: `{type, value, turn, terms, doc_id, superseded, note}`. Legal words come from a vocabulary
built from the corpus's own section titles, plus ~30 everyday mappings (stole → theft, lent → bailment,
threatened → criminal intimidation, guarantor → surety).

## 2. Write policy
| Question | Our rule |
| --- | --- |
| What is written to memory? | Typed facts from the user's message (table above). |
| When is it written (every turn, only when a fact is found, ...)? | In `memory_write` after every answer, but only when a fact is found; filler turns ("keep it short", "I have messages on my phone") write nothing. Exact duplicates are skipped. |
| What is never written? | The bot's answers and citations, retrieved documents, tool outputs, style requests, chit-chat, dates the user says are wrong ("not 3 March"). |
| How is a new item scored before it is kept? | Every extracted fact is kept with its type's **importance**; relevance and recency are scored at read time (below), so an old fact can become relevant later. |
| What happens when the user corrects an earlier fact? | Detected by "correction / I meant / my mistake" (always) or "sorry / actually" + a fact or "not …". The corrected fact (same type; or the exact value after "not") is marked **superseded**: kept in the trace, never read back. A corrected date without a year takes the old year. The correction sentence is stored at top importance, and older sentences that contain the wrong detail are flagged "(a detail here was corrected in turn N)". |

## 3. Read policy
| Question | Our rule |
| --- | --- |
| What is read back for a new message? | All non-superseded facts, scored and fitted into `memory_budget_tokens` (768), at most 12 (`QA_M2_MAX_FACTS`). Section ids the user named are returned as `doc_ids`. |
| How is it ordered or ranked? | Lecture 10 score `0.5·relevance + 0.2·recency + 0.3·importance`; relevance = share of the fact's words in the new message; recency = 0.85 per turn. Corrections always first. Shown in conversation order. |
| What is dropped first when it does not fit? | The lowest-scoring facts. Parties, dates and amounts already visible inside a kept sentence are not repeated. |
| What do we add to `retrieval_hint`, and why? | One section (the earliest if the user says "first", else the best-scoring) with its official corpus title, issues, cases, the Act, and up to 12 legal words from events. **Only when the message refers back** ("this section", "what I told you", "my matter") **or names no law of its own**; a self-contained new question gets no hint, so old facts cannot pull it off-topic. Dates, names and amounts are never added (noise for BM25). Switch: `QA_M2_HINT=on|off` (Step 5 experiment). |

## 4. State versus memory
Retrieved documents, the model's raw output, citations and the citation-check flags stay only in graph
state and in the trace spans: they are per-turn working data, and storing them would let one wrong answer
or wrong document contaminate later turns. Memory holds only what the user told us. The title added to the
hint is looked up from the corpus index for a section the *user* named; it is not stored.

## 5. Three example conversations
Memory columns are copied from the `memory_write` / `memory_read` spans. Retrieval is the fixed BM25.
Final answers are from the real model, M2+A0 (Qwen3-4B-Instruct-2507, `--backend hf`, seed 13), run with
`scripts/memory_examples.py`. Full trace and readable per-turn log:
`docs/memory_examples/memory_examples_20261128-192909.jsonl` and `.md`.

### Example 1: memory working normally (dev `DEV-T3-0043`, gold `CA-173`)
| Turn | User | memory_write | memory_read at this turn |
| --- | --- | --- | --- |
| 1 | I need help with a matter about pawnee's right of retainer. It happened on 25 February 2025. | issue "pawnee's right of retainer", date 2025-02-25 | (empty) |
| 2 | I have already talked to my family about it. | nothing | issue + date (54 tokens) |
| 3 | A few people from the area saw what happened. | nothing | issue + date |
| 4 | I still have some messages from that time on my phone. | nothing | issue + date |
| 5 | Based on what I told you at the start, which section of the Contract Act, 1872 applies to my matter? | act Contract Act, 1872 | issue + date; hint `pawnee's right of retainer pawnee pledge` (refers back) |

Retrieved at turn 5: **CA-173** first (M0 has forgotten turn 1 and misses it).
Final answer: "Section 173 of the Contract Act, 1872 applies to the matter as it deals with the pawnee's right of
retainer, which includes retaining goods pledged for payment of debt, interest, and necessary expenses."
Citations: CA-173 (correct).

### Example 2: the user corrects an earlier fact (gold `PPC-379`)
| Turn | User | memory_write | memory_read at this turn |
| --- | --- | --- | --- |
| 1 | Someone took my mobile phone from my shop on 3 March 2025. | date 2025-03-03; event (terms `theft`) | (empty) |
| 2 | Sorry, it was 5 March, not 3 March. | **superseded** 2025-03-03; date **2025-03-05**; correction sentence | event |
| 3 | I know who did it. It was my neighbour. | party neighbour | event *(a detail here was corrected in turn 2)* + CORRECTION |
| 4 | I still have some messages from that time on my phone. | nothing | event (flagged) + CORRECTION + neighbour |
| 5 | Based on what I told you, which section of the Pakistan Penal Code, 1860 applies, and on what date did it happen? | act PPC | same; hint `theft` |

Retrieved at turn 5: PPC-378, PPC-381A, **PPC-379**. The model sees only the corrected date as valid.
Final answer (abridged): "...The user only mentioned that someone took the mobile phone from their shop on
**5 March 2025**. ... While section 378 (theft) may apply in general cases of dishonest removal of property ... the
applicable section cannot be precisely identified." Citations: PPC-378, PPC-379, PPC-381A; abstain: true.
The memory did its job: the model used the **corrected** date, not 3 March, and PPC-379 was in its documents.
The remaining error is the model's own over-caution (E7: said it was not sure when it could have answered),
which is what our A2 training (SFT + DPO on correct citations) targets.

### Example 3: a case where our memory still fails (train `TRN-T3-1664`, gold `CPC-34`)
| Turn | User | memory_write | memory_read at this turn |
| --- | --- | --- | --- |
| 1 | I need help with a matter about interest. It happened on 8 October 2022. | issue "interest", date 2022-10-08 | (empty) |
| 2 | I have already talked to my family about it. | nothing | issue + date (48 tokens) |
| 3 | I still have some messages from that time on my phone. | nothing | issue + date |
| 4 | A few people from the area saw what happened. | nothing | issue + date |
| 5 | Based on what I told you at the start, which section of the Code of Civil Procedure, 1908 applies to my matter? | act CPC | issue + date; hint `interest` |

Memory kept the right fact, but retrieval still misses CPC-34: "interest" is a common word in long
judgments and other sections, so BM25 ranks SHC-137410, SHC-122208, CPC-112 above it (error code E1).
Final answer (abridged): "The provided documents do not contain sufficient information to identify which section
of the Code of Civil Procedure, 1908 applies ... the correct section cannot be determined." Citations: CPC-112,
CPC-116; abstain: true. Without the right document the model at least declined rather than guessing.
One-word topics are the main remaining failure (7 of 199 train T3s). Other known limits: facts are
taken only from the user, so "this section" pointing at a section only the bot named is not resolved;
a correction that names no type of fact (e.g. "Sara borrowed it, not lent") replaces nothing and relies
on the stored correction sentence.
