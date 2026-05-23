# FAILURES.md
> What broke during development and how it was fixed.
> This is the section most candidates skip and most senior engineers read first.

---

## 1. Parent-child retrieval causing context bloat
**Problem:** Fetching parent chunks for every retrieved child chunk inflated context windows from ~2k to ~8k tokens per query, increasing cost 4x and pushing responses past the LLM's quality threshold.

**Fix:** Added a deduplication step - if two child chunks share the same parent, fetch the parent only once. Also capped parent fetch at top-3 ranked chunks instead of all top-k.

**Lesson:** Parent-child retrieval is powerful but needs explicit token budgeting.

---

## 2. HyDE + multi-query together hurt precision on keyword-heavy queries
**Problem:** On queries like "CVE-2024-1234 exploit details", HyDE generated a hallucinated document that steered embedding retrieval away from the exact CVE entry, while multi-query expansion added noise.

**Fix:** Added a query classifier that detects keyword-heavy queries (entity-like patterns, CVE IDs, exact names) and bypasses HyDE for those cases. Multi-query still runs but with a tighter expansion prompt.

**Lesson:** Query enhancement techniques are not universally beneficial. Measure per query type.

---

## 3. BM25 over-indexing on document headers
**Problem:** PostgreSQL full-text search was ranking chunks that contained repeated section headers (e.g., "Executive Summary", "Threat Analysis") above semantically relevant content.

**Fix:** Stripped headers and boilerplate during chunking. Added a stop-phrase list for common document structure terms.

**Lesson:** Garbage in, garbage out. Preprocessing quality directly impacts BM25 performance.

---

## 4. NLI faithfulness check producing false refusals on numeric answers
**Problem:** Short factual answers ("The attack occurred in Q3 2023") were scoring low on faithfulness because the span-matching approach required 4-word windows and short sentences had no matchable windows.

**Fix:** Added a special case: answers under 30 words skip span matching and go directly to confidence-threshold-only guard.

**Lesson:** Faithfulness heuristics need edge-case handling. Log every refusal decision.

---

## 5. Qdrant HNSW index not built until first query
**Problem:** First query after ingestion was consistently 10–15x slower because Qdrant builds the HNSW index lazily.

**Fix:** Added `optimize_index()` call at end of ingestion script to force index building before the pipeline goes live.

**Lesson:** Know your vector store's indexing lifecycle. Always warm up after bulk ingest.

---

*Ongoing - updated as new issues are discovered.*
