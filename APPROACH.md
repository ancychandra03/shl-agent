# Approach Document — SHL Assessment Recommender

## System overview

A stateless FastAPI service. Every `/chat` call re-analyzes the full message
history with one LLM call to classify intent (clarify / recommend / compare
/ off-topic) and extract slots (role, seniority, required/excluded test
types, duration cap, explicitly named assessments to include/exclude, and
whether the user is stating an exhaustive final list). Recommendations come
from BM25 retrieval over SHL's own catalog JSON (377 Individual Test
Solutions). Comparisons are answered strictly from the scraped record of
the named assessments, not the model's general knowledge.

## Catalog data source

The assignment's catalog link resolved to
`https://tcp-us-prod-rnd.shl.com/voiceRater/shl-ai-hiring/shl_product_catalog.json`
— SHL's own structured export, already scoped to Individual Test Solutions
(377 items). This meant no scraping was needed for the catalog itself;
`scraper/build_catalog.py` fetches and reshapes it, including handling
unescaped control characters in some description fields that trip strict
JSON parsing. I built a Playwright-based scraper first (kept as a
documented fallback) before finding this endpoint, after confirming the
live catalog page is JS-rendered and blocked by SHL's CDN from
non-residential IPs.

## Retrieval

**Choice: BM25 (`rank-bm25`) over embeddings.** The catalog is small
(377 items) and the retrieval-relevant text is short and keyword-dense
(product names, skill names, job-level tags) — a regime where lexical
search is competitive with embeddings, and far cheaper to deploy: no model
download, so cold starts on a free hosting tier stay fast, and every
`/chat` call comfortably clears the 30-second evaluator timeout. Filters
(test-type include/exclude, max duration, named include/exclude) are
applied after retrieval as hard rules, not folded into ranking, so they're
auditable and can't be silently ignored by the LLM.

## Agent design

One LLM classification call per turn, informed by the full transcript so
corrections ("actually, add personality tests") are resolved by trusting
the most recent statement of any fact. Four intents: clarify, recommend
(covers first shortlists and refinements), compare, off_topic.

Two guardrail layers: a cheap regex net that runs before any LLM call
(catches loud prompt-injection/legal-advice/off-topic patterns for $0 in
tokens), plus an LLM-side instruction to flag the same category as backup.

A turn-cap fail-safe forces the agent into "recommend" by turn 6 of 8 even
with incomplete info, so a conversation can't run out the clock with zero
shortlist ever delivered.

## Corrections made after reading the 10 real reference conversations

I initially built and tested this system before being given SHL's real
sample conversations (`tests/traces/*.md` — 10 fully scripted conversations
with SHL's own exact reference outputs, not persona+fact-sets for
simulation). Reading them end-to-end surfaced concrete, fixable bugs my
initial design got wrong:

1. **`end_of_conversation` was wrong.** My first draft set it `true`
   whenever a shortlist was delivered. The real data shows 6 of 10
   conversations deliver a shortlist and continue refining for several more
   turns, only ending when the user explicitly signals closure
   ("Confirmed," "That works, thanks"). Fixed by extracting a
   `user_signals_done` flag from the latest user message specifically.
2. **A confirmation turn must still re-affirm the shortlist.** The most
   costly bug: my `deliver_shortlist_this_turn` flag (added to handle
   legitimate "no change" turns, e.g. declining an infeasible swap) was
   also firing on plain confirmations like "That's good" — the LLM
   reasoned "nothing new to add" and returned an empty shortlist on exactly
   the turn the evaluator scores. Fixed with a hard rule: `user_signals_done
   == true` always forces shortlist delivery, regardless of the LLM's own
   judgment on that flag. This one fix took final-turn Recall@10 from
   0.099 to 0.306 in a controlled before/after test.
3. **Name-level include/exclude wasn't handled at all.** A user saying
   "Drop the OPQ. Final list: Verify G+ and Graduate Scenarios" names exact
   products — but my retrieval only filtered by test-type category. Added
   `explicitly_named_assessments`, `explicitly_excluded_assessments`, and
   `exact_list_only` fields so named items are force-included/excluded by
   catalog lookup rather than left to keyword search.
4. **Compare turns return empty `recommendations`** (2 of 3 real compare
   turns show `recommendations: null`; the third re-shows an unchanged
   table). I picked the majority pattern and treated the outlier as
   inconsistency in the reference data rather than chasing 100% replication
   of self-inconsistent gold output.
5. **The clarify threshold was too conservative.** My first prompt asked a
   clarifying question whenever seniority was unstated; several real
   conversations recommend directly off just a named role/team/goal. Loosened
   the prompt to only clarify on genuinely vague requests ("I need an
   assessment").

## Evaluation approach

- `tests/behavior_probes.py` — binary checks: no recommendation on a vague
  turn 1, off-topic refusal, legal-advice refusal, prompt-injection
  resistance, catalog-only URLs, schema compliance, refinement honoring.
- `tests/replay_traces.py` — replays the 10 real reference conversations
  turn-by-turn (literal user messages, not simulated) against a live
  `/chat`, and diffs recommendations against SHL's gold output at each
  turn. Deterministic on the "user" side since the traces are fully
  scripted.
- **Measured result (clean run, before item 3/5 above): mean final-turn
  Recall@10 = 0.306, end_of_conversation accuracy = 0.894** (up from 0.099
  before the confirmation-turn fix). Fixes 3 and 5 were made afterward and
  individually verified against their specific failing traces (confirmed
  fixed via targeted single-turn requests), but a second full 10-trace
  run wasn't completed before submission due to hitting Groq's free-tier
  daily token limit during iteration — noted here rather than reporting an
  unverified number.

## What didn't work / iteration notes

- Groq's strict `response_format: json_object` mode caused frequent silent
  400 failures with `openai/gpt-oss-20b` specifically — a known issue where
  "reasoning" models spend tokens on an internal pass before the final
  JSON, tripping Groq's server-side schema validator. Switched to prompting
  for plain JSON plus regex-based extraction, which is also more portable
  across providers/models generally.
- BM25 retrieval sometimes surfaces closely-related but wrong catalog
  variants (e.g. picking "Verify G+ - Ability Test Report" over "SHL Verify
  Interactive G+" for a short reference like "Verify G+") — a known,
  accepted limitation rather than something I chased to 100%, given time
  constraints and diminishing returns on that specific case.
- Hit Groq's free-tier daily token cap (100K–200K tokens/day depending on
  model) multiple times during iteration, since each `/chat` turn makes
  2-3 LLM calls and a full 10-trace replay run alone is 100+ calls. Worth
  knowing for anyone extending this: a production version should add
  retry/backoff and consider consolidating the analyze+reply calls into one
  to roughly halve per-turn token usage.

## AI tool usage disclosure

Built this with Claude as an agentic coding assistant across
the full stack: retrieval, prompts, guardrails, deployment
config, and test harnesses. I directed the debugging process end-to-end. I 
diagnosed the bug from the logs and asked improvement suggestions from AI. There problems like the Groq JSON-mode incompatibility,
and the rate-limit issues which were shown in the terminal logs and which i prompted for new model suggestions. I moved forward in the project with Claude implementing the fixes I specified and making improvements.

## Stack

FastAPI, `rank-bm25`, Playwright (scraping fallback only), Groq's free LLM
tier (`openai/gpt-oss-20b`) via an OpenAI-compatible client. Deployed on
Render's free Docker tier.