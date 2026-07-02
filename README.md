# SHL Assessment Recommender — Starter Implementation

A conversational agent that recommends SHL Individual Test Solutions through
dialogue, built for the SHL Labs AI Intern take-home. This has been updated
against the **real dataset links** and **real sample conversations** —
not guesses — so treat this as a working baseline to iterate on, not a
finished submission.

## What's in here

```
app/                  FastAPI service (the actual deliverable)
  main.py             /health and /chat endpoints
  agent.py            orchestration: guardrails -> analyze -> branch -> respond
  llm_client.py        thin OpenAI-compatible LLM wrapper (Groq by default)
  retrieval.py         BM25 search over the catalog
  guardrails.py        regex-based defense-in-depth for off-topic/injection
  prompts.py            all system prompts, in one place
  schemas.py             pydantic models matching the spec exactly
scraper/
  build_catalog.py    PRIMARY: converts SHL's own catalog JSON (see below)
  scrape_catalog.py    FALLBACK: Playwright scraper, only if the JSON endpoint disappears
data/
  catalog.json          the real catalog, 377 assessments, already built
tests/
  trace_parser.py       parses the real .md sample-conversation format
  replay_traces.py      PRIMARY eval: replays real traces, diffs vs gold output
  behavior_probes.py    binary pass/fail checks (off-topic refusal, schema, etc.)
  traces/                the 10 real sample conversations (C1.md ... C10.md)
Dockerfile, render.yaml Deployment config for Render's free tier
requirements.txt, .env.example
```

## The catalog: use the JSON, not a scraper

The assignment PDF's catalog link just says "Link" with the URL stripped by
PDF parsing — the actual URL, which you provided, is:

```
https://tcp-us-prod-rnd.shl.com/voiceRater/shl-ai-hiring/shl_product_catalog.json
```

This is SHL's own structured catalog data, **already scoped to Individual
Test Solutions** (377 items, no job-family "Solution" bundles need to be
filtered out), with clean fields: `name`, `link`, `job_levels`, `languages`,
`duration`, `remote`, `adaptive`, `description`, and `keys` (the test-type
labels — SHL calls the single-letter codes P/K/A/etc. in their own reference
conversations, so `build_catalog.py` maps label text back to the letter code
for the `test_type` field the response schema needs).

```bash
cd scraper
python build_catalog.py --out ../data/catalog.json
```

One quirk worth knowing for your interview: the raw JSON has a few
unescaped control characters in free-text description fields, which trips
strict JSON parsing — `build_catalog.py` parses with `strict=False` to
handle it, same fix you'd reach for with `JSON.parse` + a reviver in JS.

I initially built a Playwright-based scraper (`scrape_catalog.py`) before
finding this endpoint, back when I only had the word "Link" to go on — kept
it in as a documented fallback in case the JSON endpoint moves before you
submit, but you shouldn't need it.

## The traces: real reference conversations, not personas to simulate

The second link you provided (`sample_conversations.zip`) is **not**
persona+fact-set data for an LLM to role-play against — it's 10 fully
scripted conversations (`C1.md` ... `C10.md`) showing SHL's own reference
agent's exact replies, recommendation tables, and `end_of_conversation`
flags turn by turn. That's actually easier to test against: `replay_traces.py`
replays the literal user messages from each file through your `/chat`
endpoint in order and diffs your recommendations against the gold table at
each turn — no LLM needed to simulate a user, no randomness in the eval
itself.

```bash
python tests/replay_traces.py --url http://localhost:8000 --traces-dir tests/traces --verbose
```

**Two real behavioral corrections I made after reading all 10 traces** —
these were wrong in my first pass and are worth understanding for your
interview, since the assignment explicitly warns against building something
you can't defend:

1. **`end_of_conversation` is NOT "true whenever a shortlist is given."**
   Traces C1, C2, C4, C6, C8, C10 all show a shortlist delivered on one turn
   with `end_of_conversation: false`, followed by further refinement, and
   only flip to `true` on a LATER turn where the user explicitly signals
   satisfaction ("Confirmed", "That works, thanks", "That covers it",
   "Perfect, that's what we need"). The agent now extracts a
   `user_signals_done` flag from the conversation and only ends on that,
   never merely because it produced a table.
2. **A "recommend"-intent turn doesn't always re-emit a table.** C10 turn 2
   shows the user asking to swap an assessment for a shorter one; the gold
   agent explains no shorter alternative exists and returns
   `recommendations: null` that turn — no table, because nothing changed.
   The agent now has a `deliver_shortlist_this_turn` flag for exactly this
   case (see `PUSHBACK_REPLY_SYSTEM_PROMPT` in `prompts.py`).
3. **Worth knowing but NOT "fixed" — an inconsistency in the gold data
   itself:** compare-type questions get `recommendations: null` in 2 of 3
   examples (C6 turn 2, C3 turn 4) but the existing table is repeated
   unchanged in the third (C5 turn 2). I went with the majority pattern
   (compare always returns empty `recommendations`) and documented this as
   a judgment call in `APPROACH.md` rather than chase 100% consistency with
   data that isn't internally consistent — call this out explicitly if
   asked in your interview; it's a good example of the kind of ambiguity
   the assignment says to expect ("a non-deterministic conversation
   shouldn't make the system fall apart").

I validated the full pipeline (parsing all 10 real traces, hitting a live
`/chat`, scoring recall, writing results) runs cleanly end to end — I don't
have a real LLM key in my environment to give you real recall numbers, so
**your first real task is running `replay_traces.py` yourself once you have
a Groq key** and reading `tests/trace_replay_results.json` to see exactly
which turns miss and why.

## Running locally

```bash
python -m venv venv && source venv/bin/activate   # or your preferred env tool
pip install -r requirements.txt

cp .env.example .env
# edit .env: get a free key at https://console.groq.com/keys and paste it in
export $(cat .env | xargs)   # or use python-dotenv / your shell's env loading

uvicorn app.main:app --reload --port 8000
```

```bash
curl http://localhost:8000/health

curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"messages": [{"role": "user", "content": "Hiring a Java developer who works with stakeholders"}]}'
```

## Testing

```bash
python tests/behavior_probes.py --url http://localhost:8000
python tests/replay_traces.py --url http://localhost:8000 --traces-dir tests/traces --verbose
```

## Deploying (free tier)

**Render** (what `render.yaml` targets):
1. Push this repo to GitHub.
2. New Web Service on [render.com](https://render.com) → connect the repo →
   it picks up `render.yaml` automatically (Docker environment).
3. Set the `LLM_API_KEY` env var in the Render dashboard.
4. First `/health` call after a cold start can take up to ~60s on the free
   tier — the assignment gives you 2 minutes for that, but hit `/health`
   yourself once after deploying, before submitting.

Fly.io, Railway, and Hugging Face Spaces (Docker SDK) all work the same way
with this Dockerfile.

## Design decisions worth knowing before your interview

- **Retrieval is BM25, not embeddings.** 377 items, keyword-dense text
  (product names, skill names). No model download → fast cold starts on a
  free tier, comfortably inside the 30s per-call timeout. `retrieval.py`
  documents how to swap in embeddings later without touching the rest of
  the app.
- **Stateless by recomputation, not by discarding context.** Every `/chat`
  call re-analyzes the *entire* message history with one LLM call
  (`agent._safe_analyze`), always trusting the most recent statement of a
  fact over older ones — this is what makes "actually, add personality
  tests" work correctly with zero session store.
- **`end_of_conversation` tracks user satisfaction, not shortlist
  delivery** — see the trace corrections above. This was wrong in my first
  draft; the real data caught it.
- **A recommend turn can be "no change."** Pushback/explanation turns
  (`deliver_shortlist_this_turn: false`) return `recommendations: []`
  without re-deriving or repeating a shortlist — also caught from real
  trace data (C10 turn 2).
- **Compare never returns recommendations** — matches the majority pattern
  in real traces (2 of 3), documented as a judgment call against
  inconsistent gold data (the third example).
- **Turn-cap fail-safe.** If the agent is still asking clarifying questions
  by turn 6 of 8, it forces itself into "recommend" mode with whatever it
  has, so a conversation can't run out the clock with zero shortlist ever
  delivered.
- **Guardrails are two layers.** A cheap regex net (`guardrails.py`) catches
  loud prompt-injection/legal-advice/off-topic patterns for $0 in tokens,
  on top of (not instead of) an LLM-side instruction to do the same. Real
  trace C7 turn 3 is a good test case — a legal/compliance question
  (HIPAA) embedded mid-conversation, correctly getting
  `recommendations: null` without derailing the rest of the conversation.
- **Compare is grounded by construction.** The compare handler looks up
  named assessments in the actual catalog and puts only that text in the
  LLM's context — it structurally cannot draw on the model's prior
  knowledge of what "OPQ" is.

## Known limitations / what I'd do with more time

- No LLM re-ranking after BM25 retrieval — the retrieval numbers from
  `replay_traces.py` will tell you whether this is worth adding; if BM25
  alone gets most items in the top 10 but not the top-ranked few, a
  re-rank pass is the highest-leverage next step.
- No caching/rate-limiting on LLM calls (2 per `/chat` turn: analyze +
  reply-write, occasionally 3 for compare). Fine for eval traffic.
- The C5-vs-C6/C3 compare inconsistency (above) means whichever way you
  resolve it, some fraction of compare-turn probes may not match gold
  exactly — that's a property of the data, not obviously a bug in either
  direction, and worth naming rather than hiding if it comes up.
