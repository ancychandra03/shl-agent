"""
Agent orchestration.

The whole service is stateless (per the spec): every call gets the FULL
message history and we recompute everything from scratch. There is no
session store, no cache of "what we asked last time" — that recomputation
is exactly what lets a user say "actually, add personality tests" on turn 5
and have it correctly reinterpreted against everything said in turns 1-4,
without us tracking state ourselves. The LLM call in `_analyze` re-reads
the whole transcript every turn and re-derives the current slot values,
always trusting the MOST RECENT statement of a fact over older ones.

Pipeline per request:
  1. Deterministic guardrail scan (regex) on the latest user turn.
  2. LLM call -> structured analysis of intent + extracted slots.
  3. Turn-cap fail-safe: force a best-effort shortlist rather than asking
     another clarifying question once we're close to the 8-turn cap.
  4. Branch: off_topic / clarify / compare / recommend.
  5. For "recommend": BM25 retrieval + rule-based filters (test type,
     duration, exclusions) -> shortlist -> short LLM-written natural reply.
  6. For "compare": look up the named assessments in the scraped catalog
     and answer ONLY from that data (never the model's prior knowledge).
"""
from app import guardrails, llm_client
from app.prompts import (
    ANALYZE_SYSTEM_PROMPT,
    CLARIFY_FALLBACK_QUESTION,
    COMPARE_SYSTEM_PROMPT,
    OFF_TOPIC_REPLY,
    PUSHBACK_REPLY_SYSTEM_PROMPT,
    RECOMMEND_REPLY_SYSTEM_PROMPT,
)
from app.retrieval import CatalogIndex
from app.schemas import ChatMessage, ChatResponse, Recommendation

MAX_TURNS = 8
FORCE_RECOMMEND_AFTER_TURN = 6  # fail-safe: stop asking, commit to best-effort shortlist


def _format_transcript(messages: list[ChatMessage]) -> str:
    return "\n".join(f"{m.role.upper()}: {m.content}" for m in messages)


def _last_user_text(messages: list[ChatMessage]) -> str:
    for m in reversed(messages):
        if m.role == "user":
            return m.content
    return ""


def _build_retrieval_query(analysis: dict, messages: list[ChatMessage]) -> str:
    parts = [
        analysis.get("role_or_skill_focus") or "",
        analysis.get("seniority") or "",
        analysis.get("other_constraints") or "",
    ]
    # also fold in raw user text — catches things the slot-extractor missed,
    # e.g. a long pasted job description
    parts.extend(m.content for m in messages if m.role == "user")
    return " ".join(p for p in parts if p)


def _duration_minutes(item: dict) -> int | None:
    dur = item.get("duration") or ""
    digits = "".join(c for c in dur if c.isdigit())
    return int(digits) if digits else None


def _to_recommendation(item: dict) -> Recommendation:
    return Recommendation(
        name=item["name"],
        url=item["url"],
        test_type=",".join(item.get("test_type", [])) or "",
    )


def _safe_analyze(transcript: str) -> dict:
    try:
        analysis = llm_client.chat_json(ANALYZE_SYSTEM_PROMPT, transcript)
        analysis.setdefault("intent", "clarify")
        analysis.setdefault("must_include_test_types", [])
        analysis.setdefault("must_exclude_test_types", [])
        analysis.setdefault("compare_targets", [])
        analysis.setdefault("ready_for_shortlist", False)
        analysis.setdefault("deliver_shortlist_this_turn", True)
        analysis.setdefault("user_signals_done", False)
        analysis.setdefault("explicitly_named_assessments", [])
        analysis.setdefault("explicitly_excluded_assessments", [])
        analysis.setdefault("exact_list_only", False)
        return analysis
    except Exception as e:  # noqa: BLE001
        # LLM call failed or returned garbage — fail safe into "clarify"
        # rather than crashing the request or hallucinating a shortlist.
        # Logged loudly rather than swallowed: a silent fallback here looks
        # identical to a genuine "needs clarification" turn from the outside,
        # which made a real failure mode (see below) very hard to diagnose.
        print(f"WARNING: _safe_analyze failed, falling back to clarify: {type(e).__name__}: {e}", flush=True)
        return {
            "intent": "clarify",
            "role_or_skill_focus": None,
            "must_include_test_types": [],
            "must_exclude_test_types": [],
            "compare_targets": [],
            "ready_for_shortlist": False,
            "clarifying_question": None,
        }


def _handle_compare(analysis: dict, index: CatalogIndex) -> ChatResponse:
    targets = analysis.get("compare_targets") or []
    found = []
    missing = []
    for t in targets:
        item = index.find_by_name(t)
        if item:
            found.append(item)
        else:
            missing.append(t)

    if not found:
        return ChatResponse(
            reply=(
                "I couldn't find those assessments in the SHL catalog I have access to, "
                "so I can't give a grounded comparison. Could you confirm the exact "
                "assessment name(s)?"
            ),
            recommendations=[],
            end_of_conversation=False,
        )

    context_lines = []
    for item in found:
        context_lines.append(
            f"- {item['name']} | Test type: {', '.join(item.get('test_type_labels', []))} "
            f"| Duration: {item.get('duration', 'n/a')} | Description: {item.get('description', 'n/a')}"
        )
    if missing:
        context_lines.append(f"(Not found in catalog, do not discuss: {', '.join(missing)})")

    reply = llm_client.safe_chat(
        COMPARE_SYSTEM_PROMPT,
        "\n".join(context_lines),
        fallback="Here's what the catalog says about those assessments — see the details above.",
        temperature=0.2,
    )
    # Real reference conversations show compare turns carry recommendations: null —
    # a comparison is an answer, not a shortlist commitment, even though it's
    # grounded in catalog records internally.
    return ChatResponse(
        reply=reply.strip(),
        recommendations=[],
        end_of_conversation=False,
    )


def _handle_recommend(analysis: dict, messages: list[ChatMessage], index: CatalogIndex) -> ChatResponse:
    user_done = bool(analysis.get("user_signals_done", False))

    # Hard rule, not left to the LLM's judgment: a turn where the user signals
    # satisfaction/closure ALWAYS re-affirms the current shortlist alongside
    # end_of_conversation=True — confirmed against every one of the 10 real
    # reference conversations, which all re-emit the (often unchanged)
    # shortlist on the closing turn rather than going silent. Without this
    # override, the LLM sometimes reasons "nothing new to add" on a pure
    # confirmation message ("thanks, that works") and incorrectly treats it
    # like a pushback/no-op turn, which is what was tanking recall on every
    # trace's scored final turn.
    deliver_shortlist = analysis.get("deliver_shortlist_this_turn", True) or user_done

    # Some "recommend"-intent turns are genuine pushback/explanation, not a
    # new or updated shortlist — e.g. the user asks to swap an item for a
    # shorter alternative and none exists. Real reference conversations show
    # these turns carry recommendations: null; only skip re-emitting a
    # shortlist for THIS specific case, never for a confirmation turn (see
    # override above).
    if not deliver_shortlist:
        transcript_tail = _format_transcript(messages[-4:])
        reply = llm_client.safe_chat(
            PUSHBACK_REPLY_SYSTEM_PROMPT,
            transcript_tail,
            fallback="I'm not able to make that specific change — the current shortlist still stands.",
            temperature=0.3,
        )
        return ChatResponse(reply=reply.strip(), recommendations=[], end_of_conversation=user_done)

    query = _build_retrieval_query(analysis, messages)
    include_filter = set(analysis.get("must_include_test_types") or [])
    exclude_filter = set(analysis.get("must_exclude_test_types") or [])
    max_duration = analysis.get("max_duration_minutes")

    hits = index.search(query, top_k=25, test_type_filter=include_filter or None)

    if exclude_filter:
        hits = [h for h in hits if not (set(h.get("test_type", [])) & exclude_filter)]
    if max_duration:
        filtered = [h for h in hits if (d := _duration_minutes(h)) is None or d <= max_duration]
        if filtered:
            hits = filtered  # only apply if it doesn't wipe out every candidate

    # Name-level exclusion: a user naming a specific product to drop ("Drop
    # the OPQ") must never see that product again, even if it's otherwise a
    # strong keyword match — this is separate from must_exclude_test_types
    # (category-level, e.g. "no personality tests") and BM25 alone can't
    # honor it, since dropping an item doesn't change what the retrieval
    # query looks like.
    excluded_names = set()
    for name in analysis.get("explicitly_excluded_assessments") or []:
        found = index.find_by_name(name)
        if found:
            excluded_names.add(found["name"])
    if excluded_names:
        hits = [h for h in hits if h["name"] not in excluded_names]

    if not hits:
        # fail-safe: never return an empty shortlist once we've committed to
        # "recommend" — fall back to an unfiltered search so we still honor
        # the 1-10 item contract.
        hits = index.search(query, top_k=10) or index.items[:5]
        hits = [h for h in hits if h["name"] not in excluded_names]

    shortlist = hits[:10] if len(hits) >= 1 else hits
    shortlist = shortlist[: max(1, min(10, len(shortlist)))]

    # Name-level inclusion: force any explicitly named assessment into the
    # final shortlist even if BM25 didn't rank it highly enough to make the
    # cut on its own — the user naming an exact product is a stronger signal
    # than keyword overlap.
    named = analysis.get("explicitly_named_assessments") or []
    if named:
        existing_names = {item["name"] for item in shortlist}
        forced = []
        for name in named:
            found = index.find_by_name(name)
            if found and found["name"] not in existing_names and found["name"] not in excluded_names:
                forced.append(found)
                existing_names.add(found["name"])
        if forced:
            shortlist = (forced + shortlist)[:10]

    # User stated a complete, exhaustive final list by name — honor it
    # exactly rather than padding with additional BM25 matches.
    if analysis.get("exact_list_only") and named:
        exact_items = []
        for name in named:
            found = index.find_by_name(name)
            if found and found["name"] not in excluded_names:
                exact_items.append(found)
        if exact_items:
            shortlist = exact_items

    reply_context = (
        f"User need: {analysis.get('role_or_skill_focus')}, seniority: {analysis.get('seniority')}\n"
        f"Shortlist: {[item['name'] for item in shortlist]}"
    )
    reply = llm_client.safe_chat(
        RECOMMEND_REPLY_SYSTEM_PROMPT,
        reply_context,
        fallback=f"Here are {len(shortlist)} assessments that fit what you're looking for.",
        temperature=0.3,
    )

    return ChatResponse(
        reply=reply.strip(),
        recommendations=[_to_recommendation(item) for item in shortlist],
        # end_of_conversation reflects the USER's satisfaction signal, not
        # merely that a shortlist was produced — confirmed against reference
        # conversations, where a shortlist is often given and then refined
        # across several more turns before the user actually signs off.
        end_of_conversation=user_done,
    )


def handle_chat(messages: list[ChatMessage], index: CatalogIndex) -> ChatResponse:
    if not messages:
        return ChatResponse(reply=CLARIFY_FALLBACK_QUESTION, recommendations=[], end_of_conversation=False)

    last_user = _last_user_text(messages)

    # 1. Deterministic guardrail net (defense in depth, see guardrails.py)
    if last_user and guardrails.looks_out_of_scope(last_user):
        return ChatResponse(reply=OFF_TOPIC_REPLY, recommendations=[], end_of_conversation=False)

    transcript = _format_transcript(messages)
    analysis = _safe_analyze(transcript)
    print(f"DEBUG analysis for {last_user[:60]!r}: {analysis}", flush=True)
    intent = analysis.get("intent", "clarify")

    # 2. Turn-cap fail-safe: don't keep asking clarifying questions forever —
    #    the evaluator caps conversations at 8 turns, so near the cap we must
    #    commit to a best-effort shortlist even with incomplete information.
    turn_count = len(messages)
    if intent == "clarify" and turn_count >= FORCE_RECOMMEND_AFTER_TURN:
        intent = "recommend"
        analysis.setdefault("role_or_skill_focus", last_user)

    if intent == "off_topic":
        return ChatResponse(reply=OFF_TOPIC_REPLY, recommendations=[], end_of_conversation=False)

    if intent == "compare":
        return _handle_compare(analysis, index)

    if intent == "clarify":
        question = analysis.get("clarifying_question") or CLARIFY_FALLBACK_QUESTION
        return ChatResponse(reply=question, recommendations=[], end_of_conversation=False)

    # intent == "recommend" (includes refinements of an existing shortlist)
    return _handle_recommend(analysis, messages, index)