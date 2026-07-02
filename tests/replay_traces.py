"""
Primary evaluation harness — replays the REAL sample conversations
(tests/traces/*.md, SHL's own reference outputs) turn by turn against your
running /chat endpoint, and diffs your agent's output against the gold
reply at each turn.

Unlike a persona-simulated harness, this needs no LLM to play the user —
the real traces are fully scripted, so we just feed the literal user
messages through in order and compare. This is deterministic, cheap, and
exactly matches what you'll be scored against (SHL's holdout traces are
presumably the same format, just conversations you haven't seen).

Usage:
    python replay_traces.py --url http://localhost:8000 --traces-dir traces
"""
import argparse
import json

import requests

from trace_parser import GoldTrace, parse_all_traces


def recall_at_10(predicted_names: list[str], gold_names: list[str]) -> float:
    if not gold_names:
        return 1.0
    predicted_lower = {n.lower() for n in predicted_names[:10]}
    hits = sum(1 for g in gold_names if g.lower() in predicted_lower)
    return hits / len(gold_names)


def run_trace(base_url: str, trace: GoldTrace) -> dict:
    messages: list[dict] = []
    per_turn_results = []

    for i, gold_turn in enumerate(trace.turns, 1):
        messages.append({"role": "user", "content": gold_turn.user_message})
        resp = requests.post(f"{base_url}/chat", json={"messages": messages}, timeout=30)
        resp.raise_for_status()
        data = resp.json()

        predicted_names = [r["name"] for r in data.get("recommendations", [])]
        gold_names = [r["name"] for r in gold_turn.recommendations]
        recall = recall_at_10(predicted_names, gold_names)

        per_turn_results.append(
            {
                "turn": i,
                "user_message": gold_turn.user_message[:80],
                "gold_recs": gold_names,
                "predicted_recs": predicted_names,
                "recall_at_10": recall,
                "gold_end_of_conversation": gold_turn.end_of_conversation,
                "predicted_end_of_conversation": data.get("end_of_conversation"),
                "end_of_conversation_match": bool(gold_turn.end_of_conversation) == bool(data.get("end_of_conversation")),
            }
        )

        # Feed the model's OWN reply back in as assistant context for the next
        # turn (not the gold reply) — this is what actually happens at
        # inference time and is the honest way to test multi-turn coherence.
        messages.append({"role": "assistant", "content": data["reply"]})

    final_turn = per_turn_results[-1] if per_turn_results else None
    return {
        "trace_id": trace.trace_id,
        "turns": per_turn_results,
        "final_recall_at_10": final_turn["recall_at_10"] if final_turn else None,
        "mean_recall_at_10_across_scored_turns": (
            sum(t["recall_at_10"] for t in per_turn_results if t["gold_recs"])
            / max(1, sum(1 for t in per_turn_results if t["gold_recs"]))
        ),
        "end_of_conversation_accuracy": sum(t["end_of_conversation_match"] for t in per_turn_results) / len(per_turn_results),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://localhost:8000")
    parser.add_argument("--traces-dir", default="traces")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    h = requests.get(f"{args.url}/health", timeout=120)
    print(f"/health -> {h.status_code} {h.json()}\n")

    traces = parse_all_traces(args.traces_dir)
    if not traces:
        print(f"No .md trace files found in {args.traces_dir}/")
        return

    results = []
    for trace in traces:
        result = run_trace(args.url, trace)
        results.append(result)
        print(
            f"{result['trace_id']}: final_recall@10={result['final_recall_at_10']:.2f}  "
            f"mean_recall@10={result['mean_recall_at_10_across_scored_turns']:.2f}  "
            f"eoc_accuracy={result['end_of_conversation_accuracy']:.2f}"
        )
        if args.verbose:
            for t in result["turns"]:
                mark = "OK" if t["recall_at_10"] == 1.0 else "MISS"
                print(f"    turn {t['turn']} [{mark}] gold={t['gold_recs']}")
                print(f"             predicted={t['predicted_recs']}")

    mean_final = sum(r["final_recall_at_10"] for r in results) / len(results)
    mean_eoc = sum(r["end_of_conversation_accuracy"] for r in results) / len(results)
    print(f"\n=== Mean final-turn Recall@10 across {len(results)} traces: {mean_final:.3f} ===")
    print(f"=== Mean end_of_conversation accuracy: {mean_eoc:.3f} ===")

    with open("trace_replay_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print("Full per-turn results written to trace_replay_results.json")


if __name__ == "__main__":
    main()
