import json

with open("trace_replay_results.json", "r", encoding="utf-8") as f:
    results = json.load(f)

for trace in results:
    print(f"\n=== {trace['trace_id']} (final recall: {trace['final_recall_at_10']:.2f}) ===")
    for turn in trace["turns"]:
        if not turn["gold_recs"]:
            continue
        print(f"  Turn {turn['turn']}: {turn['user_message']}")
        print(f"    GOLD:      {turn['gold_recs']}")
        print(f"    PREDICTED: {turn['predicted_recs']}")
        print(f"    recall: {turn['recall_at_10']:.2f}")