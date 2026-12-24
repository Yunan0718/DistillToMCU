import json, sys
sys.path.insert(0, r"D:\fuyou1\poc")
import uci_extended_replay as U

OUT = r"D:\fuyou1\poc\output"
seeds = [42, 123, 999]
results = {}
for seed in seeds:
    cons = json.load(open(rf"{OUT}\llm_consistency_results_uci_480_seed{seed}.json", encoding="utf-8"))
    details = cons["details"]
    res = U.evaluate_uci(details, tag=f"480_seed{seed}")
    results[seed] = res
    print(seed, res["teacher_self_agreement_pct"], {k: (v.get("precision_pct"), v.get("n_local")) for k, v in res["methods"].items() if k.startswith("Ours")})

method_names = list(results[seeds[0]]["methods"].keys())
pooled = {}
for mn in method_names:
    precs = [results[s]["methods"][mn]["precision_pct"] for s in seeds if results[s]["methods"][mn]["precision_pct"] is not None]
    recs = [results[s]["methods"][mn]["recall_pct"] for s in seeds]
    n_teacher = sum(results[s]["methods"][mn]["n_teacher_act"] for s in seeds)
    n_local = sum(results[s]["methods"][mn]["n_local"] for s in seeds)
    pooled[mn] = {"precision": U._agg(precs), "recall": U._agg(recs), "n_teacher": n_teacher, "n_local": n_local}
json.dump({"seeds": seeds, "n": 480, "results": results, "pooled": pooled},
          open(rf"{OUT}\uci_extended_replay_results_multiseed.json", "w", encoding="utf-8"), indent=2, ensure_ascii=False)
print("pooled Ours:", pooled.get("Ours (warm rules)"))
print("pooled DT(batch):", pooled.get("Decision Tree (batch)"))