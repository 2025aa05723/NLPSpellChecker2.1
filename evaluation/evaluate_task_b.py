"""Task B: compare Spell-only, Grammar-only, Strategy 1 (Spell -> Grammar) and Strategy 2 (Grammar -> Spell).

Metrics (word level, computed against the acceptable reference closest to the prediction):
  * Gold edit positions E  = original word positions that differ from the reference.
  * Correction accuracy    = |positions in E whose predicted word equals the reference word| / |E|
  * False correction rate  = |positions NOT in E that the system changed| / |positions NOT in E|
  * Sentence correctness   = fraction of sentences whose output equals ANY acceptable reference
"""

from __future__ import annotations

import difflib
import json
import os
import sys
from collections import defaultdict
from typing import Any, Callable, Dict, List, Tuple

import pandas as pd

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from nlp_spellchecker.spell_checker import tokenize_with_spans

DATASET_PATH = os.path.join(ROOT_DIR, "evaluation", "dataset_task_b.json")
RESULTS_DIR = os.path.join(ROOT_DIR, "evaluation", "results")


def words(text: str) -> List[str]:
    return [t["text"].lower() for t in tokenize_with_spans(text) if t["is_word"]]


def normalize(text: str) -> str:
    return " ".join(words(text))


def align(orig: List[str], other: List[str]) -> List[str]:
    """Map each original word position to the string that replaces it in `other` ('' = deleted).

    Inserted words are attached to the preceding original position (or the first one).
    """
    mapping = list(orig)
    sm = difflib.SequenceMatcher(a=orig, b=other, autojunk=False)
    for op, i1, i2, j1, j2 in sm.get_opcodes():
        if op == "equal":
            continue
        if op == "insert":
            anchor = max(i1 - 1, 0)
            if orig:
                mapping[anchor] = " ".join([mapping[anchor]] + other[j1:j2]) if i1 > 0 else " ".join(other[j1:j2] + [mapping[anchor]])
            continue
        repl = other[j1:j2]
        span = i2 - i1
        for k in range(span):
            if op == "delete":
                mapping[i1 + k] = ""
            elif k < len(repl):
                mapping[i1 + k] = repl[k] if k < span - 1 else " ".join(repl[k:])
            else:
                mapping[i1 + k] = ""
    return mapping


def score_against(orig_text: str, pred_text: str, ref_text: str) -> Dict[str, int]:
    o = words(orig_text)
    pred_map = align(o, words(pred_text))
    ref_map = align(o, words(ref_text))
    gold = {i for i in range(len(o)) if ref_map[i] != o[i]}
    changed = {i for i in range(len(o)) if pred_map[i] != o[i]}
    return {
        "gold_edits": len(gold),
        "correct_fixes": sum(1 for i in gold if pred_map[i] == ref_map[i]),
        "detected": len(gold & changed),
        "false_changes": len(changed - gold),
        "non_error_tokens": len(o) - len(gold),
    }


def score_sentence(item: Dict[str, Any], pred_text: str) -> Dict[str, Any]:
    """Score against every acceptable alternative and keep the most favourable one."""
    best, best_ref = None, None
    for ref in item["acceptable"]:
        s = score_against(item["original"], pred_text, ref)
        key = (s["correct_fixes"] - s["false_changes"], -s["gold_edits"])
        if best is None or key > (best["correct_fixes"] - best["false_changes"], -best["gold_edits"]):
            best, best_ref = s, ref
    best["matched_reference"] = best_ref
    best["sentence_correct"] = normalize(pred_text) in {normalize(r) for r in item["acceptable"]}
    best["unchanged"] = normalize(pred_text) == normalize(item["original"])
    return best


def aggregate(rows: List[Dict[str, Any]]) -> Dict[str, float]:
    g = sum(r["gold_edits"] for r in rows)
    cf = sum(r["correct_fixes"] for r in rows)
    det = sum(r["detected"] for r in rows)
    fc = sum(r["false_changes"] for r in rows)
    ne = sum(r["non_error_tokens"] for r in rows)
    return {
        "Gold_Edits": g,
        "Correct_Fixes": cf,
        "False_Changes": fc,
        "Detection_Recall": round(det / g, 4) if g else 1.0,
        "Correction_Accuracy": round(cf / g, 4) if g else 1.0,
        "False_Correction_Rate": round(fc / ne, 4) if ne else 0.0,
        "Sentence_Correctness": round(sum(r["sentence_correct"] for r in rows) / len(rows), 4),
    }


def evaluate_system(name: str, run: Callable[[str], Dict[str, Any]], dataset: List[Dict[str, Any]]) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    rows = []
    for item in dataset:
        out = run(item["original"])
        s = score_sentence(item, out["final"])
        rows.append({
            "id": item["id"], "category": item["category"], "system": name,
            "original": item["original"], "intermediate": out.get("intermediate", ""),
            "final": out["final"], **s,
        })
    by_cat: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_cat[r["category"]].append(r)
    summary = {"overall": {"System": name, **aggregate(rows)},
               "by_category": {c: aggregate(rs) for c, rs in by_cat.items()}}
    return summary, rows


def main() -> None:
    from nlp_spellchecker import GrammarAwarePipeline, IntelligentSpellChecker, LightweightGrammarChecker

    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(DATASET_PATH, "r", encoding="utf-8") as f:
        dataset = json.load(f)

    spell = IntelligentSpellChecker(use_transformer=True)
    grammar = LightweightGrammarChecker()
    pipeline = GrammarAwarePipeline(spell, grammar)

    def run_s1(t):
        r = pipeline.run_strategy_1(t)
        return {"intermediate": r["intermediate_text"], "final": r["final_text"]}

    def run_s2(t):
        r = pipeline.run_strategy_2(t)
        return {"intermediate": r["intermediate_text"], "final": r["final_text"]}

    systems = {
        "Task A spell checker only": lambda t: {"final": spell.check_text(t)["corrected_text"]},
        "Grammar checker only": lambda t: {"final": grammar.check_text(t)["corrected_text"]},
        "Strategy 1 (Spell -> Grammar)": run_s1,
        "Strategy 2 (Grammar -> Spell)": run_s2,
    }

    summaries, all_rows = {}, []
    for name, fn in systems.items():
        summ, rows = evaluate_system(name, fn, dataset)
        summaries[name] = summ
        all_rows.extend(rows)

    with open(os.path.join(RESULTS_DIR, "task_b_metrics.json"), "w", encoding="utf-8") as f:
        json.dump({"dataset_size": len(dataset), "systems": summaries}, f, indent=2)
    pd.DataFrame(all_rows).to_csv(os.path.join(RESULTS_DIR, "task_b_predictions.csv"), index=False)

    # Side-by-side strategy trace with intermediate and final outputs
    s1 = {r["id"]: r for r in all_rows if r["system"].startswith("Strategy 1")}
    s2 = {r["id"]: r for r in all_rows if r["system"].startswith("Strategy 2")}
    trace = []
    for item in dataset:
        a, b = s1[item["id"]], s2[item["id"]]
        trace.append({
            "id": item["id"], "category": item["category"], "original": item["original"],
            "acceptable": " | ".join(item["acceptable"]),
            "s1_after_spell": a["intermediate"], "s1_final": a["final"], "s1_correct": a["sentence_correct"],
            "s2_after_grammar": b["intermediate"], "s2_final": b["final"], "s2_correct": b["sentence_correct"],
            "order_changes_output": normalize(a["final"]) != normalize(b["final"]),
        })
    pd.DataFrame(trace).to_csv(os.path.join(RESULTS_DIR, "task_b_strategy_trace.csv"), index=False)
    with open(os.path.join(RESULTS_DIR, "task_b_strategy_trace.json"), "w", encoding="utf-8") as f:
        json.dump(trace, f, indent=2, ensure_ascii=False)

    print("=== TASK B OVERALL COMPARISON ===")
    print(pd.DataFrame([s["overall"] for s in summaries.values()]).to_string(index=False))
    print("\n=== SENTENCE CORRECTNESS BY CATEGORY ===")
    cats = list(summaries[next(iter(summaries))]["by_category"])
    print(pd.DataFrame({n: {c: s["by_category"][c]["Sentence_Correctness"] for c in cats} for n, s in summaries.items()}).to_string())
    print("\n=== STRATEGY TRACE ===")
    for t in trace:
        flag = "DIFF" if t["order_changes_output"] else "same"
        print(f"[{t['id']} | {t['category']} | {flag}]")
        print(f"  ORIG          : {t['original']}")
        print(f"  S1 after spell: {t['s1_after_spell']}")
        print(f"  S1 final      : {t['s1_final']}  {'OK' if t['s1_correct'] else 'X'}")
        print(f"  S2 after gram : {t['s2_after_grammar']}")
        print(f"  S2 final      : {t['s2_final']}  {'OK' if t['s2_correct'] else 'X'}")
        print(f"  ACCEPTABLE    : {t['acceptable']}")


if __name__ == "__main__":
    main()
