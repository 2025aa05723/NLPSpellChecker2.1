"""Evaluate Proposed IntelligentSpellChecker vs BaselineSpellChecker on Task A dataset (36 sentences)."""

from __future__ import annotations

import json
import os
import sys
from collections import defaultdict
from typing import Any, Dict, List, Tuple

import pandas as pd

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from nlp_spellchecker import BaselineSpellChecker, IntelligentSpellChecker
from nlp_spellchecker.spell_checker import tokenize_with_spans


def evaluate_model(checker, dataset: List[Dict[str, Any]], model_name: str) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Compute token-level detection TP/FP/FN/TN, Precision, Recall, F1, Correction Accuracy, and FCR."""
    tp = fp = fn = tn = 0
    correct_fixes = 0
    exact_sentences = 0
    per_category = defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0, "tn": 0, "correct_fixes": 0, "exact_sents": 0, "n_sents": 0})
    records: List[Dict[str, Any]] = []

    for item in dataset:
        orig_text = item["original"]
        exp_text = item["expected"]
        cat = item["category"]
        gold_errors = item["errors"]

        res = checker.check_text(orig_text)
        pred_text = res["corrected_text"]

        orig_words = [t["text"] for t in tokenize_with_spans(orig_text) if t["is_word"]]
        pred_words = [t["text"] for t in tokenize_with_spans(pred_text) if t["is_word"]]
        exp_words = [t["text"] for t in tokenize_with_spans(exp_text) if t["is_word"]]

        # Align word tokens (all sentences have 1-to-1 word replacement)
        gold_map: Dict[int, List[str]] = {}
        # Match gold error words sequentially in orig_words
        search_from = 0
        for ge in gold_errors:
            for idx in range(search_from, len(orig_words)):
                if orig_words[idx] == ge["original"]:
                    gold_map[idx] = [e.lower() for e in ge["expected"]]
                    search_from = idx + 1
                    break

        sent_tp = sent_fp = sent_fn = sent_tn = sent_corr = 0
        for idx, ow in enumerate(orig_words):
            pw = pred_words[idx] if idx < len(pred_words) else ow
            is_gold_err = idx in gold_map
            is_pred_err = pw.lower() != ow.lower()

            if is_gold_err and is_pred_err:
                tp += 1
                sent_tp += 1
                if pw.lower() in gold_map[idx]:
                    correct_fixes += 1
                    sent_corr += 1
            elif (not is_gold_err) and is_pred_err:
                fp += 1
                sent_fp += 1
            elif is_gold_err and (not is_pred_err):
                fn += 1
                sent_fn += 1
            else:
                tn += 1
                sent_tn += 1

        is_exact = pred_text.strip() == exp_text.strip()
        if is_exact:
            exact_sentences += 1

        c_stat = per_category[cat]
        c_stat["tp"] += sent_tp
        c_stat["fp"] += sent_fp
        c_stat["fn"] += sent_fn
        c_stat["tn"] += sent_tn
        c_stat["correct_fixes"] += sent_corr
        c_stat["exact_sents"] += 1 if is_exact else 0
        c_stat["n_sents"] += 1

        records.append(
            {
                "id": item["id"],
                "category": cat,
                "model": model_name,
                "original": orig_text,
                "expected": exp_text,
                "predicted": pred_text,
                "exact_match": is_exact,
                "tp": sent_tp,
                "fp": sent_fp,
                "fn": sent_fn,
                "tn": sent_tn,
                "correct_fixes": sent_corr,
            }
        )

    def calc_metrics(tp_v: int, fp_v: int, fn_v: int, tn_v: int, cf_v: int) -> Dict[str, float]:
        prec = tp_v / (tp_v + fp_v) if (tp_v + fp_v) > 0 else 1.0
        rec = tp_v / (tp_v + fn_v) if (tp_v + fn_v) > 0 else 1.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        corr_acc = cf_v / (tp_v + fn_v) if (tp_v + fn_v) > 0 else 1.0
        fcr = fp_v / (fp_v + tn_v) if (fp_v + tn_v) > 0 else 0.0
        return {
            "TP": tp_v,
            "FP": fp_v,
            "FN": fn_v,
            "TN": tn_v,
            "Correct_Fixes": cf_v,
            "Precision": round(prec, 4),
            "Recall": round(rec, 4),
            "F1": round(f1, 4),
            "Correction_Accuracy": round(corr_acc, 4),
            "False_Correction_Rate": round(fcr, 4),
        }

    overall = calc_metrics(tp, fp, fn, tn, correct_fixes)
    overall["Sentence_Exact_Match"] = round(exact_sentences / len(dataset), 4)
    overall["Model"] = model_name

    cat_summary = {}
    for cat, st in per_category.items():
        m = calc_metrics(st["tp"], st["fp"], st["fn"], st["tn"], st["correct_fixes"])
        m["Sentence_Exact_Match"] = round(st["exact_sents"] / st["n_sents"], 4)
        cat_summary[cat] = m

    return {"overall": overall, "by_category": cat_summary}, records


def main() -> None:
    dataset_path = os.path.join(ROOT_DIR, "evaluation", "dataset_task_a.json")
    results_dir = os.path.join(ROOT_DIR, "evaluation", "results")
    os.makedirs(results_dir, exist_ok=True)

    with open(dataset_path, "r", encoding="utf-8") as f:
        dataset = json.load(f)

    proposed = IntelligentSpellChecker(use_transformer=True)
    baseline = BaselineSpellChecker(proposed.vocab)

    prop_metrics, prop_records = evaluate_model(proposed, dataset, "Proposed (Hybrid Contextual)")
    base_metrics, base_records = evaluate_model(baseline, dataset, "Baseline (Edit-Dist + Freq)")

    summary = {
        "dataset_size": len(dataset),
        "proposed": prop_metrics,
        "baseline": base_metrics,
    }

    with open(os.path.join(results_dir, "task_a_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    df_records = pd.DataFrame(prop_records + base_records)
    df_records.to_csv(os.path.join(results_dir, "task_a_predictions.csv"), index=False)

    print("=== TASK A OVERALL COMPARISON ===")
    print(pd.DataFrame([base_metrics["overall"], prop_metrics["overall"]]).to_string(index=False))
    print("\n=== TASK A FAILURES / MISMATCHES (PROPOSED) ===")
    for r in prop_records:
        if not r["exact_match"]:
            print(f"[{r['id']} | {r['category']}]")
            print(f"  ORIG: {r['original']}")
            print(f"  EXP : {r['expected']}")
            print(f"  PRED: {r['predicted']}")


if __name__ == "__main__":
    main()
