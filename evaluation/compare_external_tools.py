"""Task B.2: test existing grammar-assistance tools on the Task B dataset with the same metrics.

Tools:
  * LanguageTool (public HTTP API, https://api.languagetool.org/v2/check) - the top suggestion of
    every match is applied, mimicking a user who clicks "accept" on each underline.
  * T5 grammar-correction model (vennify/t5-base-grammar-correction, Hugging Face) - a neural
    sentence-rewriting assistant of the kind used by commercial products.

Raw tool responses are cached in results/external_raw.json so the experiment can be re-scored offline.
"""

from __future__ import annotations

import json
import os
import sys
import time
import urllib.parse
import urllib.request

import pandas as pd

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT_DIR, "evaluation"))
sys.path.insert(0, ROOT_DIR)

from evaluate_task_b import DATASET_PATH, RESULTS_DIR, evaluate_system, normalize  # noqa: E402

CACHE_PATH = os.path.join(RESULTS_DIR, "external_raw.json")
LT_URL = "https://api.languagetool.org/v2/check"
T5_MODEL = "vennify/t5-base-grammar-correction"


def load_cache() -> dict:
    if os.path.exists(CACHE_PATH):
        with open(CACHE_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return {"languagetool": {}, "t5": {}}


def save_cache(cache: dict) -> None:
    with open(CACHE_PATH, "w", encoding="utf-8") as f:
        json.dump(cache, f, indent=2, ensure_ascii=False)


def languagetool_matches(text: str) -> list:
    data = urllib.parse.urlencode({"text": text, "language": "en-US"}).encode()
    req = urllib.request.Request(LT_URL, data=data, headers={"User-Agent": "nlp-assignment-eval"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode())["matches"]


def apply_top_suggestions(text: str, matches: list) -> str:
    out, cursor = [], 0
    for m in sorted(matches, key=lambda m: m["offset"]):
        if m["offset"] < cursor or not m["replacements"]:
            continue
        out.append(text[cursor:m["offset"]])
        out.append(m["replacements"][0]["value"])
        cursor = m["offset"] + m["length"]
    out.append(text[cursor:])
    return "".join(out)


def main() -> None:
    with open(DATASET_PATH, "r", encoding="utf-8") as f:
        dataset = json.load(f)
    cache = load_cache()

    for item in dataset:
        if item["original"] not in cache["languagetool"]:
            cache["languagetool"][item["original"]] = languagetool_matches(item["original"])
            save_cache(cache)
            time.sleep(3.5)  # public API allows ~20 requests/minute

    missing = [i["original"] for i in dataset if i["original"] not in cache["t5"]]
    if missing:
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        tok = AutoTokenizer.from_pretrained(T5_MODEL)
        model = AutoModelForSeq2SeqLM.from_pretrained(T5_MODEL)
        for s in missing:
            ids = tok("grammar: " + s, return_tensors="pt").input_ids
            cache["t5"][s] = tok.decode(model.generate(ids, max_length=96, num_beams=5)[0], skip_special_tokens=True)
        save_cache(cache)

    systems = {
        "LanguageTool (public API, top suggestion)": lambda t: {
            "final": apply_top_suggestions(t, cache["languagetool"][t]),
            "intermediate": "; ".join(f"{m['rule']['id']}: '{t[m['offset']:m['offset'] + m['length']]}' -> "
                                      f"{[r['value'] for r in m['replacements'][:3]]}" for m in cache["languagetool"][t]),
        },
        "T5 GEC (vennify/t5-base-grammar-correction)": lambda t: {"final": cache["t5"][t]},
    }

    metrics_path = os.path.join(RESULTS_DIR, "task_b_metrics.json")
    with open(metrics_path, "r", encoding="utf-8") as f:
        metrics = json.load(f)

    rows_all, summaries = [], {}
    for name, fn in systems.items():
        summ, rows = evaluate_system(name, fn, dataset)
        summaries[name] = summ
        rows_all.extend(rows)
    metrics["external_tools"] = summaries
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    pd.DataFrame(rows_all).rename(columns={"intermediate": "tool_flags"}).to_csv(
        os.path.join(RESULTS_DIR, "external_tools_predictions.csv"), index=False)

    ours = metrics["systems"]
    table = [ours["Strategy 1 (Spell -> Grammar)"]["overall"], ours["Strategy 2 (Grammar -> Spell)"]["overall"]]
    table += [s["overall"] for s in summaries.values()]
    print("=== EXTERNAL TOOLS vs OUR STRATEGIES (Task B dataset) ===")
    print(pd.DataFrame(table).to_string(index=False))
    print("\n=== PER-SENTENCE OUTPUTS ===")
    for item in dataset:
        print(f"[{item['id']} | {item['category']}] {item['original']}")
        for r in rows_all:
            if r["id"] == item["id"]:
                print(f"   {'OK' if r['sentence_correct'] else 'X '} {r['system'][:12]:12s}: {r['final']}"
                      + ("  (unchanged)" if normalize(r['final']) == normalize(item['original']) else ""))


if __name__ == "__main__":
    main()
