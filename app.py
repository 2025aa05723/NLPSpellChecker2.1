"""Flask backend for the Intelligent Grammar-Aware Spell Checker."""

from __future__ import annotations

import os
from datetime import datetime
from typing import Any, Dict, List

from flask import Flask, jsonify, render_template, request

from nlp_spellchecker import (
    BaselineSpellChecker,
    GrammarAwarePipeline,
    IntelligentSpellChecker,
    LightweightGrammarChecker,
)
from nlp_spellchecker.spell_checker import tokenize_with_spans


app = Flask(__name__)

# Lazy-initialized singleton models so Flask startup and requests stay fast
_spell_checker: IntelligentSpellChecker | None = None
_baseline_checker: BaselineSpellChecker | None = None
_grammar_checker: LightweightGrammarChecker | None = None
_pipeline: GrammarAwarePipeline | None = None


def get_models():
    global _spell_checker, _baseline_checker, _grammar_checker, _pipeline
    if _spell_checker is None:
        print("[INIT] Loading IntelligentSpellChecker (Vocabulary, N-gram LM, DistilBERT MLM)...", flush=True)
        _spell_checker = IntelligentSpellChecker(use_transformer=True)
        _baseline_checker = BaselineSpellChecker(_spell_checker.vocab)
        _grammar_checker = LightweightGrammarChecker()
        _pipeline = GrammarAwarePipeline(_spell_checker, _grammar_checker)
        print("[INIT] Models loaded successfully.", flush=True)
    return _spell_checker, _baseline_checker, _grammar_checker, _pipeline


def print_terminal_summary(
    mode: str,
    original_text: str,
    corrected_text: str,
    intermediate_text: str | None = None,
    details: List[str] | None = None,
) -> None:
    """Display original and corrected text cleanly in the terminal as required."""
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    sep = "=" * 78
    print(f"\n{sep}", flush=True)
    print(f"[{ts}] SPELL CHECKER TERMINAL OUTPUT (Mode: {mode})", flush=True)
    print("-" * 78, flush=True)
    print(f"ORIGINAL TEXT:\n{original_text}", flush=True)
    if intermediate_text is not None and intermediate_text != original_text:
        print("-" * 78, flush=True)
        print(f"INTERMEDIATE TEXT:\n{intermediate_text}", flush=True)
    print("-" * 78, flush=True)
    print(f"CORRECTED TEXT:\n{corrected_text}", flush=True)
    if details:
        print("-" * 78, flush=True)
        print("CORRECTIONS / FLAGS:", flush=True)
        for line in details:
            print(f"  - {line}", flush=True)
    print(f"{sep}\n", flush=True)


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/health")
def health():
    return jsonify({"status": "ok"})


@app.route("/api/check", methods=["POST"])
def api_check():
    payload = request.get_json(silent=True) or {}
    text = payload.get("text", "")
    mode = payload.get("mode", "task_a")  # task_a | strategy_1 | strategy_2

    if not text.strip():
        return jsonify({"error": "Please enter at least one sentence to check."}), 400

    sc, baseline, _, pipeline = get_models()

    if mode == "strategy_1":
        pipe_res = pipeline.run_strategy_1(text)
        # Also return token-level spell analysis from initial text for interactive review
        spell_res = sc.check_text(text)
        details = [
            f"[Spell] '{e['original']}' -> '{e['recommended']}' ({e['status']}, score={e['confidence']:.2f})"
            for e in spell_res["errors"]
        ] + [
            f"[Grammar] '{g['original']}' -> '{g['replacement'] or '(remove)'}' ({g['category']})"
            for g in pipe_res["grammar_issues"]
        ]
        print_terminal_summary(
            "Strategy 1 (Spell -> Grammar)",
            text,
            pipe_res["final_text"],
            intermediate_text=pipe_res["intermediate_text"],
            details=details,
        )
        return jsonify(
            {
                "mode": mode,
                "original_text": text,
                "intermediate_text": pipe_res["intermediate_text"],
                "corrected_text": pipe_res["final_text"],
                "tokens": spell_res["tokens"],
                "flagged": spell_res["flagged"],
                "errors": spell_res["errors"],
                "grammar_issues": pipe_res["grammar_issues"],
                "baseline_text": baseline.check_text(text)["corrected_text"],
            }
        )

    if mode == "strategy_2":
        pipe_res = pipeline.run_strategy_2(text)
        spell_res = sc.check_text(pipe_res["intermediate_text"])
        details = [
            f"[Grammar] '{g['original']}' -> '{g['replacement'] or '(remove)'}' ({g['category']})"
            for g in pipe_res["grammar_issues"]
        ] + [
            f"[Spell] '{e['original']}' -> '{e['recommended']}' ({e['status']}, score={e['confidence']:.2f})"
            for e in spell_res["errors"]
        ]
        print_terminal_summary(
            "Strategy 2 (Grammar -> Spell)",
            text,
            pipe_res["final_text"],
            intermediate_text=pipe_res["intermediate_text"],
            details=details,
        )
        return jsonify(
            {
                "mode": mode,
                "original_text": text,
                "intermediate_text": pipe_res["intermediate_text"],
                "corrected_text": pipe_res["final_text"],
                "tokens": spell_res["tokens"],
                "flagged": spell_res["flagged"],
                "errors": spell_res["errors"],
                "grammar_issues": pipe_res["grammar_issues"],
                "baseline_text": baseline.check_text(text)["corrected_text"],
            }
        )

    # Default: Task A Intelligent Spell Checker
    res = sc.check_text(text)
    base_res = baseline.check_text(text)
    details = [
        f"'{f['original']}' -> '{f['recommended']}' [{f['status']}] ({f['explanation']})"
        for f in res["flagged"]
    ]
    print_terminal_summary("Task A Intelligent Spell Checker", text, res["corrected_text"], details=details)

    return jsonify(
        {
            "mode": "task_a",
            "original_text": res["original_text"],
            "corrected_text": res["corrected_text"],
            "sentences": res["sentences"],
            "tokens": res["tokens"],
            "flagged": res["flagged"],
            "errors": res["errors"],
            "grammar_issues": [],
            "baseline_text": base_res["corrected_text"],
        }
    )


@app.route("/api/apply", methods=["POST"])
def api_apply():
    """Apply user accept/reject/select decisions and print final result to terminal."""
    payload = request.get_json(silent=True) or {}
    original_text = payload.get("original_text", "")
    decisions: Dict[str, str] = payload.get("decisions", {})  # token_id (str) -> chosen word
    action_log: List[str] = payload.get("action_log", [])
    mode = payload.get("mode", "task_a")

    # Strategy modes return a pipeline output whose token ids do not index the original text
    final_text = payload.get("final_text")
    if final_text is None:
        tokens = tokenize_with_spans(original_text)
        final_text = "".join(decisions.get(str(tid), tok["text"]) for tid, tok in enumerate(tokens))

    print_terminal_summary(
        f"{mode} (User-Confirmed Decisions)",
        original_text,
        final_text,
        details=action_log or ["User applied interactive corrections."],
    )
    return jsonify({"original_text": original_text, "corrected_text": final_text})


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5000"))
    # Preload models before serving so the first browser request is instant
    get_models()
    app.run(host="127.0.0.1", port=port, debug=False)
