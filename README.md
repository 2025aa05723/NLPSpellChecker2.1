# Intelligent Spell Checker with Grammar-Aware Correction

NLP Applications, Assignment 1, Problem Statement 2.

A Flask web application that detects non-word and real-word spelling errors, generates candidates
(Damerau-Levenshtein, QWERTY-weighted edits, Metaphone/Soundex, confusion sets), ranks them with
lexical, phonetic, n-gram, POS and DistilBERT masked-LM evidence, protects domain terms and proper
nouns, and keeps the original word when evidence is weak. A lightweight rule + POS + WordNet grammar
checker is combined with it in two orders (Strategy 1: spell then grammar, Strategy 2: grammar then spell).

## 1. Setup (virtual lab)

Requires Python 3.10+ (tested with 3.13.5 on Windows 11, CPU only) and internet access for the first run.

```bash
python -m venv .venv
# Windows:  .venv\Scripts\activate        Linux/macOS:  source .venv/bin/activate
pip install -r requirements.txt
python setup_resources.py      # NLTK corpora/taggers, DistilBERT weights, builds caches (~2-5 min once)
```

`setup_resources.py` downloads: NLTK `punkt`, `punkt_tab`, `averaged_perceptron_tagger(_eng)`,
`wordnet`, `omw-1.4`, `words`, `brown`, `reuters`, `gutenberg`, and the Hugging Face model
`distilbert-base-uncased`. Vocabulary, phonetic-index and n-gram caches are written to
`nlp_spellchecker/.cache/` and rebuilt automatically if deleted.

## 2. Run the web application

```bash
python app.py
```

Open http://127.0.0.1:5000. The models load before the server starts (about 20-40 s).

* **Pipeline Mode**: Task A spell checker, Task B Strategy 1 (Spell -> Grammar) or Strategy 2 (Grammar -> Spell).
* **Presets** load example texts (multi-sentence, domain terms, real-word errors, spell + grammar, low evidence).
* Click a highlighted token to see its ranked candidates with total, lexical, phonetic and context
  scores, the edit distance and an explanation; **Accept**, **Reject** or **Select** an alternative.
* **Apply & Log to Terminal** prints the original and corrected text with every decision in the
  server terminal (every analysis is also printed there automatically).

## 3. Reproduce the experiments

```bash
python evaluation/evaluate_task_a.py          # Task A: proposed vs baseline (36 sentences)
python evaluation/evaluate_task_b.py          # Task B: spell-only, grammar-only, Strategy 1, Strategy 2 (26 sentences)
python evaluation/compare_external_tools.py   # Task B.2: LanguageTool API + T5 GEC (needs internet once; cached afterwards)
python evaluation/draw_architecture.py        # workflow diagram of the proposed architecture
```

`compare_external_tools.py` sends the 26 synthetic Task B sentences to the public LanguageTool API
and downloads `vennify/t5-base-grammar-correction` (~900 MB). Responses are cached in
`evaluation/results/external_raw.json`, so re-running it works offline.

## 4. Project layout

| Path | Contents |
|---|---|
| `app.py` | Flask backend (`/api/check`, `/api/apply`), terminal logging |
| `templates/index.html`, `static/app.js`, `static/style.css` | Web frontend |
| `nlp_spellchecker/vocabulary.py` | Corpus vocabulary, frequencies, domain lexicon, proper-noun/abbreviation protection |
| `nlp_spellchecker/candidate_gen.py` | Damerau-Levenshtein, weighted edit distance, phonetic index, confusion sets |
| `nlp_spellchecker/language_model.py` | Interpolated trigram LM, POS compatibility, DistilBERT masked-LM scoring |
| `nlp_spellchecker/spell_checker.py` | Proposed 3-pass spell checker and the conventional baseline |
| `nlp_spellchecker/grammar_checker.py` | Lightweight grammar checker (6 categories) and the two strategies |
| `evaluation/dataset_task_a.json`, `dataset_task_b.json` | Labelled datasets (original, expected/acceptable corrections, error categories) |
| `evaluation/results/` | Metrics (JSON), per-sentence predictions and strategy traces (CSV/JSON), diagram |
| `screenshots/` | Application workflow screenshots, including failure cases and terminal output |
| `Technical_Report.docx` | Methodology, metrics, results, failure analysis, proposed architecture |
