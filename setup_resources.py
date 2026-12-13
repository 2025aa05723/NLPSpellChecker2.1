"""One-time download of the NLTK corpora/models and the DistilBERT checkpoint used by the application."""

import nltk

NLTK_PACKAGES = [
    "punkt", "punkt_tab",                                         # sentence tokenizer
    "averaged_perceptron_tagger", "averaged_perceptron_tagger_eng",  # POS tagger
    "wordnet", "omw-1.4", "words",                                # lexicons
    "brown", "reuters", "gutenberg",                              # frequency + n-gram corpora
]


def main() -> None:
    for pkg in NLTK_PACKAGES:
        print(f"[NLTK] {pkg}: {'ok' if nltk.download(pkg, quiet=True) else 'FAILED'}")

    from transformers import AutoModelForMaskedLM, AutoTokenizer

    AutoTokenizer.from_pretrained("distilbert-base-uncased")
    AutoModelForMaskedLM.from_pretrained("distilbert-base-uncased")
    print("[HF] distilbert-base-uncased: ok")

    # Build vocabulary, phonetic index and n-gram caches now so the first web request is fast.
    from nlp_spellchecker import IntelligentSpellChecker

    IntelligentSpellChecker(use_transformer=True)
    print("Setup complete.")


if __name__ == "__main__":
    main()
