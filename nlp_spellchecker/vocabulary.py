"""Vocabulary, domain lexicon, abbreviation, and proper-noun handling."""

from __future__ import annotations

import math
import os
import pickle
import re
from collections import Counter
from typing import Dict, List, Optional, Set, Tuple

import nltk
from nltk.corpus import brown, gutenberg, reuters, wordnet, words as nltk_words


DOMAIN_TERMS: Set[str] = {
    # NLP, ML, CS & Software Engineering
    "nlp", "bert", "distilbert", "roberta", "gpt", "llm", "llms", "rag", "lstm",
    "gru", "rnn", "cnn", "transformer", "transformers", "attention", "self-attention",
    "tokenization", "tokenizer", "lemmatization", "lemmatizer", "stemming",
    "wordnet", "metaphone", "soundex", "levenshtein", "damerau", "n-gram", "ngram",
    "ngrams", "unigram", "bigram", "trigram", "perplexity", "softmax", "logits",
    "backpropagation", "hyperparameter", "hyperparameters", "embeddings", "embedding",
    "word2vec", "glove", "fasttext", "tfidf", "tf-idf", "bm25", "bleu", "rouge",
    "flask", "werkzeug", "jinja", "jinja2", "pytorch", "tensorflow", "keras",
    "scikit", "sklearn", "numpy", "scipy", "pandas", "matplotlib", "seaborn",
    "spacy", "nltk", "huggingface", "json", "html", "css", "javascript", "js",
    "api", "apis", "rest", "restful", "graphql", "http", "https", "sql", "nosql",
    "postgresql", "sqlite", "mongodb", "redis", "cpu", "gpu", "tpu", "cuda",
    "regex", "microservice", "microservices", "kubernetes", "docker", "asyncio",
    "oauth", "jwt", "uuid", "cli", "ide", "ui", "ux", "os", "db", "url", "uri",
    "pdf", "csv", "xml", "yaml", "toml", "github", "gitlab", "devops", "cicd",
    "ci/cd", "latency", "throughput", "scalable", "scalability", "multimodal",
    "payload", "payloads", "dependency", "dependencies",
    "overfitting", "underfitting", "regularization", "gradient", "epoch", "epochs",
    # Biomedical, Science, Engineering & Finance
    "pharmacokinetics", "pharmacodynamics", "bioavailability", "cardiomyopathy",
    "immunotherapy", "crispr", "mrna", "pcr", "genomics", "proteomics",
    "neuroplasticity", "electroencephalogram", "eeg", "mri", "spectroscopy",
    "thermodynamics", "stoichiometry", "fintech", "ebitda", "amortization",
    "cryptography", "blockchain", "kalman", "eigenvalue", "eigenvector",
    "fourier", "laplacian", "heuristic", "heuristics", "stochastic",
    "photovoltaic", "nanotechnology", "microprocessor", "semiconductor",
    # Common Abbreviations & Titles
    "e.g", "i.e", "etc", "vs", "dr", "mr", "mrs", "ms", "prof", "inc", "ltd",
    "dept", "approx", "asap", "faq", "roi", "kpi", "sla", "nda", "ceo", "cto",
    "cfo", "ai", "ml", "dl", "cv", "f1", "v1", "v2", "v3",
}

KNOWN_PROPER_NOUNS: Set[str] = {
    "google", "microsoft", "amazon", "meta", "apple", "openai", "anthropic",
    "deepmind", "nvidia", "intel", "amd", "ibm", "oracle", "github", "docker",
    "python", "java", "linux", "windows", "macos", "ubuntu", "chrome", "firefox",
    "bengaluru", "bangalore", "hyderabad", "mumbai", "delhi", "chennai",
    "kolkata", "pune", "london", "paris", "berlin", "tokyo", "singapore",
    "california", "stanford", "mit", "harvard", "berkeley", "oxford", "cambridge",
    "ieee", "acm", "acl", "emnlp", "neurips", "icml", "iclr", "naacl", "languagetool",
    "grammarly", "quillbot", "ananya", "karthik", "priya", "rahul", "arjun",
    "rohan", "neha", "vikram", "sarah", "john", "alice", "bob", "david", "emily",
    "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday",
    "january", "february", "march", "april", "may", "june", "july", "august",
    "september", "october", "november", "december",
}

# Essential high-frequency / modern words & irregular inflections that may be sparse in older corpora
ESSENTIAL_MODERN_WORDS: Set[str] = {
    "email", "emails", "website", "websites", "online", "offline", "software",
    "hardware", "database", "databases", "smartphone", "laptop", "laptops",
    "keyboard", "server", "servers", "browser", "download", "downloaded",
    "upload", "uploaded", "app", "apps", "user", "users", "username",
    "password", "passwords", "login", "logout", "dataset", "datasets",
    "algorithm", "algorithms", "analytics", "workflow", "workflows",
    "dashboard", "feedback", "benchmark", "benchmarks", "evaluate", "evaluated",
    "evaluation", "baseline", "baselines", "accuracy", "precision", "recall",
    "spelling", "misspelled", "grammar", "grammatical", "grammatically",
    "contextual", "contextually", "ambiguity", "ambiguous", "candidate",
    "candidates", "ranking", "ranked", "prediction", "predictions",
    "modification", "modifications", "interfere", "interference", "propagate",
    "propagation", "retain", "retained", "reject", "rejected", "accept",
    "accepted", "recommend", "recommended", "recommendation", "recommendations",
    "appropriate", "inappropriate", "consistent", "inconsistent", "inconsistency",
    "disagreement", "singular", "plural", "preposition", "prepositions",
    "article", "articles", "tense", "tenses", "pronoun", "pronouns",
    "adjective", "adjectives", "adverb", "adverbs", "verb", "verbs", "noun",
    "nouns", "sentence", "sentences", "paragraph", "paragraphs", "report",
    "reports", "meeting", "meetings", "schedule", "scheduled", "project",
    "projects", "manager", "managers", "colleague", "colleagues", "client",
    "clients", "presentation", "presentations", "deadline", "deadlines",
    "submitted", "submit", "submits", "submission", "review", "reviewed",
    "reviews", "write", "writes", "wrote", "written", "writing", "receive",
    "receives", "received", "receiving", "separate", "separately", "definitely",
    "occurrence", "occurred", "occurring", "accommodate", "recommend",
    "necessary", "unnecessary", "environment", "environmental", "government",
    "knowledge", "language", "languages", "different", "difference",
    "calendar", "colleague", "embarrass", "fluorescent", "guarantee",
    "hierarchy", "independent", "maintenance", "millennium", "noticeable",
    "occasionally", "parallel", "perseverance", "privilege", "questionnaire",
    "rhythm", "schedule", "tomorrow", "weird", "achieve", "believe", "believed",
    "friend", "friends", "school", "schools", "student", "students",
    "teacher", "teachers", "university", "college", "homework", "assignment",
    "assignments", "library", "libraries", "research", "researcher",
    "researchers", "experiment", "experiments", "experimental", "analysis",
    "analyze", "analyzed", "result", "results", "conclusion", "conclusions",
    "doesn't", "don't", "didn't", "isn't", "aren't", "wasn't", "weren't",
    "won't", "can't", "couldn't", "shouldn't", "wouldn't", "haven't", "hasn't",
    "hadn't", "it's", "that's", "there's", "here's", "what's", "who's",
    "they're", "we're", "you're", "i'm", "i've", "we've", "they've", "you've",
    "i'll", "we'll", "they'll", "you'll", "he's", "she's", "let's",
    "gonna", "wanna", "okay", "ok", "hello", "hey", "hi", "thanks", "please",
    "went", "goes", "gone", "going", "ate", "eaten", "eating", "ran", "running",
    "took", "taken", "taking", "saw", "seen", "seeing", "came", "coming",
    "gave", "given", "giving", "made", "making", "said", "saying", "told",
    "telling", "spoke", "spoken", "speaking", "broke", "broken", "breaking",
    "chose", "chosen", "choosing", "fell", "fallen", "falling", "flew", "flown",
    "forgot", "forgotten", "forgetting", "grew", "grown", "growing", "knew",
    "known", "knowing", "rode", "ridden", "riding", "rose", "risen", "rising",
    "shook", "shaken", "shaking", "sang", "sung", "singing", "stole", "stolen",
    "swam", "swum", "swimming", "threw", "thrown", "throwing", "wore", "worn",
    "wearing", "children", "mice", "geese", "teeth", "feet", "men", "women",
    "people", "criteria", "phenomena", "analyses", "theses", "hypotheses",
    "indices", "matrices", "vertices", "appendices", "data",
}


class VocabularyResource:
    """Builds and serves the spell-checker vocabulary, frequency stats, and entity protection."""

    CACHE_VERSION = 6

    def __init__(self, cache_dir: Optional[str] = None) -> None:
        if cache_dir is None:
            cache_dir = os.path.join(os.path.dirname(__file__), ".cache")
        self.cache_dir = cache_dir
        os.makedirs(self.cache_dir, exist_ok=True)
        self.cache_path = os.path.join(self.cache_dir, f"vocab_v{self.CACHE_VERSION}.pkl")

        self.word_freq: Counter = Counter()
        self.total_tokens: int = 0
        self.valid_words: Set[str] = set()
        self.frequent_words: Set[str] = set()
        self.domain_terms: Set[str] = set(DOMAIN_TERMS)
        self.proper_nouns: Set[str] = set(KNOWN_PROPER_NOUNS)

        self._load_or_build()

    def _load_or_build(self) -> None:
        if os.path.exists(self.cache_path):
            try:
                with open(self.cache_path, "rb") as f:
                    data = pickle.load(f)
                self.word_freq = data["word_freq"]
                self.total_tokens = data["total_tokens"]
                self.valid_words = data["valid_words"]
                self.frequent_words = data["frequent_words"]
                self.proper_nouns = data["proper_nouns"]
                return
            except Exception:
                pass

        self._build_from_corpora()
        try:
            with open(self.cache_path, "wb") as f:
                pickle.dump(
                    {
                        "word_freq": self.word_freq,
                        "total_tokens": self.total_tokens,
                        "valid_words": self.valid_words,
                        "frequent_words": self.frequent_words,
                        "proper_nouns": self.proper_nouns,
                    },
                    f,
                )
        except Exception:
            pass

    def _build_from_corpora(self) -> None:
        token_re = re.compile(r"^[a-z]+(?:'[a-z]+)?$")

        for corpus_words in (brown.words(), reuters.words(), gutenberg.words()):
            for w in corpus_words:
                lw = w.lower()
                if token_re.match(lw):
                    # Filter noisy single-letter non-words except 'a', 'i'
                    if len(lw) == 1 and lw not in {"a", "i"}:
                        continue
                    self.word_freq[lw] += 1

        # Add WordNet lemmas for broad lexical coverage (skip obscure 1-2 letter items)
        for lemma in wordnet.all_lemma_names():
            lw = lemma.lower()
            if "_" not in lw and token_re.match(lw) and len(lw) >= 2:
                self.word_freq[lw] = max(self.word_freq[lw], 4)

        # Record capitalized entries from nltk_words as known proper nouns; the list also
        # capitalizes common words ("The", "May", "School"), so skip those with a lowercase entry.
        lowercase_entries = {w for w in nltk_words.words() if w.islower()}
        for w in nltk_words.words():
            lw = w.lower()
            if token_re.match(lw) and len(lw) >= 3 and w[0].isupper() and lw not in lowercase_entries:
                self.proper_nouns.add(lw)

        # Inject essential modern words & contractions
        for w in ESSENTIAL_MODERN_WORDS:
            self.word_freq[w] = max(self.word_freq[w], 50)

        # Domain terms (lowercase alpha/hyphenated)
        for term in self.domain_terms:
            if token_re.match(term):
                self.word_freq[term] = max(self.word_freq[term], 40)

        # The raw corpora contain misspellings (e.g. "recieve", "goverment"); a rare word is only
        # accepted if a curated lexicon (WordNet incl. inflections, NLTK word list) attests it.
        wordnet_lemmas = {l.lower() for l in wordnet.all_lemma_names()}
        word_list = {w.lower() for w in nltk_words.words()}

        def unattested_rare(w: str, c: int) -> bool:
            return (
                c < 5
                and "'" not in w
                and w not in wordnet_lemmas
                and w not in word_list
                and w not in ESSENTIAL_MODERN_WORDS
                and w not in self.domain_terms
                and wordnet.morphy(w) is None
            )

        # Keep valid words: freq >= 2 or in essential/domain sets
        self.valid_words = {
            w for w, c in self.word_freq.items()
            if (c >= 2 and not unattested_rare(w, c) and (len(w) >= 3 or w in {"a", "i", "am", "an", "as", "at", "be", "by", "do",
                                                  "go", "he", "if", "in", "is", "it", "me", "my", "no",
                                                  "of", "on", "or", "so", "to", "up", "us", "we"}))
            or w in ESSENTIAL_MODERN_WORDS
            or w in self.domain_terms
        }
        self.frequent_words = {w for w in self.valid_words if self.word_freq[w] >= 5}
        self.total_tokens = sum(self.word_freq[w] for w in self.valid_words)

    def is_valid_word(self, word: str) -> bool:
        lw = word.lower()
        if lw in self.valid_words or lw in self.domain_terms:
            return True
        # Recognize regular plural nouns/3sg verbs whose valid base lemma is in valid_words/domain_terms
        if len(lw) >= 5 and lw.endswith("ies"):
            base = lw[:-3] + "y"
            if base in self.valid_words or base in self.domain_terms:
                return True
        if len(lw) >= 4 and lw.endswith("s") and not lw.endswith(("ss", "us", "is")):
            if lw[:-1] in self.valid_words or lw[:-1] in self.domain_terms:
                return True
            if lw.endswith("es") and (lw[:-2] in self.valid_words or lw[:-2] in self.domain_terms):
                return True
        # Handle hyphenated compounds like "well-known" or "grammar-aware"
        if "-" in lw and len(lw) > 2:
            parts = [p for p in lw.split("-") if p]
            if parts and all(
                p in self.valid_words or p in self.domain_terms or p in self.proper_nouns
                for p in parts
            ):
                return True
        return False

    def word_probability(self, word: str) -> float:
        lw = word.lower()
        count = self.word_freq.get(lw, 0)
        return (count + 0.5) / (self.total_tokens + 0.5 * len(self.valid_words))

    def log_frequency_score(self, word: str) -> float:
        """Normalized log-frequency score in [0, 1]."""
        count = self.word_freq.get(word.lower(), 0)
        if count <= 0:
            return 0.0
        max_log = math.log10(max(self.word_freq.get("the", 70000), 10000) + 1)
        return min(1.0, math.log10(count + 1) / max_log)

    def is_protected_token(
        self,
        token: str,
        index: int,
        tokens: List[str],
        pos_tags: Optional[List[Tuple[str, str]]] = None,
    ) -> Tuple[bool, str]:
        """Determine whether a token is a valid domain term, abbreviation, or proper noun."""
        clean = token.strip()
        lw = clean.lower()

        # Non-alphabetic tokens (numbers, punctuation, URLs, emails, paths)
        if not re.search(r"[A-Za-z]", clean):
            return True, "Non-alphabetic token"
        if re.match(r"^(https?://|www\.|[\w.+-]+@[\w-]+\.[\w.-]+)", clean, re.I):
            return True, "URL or email address"
        if any(ch.isdigit() for ch in clean):
            return True, "Alphanumeric identifier or version token"

        # Explicit domain-specific terms and abbreviations
        if lw.rstrip(".") in self.domain_terms:
            return True, "Domain-specific terminology or abbreviation"

        # All-uppercase acronym (e.g., NLP, BERT, IEEE, NASA, HTTP)
        alpha_only = re.sub(r"[^A-Za-z]", "", clean)
        if len(alpha_only) >= 2 and alpha_only.isupper():
            return True, "Acronym / uppercase abbreviation"

        # CamelCase / internal uppercase (e.g., PyTorch, TensorFlow, JavaScript, FastAPI, iOS)
        if len(clean) >= 3 and any(ch.isupper() for ch in clean[1:]) and any(ch.islower() for ch in clean):
            return True, "Technical CamelCase identifier / proper brand name"

        # Known proper nouns (case-insensitive match if capitalized in text)
        if clean[0].isupper() and lw in self.proper_nouns:
            return True, "Known proper noun"

        # Mid-sentence capitalized word heuristic (proper noun detection)
        # Note: `tokens` passed here is already segmented per sentence.
        prev_tok = tokens[index - 1] if index > 0 else ""
        is_sentence_start = (index == 0) or (index == 1 and prev_tok in {'"', "“", "'", "("})
        after_title = index >= 2 and tokens[index - 2].lower().rstrip(".") in {"dr", "mr", "mrs", "ms", "prof", "sir", "st"} and prev_tok == "."
        if (not is_sentence_start or after_title) and clean[0].isupper() and clean[1:].islower():
            if lw not in self.valid_words or after_title or lw in self.proper_nouns:
                pos = pos_tags[index][1] if pos_tags and index < len(pos_tags) else ""
                if after_title or pos in {"NNP", "NNPS"} or len(clean) >= 3:
                    return True, "Capitalized proper noun / named entity"

        return False, ""
