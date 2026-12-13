"""Candidate generation using Damerau-Levenshtein edits, QWERTY weighting, phonetic indexing, and confusion sets."""

from __future__ import annotations

import os
import pickle
from collections import defaultdict
from typing import Dict, List, Optional, Set, Tuple

import jellyfish

from .vocabulary import VocabularyResource


ALPHABET = "abcdefghijklmnopqrstuvwxyz"

# QWERTY keyboard adjacency map for realistic substitution cost weighting
QWERTY_NEIGHBORS: Dict[str, Set[str]] = {
    "q": set("wa"), "w": set("qeas"), "e": set("wrsd"), "r": set("etdf"),
    "t": set("ryfg"), "y": set("tugh"), "u": set("yijh"), "i": set("uojk"),
    "o": set("ipkl"), "p": set("ol"),
    "a": set("qwsz"), "s": set("weadxz"), "d": set("ersfxc"), "f": set("rtdgcv"),
    "g": set("tyfhvb"), "h": set("yugjbn"), "j": set("uihknm"), "k": set("oijlm"),
    "l": set("opk"),
    "z": set("asx"), "x": set("zsdc"), "c": set("xdfv"), "v": set("cfgb"),
    "b": set("vghn"), "n": set("bhjm"), "m": set("njk"),
}

VOWELS = set("aeiou")

# Curated homophone & common real-word confusion groups
CONFUSION_GROUPS: List[Tuple[str, ...]] = [
    ("their", "there", "they're"),
    ("your", "you're"),
    ("its", "it's"),
    ("whose", "who's"),
    ("to", "too", "two"),
    ("affect", "effect"),
    ("accept", "except"),
    ("lose", "loose"),
    ("than", "then"),
    ("weather", "whether"),
    ("principal", "principle"),
    ("complement", "compliment"),
    ("quiet", "quite"),
    ("peace", "piece"),
    ("break", "brake"),
    ("bare", "bear"),
    ("flour", "flower"),
    ("lead", "led"),
    ("write", "right"),
    ("know", "no"),
    ("knew", "new"),
    ("sea", "see"),
    ("meet", "meat"),
    ("buy", "by"),
    ("hear", "here"),
    ("hole", "whole"),
    ("mail", "male"),
    ("wait", "weight"),
    ("week", "weak"),
    ("passed", "past"),
    ("course", "coarse"),
    ("stationary", "stationery"),
    ("cite", "site", "sight"),
    ("counsel", "council"),
    ("form", "from"),
    ("trail", "trial"),
    ("angle", "angel"),
    ("dairy", "diary"),
    ("desert", "dessert"),
    ("advice", "advise"),
    ("practice", "practise"),
    ("breath", "breathe"),
    ("wander", "wonder"),
    ("through", "threw"),
    ("aloud", "allowed"),
    ("fair", "fare"),
    ("plain", "plane"),
    ("steal", "steel"),
    ("tail", "tale"),
    ("wear", "where"),
    ("witch", "which"),
    ("are", "our"),
    ("were", "where"),
    ("off", "of"),
]


def damerau_levenshtein(s1: str, s2: str) -> int:
    """Compute Optimal String Alignment / Damerau-Levenshtein distance.

    Explicitly counts insertions, deletions, substitutions, and adjacent transpositions.
    """
    a, b = s1.lower(), s2.lower()
    la, lb = len(a), len(b)
    if a == b:
        return 0
    if la == 0:
        return lb
    if lb == 0:
        return la

    dp = [[0] * (lb + 1) for _ in range(la + 1)]
    for i in range(la + 1):
        dp[i][0] = i
    for j in range(lb + 1):
        dp[0][j] = j

    for i in range(1, la + 1):
        for j in range(1, lb + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            dp[i][j] = min(
                dp[i - 1][j] + 1,      # deletion
                dp[i][j - 1] + 1,      # insertion
                dp[i - 1][j - 1] + cost,  # substitution
            )
            if i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]:
                dp[i][j] = min(dp[i][j], dp[i - 2][j - 2] + 1)  # transposition
    return dp[la][lb]


def weighted_edit_distance(s1: str, s2: str) -> float:
    """Compute linguistically & QWERTY-weighted Damerau-Levenshtein cost."""
    a, b = s1.lower(), s2.lower()
    la, lb = len(a), len(b)
    if a == b:
        return 0.0

    dp = [[0.0] * (lb + 1) for _ in range(la + 1)]
    for i in range(la + 1):
        dp[i][0] = float(i)
    for j in range(lb + 1):
        dp[0][j] = float(j)

    for i in range(1, la + 1):
        for j in range(1, lb + 1):
            ca, cb = a[i - 1], b[j - 1]
            if ca == cb:
                sub_cost = 0.0
            elif cb in QWERTY_NEIGHBORS.get(ca, ()):
                sub_cost = 0.65
            elif ca in VOWELS and cb in VOWELS:
                sub_cost = 0.70
            else:
                sub_cost = 1.0

            dp[i][j] = min(
                dp[i - 1][j] + 0.95,        # deletion
                dp[i][j - 1] + 0.95,        # insertion
                dp[i - 1][j - 1] + sub_cost,
            )
            if i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]:
                dp[i][j] = min(dp[i][j], dp[i - 2][j - 2] + 0.75)  # adjacent transposition
    return dp[la][lb]


def classify_edit_operations(source: str, target: str) -> List[str]:
    """Identify the dominant edit operation(s) between source and target."""
    a, b = source.lower(), target.lower()
    if a == b:
        return ["identical"]
    ops: List[str] = []
    if len(a) == len(b):
        diffs = [i for i in range(len(a)) if a[i] != b[i]]
        if len(diffs) == 2 and diffs[1] == diffs[0] + 1 and a[diffs[0]] == b[diffs[1]] and a[diffs[1]] == b[diffs[0]]:
            ops.append("transposition")
        else:
            ops.append("substitution")
    elif len(a) < len(b):
        ops.append("deletion_in_input")
    else:
        ops.append("insertion_in_input")
    if jellyfish.metaphone(a) == jellyfish.metaphone(b):
        ops.append("phonetic_match")
    return ops


def _edits1(word: str) -> Set[str]:
    """All strings within 1 Damerau-Levenshtein edit (deletion, transposition, substitution, insertion)."""
    splits = [(word[:i], word[i:]) for i in range(len(word) + 1)]
    deletes = [L + R[1:] for L, R in splits if R]
    transposes = [L + R[1] + R[0] + R[2:] for L, R in splits if len(R) > 1]
    replaces = [L + c + R[1:] for L, R in splits if R for c in ALPHABET]
    inserts = [L + c + R for L, R in splits for c in ALPHABET]
    return set(deletes + transposes + replaces + inserts)


class CandidateGenerator:
    """Generates candidate corrections via edit distance, phonetic indexing, and confusion sets."""

    CACHE_VERSION = 3

    def __init__(self, vocab: VocabularyResource) -> None:
        self.vocab = vocab
        self.metaphone_index: Dict[str, List[str]] = defaultdict(list)
        self.soundex_index: Dict[str, List[str]] = defaultdict(list)
        self.confusion_map: Dict[str, Set[str]] = defaultdict(set)

        self._build_confusion_map()
        self._load_or_build_phonetic_index()

    def _build_confusion_map(self) -> None:
        for group in CONFUSION_GROUPS:
            for w in group:
                for other in group:
                    if other != w:
                        self.confusion_map[w].add(other)

    def _load_or_build_phonetic_index(self) -> None:
        cache_path = os.path.join(self.vocab.cache_dir, f"phonetic_v{self.CACHE_VERSION}.pkl")
        if os.path.exists(cache_path):
            try:
                with open(cache_path, "rb") as f:
                    data = pickle.load(f)
                self.metaphone_index = data["metaphone"]
                self.soundex_index = data["soundex"]
                return
            except Exception:
                pass

        for word in self.vocab.valid_words:
            if not word.isalpha():
                continue
            try:
                mp = jellyfish.metaphone(word)
                sx = jellyfish.soundex(word)
                if mp:
                    self.metaphone_index[mp].append(word)
                if sx:
                    self.soundex_index[sx].append(word)
            except Exception:
                continue

        # Sort each bucket by corpus frequency descending for fast pruning
        for idx in (self.metaphone_index, self.soundex_index):
            for key in idx:
                idx[key].sort(key=lambda w: self.vocab.word_freq.get(w, 0), reverse=True)

        try:
            with open(cache_path, "wb") as f:
                pickle.dump(
                    {"metaphone": dict(self.metaphone_index), "soundex": dict(self.soundex_index)},
                    f,
                )
        except Exception:
            pass

    def phonetic_similarity(self, s1: str, s2: str) -> float:
        """Return phonetic similarity score in [0, 1]."""
        a, b = s1.lower(), s2.lower()
        if not a.isalpha() or not b.isalpha():
            return 0.0
        mp1, mp2 = jellyfish.metaphone(a), jellyfish.metaphone(b)
        if mp1 and mp1 == mp2:
            return 1.0
        sx1, sx2 = jellyfish.soundex(a), jellyfish.soundex(b)
        if sx1 and sx1 == sx2:
            return 0.65
        if mp1 and mp2:
            dist = damerau_levenshtein(mp1, mp2)
            max_len = max(len(mp1), len(mp2), 1)
            sim = max(0.0, 1.0 - dist / max_len)
            return 0.5 * sim if sim >= 0.5 else 0.0
        return 0.0

    def generate_nonword_candidates(self, word: str, max_candidates: int = 25) -> List[str]:
        """Generate candidates for an out-of-vocabulary word."""
        lw = word.lower()
        candidates: Set[str] = set()

        # 1. Exact edit-distance 1
        e1 = _edits1(lw)
        known_e1 = e1 & self.vocab.valid_words
        candidates.update(known_e1)

        # 2. Phonetic matches (Metaphone exact + Soundex filtered by edit distance <= 3)
        phonetic_hits: List[str] = []
        if lw.isalpha():
            mp = jellyfish.metaphone(lw)
            sx = jellyfish.soundex(lw)
            for cand in self.metaphone_index.get(mp, [])[:200]:
                if damerau_levenshtein(lw, cand) <= 3:
                    candidates.add(cand)
                    phonetic_hits.append(cand)
            for cand in self.soundex_index.get(sx, [])[:60]:
                if damerau_levenshtein(lw, cand) <= 2:
                    candidates.add(cand)

        # 3. Edit-distance 2
        if len(lw) <= 13:
            for e1_str in e1:
                for e2_str in _edits1(e1_str):
                    if e2_str in self.vocab.valid_words:
                        candidates.add(e2_str)

        candidates.discard(lw)
        if not candidates:
            return []

        # Sort phonetic hits by lexical closeness + corpus frequency so common words like 'phone' lead
        phonetic_hits = sorted(
            set(phonetic_hits) - {lw},
            key=lambda c: (weighted_edit_distance(lw, c) - 0.60 * self.vocab.log_frequency_score(c)),
        )

        # Pre-sort by weighted edit distance, phonetic match, and frequency so common words stay in top-N
        ranked_pre = sorted(
            candidates,
            key=lambda c: (
                weighted_edit_distance(lw, c)
                - 0.55 * self.phonetic_similarity(lw, c)
                - 0.55 * self.vocab.log_frequency_score(c),
            ),
        )
        # Guarantee top phonetic matches stay in shortlist alongside top edit-distance matches
        head_limit = max(1, max_candidates - min(5, len(phonetic_hits)))
        selected = ranked_pre[:head_limit]
        for ph in phonetic_hits[:5]:
            if ph not in selected:
                selected.append(ph)
        return selected[:max_candidates]

    def generate_realword_candidates(self, word: str, max_candidates: int = 10) -> List[str]:
        """Generate confusion-set and edit-distance-1 neighbors for a valid word."""
        lw = word.lower()
        candidates: Set[str] = set()

        # 1. Confusion set homophones / near-homophones
        if lw in self.confusion_map:
            candidates.update(self.confusion_map[lw])

        # 2. Edit-distance-1 frequent lexical neighbors (skip very short <= 2 char words unless in confusion map)
        if len(lw) >= 3:
            e1 = _edits1(lw) & self.vocab.frequent_words
            candidates.update(e1)

        # 3. Exact Metaphone homophones in frequent_words
        if lw.isalpha() and len(lw) >= 3:
            mp = jellyfish.metaphone(lw)
            for cand in self.metaphone_index.get(mp, [])[:15]:
                if cand in self.vocab.frequent_words and damerau_levenshtein(lw, cand) <= 2:
                    candidates.add(cand)

        candidates.discard(lw)
        if not candidates:
            return []

        ranked_pre = sorted(
            candidates,
            key=lambda c: (
                0 if c in self.confusion_map.get(lw, set()) else 1,
                weighted_edit_distance(lw, c),
                -self.vocab.log_frequency_score(c),
            ),
        )
        return ranked_pre[:max_candidates]
