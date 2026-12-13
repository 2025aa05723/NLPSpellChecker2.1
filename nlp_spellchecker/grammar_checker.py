"""Lightweight Grammar Checker and Dual-Strategy Grammar-Aware Spell-Checking Pipelines."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Tuple

import nltk
from nltk.stem import WordNetLemmatizer

from .spell_checker import IntelligentSpellChecker, match_casing, split_sentences_with_spans, tokenize_with_spans


IRREGULAR_PLURALS: Dict[str, str] = {
    "child": "children", "man": "men", "woman": "women", "person": "people",
    "tooth": "teeth", "foot": "feet", "mouse": "mice", "goose": "geese",
    "criterion": "criteria", "phenomenon": "phenomena", "analysis": "analyses",
    "thesis": "theses", "hypothesis": "hypotheses", "index": "indices",
    "matrix": "matrices", "vertex": "vertices", "appendix": "appendices",
    "leaf": "leaves", "knife": "knives", "wife": "wives", "life": "lives",
}
IRREGULAR_SINGULARS: Dict[str, str] = {v: k for k, v in IRREGULAR_PLURALS.items()}

MASS_OR_INVARIANT_NOUNS = {
    "information", "advice", "research", "software", "hardware", "equipment",
    "furniture", "knowledge", "news", "series", "species", "physics",
    "mathematics", "statistics", "economics", "linguistics", "genomics",
    "data", "feedback", "evidence", "traffic", "music", "progress", "money",
    "water", "air", "time", "work", "homework", "sheep", "deer", "fish",
}

IRREGULAR_3SG_VERBS: Dict[str, str] = {
    "be": "is", "am": "is", "are": "is", "have": "has", "do": "does", "go": "goes",
}
IRREGULAR_BASE_VERBS: Dict[str, str] = {
    "is": "be", "are": "be", "was": "be", "were": "be", "am": "be",
    "has": "have", "had": "have", "does": "do", "did": "do", "goes": "go", "went": "go",
}
IRREGULAR_PAST_VERBS: Dict[str, str] = {
    "be": "was", "is": "was", "am": "was", "are": "were",
    "go": "went", "goes": "went", "have": "had", "has": "had",
    "do": "did", "does": "did", "write": "wrote", "writes": "wrote",
    "see": "saw", "sees": "saw", "take": "took", "takes": "took",
    "make": "made", "makes": "made", "give": "gave", "gives": "gave",
    "come": "came", "comes": "came", "run": "ran", "runs": "ran",
    "eat": "ate", "eats": "ate", "buy": "bought", "buys": "bought",
    "bring": "brought", "brings": "brought", "think": "thought", "thinks": "thought",
    "teach": "taught", "teaches": "taught", "send": "sent", "sends": "sent",
    "build": "built", "builds": "built", "find": "found", "finds": "found",
    "tell": "told", "tells": "told", "say": "said", "says": "said",
    "speak": "spoke", "speaks": "spoke", "begin": "began", "begins": "began",
    "keep": "kept", "keeps": "kept", "leave": "left", "leaves": "left",
    "meet": "met", "meets": "met", "read": "read", "know": "knew", "knows": "knew",
}

SILENT_H_WORDS = {"hour", "hours", "honest", "honestly", "honor", "honour", "heir", "heirs", "herb"}
CONSONANT_U_PREFIXES = ("uni", "use", "usu", "eur", "eul", "eup", "one", "once")
AN_ACRONYMS = {"mba", "nlp", "ml", "llm", "http", "https", "html", "sql", "f1", "rnn", "lstm", "ssd", "api"}

PREPOSITION_FIXES: List[Tuple[Tuple[str, str], str, str]] = [
    (("interested", "on"), "in", "Collocation: 'interested in' instead of 'interested on'"),
    (("depend", "of"), "on", "Collocation: 'depend on' instead of 'depend of'"),
    (("depends", "of"), "on", "Collocation: 'depends on' instead of 'depends of'"),
    (("depended", "of"), "on", "Collocation: 'depended on' instead of 'depended of'"),
    (("according", "with"), "to", "Collocation: 'according to' instead of 'according with'"),
    (("married", "with"), "to", "Collocation: 'married to' instead of 'married with'"),
    (("superior", "than"), "to", "Collocation: 'superior to' instead of 'superior than'"),
    (("inferior", "than"), "to", "Collocation: 'inferior to' instead of 'inferior than'"),
    (("similar", "with"), "to", "Collocation: 'similar to' instead of 'similar with'"),
    (("arrive", "to"), "at", "Preposition: 'arrive at/in' instead of 'arrive to'"),
    (("arrived", "to"), "at", "Preposition: 'arrived at/in' instead of 'arrived to'"),
    (("good", "in"), "at", "Preposition: 'good at' instead of 'good in' for skills/subjects"),
    (("afraid", "from"), "of", "Preposition: 'afraid of' instead of 'afraid from'"),
    (("consist", "on"), "of", "Preposition: 'consist of' instead of 'consist on'"),
    (("consists", "on"), "of", "Preposition: 'consists of' instead of 'consists on'"),
]

PAST_TIME_MARKERS = {"yesterday", "ago", "earlier", "previously"}
PAST_BIGRAM_MARKERS = {("last", "week"), ("last", "month"), ("last", "year"), ("last", "night")}

MODALS_AND_AUX = {"will", "would", "can", "could", "should", "shall", "may", "might", "must", "did", "does", "do"}


@dataclass
class GrammarIssue:
    token_index: int
    original: str
    replacement: str
    category: str  # subject_verb_agreement | incorrect_article | singular_plural_disagreement | tense_inconsistency | preposition_error | incorrect_word_form
    explanation: str
    sentence_index: int


class LightweightGrammarChecker:
    """Rule + POS + WordNet morphological lightweight grammar checker across 6 categories."""

    def __init__(self) -> None:
        self.lemmatizer = WordNetLemmatizer()

    @staticmethod
    def _needs_an(next_word: str) -> bool:
        lw = next_word.lower()
        if not lw or not lw[0].isalpha():
            return False
        if lw in AN_ACRONYMS:
            return True
        if lw in SILENT_H_WORDS:
            return True
        if lw.startswith(CONSONANT_U_PREFIXES):
            return False
        return lw[0] in "aeiou"

    def _to_3sg_verb(self, verb: str) -> str:
        lv = verb.lower()
        if lv in IRREGULAR_3SG_VERBS:
            return IRREGULAR_3SG_VERBS[lv]
        base = self.lemmatizer.lemmatize(lv, "v")
        if base in IRREGULAR_3SG_VERBS:
            return IRREGULAR_3SG_VERBS[base]
        if base.endswith(("s", "sh", "ch", "x", "z", "o")):
            return base + "es"
        if base.endswith("y") and len(base) > 2 and base[-2] not in "aeiou":
            return base[:-1] + "ies"
        return base + "s"

    def _to_base_verb(self, verb: str) -> str:
        lv = verb.lower()
        if lv in IRREGULAR_BASE_VERBS:
            return IRREGULAR_BASE_VERBS[lv]
        return self.lemmatizer.lemmatize(lv, "v")

    def _to_past_verb(self, verb: str) -> str:
        lv = verb.lower()
        if lv in IRREGULAR_PAST_VERBS:
            return IRREGULAR_PAST_VERBS[lv]
        base = self._to_base_verb(lv)
        if base in IRREGULAR_PAST_VERBS:
            return IRREGULAR_PAST_VERBS[base]
        if base.endswith("e"):
            return base + "d"
        if base.endswith("y") and len(base) > 2 and base[-2] not in "aeiou":
            return base[:-1] + "ied"
        if (
            len(base) >= 3
            and base[-1] not in "aeiouwxy"
            and base[-2] in "aeiou"
            and base[-3] not in "aeiou"
            and base not in {"visit", "open", "listen", "happen", "offer", "enter", "deliver", "develop", "submit"}
        ):
            # conservative doubling only for short stressed verbs
            if len(base) <= 4:
                return base + base[-1] + "ed"
        if base == "submit":
            return "submitted"
        if base == "plan":
            return "planned"
        if base == "stop":
            return "stopped"
        return base + "ed"

    def _to_singular_noun(self, noun: str) -> str:
        ln = noun.lower()
        if ln in IRREGULAR_SINGULARS:
            return IRREGULAR_SINGULARS[ln]
        if ln in MASS_OR_INVARIANT_NOUNS:
            return ln
        lemma = self.lemmatizer.lemmatize(ln, "n")
        return lemma

    def _to_plural_noun(self, noun: str) -> str:
        ln = noun.lower()
        if ln in IRREGULAR_PLURALS:
            return IRREGULAR_PLURALS[ln]
        if ln in MASS_OR_INVARIANT_NOUNS:
            return ln
        if ln.endswith(("s", "sh", "ch", "x", "z")):
            return ln + "es"
        if ln.endswith("y") and len(ln) > 2 and ln[-2] not in "aeiou":
            return ln[:-1] + "ies"
        return ln + "s"

    def check_text(self, text: str) -> Dict[str, Any]:
        """Detect and correct lightweight grammatical errors while preserving spans."""
        all_tokens = tokenize_with_spans(text)
        sent_spans = split_sentences_with_spans(text)

        def find_sent_idx(pos: int) -> int:
            for idx, (s_start, s_end, _) in enumerate(sent_spans):
                if s_start <= pos < s_end:
                    return idx
            return max(0, len(sent_spans) - 1)

        sent_token_indices: Dict[int, List[int]] = {}
        for tid, tok in enumerate(all_tokens):
            if not tok["is_space"]:
                s_idx = find_sent_idx(tok["start"])
                sent_token_indices.setdefault(s_idx, []).append(tid)

        replacements: Dict[int, str] = {}
        issues: List[GrammarIssue] = []

        for s_idx, tids in sent_token_indices.items():
            sent_words = [all_tokens[i]["text"] for i in tids]
            lower_words = [w.lower() for w in sent_words]
            tagged = nltk.pos_tag(sent_words)

            has_past_marker = any(lw in PAST_TIME_MARKERS for lw in lower_words) or any(
                (lower_words[k], lower_words[k + 1]) in PAST_BIGRAM_MARKERS
                for k in range(len(lower_words) - 1)
            )

            for i in range(len(sent_words)):
                tid = tids[i]
                if tid in replacements:
                    continue
                w = sent_words[i]
                lw = lower_words[i]
                tag = tagged[i][1]

                if not all_tokens[tid]["is_word"]:
                    continue

                # 1. Incorrect Article (a vs an)
                if lw in {"a", "an"} and i + 1 < len(sent_words) and all_tokens[tids[i + 1]]["is_word"]:
                    next_w = sent_words[i + 1]
                    should_be_an = self._needs_an(next_w)
                    if lw == "a" and should_be_an:
                        rep = match_casing(w, "an")
                        replacements[tid] = rep
                        issues.append(GrammarIssue(
                            tid, w, rep, "incorrect_article",
                            f"Use article 'an' before vowel sound in '{next_w}'.", s_idx
                        ))
                        continue
                    if lw == "an" and not should_be_an:
                        rep = match_casing(w, "a")
                        replacements[tid] = rep
                        issues.append(GrammarIssue(
                            tid, w, rep, "incorrect_article",
                            f"Use article 'a' before consonant sound in '{next_w}'.", s_idx
                        ))
                        continue

                # 2. Preposition & Word-Form Errors
                if i + 1 < len(sent_words):
                    next_lw = lower_words[i + 1]
                    for (w1, w2), fixed_prep, expl in PREPOSITION_FIXES:
                        if lw == w1 and next_lw == w2:
                            tid_next = tids[i + 1]
                            if tid_next not in replacements:
                                rep = match_casing(sent_words[i + 1], fixed_prep)
                                replacements[tid_next] = rep
                                issues.append(GrammarIssue(
                                    tid_next, sent_words[i + 1], rep, "preposition_error", expl, s_idx
                                ))

                    # Comparative / Superlative double marking: "more faster" / "most easiest"
                    if lw == "more" and next_lw.endswith("er") and tagged[i + 1][1] in {"JJR", "RBR"}:
                        replacements[tid] = ""  # delete redundant 'more'
                        issues.append(GrammarIssue(
                            tid, w, "", "incorrect_word_form",
                            f"Remove redundant comparative 'more' before '{sent_words[i + 1]}'.", s_idx
                        ))
                        continue
                    if lw == "most" and next_lw.endswith("est") and tagged[i + 1][1] in {"JJS", "RBS"}:
                        replacements[tid] = ""
                        issues.append(GrammarIssue(
                            tid, w, "", "incorrect_word_form",
                            f"Remove redundant superlative 'most' before '{sent_words[i + 1]}'.", s_idx
                        ))
                        continue

                # 3. Determiner-Noun Singular/Plural Disagreement
                if lw in {"a", "an", "each", "every", "this", "that", "one", "another"} and i + 1 < len(sent_words):
                    next_tid = tids[i + 1]
                    next_w = sent_words[i + 1]
                    next_lw = lower_words[i + 1]
                    next_tag = tagged[i + 1][1]
                    if (
                        next_tag == "NNS"
                        and next_lw not in MASS_OR_INVARIANT_NOUNS
                        and next_lw.endswith("s")
                        and not next_w[0].isupper()
                        and next_tid not in replacements
                    ):
                        # Check it's not a plural head after "one of" etc. (already checked i+1 directly)
                        sing = self._to_singular_noun(next_w)
                        if sing != next_lw:
                            rep = match_casing(next_w, sing)
                            replacements[next_tid] = rep
                            issues.append(GrammarIssue(
                                next_tid, next_w, rep, "singular_plural_disagreement",
                                f"Singular determiner '{w}' requires singular noun '{rep}' instead of '{next_w}'.", s_idx
                            ))

                if lw in {"many", "several", "few", "both", "these", "those", "two", "three", "four", "five", "ten"} and i + 1 < len(sent_words):
                    next_tid = tids[i + 1]
                    next_w = sent_words[i + 1]
                    next_lw = lower_words[i + 1]
                    next_tag = tagged[i + 1][1]
                    following_tag = tagged[i + 2][1] if i + 2 < len(sent_words) else ""
                    # Avoid modifying noun adjuncts like "two project managers"
                    is_compound_modifier = following_tag.startswith("NN")
                    if (
                        next_tag == "NN"
                        and not is_compound_modifier
                        and next_lw not in MASS_OR_INVARIANT_NOUNS
                        and not next_w[0].isupper()
                        and len(next_lw) >= 3
                        and next_tid not in replacements
                    ):
                        plur = self._to_plural_noun(next_w)
                        if plur != next_lw:
                            rep = match_casing(next_w, plur)
                            replacements[next_tid] = rep
                            issues.append(GrammarIssue(
                                next_tid, next_w, rep, "singular_plural_disagreement",
                                f"Plural quantifier '{w}' requires plural noun '{rep}' instead of '{next_w}'.", s_idx
                            ))

                # 4. Tense Inconsistency & Modal/Auxiliary Verb Form
                # 4a: Modal / did / does / do + non-base verb
                if lw in MODALS_AND_AUX and i + 1 < len(sent_words):
                    next_tid = tids[i + 1]
                    next_w = sent_words[i + 1]
                    next_lw = lower_words[i + 1]
                    next_tag = tagged[i + 1][1]
                    if (
                        next_tag in {"VBZ", "VBD"}
                        or next_lw in {"goes", "went", "wrote", "did", "has", "is", "are", "was", "were"}
                    ) and next_tid not in replacements:
                        base = self._to_base_verb(next_w)
                        if base != next_lw:
                            rep = match_casing(next_w, base)
                            replacements[next_tid] = rep
                            issues.append(GrammarIssue(
                                next_tid, next_w, rep, "tense_inconsistency",
                                f"Auxiliary/modal '{w}' requires base verb '{rep}' instead of '{next_w}'.", s_idx
                            ))
                            continue

                # 4b: "to" + inflected past/3sg verb (e.g., "to wrote", "to goes")
                if lw == "to" and i + 1 < len(sent_words):
                    next_tid = tids[i + 1]
                    next_w = sent_words[i + 1]
                    next_lw = lower_words[i + 1]
                    next_tag = tagged[i + 1][1]
                    if next_tag in {"VBD", "VBZ"} and next_lw not in {"left", "right", "work", "start"} and next_tid not in replacements:
                        base = self._to_base_verb(next_w)
                        if base != next_lw:
                            rep = match_casing(next_w, base)
                            replacements[next_tid] = rep
                            issues.append(GrammarIssue(
                                next_tid, next_w, rep, "incorrect_word_form",
                                f"Infinitive marker 'to' requires base verb '{rep}' instead of '{next_w}'.", s_idx
                            ))
                            continue

                # 4c: Explicit past time marker in sentence + present tense verb (e.g., "She go yesterday")
                if has_past_marker and i >= 1 and tag in {"VB", "VBP", "VBZ"}:
                    prev_lw = lower_words[i - 1]
                    if prev_lw not in MODALS_AND_AUX and prev_lw != "to":
                        # Check subject before verb
                        prev_tag = tagged[i - 1][1]
                        if prev_tag in {"PRP", "NN", "NNS", "NNP", "NNPS"} and lw not in {"want", "need"}:
                            past = self._to_past_verb(w)
                            if past != lw:
                                rep = match_casing(w, past)
                                replacements[tid] = rep
                                issues.append(GrammarIssue(
                                    tid, w, rep, "tense_inconsistency",
                                    f"Past time context requires past-tense verb '{rep}' instead of '{w}'.", s_idx
                                ))
                                continue

                # 5. Subject-Verb Agreement
                # 5a: Singular subject (he/she/it or DT + NN) + bare/plural present verb
                if i >= 1 and not has_past_marker and tag in {"VB", "VBP"} and lower_words[i - 1] not in MODALS_AND_AUX and lower_words[i - 1] != "to":
                    prev_lw = lower_words[i - 1]
                    prev_tag = tagged[i - 1][1]
                    is_singular_subj = prev_lw in {"he", "she", "it", "everyone", "everybody", "someone", "nobody", "each"} or (
                        prev_tag in {"NN", "NNP"} and (i == 1 or lower_words[i - 2] in {"the", "a", "an", "this", "that", "every", "each", "my", "his", "her", "our"})
                    )
                    if is_singular_subj and lw not in {"can", "will", "should", "would", "could", "may", "might", "must"}:
                        if lw in {"are", "were"}:
                            v3 = "is" if lw == "are" else "was"
                        else:
                            v3 = self._to_3sg_verb(w)
                        if v3 != lw:
                            rep = match_casing(w, v3)
                            replacements[tid] = rep
                            issues.append(GrammarIssue(
                                tid, w, rep, "subject_verb_agreement",
                                f"Singular subject '{sent_words[i - 1]}' requires 3rd-person singular verb '{rep}'.", s_idx
                            ))
                            continue

                # 5b: Plural subject (they/we/you or NNS) + singular verb (is/was/has/does/VBZ)
                if i >= 1 and (tag == "VBZ" or lw in {"is", "was", "has", "does"}):
                    prev_lw = lower_words[i - 1]
                    prev_tag = tagged[i - 1][1]
                    is_plural_subj = prev_lw in {"they", "we", "you", "these", "those"} or (
                        prev_tag in {"NNS", "NNPS"} and prev_lw not in MASS_OR_INVARIANT_NOUNS
                    )
                    if is_plural_subj:
                        plural_map = {"is": "are", "was": "were", "has": "have", "does": "do"}
                        rep_lw = plural_map.get(lw, self._to_base_verb(w))
                        if rep_lw != lw:
                            rep = match_casing(w, rep_lw)
                            replacements[tid] = rep
                            issues.append(GrammarIssue(
                                tid, w, rep, "subject_verb_agreement",
                                f"Plural subject '{sent_words[i - 1]}' requires plural verb '{rep}'.", s_idx
                            ))
                            continue

        # Reconstruct corrected text cleanly (handling empty replacements like deleted 'more')
        corrected_parts: List[str] = []
        skip_next_space = False
        for tid, tok in enumerate(all_tokens):
            if skip_next_space and tok["is_space"]:
                skip_next_space = False
                continue
            skip_next_space = False
            if tid in replacements:
                rep = replacements[tid]
                if rep == "":
                    skip_next_space = True
                else:
                    corrected_parts.append(rep)
            else:
                corrected_parts.append(tok["text"])

        return {
            "original_text": text,
            "corrected_text": "".join(corrected_parts),
            "issues": [asdict(iss) for iss in issues],
        }


class GrammarAwarePipeline:
    """Executes and compares Strategy 1 (Spell -> Grammar) and Strategy 2 (Grammar -> Spell)."""

    def __init__(
        self,
        spell_checker: Optional[IntelligentSpellChecker] = None,
        grammar_checker: Optional[LightweightGrammarChecker] = None,
    ) -> None:
        self.spell_checker = spell_checker or IntelligentSpellChecker()
        self.grammar_checker = grammar_checker or LightweightGrammarChecker()

    def run_strategy_1(self, text: str) -> Dict[str, Any]:
        """Strategy 1: Spelling correction followed by grammar correction."""
        spell_res = self.spell_checker.check_text(text)
        intermediate = spell_res["corrected_text"]
        gram_res = self.grammar_checker.check_text(intermediate)
        final = gram_res["corrected_text"]
        return {
            "strategy": "spell_then_grammar",
            "original_text": text,
            "intermediate_text": intermediate,
            "final_text": final,
            "spell_errors": spell_res["errors"],
            "grammar_issues": gram_res["issues"],
        }

    def run_strategy_2(self, text: str) -> Dict[str, Any]:
        """Strategy 2: Grammar correction followed by spelling correction."""
        gram_res = self.grammar_checker.check_text(text)
        intermediate = gram_res["corrected_text"]
        spell_res = self.spell_checker.check_text(intermediate)
        final = spell_res["corrected_text"]
        return {
            "strategy": "grammar_then_spell",
            "original_text": text,
            "intermediate_text": intermediate,
            "final_text": final,
            "grammar_issues": gram_res["issues"],
            "spell_errors": spell_res["errors"],
        }
