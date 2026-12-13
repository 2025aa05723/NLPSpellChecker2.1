"""Intelligent Context-Aware Spell Checker and Conventional Baseline Spell Checker."""

from __future__ import annotations

import re
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional, Tuple

import nltk

from .candidate_gen import (
    CandidateGenerator,
    classify_edit_operations,
    damerau_levenshtein,
    weighted_edit_distance,
)
from .language_model import ContextualScorer
from .vocabulary import VocabularyResource


TOKEN_PATTERN = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?(?:-[A-Za-z]+)*|\d+(?:\.\d+)?|[^\w\s]|\s+")
WORD_PATTERN = re.compile(r"^[A-Za-z]+(?:'[A-Za-z]+)?(?:-[A-Za-z]+)*$")


def match_casing(source: str, target: str) -> str:
    """Apply source token's capitalization pattern onto target word."""
    if not source or not target:
        return target
    if source.isupper() and len(source) > 1:
        return target.upper()
    if source[0].isupper():
        return target[0].upper() + target[1:]
    return target.lower()


def tokenize_with_spans(text: str) -> List[Dict[str, Any]]:
    """Tokenize text while preserving exact character offsets and whitespace."""
    tokens = []
    for m in TOKEN_PATTERN.finditer(text):
        tok = m.group(0)
        tokens.append(
            {
                "text": tok,
                "start": m.start(),
                "end": m.end(),
                "is_space": tok.isspace(),
                "is_word": bool(WORD_PATTERN.match(tok)),
            }
        )
    return tokens


def split_sentences_with_spans(text: str) -> List[Tuple[int, int, str]]:
    """Split multi-sentence text into (start, end, sentence_text) spans."""
    if not text.strip():
        return []
    raw_sents = nltk.sent_tokenize(text)
    spans: List[Tuple[int, int, str]] = []
    cursor = 0
    for s in raw_sents:
        idx = text.find(s, cursor)
        if idx == -1:
            idx = cursor
        end = idx + len(s)
        spans.append((idx, end, s))
        cursor = end
    return spans


@dataclass
class CandidateItem:
    word: str
    total_score: float
    lexical_score: float
    phonetic_score: float
    context_score: float
    freq_score: float
    mlm_logp: float
    edit_distance: int
    edit_ops: List[str]
    explanation: str


@dataclass
class TokenAnalysis:
    token_id: int
    original: str
    start: int
    end: int
    sentence_index: int
    status: str  # "valid", "protected", "non_word_error", "real_word_error", "retained_low_evidence"
    recommended: str
    confidence: float
    explanation: str
    candidates: List[CandidateItem] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        return d


class IntelligentSpellChecker:
    """Hybrid Intelligent Spell Checker combining Damerau-Levenshtein, Phonetics, N-gram/POS, and DistilBERT MLM."""

    # Justified ranking weights for non-word candidate scoring
    W_LEX = 0.40
    W_PHON = 0.15
    W_CTX = 0.35
    W_FREQ = 0.10

    # Abstention / retention thresholds
    NONWORD_MIN_CONFIDENCE = 0.42
    NONWORD_MAX_WEIGHTED_DIST = 2.40
    REALWORD_MIN_DELTA_MLM = 3.20       # ~24x contextual probability gain for general real-word neighbors
    REALWORD_CONFUSION_DELTA_MLM = 1.60 # ~5x gain for known homophone/confusion pairs
    REALWORD_MAX_ORIG_MLM = -2.20       # Do not replace words that already fit well in context
    REALWORD_MIN_CAND_MLM = -7.50       # Candidate itself must be contextually plausible

    def __init__(
        self,
        vocab: Optional[VocabularyResource] = None,
        use_transformer: bool = True,
    ) -> None:
        self.vocab = vocab or VocabularyResource()
        self.cand_gen = CandidateGenerator(self.vocab)
        self.scorer = ContextualScorer(self.vocab, use_transformer=use_transformer)

    def _lexical_similarity(self, orig: str, cand: str) -> float:
        w_dist = weighted_edit_distance(orig, cand)
        max_len = max(len(orig), len(cand), 1)
        sim = max(0.0, 1.0 - (w_dist / max_len))
        # Slight bonus for matching first letter (humans rarely mistype first character)
        if orig and cand and orig[0].lower() == cand[0].lower():
            sim = min(1.0, sim + 0.06)
        return round(sim, 4)

    def _build_explanation(
        self,
        orig: str,
        cand: str,
        edit_dist: int,
        ops: List[str],
        phon_score: float,
        ctx_score: float,
        is_real_word: bool,
        delta_mlm: float = 0.0,
    ) -> str:
        op_labels = {
            "transposition": "adjacent letter transposition",
            "substitution": "character substitution",
            "deletion_in_input": "missing character (deletion)",
            "insertion_in_input": "extra character (insertion)",
            "phonetic_match": "phonetic match",
        }
        op_desc = ", ".join(op_labels.get(o, o) for o in ops if o != "identical")
        if is_real_word:
            return (
                f"Real-word contextual fit: '{cand}' fits the surrounding sentence context "
                f"substantially better than '{orig}' (ΔlogP={delta_mlm:+.2f}, "
                f"edit distance={edit_dist}{' , homophone/confusion pair' if phon_score >= 0.65 else ''})."
            )
        phon_note = " with matching pronunciation" if phon_score >= 0.99 else ""
        return (
            f"Corrected via {op_desc or 'lexical edit'} (Damerau-Levenshtein d={edit_dist}){phon_note}; "
            f"contextual fit={ctx_score:.2f}."
        )

    def check_text(self, text: str) -> Dict[str, Any]:
        """Analyze multi-sentence text and return token analyses, recommendations, and corrected text."""
        all_tokens = tokenize_with_spans(text)
        sent_spans = split_sentences_with_spans(text)

        def find_sent_idx(pos: int) -> int:
            for idx, (s_start, s_end, _) in enumerate(sent_spans):
                if s_start <= pos < s_end:
                    return idx
            return max(0, len(sent_spans) - 1)

        # Group non-whitespace tokens per sentence for contextual scoring
        sent_token_indices: Dict[int, List[int]] = {}
        for tid, tok in enumerate(all_tokens):
            if not tok["is_space"]:
                s_idx = find_sent_idx(tok["start"])
                tok["sentence_index"] = s_idx
                sent_token_indices.setdefault(s_idx, []).append(tid)
            else:
                tok["sentence_index"] = find_sent_idx(tok["start"])

        analyses: Dict[int, TokenAnalysis] = {}

        # Working copy of surface token strings per sentence (updated after Pass 1 non-word fixes)
        working_surfaces = [t["text"] for t in all_tokens]

        # PASS 1: Non-word detection, protection check, and candidate ranking
        for s_idx, tids in sent_token_indices.items():
            sent_nonspace_tokens = [all_tokens[i]["text"] for i in tids]
            pos_tags = nltk.pos_tag(sent_nonspace_tokens)
            word_positions = [pos for pos, tid in enumerate(tids) if all_tokens[tid]["is_word"]]

            for pos_in_sent, tid in enumerate(tids):
                tok_info = all_tokens[tid]
                if not tok_info["is_word"]:
                    continue

                surface = tok_info["text"]
                lw = surface.lower()

                protected, prot_reason = self.vocab.is_protected_token(
                    surface, pos_in_sent, sent_nonspace_tokens, pos_tags
                )
                if protected:
                    analyses[tid] = TokenAnalysis(
                        token_id=tid,
                        original=surface,
                        start=tok_info["start"],
                        end=tok_info["end"],
                        sentence_index=s_idx,
                        status="protected",
                        recommended=surface,
                        confidence=1.0,
                        explanation=f"Retained unchanged: {prot_reason}.",
                        candidates=[],
                    )
                    continue

                if self.vocab.is_valid_word(surface):
                    continue  # Defer valid words to Pass 2 real-word check

                # Non-word token! Generate candidates
                raw_cands = self.cand_gen.generate_nonword_candidates(surface, max_candidates=25)
                if not raw_cands:
                    analyses[tid] = TokenAnalysis(
                        token_id=tid,
                        original=surface,
                        start=tok_info["start"],
                        end=tok_info["end"],
                        sentence_index=s_idx,
                        status="retained_low_evidence",
                        recommended=surface,
                        confidence=0.0,
                        explanation="Retained original word: no plausible dictionary or phonetic candidates found.",
                        candidates=[],
                    )
                    continue

                # Score candidates in sentence context
                word_pos_idx = word_positions.index(pos_in_sent)
                ctx_map = self.scorer.score_candidates_in_context(
                    sent_nonspace_tokens, word_positions, word_pos_idx, raw_cands
                )

                scored_items: List[CandidateItem] = []
                for c in raw_cands:
                    lex_s = self._lexical_similarity(lw, c)
                    phon_s = self.cand_gen.phonetic_similarity(lw, c)
                    ctx_s = ctx_map[c]["context_score"]
                    freq_s = self.vocab.log_frequency_score(c)
                    total = (
                        self.W_LEX * lex_s
                        + self.W_PHON * phon_s
                        + self.W_CTX * ctx_s
                        + self.W_FREQ * freq_s
                    )
                    dl_dist = damerau_levenshtein(lw, c)
                    ops = classify_edit_operations(lw, c)
                    cased_cand = match_casing(surface, c)
                    expl = self._build_explanation(
                        surface, cased_cand, dl_dist, ops, phon_s, ctx_s, is_real_word=False
                    )
                    scored_items.append(
                        CandidateItem(
                            word=cased_cand,
                            total_score=round(total, 4),
                            lexical_score=round(lex_s, 4),
                            phonetic_score=round(phon_s, 4),
                            context_score=round(ctx_s, 4),
                            freq_score=round(freq_s, 4),
                            mlm_logp=ctx_map[c]["mlm_logp"],
                            edit_distance=dl_dist,
                            edit_ops=ops,
                            explanation=expl,
                        )
                    )

                scored_items.sort(key=lambda x: x.total_score, reverse=True)
                best = scored_items[0]
                best_wdist = weighted_edit_distance(lw, best.word.lower())

                # Evidence threshold: retain original if edit is too distant and phonetic/contextual fit is weak
                if (
                    best.total_score < self.NONWORD_MIN_CONFIDENCE
                    or (best_wdist > self.NONWORD_MAX_WEIGHTED_DIST and best.phonetic_score < 0.85)
                ):
                    analyses[tid] = TokenAnalysis(
                        token_id=tid,
                        original=surface,
                        start=tok_info["start"],
                        end=tok_info["end"],
                        sentence_index=s_idx,
                        status="retained_low_evidence",
                        recommended=surface,
                        confidence=round(best.total_score, 4),
                        explanation=(
                            f"Retained original word '{surface}': insufficient evidence for replacement "
                            f"(top candidate '{best.word}' score={best.total_score:.2f}, weighted edit={best_wdist:.2f})."
                        ),
                        candidates=scored_items[:5],
                    )
                else:
                    analyses[tid] = TokenAnalysis(
                        token_id=tid,
                        original=surface,
                        start=tok_info["start"],
                        end=tok_info["end"],
                        sentence_index=s_idx,
                        status="non_word_error",
                        recommended=best.word,
                        confidence=best.total_score,
                        explanation=best.explanation,
                        candidates=scored_items[:5],
                    )
                    # Update working surface for cleaner Pass 2 context
                    working_surfaces[tid] = best.word

        # PASS 2: Real-word contextual error detection on Pass-1-resolved sentence context
        sentences_with_rw_fixes: set = set()
        for s_idx, tids in sent_token_indices.items():
            sent_nonspace_tokens = [working_surfaces[i] for i in tids]
            word_positions = [pos for pos, tid in enumerate(tids) if all_tokens[tid]["is_word"]]

            for pos_in_sent, tid in enumerate(tids):
                if tid in analyses:
                    continue  # Already handled as protected or non-word
                tok_info = all_tokens[tid]
                if not tok_info["is_word"]:
                    continue

                surface = tok_info["text"]
                lw = surface.lower()

                # Skip very short words not in confusion map
                if len(lw) <= 2 and lw not in self.cand_gen.confusion_map:
                    analyses[tid] = TokenAnalysis(
                        token_id=tid,
                        original=surface,
                        start=tok_info["start"],
                        end=tok_info["end"],
                        sentence_index=s_idx,
                        status="valid",
                        recommended=surface,
                        confidence=1.0,
                        explanation="Valid word.",
                    )
                    continue

                rw_cands = self.cand_gen.generate_realword_candidates(surface, max_candidates=8)
                if not rw_cands:
                    analyses[tid] = TokenAnalysis(
                        token_id=tid,
                        original=surface,
                        start=tok_info["start"],
                        end=tok_info["end"],
                        sentence_index=s_idx,
                        status="valid",
                        recommended=surface,
                        confidence=1.0,
                        explanation="Valid word.",
                    )
                    continue

                word_pos_idx = word_positions.index(pos_in_sent)
                eval_list = [lw] + rw_cands
                ctx_map = self.scorer.score_candidates_in_context(
                    sent_nonspace_tokens, word_positions, word_pos_idx, eval_list
                )

                orig_mlm = ctx_map[lw]["mlm_logp"]
                orig_ng = ctx_map[lw]["ngram_logp"]

                scored_rw: List[CandidateItem] = []
                for c in rw_cands:
                    delta_mlm = ctx_map[c]["mlm_logp"] - orig_mlm
                    delta_ng = ctx_map[c]["ngram_logp"] - orig_ng
                    in_conf_set = c in self.cand_gen.confusion_map.get(lw, set())

                    lex_s = self._lexical_similarity(lw, c)
                    phon_s = self.cand_gen.phonetic_similarity(lw, c)
                    ctx_s = ctx_map[c]["context_score"]
                    freq_s = self.vocab.log_frequency_score(c)

                    # For real-word comparison, emphasize contextual superiority + lexical closeness
                    total = 0.55 * ctx_s + 0.25 * lex_s + 0.12 * phon_s + 0.08 * freq_s
                    dl_dist = damerau_levenshtein(lw, c)
                    ops = classify_edit_operations(lw, c)
                    cased_cand = match_casing(surface, c)

                    # Determine whether candidate genuinely passes the abstention gate
                    req_delta = (
                        self.REALWORD_CONFUSION_DELTA_MLM if in_conf_set else self.REALWORD_MIN_DELTA_MLM
                    )
                    # If transformer is disabled, fall back to strong N-gram + POS gain
                    if not self.scorer.use_transformer:
                        passes_gate = (delta_ng > 3.5) and (ctx_map[c]["pos_score"] > ctx_map[lw]["pos_score"] + 0.15)
                    else:
                        passes_gate = (
                            (orig_mlm < self.REALWORD_MAX_ORIG_MLM)
                            and (ctx_map[c]["mlm_logp"] >= self.REALWORD_MIN_CAND_MLM)
                            and (delta_mlm >= req_delta)
                            and (delta_ng >= -1.0 or in_conf_set)
                        )

                    if passes_gate:
                        expl = self._build_explanation(
                            surface, cased_cand, dl_dist, ops, phon_s, ctx_s,
                            is_real_word=True, delta_mlm=delta_mlm
                        )
                        scored_rw.append(
                            CandidateItem(
                                word=cased_cand,
                                total_score=round(total, 4),
                                lexical_score=round(lex_s, 4),
                                phonetic_score=round(phon_s, 4),
                                context_score=round(ctx_s, 4),
                                freq_score=round(freq_s, 4),
                                mlm_logp=ctx_map[c]["mlm_logp"],
                                edit_distance=dl_dist,
                                edit_ops=ops,
                                explanation=expl,
                            )
                        )

                if scored_rw:
                    scored_rw.sort(key=lambda x: (x.mlm_logp, x.total_score), reverse=True)
                    best_rw = scored_rw[0]
                    analyses[tid] = TokenAnalysis(
                        token_id=tid,
                        original=surface,
                        start=tok_info["start"],
                        end=tok_info["end"],
                        sentence_index=s_idx,
                        status="real_word_error",
                        recommended=best_rw.word,
                        confidence=best_rw.total_score,
                        explanation=best_rw.explanation,
                        candidates=scored_rw[:5],
                    )
                    working_surfaces[tid] = best_rw.word
                    sentences_with_rw_fixes.add(s_idx)
                else:
                    analyses[tid] = TokenAnalysis(
                        token_id=tid,
                        original=surface,
                        start=tok_info["start"],
                        end=tok_info["end"],
                        sentence_index=s_idx,
                        status="valid",
                        recommended=surface,
                        confidence=1.0,
                        explanation="Valid word in context.",
                    )

        # PASS 3: Re-rank non-word errors in sentences where Pass 2 fixed a real-word error
        for s_idx in sentences_with_rw_fixes:
            tids = sent_token_indices[s_idx]
            sent_nonspace_tokens = [working_surfaces[i] for i in tids]
            word_positions = [pos for pos, tid in enumerate(tids) if all_tokens[tid]["is_word"]]
            for pos_in_sent, tid in enumerate(tids):
                if tid not in analyses or analyses[tid].status != "non_word_error":
                    continue
                old_analysis = analyses[tid]
                if not old_analysis.candidates:
                    continue
                surface = old_analysis.original
                lw = surface.lower()
                raw_cands = [c.word.lower() for c in old_analysis.candidates]
                # Also include top raw candidates in case the true target was outside top 5
                full_raw = self.cand_gen.generate_nonword_candidates(surface, max_candidates=25)
                for rc in full_raw:
                    if rc not in raw_cands:
                        raw_cands.append(rc)
                word_pos_idx = word_positions.index(pos_in_sent)
                ctx_map = self.scorer.score_candidates_in_context(
                    sent_nonspace_tokens, word_positions, word_pos_idx, raw_cands
                )
                re_scored: List[CandidateItem] = []
                for c in raw_cands:
                    lex_s = self._lexical_similarity(lw, c)
                    phon_s = self.cand_gen.phonetic_similarity(lw, c)
                    ctx_s = ctx_map[c]["context_score"]
                    freq_s = self.vocab.log_frequency_score(c)
                    total = self.W_LEX * lex_s + self.W_PHON * phon_s + self.W_CTX * ctx_s + self.W_FREQ * freq_s
                    dl_dist = damerau_levenshtein(lw, c)
                    ops = classify_edit_operations(lw, c)
                    cased_cand = match_casing(surface, c)
                    expl = self._build_explanation(surface, cased_cand, dl_dist, ops, phon_s, ctx_s, is_real_word=False)
                    re_scored.append(CandidateItem(
                        word=cased_cand, total_score=round(total, 4), lexical_score=round(lex_s, 4),
                        phonetic_score=round(phon_s, 4), context_score=round(ctx_s, 4),
                        freq_score=round(freq_s, 4), mlm_logp=ctx_map[c]["mlm_logp"],
                        edit_distance=dl_dist, edit_ops=ops, explanation=expl,
                    ))
                re_scored.sort(key=lambda x: x.total_score, reverse=True)
                best = re_scored[0]
                analyses[tid] = TokenAnalysis(
                    token_id=tid, original=surface, start=old_analysis.start, end=old_analysis.end,
                    sentence_index=s_idx, status="non_word_error", recommended=best.word,
                    confidence=best.total_score, explanation=best.explanation, candidates=re_scored[:5],
                )
                working_surfaces[tid] = best.word

        # Reconstruct auto-corrected text
        corrected_parts: List[str] = []
        flagged_items: List[Dict[str, Any]] = []
        all_token_dicts: List[Dict[str, Any]] = []

        for tid, tok_info in enumerate(all_tokens):
            if tid in analyses:
                item = analyses[tid]
                corrected_parts.append(item.recommended)
                d = item.to_dict()
                all_token_dicts.append(d)
                if item.status in {"non_word_error", "real_word_error", "protected", "retained_low_evidence"}:
                    flagged_items.append(d)
            else:
                corrected_parts.append(tok_info["text"])
                all_token_dicts.append(
                    {
                        "token_id": tid,
                        "original": tok_info["text"],
                        "start": tok_info["start"],
                        "end": tok_info["end"],
                        "sentence_index": tok_info["sentence_index"],
                        "status": "space" if tok_info["is_space"] else "punct",
                        "recommended": tok_info["text"],
                        "confidence": 1.0,
                        "explanation": "",
                        "candidates": [],
                    }
                )

        return {
            "original_text": text,
            "corrected_text": "".join(corrected_parts),
            "sentences": [s for _, _, s in sent_spans],
            "tokens": all_token_dicts,
            "flagged": flagged_items,
            "errors": [f for f in flagged_items if f["status"] in {"non_word_error", "real_word_error"}],
        }


class BaselineSpellChecker:
    """Conventional dictionary + unweighted edit-distance + unigram frequency spell checker (Baseline)."""

    def __init__(self, vocab: Optional[VocabularyResource] = None) -> None:
        self.vocab = vocab or VocabularyResource()
        self.cand_gen = CandidateGenerator(self.vocab)

    def check_text(self, text: str) -> Dict[str, Any]:
        all_tokens = tokenize_with_spans(text)
        corrected_parts: List[str] = []
        errors: List[Dict[str, Any]] = []

        for tid, tok in enumerate(all_tokens):
            surface = tok["text"]
            if not tok["is_word"]:
                corrected_parts.append(surface)
                continue

            lw = surface.lower()
            if self.vocab.is_valid_word(surface):
                corrected_parts.append(surface)
                continue

            # Conventional edit distance <= 2 + unigram frequency ranking (no context, no protection)
            from .candidate_gen import _edits1

            e1 = _edits1(lw) & self.vocab.valid_words
            cands = list(e1)
            if not cands and len(lw) <= 13:
                e2 = set()
                for s in _edits1(lw):
                    e2.update(_edits1(s) & self.vocab.valid_words)
                cands = list(e2)

            if not cands:
                corrected_parts.append(surface)
                continue

            # Rank strictly by edit distance ascending, then unigram frequency descending
            cands.sort(key=lambda c: (damerau_levenshtein(lw, c), -self.vocab.word_freq.get(c, 0)))
            best = match_casing(surface, cands[0])
            corrected_parts.append(best)
            errors.append(
                {
                    "token_id": tid,
                    "original": surface,
                    "start": tok["start"],
                    "end": tok["end"],
                    "status": "non_word_error",
                    "recommended": best,
                    "candidates": [match_casing(surface, c) for c in cands[:5]],
                }
            )

        return {
            "original_text": text,
            "corrected_text": "".join(corrected_parts),
            "errors": errors,
        }
