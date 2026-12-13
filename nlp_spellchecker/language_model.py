"""Contextual scoring combining N-gram LM, POS context, and DistilBERT Masked LM."""

from __future__ import annotations

import math
import os
import pickle
import re
from collections import Counter, defaultdict
from typing import Dict, List, Optional, Tuple

import nltk
import torch
import torch.nn.functional as F
from nltk.corpus import brown, gutenberg, reuters

from .vocabulary import VocabularyResource


class ContextualScorer:
    """Hybrid statistical + neural contextual language model for candidate ranking."""

    CACHE_VERSION = 1

    def __init__(self, vocab: VocabularyResource, use_transformer: bool = True) -> None:
        self.vocab = vocab
        self.use_transformer = use_transformer

        # Statistical N-gram counts
        self.unigram_counts: Counter = Counter()
        self.bigram_counts: Counter = Counter()
        self.trigram_counts: Counter = Counter()
        self.reverse_bigram_counts: Counter = Counter()  # (w_i, w_{i+1}) for right context
        self.pos_trigram_counts: Counter = Counter()
        self.pos_bigram_counts: Counter = Counter()
        self.word_pos_counts: Dict[str, Counter] = defaultdict(Counter)
        self.total_unigrams: int = 0

        self._load_or_build_ngram()

        # Transformer Masked LM (DistilBERT)
        self.tokenizer = None
        self.mlm_model = None
        self.device = torch.device("cpu")
        if self.use_transformer:
            self._init_transformer()

    def _load_or_build_ngram(self) -> None:
        cache_path = os.path.join(self.vocab.cache_dir, f"ngram_v{self.CACHE_VERSION}.pkl")
        if os.path.exists(cache_path):
            try:
                with open(cache_path, "rb") as f:
                    data = pickle.load(f)
                self.unigram_counts = data["unigram"]
                self.bigram_counts = data["bigram"]
                self.trigram_counts = data["trigram"]
                self.reverse_bigram_counts = data["rev_bigram"]
                self.pos_bigram_counts = data["pos_bigram"]
                self.pos_trigram_counts = data["pos_trigram"]
                self.word_pos_counts = data["word_pos"]
                self.total_unigrams = data["total_unigrams"]
                return
            except Exception:
                pass

        token_re = re.compile(r"^[a-z]+(?:'[a-z]+)?$")

        for sents in (brown.sents(), reuters.sents(), gutenberg.sents()):
            for sent in sents:
                words = ["<s>", "<s>"] + [w.lower() for w in sent if token_re.match(w.lower())] + ["</s>"]
                for i in range(2, len(words)):
                    w0, w1, w2 = words[i - 2], words[i - 1], words[i]
                    self.unigram_counts[w2] += 1
                    self.bigram_counts[(w1, w2)] += 1
                    self.trigram_counts[(w0, w1, w2)] += 1
                    self.reverse_bigram_counts[(w2, w1)] += 1  # reverse index for P(w1 | w2)
                    self.total_unigrams += 1

        # POS n-grams from Brown tagged sentences
        for tagged_sent in brown.tagged_sents():
            tags = ["<s>", "<s>"]
            for word, tag in tagged_sent:
                lw = word.lower()
                short_tag = tag.split("-")[0].split("+")[0]
                tags.append(short_tag)
                if token_re.match(lw):
                    self.word_pos_counts[lw][short_tag] += 1
            tags.append("</s>")
            for i in range(2, len(tags)):
                self.pos_bigram_counts[(tags[i - 1], tags[i])] += 1
                self.pos_trigram_counts[(tags[i - 2], tags[i - 1], tags[i])] += 1

        # Prune singleton trigrams to keep memory & cache compact while preserving coverage
        self.trigram_counts = Counter({k: v for k, v in self.trigram_counts.items() if v >= 2})

        try:
            with open(cache_path, "wb") as f:
                pickle.dump(
                    {
                        "unigram": self.unigram_counts,
                        "bigram": self.bigram_counts,
                        "trigram": self.trigram_counts,
                        "rev_bigram": self.reverse_bigram_counts,
                        "pos_bigram": self.pos_bigram_counts,
                        "pos_trigram": self.pos_trigram_counts,
                        "word_pos": dict(self.word_pos_counts),
                        "total_unigrams": self.total_unigrams,
                    },
                    f,
                )
        except Exception:
            pass

    def _init_transformer(self) -> None:
        try:
            from transformers import AutoModelForMaskedLM, AutoTokenizer

            model_name = "distilbert-base-uncased"
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.mlm_model = AutoModelForMaskedLM.from_pretrained(model_name)
            self.mlm_model.eval()
            self.mlm_model.to(self.device)
        except Exception:
            self.tokenizer = None
            self.mlm_model = None
            self.use_transformer = False

    def ngram_log_prob(self, tokens_lower: List[str], idx: int, candidate: str) -> float:
        """Interpolated bidirectional trigram + bigram + unigram log-probability."""
        cand = candidate.lower()
        w_prev2 = tokens_lower[idx - 2] if idx >= 2 else "<s>"
        w_prev1 = tokens_lower[idx - 1] if idx >= 1 else "<s>"
        w_next1 = tokens_lower[idx + 1] if idx + 1 < len(tokens_lower) else "</s>"

        v_size = max(len(self.unigram_counts), 1)
        p_uni = (self.unigram_counts.get(cand, 0) + 0.5) / (self.total_unigrams + 0.5 * v_size)

        prev1_total = self.unigram_counts.get(w_prev1, 0)
        p_bi_left = (
            (self.bigram_counts.get((w_prev1, cand), 0) + 0.1) / (prev1_total + 0.1 * v_size)
            if prev1_total > 0
            else p_uni
        )

        prev2_total = self.bigram_counts.get((w_prev2, w_prev1), 0)
        p_tri_left = (
            (self.trigram_counts.get((w_prev2, w_prev1, cand), 0) + 0.05) / (prev2_total + 0.05 * v_size)
            if prev2_total > 0
            else p_bi_left
        )

        next1_total = self.unigram_counts.get(w_next1, 0)
        p_bi_right = (
            (self.bigram_counts.get((cand, w_next1), 0) + 0.1) / (next1_total + 0.1 * v_size)
            if next1_total > 0
            else p_uni
        )

        p_interp = 0.35 * p_tri_left + 0.30 * p_bi_left + 0.25 * p_bi_right + 0.10 * p_uni
        return math.log(max(p_interp, 1e-12))

    def pos_context_score(self, tokens: List[str], idx: int, candidate: str) -> float:
        """Compute syntactic POS compatibility score in [0, 1] using surrounding POS tags."""
        cand_lower = candidate.lower()
        pos_counts = self.word_pos_counts.get(cand_lower)
        if not pos_counts:
            return 0.45  # neutral prior for unseen/modern words

        tagged = nltk.pos_tag(tokens)
        prev_tag = tagged[idx - 1][1] if idx >= 1 else "<s>"
        next_tag = tagged[idx + 1][1] if idx + 1 < len(tagged) else "</s>"

        # Normalize Penn Treebank tag prefixes
        def norm_tag(t: str) -> str:
            if t.startswith("NN"):
                return "NN"
            if t.startswith("VB"):
                return "VB"
            if t.startswith("JJ"):
                return "JJ"
            if t.startswith("RB"):
                return "RB"
            return t

        total_cand_pos = sum(pos_counts.values())
        best_fit = 0.0
        for tag, cnt in pos_counts.most_common(4):
            p_word_given_tag = cnt / total_cand_pos
            # Approximate compatibility with left POS
            bi_left = self.pos_bigram_counts.get((prev_tag, tag), 0) + 1
            bi_right = self.pos_bigram_counts.get((tag, next_tag), 0) + 1
            prev_tot = sum(v for (t1, _), v in self.pos_bigram_counts.items() if t1 == prev_tag) + 100
            tag_tot = sum(v for (t1, _), v in self.pos_bigram_counts.items() if t1 == tag) + 100
            trans = math.sqrt((bi_left / prev_tot) * (bi_right / tag_tot))
            fit = p_word_given_tag * min(1.0, trans * 18.0)
            if fit > best_fit:
                best_fit = fit

        # Also check exact tag agreement with sentence POS tagger when substituting
        sub_tokens = tokens[:idx] + [candidate] + tokens[idx + 1 :]
        sub_tag = nltk.pos_tag(sub_tokens)[idx][1]
        if any(norm_tag(t) == norm_tag(sub_tag) for t, _ in pos_counts.most_common(3)):
            best_fit = max(best_fit, 0.70)

        return min(1.0, best_fit)

    def mlm_log_probs(
        self,
        words_in_sent: List[str],
        target_idx: int,
        candidates: List[str],
    ) -> Dict[str, float]:
        """Compute DistilBERT Masked LM log-probabilities P(candidate | sentence_context)."""
        if not self.use_transformer or self.mlm_model is None or self.tokenizer is None:
            return {}

        mask_tok = self.tokenizer.mask_token
        left_ctx = " ".join(words_in_sent[:target_idx])
        right_ctx = " ".join(words_in_sent[target_idx + 1 :])

        # Single-piece fast path
        single_piece: Dict[str, int] = {}
        multi_piece: Dict[str, List[int]] = {}
        for cand in candidates:
            ids = self.tokenizer.encode(cand.lower(), add_special_tokens=False)
            if len(ids) == 1:
                single_piece[cand] = ids[0]
            elif len(ids) > 1:
                multi_piece[cand] = ids

        results: Dict[str, float] = {}

        if single_piece:
            masked_text = f"{left_ctx} {mask_tok} {right_ctx}".strip()
            inputs = self.tokenizer(masked_text, return_tensors="pt", truncation=True, max_length=256)
            mask_positions = (inputs["input_ids"][0] == self.tokenizer.mask_token_id).nonzero(as_tuple=True)[0]
            if len(mask_positions) > 0:
                mask_pos = int(mask_positions[0].item())
                with torch.no_grad():
                    logits = self.mlm_model(**inputs).logits[0, mask_pos]
                    log_probs = F.log_softmax(logits, dim=-1)
                for cand, tok_id in single_piece.items():
                    results[cand] = float(log_probs[tok_id].item())

        # Multi-piece pseudo-log-likelihood (chain-rule approximation with left-to-right unmasking)
        for cand, tok_ids in multi_piece.items():
            total_lp = 0.0
            k = len(tok_ids)
            if k > 5:
                continue
            # Put k mask tokens and reveal step-by-step
            for step in range(k):
                prefix_ids = tok_ids[:step]
                prefix_text = self.tokenizer.decode(prefix_ids) if prefix_ids else ""
                masks_str = " ".join([mask_tok] * (k - step))
                seg = f"{prefix_text} {masks_str}".strip()
                masked_text = f"{left_ctx} {seg} {right_ctx}".strip()
                inputs = self.tokenizer(masked_text, return_tensors="pt", truncation=True, max_length=256)
                mask_positions = (inputs["input_ids"][0] == self.tokenizer.mask_token_id).nonzero(as_tuple=True)[0]
                if len(mask_positions) == 0:
                    total_lp = -20.0
                    break
                pos = int(mask_positions[0].item())
                with torch.no_grad():
                    logits = self.mlm_model(**inputs).logits[0, pos]
                    lp = F.log_softmax(logits, dim=-1)[tok_ids[step]].item()
                total_lp += float(lp)
            # Length-normalize multi-piece words/contractions so they compare fairly against 1-piece words
            results[cand] = total_lp / (1.0 + 0.45 * (k - 1))

        return results

    def score_candidates_in_context(
        self,
        sentence_tokens: List[str],
        word_token_positions: List[int],
        target_word_pos_idx: int,
        candidates: List[str],
    ) -> Dict[str, Dict[str, float]]:
        """Score a list of candidates using DistilBERT MLM + N-gram LM + POS compatibility."""
        # Extract alpha/word sequence for context modeling
        alpha_tokens = [sentence_tokens[i] for i in word_token_positions]
        alpha_lower = [t.lower() for t in alpha_tokens]

        mlm_scores = self.mlm_log_probs(alpha_tokens, target_word_pos_idx, candidates)
        ngram_scores = {c: self.ngram_log_prob(alpha_lower, target_word_pos_idx, c) for c in candidates}
        pos_scores = {c: self.pos_context_score(alpha_tokens, target_word_pos_idx, c) for c in candidates}

        # Normalize MLM and N-gram log-probs to [0, 1] using softmax/min-max across candidates
        def normalize_log_scores(raw: Dict[str, float]) -> Dict[str, float]:
            if not raw:
                return {}
            vals = list(raw.values())
            max_v = max(vals)
            min_v = min(vals)
            if abs(max_v - min_v) < 1e-6:
                return {k: 0.5 for k in raw}
            # Soft-sigmoid mapping around max_v so absolute confidence is also preserved
            return {k: math.exp(max(-12.0, v - max_v)) for k, v in raw.items()}

        mlm_norm = normalize_log_scores(mlm_scores)
        ng_norm = normalize_log_scores(ngram_scores)

        combined: Dict[str, Dict[str, float]] = {}
        for c in candidates:
            m_raw = mlm_scores.get(c, -18.0)
            n_raw = ngram_scores.get(c, -18.0)
            p_score = pos_scores.get(c, 0.45)

            if mlm_scores:
                # 0.60 DistilBERT MLM + 0.25 N-gram + 0.15 POS compatibility
                ctx_norm = 0.60 * mlm_norm.get(c, 0.0) + 0.25 * ng_norm.get(c, 0.0) + 0.15 * p_score
            else:
                ctx_norm = 0.70 * ng_norm.get(c, 0.0) + 0.30 * p_score

            combined[c] = {
                "mlm_logp": round(m_raw, 4),
                "ngram_logp": round(n_raw, 4),
                "pos_score": round(p_score, 4),
                "context_score": round(ctx_norm, 4),
            }
        return combined
