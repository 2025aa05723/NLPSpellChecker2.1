"""Draw the proposed unified spelling + grammar correction architecture (Task B.2 workflow diagram)."""

import os

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "architecture_workflow.png")

C_IO, C_PRE, C_DET, C_GEN, C_RES, C_DEC = "#E8EEF7", "#DCEBDD", "#FBE7D3", "#E9E1F5", "#F8DADA", "#FFF4C2"

BOXES = {
    "in":   (0.50, 0.95, 0.40, 0.055, C_IO,  "User text (multi-sentence)"),
    "pre":  (0.50, 0.84, 0.86, 0.085, C_PRE, "1. Text preprocessing\nsentence split + span-preserving tokenisation, POS tags, lemma/morphology,\ndependency parse, protected-token mask (NER, acronyms, domain lexicon, URLs)"),
    "sp":   (0.27, 0.69, 0.42, 0.10, C_DET, "2a. Spelling-error detection\nnon-word: lexicon + morphology lookup\nreal-word: DistilBERT masked-LM surprisal"),
    "gr":   (0.73, 0.69, 0.42, 0.10, C_DET, "2b. Grammatical analysis\nsubject-verb + det-noun agreement on dependency arcs,\ntense markers, article sound, prepositions"),
    "gen":  (0.50, 0.535, 0.86, 0.095, C_GEN, "3. Candidate generation (one shared edit lattice per sentence)\nDamerau-Levenshtein / QWERTY edits, Metaphone+Soundex, confusion sets\n+ morphological re-inflections of every spelling candidate (student/students/student's)"),
    "res":  (0.50, 0.395, 0.86, 0.09, C_RES, "4. Conflict resolution\nmerge overlapping edits into joint hypotheses (spelling x grammar), veto edits on protected\ntokens, one edit per token, grammar may re-inflect but not re-spell a token"),
    "rank": (0.50, 0.26, 0.86, 0.09, C_GEN, "5. Contextual ranking of whole-sentence hypotheses\nscore = MLM pseudo-log-likelihood gain - lambda x weighted edit cost - mu x edits\n+ meaning check: sentence-embedding similarity to original, polarity/number/quantifier change"),
    "gate": (0.50, 0.125, 0.86, 0.085, C_DEC, "6. Decision gate\nauto-apply (high margin, meaning kept)  |  ask user (close alternatives, meaning shift)  |  retain original"),
    "out":  (0.50, 0.025, 0.56, 0.05, C_IO,  "7. Final correction + explanation, fixed-point check (max 1 re-pass)"),
}

ARROWS = [("in", "pre"), ("pre", "sp"), ("pre", "gr"), ("sp", "gen"), ("gr", "gen"),
          ("gen", "res"), ("res", "rank"), ("rank", "gate"), ("gate", "out")]


def edge(b, side):
    x, y, w, h = BOXES[b][:4]
    return (x, y - h / 2) if side == "bottom" else (x, y + h / 2)


def main() -> None:
    fig, ax = plt.subplots(figsize=(11, 12.5))
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.01, 0.99)
    ax.axis("off")
    for x, y, w, h, color, label in BOXES.values():
        ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.006,rounding_size=0.012",
                                    fc=color, ec="#4a4a4a", lw=1.1))
        ax.text(x, y, label, ha="center", va="center", fontsize=8.8, family="DejaVu Sans", linespacing=1.35)
    for a, b in ARROWS:
        start, end = edge(a, "bottom"), edge(b, "top")
        ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=13, color="#333", lw=1.2))
    # feedback loops
    ax.add_patch(FancyArrowPatch((0.935, 0.125), (0.935, 0.535), connectionstyle="arc3,rad=-0.25",
                                 arrowstyle="-|>", mutation_scale=12, color="#b03a2e", lw=1.1, ls="--"))
    ax.text(0.985, 0.33, "user choice /\nre-pass on\nchanged spans", fontsize=8, color="#b03a2e", ha="center", rotation=90, va="center")
    ax.add_patch(FancyArrowPatch((0.30, 0.618), (0.70, 0.618), arrowstyle="<|-|>", mutation_scale=10, color="#7d5ba6", lw=1, ls=":"))
    ax.text(0.5, 0.612, "shared span index", fontsize=7.5, color="#7d5ba6", ha="center", va="top")
    ax.set_title("Proposed unified spelling + grammar correction architecture", fontsize=13, weight="bold", pad=6)
    fig.savefig(OUT, dpi=170, bbox_inches="tight")
    print(OUT)


if __name__ == "__main__":
    main()
