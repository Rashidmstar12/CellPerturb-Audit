"""Layer 3: Canonical emission-order-preserving signed-token parser & defect atlas."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Literal, Sequence

import numpy as np

ConflictPolicy = Literal["first_emitted_sign_wins", "exclude_contradictory"]


@dataclass(frozen=True)
class ParsedSignedOutput:
    """Deterministic, auditable representation of one autoregressive signed-gene output."""

    conflict_policy: ConflictPolicy
    ordered_signed: tuple[tuple[str, int], ...]
    pred_up: tuple[str, ...]
    pred_down: tuple[str, ...]
    contradictory_genes: tuple[str, ...]
    n_raw_whitespace_tokens: int
    n_valid_signed_emissions: int
    n_same_sign_duplicates: int
    n_cross_sign_contradictions: int
    n_oov_signed_tokens: int
    n_in_model_vocab_not_in_eval_dataset: int
    n_true_model_vocab_violations: int
    n_bare_sign_tokens: int
    n_invalid_nonsigned_tokens: int
    oov_examples: tuple[str, ...]
    true_model_vocab_violation_examples: tuple[str, ...]
    invalid_examples: tuple[str, ...]

    @property
    def n_unique_resolved(self) -> int:
        return len(self.ordered_signed)

    @property
    def has_contradiction(self) -> bool:
        return self.n_cross_sign_contradictions > 0

    @property
    def dup_rate(self) -> float:
        denom = max(self.n_valid_signed_emissions, 1)
        return self.n_same_sign_duplicates / float(denom)

    def to_audit_dict(self) -> dict[str, Any]:
        return {
            "conflict_policy": self.conflict_policy,
            "n_raw_whitespace_tokens": self.n_raw_whitespace_tokens,
            "n_unique_resolved": self.n_unique_resolved,
            "n_up_resolved": len(self.pred_up),
            "n_down_resolved": len(self.pred_down),
            "n_valid_signed_emissions": self.n_valid_signed_emissions,
            "n_same_sign_duplicates": self.n_same_sign_duplicates,
            "n_cross_sign_contradictions": self.n_cross_sign_contradictions,
            "has_contradiction": self.has_contradiction,
            "n_oov_signed_tokens": self.n_oov_signed_tokens,
            "n_in_model_vocab_not_in_eval_dataset": self.n_in_model_vocab_not_in_eval_dataset,
            "n_true_model_vocab_violations": self.n_true_model_vocab_violations,
            "n_bare_sign_tokens": self.n_bare_sign_tokens,
            "n_invalid_nonsigned_tokens": self.n_invalid_nonsigned_tokens,
            "contradictory_gene_examples": list(self.contradictory_genes[:10]),
            "oov_examples": list(self.oov_examples[:10]),
            "true_model_vocab_violation_examples": list(self.true_model_vocab_violation_examples[:10]),
            "invalid_examples": list(self.invalid_examples[:10]),
        }


def parse_signed_gene_output(
    raw_text: str,
    valid_genes: Iterable[str],
    conflict_policy: ConflictPolicy = "first_emitted_sign_wins",
    model_vocab: Iterable[str] | None = None,
) -> ParsedSignedOutput:
    """Parse raw signed-gene text (`+GENE -GENE`) preserving emission order and logging defects."""
    if conflict_policy not in ("first_emitted_sign_wins", "exclude_contradictory"):
        raise ValueError(f"Unsupported conflict_policy: {conflict_policy!r}")

    valid_set = {str(g).upper() for g in valid_genes}
    model_set = {str(g).upper() for g in model_vocab} if model_vocab is not None else None
    raw_toks = raw_text.split() if raw_text else []

    first_sign: dict[str, int] = {}
    first_order: list[str] = []
    seen_signs: dict[str, set[int]] = {}

    n_valid_emissions = 0
    n_same_sign_dup = 0
    n_oov = 0
    n_in_model_not_eval = 0
    n_true_vocab_viol = 0
    n_bare = 0
    n_invalid = 0
    oov_ex: list[str] = []
    viol_ex: list[str] = []
    inv_ex: list[str] = []

    for tok in raw_toks:
        if tok in ("+", "-"):
            n_bare += 1
            continue
        if len(tok) >= 2 and tok[0] in ("+", "-"):
            sgn = +1 if tok[0] == "+" else -1
            gene = tok[1:].upper()
            if gene not in valid_set:
                n_oov += 1
                if len(oov_ex) < 15:
                    oov_ex.append(tok)
                if model_set is not None:
                    if gene in model_set:
                        n_in_model_not_eval += 1
                    else:
                        n_true_vocab_viol += 1
                        if len(viol_ex) < 15:
                            viol_ex.append(tok)
                else:
                    n_true_vocab_viol += 1
                    if len(viol_ex) < 15:
                        viol_ex.append(tok)
                continue

            n_valid_emissions += 1
            if gene not in first_sign:
                first_sign[gene] = sgn
                first_order.append(gene)
                seen_signs[gene] = {sgn}
            else:
                if sgn in seen_signs[gene]:
                    n_same_sign_dup += 1
                else:
                    seen_signs[gene].add(sgn)
        else:
            n_invalid += 1
            if len(inv_ex) < 15:
                inv_ex.append(tok)

    contradictory = tuple(g for g in first_order if len(seen_signs[g]) > 1)
    contra_set = set(contradictory)

    ordered: list[tuple[str, int]] = []
    up: list[str] = []
    down: list[str] = []
    for g in first_order:
        if conflict_policy == "exclude_contradictory" and g in contra_set:
            continue
        sgn = first_sign[g]
        ordered.append((g, sgn))
        if sgn > 0:
            up.append(g)
        else:
            down.append(g)

    return ParsedSignedOutput(
        conflict_policy=conflict_policy,
        ordered_signed=tuple(ordered),
        pred_up=tuple(up),
        pred_down=tuple(down),
        contradictory_genes=contradictory,
        n_raw_whitespace_tokens=len(raw_toks),
        n_valid_signed_emissions=n_valid_emissions,
        n_same_sign_duplicates=n_same_sign_dup,
        n_cross_sign_contradictions=len(contradictory),
        n_oov_signed_tokens=n_oov,
        n_in_model_vocab_not_in_eval_dataset=n_in_model_not_eval,
        n_true_model_vocab_violations=n_true_vocab_viol,
        n_bare_sign_tokens=n_bare,
        n_invalid_nonsigned_tokens=n_invalid,
        oov_examples=tuple(oov_ex),
        true_model_vocab_violation_examples=tuple(viol_ex),
        invalid_examples=tuple(inv_ex),
    )


def pairwise_topk_signed_jaccard(
    signed_lists: Sequence[Sequence[tuple[str, int]]],
    k: int = 50,
) -> float:
    """Mean pairwise signed Jaccard similarity across top-K emitted genes (mode-collapse indicator)."""
    sets = [set((str(g).upper(), int(s)) for g, s in sl[:k]) for sl in signed_lists]
    n = len(sets)
    if n < 2:
        return float("nan")
    vals = []
    for i in range(n):
        for j in range(i + 1, n):
            union = len(sets[i] | sets[j])
            vals.append(len(sets[i] & sets[j]) / float(union) if union > 0 else 0.0)
    return round(float(np.mean(vals)), 5)


def audit_autoregressive_outputs(
    raw_texts: Sequence[str],
    valid_genes: Iterable[str],
    model_vocab: Iterable[str] | None = None,
    truncated_flags: Sequence[bool] | None = None,
    conflict_policy: ConflictPolicy = "first_emitted_sign_wins",
    top_k: int = 50,
) -> dict[str, Any]:
    """Summarize Layer 3 autoregressive output integrity defects across a batch of generations."""
    n = len(raw_texts)
    parsed = [
        parse_signed_gene_output(t, valid_genes=valid_genes, conflict_policy=conflict_policy, model_vocab=model_vocab)
        for t in raw_texts
    ]
    n_contra = sum(1 for p in parsed if p.has_contradiction)
    n_severe_dup = sum(1 for p in parsed if p.dup_rate > 0.30)
    n_bare = sum(1 for p in parsed if p.n_bare_sign_tokens > 0)
    n_true_viol = sum(p.n_true_model_vocab_violations for p in parsed)
    mean_up = float(np.mean([len(p.pred_up) for p in parsed])) if n else 0.0
    mean_dn = float(np.mean([len(p.pred_down) for p in parsed])) if n else 0.0
    up_frac = mean_up / max(mean_up + mean_dn, 1e-12)
    eos_rate = None
    trunc_rate = None
    if truncated_flags is not None and len(truncated_flags) == n and n > 0:
        trunc_rate = round(float(np.mean([bool(f) for f in truncated_flags])), 5)
        eos_rate = round(1.0 - trunc_rate, 5)

    return {
        "n_generations": n,
        "eos_rate": eos_rate,
        "truncation_rate": trunc_rate,
        "contradiction_rate": round(n_contra / max(n, 1), 5),
        "severe_dup_loop_gt30pct_rate": round(n_severe_dup / max(n, 1), 5),
        "any_bare_sign_rate": round(n_bare / max(n, 1), 5),
        "total_true_vocab_violations": int(n_true_viol),
        "mean_unique_resolved_genes": round(float(np.mean([p.n_unique_resolved for p in parsed])), 2) if n else 0.0,
        "mean_up_fraction": round(up_frac, 5),
        "mean_pairwise_topk_signed_jaccard": pairwise_topk_signed_jaccard([p.ordered_signed for p in parsed], k=top_k),
        "conflict_policy": conflict_policy,
    }
