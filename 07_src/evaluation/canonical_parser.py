"""Canonical emission-order-preserving signed-gene parser for CellGemma outputs (C03, B5).

Single source of truth imported by EVERY evaluation arm (Arm E04A, Arm E04B,
decoding diagnostics, and production unit tests).

Key invariants:
1. Preserves exact autoregressive emission order across `+GENE` and `-GENE`.
2. Explicitly detects and counts:
   - Cross-sign contradictions (same valid gene emitted with both `+` and `-`)
   - Same-sign duplicates (same valid gene emitted repeatedly with identical sign)
   - OOV signed tokens, cleanly separated into:
       * `n_in_model_vocab_not_in_eval_dataset` (valid CellGemma KG gene missing only from external dataset)
       * `n_true_model_vocab_violations` (hallucinated / non-KG tokens like `+women`, `+EVEN`)
   - Bare sign tokens (`+`, `-`)
   - Non-signed invalid tokens (English words, punctuation, formatting artifacts)
3. Supports two explicit, deterministic contradiction resolution policies:
   - `first_emitted_sign_wins` (PRIMARY, matches Google official engine.py `seen` set)
   - `exclude_contradictory` (SENSITIVITY: drops genes with cross-sign conflicts)
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Literal

ConflictPolicy = Literal["first_emitted_sign_wins", "exclude_contradictory"]


@dataclass(frozen=True)
class ParsedCellGemmaOutput:
    """Deterministic, auditable representation of one raw CellGemma generation."""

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

    def to_audit_dict(self) -> dict:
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


def parse_cellgemma_output(
    raw_text: str,
    valid_genes: Iterable[str],
    conflict_policy: ConflictPolicy = "first_emitted_sign_wins",
    model_vocab: Iterable[str] | None = None,
) -> ParsedCellGemmaOutput:
    """Parse raw CellGemma output deterministically while preserving emission order."""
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
                    # Without explicit model_vocab, treat all OOV conservatively as unspecified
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

    return ParsedCellGemmaOutput(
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


def continuous_residual_to_ranked_signed(
    res_mat,
    genes: list[str],
    eps: float = 1e-12,
) -> list[tuple[tuple[str, int], ...]]:
    """Convert continuous residual predictions (N, G) into emission-ranked signed lists."""
    import numpy as np

    arr = np.asarray(res_mat, dtype=np.float64)
    out: list[tuple[tuple[str, int], ...]] = []
    for i in range(arr.shape[0]):
        row = arr[i]
        nz = np.where(np.abs(row) > eps)[0]
        if len(nz) == 0:
            out.append(tuple())
            continue
        order = nz[np.argsort(np.abs(row[nz]))[::-1]]
        out.append(tuple((genes[int(j)], +1 if row[j] > 0 else -1) for j in order))
    return out
