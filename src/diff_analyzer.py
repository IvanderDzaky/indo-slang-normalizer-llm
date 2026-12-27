"""Explainable token-level diff & EYD V compliance analyzer for UI transparency."""

from __future__ import annotations

import difflib
import html
import re
from dataclasses import dataclass, field
from typing import Iterable

from src.guardrail import GuardrailReport
from src.slang_rag import GlossaryEntry

CATEGORY_LABELS: dict[str, str] = {
    "slang_oov_2025": "Slang Gen-Z / OOV",
    "custom_oov": "Glosarium Kustom (Live RAG)",
    "kampus_akademik": "Kampus / Akademik",
    "singkatan_klasik": "Singkatan Klasik",
    "code_switching": "Code-Switching ID-EN",
    "aturan_eyd_v": "Koreksi EYD V",
}


@dataclass
class DiffAnalysis:
    diff_html: str
    informal_ratio: float
    eyd_compliance_score: int
    change_rows: list[list[str]] = field(default_factory=list)


def _tokenize_words(text: str) -> list[str]:
    return re.findall(r"[A-Za-z0-9\-]+|[.,?!:;]", text or "")


def analyze_normalization_diff(
    source_text: str,
    normalized_text: str,
    all_glossary_hits: Iterable[GlossaryEntry] = (),
    guardrail_report: GuardrailReport | None = None,
) -> DiffAnalysis:
    """Build color-coded HTML diff, category table, informal ratio, and EYD compliance score."""
    src_tokens = _tokenize_words(source_text)
    tgt_tokens = _tokenize_words(normalized_text)
    hits = list(all_glossary_hits)

    # Map lowercased matched forms -> GlossaryEntry for change tagging
    term_map: dict[str, GlossaryEntry] = {}
    for entry in hits:
        for form in entry.all_forms():
            term_map[form.casefold()] = entry
        if entry.matched_form:
            term_map[entry.matched_form.casefold()] = entry

    matcher = difflib.SequenceMatcher(
        None,
        [t.casefold() for t in src_tokens],
        [t.casefold() for t in tgt_tokens],
    )

    html_parts: list[str] = []
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            for tok in tgt_tokens[j1:j2]:
                html_parts.append(f'<span class="diff-eq">{html.escape(tok)}</span>')
        elif tag == "delete":
            removed = " ".join(src_tokens[i1:i2])
            html_parts.append(f'<span class="diff-del">{html.escape(removed)}</span>')
        elif tag == "insert":
            added = " ".join(tgt_tokens[j1:j2])
            html_parts.append(f'<span class="diff-add">{html.escape(added)}</span>')
        elif tag == "replace":
            removed = " ".join(src_tokens[i1:i2])
            added = " ".join(tgt_tokens[j1:j2])
            html_parts.append(
                f'<span class="diff-del">{html.escape(removed)}</span>'
                f'<span class="diff-arrow">&rarr;</span>'
                f'<span class="diff-add">{html.escape(added)}</span>'
            )

    diff_html = (
        '<div class="diff-box">'
        + " ".join(html_parts)
        + '</div>'
        + '<div class="diff-legend">'
        + '<span class="diff-del">asal tidak baku</span> '
        + '<span class="diff-add">hasil baku EYD V</span>'
        + '</div>'
    )

    # Build structured change rows from matched glossary entries + guardrail auto-fixes
    change_rows: list[list[str]] = []
    seen_terms: set[str] = set()
    for entry in hits:
        key = entry.term.casefold()
        if key in seen_terms:
            continue
        seen_terms.add(key)
        cat_label = CATEGORY_LABELS.get(entry.category, entry.category)
        src_badge = "Live RAG (Custom)" if entry.source == "custom" else f"Glosarium ({entry.priority})"
        change_rows.append([entry.matched_form or entry.term, cat_label, entry.formal, src_badge])

    if guardrail_report:
        for fix in guardrail_report.fixes_applied:
            change_rows.append(["(pasca-generasi)", "Guardrail EYD V", fix, "Guardrail Otomatis"])

    # Estimate informal ratio (% of word tokens matched by glossary)
    word_tokens = [t for t in src_tokens if re.match(r"[A-Za-z0-9]", t)]
    if word_tokens:
        flagged = sum(
            1
            for t in word_tokens
            if t.casefold() in term_map
            or (re.search(r"2$", t) and len(t) >= 3)
            or re.search(r"(.)\1{2,}", t.casefold())
        )
        informal_ratio = round(min(100.0, (flagged / len(word_tokens)) * 100.0), 1)
    else:
        informal_ratio = 0.0

    # EYD compliance score (0-100)
    score = 100
    clean = (normalized_text or "").strip()
    if not clean:
        score = 0
    else:
        if clean[0].islower():
            score -= 10
        if clean[-1] not in ".?!":
            score -= 10
        if guardrail_report:
            score -= 22 * len(guardrail_report.high_severity_issues)
            score -= 5 * sum(1 for i in guardrail_report.issues if i.severity == "low")
    score = max(0, min(100, score))

    return DiffAnalysis(
        diff_html=diff_html,
        informal_ratio=informal_ratio,
        eyd_compliance_score=score,
        change_rows=change_rows,
    )
