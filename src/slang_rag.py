"""Dynamic Indonesian Slang & EYD V glossary retriever for zero-retrain RAG."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_GLOSSARY_PATH = ROOT / "data" / "glossary" / "eyd_slang_glossary.json"

TOKEN_RE = re.compile(r"[a-zA-Z0-9]+(?:-[a-zA-Z0-9]+)*")
ELONGATION_RE = re.compile(r"(.)\1{2,}")


@dataclass(frozen=True)
class GlossaryEntry:
    term: str
    formal: str
    category: str
    priority: str = "oov"
    aliases: tuple[str, ...] = ()
    note: str = ""
    source: str = "glossary"
    matched_form: str = field(default="", compare=False)
    score: float = field(default=1.0, compare=False)

    def all_forms(self) -> tuple[str, ...]:
        forms = [self.term, *self.aliases]
        return tuple(dict.fromkeys(f.strip() for f in forms if f and f.strip()))


def _collapse_elongation(text: str) -> str:
    """Collapse repeated characters like 'kalcerrr' -> 'kalcer' for fuzzy matching."""
    return ELONGATION_RE.sub(r"\1", text)


def _strip_light_affix(token: str) -> str:
    """Strip common informal clitics (-nya, nya) for lookup fallback."""
    t = token.lower().strip("-.,?!;:()[]{}\"'")
    if t.endswith("-nya") and len(t) > 5:
        return t[:-4]
    if t.endswith("nya") and len(t) > 6:
        return t[:-3]
    return t


class SlangGlossaryRAG:
    """Hybrid exact + character n-gram TF-IDF retriever over an Indonesian slang-EYD glossary."""

    def __init__(
        self,
        glossary_path: Path | str = DEFAULT_GLOSSARY_PATH,
        fuzzy_threshold: float = 0.78,
    ) -> None:
        self.glossary_path = Path(glossary_path)
        self.fuzzy_threshold = fuzzy_threshold
        self._entries: list[GlossaryEntry] = []
        self._forms_meta: list[tuple[str, GlossaryEntry]] = []
        self._vectorizer: TfidfVectorizer | None = None
        self._matrix = None
        self._load_glossary(self.glossary_path)

    def _load_glossary(self, path: Path) -> None:
        raw_items = json.loads(path.read_text(encoding="utf-8"))
        self._entries = []
        for item in raw_items:
            self._entries.append(
                GlossaryEntry(
                    term=item["term"].strip(),
                    formal=item["formal"].strip(),
                    category=item.get("category", "slang_oov_2025"),
                    priority=item.get("priority", "oov"),
                    aliases=tuple(a.strip() for a in item.get("aliases", []) if a.strip()),
                    note=item.get("note", "").strip(),
                    source="glossary",
                )
            )
        self._rebuild_index()

    def _rebuild_index(self) -> None:
        self._forms_meta = []
        corpus: list[str] = []
        for entry in self._entries:
            for form in entry.all_forms():
                norm_form = form.casefold()
                self._forms_meta.append((norm_form, entry))
                corpus.append(norm_form)
        if corpus:
            self._vectorizer = TfidfVectorizer(
                analyzer="char_wb",
                ngram_range=(3, 5),
                lowercase=True,
            )
            self._matrix = self._vectorizer.fit_transform(corpus)
        else:
            self._vectorizer = None
            self._matrix = None

    @property
    def entries(self) -> list[GlossaryEntry]:
        return list(self._entries)

    def add_custom_term(
        self,
        term: str,
        formal: str,
        category: str = "custom_oov",
        note: str = "Istilah kustom ditambahkan saat runtime (zero-retrain).",
        aliases: Iterable[str] = (),
    ) -> GlossaryEntry:
        """Add or update a runtime custom glossary entry in memory (no repo mutation)."""
        clean_term = term.strip()
        clean_formal = formal.strip()
        if not clean_term or not clean_formal:
            raise ValueError("Istilah asal dan padanan baku tidak boleh kosong.")
        # Remove existing matching term so updates replace cleanly
        key = clean_term.casefold()
        self._entries = [e for e in self._entries if e.term.casefold() != key]
        new_entry = GlossaryEntry(
            term=clean_term,
            formal=clean_formal,
            category=category.strip() or "custom_oov",
            priority="oov",
            aliases=tuple(a.strip() for a in aliases if a.strip()),
            note=note.strip(),
            source="custom",
        )
        self._entries.insert(0, new_entry)
        self._rebuild_index()
        return new_entry

    def remove_custom_terms(self) -> int:
        """Reset glossary by removing all runtime custom entries."""
        before = len(self._entries)
        self._entries = [e for e in self._entries if e.source != "custom"]
        removed = before - len(self._entries)
        if removed:
            self._rebuild_index()
        return removed

    def _entry_allowed(self, entry: GlossaryEntry, mode: str) -> bool:
        if mode == "all":
            return True
        if mode == "oov_only":
            return entry.priority in {"oov", "eyd_rule"} or entry.source == "custom"
        raise ValueError(f"Mode RAG tidak dikenali: {mode!r} (gunakan 'oov_only' atau 'all').")

    def retrieve(
        self,
        text: str,
        mode: str = "oov_only",
        top_k: int = 6,
    ) -> list[GlossaryEntry]:
        """Retrieve relevant glossary entries for input text.

        Uses exact word-boundary/phrase matching first, then high-precision
        character n-gram TF-IDF cosine matching for elongations or minor typos.
        """
        if not text or not text.strip():
            return []

        lowered = text.casefold()
        collapsed_text = _collapse_elongation(lowered)
        selected: dict[str, GlossaryEntry] = {}

        # Pass 1: exact word-boundary match (longest phrases first for precision)
        sorted_forms = sorted(self._forms_meta, key=lambda pair: len(pair[0]), reverse=True)
        for form, entry in sorted_forms:
            if not self._entry_allowed(entry, mode):
                continue
            key = entry.term.casefold()
            if key in selected:
                continue
            pattern = r"(?<![a-zA-Z0-9])" + re.escape(form) + r"(?![a-zA-Z0-9])"
            if re.search(pattern, lowered) or (
                len(form) >= 4 and re.search(pattern, collapsed_text)
            ):
                selected[key] = GlossaryEntry(
                    term=entry.term,
                    formal=entry.formal,
                    category=entry.category,
                    priority=entry.priority,
                    aliases=entry.aliases,
                    note=entry.note,
                    source=entry.source,
                    matched_form=form,
                    score=1.0,
                )

        # Pass 2: high-precision character n-gram TF-IDF fallback for single tokens >= 4 chars
        if len(selected) < top_k and self._vectorizer is not None and self._matrix is not None:
            raw_tokens = TOKEN_RE.findall(lowered)
            candidate_tokens = []
            for tok in raw_tokens:
                base = _collapse_elongation(_strip_light_affix(tok))
                if len(base) >= 4 and not base.isdigit():
                    candidate_tokens.append((tok, base))

            if candidate_tokens:
                query_texts = [base for _, base in candidate_tokens]
                q_mat = self._vectorizer.transform(query_texts)
                sims = cosine_similarity(q_mat, self._matrix)
                fuzzy_hits: list[tuple[float, str, GlossaryEntry]] = []
                for idx, (orig_tok, base_tok) in enumerate(candidate_tokens):
                    row = sims[idx]
                    best_idx = int(row.argmax())
                    best_score = float(row[best_idx])
                    if best_score < self.fuzzy_threshold:
                        continue
                    form, entry = self._forms_meta[best_idx]
                    if " " in form or len(form) < 4:
                        continue
                    # Never fuzzy-match a token that is already the formal EYD target itself
                    formal_lower = entry.formal.casefold()
                    if base_tok == formal_lower or orig_tok.casefold() == formal_lower:
                        continue
                    if re.search(rf"(?<![a-zA-Z0-9]){re.escape(base_tok)}(?![a-zA-Z0-9])", formal_lower):
                        continue
                    # Avoid short-edit mismatches between unrelated words of very different lengths
                    if abs(len(base_tok) - len(form)) > 2:
                        continue
                    if not self._entry_allowed(entry, mode):
                        continue
                    if entry.term.casefold() in selected:
                        continue
                    fuzzy_hits.append((best_score, orig_tok, entry))

                for score, orig_tok, entry in sorted(fuzzy_hits, key=lambda x: x[0], reverse=True):
                    key = entry.term.casefold()
                    if key in selected:
                        continue
                    selected[key] = GlossaryEntry(
                        term=entry.term,
                        formal=entry.formal,
                        category=entry.category,
                        priority=entry.priority,
                        aliases=entry.aliases,
                        note=entry.note,
                        source=entry.source,
                        matched_form=orig_tok,
                        score=round(score, 3),
                    )
                    if len(selected) >= top_k:
                        break

        results = list(selected.values())
        # Prioritize custom terms -> OOV terms -> EYD rules -> core terms, then score
        prio_rank = {"custom": 0, "oov": 1, "eyd_rule": 2, "core": 3}
        results.sort(
            key=lambda e: (
                0 if e.source == "custom" else prio_rank.get(e.priority, 4),
                -e.score,
                -len(e.term),
            )
        )
        return results[:top_k]

    @staticmethod
    def build_rag_system_prompt(
        base_system_prompt: str,
        retrieved_entries: Iterable[GlossaryEntry],
    ) -> str:
        """Append a compact, deterministic lexical-hint line to the base system prompt."""
        entries = list(retrieved_entries)
        if not entries:
            return base_system_prompt
        hints = "; ".join(f"{e.matched_form or e.term} = {e.formal}" for e in entries)
        return (
            f"{base_system_prompt}\n"
            f"Gunakan padanan baku berikut bila kata terkait muncul pada kalimat masukan "
            f"(keluarkan tetap hanya kalimat bakunya): {hints}."
        )

    @staticmethod
    def pre_ground_text(
        text: str,
        retrieved_entries: Iterable[GlossaryEntry],
    ) -> str:
        """Substitute matched OOV/custom slang spans with formal Indonesian phrases before QLoRA.

        Preserves the exact single-line ChatML system prompt seen during fine-tuning so
        compact 1.5B adapters avoid prompt-distribution shift while handling unseen slang.
        """
        entries = sorted(
            list(retrieved_entries),
            key=lambda e: len(e.matched_form or e.term),
            reverse=True,
        )
        grounded = text
        for entry in entries:
            form = (entry.matched_form or entry.term).strip()
            if not form:
                continue
            pattern = r"(?<![a-zA-Z0-9])" + re.escape(form) + r"(?![a-zA-Z0-9])"
            grounded = re.sub(pattern, entry.formal, grounded, flags=re.IGNORECASE)
        return re.sub(r"\s+", " ", grounded).strip()

    def as_table_rows(self, search: str = "", category: str = "Semua") -> list[list[str]]:
        """Return formatted rows for Gradio glossary preview table."""
        q = search.strip().casefold()
        rows: list[list[str]] = []
        for entry in self._entries:
            if category and category != "Semua" and entry.category != category:
                continue
            haystack = " ".join([entry.term, entry.formal, entry.category, entry.note, *entry.aliases]).casefold()
            if q and q not in haystack:
                continue
            rows.append(
                [
                    entry.term,
                    entry.formal,
                    entry.category,
                    entry.priority,
                    entry.source,
                    entry.note,
                ]
            )
        return rows

    def categories(self) -> list[str]:
        cats = sorted({e.category for e in self._entries})
        return ["Semua", *cats]
