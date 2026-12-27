"""Deterministic post-generation guardrail & EYD V verifier for Indonesian normalization."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterable

from src.slang_rag import GlossaryEntry

# Case-preserving EYD V & number-word fixes targeting documented errors
EYD_REPLACEMENTS: tuple[tuple[re.Pattern[str], str, str], ...] = (
    (re.compile(r"\bsatu\s+belas\b", re.IGNORECASE), "sebelas", "Bilangan 'satu belas' -> 'sebelas'"),
    (re.compile(r"\bberitahu\b", re.IGNORECASE), "beri tahu", "EYD V 'beritahu' -> 'beri tahu'"),
    (re.compile(r"\bmemberitahu\b", re.IGNORECASE), "memberi tahu", "EYD V 'memberitahu' -> 'memberi tahu'"),
    (re.compile(r"\bterimakasih\b", re.IGNORECASE), "terima kasih", "EYD V 'terimakasih' -> 'terima kasih'"),
    (re.compile(r"\bsekedar\b", re.IGNORECASE), "sekadar", "KBBI 'sekedar' -> 'sekadar'"),
    (re.compile(r"\banalisa\b", re.IGNORECASE), "analisis", "KBBI 'analisa' -> 'analisis'"),
    (re.compile(r"\bpraktek\b", re.IGNORECASE), "praktik", "KBBI 'praktek' -> 'praktik'"),
    (re.compile(r"\bijin\b", re.IGNORECASE), "izin", "KBBI 'ijin' -> 'izin'"),
    (re.compile(r"\bresiko\b", re.IGNORECASE), "risiko", "KBBI 'resiko' -> 'risiko'"),
    (re.compile(r"\baktifitas\b", re.IGNORECASE), "aktivitas", "KBBI 'aktifitas' -> 'aktivitas'"),
    (re.compile(r"\bapotik\b", re.IGNORECASE), "apotek", "KBBI 'apotik' -> 'apotek'"),
    (re.compile(r"\bantri\b", re.IGNORECASE), "antre", "KBBI 'antri' -> 'antre'"),
    (re.compile(r"\bsistim\b", re.IGNORECASE), "sistem", "KBBI 'sistim' -> 'sistem'"),
    (re.compile(r"\btehnik\b", re.IGNORECASE), "teknik", "KBBI 'tehnik' -> 'teknik'"),
    (re.compile(r"\bnasehat\b", re.IGNORECASE), "nasihat", "KBBI 'nasehat' -> 'nasihat'"),
    (re.compile(r"\bkarir\b", re.IGNORECASE), "karier", "KBBI 'karir' -> 'karier'"),
    (re.compile(r"\batlit\b", re.IGNORECASE), "atlet", "KBBI 'atlit' -> 'atlet'"),
    (re.compile(r"\bjaman\b", re.IGNORECASE), "zaman", "KBBI 'jaman' -> 'zaman'"),
    (re.compile(r"\bdimana\b", re.IGNORECASE), "di mana", "EYD V 'dimana' -> 'di mana'"),
    (re.compile(r"\bdisini\b", re.IGNORECASE), "di sini", "EYD V 'disini' -> 'di sini'"),
    (re.compile(r"\bhandphone\b", re.IGNORECASE), "telepon genggam", "Padanan baku 'handphone' -> 'telepon genggam'"),
    (re.compile(r"\bhand\s+phone\b", re.IGNORECASE), "telepon genggam", "Padanan baku 'hand phone' -> 'telepon genggam'"),
)

PREFIX_CLEAN_RE = re.compile(
    r"^\s*(?:hasil(?:\s+normalisasi)?|kalimat\s+baku|output|jawaban|versi\s+baku)\s*[:\-]\s*",
    re.IGNORECASE,
)

INTERROGATIVE_RE = re.compile(
    r"\b(apa|apakah|kenapa|knp|mengapa|gmn|gimana|bagaimana|kapan|dimana|di\s+mana|bolehkah|blh|siapa|berapa|mana)\b",
    re.IGNORECASE,
)
IMPERATIVE_RE = re.compile(r"\b(tolong|tlg|mohon|silakan|harap)\b", re.IGNORECASE)

FIRST_PERSON_SRC_RE = re.compile(r"\b(gw|gue|aku|sy|saya)\b", re.IGNORECASE)
SECOND_PERSON_SRC_RE = re.compile(r"\b(lu|lo|km|kamu|anda)\b", re.IGNORECASE)
SECOND_PERSON_TGT_RE = re.compile(r"\b(anda|kamu|saudara|bapak|ibu)\b", re.IGNORECASE)

BORROW_SRC_RE = re.compile(r"\b(blh|boleh|bisa|mau)\s+(pinjem|pinjam)\b", re.IGNORECASE)
PHONE_SRC_RE = re.compile(r"\b(telpon|telepon|nelpon|menelepon|telfon|call|hubungi)\b", re.IGNORECASE)

NUMBER_WORDS: dict[str, tuple[str, ...]] = {
    "0": ("nol", "kosong"),
    "1": ("satu", "se"),
    "2": ("dua",),
    "3": ("tiga",),
    "4": ("empat",),
    "5": ("lima",),
    "6": ("enam",),
    "7": ("tujuh",),
    "8": ("delapan",),
    "9": ("sembilan",),
    "10": ("sepuluh",),
    "11": ("sebelas",),
    "12": ("dua belas",),
    "13": ("tiga belas",),
    "14": ("empat belas",),
    "15": ("lima belas",),
    "16": ("enam belas",),
    "17": ("tujuh belas",),
    "18": ("delapan belas",),
    "19": ("sembilan belas",),
    "20": ("dua puluh",),
    "21": ("dua puluh satu",),
    "22": ("dua puluh dua",),
    "23": ("dua puluh tiga",),
    "24": ("dua puluh empat",),
    "30": ("tiga puluh",),
    "45": ("empat puluh lima",),
    "50": ("lima puluh",),
    "100": ("seratus",),
}

RESIDUAL_SLANG_TOKENS: frozenset[str] = frozenset(
    {
        "gpp", "yg", "dgn", "udh", "blm", "gbs", "gw", "gue", "lu", "lo",
        "nggak", "gak", "gk", "banget", "bgt", "yapping", "kls", "bsk",
        "nnti", "tlg", "skrg", "knp", "gmn", "klo", "utk", "krn", "mkn",
        "bwt", "sm", "tp", "jgn", "dosbing", "sempro", "salfok", "kalcer",
        "skena", "mleyot", "delulu", "pinjem", "bntr",
    }
)


@dataclass(frozen=True)
class GuardrailIssue:
    code: str
    severity: str  # "high" | "low"
    message: str


@dataclass
class GuardrailReport:
    cleaned_text: str
    passed: bool
    issues: list[GuardrailIssue] = field(default_factory=list)
    fixes_applied: list[str] = field(default_factory=list)
    retried: bool = False
    retry_accepted: bool = False

    @property
    def high_severity_issues(self) -> list[GuardrailIssue]:
        return [i for i in self.issues if i.severity == "high"]

    def status_label(self) -> str:
        if self.passed and not self.fixes_applied and not self.retry_accepted:
            return "PASS"
        if self.passed and (self.fixes_applied or self.retry_accepted):
            return "PASS (Auto-Fixed)"
        return f"PERINGATAN ({len(self.high_severity_issues)} isu)"


def _match_case(original: str, replacement: str) -> str:
    if original and original[0].isupper():
        return replacement[0].upper() + replacement[1:]
    return replacement


class NormalizationGuardrail:
    """Post-generation verifier & EYD V polish layer targeting known 1.5B failure modes."""

    def sanitize_output(self, text: str) -> tuple[str, list[str]]:
        fixes: list[str] = []
        cleaned = (text or "").strip()
        if not cleaned:
            return "", fixes

        # Take first non-empty line if model leaked extra commentary lines
        lines = [ln.strip() for ln in cleaned.splitlines() if ln.strip()]
        if len(lines) > 1:
            cleaned = lines[0]
            fixes.append("Menghapus baris komentar tambahan")

        # Strip common conversational prefixes like "Hasil: ..." before wrapping quotes
        without_prefix = PREFIX_CLEAN_RE.sub("", cleaned)
        if without_prefix != cleaned and without_prefix.strip():
            cleaned = without_prefix.strip()
            fixes.append("Menghapus awalan label keluaran")

        # Strip wrapping markdown backticks or quotes
        if cleaned.startswith("```") and cleaned.endswith("```"):
            cleaned = cleaned.strip("`").strip()
            fixes.append("Menghapus pembungkus blok kode")
        if len(cleaned) >= 2 and cleaned[0] == cleaned[-1] and cleaned[0] in {'"', "'"}:
            cleaned = cleaned[1:-1].strip()
            fixes.append("Menghapus tanda kutip pembungkus")

        cleaned = re.sub(r"\s+", " ", cleaned).strip()
        return cleaned, fixes

    def is_source_question(self, source_text: str) -> bool:
        src = (source_text or "").strip()
        if src.endswith("?"):
            return True
        if IMPERATIVE_RE.search(src):
            return False
        # Require interrogative cue at start or common question particles
        if INTERROGATIVE_RE.search(src) and re.search(
            r"^(apa|apakah|kenapa|knp|gmn|gimana|kapan|dimana|di\s+mana|bolehkah|blh|siapa|berapa)\b|"
            r"\b(apa|kapan|bagaimana|mengapa|siapa|berapa|bolehkah|blh|knp|gmn)\b",
            src,
            re.IGNORECASE,
        ):
            # Exclude declarative phrases like "saya tidak tahu mengapa..."
            if re.search(r"\b(tidak\s+tahu|idk|ga\s+tau|gk\s+tau|gak\s+tau)\b", src, re.IGNORECASE):
                return False
            return True
        return False

    def apply_eyd_polish(self, source_text: str, output_text: str) -> tuple[str, list[str]]:
        text, fixes = self.sanitize_output(output_text)
        if not text:
            return text, fixes

        for pattern, replacement, note in EYD_REPLACEMENTS:
            def _sub(match: re.Match[str], repl: str = replacement) -> str:
                return _match_case(match.group(0), repl)

            updated, count = pattern.subn(_sub, text)
            if count > 0:
                text = updated
                fixes.append(note)

        # Clean spacing around punctuation
        spaced = re.sub(r"\s+([,?!.])", r"\1", text)
        spaced = re.sub(r"\s+", " ", spaced).strip()
        if spaced != text:
            text = spaced
            fixes.append("Merapikan spasi tanda baca")

        # Capitalize leading alphabetic character
        if text and text[0].islower():
            text = text[0].upper() + text[1:]
            fixes.append("Kapitalisasi awal kalimat")

        # Ensure terminal punctuation
        if text and text[-1] not in ".?!":
            punct = "?" if self.is_source_question(source_text) else "."
            text = text + punct
            fixes.append(f"Menambahkan tanda baca akhir '{punct}'")
        elif text.endswith(".") and source_text.strip().endswith("?"):
            text = text[:-1] + "?"
            fixes.append("Menyelaraskan tanda tanya '?'")

        return text, fixes

    def check_pronouns_and_direction(self, source_text: str, output_text: str) -> list[GuardrailIssue]:
        issues: list[GuardrailIssue] = []
        has_first = bool(FIRST_PERSON_SRC_RE.search(source_text))
        has_second = bool(SECOND_PERSON_SRC_RE.search(source_text))

        if has_first and has_second and not SECOND_PERSON_TGT_RE.search(output_text):
            issues.append(
                GuardrailIssue(
                    code="pronoun_shift",
                    severity="high",
                    message="Pronomina orang kedua (km/lu/kamu/Anda) hilang atau bergeser pada hasil normalisasi.",
                )
            )

        if BORROW_SRC_RE.search(source_text) and re.search(r"\bmeminjamkan\b", output_text, re.IGNORECASE):
            issues.append(
                GuardrailIssue(
                    code="direction_flip",
                    severity="high",
                    message="Arah permintaan terbalik: masukan meminta 'meminjam', tetapi keluaran menulis 'meminjamkan'.",
                )
            )

        return issues

    def check_numbers_and_hallucination(self, source_text: str, output_text: str) -> list[GuardrailIssue]:
        issues: list[GuardrailIssue] = []
        out_lower = output_text.casefold()

        # Numeric preservation (digits or Indonesian number words)
        src_nums = re.findall(r"\b\d+\b", source_text)
        for num in src_nums:
            # Skip single-digit repetition shorthand like "diam2" handled separately; regex \b\d+\b ignores attached digits
            if re.search(rf"\b{re.escape(num)}\b", out_lower):
                continue
            words = NUMBER_WORDS.get(num, ())
            if words and any(re.search(rf"\b{re.escape(w)}\b", out_lower) for w in words):
                continue
            # Also accept standard Indonesian tens/hour rendering if num has no direct word entry
            if num in NUMBER_WORDS:
                issues.append(
                    GuardrailIssue(
                        code="number_missing",
                        severity="high",
                        message=f"Bilangan '{num}' pada masukan tidak dipertahankan secara tepat di keluaran.",
                    )
                )

        # Ungrounded 'menelepon' hallucination on 'ghosting' without phone cue
        if (
            re.search(r"\bghosting\b", source_text, re.IGNORECASE)
            and not PHONE_SRC_RE.search(source_text)
            and re.search(r"\bmenelepon\b", out_lower)
        ):
            issues.append(
                GuardrailIssue(
                    code="hallucination_detail",
                    severity="high",
                    message="Detail tambahan 'menelepon' muncul tanpa konteks telepon pada masukan 'ghosting'.",
                )
            )

        # Length bloat check (potential rambling / prompt echo)
        max_len = max(120, int(len(source_text) * 2.3) + 45)
        if len(output_text) > max_len:
            issues.append(
                GuardrailIssue(
                    code="length_bloat",
                    severity="high",
                    message=f"Panjang keluaran ({len(output_text)} kar.) melebihi batas wajar ({max_len} kar.).",
                )
            )

        # Detect leaked instruction prompt echo
        if "padanan baku berikut" in out_lower or "keluarkan tetap hanya" in out_lower:
            issues.append(
                GuardrailIssue(
                    code="prompt_leak",
                    severity="high",
                    message="Terdeteksi kebocoran instruksi prompt pada keluaran.",
                )
            )

        return issues

    def check_residual_slang(
        self,
        source_text: str,
        output_text: str,
        rag_entries: Iterable[GlossaryEntry] = (),
    ) -> list[GuardrailIssue]:
        issues: list[GuardrailIssue] = []
        out_lower = output_text.casefold()
        out_tokens = set(re.findall(r"[a-zA-Z0-9]+(?:-[a-zA-Z0-9]+)*", out_lower))
        residual = sorted(RESIDUAL_SLANG_TOKENS.intersection(out_tokens))
        # Also flag any retrieved OOV/custom slang term left verbatim in output
        for entry in rag_entries:
            if entry.priority == "oov" or entry.source == "custom":
                form = (entry.matched_form or entry.term).casefold()
                if form and form != entry.formal.casefold():
                    pat = r"(?<![a-zA-Z0-9])" + re.escape(form) + r"(?![a-zA-Z0-9])"
                    if re.search(pat, out_lower) and form not in residual:
                        residual.append(form)

        if residual:
            issues.append(
                GuardrailIssue(
                    code="residual_slang",
                    severity="high",
                    message=f"Kata tidak baku/slang masih tersisa di keluaran: {', '.join(residual[:5])}.",
                )
            )
        return issues

    def audit(
        self,
        source_text: str,
        output_text: str,
        rag_entries: Iterable[GlossaryEntry] = (),
        apply_polish: bool = True,
    ) -> GuardrailReport:
        entries = list(rag_entries)
        if apply_polish:
            cleaned, fixes = self.apply_eyd_polish(source_text, output_text)
        else:
            cleaned, fixes = self.sanitize_output(output_text)

        issues: list[GuardrailIssue] = []
        issues.extend(self.check_pronouns_and_direction(source_text, cleaned))
        issues.extend(self.check_numbers_and_hallucination(source_text, cleaned))
        issues.extend(self.check_residual_slang(source_text, cleaned, entries))

        high_issues = [i for i in issues if i.severity == "high"]
        return GuardrailReport(
            cleaned_text=cleaned,
            passed=len(high_issues) == 0,
            issues=issues,
            fixes_applied=fixes,
        )

    def build_retry_instruction(
        self,
        issues: Iterable[GuardrailIssue],
        rag_entries: Iterable[GlossaryEntry] = (),
    ) -> str:
        """Build a concise targeted correction instruction for 1 guardrail retry."""
        notes = [i.message for i in issues if i.severity == "high"]
        entries = list(rag_entries)
        hints = "; ".join(f"{e.matched_form or e.term} = {e.formal}" for e in entries)
        parts = ["Perbaiki hasil normalisasi dengan memperhatikan hal berikut:"]
        parts.extend(f"- {n}" for n in notes[:4])
        if hints:
            parts.append(f"- Gunakan padanan baku: {hints}.")
        parts.append("Keluarkan hanya satu kalimat bahasa Indonesia baku sesuai EYD V tanpa penjelasan tambahan.")
        return " ".join(parts)
