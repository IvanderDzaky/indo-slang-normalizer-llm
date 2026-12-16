"""Compile laporan/main.tex with MiKTeX pdflatex + bibtex and copy descriptive PDF."""

import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "laporan"
MIKTEX = Path.home() / "AppData/Local/Programs/MiKTeX/miktex/bin/x64"
JOB = "main"


def run(command: list[str], step: str) -> str:
    result = subprocess.run(command, cwd=REPORT, capture_output=True, text=True, errors="replace")
    if result.returncode != 0:
        print(f"=== ERROR at {step} ===")
        print(result.stdout[-3500:])
        print(result.stderr[-1500:])
        sys.exit(f"Gagal menjalankan: {' '.join(command)}")
    return result.stdout


def output_name() -> str:
    source = (REPORT / f"{JOB}.tex").read_text(encoding="utf-8")
    match = re.search(r"\\newcommand\{\\ReportTitle\}\{Laporan (.*?)\}\s*$", source, re.M | re.S)
    title = match.group(1) if match else "Laporan"
    title = title.replace("\\\\", " ").replace(":", " -").replace("\n", " ")
    slug = re.sub(r"[^0-9A-Za-z]+", "-", title).strip("-").lower()
    return f"Laporan-{slug}.pdf"


def main() -> int:
    pdflatex = str(MIKTEX / "pdflatex.exe") if (MIKTEX / "pdflatex.exe").exists() else "pdflatex"
    bibtex = str(MIKTEX / "bibtex.exe") if (MIKTEX / "bibtex.exe").exists() else "bibtex"

    run([pdflatex, "-interaction=nonstopmode", f"{JOB}.tex"], "pdflatex pass 1")
    run([bibtex, JOB], "bibtex")
    run([pdflatex, "-interaction=nonstopmode", f"{JOB}.tex"], "pdflatex pass 2")
    run([pdflatex, "-interaction=nonstopmode", f"{JOB}.tex"], "pdflatex pass 3")

    log_text = (REPORT / f"{JOB}.log").read_text(encoding="utf-8", errors="replace")
    undef = [l for l in log_text.splitlines() if "Undefined" in l or "Citation" in l and "undefined" in l]
    overfull = [l for l in log_text.splitlines() if "Overfull \\hbox" in l]
    print(f"Undefined refs/citations: {len(undef)}")
    for u in undef[:10]:
        print("  ", u)
    print(f"Overfull hboxes: {len(overfull)}")
    for o in overfull[:15]:
        print("  ", o)

    target = REPORT / output_name()
    shutil.move(str(REPORT / f"{JOB}.pdf"), str(target))

    # Clean auxiliary LaTeX build files (keep descriptive PDF and .bbl)
    for pattern in ("*.aux", "*.log", "*.toc", "*.lof", "*.lot", "*.blg", "*.out"):
        for path in REPORT.glob(pattern):
            path.unlink()

    size_kb = target.stat().st_size / 1024
    print(f"PDF generated: {target.relative_to(ROOT)} ({size_kb:.1f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
