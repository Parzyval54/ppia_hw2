"""Check the report against the character limits of the HW2 template.

The template (``PPIA HOMEWORK 2.odt``) caps four sections and leaves the others
free:

    The setting                              1500 characters
    The data                                 4000 characters
    Utility                                  no limit
    Risks and threats                        no limit
    Implementing privacy-preserving solutions 9000 characters
    Discussion, conclusion and open challenges 1500 characters
    GenAI disclosure                         no limit
    Group members contribution               no limit

Running text only: float environments (tables, figures) and ``\\todo``
placeholders are excluded, since neither is prose that survives into the
submitted report. Whitespace is collapsed, so wrapped lines count once.

    python3 limits.py            # check report/main.tex
    python3 limits.py other.tex
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

LIMITS = {
    "The setting": 1500,
    "The data": 4000,
    "Utility": None,
    "Risks and threats": None,
    "Implementing privacy-preserving solutions": 9000,
    "Discussion, conclusion and open challenges": 1500,
    "GenAI disclosure": None,
    "Group members contribution": None,
}


def strip_latex(chunk: str) -> tuple[str, str]:
    """Return (running text, todo text) for one section body."""
    chunk = re.sub(r"\\begin\{(table|figure)\}.*?\\end\{\1\}", " ", chunk, flags=re.S)
    # displayed equations count like inline math; only the environment names go
    chunk = re.sub(r"\\(begin|end)\{[^}]*\}", " ", chunk)

    todos: list[str] = []

    def keep_todo(match: re.Match) -> str:
        todos.append(match.group(1))
        return " "

    chunk = re.sub(r"\\todo\{((?:[^{}]|\{[^{}]*\})*)\}", keep_todo, chunk)
    chunk = re.sub(r"\\(label|ref|cite|eqref|includegraphics)(\[[^\]]*\])?\{[^}]*\}", " ", chunk)
    # keep the argument of text-shaping commands, drop every other command
    chunk = re.sub(r"\\(texttt|emph|textbf|textit|text|mathrm)(\[[^\]]*\])?\{([^{}]*)\}", r"\3", chunk)
    chunk = re.sub(r"\\[a-zA-Z]+\*?(\[[^\]]*\])?", " ", chunk)
    chunk = chunk.replace("{,}", ",").replace("\\%", "%").replace("~", " ")
    chunk = re.sub(r"[{}$]", "", chunk)
    chunk = re.sub(r"\s+", " ", chunk).strip()
    return chunk, " ".join(todos).strip()


def main() -> int:
    path = Path(sys.argv[1] if len(sys.argv) > 1 else "main.tex")
    source = path.read_text(encoding="utf-8")
    body = source.split(r"\begin{document}")[1].split(r"\begin{thebibliography}")[0]

    parts = re.split(r"\\section\{([^{}]*)\}", body)
    header, sections = parts[0], list(zip(parts[1::2], parts[2::2]))

    print(f"{'section':<45}{'chars':>7}{'limit':>7}  status")
    print("-" * 74)
    total = 0
    failed = False
    for title, chunk in sections:
        text, todos = strip_latex(chunk)
        count = len(text)
        total += count
        limit = LIMITS.get(title)
        if limit is None:
            status = "free"
        elif count <= limit:
            status = f"ok ({limit - count} left)"
        else:
            status = f"OVER by {count - limit}"
            failed = True
        suffix = "  + todo" if todos else ""
        print(f"{title:<45}{count:>7}{limit if limit else '-':>7}  {status}{suffix}")

    unknown = [t for t, _ in sections if t not in LIMITS]
    if unknown:
        print(f"\nnot in the template: {', '.join(unknown)}")
        failed = True

    header_text, _ = strip_latex(header)
    print("-" * 74)
    print(f"{'total running text':<45}{total:>7}         (+{len(header_text)} in the header)")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
