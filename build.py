"""Build the problem-set notebooks from their sources in src/.

Each source is a Python file in "percent" format:

    # %% [markdown]        a markdown cell; every line starts with "# "
    # %%                   a code cell

Solutions are marked by regions, in code or markdown:

    ### BEGIN SOLUTION
    ...the answer...
    ### END SOLUTION

Two notebooks are written per source:

    solutions/<name>.ipynb   everything, executed (outputs included)
    student/<name>.ipynb     solution regions replaced by a stub, not executed

Usage:  python build.py [name ...] [--no-exec] [--html]
"""

from __future__ import annotations

import argparse
import pathlib
import re
import sys

import nbformat
from nbclient import NotebookClient

ROOT = pathlib.Path(__file__).resolve().parent
SRC, SOL, STU = ROOT / "src", ROOT / "solutions", ROOT / "student"

CELL_RE = re.compile(r"^# %%(?P<rest>.*)$")
CODE_STUB = "raise NotImplementedError  # your code here"
MD_STUB = "*Your answer here.*"


def parse(text: str) -> list[tuple[str, str]]:
    cells: list[tuple[str, list[str]]] = []
    kind, lines = None, []
    for line in text.splitlines():
        m = CELL_RE.match(line)
        if m:
            if kind is not None:
                cells.append((kind, lines))
            kind = "markdown" if "[markdown]" in m.group("rest") else "code"
            lines = []
        elif kind is not None:
            lines.append(line)
    if kind is not None:
        cells.append((kind, lines))
    out = []
    for kind, lines in cells:
        if kind == "markdown":
            lines = [l[2:] if l.startswith("# ") else l.lstrip("#") for l in lines]
        body = "\n".join(lines).strip("\n")
        if body:
            out.append((kind, body))
    return out


def strip_solutions(kind: str, body: str) -> str:
    out, inside, indent = [], False, ""
    for line in body.splitlines():
        s = line.strip()
        if s == "### BEGIN SOLUTION":
            inside, indent = True, line[: len(line) - len(line.lstrip())]
            out.append(indent + (CODE_STUB if kind == "code" else MD_STUB))
            continue
        if s == "### END SOLUTION":
            inside = False
            continue
        if not inside:
            out.append(line)
    return "\n".join(out)


def keep_solutions(body: str) -> str:
    return "\n".join(l for l in body.splitlines()
                     if l.strip() not in ("### BEGIN SOLUTION", "### END SOLUTION"))


def make_nb(cells, student: bool):
    nb = nbformat.v4.new_notebook()
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    for kind, body in cells:
        body = strip_solutions(kind, body) if student else keep_solutions(body)
        nb.cells.append(nbformat.v4.new_markdown_cell(body) if kind == "markdown"
                        else nbformat.v4.new_code_cell(body))
    return nb


def build(name: str, execute: bool, html: bool) -> None:
    cells = parse((SRC / f"{name}.py").read_text())
    SOL.mkdir(exist_ok=True)
    STU.mkdir(exist_ok=True)
    nbformat.write(make_nb(cells, student=True), STU / f"{name}.ipynb")
    sol = make_nb(cells, student=False)
    if execute:
        NotebookClient(sol, timeout=1800, kernel_name="python3",
                       resources={"metadata": {"path": str(SOL)}}).execute()
    nbformat.write(sol, SOL / f"{name}.ipynb")
    if html:
        from nbconvert import HTMLExporter
        body, _ = HTMLExporter().from_notebook_node(sol)
        (SOL / f"{name}.html").write_text(body)
    print(f"built {name}", "(executed)" if execute else "")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="*")
    ap.add_argument("--no-exec", action="store_true")
    ap.add_argument("--html", action="store_true")
    a = ap.parse_args()
    names = a.names or sorted(p.stem for p in SRC.glob("m*.py"))
    for n in names:
        build(n, not a.no_exec, a.html)


if __name__ == "__main__":
    sys.exit(main())
