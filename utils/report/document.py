"""output/report/: one CSV per table, and results.md put together from one section per task.

Every report run writes its own section with `write_section`; results.md is then built again from
all the sections there are, in the order of their numbers. The text at the top (what is
provisional, what was not done) is docs/report-notes.md and the sentences on what each result means
are docs/report-meaning.md, both written by hand. After changing them: python -m utils.report.document
"""

import datetime
import re
import subprocess
from pathlib import Path

import rocket_physics

from utils.output.results import write_table
from utils.paths import CONFIG, OUTPUT, ROOT

REPORT = OUTPUT / "report"
NOTES = ROOT / "docs" / "report-notes.md"
MEANING = ROOT / "docs" / "report-meaning.md"
CASES = ["cs1", "cs2a", "cs2b", "eu1", "eu2"]
SEED = 2026


def rocket_name(case: str) -> str:
    """As the report writes it: cs2a -> CS2a."""
    return case[:3].upper() + case[3:]


def markdown_table(rows: list[dict]) -> str:
    """The rows as a markdown table; numbers must be formatted already."""
    names = list(rows[0])
    lines = ["| " + " | ".join(names) + " |", "|" + "---|" * len(names)]
    lines += ["| " + " | ".join(str(row[name]) for name in names) + " |" for row in rows]
    return "\n".join(lines)


def fixed(value: float, digits: int = 1) -> str:
    """A number with a fixed number of decimals; "none" if it is infinite, "-" if unknown."""
    if value != value:
        return "-"
    if value in (float("inf"), float("-inf")):
        return "none"
    text = f"{value:.{digits}f}"
    return text[1:] if text.startswith("-") and float(text) == 0.0 else text


def write_csv_table(name: str, rows: list[dict]) -> None:
    REPORT.mkdir(parents=True, exist_ok=True)
    write_table(REPORT / f"{name}.csv", rows)


def write_section(task: str, title: str, text: str, command: str) -> None:
    """The section of a task ("3.3"), and results.md with it."""
    folder = REPORT / "sections"
    folder.mkdir(parents=True, exist_ok=True)
    body = f"## {task} {title}\n\n{text.strip()}\n\nCommand: `{command}`\n"
    (folder / f"{task}.md").write_text(body, encoding="utf-8")
    build()


def build() -> Path:
    """results.md from the sections, each with what it means under its heading."""
    paths = sorted((REPORT / "sections").glob("*.md"), key=lambda path: _number(path.stem))
    meaning, parts = meanings(), [_header()]
    for path in paths:
        heading, _, rest = path.read_text(encoding="utf-8").partition("\n\n")
        said = [f"**Meaning.** {meaning[path.stem]}"] if path.stem in meaning else []
        parts.append("\n\n".join([heading, *said, rest]))
    path = REPORT / "results.md"
    path.write_text("\n".join(parts), encoding="utf-8")
    return path


def meanings() -> dict[str, str]:
    """Task -> text of docs/report-meaning.md, where every task has a heading "## <task>"."""
    if not MEANING.is_file():
        return {}
    parts = re.split(r"^## (\S+)\s*$", MEANING.read_text(encoding="utf-8"), flags=re.MULTILINE)
    return {task: text.strip() for task, text in zip(parts[1::2], parts[2::2], strict=True)}


def _number(task: str) -> list[int]:
    return [int(part) for part in re.findall(r"\d+", task)]


def _git(*arguments: str) -> str:
    return subprocess.run(
        ["git", *arguments], cwd=ROOT, capture_output=True, text=True, check=True
    ).stdout.strip()


def _header() -> str:
    changed = " plus changes that are not committed" if _git("status", "--porcelain") else ""
    library = Path(rocket_physics.__file__).parent.as_posix()
    notes = NOTES.read_text(encoding="utf-8").strip() if NOTES.is_file() else ""
    return (
        "# simulation-3: results for the air brake report\n\n"
        f"- Commit: {_git('rev-parse', '--short', 'HEAD')} (branch "
        f"{_git('branch', '--show-current')}){changed}\n"
        f"- Date: {datetime.date.today().isoformat()}\n"
        f"- Library: {library}\n"
        f"- Point mass, prediction plant M1, seed {SEED}. Heights are above the ground.\n\n"
        f"{notes}\n\n### Files in `config/` with PROVISIONAL values\n\n{_provisional()}\n"
    )


def _provisional() -> str:
    """Every PROVISIONAL remark in config/, with the values right below it."""
    found = []
    for path in sorted(CONFIG.rglob("*.toml")):
        name = path.relative_to(CONFIG).as_posix()
        lines = path.read_text(encoding="utf-8").splitlines()
        found += [f"- `{name}`: {text}" for text in provisional_remarks(lines)]
    return "\n".join(found)


def provisional_remarks(lines: list[str]) -> list[str]:
    """The comment from every "PROVISIONAL" to its end, and the lines with values after it."""
    remarks = []
    for i, line in enumerate(lines):
        if "PROVISIONAL" not in line:
            continue
        words, k = [line.split("PROVISIONAL", 1)[1].strip().lstrip(".:, ")], i + 1
        if line.startswith("#"):
            while k < len(lines) and lines[k].startswith("#"):
                words.append(lines[k].strip("# "))
                k += 1
            values = []
            while k < len(lines) and lines[k].strip() and not lines[k].startswith("#"):
                values.append(lines[k].split("#")[0].strip())
                k += 1
        else:  # a remark behind a value
            values = [line.split("#")[0].strip()]
        text = " ".join(word for word in words if word)
        remarks.append(text + (f" (`{'; '.join(values)}`)" if values else ""))
    return remarks


if __name__ == "__main__":
    print(f"wrote {build()}")
