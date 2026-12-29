"""output/report/: the sections and results.md."""

import math

from utils.report import area, document


def test_sections_are_put_in_the_order_of_their_numbers(tmp_path, monkeypatch):
    monkeypatch.setattr(document, "REPORT", tmp_path)
    for task in ["3.3", "2.4", "2.10"]:
        document.write_section(task, f"title {task}", "text", "python -m x")
    text = (tmp_path / "results.md").read_text(encoding="utf-8")
    places = [text.index(f"## {task} title") for task in ["2.4", "2.10", "3.3"]]
    assert places == sorted(places)
    assert text.startswith("# simulation-3")
    assert "- Commit:" in text and "Command: `python -m x`" in text


def test_numbers():
    assert document.fixed(28.649) == "28.6"
    assert document.fixed(-0.01) == "0.0"
    assert document.fixed(math.inf) == "none"
    assert document.fixed(math.nan) == "-"


def test_area_table_has_models_as_rows_and_rockets_as_columns():
    rows = [
        {"case": case, "model": model, "area": value}
        for case, value in [("cs1", 1.0), ("eu1", 2.0)]
        for model in ["linearised", "split", "coupled"]
    ]
    lines = area.table(rows, "area").splitlines()
    assert lines[0] == "| Drag model | CS1 | EU1 |"
    assert lines[2] == "| linearised | 1.0 | 2.0 |"
    assert len(lines) == 5


def test_meaning_goes_under_the_heading(tmp_path, monkeypatch):
    meaning = tmp_path / "meaning.md"
    meaning.write_text("# Meanings\n\n## 2.4\n\nWind matters.\n\n## 5.1\n\nOther.\n", "utf-8")
    monkeypatch.setattr(document, "REPORT", tmp_path)
    monkeypatch.setattr(document, "MEANING", meaning)
    document.write_section("2.4", "Sensitivity", "the table", "python -m x")
    text = (tmp_path / "results.md").read_text(encoding="utf-8")
    assert "## 2.4 Sensitivity\n\n**Meaning.** Wind matters.\n\nthe table" in text
    assert "Other" not in text


def test_every_provisional_value_is_listed():
    lines = ["# PROVISIONAL: a guess,", "# not measured.", "a = 1.0  # m", "b = 2.0", "", "c = 3"]
    lines += ["d = 4  # PROVISIONAL, too"]
    found = document.provisional_remarks(lines)
    assert found == ["a guess, not measured. (`a = 1.0; b = 2.0`)", "too (`d = 4`)"]
