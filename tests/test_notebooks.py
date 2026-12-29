"""Run each notebook end to end, both blank and with the reference solutions swapped in."""
import importlib
import inspect
from pathlib import Path

import nbformat
import pytest
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = sorted(ROOT.glob("0*.ipynb"))


def _run(nb):
    NotebookClient(nb, timeout=900, kernel_name="python3", resources={"metadata": {"path": str(ROOT)}}).execute()
    return nb


def _texts(nb):
    out = []
    for cell in nb.cells:
        for o in cell.get("outputs", []):
            if o.output_type == "stream":
                out.append(o.text)
    return "\n".join(out)


def _exercise_cells(nb):
    return [c for c in nb.cells if "exercise" in c.metadata]


def test_notebooks_exist():
    assert len(NOTEBOOKS) == 6


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.stem)
def test_committed_notebook_has_no_outputs(path):
    nb = nbformat.read(path, as_version=4)
    assert all(not c.get("outputs") for c in nb.cells if c.cell_type == "code")


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.stem)
def test_stubs_match_solution_signatures(path):
    nb = nbformat.read(path, as_version=4)
    for cell in _exercise_cells(nb):
        info = cell.metadata["exercise"]
        mod = importlib.import_module(f"solutions.{info['module']}")
        ns = {}
        exec(cell.source, ns)
        for name in info["names"]:
            assert str(inspect.signature(ns[name])) == str(inspect.signature(getattr(mod, name))), name


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.stem)
def test_blank_notebook_runs_cleanly(path):
    """Run All on an untouched notebook must not raise, and nothing may claim to pass."""
    nb = _run(nbformat.read(path, as_version=4))
    text = _texts(nb)
    assert "not done yet" in text
    assert "ALL PASSED" not in text
    assert "0 of" in text


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.stem)
def test_notebook_passes_with_solutions(path):
    """Swap every stub for the reference solution, then run the notebook top to bottom."""
    nb = nbformat.read(path, as_version=4)
    for cell in _exercise_cells(nb):
        info = cell.metadata["exercise"]
        names = ", ".join(info["names"])
        cell.source = f"from solutions.{info['module']} import {names}" if names else "pass"
    nb = _run(nb)
    text = _texts(nb)
    n = sum(1 for c in nb.cells if "check" in c.metadata.get("tags", []))
    assert text.count("ALL PASSED") == n, text
    assert "FAIL" not in text
    assert f"{n} of {n} exercises passing." in text
