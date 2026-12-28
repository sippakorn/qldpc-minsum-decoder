"""paper/tables/radii.tex must be what scripts/make_paper_table.py makes from the
committed counts. Claude-written, disclosed."""

import importlib.util
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_spec = importlib.util.spec_from_file_location("make_paper_table", os.path.join(ROOT, "scripts", "make_paper_table.py"))
table = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(table)


def test_table_file_is_up_to_date():
    with open(os.path.join(ROOT, table.OUT)) as f:
        assert f.read() == table.render()


def test_entries_that_the_text_will_quote():
    ds, wmax, body = table.entries()
    rows = {(kind, k): dict(zip(ds, cells)) for kind, k, cells in body}
    assert (ds, wmax) == ([7, 9, 11, 13], [4, 5, 5, 5])
    assert set(rows[("plain", "MS")].values()) == {"$1$ / $3$"}
    assert all(set(rows[("loc_worst", k)].values()) == {"$2$ / $3$"} for k in (1, 2, 3))
    assert rows[("guess", 1)][11] == rows[("guess", 1)][13] == "$3$ / $4$"
    assert rows[("guess", 2)][9] == "$4$ / ${\\geq}5$" and rows[("guess", 2)][11] == "$5$ / ${\\geq}5$"
    assert rows[("guess", 2)][13] == "$5^{\\dagger}$ / ${\\geq}5$"     # exact only through the three-L pattern
    assert rows[("loc_best", 3)][13] == "${\\geq}5$ / ${\\geq}5$"       # nothing bounds it from above
    assert rows[("guess", 3)][13] == "--"
