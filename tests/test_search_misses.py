import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))

from search_misses import first_true_rank, found_at, replace_section, types_in, wrong_types  # noqa: E402

NEIGH = [["A"], ["B"], ["B", "C"], ["D"], ["A"], ["Cuts"]]


def test_found_at_grows_with_k():
    assert not found_at({"Cuts"}, NEIGH, 5)
    assert found_at({"Cuts"}, NEIGH, 6)
    assert found_at({"C"}, NEIGH, 5)
    assert not found_at({"Z"}, NEIGH, 6)


def test_first_true_rank():
    assert first_true_rank({"Cuts"}, NEIGH) == 6
    assert first_true_rank({"C", "D"}, NEIGH) == 3
    assert first_true_rank({"Z"}, NEIGH) is None


def test_wrong_types():
    assert types_in(NEIGH, 3) == {"A", "B", "C"}
    assert wrong_types({"A"}, NEIGH, 3) == {"B", "C"}
    assert wrong_types({"A", "B", "C"}, NEIGH, 3) == set()


def test_replace_section_keeps_the_rest():
    old = "# T\n\n## One\nx\n\n## Search\nold\n\n## Three\nz\n"
    new = replace_section(old, "## Search", "## Search\nnew\n")
    assert "old" not in new and "new" in new and "## One" in new and "## Three\nz" in new
    assert replace_section("# T\n", "## Search", "## Search\nnew").endswith("## Search\nnew\n")
    assert replace_section(new, "## Search", "## Search\nnew2\n").count("## Search") == 1
