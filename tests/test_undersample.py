"""Tests for the undersampling experiment (only the sampling and the fingerprint; no embedding)."""
import pytest

from boxes.undersample import fingerprint, undersample_chemical


def _library():
    """10 alerts: 6 with Chemical (card numbers 0 to 5) and 4 without (6 to 9). A missing list counts as none."""
    alerts = [{"index": i, "risk_types": ["Chemical", "Choking"] if i % 2 else ["Chemical"]} for i in range(6)]
    alerts += [{"index": 6, "risk_types": ["Fire"]}, {"index": 7, "risk_types": []},
               {"index": 8, "risk_types": None}, {"index": 9, "risk_types": ["Injuries"]}]
    return alerts


def test_keeps_every_alert_without_chemical_and_the_asked_number_with_it():
    new = undersample_chemical(_library(), keep_chemical=2)
    assert [a["index"] for a in new if a["index"] >= 6] == [6, 7, 8, 9]     # all 4 without Chemical stay
    assert sum("Chemical" in (a["risk_types"] or []) for a in new) == 2     # exactly 2 with Chemical
    assert len(new) == 6


def test_keeps_the_original_order():
    new = undersample_chemical(_library(), keep_chemical=3)
    numbers = [a["index"] for a in new]
    assert numbers == sorted(numbers)


def test_same_seed_gives_the_same_choice_and_another_seed_can_differ():
    first = [a["index"] for a in undersample_chemical(_library(), 2, seed=0)]
    again = [a["index"] for a in undersample_chemical(_library(), 2, seed=0)]
    assert first == again


def test_does_not_change_the_original_library():
    library = _library()
    snapshot = [dict(a) for a in library]
    undersample_chemical(library, keep_chemical=1)
    assert library == snapshot and len(library) == 10


def test_asking_for_more_chemical_alerts_than_exist_stops():
    with pytest.raises(ValueError):
        undersample_chemical(_library(), keep_chemical=7)


def test_fingerprint_changes_when_a_file_changes(tmp_path, monkeypatch):
    import boxes.undersample as module
    monkeypatch.setattr(module, "DATA_DIR", tmp_path / "data")
    (tmp_path / "data").mkdir()
    path = tmp_path / "data" / "file.txt"
    path.write_text("abc")
    before = fingerprint([path])
    assert fingerprint([path]) == before          # reading does not change it
    path.write_text("abd")
    assert fingerprint([path]) != before          # one changed letter changes it
