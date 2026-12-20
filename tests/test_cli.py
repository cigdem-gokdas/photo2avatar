import json

import pytest

from photo2avatar import cli, doctor


def test_version(capsys):
    with pytest.raises(SystemExit) as e:
        cli.main(["--version"])
    assert e.value.code == 0
    assert "photo2avatar" in capsys.readouterr().out


def test_build_remote_only_backend_needs_hf(capsys):
    assert cli.main(["build", "selfie.jpg", "--backend", "trellis"]) == 1
    assert "--where hf" in capsys.readouterr().err


def test_build_missing_photo(capsys, tmp_path):
    pytest.importorskip("torch")
    assert cli.main(["build", str(tmp_path / "nope.jpg"), "-o", str(tmp_path / "out")]) == 1


def test_unknown_backend_rejected():
    with pytest.raises(SystemExit):
        cli.main(["build", "selfie.jpg", "--backend", "nope"])


def test_doctor_json_and_exit_code(capsys, monkeypatch):
    checks = [doctor.Check("A", doctor.OK, "fine"), doctor.Check("B", doctor.WARN, "meh")]
    monkeypatch.setattr(doctor, "run_checks", lambda: checks)
    assert cli.main(["doctor", "--json"]) == 0
    assert [c["name"] for c in json.loads(capsys.readouterr().out)] == ["A", "B"]
    checks.append(doctor.Check("C", doctor.FAIL, "broken"))
    assert cli.main(["doctor"]) == 1


def test_prep_non_image_is_one_line(capsys, tmp_path):
    (tmp_path / "x.md").write_text("# not a picture")
    assert cli.main(["prep", str(tmp_path / "x.md"), "-o", str(tmp_path / "o")]) == 1
    assert "not an image" in capsys.readouterr().err
