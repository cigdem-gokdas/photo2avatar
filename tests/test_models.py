import pytest

from photo2avatar import models


class Boom:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def read(self, n):
        raise KeyboardInterrupt


def test_download_removes_part_file_on_interrupt(tmp_path, monkeypatch):
    monkeypatch.setattr(models.urllib.request, "urlopen", lambda *a, **k: Boom())
    with pytest.raises(KeyboardInterrupt):
        models._download("http://x", tmp_path / "m.bin", 10)
    assert list(tmp_path.iterdir()) == []
