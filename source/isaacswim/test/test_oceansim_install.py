import io
import json
import tarfile

import pytest

from isaacswim import oceansim, oceansim_render


@pytest.fixture
def archive(tmp_path, monkeypatch):
    path = tmp_path / "oceansim.tar.gz"
    with tarfile.open(path, "w:gz") as tar:
        for name, data in {"OceanSim-abc/config/extension.toml": b"[package]\n",
                           "OceanSim-abc/isaacsim/oceansim/__init__.py": b"",
                           "OceanSim-abc/isaacsim/oceansim/utils/asset_path.json":
                               b'{"asset_path": "/home/someone/assets"}',
                           "OceanSim-abc/media/big.gif": b"x" * 100}.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    monkeypatch.setattr(oceansim, "OCEANSIM_URL", path.as_uri() + "#{commit}")
    monkeypatch.setenv("ISAACSWIM_CACHE", str(tmp_path / "cache"))
    monkeypatch.setattr(oceansim_render, "_oceansim_roots", lambda: [])
    monkeypatch.delenv("ISAACSWIM_OCEANSIM_INSTALL", raising=False)
    return tmp_path


def test_fetch_extracts_the_extension_without_media(archive):
    root = oceansim.fetch("abc")
    assert (root / "config" / "extension.toml").is_file()
    assert (root / "isaacsim" / "oceansim" / "__init__.py").is_file()
    assert not (root / "media").exists()
    assert (root / ".isaacswim_commit").read_text() == "abc"
    registered = json.loads((root / "isaacsim/oceansim/utils/asset_path.json").read_text())
    assert registered["asset_path"] == str(root.parent / "assets")
    assert (root.parent / "assets").is_dir()
    assert oceansim.fetch("abc") == root


def test_locate_downloads_when_missing(archive):
    assert oceansim.locate() == str(oceansim.cached_root())


def test_locate_can_skip_the_download(archive, monkeypatch):
    assert oceansim.locate(install=False) is None
    monkeypatch.setenv("ISAACSWIM_OCEANSIM_INSTALL", "0")
    assert oceansim.locate() is None
    assert not oceansim.cached_root().exists()


def test_locate_prefers_an_existing_copy(archive, monkeypatch):
    existing = archive / "extsUser" / "OceanSim"
    (existing / "config").mkdir(parents=True)
    (existing / "config" / "extension.toml").write_text("")
    monkeypatch.setattr(oceansim_render, "_oceansim_roots", lambda: [str(existing)])
    assert oceansim.locate() == str(existing)
    assert not oceansim.cached_root().exists()
