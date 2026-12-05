"""The KataGo engine and networks used here, pinned by SHA-256.

``python -m aicup_go.katago.assets`` downloads whatever is missing into ``data/external/katago``,
checks every hash and extracts the engine AppImage (so it runs without FUSE); CUDA 13 and cuDNN 9
come from the project's PyTorch wheels (``engine_env``). Networks: ``g170e-b20`` (KataGo's 2020
run, CC0), ``kata1-b18`` (current run) and ``HUMAN`` (``b18c384nbt-humanv0``, Human SL).
"""

from __future__ import annotations

import argparse
import os
import shutil
import site
import subprocess
import urllib.request
import zipfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from aicup_go.common.runs import sha256_file

ROOT = Path("data/external/katago")
USER_AGENT = "aicup-go-setup/1.0 (research; python-urllib)"


@dataclass(frozen=True)
class Asset:
    file: str
    sha256: str
    urls: tuple[str, ...]  # tried in order; a ``.zip`` URL holds the file as ``member``
    member: str = ""


ENGINE = Asset(
    "katago-v1.18.2-cuda13.2-cudnn9.24.0-linux-x64.zip",
    "f75ad848543014c3ff8df6e9d378efc078c07d458c5e6def06bbb5df8accb169",
    (("https://github.com/lightvector/KataGo/releases/download/v1.18.2/"
      "katago-v1.18.2-cuda13.2-cudnn9.24.0-linux-x64.zip"),))
ENGINE_DIR = "katago-v1.18.2"

NETS = {
    "g170e-b20": Asset(
        "g170e-b20c256x2-s4384473088-d968438914.bin.gz",
        "da070fddb45e4d798a63b0be1960d604ad422690d82ac66b1d4ee41e8bf42536",
        ("https://katagoarchive.org/g170/neuralnets/g170e-b20c256x2-s4384473088-d968438914.zip",
         ("https://github.com/lightvector/KataGo/releases/download/v1.4.0/"
          "g170-b20c256x2-s4384473088-d968438914.bin.gz")),
        member="g170e-b20c256x2-s4384473088-d968438914/model.bin.gz"),
    "kata1-b18": Asset(
        "kata1-b18c384nbt-s9996604416-d4316597426.bin.gz",
        "9d7a6afed8ff5b74894727e156f04f0cd36060a24824892008fbb6e0cba51f1d",
        (("https://media.katagotraining.org/uploaded/networks/models/kata1/"
          "kata1-b18c384nbt-s9996604416-d4316597426.bin.gz"),)),
}
UPLOAD_NETS = ("g170e-b20",)
# KataGo's human model (Human SL, v1.15.0): human moves by rank. Kept out of NETS: it needs a
# rank setting on every query.
HUMAN = Asset(
    "b18c384nbt-humanv0.bin.gz",
    "637746e44f0efe00ad1245a50aa9bbf0716efe364c43965ead97bd6835d84ab5",
    ("https://media.katagotraining.org/uploaded/networks/models_extra/b18c384nbt-humanv0.bin.gz",
     "https://github.com/lightvector/KataGo/releases/download/v1.15.0/b18c384nbt-humanv0.bin.gz"))
# The human model's raw PyTorch checkpoint, and KataGo's Python code that loads it (the v1.18.2
# tag's source archive; only ``python/`` is unpacked).
HUMAN_CKPT = Asset(
    "b18c384nbt-humanv0.ckpt",
    "84b23476b56a73a775a0f09bad7d1c5c435690adb343aa851e80bf198c0c8b27",
    ("https://media.katagotraining.org/uploaded/networks/models_extra/b18c384nbt-humanv0.ckpt",))
KATAGO_SOURCE = Asset(
    "KataGo-1.18.2.zip",
    "f9f61281019c309bee12525d5c0557ffa5ed02155874c454cd600199409ec4ce",
    ("https://github.com/lightvector/KataGo/archive/refs/tags/v1.18.2.zip",))
KATAGO_PYTHON_DIR = "KataGo-src"


def install_katago_python(root: Path = ROOT) -> Path:
    """KataGo's ``python/`` directory of the pinned source archive, unpacked once."""
    dest = root / KATAGO_PYTHON_DIR / "python"
    if (dest / "katago").is_dir():
        return dest
    archive = fetch(KATAGO_SOURCE, root)
    prefix = "KataGo-1.18.2/python/"
    with zipfile.ZipFile(archive) as z:
        for name in z.namelist():
            if name.startswith(prefix) and not name.endswith("/"):
                out = dest / name[len(prefix):]
                out.parent.mkdir(parents=True, exist_ok=True)
                with z.open(name) as src, open(out, "wb") as dst:
                    shutil.copyfileobj(src, dst)
    return dest


def _download(url: str, dest: Path) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=120) as r, open(dest, "wb") as f:
        shutil.copyfileobj(r, f, 1 << 20)


def fetch(asset: Asset, root: Path = ROOT) -> Path:
    """The asset's file under ``root``, downloaded if missing; its SHA-256 is always checked."""
    path = root / asset.file
    if path.exists() and sha256_file(path) == asset.sha256:
        return path
    root.mkdir(parents=True, exist_ok=True)
    errors = []
    for url in asset.urls:
        tmp = root / (url.rsplit("/", 1)[1] + ".part")
        try:
            _download(url, tmp)
            if url.endswith(".zip") and asset.member:
                with zipfile.ZipFile(tmp) as z, z.open(asset.member) as src, \
                        open(path, "wb") as dst:
                    shutil.copyfileobj(src, dst, 1 << 20)
            else:
                tmp.replace(path)
        except (OSError, zipfile.BadZipFile, KeyError) as e:
            errors.append(f"{url}: {e}")
            continue
        finally:
            tmp.unlink(missing_ok=True)
        if sha256_file(path) == asset.sha256:
            return path
        errors.append(f"{url}: SHA-256 mismatch")
        path.unlink()
    raise SystemExit(f"cannot fetch {asset.file}: {errors}")


def engine_path(root: Path = ROOT) -> Path:
    return root / ENGINE_DIR / "squashfs-root" / "AppRun"


def install_engine(root: Path = ROOT) -> Path:
    """The extracted engine (``AppRun`` sets the path to the libraries bundled with it)."""
    exe = engine_path(root)
    archive = fetch(ENGINE, root)
    if exe.exists():
        return exe
    d = root / ENGINE_DIR
    shutil.rmtree(d, ignore_errors=True)
    d.mkdir(parents=True)
    with zipfile.ZipFile(archive) as z:
        z.extract("katago", d)
    image = (d / "katago").resolve()
    image.chmod(0o755)
    subprocess.run([str(image), "--appimage-extract"], cwd=d, check=True, capture_output=True)
    if not exe.exists():
        raise SystemExit(f"engine extraction failed: {exe} missing")
    return exe


def engine_env() -> dict[str, str]:
    """The environment for the engine: CUDA 13 and cuDNN 9 from the PyTorch wheels."""
    dirs = []
    for sp in site.getsitepackages():
        dirs += sorted(str(p) for p in (Path(sp) / "nvidia").glob("*/lib") if p.is_dir())
    env = dict(os.environ)
    env["LD_LIBRARY_PATH"] = ":".join([*dirs, env.get("LD_LIBRARY_PATH", "")]).rstrip(":")
    return env


def engine_version(exe: Path) -> str:
    out = subprocess.run([str(exe), "version"], env=engine_env(), capture_output=True,
                         text=True, check=True)
    return out.stdout.strip()


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--nets", default=",".join(NETS), help="comma-separated names")
    args = ap.parse_args(argv)
    exe = install_engine()
    for name in args.nets.split(","):
        print(f"{name}: {fetch(NETS[name])} OK")
    print(engine_version(exe))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
