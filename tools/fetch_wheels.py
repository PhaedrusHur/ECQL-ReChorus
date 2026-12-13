# -*- coding: utf-8 -*-
"""Download pure/binary wheels from PyPI and unpack them into a local
`pylibs` directory, so that ReChorus can run with the torch-enabled
interpreter without touching its read-only site-packages.

Usage: python tools/fetch_wheels.py pylibs
"""
import json
import os
import sys
import urllib.request
import zipfile

PACKAGES = {
    "pandas": "2.3.3",
    "pytz": "2025.2",
    "scipy": "1.16.3",
    "scikit-learn": "1.7.2",
    "tqdm": "4.67.1",
    "PyYAML": "6.0.3",
    "colorlog": "6.9.0",
}


def pick_wheel(files):
    cands = []
    for f in files:
        name = f["filename"]
        if not name.endswith(".whl"):
            continue
        if "cp313" in name and "win_amd64" in name:
            cands.append(f)
        elif "py3-none-any" in name:
            cands.append(f)
    if not cands:
        return None
    # prefer a binary wheel over pure python, then the largest (usually most complete)
    cands.sort(key=lambda f: ("cp313" not in f["filename"], -f["size"]))
    return cands[0]


def main():
    target = sys.argv[1] if len(sys.argv) > 1 else "pylibs"
    whl_dir = os.path.join(os.path.dirname(target), "wheels")
    os.makedirs(target, exist_ok=True)
    os.makedirs(whl_dir, exist_ok=True)
    for pkg, ver in PACKAGES.items():
        url = f"https://pypi.org/pypi/{pkg}/{ver}/json"
        print(f"[fetch] {pkg}=={ver}", flush=True)
        data = json.load(urllib.request.urlopen(url, timeout=60))
        f = pick_wheel(data["urls"])
        if f is None:
            print(f"  !! no compatible wheel for {pkg}=={ver}")
            continue
        dst = os.path.join(whl_dir, f["filename"])
        if not os.path.exists(dst):
            req = urllib.request.Request(f["url"], headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=300) as r, open(dst, "wb") as out:
                out.write(r.read())
        print(f"  unpack {f['filename']} ({f['size']/1e6:.1f} MB)", flush=True)
        with zipfile.ZipFile(dst) as z:
            z.extractall(target)
    print("done ->", os.path.abspath(target))


if __name__ == "__main__":
    main()
