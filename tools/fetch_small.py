# -*- coding: utf-8 -*-
"""Fetch small pure-python wheels from a fast PyPI mirror and unpack them."""
import os
import re
import sys
import urllib.request
import zipfile

MIRROR = "https://mirrors.aliyun.com/pypi/simple/{pkg}/"
OUT = "pylibs"
WHL = "wheels"

PACKAGES = {"joblib": "1.5.2", "threadpoolctl": "3.6.0", "colorlog": "6.9.0"}


def main():
    os.makedirs(WHL, exist_ok=True)
    for pkg, ver in PACKAGES.items():
        html = urllib.request.urlopen(MIRROR.format(pkg=pkg), timeout=60).read().decode("utf-8", "ignore")
        links = [l.split("#")[0] for l in re.findall(r'href="([^"]+)"', html)]
        cands = [l for l in links if ver in l and l.endswith(".whl")
                 and ("py3-none-any" in l or "py2.py3-none-any" in l)]
        if not cands:
            print(pkg, "no pure wheel")
            continue
        url = cands[-1].split("#")[0]
        if url.startswith("../../"):
            url = "https://mirrors.aliyun.com/pypi/" + url[6:]
        fn = os.path.join(WHL, url.split("/")[-1])
        print("download", pkg, os.path.basename(fn), flush=True)
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=120) as r, open(fn, "wb") as f:
            f.write(r.read())
        with zipfile.ZipFile(fn) as z:
            z.extractall(OUT)
    print("done")


if __name__ == "__main__":
    sys.exit(main())
