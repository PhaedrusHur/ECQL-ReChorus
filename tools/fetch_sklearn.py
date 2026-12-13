# -*- coding: utf-8 -*-
"""Fetch the scikit-learn wheel from a fast PyPI mirror."""
import os
import re
import sys
import urllib.request
import zipfile

MIRROR = "https://mirrors.aliyun.com/pypi/simple/scikit-learn/"
OUT = "pylibs"
WHL = "wheels"


def main():
    html = urllib.request.urlopen(MIRROR, timeout=60).read().decode("utf-8", "ignore")
    links = re.findall(r'href="([^"]+)"', html)
    cands = [l for l in links if "1.7.2" in l and "cp313" in l
             and "win_amd64" in l and "cp313t" not in l]
    if not cands:
        print("no wheel found")
        return 1
    url = cands[-1].split("#")[0]
    if url.startswith("../../"):
        url = "https://mirrors.aliyun.com/pypi/" + url[6:]
    print("download", url)
    os.makedirs(WHL, exist_ok=True)
    fn = os.path.join(WHL, url.split("/")[-1])
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=300) as r, open(fn, "wb") as f:
        f.write(r.read())
    print("size", os.path.getsize(fn))
    with zipfile.ZipFile(fn) as z:
        z.extractall(OUT)
    print("extracted to", OUT)
    return 0


if __name__ == "__main__":
    sys.exit(main())
