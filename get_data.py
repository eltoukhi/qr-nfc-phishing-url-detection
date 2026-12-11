"""Download the three public inputs used by the experiments.

Files are written into the repository root under the names the experiment
scripts expect:

    PhiUSIIL_Phishing_URL_Dataset.csv   (from the UCI archive, id 967)
    pt.csv                              (PhishTank verified-online feed)
    top-1m.csv                          (Tranco top-1M, domain column only)

Usage:
    python get_data.py [--dest .]

Notes
-----
* PhiUSIIL is a fixed release, so downloads of it are stable.
* The PhishTank feed is a rolling list of URLs verified as online at download
  time. Re-downloading it later returns a different set of URLs, which is why
  the frozen snapshots in data/ are used for the reported transfer results.
  PhishTank asks for a descriptive User-Agent and an application key for
  repeated automated downloads; set PHISHTANK_UA in the environment to yours.
* The Tranco list is rebuilt daily. The list behind the snapshots in data/ is
  list ID 8PNVV (https://tranco-list.eu/list/8PNVV).
"""
import argparse
import os
import sys
import urllib.request
import zipfile

UA = os.environ.get(
    "PHISHTANK_UA",
    "qr-nfc-phishing-url-detection/1.0 (academic reproduction; contact: A.el-toukhy@outlook.com)",
)

PHIUSIIL_URL = "https://archive.ics.uci.edu/static/public/967/phiusiil+phishing+url+dataset.zip"
PHISHTANK_URL = "https://data.phishtank.com/data/online-valid.csv"
TRANCO_URL = "https://tranco-list.eu/top-1m.csv.zip"


def fetch(url, dest):
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=180) as r, open(dest, "wb") as f:
        f.write(r.read())
    print("saved %-34s %8.1f MB" % (dest, os.path.getsize(dest) / 1e6))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dest", default=".", help="directory to write the data files into")
    args = ap.parse_args()
    dest = os.path.abspath(args.dest)
    os.makedirs(dest, exist_ok=True)

    tmp_zip = os.path.join(dest, "_phiusiil.zip")
    fetch(PHIUSIIL_URL, tmp_zip)
    with zipfile.ZipFile(tmp_zip) as z:
        name = [n for n in z.namelist() if n.lower().endswith(".csv")][0]
        z.extract(name, dest)
        extracted = os.path.join(dest, name)
    target = os.path.join(dest, "PhiUSIIL_Phishing_URL_Dataset.csv")
    if os.path.abspath(extracted) != target:
        os.replace(extracted, target)
    os.remove(tmp_zip)

    fetch(PHISHTANK_URL, os.path.join(dest, "pt.csv"))

    tmp_tranco = os.path.join(dest, "_top-1m.csv.zip")
    fetch(TRANCO_URL, tmp_tranco)
    with zipfile.ZipFile(tmp_tranco) as z:
        z.extract("top-1m.csv", dest)
    os.remove(tmp_tranco)

    print("\nData ready. Next: python exp1.py")


if __name__ == "__main__":
    sys.exit(main())
