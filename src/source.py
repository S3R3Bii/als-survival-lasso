"""Fetch the three public CReATe files, verifying each against the Dryad digest."""
import argparse
import hashlib
from pathlib import Path
from urllib.parse import quote

import requests

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / ".cache"
ARCHIVE = "https://zenodo.org/api/records/3859988/files"
FILES = {
    "codebook.xlsx": ("CReATe_NF_Validate_-_Codebook_(2019.11.16).xlsx",
                      "ab159c6281aa161fe33920f7a7343f4702e07a37ee8e5f16b93581758f4033f7"),
    "person.csv": ("CReATe_NF_Validate_Person_20191116.csv",
                   "c33151f4eb01ba07b71af383980b3c3bb9d50c79efa3cbbe1592aa1af6b7dc7b"),
    "visit.csv": ("CReATe_NF_Validate_Visit_20191116.csv",
                  "7121e54b08d20762affbf527195a0e7378f307363fd7d0f602137255c3f16aa8"),
}


def prepare(offline=False):
    CACHE.mkdir(exist_ok=True)
    for local, (archived, expected) in FILES.items():
        path = CACHE / local
        if path.exists():
            data = path.read_bytes()
        elif offline:
            raise FileNotFoundError(f"Missing cached file: {local}")
        else:
            response = requests.get(f"{ARCHIVE}/{quote(archived)}/content", timeout=45)
            response.raise_for_status()
            data = response.content
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(f"Checksum mismatch for {local}. Inspect the file before using it.")
        if not path.exists():
            path.write_bytes(data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true")
    prepare(parser.parse_args().offline)
    print("Verified three source files.")
