"""Download additional real MoleculeNet wet-lab datasets (Lipophilicity + ESOL) for 3-dataset generalization."""

from __future__ import annotations

from pathlib import Path
import urllib.request

DATASETS = {
    "Lipophilicity.csv": "https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/Lipophilicity.csv",
    "delaney-processed.csv": "https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/delaney-processed.csv",
}


def main() -> None:
    mol_dir = Path(__file__).resolve().parents[1] / "data" / "moleculenet"
    mol_dir.mkdir(parents=True, exist_ok=True)
    for fname, url in DATASETS.items():
        dest = mol_dir / fname
        if dest.exists() and dest.stat().st_size > 0:
            print(f"  [cached] {fname} ({dest.stat().st_size:,} bytes)")
            continue
        req = urllib.request.Request(url, headers={"User-Agent": "ProofSci4D-Research/1.0"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = resp.read()
        dest.write_bytes(data)
        print(f"  [downloaded] {fname} ({len(data):,} bytes)")


if __name__ == "__main__":
    main()
