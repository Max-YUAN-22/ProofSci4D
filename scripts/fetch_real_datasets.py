"""Download real public scientific datasets for ProofSci4D evaluation.

1. 10 real protein binder target structures (.cif) from RCSB PDB:
   5O45 (PD-L1), 3DI3 (IL-7Ra), 1WWW (TrkA), 4ZXB (InsulinR), 6M0J (SARS-CoV-2 RBD),
   1TUP (p53), 2VSM (Nipah G), 3K2M (Hemagglutinin), 4G0N (VEGF), 5C7X (PCSK9).
2. Real MoleculeNet BACE dataset (1,513 real BACE-1 inhibitors with experimental pIC50).
"""

from __future__ import annotations

from pathlib import Path
import urllib.request

PDB_IDS = ["5O45", "3DI3", "1WWW", "4ZXB", "6M0J", "1TUP", "2VSM", "3K2M", "4G0N", "5C7X"]
BACE_URL = "https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/bace.csv"


def download_file(url: str, dest: Path) -> None:
    if dest.exists() and dest.stat().st_size > 0:
        print(f"  [cached] {dest.name} ({dest.stat().st_size:,} bytes)")
        return
    req = urllib.request.Request(url, headers={"User-Agent": "ProofSci4D-Research/1.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = resp.read()
    dest.write_bytes(data)
    print(f"  [downloaded] {dest.name} ({len(data):,} bytes)")


def main() -> None:
    root = Path(__file__).resolve().parents[1] / "data"
    pdb_dir = root / "rcsb_pdb"
    mol_dir = root / "moleculenet"
    pdb_dir.mkdir(parents=True, exist_ok=True)
    mol_dir.mkdir(parents=True, exist_ok=True)

    print("Downloading 10 real RCSB PDB mmCIF structures...")
    for pid in PDB_IDS:
        url = f"https://files.rcsb.org/download/{pid}.cif"
        download_file(url, pdb_dir / f"{pid}.cif")

    print("\nDownloading real MoleculeNet BACE dataset (experimental pIC50)...")
    download_file(BACE_URL, mol_dir / "bace.csv")
    print("\nDone! Real public datasets ready under:", root)


if __name__ == "__main__":
    main()
