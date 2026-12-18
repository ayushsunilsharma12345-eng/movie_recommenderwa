"""Download a MovieLens dataset from GroupLens into data/ (in the CSV layout the pipeline reads).

    python scripts/download_movielens.py                       # ml-latest-small (CSV, ~100k ratings, rolling release)
    python scripts/download_movielens.py --dataset ml-100k     # fixed benchmark release (recommended for reported numbers)

GroupLens notes that the "latest" datasets change over time and are not appropriate for reporting research results;
use ml-100k (a stable benchmark) when you quote metrics.

MovieLens is provided by GroupLens Research for non-commercial research and education. Do not redistribute the data,
and cite: F. Maxwell Harper and Joseph A. Konstan. 2015. The MovieLens Datasets: History and Context.
ACM TiiS 5, 4: 19:1-19:19. https://doi.org/10.1145/2827872
"""
from __future__ import annotations

import argparse
import csv
import io
import sys
import urllib.request
import zipfile
from pathlib import Path

BASE = "https://files.grouplens.org/datasets/movielens"
DEST = Path(__file__).resolve().parent.parent / "data"
ML100K_GENRES = ["unknown", "Action", "Adventure", "Animation", "Children's", "Comedy", "Crime", "Documentary", "Drama", "Fantasy",
                 "Film-Noir", "Horror", "Musical", "Mystery", "Romance", "Sci-Fi", "Thriller", "War", "Western"]


def fetch_and_extract(name: str) -> Path:
    print(f"Downloading {BASE}/{name}.zip ...")
    with urllib.request.urlopen(f"{BASE}/{name}.zip", timeout=60) as resp:
        payload = resp.read()
    DEST.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(payload)) as zf:
        zf.extractall(DEST)
    return DEST / name


def convert_ml100k(folder: Path) -> None:
    """ml-100k ships tab/pipe-separated files; write ratings.csv / movies.csv so the loader is identical for every dataset."""
    with open(folder / "u.data", encoding="latin-1") as src, open(folder / "ratings.csv", "w", newline="") as out:
        w = csv.writer(out)
        w.writerow(["userId", "movieId", "rating", "timestamp"])
        for line in src:
            user, movie, rating, ts = line.strip().split("\t")
            w.writerow([user, movie, rating, ts])
    with open(folder / "u.item", encoding="latin-1") as src, open(folder / "movies.csv", "w", newline="") as out:
        w = csv.writer(out)
        w.writerow(["movieId", "title", "genres"])
        for line in src:
            parts = line.rstrip("\n").split("|")
            flags = parts[5:24]
            genres = "|".join(g for g, f in zip(ML100K_GENRES, flags) if f == "1") or "(no genres listed)"
            w.writerow([parts[0], parts[1], genres])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", choices=["ml-latest-small", "ml-100k"], default="ml-latest-small")
    args = ap.parse_args()

    target = DEST / args.dataset
    if (target / "ratings.csv").exists():
        print(f"Already present: {target}")
        return 0
    folder = fetch_and_extract(args.dataset)
    if args.dataset == "ml-100k":
        convert_ml100k(folder)
    if not (folder / "ratings.csv").exists():
        print("Unexpected archive layout; check the data/ folder.", file=sys.stderr)
        return 1
    print(f"Ready: {folder}. Please keep GroupLens' usage terms (non-commercial, no redistribution).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
