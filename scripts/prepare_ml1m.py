"""Build a shared, chronological warm-start split for FREEDOM and BPR-MF."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np


DATA = Path(__file__).resolve().parents[1] / "data"
RAW = DATA / "raw/ml1m"
OUTPUT = DATA / "processed/ml1m"


def split_ratings(ratings, movie_ids):
    # Each rating is an observed interaction, regardless of its value.
    events = ratings[np.isin(ratings[:, 1], movie_ids)]
    events = events[np.argsort(events[:, 3], kind="stable")]
    if len(np.unique(events[:, :2], axis=0)) != len(events):
        raise ValueError("Repeated user/movie pairs require an explicit deduplication policy")

    # Move the entire group at each boundary into the later period.
    times = events[:, 3]
    cutoffs = times[[len(times) * 8 // 10, len(times) * 9 // 10]]
    train, val, test = np.split(events, np.searchsorted(times, cutoffs))
    users = np.unique(train[:, 0])
    rows = np.flatnonzero(np.isin(movie_ids, train[:, 1]))
    items = movie_ids[rows]
    splits = {"train": train}
    stats = {"outside_catalog": len(ratings) - len(events)}
    for name, period in (("val", val), ("test", test)):
        known = np.isin(period[:, 0], users) & np.isin(period[:, 1], items)
        splits[name] = period[known]
        stats[f"{name}_cold_start_excluded"] = int((~known).sum())

    item_order = np.argsort(items)
    for name, part in splits.items():
        if not len(part):
            raise ValueError(f"Empty {name} split")
        stats[name] = {
            "interactions": len(part),
            "users": len(np.unique(part[:, 0])),
            "items": len(np.unique(part[:, 1])),
            "first_timestamp": int(part[0, 3]),
            "last_timestamp": int(part[-1, 3]),
        }
        part[:, 0] = np.searchsorted(users, part[:, 0])
        part[:, 1] = item_order[np.searchsorted(items[item_order], part[:, 1])]
    return splits, users, rows, stats


def main():
    mapping = np.loadtxt(RAW / "mmrec_row_to_movie_id.csv", int, delimiter=",", skiprows=1)
    movie_ids = mapping[:, 1]
    if not np.array_equal(mapping[:, 0], np.arange(len(mapping))) or len(
        np.unique(movie_ids)
    ) != len(mapping):
        raise ValueError("Expected one unique movie per consecutive MMRec row")

    with (RAW / "interaction_data/ratings.dat").open("rb") as source:
        ratings = np.loadtxt((line.replace(b"::", b" ") for line in source), np.int64)
    splits, users, rows, stats = split_ratings(ratings, movie_ids)

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=OUTPUT.parent) as temp:
        stage = Path(temp)
        for name, part in splits.items():
            np.savetxt(stage / f"{name}.tsv", part, fmt="%d", delimiter="\t",
                       header="user_id\titem_id\trating\ttimestamp", comments="")
        np.savetxt(stage / "users.csv", np.column_stack((np.arange(len(users)), users)),
                   fmt="%d", delimiter=",", header="user_id,original_user_id", comments="")
        np.savetxt(stage / "items.csv", np.column_stack((np.arange(len(rows)), movie_ids[rows], rows)),
                   fmt="%d", delimiter=",", header="item_id,movie_id,mmrec_row", comments="")
        for encoder in ("vit_cls", "vit_avg", "resnet152", "vgg", "all-MiniLM-L6-v2", "all-mpnet-base-v2"):
            features = np.load(RAW / "mmrec_npy" / f"{encoder}.npy", mmap_mode="r")
            if features.ndim != 2 or len(features) != len(mapping):
                raise ValueError(f"Unexpected feature shape for {encoder}")
            np.save(stage / f"{encoder}.npy", features[rows])
        report = json.dumps(stats, indent=2)
        (stage / "stats.json").write_text(report + "\n", encoding="utf-8")
        OUTPUT.mkdir(exist_ok=True)
        for path in stage.iterdir():
            path.replace(OUTPUT / path.name)
    print(report)


if __name__ == "__main__":
    main()
