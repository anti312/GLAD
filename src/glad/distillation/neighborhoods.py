import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from glad.evaluation.geometry import top_neighbors


ROOT = Path(__file__).resolve().parents[3]


def checksum(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def teacher_path(config):
    teacher = config["teacher"]
    return ROOT / teacher["artifacts_dir"] / teacher["run_id"]


def load_teacher(config, shape):
    folder = teacher_path(config)
    meta = json.loads((folder / "metadata.json").read_text())
    if meta["smoke"] or meta["run_id"] != folder.name:
        raise ValueError("Expected a complete teacher run")
    dataset = config["dataset"]
    for name in ("users.csv", "items.csv", dataset["train"], dataset["validation"]):
        expected = meta["inputs_sha256"][name]
        if checksum(ROOT / dataset["path"] / name) != expected:
            raise ValueError(f"Different teacher input: {name}")
        if name in ("users.csv", "items.csv") and checksum(folder / "mappings" / name) != expected:
            raise ValueError(f"Invalid teacher mapping: {name}")
    tables = []
    for name, count in zip(("user", "item"), shape):
        matrix = np.load(folder / "embeddings" / f"{name}_embeddings.npy")
        if matrix.shape != (count, config["teacher"]["embedding_size"]):
            raise ValueError(f"Incompatible {name} dimensions")
        if not np.isfinite(matrix).all() or (np.linalg.norm(matrix, axis=1) == 0).any():
            raise ValueError(f"Invalid {name} teacher vectors")
        tables.append(torch.as_tensor(matrix, device=config["experiment"]["device"]))
    return tuple(tables)


def neighborhood_size(settings, kind):
    return settings.get(kind, {}).get("k", settings["k"])


def build_neighborhood(items, k, users=None):
    indices, similarities = top_neighbors(items, k, users=users)
    return dict(neighbors=indices.cpu().numpy(), similarities=similarities.cpu().numpy())


def prepare_neighborhood(config, teacher, kind):
    folder = teacher_path(config)
    users, items = teacher
    k = neighborhood_size(config["distillation"], kind)
    geometry = {"ii": "item_item", "ui": "user_item"}[kind]
    dest = ROOT / "artifacts/neighborhoods" / folder.name / f"k{k}" / geometry
    files = ["embeddings/item_embeddings.npy", "mappings/items.csv"]
    if kind == "ui":
        files.extend(["embeddings/user_embeddings.npy", "mappings/users.csv"])
    inputs = {name: checksum(folder / name) for name in files}
    manifest = dest / "metadata.json"
    meta = json.loads(manifest.read_text()) if manifest.exists() else {}
    names = ("neighbors", "similarities")
    valid = meta.get("inputs") == inputs and meta.get("k") == k and meta.get("geometry") == kind
    if valid:
        for name in names:
            path = dest / f"{name}.npy"
            if not path.is_file() or checksum(path) != meta["outputs"].get(name):
                valid = False
                break
    if not valid:
        arrays = build_neighborhood(items, k, users if kind == "ui" else None)
        dest.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=dest) as tmp:
            outputs = {}
            for name, array in arrays.items():
                path = Path(tmp) / f"{name}.npy"
                np.save(path, array)
                outputs[name] = checksum(path)
                path.replace(dest / path.name)
            meta = dict(inputs=inputs, outputs=outputs, k=k, geometry=kind, edges=arrays["neighbors"].size)
            temp = Path(tmp) / manifest.name
            temp.write_text(json.dumps(meta, indent=2))
            temp.replace(manifest)
    print(f"Neighborhoods {dest} | {meta['edges']} edges", flush=True)
    return {name: torch.tensor(np.load(dest / f"{name}.npy"), device=items.device)
            for name in names}
