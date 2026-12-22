# GLAD

**Geometry-preserving Local Attentive Distillation** investigates whether a small recommender can preserve the neighborhoods learned by a multimodal teacher. The target student is a 16-dimensional BPR matrix factorization model that scores users and movies with a dot product using only their IDs.

**Project status** · MovieLens-1M preprocessing, FREEDOM training, evaluation and teacher export are implemented. Student training and distillation are planned.

## Research approach

FREEDOM combines user–movie interactions with poster and plot embeddings. The training pipeline exports the teacher's final 64-dimensional representations and its separate visual and textual graphs.

GLAD will use these exports for two training objectives:

- **Embedding alignment** projects student representations into the teacher space and compares normalized vectors, using separate projections for users and movies.
- **Local alignment** compares cosine similarities within each movie's nearest neighbors. Attention favors high teacher similarity, higher neighbor rank and edges shared by both modality graphs.

The intended student objective is

$$
\mathcal{L} = \mathcal{L}_{\mathrm{BPR}} + \lambda_{\mathrm{emb}}\mathcal{L}_{\mathrm{emb}} + \lambda_{\mathrm{local}}\mathcal{L}_{\mathrm{local}}.
$$

## Set up the environment

Run the commands from the repository root with Git and [uv](https://docs.astral.sh/uv/) installed. The default configuration uses Python 3.12 and PyTorch 2.9.1 with CUDA 12.6 on Windows or Linux x86-64. Use a compatible NVIDIA GPU and driver.

```powershell
uv sync --locked
git clone https://github.com/enoche/MMRec.git external/MMRec
git -C external/MMRec checkout --detach c68ee7c9b0de1ca7c5150258322edb4994be29d9
uv run python -m unittest discover -s tests
```

The training script checks the [MMRec revision](https://github.com/enoche/MMRec/tree/c68ee7c9b0de1ca7c5150258322edb4994be29d9) at startup. In VS Code on Windows, select `.venv\Scripts\python.exe` as the interpreter.

## Prepare MovieLens-1M

If you already have the processed splits, mappings and features in `data/processed/ml1m/`, skip to [Train FREEDOM](#train-freedom).

Download the following MovieLens archives from [Zenodo record 15403972](https://zenodo.org/records/15403972). Extract the first two directly into `data/raw/ml1m/` and keep the JSON archive there for ID alignment.

| Archive | Required contents |
| --- | --- |
| `ml1m_interaction_data.zip` | `interaction_data/ratings.dat` |
| `ml1m_mmrec_npy.zip` | `mmrec_npy/` with ViT CLS, ViT AVG, ResNet152, VGG, MiniLM and MPNet matrices |
| `ml1m_mm_json.zip` | Feature vectors keyed by original MovieID |

The preprocessor expects `data/raw/ml1m/mmrec_row_to_movie_id.csv`. The NumPy row order differs from MovieLens IDs. For example, row 0 represents MovieID 745.

<details>
<summary>Rebuild the mapping from the Zenodo archives</summary>

Start an interactive session with `uv run python` and paste the following code. It matches float32 vectors exactly and checks that every row identifies a unique movie across all six encoders.

```python
import csv
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

root = Path("data/raw/ml1m")
encoders = ["all-MiniLM-L6-v2", "all-mpnet-base-v2", "vit_cls", "vit_avg", "resnet152", "vgg"]
with ZipFile(root / "ml1m_mm_json.zip") as archive:
    for index, name in enumerate(encoders):
        features = np.load(root / "mmrec_npy" / f"{name}.npy")
        vectors = json.loads(archive.read(f"json/{name}.json"))
        if index == 0:
            lookup = {np.asarray(v, dtype=np.float32).tobytes(): key for key, v in vectors.items()}
            ids = [lookup[row.tobytes()] for row in features]
            assert len(ids) == len(set(ids)) == 2980
        expected = np.asarray([vectors[key] for key in ids], dtype=np.float32)
        np.testing.assert_array_equal(features, expected)

with (root / "mmrec_row_to_movie_id.csv").open("w", newline="") as stream:
    writer = csv.writer(stream)
    writer.writerow(["row", "movie_id"])
    writer.writerows(enumerate(ids))
```

Exit Python with `exit()` before running the next command.

</details>

```powershell
uv run python scripts/prepare_ml1m.py
```

Every rating counts as an implicit interaction. The script applies global chronological cutoffs at 80% and 90% of the aligned interactions, keeping equal timestamps together. Validation and test retain only users and movies present in training. This warm-start filter changes the final proportions.

| Split | Interactions | Users | Movies |
| --- | ---: | ---: | ---: |
| Train | 754,162 | 5,399 | 2,977 |
| Validation | 22,597 | 516 | 2,668 |
| Test | 75,647 | 1,004 | 2,900 |

The script writes the splits, shared ID mappings, aligned feature matrices and `stats.json` to `data/processed/ml1m/`.

## Train FREEDOM

Edit [configs/config.yaml](configs/config.yaml) to choose features, hyperparameters and output directories. The defaults use ViT CLS and MPNet, seed 42, Adam with a learning rate of 0.001 and batches of 2,048 interactions.

Run a two-epoch smoke test that skips test evaluation:

```powershell
uv run python scripts/train_teacher.py --smoke
```

Start a full run:

```powershell
uv run python scripts/train_teacher.py --config configs/config.yaml
```

Training runs for up to 200 epochs and stops after 20 epochs without improvement in validation NDCG@20. Negative sampling and the user–item graph use training interactions only. Full-catalog ranking masks training history for validation and both training and validation history for test. The selected checkpoint is evaluated once on test.

To resume an interrupted run, replace `RUN_ID` with the ID printed at startup. Use the same configuration, input files and smoke setting.

```powershell
uv run python scripts/train_teacher.py --resume RUN_ID
```

## Inspect a run

Metrics, logs and learning curves are in `experiments/freedom/<run_id>/`. For distillation, select a completed run with `smoke: false` in `artifacts/freedom/<run_id>/metadata.json`.

| Path relative to the artifact directory | Contents |
| --- | --- |
| `checkpoints/` | Best validation checkpoint and latest training state |
| `embeddings/` | Final float32 user and item matrices in inference order |
| `graphs/` | Visual, textual and combined graphs in SciPy CSR format |
| `mappings/` | User and movie IDs corresponding to embedding rows |
| `config.yaml`, `metadata.json` | Effective configuration, input checksums, versions and selected epoch |

Load graphs with `scipy.sparse.load_npz`. Each row identifies a source movie and each column a neighbor. The directed graphs retain FREEDOM's self-loops. Exclude the source movie when constructing GLAD neighborhoods.
