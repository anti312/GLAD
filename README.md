<p align="center">
  <img src="docs/glad_logo.png" alt="GLAD logo" width="220">
</p>

<h1 align="center">GLAD</h1>

<p align="center">
  <strong>Geometry-preserving Local Alignment Distillation</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.12-3776AB?logo=python&amp;logoColor=white" alt="Python 3.12">
  <img src="https://img.shields.io/badge/PyTorch-2.9.1-EE4C2C?logo=pytorch&amp;logoColor=white" alt="PyTorch 2.9.1">
  <img src="https://img.shields.io/badge/Dataset-MovieLens--1M-087F72" alt="Dataset MovieLens-1M">
</p>

Can a 16-dimensional recommender preserve the local neighborhoods learned by a
64-dimensional multimodal teacher? GLAD studies this question on MovieLens-1M
by training BPR-MF students to match how FREEDOM relates movies to one another
and to users.

## At a glance

| | FREEDOM teacher | BPR-MF students |
| --- | --- | --- |
| Training inputs | Interactions, posters and plots | Interactions and optional teacher supervision |
| Dimensions per user or movie | 64 | 16 |
| Inference | Dot product of cached embeddings | Dot product of ID embeddings |
| Embedding memory | 2.04 MiB | 0.51 MiB |

The students use **75% less memory** for the two float32 embedding tables
covering 5,399 users and 2,977 movies. Projections and neighborhood caches
are only needed during training.

## Research approach

<p align="center">
  <img src="docs/glad_architecture.svg" width="720" alt="GLAD-Hybrid combines BPR with embedding alignment and two local geometry losses to train a 16D student for ID-only recommendations.">
</p>

FREEDOM combines user–movie interactions with poster and plot embeddings. The training pipeline exports the teacher's final 64-dimensional representations for users and movies.

GLAD uses these exports for two training objectives.

- **Embedding alignment** projects student representations into the teacher space and compares normalized vectors, using separate projections for users and movies.
- **Local alignment** matches teacher cosine similarities for item–item (II) and user–item (UI) pairs. The local loss averages squared cosine errors uniformly over the K neighbors of each anchor.

The student objective is

$$
\mathcal{L} = \mathcal{L}_{\mathrm{BPR}} + \lambda_{\mathrm{emb}}\mathcal{L}_{\mathrm{emb}} + \lambda_{\mathrm{II}}\mathcal{L}_{\mathrm{II}} + \lambda_{\mathrm{UI}}\mathcal{L}_{\mathrm{UI}}.
$$

### SVD reference

**SVD-16** approximates FREEDOM's user–movie dot-product scores at the same
dimension as the students. The [implementation](src/glad/baselines/svd.py)
uses QR decompositions of both embedding tables and runs SVD on a 64 × 64
matrix. This avoids building the full 5,399 × 2,977 score matrix. SVD-16
serves only as an external reference.

### Ablation matrix

Each row uses the same split, embedding dimension and ranking protocol.
Comparing the last three rows with EmbKD isolates the effect of adding
each neighborhood loss separately or both together.

| Student | CLI variant | BPR | EmbKD | Item–item | User–item |
| --- | --- | :---: | :---: | :---: | :---: |
| BPR-MF | `bpr_mf` | ✓ | — | — | — |
| BPR-MF + EmbKD | `emb_kd` | ✓ | ✓ | — | — |
| GLAD-II | `glad_ii` | ✓ | ✓ | ✓ | — |
| GLAD-UI | `glad_ui` | ✓ | ✓ | — | ✓ |
| GLAD-Hybrid | `glad_hybrid` | ✓ | ✓ | ✓ | ✓ |

## MovieLens-1M results

Among the five students, **GLAD-UI** had the highest mean Recall at both
cutoffs and **GLAD-Hybrid** had the highest mean NDCG. Both external
references scored higher than all students on all four metrics.

| Model | Recall@10 ↑ | Recall@20 ↑ | NDCG@10 ↑ | NDCG@20 ↑ |
| --- | ---: | ---: | ---: | ---: |
| BPR-MF | 0.05267 ± 0.00172 | 0.08814 ± 0.00156 | 0.28144 ± 0.00276 | 0.26211 ± 0.00215 |
| BPR-MF + EmbKD | 0.05294 ± 0.00191 | 0.08846 ± 0.00194 | 0.28387 ± 0.00167 | 0.26400 ± 0.00145 |
| GLAD-II | 0.05296 ± 0.00110 | 0.08877 ± 0.00045 | 0.28576 ± 0.00089 | 0.26613 ± 0.00087 |
| GLAD-UI | **0.05434** ± 0.00135 | **0.08997** ± 0.00216 | 0.28589 ± 0.00287 | 0.26595 ± 0.00198 |
| GLAD-Hybrid | 0.05403 ± 0.00099 | 0.08925 ± 0.00058 | **0.28685** ± 0.00193 | **0.26668** ± 0.00130 |
| FREEDOM | 0.05621 | 0.09191 | 0.29261 | 0.27244 |
| SVD-16 | 0.05643 | 0.09194 | 0.29266 | 0.27253 |

Student scores are test means ± sample standard deviations across seeds
42, 43, 44, 45 and 46. **Bold** marks the highest student mean in each
column. FREEDOM and SVD-16 were each evaluated once.

<details>
<summary>Study configuration and per-seed results</summary>

Study `glad_geometry_ml1m-20261230T140654271614Z` used the
[default student configuration](configs/student.yaml) with 20 neighbors
for both geometries and a weight of 0.1 for each enabled distillation loss.
All 25 student runs used the same FREEDOM export and chronological split.
Validation NDCG@20 determined the checkpoint for each run before test evaluation.

The [per-seed results](docs/ml1m_results.csv) include ranking metrics,
selected epochs, embedding memory and latency for batches of 1 and 256 users.

</details>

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
| `mappings/` | User and movie IDs corresponding to embedding rows |
| `config.yaml`, `metadata.json` | Effective configuration, input checksums, versions and selected epoch |

## Train BPR-MF and run the ablation study

Set `teacher.run_id` in `configs/student.yaml` to a completed FREEDOM export.
Run any of the following commands from the repository root.

```powershell
uv run python scripts/prepare_neighborhoods.py
uv run python scripts/train_student.py --variant bpr_mf
uv run python scripts/train_student.py --variant glad_hybrid
uv run python scripts/run_ablation.py
```

Each command accepts `--config PATH`. Set `experiment.seeds` in
`configs/student.yaml` to a list of distinct seeds. The default
`[42, 43, 44, 45, 46]` trains all five variants per seed for 25 runs.
The split, teacher and cached neighborhoods stay fixed. The study selects
all checkpoints by validation NDCG@20 before opening the test split.
Each invocation starts a new study. Use `[42]` for a single-seed study.
`train_student.py` uses only the first seed and stops after validation and export.

See the [ablation matrix](#ablation-matrix) for the losses enabled by each variant.

The II cache excludes each source item. The UI cache searches the entire
catalog using each user's teacher embedding, including items whose numeric
ID matches the user ID. Both use cosine similarity and break ties by item ID.
Set the shared neighborhood size with `distillation.k`. The optional
`distillation.ii.k` and `distillation.ui.k` settings override it per geometry.
Set `lambda_ii` or `lambda_ui` to zero to disable the corresponding loss.

`src/glad/distillation/losses.py` contains the objectives. Epoch histories
record unweighted components and the weighted total. Only the two exported
embedding tables in `artifacts/students/<study_id>/seed_<seed>/<variant>/embeddings/`
are needed for inference.

Multi-seed studies write three files under `experiments/students/<study_id>/`.

- `all_results.csv` lists each student run. FREEDOM and SVD are evaluated
  once each and have a blank seed.
- `aggregated_results.csv` reports means and sample standard deviations across
  seeds for each model. Fixed references have a blank standard deviation.
- `aggregated_comparison.png` plots Recall@20 and NDCG@20 with error bars.

Each `seed_<seed>/` subdirectory contains the individual reports.
Single-seed studies omit this directory level for both reports and artifacts.
`selection.json` records the validation scores of the selected checkpoints.
The comparisons CSV gives signed changes for each geometry versus the other
models in raw units and as percentages of the reference. Memory
counts the two embedding tables. Latency measures full scoring and top-20
selection in milliseconds per batch, after 50 warmups and over 200 timed calls.
