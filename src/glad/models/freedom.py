import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from scipy import sparse

MMREC = Path(__file__).resolve().parents[3] / "external/MMRec"
REVISION = "c68ee7c9b0de1ca7c5150258322edb4994be29d9"
sys.path.insert(0, str(MMREC / "src"))
from models.freedom import FREEDOM


class Teacher(FREEDOM):
    def __init__(self, config, dataset, root):
        data = config["dataset"]
        self.graphs = {}
        # Isolate MMRec's parameter-only cache so every run captures both graphs.
        with TemporaryDirectory() as cache:
            options = {
                **config["model"],
                "lambda_coeff": 0.9, "cf_model": "LightGCN", "degree_ratio": None,
                "device": torch.device(config["experiment"]["device"]),
                "USER_ID_FIELD": "user_id", "ITEM_ID_FIELD": "item_id", "NEG_PREFIX": "neg_",
                "train_batch_size": config["training"]["batch_size"],
                "data_path": cache, "dataset": "", "is_multimodal_model": True, "end2end": False,
                "vision_feature_file": str(root / data["visual_features"]),
                "text_feature_file": str(root / data["textual_features"]),
            }
            super().__init__(options, dataset)
        self.mm_adj = self.mm_adj.coalesce()
        self.graphs["multimodal"] = self.mm_adj
        self.to(self.device)

    def get_norm_adj_mat(self):
        # Equivalent to MMRec's D^-1/2 A D^-1/2 without scipy.dok_matrix._update.
        matrix = self.interaction_matrix
        adj = sparse.bmat([[None, matrix], [matrix.T, None]], format="coo")
        degree = np.bincount(adj.row, minlength=self.n_nodes)
        scale = (degree + 1e-7) ** -0.5
        weights = scale[adj.row] * scale[adj.col]
        indices = np.stack((adj.row, adj.col))
        return torch.sparse_coo_tensor(indices, weights, adj.shape, dtype=torch.float32).coalesce()

    def get_knn_adj_mat(self, features):
        if features.shape[0] != self.n_items or not torch.isfinite(features).all():
            raise ValueError("Invalid feature matrix")
        if (features.norm(dim=1) == 0).any():
            raise ValueError("Zero feature vector in KNN input")
        indices, graph = super().get_knn_adj_mat(features)
        name = "visual" if features.data_ptr() == self.image_embedding.weight.data_ptr() else "textual"
        self.graphs[name] = graph.coalesce()
        return indices, self.graphs[name]

    def pre_epoch_processing(self):
        super().pre_epoch_processing()
        self.masked_adj = self.masked_adj.coalesce()


@torch.no_grad()
def export_teacher(model, directory):
    model.eval().requires_grad_(False)
    embeddings = directory / "embeddings"
    graphs = directory / "graphs"
    embeddings.mkdir(exist_ok=True)
    graphs.mkdir(exist_ok=True)
    users, items = model(model.norm_adj)
    for name, tensor in (("user", users), ("item", items)):
        if not torch.isfinite(tensor).all():
            raise ValueError(f"Nonfinite {name} embeddings")
        np.save(embeddings / f"{name}_embeddings.npy", tensor.cpu().numpy())

    saved_users, saved_items = [
        torch.from_numpy(np.load(embeddings / f"{name}_embeddings.npy")).to(model.device)
        for name in ("user", "item")
    ]
    sample = torch.arange(min(len(users), 128), device=model.device)
    torch.testing.assert_close(saved_users[sample] @ saved_items.T, model.full_sort_predict((sample,)))

    for name, adj in model.graphs.items():
        indices = adj.indices().cpu().numpy()
        matrix = sparse.csr_matrix((adj.values().cpu().numpy(), tuple(indices)), shape=adj.shape)
        sparse.save_npz(graphs / f"{name}_graph.npz", matrix)
    visual, textual, combined = [
        sparse.load_npz(graphs / f"{name}_graph.npz")
        for name in ("visual", "textual", "multimodal")
    ]
    weight = model.mm_image_weight
    delta = combined - (weight * visual + (1 - weight) * textual)
    if abs(delta).max() > 1e-6:
        raise ValueError("Exported graphs differ from FREEDOM adjacency")
    return users, items
