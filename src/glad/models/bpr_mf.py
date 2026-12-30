from torch import nn


class BPRMF(nn.Module):
    """ID-only matrix factorization. The two tables are the entire serving model."""

    def __init__(self, n_users, n_items, dimension):
        super().__init__()
        self.users = nn.Embedding(n_users, dimension)
        self.items = nn.Embedding(n_items, dimension)
        nn.init.xavier_uniform_(self.users.weight)
        nn.init.xavier_uniform_(self.items.weight)

    def forward(self, users, items):
        return (self.users(users) * self.items(items)).sum(-1)

    def full_sort_predict(self, users):
        return self.users(users) @ self.items.weight.T

    def embeddings(self):
        return self.users.weight, self.items.weight
