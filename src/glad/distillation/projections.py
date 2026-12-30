from torch import nn


class Projections(nn.Module):
    def __init__(self, student_dim, teacher_dim):
        super().__init__()
        self.users = nn.Linear(student_dim, teacher_dim, bias=False)
        self.items = nn.Linear(student_dim, teacher_dim, bias=False)
