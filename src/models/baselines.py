"""W1 单任务 CTR 基线模型：LR 与 DeepFM（含 20% 算法灵魂 #2：FM 二阶交叉 O(FD) 化简）。"""

import torch
from torch import nn

from src.data.ali_ccp import FIELD_IDS
from src.models.layers import MultiFieldEmbedding


class LogisticRegressionCTR(nn.Module):
    """线性一阶基线（LR）：与 DeepFM 一阶线性项完全共享特征池化口径（weighted_mean_abs_sum）。"""

    def __init__(
        self,
        vocab_sizes: dict[str, int],
        field_ids: tuple[str, ...] = FIELD_IDS,
        init_bias: float = 0.0,
    ):
        super().__init__()
        self.field_ids = tuple(field_ids)
        self.first_order = MultiFieldEmbedding(vocab_sizes, embed_dim=1, field_ids=self.field_ids, init_std=1e-3)
        self.bias = nn.Parameter(torch.full((1,), float(init_bias)))

    def forward(self, fields: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]) -> torch.Tensor:
        # [B, F, 1] -> [B]
        linear_terms = self.first_order(fields).squeeze(-1)  # [B, F]
        logits = linear_terms.sum(dim=1) + self.bias
        return logits


class FMInteraction(nn.Module):
    """【20% 算法灵魂 · 手撕算子 ②】FM 二阶特征交叉层 O(F * D) 化简实现。

    数学定义：
        给定 F 个特征域池化后的隐向量矩阵 V，shape = [B, F, D]：
        原始双重求和（复杂度 O(F^2 * D)）：
            y_FM = sum_{i=1}^{F} sum_{j=i+1}^{F} <v_i, v_j>
        化简等价式（复杂度 O(F * D)）：
            y_FM = 0.5 * sum_{k=1}^{D} [ (sum_{i=1}^{F} v_{i,k})^2 - sum_{i=1}^{F} (v_{i,k}^2) ]

    输入:
        field_embeddings: FloatTensor, shape [B, F, D]
    输出:
        fm_logit:         FloatTensor, shape [B]
    """

    def forward(self, field_embeddings: torch.Tensor) -> torch.Tensor:
        # TODO(手撕算子 ②): 请在此补全 4~6 行 PyTorch 向量化实现，完成后运行 tests/test_baselines.py 验收！
        # 提示：
        #   1. sum_of_emb = field_embeddings.sum(dim=1)          -> [B, D]（先求和再平方）
        #   2. sum_of_sq  = (field_embeddings ** 2).sum(dim=1)   -> [B, D]（先平方再求和）
        #   3. fm_logit   = 0.5 * (sum_of_emb ** 2 - sum_of_sq).sum(dim=1) -> [B]
        sum_of_emb = field_embeddings.sum(dim=1)  # [B, D]
        sum_of_sq = (field_embeddings ** 2).sum(dim=1)  # [B, D]
        fm_logit = 0.5 * (sum_of_emb ** 2 - sum_of_sq).sum(dim=1)  # [B]
        return fm_logit


class DeepFMCTR(nn.Module):
    """DeepFM 单任务 CTR 基线：一阶线性 + 二阶 FM 显式交叉 + 高阶 MLP 隐式交叉（共享底层 Embedding）。"""

    def __init__(
        self,
        vocab_sizes: dict[str, int],
        embed_dim: int = 16,
        mlp_dims: tuple[int, ...] = (256, 128, 64),
        dropout: float = 0.1,
        field_ids: tuple[str, ...] = FIELD_IDS,
        init_bias: float = 0.0,
    ):
        super().__init__()
        self.field_ids = tuple(field_ids)
        self.embed_dim = embed_dim
        self.first_order = MultiFieldEmbedding(vocab_sizes, embed_dim=1, field_ids=self.field_ids, init_std=1e-3)
        self.embedding = MultiFieldEmbedding(vocab_sizes, embed_dim=embed_dim, field_ids=self.field_ids, init_std=1e-2)
        self.fm = FMInteraction()
        self.bias = nn.Parameter(torch.full((1,), float(init_bias)))

        layers: list[nn.Module] = []
        in_dim = len(self.field_ids) * embed_dim
        for hidden_dim in mlp_dims:
            layers.append(nn.Linear(in_dim, hidden_dim))
            layers.append(nn.LayerNorm(hidden_dim))
            layers.append(nn.ReLU())
            if dropout > 0.0:
                layers.append(nn.Dropout(dropout))
            in_dim = hidden_dim
        layers.append(nn.Linear(in_dim, 1))
        self.mlp = nn.Sequential(*layers)

    def forward(self, fields: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]) -> torch.Tensor:
        linear_logit = self.first_order(fields).squeeze(-1).sum(dim=1)  # [B]
        field_emb = self.embedding(fields)                              # [B, F, D]
        fm_logit = self.fm(field_emb)                                   # [B]
        deep_logit = self.mlp(field_emb.flatten(start_dim=1)).squeeze(-1)  # [B]
        return self.bias + linear_logit + fm_logit + deep_logit
