"""Temporal Graph Network that scores each transaction for fraud.

For every batch of transactions the model
  1. reads the current state of the client, card, address, email and device involved,
  2. scores the transactions from those states and the transaction features,
  3. only then writes the transactions into the graph memory.
A transaction is therefore never scored with information from itself or from later ones.
"""
import torch
from torch import Tensor, nn
from torch_geometric.nn import TransformerConv
from torch_geometric.nn.models.tgn import LastNeighborLoader

from src.config import ModelConfig
from src.data.pipeline import Dataset
from src.graph.builder import EDGE_TYPES, ENTITY_TYPES, MISSING
from src.models.memory import NodeMemory


class NeighborAttention(nn.Module):
    """Updates a node's embedding by attending over its most recent interactions."""

    def __init__(self, in_dim: int, out_dim: int, message_dim: int, time_encoder: nn.Module):
        super().__init__()
        self.time_encoder = time_encoder
        self.conv = TransformerConv(
            in_dim, out_dim // 2, heads=2, dropout=0.1,
            edge_dim=message_dim + time_encoder.out_channels,
        )

    def forward(self, z: Tensor, last_update: Tensor, edge_index: Tensor,
                edge_time: Tensor, message: Tensor) -> Tensor:
        # Age of each interaction, seen from the node that is being updated.
        age = (last_update[edge_index[1]] - edge_time).to(z.dtype)
        edge_attr = torch.cat([message, self.time_encoder(age)], dim=-1)
        return self.conv(z, edge_index, edge_attr).relu()


class AttentionClassifier(nn.Module):
    """Lets the transaction attend over its client, card, address, email and device, then scores it."""

    def __init__(self, dense_dim: int, category_sizes: list[int], category_dim: int, dim: int,
                 dropout: float):
        super().__init__()
        self.categories = nn.ModuleList(nn.Embedding(n, category_dim) for n in category_sizes)
        feature_dim = dense_dim + category_dim * len(category_sizes)
        self.transaction = nn.Sequential(
            nn.Linear(feature_dim, 2 * dim), nn.LayerNorm(2 * dim), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(2 * dim, dim),
        )
        self.entity_type = nn.Parameter(torch.randn(len(ENTITY_TYPES), dim) * 0.02)
        self.entity_norm = nn.LayerNorm(dim)
        self.attention = nn.MultiheadAttention(dim, num_heads=4, batch_first=True)
        self.mlp = nn.Sequential(
            nn.Linear(2 * dim, dim), nn.LayerNorm(dim), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(dim, dim // 2), nn.LayerNorm(dim // 2), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(dim // 2, 1),
        )

    def forward(self, dense: Tensor, codes: Tensor, entities: Tensor, missing: Tensor) -> Tensor:
        categories = [embed(codes[:, i]) for i, embed in enumerate(self.categories)]
        tx = self.transaction(torch.cat([dense, *categories], dim=-1)).unsqueeze(1)
        tokens = torch.cat([tx, self.entity_norm(entities + self.entity_type)], dim=1)
        # The transaction token is never masked, so attention always has something to read.
        mask = torch.cat([missing.new_zeros(len(missing), 1), missing], dim=1)
        context, _ = self.attention(tx, tokens, tokens, key_padding_mask=mask, need_weights=False)
        return self.mlp(torch.cat([tx, context], dim=-1).squeeze(1)).squeeze(-1)


class FraudTGN(nn.Module):
    """TGN memory, neighbor attention and classifier, bound to one dataset's graph."""

    def __init__(self, data: Dataset, cfg: ModelConfig, device: str | torch.device = "cpu"):
        super().__init__()
        graph = data.graph
        self.device = torch.device(device)
        features = data.features
        self.dense = torch.from_numpy(features.dense).to(self.device)
        self.codes = self._long(features.codes)
        self.message_features = torch.from_numpy(features.message).to(self.device)
        self.times = torch.as_tensor(
            data.df["TransactionDT"].to_numpy(copy=True), dtype=torch.long, device=self.device
        )
        self.entities = self._long(graph.entities)
        self.src, self.dst = self._long(graph.src), self._long(graph.dst)
        self.edge_type, self.edge_tx = self._long(graph.edge_type), self._long(graph.edge_tx)
        self.edge_ptr = graph.edge_ptr

        message_dim = features.message.shape[1] + len(EDGE_TYPES)
        self.memory = NodeMemory(
            graph.num_nodes, message_dim, cfg.memory_dim, cfg.time_dim,
            self.src, self.dst, self._edge_times, self._messages,
        )
        self.embedding = NeighborAttention(
            cfg.memory_dim, cfg.embedding_dim, message_dim, self.memory.time_enc
        )
        self.classifier = AttentionClassifier(
            features.dense.shape[1], features.category_sizes, cfg.category_dim,
            cfg.embedding_dim, cfg.dropout,
        )
        self.neighbors = LastNeighborLoader(graph.num_nodes, cfg.num_neighbors, device=self.device)
        self.to(self.device)

    def _long(self, array) -> Tensor:
        return torch.as_tensor(array, dtype=torch.long, device=self.device)

    def _edge_times(self, edges: Tensor) -> Tensor:
        return self.times[self.edge_tx[edges]]

    def _messages(self, edges: Tensor) -> Tensor:
        relation = nn.functional.one_hot(self.edge_type[edges], len(EDGE_TYPES))
        return torch.cat([self.message_features[self.edge_tx[edges]], relation], dim=-1).float()

    def reset(self) -> None:
        """Forget all interactions, ready to replay the graph from the start."""
        self.memory.reset()
        self.neighbors.reset_state()

    def score(self, start: int, end: int) -> Tensor:
        """Fraud logits for transactions ``start:end``, from what was observed before them."""
        entities = self.entities[start:end]
        missing = entities == MISSING
        nodes = entities[~missing].unique()

        node_ids, edge_index, edges = self.neighbors(nodes)
        z, last_update = self.memory(node_ids)
        z = self.embedding(
            z, last_update, edge_index, self._edge_times(edges), self._messages(edges)
        )
        # An entity with no history gets a zero embedding, in training and evaluation alike.
        seen = self.neighbors.e_id[node_ids, 0] >= 0
        z = z * seen.unsqueeze(-1)

        entity_z = z.new_zeros(*entities.shape, z.size(-1))
        entity_z[~missing] = z[torch.searchsorted(node_ids, entities[~missing])]
        return self.classifier(self.dense[start:end].float(), self.codes[start:end], entity_z, missing)

    def observe(self, start: int, end: int) -> None:
        """Write transactions ``start:end`` into the memory and the neighbor lists."""
        first, last = int(self.edge_ptr[start]), int(self.edge_ptr[end])
        if first == last:
            return
        self.memory.observe(torch.arange(first, last, device=self.device))
        self.neighbors.insert(self.src[first:last], self.dst[first:last])

    def trained_weights(self) -> dict[str, Tensor]:
        """Weights only. The memory contents are rebuilt by replaying the graph."""
        buffers = {name for name, _ in self.named_buffers()}
        return {k: v.detach().cpu().clone() for k, v in self.state_dict().items()
                if k not in buffers}

    def load_trained_weights(self, weights: dict[str, Tensor]) -> None:
        buffers = {name for name, _ in self.named_buffers()}
        result = self.load_state_dict(weights, strict=False)
        if set(result.missing_keys) - buffers or result.unexpected_keys:
            raise ValueError(f"The checkpoint does not match this model: {result}")
