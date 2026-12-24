"""TGN node memory that needs only two small numbers per node for its pending messages.

PyTorch Geometric's TGNMemory keeps several small tensors for every node, which takes many
gigabytes on a graph with hundreds of thousands of transactions. The memory is only ever
updated with a node's latest interaction, so it is enough to remember which edge that was
and to rebuild the message from it.
"""
from collections.abc import Callable

import torch
from torch import Tensor, nn
from torch_geometric.nn.models.tgn import TimeEncoder


class NodeMemory(nn.Module):
    """One state vector per node, updated by a GRU.

    An interaction is kept as pending until its node is involved again. ``forward`` applies
    the pending interaction on the fly, so the GRU receives gradients during training.
    """

    def __init__(self, num_nodes: int, message_dim: int, memory_dim: int, time_dim: int,
                 src: Tensor, dst: Tensor, times: Callable[[Tensor], Tensor],
                 messages: Callable[[Tensor], Tensor]):
        super().__init__()
        self.src, self.dst = src, dst                    # node ids for every edge
        self.times, self.messages = times, messages      # look these up for some edges
        self.time_enc = TimeEncoder(time_dim)
        # Frequencies from one second up to decades, because raw time gaps span that range.
        with torch.no_grad():
            self.time_enc.lin.weight.copy_(10.0 ** -torch.linspace(0, 9, time_dim).view(-1, 1))
            self.time_enc.lin.bias.zero_()
        self.gru = nn.GRUCell(2 * memory_dim + message_dim + time_dim, memory_dim)
        self.register_buffer("state", torch.zeros(num_nodes, memory_dim))
        self.register_buffer("last_update", torch.zeros(num_nodes, dtype=torch.long))
        self.register_buffer("pending", torch.full((num_nodes,), -1, dtype=torch.long))

    def reset(self) -> None:
        self.state.zero_()
        self.last_update.zero_()
        self.pending.fill_(-1)

    def forward(self, nodes: Tensor) -> tuple[Tensor, Tensor]:
        """Current state and time of the last interaction for ``nodes``."""
        state, last_update = self.state[nodes], self.last_update[nodes]
        has_message = self.pending[nodes] >= 0
        if not has_message.any():
            return state, last_update
        active, edges = nodes[has_message], self.pending[nodes[has_message]]
        others = self.src[edges] + self.dst[edges] - active  # the node at the other end
        times = self.times(edges)
        gap = (times - last_update[has_message]).to(state.dtype)
        message = torch.cat(
            [state[has_message], self.state[others], self.messages(edges), self.time_enc(gap)],
            dim=-1,
        )
        updated = state.clone()
        updated[has_message] = self.gru(message, state[has_message])
        last_update = last_update.clone()
        last_update[has_message] = times
        return updated, last_update

    @torch.no_grad()
    def observe(self, edges: Tensor) -> None:
        """Apply what was pending for the nodes of ``edges``, then make ``edges`` pending."""
        ends = torch.cat([self.src[edges], self.dst[edges]])
        nodes = ends.unique()
        self.state[nodes], self.last_update[nodes] = self(nodes)
        self.pending.scatter_reduce_(0, ends, edges.repeat(2), "amax")  # later edges, higher ids
