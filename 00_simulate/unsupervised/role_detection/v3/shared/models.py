"""MPNN bipartito per nodi address e transaction."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class BipartiteMPNN(nn.Module):
    def __init__(self, address_dim: int, transaction_dim: int, hidden_dim: int, latent_dim: int, edge_dim: int = 5):
        super().__init__()
        self.address_input = nn.Linear(address_dim, hidden_dim)
        self.transaction_input = nn.Linear(transaction_dim, hidden_dim)
        self.address_message = nn.Sequential(nn.Linear(hidden_dim + edge_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, hidden_dim))
        self.transaction_message = nn.Sequential(nn.Linear(hidden_dim + edge_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, hidden_dim))
        self.address_update = nn.GRUCell(hidden_dim, hidden_dim)
        self.transaction_update = nn.GRUCell(hidden_dim, hidden_dim)
        self.address_output = nn.Linear(hidden_dim, latent_dim)
        self.transaction_output = nn.Linear(hidden_dim, latent_dim)

    @staticmethod
    def _aggregate(messages, target, size):
        result = torch.zeros(size, messages.shape[1], dtype=messages.dtype, device=messages.device)
        result.index_add_(0, target, messages)
        degree = torch.zeros(size, dtype=messages.dtype, device=messages.device)
        degree.index_add_(0, target, torch.ones_like(target, dtype=messages.dtype))
        return result / degree.clamp_min(1.0).unsqueeze(1)

    def encode(self, address_X, transaction_X, address_to_transaction, transaction_to_address, address_to_transaction_attr, transaction_to_address_attr):
        address = F.relu(self.address_input(address_X))
        transaction = F.relu(self.transaction_input(transaction_X))
        address_source, transaction_target = address_to_transaction
        transaction_source, address_target = transaction_to_address
        tx_messages = self.transaction_message(torch.cat([address[address_source], address_to_transaction_attr], dim=1))
        address_messages = self.address_message(torch.cat([transaction[transaction_source], transaction_to_address_attr], dim=1))
        transaction_aggregate = self._aggregate(tx_messages, transaction_target, transaction.shape[0])
        address_aggregate = self._aggregate(address_messages, address_target, address.shape[0])
        transaction = self.transaction_update(transaction_aggregate, transaction)
        address = self.address_update(address_aggregate, address)
        return self.address_output(address), self.transaction_output(transaction)

    def score(self, address_embeddings, transaction_embeddings, pairs):
        return (address_embeddings[pairs[0]] * transaction_embeddings[pairs[1]]).sum(dim=1)
