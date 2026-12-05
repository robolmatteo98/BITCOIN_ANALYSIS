"""Encoder e decoder dei graph autoencoder per la role detection."""

from .GIN_model import GINAutoencoder, GINEncoder
from .GraphSAGE_model import GraphSAGEAutoencoder, GraphSAGEEncoder

__all__ = [
    "GINAutoencoder",
    "GINEncoder",
    "GraphSAGEAutoencoder",
    "GraphSAGEEncoder",
]
