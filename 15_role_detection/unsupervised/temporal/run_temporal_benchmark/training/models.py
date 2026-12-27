"""Caricamento dei modelli GNN usati dal benchmark."""

from __future__ import annotations

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path


UNSUPERVISED_ROOT = Path(__file__).resolve().parents[3]


def load_module(name: str, path: Path):
    spec = spec_from_file_location(name, path)
    assert spec and spec.loader
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


role_module = load_module("role_aware_model", UNSUPERVISED_ROOT / "models" / "train_role_aware_gnn.py")
standard_module = load_module("standard_gnn_model", UNSUPERVISED_ROOT / "models" / "train_gnn.py")

RoleAwareGNN = role_module.RoleAwareGNN
build_role_pairs = role_module.build_role_pairs
StandardEncoder = standard_module.Encoder
MINIMAL_FEATURES = role_module.MINIMAL_FEATURES
