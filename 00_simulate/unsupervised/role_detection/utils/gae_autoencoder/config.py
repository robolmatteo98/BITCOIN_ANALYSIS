"""Compatibilità per i vecchi import della configurazione GAE.

La configurazione canonica vive in ``role_detection.utils.config`` e il seed
in ``role_detection.utils.random_utils``.
"""

from role_detection.utils.config import EPOCHS, HIDDEN_DIM, LATENT_DIM, LEARNING_RATE
from role_detection.utils.random_utils import set_seed

__all__ = [
    "EPOCHS",
    "HIDDEN_DIM",
    "LATENT_DIM",
    "LEARNING_RATE",
    "set_seed",
]
