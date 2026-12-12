"""Configurazione condivisa del training dei Graph Autoencoder."""

import os


HIDDEN_DIM = 16
LATENT_DIM = 8
LEARNING_RATE = 0.01
# Il training si stabilizza generalmente prima di 500 epoche. Il valore può
# essere aumentato senza modificare il codice tramite ROLE_DETECTION_EPOCHS.
EPOCHS = int(os.getenv("ROLE_DETECTION_EPOCHS", "400"))
