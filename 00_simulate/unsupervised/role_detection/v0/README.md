# Role detection v0

La v0 è la baseline storica con feature strutturali minime e graph autoencoder
GCN/GAT. È mantenuta per confronti retrospettivi; le pipeline principali sono
v1 e v2.

```bash
PYTHONPATH=00_simulate/unsupervised python3 -m role_detection.v0.main --mode normal
PYTHONPATH=00_simulate/unsupervised python3 -m role_detection.v0.main --mode temporal
```

Il costruttore del grafo è condiviso da normal e temporal in `v0/shared`.
Le utility GAE comuni sono in `role_detection/utils`.

