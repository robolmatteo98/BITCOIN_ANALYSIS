# Role detection v3 — grafo bipartito

La v3 mantiene la preparazione dei nodi della v1 e cambia soltanto la
rappresentazione del grafo. I nodi sono divisi in:

- `address`;
- `transaction`.

Gli archi rappresentano la partecipazione degli address alle transazioni. Un
MPNN scambia messaggi nei due sensi e produce embedding separati per address e
transaction. Il clustering dei ruoli viene applicato soltanto agli embedding
degli address.

Esecuzione normal:

```bash
PYTHONPATH=00_simulate/unsupervised python3 -m \
  role_detection.v3.normal.run \
  --limit 20000 --node-features light --coinbase-mode keep --clusters 4
```

Esecuzione temporal:

```bash
PYTHONPATH=00_simulate/unsupervised python3 -m \
  role_detection.v3.temporal.run_temporal \
  --limit 10000 --fit-limit 8000 \
  --node-features light --pooling mean --coinbase-mode keep --clusters 4
```

Il pooling del message passing è configurabile con `mean`, `sum` oppure
`attention`. Il confronto iniziale multi-seed è documentato nei report v3;
`sum` è il candidato corrente per la rappresentazione bipartita.

La v3 è sperimentale: la selezione degli input `from_address` e degli output
`to_address` deriva dai flussi disponibili nella v1. Prima di usarla come
risultato finale è necessario confrontarla con v1/v2 sugli stessi seed e
verificare la stabilità degli embedding.

