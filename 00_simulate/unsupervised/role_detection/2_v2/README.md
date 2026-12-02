# Role detection v2

La v2 estende la rappresentazione della v1 con feature aggregate sugli archi
direzionali. La costruzione dei nodi, il campionamento dei negativi e il
decoder bilineare restano compatibili con la v1.

Feature degli archi:

- importo totale, medio, minimo e massimo;
- numero di flussi e transazioni;
- prima attività, ultima attività e durata;
- frequenza della relazione;
- reciprocità rispetto all’arco inverso.

Le feature numeriche vengono trasformate con `log1p` e standardizzate sul
grafo costruito. Gli archi dei self-loop hanno feature nulle. Il report salva
nomi delle feature, seed, architettura, loss, embedding e assegnamenti.

## Esecuzione

```bash
PYTHONPATH=00_simulate/unsupervised \
python3 -m role_detection.v2.run \
  --history-limit 10000 --limit 11000 --architecture both
```

La modalità temporale allena il modello solo sullo storico e assegna i nodi
della finestra successiva ai centroidi storici:

```bash
PYTHONPATH=00_simulate/unsupervised \
python3 -m role_detection_temporal.2_v2.run_temporal \
  --history-limit 10000 --limit 11000 --architecture both \
  --cluster-min 4 --cluster-max 10 --node-features rich \
  --min-cluster-fraction 0.01
```

Le configurazioni per l'ablation study sono organizzate in famiglie di feature
nodali:

```bash
--node-features rich     # tutte le feature nodali della v1
--node-features light    # coinbase + metadati wallet essenziali
--node-features minimal  # solo indicatore coinbase
--node-features structural         # coinbase + gradi e controparti
--node-features economic           # coinbase + flussi e saldo
--node-features temporal           # coinbase + attività nel tempo
--node-features wallet             # coinbase + feature complete del wallet
--node-features centrality         # coinbase + PageRank e HITS
--node-features graph_metrics      # coinbase + community, UTXO e motif
--node-features behavioral         # coinbase + CoinJoin e geolocation
--node-features structural_economic
--node-features structural_temporal
```

Le edge feature restano attive in tutte le configurazioni. Le feature complete
restano disponibili in `role_features` per interpretare i cluster, ma solo le
feature selezionate dalla configurazione vengono inserite in `X` e fornite alla
GNN. In questo modo è possibile confrontare famiglie di feature senza
modificare il grafo o l'architettura. In modalità
temporale lo scaler delle edge feature viene sempre appreso sullo storico.
La scelta di `k` esclude, di default, soluzioni con un cluster inferiore all'1\%
dei nodi; se nessun valore soddisfa il vincolo, il report indica il fallback
utilizzato.

Per aggregare più seed e confrontare configurazioni:

```bash
PYTHONPATH=00_simulate/unsupervised python3 \
-m role_detection.v2.summarize_results \
  --input-dir 07_reports/unsupervised/role_detection/v2/address_wallet_feature/analysis \
  --pattern 'temporal_*constrained_*.json'
```

Il riepilogo include silhouette media, metriche di ricostruzione, frazione di
nodi in cluster ambigui e co-assignment agreement tra seed.

Per separare le esecuzioni su più seed:

```bash
for seed in 42 43 44; do
  PYTHONPATH=00_simulate/unsupervised \
  python3 -m role_detection.v2.run \
    --history-limit 10000 --limit 11000 \
    --seed "$seed" --architecture both --run-tag "seed_${seed}"
done
```

I report sono salvati in:

```text
07_reports/unsupervised/role_detection/v2/<graph_mode>/
```

Il confronto controllato previsto è:

```text
GCN v1 -> GAT v1 -> GCN edge-aware v2 -> GAT edge-aware v2
```

La v2 salva inoltre, per ogni cluster, i punteggi relativi a `collector`,
`distributor`, `hub` e `user`, la confidenza e il margine rispetto al secondo
ruolo. Quando il profilo non è sufficientemente distinto, il cluster viene
marcato come `ambiguous` invece di ricevere un'etichetta forzata.

I report includono anche le metriche di ricostruzione del grafo e un fingerprint
dei dati usati. Il fingerprint serve a verificare che due esperimenti abbiano
ricevuto lo stesso ordine di nodi, archi e attributi.

Nella modalità temporale, i parametri di trasformazione delle edge feature
vengono appresi esclusivamente sullo storico e applicati senza rifit alla
finestra di analisi. Media e deviazione standard usate sono salvate nel report.
