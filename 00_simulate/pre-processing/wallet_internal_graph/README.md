# Wallet internal graph

Analisi esplorativa indipendente dalla role detection della struttura interna
di un wallet. Gli address sono i nodi; un arco rappresenta un flusso presente
in `flows_view` tra due address appartenenti allo stesso wallet.

L'analisi separa sempre `history` e `analysis`, usando il mapping corrispondente.
Per ogni split produce:

- `summary.json`: statistiche aggregate del wallet;
- `nodes.csv`: metriche per address, attività interna ed esterna;
- `edges.csv`: archi interni aggregati per coppia di address;
- `communities.json`: community Louvain del grafo interno.

Esempio sul wallet 25:

```bash
python3 00_simulate/pre-processing/wallet_internal_graph/run.py \
  --wallet-id 25 \
  --split both
```

Output:

```text
07_reports/pre-processing/wallet_internal_graph/wallet_25/{history,analysis}/
```

Le metriche sono descrittive e non costituiscono da sole una classificazione
di mixer o servizio. L'interpretazione deve combinare struttura interna,
attività esterna e andamento temporale.

Per analizzare tutti i wallet del blocco `analysis` usando esclusivamente il
grafo interno address–address:

```bash
PYTHONPATH=00_simulate/unsupervised python3 \
  00_simulate/pre-processing/wallet_internal_graph/run_all_analysis.py
```

Il report aggregato viene scritto in
`07_reports/pre-processing/wallet_internal_graph/analysis_all/`.
Sono inclusi solo i flussi in cui source e target appartengono allo stesso
wallet.
