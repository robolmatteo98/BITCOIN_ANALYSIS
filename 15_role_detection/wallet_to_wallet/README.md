# Wallet-to-wallet

Questa modalità riusa l'estrazione, il builder del grafo, le baseline, il
benchmark temporale e i modelli presenti in `unsupervised/`. Aggiunge soltanto
la trasformazione dei flussi address-level in flussi wallet-level tramite un
mapping prodotto dal clustering multi-input.

Il mapping può essere prodotto dalla pipeline wallet clustering con tre
strategie (`naive`, `conservative`, `weighted`); la role detection consuma il
file risultante senza duplicare la logica di clustering.

Per il benchmark temporale il mapping deve essere costruito solo sulla parte
storica usata per il training. Un mapping calcolato includendo transazioni
future introdurrebbe leakage nell'assegnazione degli indirizzi ai wallet.

Uso nell'orchestratore:

```text
python3 15_role_detection/main.py \
  --graph-mode wallet \
  --wallet-map path/to/address_to_wallet.csv \
  --output-dir 07_reports/unsupervised/wallet_to_wallet
```

Gli indirizzi assenti dal mapping vengono trattati come wallet singleton. I
self-loop wallet-to-wallet restano disponibili per le statistiche descrittive,
ma non generano collegamenti nella topologia usata dal message passing.

Ogni esecuzione produce anche `wallet_diagnostics/wallet_diagnostics.csv` e
`wallet_diagnostics_summary.json`, con la dimensione dei wallet, il numero di
transazioni interne, il rapporto di attività interna e la struttura del
sottografo address-level interno. Le statistiche sui wallet multi-indirizzo
sono separate dai singleton.

La metrica primaria per i super-cluster è la quota di indirizzi contenuta nei
wallet con almeno dieci indirizzi, configurabile con
`--supercluster-min-size`. Il conteggio dei super-cluster viene mantenuto come
metrica secondaria.

Il summary contiene inoltre la curva alle soglie 10, 50 e 100 indirizzi, così
la quota non dipende da un singolo taglio.

Per confrontare i ruoli tra tre modalità si proiettano le etichette del wallet
sugli indirizzi originali:

```bash
python3 15_role_detection/wallet_to_wallet/compare_modes.py \
  --naive-mapping naive/analysis/address_to_wallet.csv \
  --naive-assignments naive/temporal/benchmark/seed_42/gnn_role_aware_graphsage_structural_evaluation_assignments.csv \
  --conservative-mapping conservative/analysis/address_to_wallet.csv \
  --conservative-assignments conservative/temporal/benchmark/seed_42/gnn_role_aware_graphsage_structural_evaluation_assignments.csv \
  --weighted-mapping weighted/analysis/address_to_wallet.csv \
  --weighted-assignments weighted/temporal/benchmark/seed_42/gnn_role_aware_graphsage_structural_evaluation_assignments.csv \
  --output wallet_mode_role_comparison.csv
```

Il report usa ARI, V-measure e quota di indirizzi con etichetta diversa. Le
metriche sono interpretate come confronto diagnostico, non come ground truth.

