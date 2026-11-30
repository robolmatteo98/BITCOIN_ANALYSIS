# Graph metrics preprocessing

`run.py` lavora sul grafo address oppure wallet prodotto dagli archi del
database e calcola due famiglie di segnali strutturali.

## HITS

HITS assegna due punteggi distinti:

- `hub_score`: un nodo è hub quando invia verso nodi con authority elevata;
- `authority_score`: un nodo è authority quando riceve da hub elevati.

Per questo motivo HITS è diverso dal PageRank: PageRank produce un'importanza
globale, mentre HITS distingue il ruolo direzionale di chi invia e di chi
riceve.

## Community detection

Il grafo diretto viene proiettato in un grafo non orientato pesato e diviso con
Louvain. Le community sono gruppi con peso degli archi interno relativamente
alto rispetto ai collegamenti verso l'esterno.

Il programma salva, per ogni nodo:

- community di appartenenza e dimensione;
- peso interno e di confine della community;
- conductance della community;
- `bridge_score`, cioè la frazione di collegamenti della community che passa
  dal confine;
- peso entrante e uscente;
- hub e authority score.

Il community ID non è una classe semantica e non va interpretato come ruolo.
Per la role detection sono più informativi `community_size`, `conductance` e
`bridge_score`.

## Output

```text
07_reports/pre-processing/graph_metrics/
  history/
    node_metrics.csv
    communities.json
    top_nodes.json
    summary.json
  analysis/
    ...
```

Esecuzione autonoma:

```bash
python3 00_simulate/pre-processing/graph_metrics/run.py \
  --limit 11000 \
  --history-limit 10000 \
  --wallet-mapping-dir 07_reports/wallet_clustering/entity_clustering
```

## Metriche aggiuntive

Lo stesso preprocessing calcola anche tre viste complementari.

### Evoluzione temporale

Il grafo di ogni split viene diviso in quattro finestre ordinate. HITS e
Louvain vengono ricalcolati in ogni finestra e salvati in
`temporal_metrics.csv`. Questo permette di vedere se un wallet mantiene la
stessa community, se cambia il suo ruolo hub/authority o se diventa un ponte
tra gruppi.

Esempio concettuale:

```text
window 0: wallet_12 community 2, hub 0.01
window 1: wallet_12 community 2, hub 0.03
window 2: wallet_12 community 5, hub 0.18
```

### UTXO lifetime

Per ogni input si confrontano il timestamp dell'output precedente e quello
della transazione che lo spende:

```text
lifetime_days = spent_time - created_time
coin_days = amount_btc * lifetime_days
```

Sono salvati media, mediana, massimo e `coin_days_destroyed`. Gli UTXO ancora
non spesi non vengono trattati come se avessero una data finale.

### Motif direzionali

Per ogni transazione si contano sorgenti e destinazioni uniche:

```text
2 input → 1 output = many_to_one
1 input → 3 output = one_to_many
2 input → 3 output = many_to_many
```

I conteggi vengono attribuiti ai wallet coinvolti in
`motif_metrics.csv`. Sono segnali descrittivi: `many_to_one` può essere
compatibile con un collector e `one_to_many` con un distributor, ma non sono
etichette certe.

## Fonti e motivazione

- Kleinberg, *Authoritative Sources in a Hyperlinked Environment*, per HITS:
  https://www.cs.cornell.edu/home/kleinber/auth.pdf
- Zheng et al., *Transition Propagation Graph Neural Networks for Temporal
  Networks*, per feature topologiche e temporali prima della GNN:
  https://arxiv.org/abs/2304.07501
- Wu et al., *Community Detection in Blockchain Social Networks*, per la
  community detection su reti blockchain:
  https://arxiv.org/abs/2101.06406
- Kondor et al., *Inferring the interplay between network structure and market
  effects in Bitcoin*, per l'analisi di snapshot temporali della rete Bitcoin:
  https://doi.org/10.1088/1367-2630/16/12/125003
- *Transaction flows and holding time scaling laws of bitcoin*, per l'età dei
  coin/UTXO e i tempi di holding:
  https://doi.org/10.1016/j.physa.2024.130294
- *Insights and caveats from mining local and global temporal motifs in
  cryptocurrency transaction networks*, per i motif temporali Bitcoin:
  https://arxiv.org/abs/2402.09272
