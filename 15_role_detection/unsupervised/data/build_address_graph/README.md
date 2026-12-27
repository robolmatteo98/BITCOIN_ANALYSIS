# build_address_graph

Modulo responsabile della costruzione del grafo address-address, degli
aggregati base dei flussi e delle relative feature strutturali. Integra inoltre
le feature comportamentali aggiuntive quando viene fornito il file di enrich.

Le metriche topologiche costose (`pagerank`, `betweenness`, `kcore`,
`clustering_coefficient` e `component_size`) sono opzionali e si attivano con
`--advanced-topology`.

```text
build_address_graph/
├── main.py           # coordina la costruzione del grafo
├── cli.py            # parse_args()
├── preprocessing.py  # caricamento e pulizia dei flussi
├── edges.py          # aggregazione degli archi
├── metrics.py        # metriche topologiche
├── features.py       # feature dei nodi
├── README.md         # documentazione del modulo
└── __init__.py       # definizione del package
```
