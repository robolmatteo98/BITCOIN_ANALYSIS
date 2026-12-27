# baselines

Contiene il clustering non supervisionato dei ruoli strutturali.

```text
baselines/
├── main.py        # coordina il clustering e il salvataggio dei risultati
├── cli.py         # parse_args()
├── features.py    # selezione e trasformazione delle feature
├── clustering.py  # valutazione e selezione del numero di cluster
├── density.py     # validazione con HDBSCAN
├── README.md      # documentazione del modulo
└── __init__.py    # definizione del package
```

KMeans resta il clustering principale. HDBSCAN viene eseguito in parallelo e
salva `hdbscan_assignments.csv` e `hdbscan_report.json` come controllo
indipendente della struttura di densità e dei possibili cluster rari.
