# run_temporal_benchmark

Modulo responsabile del benchmark temporale comune tra baseline, GNN standard e
GNN role-aware.

```text
run_temporal_benchmark/
├── main.py        # coordina l'intero benchmark
├── cli.py         # parse_args()
├── data/          # caricamento e preparazione dei dati temporali
├── clustering.py  # clustering con fit storico e assegnamento congelato
├── training/      # training dei modelli standard e role-aware
├── experiments/   # esecuzione dei tre gruppi di esperimenti
├── reporting.py   # salvataggio di assignment e report
├── README.md      # documentazione del modulo
└── __init__.py    # definizione del package
```
