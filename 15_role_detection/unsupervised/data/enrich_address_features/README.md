# enrich_address_features

Modulo responsabile del calcolo delle feature comportamentali aggiuntive degli
address. I conteggi base di flussi, transazioni, volumi e controparti vengono
calcolati dal grafo e non sono duplicati qui.

```text
enrich_address_features/
├── main.py           # coordina il calcolo delle feature
├── cli.py            # parse_args()
├── preprocessing.py  # caricamento e normalizzazione dei flussi
├── direction.py      # feature di ingresso e di uscita
├── temporal.py       # feature temporali
├── wallet.py         # feature derivate dai wallet
├── statistics.py     # funzioni statistiche riutilizzabili
├── README.md         # documentazione del modulo
└── __init__.py       # definizione del package
```
