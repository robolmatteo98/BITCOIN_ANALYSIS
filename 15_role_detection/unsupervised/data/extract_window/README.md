# extract_window

Modulo responsabile dell'estrazione di una finestra di flussi da PostgreSQL e
del calcolo dei metadati associati alle transazioni.

```text
extract_window/
├── main.py        # coordina l'estrazione e il salvataggio degli output
├── cli.py         # parse_args()
├── database.py    # connessione a PostgreSQL
├── query.py       # query SQL dei flussi e dei metadati transazionali
├── README.md      # documentazione del modulo
└── __init__.py    # definizione del package
```
