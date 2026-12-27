# Address-to-address

Questa è la modalità di riferimento della pipeline `15_role_detection`.
L'implementazione comune resta nei moduli `unsupervised/`; l'orchestratore
principale usa questa modalità per default e continua a produrre gli output
con la struttura già utilizzata dagli esperimenti precedenti.

La modalità costruisce un grafo in cui i nodi sono indirizzi Bitcoin e gli
archi sono flussi aggregati tra indirizzi.

