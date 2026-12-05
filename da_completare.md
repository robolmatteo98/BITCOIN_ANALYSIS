# Da completare

## Punti ancora da sistemare o documentare

- Le metriche di ricostruzione sono calcolate sugli stessi archi usati nel training: quindi misurano il fitting, non la generalizzazione.
- Non esiste ancora uno split train/test degli archi nella modalità normale.
- La silhouette viene calcolata sugli embedding usati per il clustering.
- I ruoli sono interpretazioni euristiche, non classificazioni supervisionate.
- GCN, GAT, GraphSAGE e GIN non usano ancora direttamente le feature delle singole transazioni come edge feature.
- Il README descrive ancora principalmente GCN/GAT, anche se il codice ora supporta quattro architetture.
- La gestione dei nodi coinbase assegnati a `-1` va verificata rispetto all’implementazione di `silhouette_score`.
- Non c’è ancora un test automatico end-to-end con database reale.
