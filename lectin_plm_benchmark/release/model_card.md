# Model card: plant lectin family classifier (ESM-2 650M with frozen linear probes)

## Model details

- Backbone: `facebook/esm2_t33_650M_UR50D` (MIT licence), layer 33 mean-pooled embeddings (1,280 dimensions), sliding windows of 1,022 residues with stride 512 for longer sequences.
- Heads: two `StandardScaler` + `LogisticRegression(C=1.0, class_weight="balanced")` pipelines: a binary lectin versus non-lectin gate and a four-family classifier (GNA-like, hevein/chitin-binding, jacalin-related, legume L-type).

## Intended use

Screening and family assignment of candidate plant (Viridiplantae) lectin sequences or isolated lectin domains. Sequences with a gate probability below 0.50 are reported as non-lectin; sequences whose highest family probability is below 0.70 (adjustable with `--abstain-threshold`) are flagged as out of distribution.

## Known limitations

- Trained on four families that meet the adequacy floor (at least 20 sequences and 5 clusters at 30% identity). Rarer families are out of distribution and should be abstained on.
- Lectin receptor kinases (a lectin region, one transmembrane helix and a kinase domain) can be assigned to the wrong family. On 197 externally sourced L-type receptor-kinase clusters the probe reached an accuracy of 0.20 when only G-type receptor kinases were in training and 0.99 or higher when the lectin region alone was classified. Annotate kinase domains first (Pfam PF00069 or PF07714) and classify the lectin region only. The command-line tool does not do this automatically.
- Maximum-probability rejection weakens under kingdom shift (AUROC 0.68 on animal and microbial array lectins).
- Predictions do not establish carbohydrate binding or biological activity.
