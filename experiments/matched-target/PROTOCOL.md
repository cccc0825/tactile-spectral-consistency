# Matched source-reference and target diagnostics

Public extract of the locally frozen protocol dated 2026-12-03. The design followed inspection of the original target results. It specifies descriptive reanalysis of saved fits and predictions.

## Fixed definitions

1. Compute each method's normalized spectrum by exponentiating its log-feature and normalizing each record to unit sum. Use the original log floor and temporal-to-spatial bin integration. Corrected spectra must use the stored final theta and its saved basis settings, with no parameter changes.
2. For a specimen and source speed, average those normalized spectra over the original source-training indices, then normalize the cell mean to sum one. The source reference is the equally weighted mean of these source-speed cell means. Thus record counts cannot change the weight of a source speed.
3. For each target speed, take exactly the original prediction indices with `domain == speed` for Cluster, not all records having that speed. Average target spectra over these indices separately for each specimen and normalize. For Lima use all original eligible target indices at 40 mm/s.
4. Compute JS(source reference, target mean) with weights 1/2,1/2 and natural logarithms, in nats. Define delta_JS = corrected minus spatial, so negative indicates less discrepancy.
5. On the identical target indices, compute per-specimen recall from the saved predictions. Define delta_recall_pp = 100*(corrected recall - spatial recall).
6. Report all 118 Cluster specimens for 20 and 60 mm/s separately, and all 12 Lima specimens for 40 mm/s. Aggregate each scalar by equal specimen weight. Preserve all per-specimen rows and acquisition counts.
7. Cluster repeat0 is the primary descriptive panel. Report repeat1 in a separate sensitivity panel, explicitly correlated and not an independent replication. The same specimens occur across speeds and training repeats.
8. No hypothesis test, threshold selection, subgroup selection, causal correlation analysis or new bootstrap interval is planned. Retain the original external point estimate, conditional interval and support criterion unchanged. A descriptive negative mean difference does not establish harm, equivalence or absence of a +3 pp benefit.

