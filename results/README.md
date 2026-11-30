# Results from the Team 10 final report

The [course report](../docs/Final_Project_Report.pdf) contains the experimental comparisons. The figures below are the embedded images from the team's report. The table images reproduce the team's rows, headers and units. The clean-fusion table joins its header and body across the original page break.

| Report section | Evidence | How to read it |
|---|---|---|
| 3.1 and 3.5 | [Disease classes](tables/3_1_classes.png) · [Observation map](figures/01_locations.png) | The map highlights grape, apple and rose. Its legend says “Other 10 classes” although seven of the 16 classes belong to the highlighted groups. The original visual is preserved. |
| 6.1 | [Baseline accuracy and NLL](tables/6_1_baselines.png) | Uniform guessing is theoretical. The data-driven comparisons are image only, location and season only, and all context only. Lower NLL is better. |
| 6.2 | [Clean-image fusion](tables/6_2_fusion.png) · [Clean accuracy and NLL as CSV](tables/clean_accuracy_nll.csv) | Accuracy is mean ± SD in percent for the three image seeds. The two context-only rows in the CSV report one accuracy each. |
| 6.3 | [Corruption curves](figures/03_robustness.png) · [Severe degradation](tables/6_3_robustness.png) | The curves show the random split and validation-optimal weight. The table gives paired accuracy changes in percentage points. Asterisks mark 95% intervals excluding zero. |
| 6.4 | [Rainfall box plot](figures/02_rainfall.png) · [Within-host rainfall statistics](tables/6_4_rainfall.png) · [ROC-AUC](tables/6_4_host_auc.png) | Rainfall differences between pathogens and the predictive value of weather answer different questions. The spatial AUC gain uses unrounded estimates. |

Validation macro-F1 selected image checkpoints. The report does not provide final test macro-F1 values or measured majority-class performance. No trained checkpoints, raw predictions or per-seed run histories accompany the supplied implementation. Published team results can be inspected without installing machine-learning libraries.
