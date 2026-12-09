# dVLM kill test — readouts (PREREG_draft.md section 5)

decision (killtest.json): **GRAY-3**

## coco_caption

R1 OOF AUROC (log-loss):

- contraction: c_only 0.820 (-); scalars 0.827 (0.408); scalars+hidden64 0.827 (0.409); scalars+full_hidden_8steps 0.718 (0.776)
- safe: c_only 0.812 (-); scalars 0.823 (0.409); scalars+hidden64 0.822 (0.410); scalars+full_hidden_8steps 0.717 (0.767)

R3 census: 40 prompts; compounding 0.905 (n 40); horizon slope 0.872

- early: differing 96.90, divergence 113.17, applied 1.00, skipped 0, harmless 0.68, forwards 4570
- mid: differing 50.75, divergence 61.10, applied 1.00, skipped 0, harmless 0.88, forwards 2565
- late: differing 10.07, divergence 12.47, applied 1.00, skipped 0, harmless 0.95, forwards 567
- both: differing 97.15, divergence 113.25, applied 1.00, skipped 0, harmless 0.68, forwards 4570
- placebo: differing 0.00, divergence 0.00, applied 1.00, skipped 0, harmless 1.00, forwards 0, equals B0 1.00
- placebo_other: differing 4.85, divergence 7.38, applied 1.00, skipped 0, harmless 0.97, forwards 4653

R4 tokens per step: o1 10.53, o1plus 11.41, x_factor1 1.26, x_margin0.5 1.33, x_topk4 4.00, clf_r0 1.20, clf_r1a 1.11, clf_r1b 1.11
R4 argmax flips between consecutive forwards: B0 0.141, O1 0.522; O1 commits below H_q threshold: {'x_factor1': 'n/a (not a fixed-threshold rule)'}; Spearman O1+ order vs confidence 0.186

| R7 arm | mode | n | wall s | prompt s | ms/forward | policy ms/step | loop overhead ms/step |
|---|---|---|---|---|---|---|---|
| t_b0 | cached | 100 | 15.55 | 0.16 | 110.1 | 10.05 | 1.33 |
| t_hq | cached | 100 | 13.15 | 0.16 | 112.6 | 10.17 | 1.31 |
| t_clf | cached | 100 | 15.54 | 0.16 | 110.0 | 10.05 | 1.33 |
| b0 | exact | 100 | 82.27 | 0.17 | 630.7 | 10.16 | 1.92 |
| o1 | exact | 100 | 7.84 | 0.14 | 628.9 | 10.89 | 2.33 |
| x_factor1 | exact | 100 | 64.73 | 0.16 | 625.9 | 10.25 | 1.55 |
| x_margin0.5 | exact | 100 | 61.35 | 0.16 | 626.0 | 10.13 | 1.55 |
| x_topk4 | exact | 100 | 20.41 | 0.16 | 625.9 | 10.14 | 1.62 |

## sqa

R1 OOF AUROC (log-loss):

- contraction: c_only 0.859 (-); scalars 0.861 (0.406); scalars+hidden64 0.860 (0.409); scalars+full_hidden_8steps 0.767 (0.827)
- safe: c_only 0.853 (-); scalars 0.857 (0.411); scalars+hidden64 0.855 (0.414); scalars+full_hidden_8steps 0.768 (0.812)

R3 census: 40 prompts; compounding 0.915 (n 40); horizon slope 0.840

- early: differing 68.40, divergence 84.17, applied 1.00, skipped 0, harmless 0.93, forwards 3427
- mid: differing 35.17, divergence 46.75, applied 1.00, skipped 0, harmless 1.00, forwards 1925
- late: differing 7.22, divergence 10.65, applied 1.00, skipped 0, harmless 1.00, forwards 478
- both: differing 68.53, divergence 84.22, applied 1.00, skipped 0, harmless 0.93, forwards 3427
- placebo: differing 0.00, divergence 0.00, applied 1.00, skipped 0, harmless 1.00, forwards 0, equals B0 1.00
- placebo_other: differing 7.08, divergence 10.68, applied 1.00, skipped 0, harmless 1.00, forwards 3489

R4 tokens per step: o1 11.64, o1plus 12.80, x_factor1 1.70, x_margin0.5 1.89, x_topk2 2.00, clf_r0 1.55, clf_r1a 1.41, clf_r1b 1.41
R4 argmax flips between consecutive forwards: B0 0.158, O1 0.666; O1 commits below H_q threshold: {'x_margin0.5': 'n/a (not a fixed-threshold rule)'}; Spearman O1+ order vs confidence 0.388

| R7 arm | mode | n | wall s | prompt s | ms/forward | policy ms/step | loop overhead ms/step |
|---|---|---|---|---|---|---|---|
| t_b0 | cached | 100 | 10.64 | 0.11 | 101.3 | 8.33 | 1.24 |
| t_hq | cached | 100 | 6.15 | 0.11 | 105.0 | 8.32 | 1.23 |
| t_clf | cached | 100 | 10.63 | 0.11 | 101.2 | 8.33 | 1.23 |
| b0 | exact | 100 | 46.72 | 0.15 | 476.5 | 8.50 | 1.67 |
| o1 | exact | 100 | 4.06 | 0.10 | 476.3 | 8.78 | 2.52 |
| x_factor1 | exact | 100 | 27.73 | 0.23 | 475.6 | 8.63 | 1.56 |
| x_margin0.5 | exact | 100 | 24.87 | 0.23 | 475.6 | 8.50 | 1.55 |
| x_topk2 | exact | 100 | 23.31 | 0.23 | 475.6 | 8.52 | 1.55 |

## docvqa

R1 OOF AUROC (log-loss):

- contraction: c_only 0.859 (-); scalars 0.857 (0.467); scalars+hidden64 0.846 (0.488); scalars+full_hidden_8steps 0.711 (1.744)
- safe: c_only 0.856 (-); scalars 0.856 (0.468); scalars+hidden64 0.845 (0.489); scalars+full_hidden_8steps 0.708 (1.735)

R4 tokens per step: o1 7.32, x_factor1 1.87, x_factor2 2.96, x_topk2 2.00, clf_r0 4.44, clf_r1a 3.17, clf_r1b 3.17
R4 argmax flips between consecutive forwards: B0 0.183, O1 0.821; O1 commits below H_q threshold: {'b0': 'n/a (not a fixed-threshold rule)'}; Spearman O1+ order vs confidence -

| R7 arm | mode | n | wall s | prompt s | ms/forward | policy ms/step | loop overhead ms/step |
|---|---|---|---|---|---|---|---|
| t_b0 | cached | 100 | 3.70 | 0.69 | 113.6 | 3.19 | 1.18 |
| t_hq | cached | 100 | 3.69 | 0.69 | 113.2 | 3.20 | 1.14 |
| t_clf | cached | 100 | 3.69 | 0.69 | 113.2 | 3.20 | 1.14 |
| b0 | exact | 100 | 26.07 | 0.80 | 816.9 | 3.35 | 1.69 |
| o1 | exact | 100 | 3.56 | 0.71 | 815.8 | 3.32 | 2.99 |
| x_factor1 | exact | 100 | 13.97 | 0.74 | 816.3 | 3.51 | 1.76 |
| x_factor2 | exact | 100 | 8.81 | 0.74 | 815.4 | 3.53 | 1.73 |
| x_topk2 | exact | 100 | 13.13 | 0.74 | 815.7 | 3.39 | 1.57 |

R8 docvqa B0 ANLS 47.2 (paper 83.9 on the full val set; 100-document sample here)

## textvqa

R1 OOF AUROC (log-loss):

- contraction: c_only 0.847 (-); scalars 0.853 (0.461); scalars+hidden64 0.848 (0.471); scalars+full_hidden_8steps 0.734 (1.552)
- safe: c_only 0.844 (-); scalars 0.851 (0.463); scalars+hidden64 0.845 (0.475); scalars+full_hidden_8steps 0.729 (1.575)

R4 tokens per step: o1 6.17, x_factor1 1.47, x_factor2 2.11, x_topk2 2.00, clf_r0 3.59, clf_r1a 2.71, clf_r1b 2.71
R4 argmax flips between consecutive forwards: B0 0.199, O1 0.800; O1 commits below H_q threshold: {'b0': 'n/a (not a fixed-threshold rule)'}; Spearman O1+ order vs confidence -

| R7 arm | mode | n | wall s | prompt s | ms/forward | policy ms/step | loop overhead ms/step |
|---|---|---|---|---|---|---|---|
| t_b0 | cached | 100 | 3.71 | 0.22 | 113.6 | 3.21 | 1.17 |
| t_hq | cached | 100 | 3.69 | 0.22 | 113.1 | 3.21 | 1.14 |
| t_clf | cached | 100 | 3.70 | 0.22 | 113.1 | 3.21 | 1.14 |
| b0 | exact | 100 | 26.44 | 0.73 | 821.1 | 3.32 | 1.80 |
| o1 | exact | 100 | 4.30 | 0.23 | 821.9 | 3.37 | 2.71 |
| x_factor1 | exact | 100 | 17.95 | 0.27 | 820.6 | 3.51 | 1.61 |
| x_factor2 | exact | 100 | 12.53 | 0.27 | 820.3 | 3.53 | 1.57 |
| x_topk2 | exact | 100 | 13.21 | 0.27 | 820.4 | 3.40 | 1.57 |

