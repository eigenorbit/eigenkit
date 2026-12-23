# Repository Coverage

[Full report](https://htmlpreview.github.io/?https://github.com/eigenorbit/eigenkit/blob/python-coverage-comment-action-data/htmlcov/index.html)

| Name                                                   |    Stmts |     Miss |   Branch |   BrPart |   Cover |   Missing |
|------------------------------------------------------- | -------: | -------: | -------: | -------: | ------: | --------: |
| src/eigenkit/\_\_init\_\_.py                           |       38 |       10 |        8 |        1 |     72% |150-159, 169, 198-204 |
| src/eigenkit/\_deprecation.py                          |       10 |        0 |        2 |        0 |    100% |           |
| src/eigenkit/algorithms/\_\_init\_\_.py                |       11 |        2 |        2 |        1 |     77% |    41, 45 |
| src/eigenkit/algorithms/\_hamiltonian\_sim.py          |      119 |        0 |       46 |        0 |    100% |           |
| src/eigenkit/algorithms/\_provider\_checks.py          |       40 |        1 |       14 |        1 |     96% |       105 |
| src/eigenkit/algorithms/hhl.py                         |      436 |       15 |      164 |       12 |     96% |521, 539, 543-551, 685-\>687, 794-795, 804, 813, 825-826, 967, 1215, 1287, 1444 |
| src/eigenkit/algorithms/iqae.py                        |      233 |        9 |       76 |        7 |     95% |192-193, 232, 249, 352, 362, 448, 474, 579 |
| src/eigenkit/algorithms/portfolio\_risk.py             |      256 |       10 |       78 |       12 |     93% |166, 206, 217, 219, 334-\>345, 338, 501, 519-\>521, 553, 599, 606, 635, 778-\>781 |
| src/eigenkit/benchmark/\_\_init\_\_.py                 |      157 |        6 |       90 |        8 |     94% |154, 202, 349, 354, 356, 358, 426-\>433, 442-\>451 |
| src/eigenkit/benchmark/\_baselines.py                  |      237 |       10 |       68 |        8 |     94% |81, 209, 211, 219, 223, 254, 551, 612, 656, 663 |
| src/eigenkit/benchmark/\_io.py                         |       19 |        1 |        8 |        1 |     93% |        48 |
| src/eigenkit/benchmark/\_metrics.py                    |      138 |        8 |       52 |        5 |     93% |27-30, 156, 260, 284, 339, 356 |
| src/eigenkit/benchmark/\_protocol.py                   |      110 |        1 |       34 |        1 |     99% |       144 |
| src/eigenkit/benchmark/\_results.py                    |      415 |       49 |      184 |       33 |     86% |35-36, 68, 80, 82, 84, 177-182, 259, 274, 283, 289, 295-\>294, 297, 307, 338, 428, 437, 484-\>480, 491, 494-495, 530-531, 541-\>543, 594-595, 642, 694, 731-732, 748-\>746, 759, 778, 792-793, 813-814, 815-\>818, 873-874, 879, 896, 901, 905, 948-949, 956, 979, 1009-1010, 1021 |
| src/eigenkit/benchmark/\_runner.py                     |      128 |       21 |       42 |        6 |     84% |42, 69, 71, 76, 87, 98-102, 104-\>123, 116-117, 121-122, 131-132, 185-191, 197-203 |
| src/eigenkit/benchmark/\_tasks.py                      |       47 |        6 |       18 |        3 |     86% |71, 113-122, 154-\>160 |
| src/eigenkit/benchmark/\_timeseries.py                 |      126 |        1 |       52 |        1 |     99% |        92 |
| src/eigenkit/chemistry/\_\_init\_\_.py                 |        9 |        0 |        0 |        0 |    100% |           |
| src/eigenkit/chemistry/\_pauli.py                      |       60 |        1 |       24 |        2 |     96% |65-\>67, 111 |
| src/eigenkit/chemistry/ansatz.py                       |       51 |        1 |       22 |        1 |     97% |       151 |
| src/eigenkit/chemistry/exact.py                        |       18 |        0 |        4 |        0 |    100% |           |
| src/eigenkit/chemistry/fermion.py                      |       58 |        3 |       16 |        0 |     96% |64, 137, 155 |
| src/eigenkit/chemistry/interop.py                      |       18 |        0 |        4 |        0 |    100% |           |
| src/eigenkit/chemistry/mappings.py                     |       27 |        0 |        4 |        0 |    100% |           |
| src/eigenkit/chemistry/models.py                       |       16 |        0 |        4 |        0 |    100% |           |
| src/eigenkit/chemistry/molecule.py                     |       32 |        4 |        2 |        0 |     82% |     28-36 |
| src/eigenkit/chemistry/vqe.py                          |       51 |        0 |       14 |        0 |    100% |           |
| src/eigenkit/circuit.py                                |       23 |        2 |        8 |        2 |     87% |  122, 130 |
| src/eigenkit/configs.py                                |       25 |        8 |        6 |        1 |     65% |   108-117 |
| src/eigenkit/convert.py                                |       35 |        1 |        6 |        1 |     95% |        80 |
| src/eigenkit/core/\_\_init\_\_.py                      |       17 |        0 |        2 |        0 |    100% |           |
| src/eigenkit/core/\_results.py                         |       23 |        0 |        6 |        0 |    100% |           |
| src/eigenkit/core/backends/\_\_init\_\_.py             |       47 |        5 |       20 |        9 |     79% |46-\>48, 48-\>51, 51-\>60, 55-57, 60-\>68, 77-78, 81-\>83, 83-\>85, 85-\>89, 89-\>97, 98, 101-\>106 |
| src/eigenkit/core/backends/\_kernel\_support.py        |       79 |        7 |       16 |        2 |     91% |28-29, 62-63, 67, 82, 104 |
| src/eigenkit/core/backends/\_sampling.py               |      101 |        0 |       50 |        0 |    100% |           |
| src/eigenkit/core/backends/\_state\_prep.py            |       12 |        0 |        0 |        0 |    100% |           |
| src/eigenkit/core/backends/braket\_backend.py          |      704 |       28 |      344 |       20 |     95% |138-139, 149-150, 307, 380-387, 454, 474, 479, 494, 501, 538-\>545, 844-\>840, 962, 966, 1043, 1046, 1052, 1083, 1088, 1377-1380, 1434, 1652, 1669-\>1673, 1735, 1745 |
| src/eigenkit/core/backends/cudaquantum\_backend.py     |      191 |       19 |       92 |       12 |     88% |83-84, 156, 172, 193, 265, 274, 276, 300-308, 351, 397, 438-440, 471, 475 |
| src/eigenkit/core/backends/iqm\_backend.py             |      260 |       18 |       68 |       12 |     90% |134-135, 299, 326, 338-339, 342-\>344, 354-\>332, 367-\>369, 371, 418-419, 423, 429, 531-\>550, 628, 832, 887, 915, 937-939, 967-\>971 |
| src/eigenkit/core/backends/numpy\_backend.py           |      577 |        4 |      168 |        2 |     99% |170, 427-429 |
| src/eigenkit/core/backends/pennylane\_backend.py       |      384 |       22 |      174 |       21 |     92% |45-46, 226, 228, 234, 244, 252-255, 257, 259, 262-263, 442-\>457, 477-\>491, 488, 527, 530, 538-\>553, 640, 729, 755-\>753, 760-\>758, 782, 826, 895 |
| src/eigenkit/core/backends/qiskit\_aer\_backend.py     |      395 |        9 |      136 |        9 |     97% |106-107, 425, 463, 471-\>473, 758, 812, 819, 839, 865-\>873, 959 |
| src/eigenkit/core/backends/qiskit\_backend.py          |      220 |       10 |       98 |        9 |     94% |79-80, 162, 175, 253, 267-\>272, 293-294, 301-302, 371-\>370, 374-\>373, 388 |
| src/eigenkit/core/backends/qiskit\_runtime\_backend.py |      496 |       18 |      162 |       11 |     96% |251-252, 404-405, 441-\>443, 530, 532, 555-556, 560, 643, 654, 917, 972, 1001, 1272, 1344, 1450, 1592 |
| src/eigenkit/core/backends/qsim\_backend.py            |      147 |        5 |       60 |        3 |     96% |92, 131-132, 185, 244 |
| src/eigenkit/core/backends/qulacs\_backend.py          |      241 |       12 |       90 |       10 |     93% |121-122, 168, 256, 280-281, 365, 374, 383, 393-\>396, 398, 514, 518 |
| src/eigenkit/core/backends/tensorcircuit\_backend.py   |      129 |        3 |       46 |        1 |     98% |82-83, 161 |
| src/eigenkit/core/blocks.py                            |      849 |       19 |      368 |        9 |     98% |123, 1123, 1129, 1190, 1192, 1196, 1434, 1565-1566, 1568, 1691, 1711-1716, 1736-1738, 1807, 1819 |
| src/eigenkit/core/builder.py                           |      216 |        8 |       58 |        8 |     94% |245, 247, 268, 270, 301, 317, 336, 750 |
| src/eigenkit/core/channels.py                          |       46 |        1 |       14 |        1 |     97% |       160 |
| src/eigenkit/core/circuit.py                           |      281 |        2 |      126 |        3 |     99% |529-\>527, 747, 756 |
| src/eigenkit/core/draw.py                              |      138 |        3 |       70 |        2 |     98% |125-\>127, 211-212, 252 |
| src/eigenkit/core/draw\_mpl.py                         |      338 |        4 |      110 |        2 |     99% |239, 367-368, 683 |
| src/eigenkit/core/input\_maps.py                       |       30 |        0 |        8 |        1 |     97% |  95-\>102 |
| src/eigenkit/core/interfaces.py                        |       23 |        8 |        6 |        2 |     59% |94, 112-117, 123 |
| src/eigenkit/core/ir.py                                |      333 |        4 |      138 |        4 |     98% |732, 768, 799, 1173 |
| src/eigenkit/core/noise.py                             |       77 |        0 |       34 |        0 |    100% |           |
| src/eigenkit/core/observables.py                       |       84 |        5 |       30 |        5 |     91% |123, 130, 137, 142, 152 |
| src/eigenkit/core/optimizers.py                        |       52 |        1 |       12 |        1 |     97% |       151 |
| src/eigenkit/core/provider.py                          |      252 |        8 |      106 |        8 |     96% |359, 762, 769, 774, 800, 818, 936, 989 |
| src/eigenkit/core/secret\_fields.py                    |       31 |        1 |       14 |        1 |     96% |        79 |
| src/eigenkit/core/solver.py                            |        8 |        0 |        0 |        0 |    100% |           |
| src/eigenkit/core/variational.py                       |       70 |        1 |       20 |        2 |     97% |250-\>252, 254 |
| src/eigenkit/core/wire.py                              |       32 |        0 |       12 |        0 |    100% |           |
| src/eigenkit/datasets/\_\_init\_\_.py                  |       78 |       15 |       26 |        4 |     78% |118, 120, 185-193, 203, 241-255 |
| src/eigenkit/datasets/\_cache.py                       |       52 |        3 |       14 |        1 |     94% |51-52, 128 |
| src/eigenkit/datasets/\_loaders.py                     |       58 |        7 |       22 |        4 |     86% |89-90, 101, 119, 136-138 |
| src/eigenkit/datasets/\_registry.py                    |       22 |        0 |        2 |        0 |    100% |           |
| src/eigenkit/datasets/\_synthetic.py                   |      168 |        3 |       64 |        3 |     97% |148, 348, 352 |
| src/eigenkit/datasets/eda.py                           |      461 |       68 |      168 |       27 |     81% |156, 160, 163, 174, 180, 237-240, 278, 306, 326-\>330, 333-\>337, 399, 441, 453, 534, 545, 562, 577, 597-603, 675, 682-686, 752, 806-816, 879-887, 906-913, 929-931, 947-949, 966, 1035 |
| src/eigenkit/interop/\_\_init\_\_.py                   |       26 |        2 |        4 |        0 |     93% |     95-96 |
| src/eigenkit/interop/\_codegen.py                      |      147 |        1 |       50 |        1 |     99% |        53 |
| src/eigenkit/interop/\_expr.py                         |      138 |        2 |       74 |        2 |     98% |  254, 264 |
| src/eigenkit/interop/\_library.py                      |       84 |        0 |       26 |        1 |     99% | 170-\>167 |
| src/eigenkit/interop/\_program.py                      |      108 |        1 |       34 |        1 |     99% |       220 |
| src/eigenkit/interop/\_qasm.py                         |      289 |        8 |      134 |       10 |     96% |108, 183, 189-\>193, 210-\>212, 221-222, 237, 238-\>218, 296, 309, 325 |
| src/eigenkit/interop/\_qiskit.py                       |      145 |        7 |       60 |        6 |     94% |36-37, 65, 83, 122, 139, 223, 240-\>244 |
| src/eigenkit/optimization/\_\_init\_\_.py              |        3 |        0 |        0 |        0 |    100% |           |
| src/eigenkit/optimization/problems.py                  |       82 |        1 |       24 |        2 |     97% |91, 221-\>223 |
| src/eigenkit/optimization/qaoa.py                      |       59 |        2 |       16 |        1 |     93% |   183-187 |
| src/eigenkit/orthogonal/\_\_init\_\_.py                |       16 |        4 |        4 |        0 |     70% |   104-107 |
| src/eigenkit/orthogonal/blocks.py                      |      153 |        2 |       46 |        2 |     98% |  113, 368 |
| src/eigenkit/orthogonal/circuit.py                     |       14 |        0 |        0 |        0 |    100% |           |
| src/eigenkit/orthogonal/matrix.py                      |       59 |        0 |       16 |        0 |    100% |           |
| src/eigenkit/orthogonal/topology.py                    |       97 |        1 |       28 |        1 |     98% |       152 |
| src/eigenkit/orthogonal/torch/\_\_init\_\_.py          |        5 |        0 |        0 |        0 |    100% |           |
| src/eigenkit/orthogonal/torch/adapters.py              |      108 |        1 |       48 |        1 |     99% |       101 |
| src/eigenkit/orthogonal/torch/functional.py            |       45 |        3 |       22 |        3 |     91% |66, 75, 123 |
| src/eigenkit/orthogonal/torch/modules.py               |      243 |        4 |       66 |        1 |     98% |136, 173, 437, 500-\>502, 649 |
| src/eigenkit/orthogonal/torch/robust.py                |      115 |        3 |       40 |        2 |     97% |106, 326, 359 |
| src/eigenkit/photonics/\_\_init\_\_.py                 |       10 |        0 |        2 |        0 |    100% |           |
| src/eigenkit/photonics/backends/\_\_init\_\_.py        |        2 |        0 |        0 |        0 |    100% |           |
| src/eigenkit/photonics/backends/perceval\_backend.py   |       73 |        3 |       18 |        2 |     95% |104-105, 239 |
| src/eigenkit/photonics/backends/perceval\_remote.py    |      229 |       10 |       54 |        1 |     96% |53-57, 144, 396-400 |
| src/eigenkit/photonics/executor.py                     |       22 |        1 |        4 |        2 |     88% |142-\>149, 144 |
| src/eigenkit/photonics/gradients.py                    |       99 |        5 |       40 |        4 |     94% |92, 102, 134-135, 202 |
| src/eigenkit/photonics/ir.py                           |       70 |        0 |       22 |        0 |    100% |           |
| src/eigenkit/photonics/reservoir.py                    |       83 |        2 |       48 |        2 |     97% |  243, 254 |
| src/eigenkit/photonics/torch.py                        |       41 |        0 |        6 |        0 |    100% |           |
| src/eigenkit/photonics/wire.py                         |       41 |        2 |       24 |        2 |     94% |    35, 54 |
| src/eigenkit/qml/\_\_init\_\_.py                       |       27 |        2 |        2 |        0 |     93% |     70-71 |
| src/eigenkit/qml/\_alignment.py                        |       66 |        4 |       16 |        3 |     91% |207, 221-\>223, 248-250 |
| src/eigenkit/qml/\_base.py                             |       94 |        6 |       28 |        2 |     93% |185-\>188, 209, 241-242, 256, 260, 287 |
| src/eigenkit/qml/\_kernels.py                          |      319 |       27 |       96 |       12 |     89% |137, 261, 273, 289-\>291, 305-306, 382, 536-\>538, 551-564, 581, 649-656, 744-\>753, 755, 803-\>808, 841, 889, 896, 926 |
| src/eigenkit/qml/\_registry.py                         |        9 |        1 |        2 |        1 |     82% |        38 |
| src/eigenkit/qml/\_serialization.py                    |      199 |       17 |       78 |       12 |     90% |211, 249, 261-262, 296, 356, 399, 402-403, 414, 418, 420, 422, 438, 453-454, 540 |
| src/eigenkit/qml/qrc.py                                |      438 |        7 |      130 |        7 |     98% |217, 268, 284-\>286, 419, 428, 863, 995, 1182 |
| src/eigenkit/qml/qsvc.py                               |       71 |        1 |       10 |        1 |     98% |       102 |
| src/eigenkit/qml/qsvr.py                               |       49 |        1 |        4 |        1 |     96% |        93 |
| src/eigenkit/reservoir/\_\_init\_\_.py                 |       11 |        0 |        0 |        0 |    100% |           |
| src/eigenkit/reservoir/\_channel\_diagnostics.py       |      131 |       23 |       42 |        4 |     80% |116, 219, 308, 316, 377-399 |
| src/eigenkit/reservoir/\_decompose.py                  |       76 |        0 |       16 |        0 |    100% |           |
| src/eigenkit/reservoir/\_device\_prediction.py         |      201 |       12 |       82 |        7 |     93% |90-91, 105-106, 128-135, 158, 164, 334-\>336, 375, 466, 504 |
| src/eigenkit/reservoir/\_device\_run.py                |      214 |        9 |       70 |        6 |     94% |66, 98, 295, 328-\>331, 556, 573, 589-595 |
| src/eigenkit/reservoir/\_modes.py                      |       89 |        0 |       60 |        0 |    100% |           |
| src/eigenkit/reservoir/\_records.py                    |      189 |        0 |       70 |        0 |    100% |           |
| src/eigenkit/reservoir/diagnostics.py                  |      600 |       13 |      192 |        9 |     97% |198, 266-267, 829, 848, 851, 1012, 1028, 1211, 1311-1312, 1347, 1387 |
| src/eigenkit/reservoir/driver.py                       |      453 |       32 |      170 |       14 |     92% |264, 480, 484, 516, 784, 786, 805, 811, 826, 831, 868, 874, 905-938, 1037, 1051 |
| src/eigenkit/reservoir/families.py                     |      404 |        3 |      178 |        3 |     99% |85, 528, 721 |
| src/eigenkit/reservoir/features.py                     |       70 |        4 |       22 |        4 |     91% |52, 55, 65, 96 |
| src/eigenkit/reservoir/policies.py                     |       72 |        2 |       12 |        2 |     95% |  127, 376 |
| src/eigenkit/reservoir/readout.py                      |       28 |        1 |        6 |        1 |     94% |        33 |
| src/eigenkit/reservoir/weak.py                         |      243 |        3 |       84 |        4 |     98% |342, 356, 502-\>501, 539 |
| src/eigenkit/torch/\_\_init\_\_.py                     |        3 |        0 |        0 |        0 |    100% |           |
| src/eigenkit/torch/circuit.py                          |       60 |        5 |       10 |        1 |     91% |65, 170, 223, 251, 261 |
| src/eigenkit/torch/estimators/\_\_init\_\_.py          |       10 |        0 |        0 |        0 |    100% |           |
| src/eigenkit/torch/estimators/\_nn.py                  |       59 |        2 |       24 |        2 |     95% |  104, 121 |
| src/eigenkit/torch/estimators/\_seeding.py             |       15 |        1 |        4 |        1 |     89% |        44 |
| src/eigenkit/torch/estimators/\_training.py            |      125 |        6 |       56 |        8 |     92% |29, 62, 69, 278-\>299, 292-\>299, 300, 358, 376 |
| src/eigenkit/torch/estimators/baselines.py             |       61 |        0 |       16 |        0 |    100% |           |
| src/eigenkit/torch/estimators/custom.py                |      148 |        2 |       18 |        4 |     96% |44-\>43, 46, 60-\>62, 217 |
| src/eigenkit/torch/estimators/generic.py               |      219 |        6 |       42 |        4 |     96% |200-\>202, 240, 314-315, 514-\>516, 562, 655-656 |
| src/eigenkit/torch/estimators/hqnc.py                  |       98 |        1 |        8 |        0 |     99% |       180 |
| src/eigenkit/torch/estimators/hqnr.py                  |       86 |        2 |        8 |        2 |     96% |154, 162-\>167, 222 |
| src/eigenkit/torch/estimators/recurrent\_hqnc.py       |      146 |        5 |       44 |        6 |     94% |131, 133, 175, 193-\>195, 310, 312 |
| src/eigenkit/torch/estimators/recurrent\_hqnr.py       |      160 |       16 |       48 |       14 |     86% |64, 172, 178, 180, 194, 241, 268, 272, 280-\>285, 330, 336, 367, 369, 371, 391, 393, 395 |
| src/eigenkit/torch/estimators/timeseries.py            |      336 |       20 |      128 |       26 |     90% |145, 157, 175, 183, 185, 187, 192, 231, 233, 339, 355-\>357, 417-\>420, 506, 516, 528, 538, 550, 571, 573, 579, 641, 696, 777-\>779, 779-\>781, 793-\>795, 849-\>852 |
| src/eigenkit/torch/interface.py                        |      108 |       11 |       32 |        3 |     89% |44-52, 256, 270 |
| src/eigenkit/torch/layers/\_\_init\_\_.py              |        6 |        0 |        0 |        0 |    100% |           |
| src/eigenkit/torch/layers/\_dtype.py                   |        6 |        0 |        2 |        0 |    100% |           |
| src/eigenkit/torch/layers/\_expressivity.py            |       27 |        0 |       14 |        0 |    100% |           |
| src/eigenkit/torch/layers/basic.py                     |       33 |        0 |        6 |        0 |    100% |           |
| src/eigenkit/torch/layers/ensemble.py                  |       50 |        1 |       16 |        1 |     97% |       104 |
| src/eigenkit/torch/layers/minmax.py                    |       39 |        0 |       10 |        0 |    100% |           |
| src/eigenkit/torch/layers/orthogonal\_qnn.py           |       58 |        1 |       10 |        0 |     99% |       195 |
| src/eigenkit/torch/layers/reupload.py                  |       29 |        0 |        2 |        0 |    100% |           |
| **TOTAL**                                              | **19206** |  **803** | **6784** |  **528** | **95%** |           |


## Setup coverage badge

Below are examples of the badges you can use in your main branch `README` file.

### Direct image

[![Coverage badge](https://raw.githubusercontent.com/eigenorbit/eigenkit/python-coverage-comment-action-data/badge.svg)](https://htmlpreview.github.io/?https://github.com/eigenorbit/eigenkit/blob/python-coverage-comment-action-data/htmlcov/index.html)

This is the one to use if your repository is private or if you don't want to customize anything.

### [Shields.io](https://shields.io) Json Endpoint

[![Coverage badge](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/eigenorbit/eigenkit/python-coverage-comment-action-data/endpoint.json)](https://htmlpreview.github.io/?https://github.com/eigenorbit/eigenkit/blob/python-coverage-comment-action-data/htmlcov/index.html)

Using this one will allow you to [customize](https://shields.io/endpoint) the look of your badge.
It won't work with private repositories. It won't be refreshed more than once per five minutes.

### [Shields.io](https://shields.io) Dynamic Badge

[![Coverage badge](https://img.shields.io/badge/dynamic/json?color=brightgreen&label=coverage&query=%24.message&url=https%3A%2F%2Fraw.githubusercontent.com%2Feigenorbit%2Feigenkit%2Fpython-coverage-comment-action-data%2Fendpoint.json)](https://htmlpreview.github.io/?https://github.com/eigenorbit/eigenkit/blob/python-coverage-comment-action-data/htmlcov/index.html)

This one will always be the same color. It won't work for private repos. I'm not even sure why we included it.

## What is that?

This branch is part of the
[python-coverage-comment-action](https://github.com/marketplace/actions/python-coverage-comment)
GitHub Action. All the files in this branch are automatically generated and may be
overwritten at any moment.