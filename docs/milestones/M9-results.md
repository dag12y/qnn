# M9 · Numerical appendix

Read the [study and derivations](M9.md) alongside these CPU results. The 45 saved [M8 runs](M8-results.md) supply the comparison data. Every standard group uses seeds 7, 19 and 42. The ± values are descriptive standard deviations with divisor three. For the classical reference the same seeds select the data and splits. Times are seconds.

## Saved M8 scores

Test gap means held-out MSE minus weighted sphere MSE. Coefficient error is the Euclidean distance in the five degree-two coefficients. The angle scores use M8's primary grid. Quantum and classical counts refer to independent trainable slots, including slots with zero derivative. Training rows include the two shifts per quantum slot and exclude scoring. Fit time includes train and validation passes.

| Target | Model | Test MSE | Sphere MSE | Test gap | Coefficient error | Q / C | Training rows | Fit (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Zonal | single | 0.57273 ± 0.2 | 0.53333 ± 1.57e-16 | 0.039399 ± 0.2 | 1.5853 ± 2.87e-16 | 3 / 0 | 5880 | 0.61226 ± 0.0338 |
| Zonal | double | 0.052087 ± 0.00538 | 0.060248 ± 0.00129 | -0.008161 ± 0.00533 | 0.82888 ± 0.0276 | 6 / 0 | 10920 | 1.679 ± 0.108 |
| Zonal | angle | 0.26242 ± 0.0663 | 0.23055 ± 0.025 | 0.031863 ± 0.0711 | 1.662 ± 0.0795 | 6 / 0 | 10920 | 1.54 ± 0.108 |
| Zonal | joint | 1.3208e-05 ± 6.94e-06 | 2.0414e-05 ± 1.13e-05 | -7.2066e-06 ± 4.82e-06 | 0.013824 ± 0.00528 | 6 / 10 | 10920 | 4.9712 ± 0.275 |
| Zonal | fixed | 6.6689e-06 ± 4.35e-06 | 5.8173e-06 ± 4.01e-06 | 8.5159e-07 ± 6.9e-07 | 0.0074536 ± 0.00307 | 0 / 10 | 840 | 0.47521 ± 0.00858 |
| Non-zonal | single | 0.55555 ± 0.0649 | 0.6 ± 1.57e-16 | -0.044449 ± 0.0649 | 1.8306 ± 0 | 3 / 0 | 5880 | 0.603 ± 0.0456 |
| Non-zonal | double | 0.058515 ± 0.0125 | 0.067695 ± 0.00101 | -0.0091806 ± 0.0133 | 0.91823 ± 0.0024 | 6 / 0 | 10920 | 1.721 ± 0.126 |
| Non-zonal | angle | 0.23494 ± 0.0481 | 0.26797 ± 0.0013 | -0.033026 ± 0.0493 | 1.8329 ± 0.00199 | 6 / 0 | 10920 | 1.4733 ± 0.077 |
| Non-zonal | joint | 1.0082e-05 ± 9.64e-06 | 9.4115e-06 ± 8.31e-06 | 6.7068e-07 ± 1.87e-06 | 0.0095442 ± 0.00485 | 6 / 10 | 10920 | 5.3941 ± 0.824 |
| Non-zonal | fixed | 8.6035e-06 ± 2.06e-06 | 8.34e-06 ± 2.66e-06 | 2.635e-07 ± 1.68e-06 | 0.0082207 ± 0.000905 | 0 / 10 | 840 | 0.4427 ± 0.0426 |
| Mixed | single | 0.46256 ± 0.198 | 0.44076 ± 1.2e-16 | 0.021801 ± 0.198 | 1.1619 ± 2.56e-16 | 3 / 0 | 5880 | 0.56285 ± 0.0296 |
| Mixed | double | 0.0089269 ± 0.00146 | 0.0088817 ± 0.00131 | 4.5189e-05 ± 0.000322 | 0.27498 ± 0.00567 | 6 / 0 | 10920 | 1.5589 ± 0.0664 |
| Mixed | angle | 0.078335 ± 0.0285 | 0.091525 ± 0.005 | -0.01319 ± 0.0251 | 0.99723 ± 0.0108 | 6 / 0 | 10920 | 1.3689 ± 0.112 |
| Mixed | joint | 3.6255e-06 ± 1.16e-06 | 3.9772e-06 ± 7.25e-07 | -3.5163e-07 ± 1.31e-06 | 0.0060636 ± 0.000879 | 6 / 10 | 10920 | 4.9141 ± 0.186 |
| Mixed | fixed | 4.4281e-06 ± 1.07e-06 | 4.2384e-06 ± 9e-07 | 1.897e-07 ± 6.91e-07 | 0.0058902 ± 0.000538 | 0 / 10 | 840 | 0.51353 ± 0.0614 |

## Paired differences

Each entry subtracts the second model from the first on the same target, points and split. Negative error differences favour the first. The middle columns are individual sphere MSE differences. All ten architecture pairs per target, the individual test differences and associated costs are in `m8.json`.

| Target | Pair | 7 | 19 | 42 | Sphere Δ | Test MSE Δ | Coefficient error Δ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Zonal | single-double | 0.474832 | 0.472648 | 0.471775 | 0.47309 ± 0.00129 | 0.52064 ± 0.196 | 0.75645 ± 0.0276 |
| Zonal | double-angle | -0.149793 | -0.204847 | -0.156276 | -0.17031 ± 0.0246 | -0.21033 ± 0.0692 | -0.83316 ± 0.0957 |
| Zonal | double-joint | 0.0584744 | 0.0606556 | 0.0615537 | 0.060228 ± 0.00129 | 0.052074 ± 0.00539 | 0.81506 ± 0.0328 |
| Zonal | joint-fixed | 2.40641e-05 | 1.82734e-05 | 1.4538e-06 | 1.4597e-05 ± 9.59e-06 | 6.5389e-06 ± 4.09e-06 | 0.0063707 ± 0.00446 |
| Non-zonal | single-double | 0.533088 | 0.532945 | 0.530882 | 0.5323 ± 0.00101 | 0.49704 ± 0.0546 | 0.91235 ± 0.0024 |
| Non-zonal | double-angle | -0.199881 | -0.20027 | -0.200662 | -0.20027 ± 0.000319 | -0.17643 ± 0.0361 | -0.91468 ± 0.000767 |
| Non-zonal | double-joint | 0.0669106 | 0.0670342 | 0.0691126 | 0.067686 ± 0.00101 | 0.058505 ± 0.0125 | 0.90869 ± 0.00582 |
| Non-zonal | joint-fixed | -8.19442e-06 | 1.63746e-05 | -4.96585e-06 | 1.0715e-06 ± 1.09e-05 | 1.4786e-06 ± 1.14e-05 | 0.0013235 ± 0.00575 |
| Mixed | single-double | 0.432511 | 0.430053 | 0.43308 | 0.43188 ± 0.00131 | 0.45364 ± 0.199 | 0.88692 ± 0.00567 |
| Mixed | double-angle | -0.0786049 | -0.0877507 | -0.0815751 | -0.082644 ± 0.00381 | -0.069408 ± 0.027 | -0.72225 ± 0.0153 |
| Mixed | double-joint | 0.00824738 | 0.0107072 | 0.00767863 | 0.0088777 ± 0.00131 | 0.0089233 ± 0.00146 | 0.26891 ± 0.00629 |
| Mixed | joint-fixed | -1.00968e-06 | -9.72035e-08 | 3.23228e-07 | -2.6122e-07 ± 5.56e-07 | -8.0254e-07 ± 1.52e-07 | 0.00017341 ± 0.000343 |

## Approximation floors and excess

Each cell under a seed is observed sphere MSE minus the analytical minimum for that one-layer family. Signs near machine precision are retained. No one-layer bound is subtracted from deeper two-copy scores.

| Target | Model | Floor | 7 excess | 19 excess | 42 excess | Mean excess ± SD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Zonal | single | 0.533333 | 9.99201e-16 | 7.77156e-16 | 1.11022e-15 | 9.6219e-16 ± 1.38e-16 |
| Zonal | double | 0.0583333 | 0.000167986 | 0.00235201 | 0.00322497 | 0.001915 ± 0.00129 |
| Non-zonal | single | 0.6 | -1.11022e-16 | -2.22045e-16 | 1.11022e-16 | -7.4015e-17 ± 1.38e-16 |
| Non-zonal | double | 0.0666667 | 0.000245733 | 0.000388539 | 0.00245147 | 0.0010286 ± 0.00101 |
| Mixed | single | 0.440763 | 4.996e-16 | 2.22045e-16 | 3.33067e-16 | 3.5157e-16 ± 1.14e-16 |
| Mixed | double | 0.00736852 | 0.000883123 | 0.0033417 | 0.0003148 | 0.0015132 ± 0.00131 |

## Zonal fits

The first six configurations compare depths. The last three use one layer and two copies. Normal depth-one runs are reused. Every row had 105 optimizer updates. Initial norm uses a separate full training pass. Mean norm averages 105 pre-update minibatch norms. Training rows are the cost of the underlying fit even for the six historical fits. The extra diagnostic and scoring costs are itemized in [M9](M9.md).

| Configuration | Seed | Selected epoch | Q | Test RMSE | Sphere MSE | Degree 1 power | Degree 2 power | Initial norm | Mean norm | Training rows | Fit (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| single-1 | 7 | 0 | 3 | 0.885673 | 0.533333 | 4.18879 | 1.37473e-31 | 0.0915851 | 0.242967 | 5880 | 0.583 |
| single-1 | 19 | 0 | 3 | 0.552577 | 0.533333 | 4.18879 | 3.18307e-31 | 0.117061 | 0.294494 | 5880 | 0.660 |
| single-1 | 42 | 10 | 3 | 0.792741 | 0.533333 | 4.18879 | 2.22146e-31 | 0.0355482 | 0.271151 | 5880 | 0.594 |
| single-2 | 7 | 5 | 6 | 0.898242 | 0.533333 | 4.18879 | 2.91097e-31 | 0.075356 | 0.351411 | 10920 | 1.151 |
| single-2 | 19 | 10 | 6 | 0.796941 | 0.533333 | 4.18879 | 9.61557e-32 | 0.233173 | 0.333731 | 10920 | 1.181 |
| single-2 | 42 | 4 | 6 | 0.796374 | 0.533333 | 4.18879 | 2.41539e-31 | 0.0779831 | 0.37962 | 10920 | 1.051 |
| single-3 | 7 | 4 | 9 | 0.889803 | 0.533333 | 4.18879 | 1.23097e-31 | 0.256727 | 0.436925 | 15960 | 1.774 |
| single-3 | 19 | 1 | 9 | 0.91389 | 0.533333 | 4.18879 | 2.77633e-31 | 0.271737 | 0.41026 | 15960 | 1.984 |
| single-3 | 42 | 3 | 9 | 0.779653 | 0.533333 | 4.18879 | 2.319e-31 | 0.210145 | 0.45627 | 15960 | 1.663 |
| double-1 | 7 | 14 | 6 | 0.230218 | 0.0585013 | 2.98013e-32 | 0.85437 | 0.189942 | 0.0880934 | 10920 | 1.544 |
| double-1 | 19 | 9 | 6 | 0.212343 | 0.0606853 | 2.60845e-32 | 0.858646 | 0.15446 | 0.0806656 | 10920 | 1.809 |
| double-1 | 42 | 14 | 6 | 0.241189 | 0.0615583 | 1.83485e-32 | 0.841834 | 0.212554 | 0.0856969 | 10920 | 1.684 |
| double-2 | 7 | 9 | 12 | 0.224091 | 0.0627019 | 0.0164101 | 0.848536 | 0.300369 | 0.288506 | 21000 | 3.469 |
| double-2 | 19 | 15 | 12 | 0.282872 | 0.0650541 | 0.0267556 | 0.843596 | 0.31012 | 0.245063 | 21000 | 3.711 |
| double-2 | 42 | 14 | 12 | 0.224605 | 0.0625399 | 0.0137283 | 0.839806 | 0.372228 | 0.241579 | 21000 | 3.609 |
| double-3 | 7 | 3 | 18 | 0.300882 | 0.0629544 | 0.00572066 | 0.839795 | 0.585428 | 0.19443 | 31080 | 6.639 |
| double-3 | 19 | 3 | 18 | 0.198454 | 0.0602106 | 0.00104614 | 0.851458 | 0.45947 | 0.220758 | 31080 | 6.942 |
| double-3 | 42 | 7 | 18 | 0.229481 | 0.0636598 | 0.0176986 | 0.837734 | 0.356261 | 0.166914 | 31080 | 6.483 |
| zeros | 7 | 9 | 6 | 0.299266 | 0.141439 | 1.09362e-31 | 1.11701 | 0.0701844 | 0.0895844 | 10920 | 1.724 |
| zeros | 19 | 4 | 6 | 0.369165 | 0.134892 | 1.90955e-31 | 1.11701 | 0.0173609 | 0.0856269 | 10920 | 1.481 |
| zeros | 42 | 11 | 6 | 0.356044 | 0.133458 | 6.47045e-32 | 1.11701 | 0.0236188 | 0.108056 | 10920 | 1.588 |
| small | 7 | 14 | 6 | 0.231363 | 0.058483 | 6.29003e-32 | 0.853845 | 0.0656485 | 0.0920155 | 10920 | 1.706 |
| small | 19 | 5 | 6 | 0.24473 | 0.0673265 | 2.37026e-32 | 0.838192 | 0.0135191 | 0.0806466 | 10920 | 1.475 |
| small | 42 | 14 | 6 | 0.242219 | 0.0610449 | 1.66111e-32 | 0.842816 | 0.0266217 | 0.0961029 | 10920 | 1.639 |
| uniform | 7 | 7 | 6 | 0.218914 | 0.064395 | 1.16218e-32 | 0.864489 | 0.203088 | 0.1173 | 10920 | 1.485 |
| uniform | 19 | 7 | 6 | 0.253351 | 0.0594334 | 8.8805e-33 | 0.856058 | 0.301548 | 0.119095 | 10920 | 1.461 |
| uniform | 42 | 14 | 6 | 0.242493 | 0.0608347 | 4.51029e-32 | 0.843619 | 0.134862 | 0.144344 | 10920 | 1.588 |

### Across seeds

| Configuration | Test RMSE | Sphere MSE | Degree 2 power | Mean norm | Fit (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| single-1 | 0.74366 ± 0.14 | 0.53333 ± 1.57e-16 | 2.2598e-31 ± 7.39e-32 | 0.26954 ± 0.0211 | 0.61226 ± 0.0338 |
| single-2 | 0.83052 ± 0.0479 | 0.53333 ± 1.57e-16 | 2.096e-31 ± 8.27e-32 | 0.35492 ± 0.0189 | 1.1276 ± 0.0552 |
| single-3 | 0.86112 ± 0.0584 | 0.53333 ± 2.31e-16 | 2.1088e-31 ± 6.48e-32 | 0.43449 ± 0.0189 | 1.807 ± 0.133 |
| double-1 | 0.22792 ± 0.0119 | 0.060248 ± 0.00129 | 0.85162 ± 0.00713 | 0.084819 ± 0.0031 | 1.679 ± 0.108 |
| double-2 | 0.24386 ± 0.0276 | 0.063432 ± 0.00115 | 0.84398 ± 0.00357 | 0.25838 ± 0.0213 | 3.5964 ± 0.0991 |
| double-3 | 0.24294 ± 0.0429 | 0.062275 ± 0.00149 | 0.843 ± 0.00604 | 0.19403 ± 0.022 | 6.6877 ± 0.191 |
| zeros | 0.34149 ± 0.0303 | 0.1366 ± 0.00347 | 1.117 ± 2.27e-15 | 0.094422 ± 0.00977 | 1.5977 ± 0.0992 |
| small | 0.23944 ± 0.0058 | 0.062285 ± 0.00372 | 0.84495 ± 0.00657 | 0.089588 ± 0.00654 | 1.6069 ± 0.0971 |
| uniform | 0.23825 ± 0.0144 | 0.061554 ± 0.00209 | 0.85472 ± 0.00857 | 0.12691 ± 0.0123 | 1.5113 ± 0.055 |

### Initialization and selection

Initial training MSE, validation MSE at the last epoch and the validation-selected epoch are distinct. Test RMSE above always uses the selected model. Gradient entries below are absolute derivatives of the initial full training MSE in wire-major order. The final RZ on each wire commutes with the effective measurement.

| Init | Seed | Start train | Last val | Selected val | RX₀ | RY₀ | RZ₀ | RX₁ | RY₁ | RZ₁ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| zeros | 7 | 0.147373 | 0.0932731 | 0.0876196 | 0.0323417 | 0.0376422 | 4.48789e-19 | 0.0323417 | 0.0376422 | 4.5512e-20 |
| small | 7 | 0.146734 | 0.0563109 | 0.0516858 | 0.0332462 | 0.0363497 | 1.95503e-18 | 0.0272222 | 0.0337946 | 0 |
| uniform | 7 | 0.319215 | 0.0790288 | 0.0603013 | 0.0447992 | 0.13234 | 2.35994e-18 | 0.0658212 | 0.131877 | 2.90705e-17 |
| zeros | 19 | 0.136123 | 0.168284 | 0.16728 | 0.0120504 | 0.00234264 | 1.61776e-18 | 0.0120504 | 0.00234264 | 1.04195e-18 |
| small | 19 | 0.135846 | 0.062245 | 0.0560026 | 0.00923229 | 0.00379661 | 6.72775e-19 | 0.00686135 | 0.00600324 | 0 |
| uniform | 19 | 0.377682 | 0.0764613 | 0.064766 | 0.058053 | 0.226785 | 1.54316e-17 | 0.0390177 | 0.18603 | 3.11521e-17 |
| zeros | 42 | 0.146698 | 0.149493 | 0.145019 | 0.00618016 | 0.0155155 | 7.37364e-19 | 0.00618016 | 0.0155155 | 1.35591e-18 |
| small | 42 | 0.146829 | 0.0701454 | 0.0694399 | 0.00966854 | 0.0159689 | 1.46909e-17 | 0.00428822 | 0.018489 | 2.32286e-18 |
| uniform | 42 | 0.326259 | 0.069336 | 0.0693308 | 0.108227 | 0.0522198 | 2.92167e-17 | 0.0475342 | 0.038578 | 2.75765e-18 |

## Least squares on training harmonics

Each solve used 56 rows and five basis columns. Validation and test columns are MSE on the remaining disjoint splits. The coefficient distance below compares the direct fitted vector with the known generator. The JSON also includes the error after projection back from grid predictions. Floating-point rounding can differ between the two routes.

| Target | Seed | Train | Validation | Test | Test RMSE | Sphere MSE | Coefficient error | Solve (µs) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Zonal | 7 | 7.82775e-32 | 9.76018e-32 | 3.41411e-32 | 1.84773e-16 | 6.18446e-32 | 8.78104e-16 | 137.4 |
| Zonal | 19 | 2.58293e-31 | 2.42616e-31 | 4.70509e-31 | 6.85936e-16 | 3.18949e-31 | 1.99587e-15 | 145.1 |
| Zonal | 42 | 7.67634e-32 | 7.37634e-32 | 8.10822e-32 | 2.84749e-16 | 7.2499e-32 | 9.44805e-16 | 95.9 |
| Non-zonal | 7 | 1.11605e-31 | 1.16471e-31 | 1.11746e-31 | 3.34284e-16 | 8.6784e-32 | 1.04229e-15 | 82.4 |
| Non-zonal | 19 | 6.96948e-31 | 1.02586e-30 | 1.48984e-30 | 1.22059e-15 | 1.37918e-30 | 4.16552e-15 | 111.2 |
| Non-zonal | 42 | 2.46302e-31 | 2.69855e-31 | 2.26168e-31 | 4.75572e-16 | 2.27201e-31 | 1.6885e-15 | 99.6 |
| Mixed | 7 | 2.04916e-32 | 1.76152e-32 | 1.14914e-32 | 1.07198e-16 | 1.68108e-32 | 4.47545e-16 | 87.7 |
| Mixed | 19 | 4.84936e-31 | 7.07795e-31 | 1.0523e-30 | 1.02582e-15 | 8.47983e-31 | 3.25439e-15 | 111.5 |
| Mixed | 42 | 9.79469e-32 | 9.98203e-32 | 1.29253e-31 | 3.59518e-16 | 8.9569e-32 | 1.05325e-15 | 86.2 |

| Target | Validation MSE | Test MSE | Test RMSE | Sphere MSE |
| --- | ---: | ---: | ---: | ---: |
| Zonal | 1.3799e-31 ± 7.46e-32 | 1.9524e-31 ± 1.96e-31 | 3.8515e-16 ± 2.17e-16 | 1.511e-31 ± 1.19e-31 |
| Non-zonal | 4.7073e-31 ± 3.98e-31 | 6.0925e-31 ± 6.24e-31 | 6.7681e-16 ± 3.89e-16 | 5.6439e-31 ± 5.79e-31 |
| Mixed | 2.7508e-31 ± 3.08e-31 | 3.9768e-31 ± 4.65e-31 | 4.9751e-16 ± 3.88e-16 | 3.1812e-31 ± 3.76e-31 |
