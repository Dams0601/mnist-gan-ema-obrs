# Targeted checks of the EMA

Written by `python diagnostics.py`: mean ± std over seeds [0, 1, 2], 10000 images against MNIST test, k = 3. MNIST train is one set, so its ± is 0.

### Pixel noise and FID, with and without a 3 x 3 median filter

| | pixel noise | FID cnn | P cnn | R cnn | FID inception | P inception | R inception |
|---|---|---|---|---|---|---|---|
| MNIST test | 0.0137 ± 0.0000 |
| MNIST train | 0.0142 ± 0.0000 | 3.8 ± 0.0 | 0.853 ± 0.000 | 0.866 ± 0.000 | 1.8 ± 0.0 | 0.796 ± 0.000 | 0.787 ± 0.000 |
| MNIST train + median | 0.0068 ± 0.0000 | 31.6 ± 0.0 | 0.907 ± 0.000 | 0.680 ± 0.000 | 23.7 ± 0.0 | 0.616 ± 0.000 | 0.525 ± 0.000 |
| baseline | 0.0155 ± 0.0003 | 77.1 ± 3.5 | 0.819 ± 0.006 | 0.666 ± 0.008 | 42.4 ± 1.3 | 0.371 ± 0.006 | 0.396 ± 0.019 |
| baseline + median | 0.0065 ± 0.0001 | 107.9 ± 3.4 | 0.845 ± 0.006 | 0.527 ± 0.005 | 45.5 ± 2.0 | 0.476 ± 0.015 | 0.349 ± 0.013 |
| EMA | 0.0105 ± 0.0001 | 66.1 ± 10.6 | 0.840 ± 0.006 | 0.726 ± 0.011 | 15.1 ± 0.6 | 0.589 ± 0.007 | 0.542 ± 0.008 |
| EMA + median | 0.0054 ± 0.0000 | 88.0 ± 9.8 | 0.879 ± 0.003 | 0.568 ± 0.012 | 35.2 ± 0.6 | 0.498 ± 0.004 | 0.315 ± 0.001 |

### Quality of r_hat: the same D on G and on its average

| | E[r_hat] (1 for the true ratio) | ESS |
|---|---|---|
| baseline | 1.241 ± 0.307 | 0.029 ± 0.011 |
| EMA | 1.268 ± 0.238 | 0.032 ± 0.005 |
