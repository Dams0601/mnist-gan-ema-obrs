# Does averaging explain the gain of the EMA?

Written by `python diagnostics.py --cause`: plain G, epoch 100, seeds [0, 1, 2].

| | FID cnn | P cnn | R cnn | FID inception | P inception | R inception |
|---|---|---|---|---|---|---|
| baseline | 77.092 ± 3.470 | 0.819 ± 0.006 | 0.666 ± 0.008 | 42.421 ± 1.262 | 0.371 ± 0.006 | 0.396 ± 0.019 |
| baseline, mean of epochs 80, 90, 100 | 67.382 ± 4.929 | 0.835 ± 0.009 | 0.709 ± 0.015 | 19.330 ± 0.590 | 0.551 ± 0.004 | 0.510 ± 0.007 |
| EMA 0.9999 | 66.101 ± 10.552 | 0.840 ± 0.006 | 0.726 ± 0.011 | 15.080 ± 0.618 | 0.589 ± 0.007 | 0.542 ± 0.008 |

### Mean change of the pixels between checkpoints 10 epochs apart, same z (epochs 60 to 100)

| | change |
|---|---|
| baseline | 0.1398 ± 0.0018 |
| EMA 0.9999 | 0.0652 ± 0.0001 |

The EMA moves less by construction: this table measures how much, it is not a proof of the cause.
