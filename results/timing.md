# Cost of the ablation

Measured on one node (`juliet3.cluster.local`), seed 0; generation on CPU, median of 3 runs. The constant c is calibrated once, not at each generation.

| | training (s / epoch) | calibration of c, once (s) | generation of 10 000 images (s) | draws of G |
|---|---|---|---|---|
| baseline | 4.22 | - | 18.2 | 10,000 |
| baseline + OBRS K = 2 | 4.22 | 7.1 | 23.9 | 19,881 |
| baseline + OBRS K = 5 | 4.22 | 7.3 | 33.3 | 49,505 |
| baseline + OBRS K = 10 | 4.22 | 7.3 | 20.3 | 99,010 |
| ema9999 | 4.95 | - | 23.7 | 10,000 |
| ema9999 + OBRS K = 2 | 4.95 | 13.8 | 21.8 | 20,080 |
| ema9999 + OBRS K = 5 | 4.95 | 7.5 | 19.8 | 49,751 |
| ema9999 + OBRS K = 10 | 4.95 | 7.5 | 20.9 | 100,000 |
