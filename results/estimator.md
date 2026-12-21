# Does the k-NN estimator explain the recall lost by OBRS?

Written by `python diagnostics.py --estimator`: EMA 0.9999, OBRS K = 10, seeds [0, 1, 2, 3, 4], 10000 images, k = 3. `radii_G`: same kept images, each with its distance to the k-th neighbour among plain images of G.

| space | recall_G | recall_OBRS | recall_OBRS_radii_G | radius_G | radius_OBRS |
|---|---|---|---|---|---|
| cnn | 0.729 ± 0.011 | 0.719 ± 0.016 | 0.724 ± 0.024 | 9.987 ± 0.178 | 9.822 ± 0.230 |

By seed:

| space | value | 0 | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|---|
| cnn | recall_G | 0.714 | 0.734 | 0.730 | 0.744 | 0.724 |
| cnn | recall_OBRS | 0.701 | 0.719 | 0.741 | 0.727 | 0.705 |
| cnn | recall_OBRS_radii_G | 0.712 | 0.732 | 0.761 | 0.703 | 0.710 |
| cnn | radius_G | 9.823 | 10.013 | 10.057 | 10.236 | 9.808 |
| cnn | radius_OBRS | 9.632 | 9.880 | 10.160 | 9.855 | 9.584 |
