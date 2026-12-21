# Sanity checks of the judge (cnn space), against MNIST test

| images | k | FID | precision | recall | class KL |
|---|---|---|---|---|---|
| train (draw A) | 3 | 2.63 | 0.854 | 0.883 | 0.002 |
| train (draw A) | 5 | 2.63 | 0.930 | 0.943 | 0.002 |
| train (draw A) | 10 | 2.63 | 0.977 | 0.983 | 0.002 |
| train (draw B) | 3 | 2.39 | 0.848 | 0.878 | 0.001 |
| train (draw B) | 5 | 2.39 | 0.927 | 0.943 | 0.001 |
| train (draw B) | 10 | 2.39 | 0.976 | 0.982 | 0.001 |
| digits 0-4 | 3 | 263.77 | 0.850 | 0.481 | 0.677 |
| noise sigma=0.1 | 3 | 32.05 | 0.897 | 0.570 | 0.002 |
| noise sigma=0.3 | 3 | 391.78 | 0.878 | 0.009 | 0.024 |
| noise sigma=0.5 | 3 | 749.37 | 0.838 | 0.000 | 0.840 |
