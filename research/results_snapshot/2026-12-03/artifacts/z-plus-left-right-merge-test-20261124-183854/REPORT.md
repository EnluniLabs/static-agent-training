# Z+ left/right candidate merge assessment

Top three training-ranked candidates from each saved population were frozen and assessed.
Training continues independently. The run directories and original candidates were preserved.
Source generations (one-based): {'left': [87, 87, 87], 'right': [72, 72, 72]}

Each candidate received 32,800 native frozen episodes with identical tasks and replay seeds.
The assessment covers all nontrivial start/goal combinations. It includes training states.
Each goal is tested with a 12-action budget and 64-round limit.

| Candidate | Pairs | Mixed % | Short left % | Long left % | Short right % | Long right % | Gain over better parent, pp |
|---|---:|---:|---:|---:|---:|---:|---:|
| L1 | 7 | 20.280 | 48.647 | 29.187 | 3.056 | 0.012 |  |
| L2 | 13 | 20.518 | 50.930 | 27.759 | 3.128 | 0.000 |  |
| L3 | 4 | 19.814 | 51.691 | 23.990 | 3.273 | 0.000 |  |
| R1 | 10 | 22.076 | 5.217 | 0.000 | 65.483 | 17.081 |  |
| R2 | 10 | 21.482 | 4.855 | 0.000 | 62.512 | 18.079 |  |
| R3 | 7 | 22.012 | 4.867 | 0.000 | 64.565 | 18.116 |  |
| L1+R1 | 17 | 17.479 | 31.546 | 7.906 | 25.652 | 4.372 | -4.598 |
| L1+R2 | 17 | 19.329 | 35.966 | 10.148 | 26.775 | 3.953 | -2.152 |
| L1+R3 | 14 | 18.634 | 38.176 | 11.392 | 21.449 | 3.079 | -3.378 |
| L2+R1 | 20 | 17.780 | 35.773 | 6.835 | 24.191 | 3.842 | -4.296 |
| L2+R2 | 20 | 19.177 | 38.478 | 9.064 | 24.915 | 3.756 | -2.305 |
| L2+R3 | 17 | 19.381 | 41.099 | 13.510 | 20.072 | 2.401 | -2.631 |
| L3+R1 | 14 | 17.201 | 25.205 | 4.667 | 33.188 | 5.271 | -4.875 |
| L3+R2 | 14 | 18.829 | 29.360 | 6.096 | 34.022 | 5.333 | -2.652 |
| L3+R3 | 11 | 18.299 | 32.174 | 6.736 | 29.493 | 4.298 | -3.713 |

These candidates are correlated descendants from two individual evolutionary runs.
The best result is selected from nine tested combinations. This assessment does not establish general merge benefits.