# Z+ left/right candidate merge assessment

Top three training-ranked candidates from each saved population were frozen and assessed.
Training continues independently. The run directories and original candidates were preserved.
Source generations (one-based): {'left': [189, 189, 189], 'right': [176, 176, 176]}

Each candidate received 32,800 native frozen episodes with identical tasks and replay seeds.
The assessment covers all nontrivial start/goal combinations. It includes training states.
Each goal is tested with a 12-action budget and 64-round limit.

| Candidate | Pairs | Mixed % | Short left % | Long left % | Short right % | Long right % | Gain over better parent, pp |
|---|---:|---:|---:|---:|---:|---:|---:|
| L1 | 5 | 23.405 | 74.408 | 16.897 | 1.739 | 0.000 |  |
| L2 | 5 | 23.274 | 71.534 | 19.323 | 1.715 | 0.000 |  |
| L3 | 5 | 23.201 | 71.775 | 19.126 | 1.377 | 0.000 |  |
| R1 | 13 | 24.701 | 0.713 | 0.000 | 91.957 | 5.283 |  |
| R2 | 17 | 24.634 | 1.836 | 0.000 | 91.280 | 4.557 |  |
| R3 | 17 | 24.634 | 1.836 | 0.000 | 91.280 | 4.557 |  |
| L1+R1 | 18 | 21.863 | 4.964 | 0.025 | 77.440 | 4.261 | -2.838 |
| L1+R2 | 22 | 23.345 | 14.541 | 0.665 | 74.324 | 3.017 | -1.290 |
| L1+R3 | 22 | 23.345 | 14.541 | 0.665 | 74.324 | 3.017 | -1.290 |
| L2+R1 | 18 | 22.463 | 2.899 | 0.012 | 81.365 | 4.803 | -2.238 |
| L2+R2 | 22 | 23.573 | 9.674 | 0.259 | 79.287 | 4.249 | -1.061 |
| L2+R3 | 22 | 23.573 | 9.674 | 0.259 | 79.287 | 4.249 | -1.061 |
| L3+R1 | 18 | 22.662 | 3.237 | 0.000 | 81.570 | 5.062 | -2.040 |
| L3+R2 | 22 | 23.238 | 8.792 | 0.209 | 79.324 | 3.805 | -1.396 |
| L3+R3 | 22 | 23.238 | 8.792 | 0.209 | 79.324 | 3.805 | -1.396 |

These candidates are correlated descendants from two individual evolutionary runs.
The best result is selected from nine tested combinations. This assessment does not establish general merge benefits.