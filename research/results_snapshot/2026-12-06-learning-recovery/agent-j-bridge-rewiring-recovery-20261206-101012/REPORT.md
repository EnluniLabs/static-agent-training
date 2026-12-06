# Agent J bridge: rewiring and recovery

{
  "status": "completed",
  "baseline": {
    "original": {
      "left": 0.7295121951219512,
      "right": 0.49634146341463414,
      "mixed": 0.6129268292682927
    },
    "rewired": {
      "left": 0.29536585365853657,
      "right": 0.10170731707317072,
      "mixed": 0.19853658536585364
    }
  },
  "after_rewiring": {
    "phase": "rewired",
    "episodes": 100000,
    "scores": {
      "original": {
        "left": 0.4631707317073171,
        "right": 0.1402439024390244,
        "mixed": 0.3017073170731708
      },
      "rewired": {
        "left": 0.3675609756097561,
        "right": 0.02975609756097561,
        "mixed": 0.19865853658536586
      }
    },
    "original_change_pp": -31.12195121951219
  },
  "final": {
    "phase": "recovery",
    "episodes": 100000,
    "scores": {
      "original": {
        "left": 0.0773170731707317,
        "right": 0.20341463414634145,
        "mixed": 0.14036585365853657
      },
      "rewired": {
        "left": 0.27170731707317075,
        "right": 0.12097560975609756,
        "mixed": 0.19634146341463415
      }
    },
    "original_change_pp": -47.256097560975604
  },
  "first_sampled_exact_recovery": null,
  "first_sampled_within_one_pp": null,
  "source_unchanged": true,
  "structure_and_noninput_weights_unchanged": true
}

Recovery times are checkpoint-resolution observations, not exact first-passage times. Evaluations use frozen mappings and fixed replay seeds. Local input learning only; no global operator, evolution, or oracle map.
