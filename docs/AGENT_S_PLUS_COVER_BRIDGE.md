# S+ two-cover switching pilot

Native C++ gate and native S+ execution; Python orchestrates episodes. The gate is a minimal empirical selector, not the existing lambda bridge architecture. Both coverings and the lambda structure are frozen. It selects once per episode, without environment labels, task reward, or supervised mapping targets.

Gate: track exponentially averaged per-bit Bernoulli prediction NLL for the selected covering only; rate 0.1. Select by softmax(-loss/0.05), with 0.1 uniform exploration. Predictions without feedback do not update the gate. Gate losses persist across switches.

Pilot artifacts: `/home/enluni/projects/static-agent-training/runs/agent-s-plus-cover-bridge-pilot-20261204-173852`. See REPORT.md for matched controls and limitations.
