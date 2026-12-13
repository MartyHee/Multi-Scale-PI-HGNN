# R2 round-1 configs

`round1_r2.yaml` is the single source of truth. Each of MLP / LinearNO /
Ridge+POD declares exactly C1–C4. `src.r2_baseline.config` resolves the
config, merges the training block, and computes a canonical SHA256 over
`{model, config_id, arch, training}`. Task files freeze that hash; the trainer
refuses a task if the current config no longer matches.

C1 is the existing implementation default; C2 is the capacity/cost lower
bound; C3 is the capacity upper bound; C4 is an intermediate width/regularizer
(MLP/LinearNO) or the second rank/alpha cell (Ridge+POD). See the docs report
for the rationale and parameter counts.
