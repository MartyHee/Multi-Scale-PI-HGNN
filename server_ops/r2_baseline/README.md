# R2 round-1 server operations

All formal work is run by the user on the server. Local preparation is in
`S1/docs/research_reset_20261209/baseline_round1_r2/`.

Scripts:

- `env/pi_hgnn_check.sh` — environment/GPU visibility.
- `preflight.sh` — read-only server preflight (requires one visible physical GPU).
- `run_first.sh` — MLP C1 seed17 on physical GPU 0.
- `launch_wave.py` — queue for physical GPU 0–6; skips completed runs; GPU0 C1→C2.
- `run_ridge.sh` — CPU Ridge+POD C1–C4.
- `monitor.sh` / `monitor.py` — status and GPU table.
- `select_configs.sh` — freeze seed17 winners after all four configs complete.
- `make_seed_tasks.sh` — generate seed18/19 tasks from a FROZEN selection.
- `resume.sh` — identity-checked resume from `last.pt`.
- `collect_results.sh` — temp package -> SHA/identity verification -> atomic publish.
- `benchmark_rehearsal.sh` — validation-only rehearsal; never opens test roles.

See `S1/docs/research_reset_20261209/baseline_round1_r2/server_commands.md` for
the full sequence and the manual data-subset upload command.
