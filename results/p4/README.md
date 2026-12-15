# Raw run outputs

The raw runs (one JSON, one `.meta.json` and one `.md` trace per run, about 200 MB) are not in this
repository, because they contain the tools' outputs for individual welds. They are available from
the corresponding authors on reasonable request, subject to approval by the data owners. Placed
here, the folder holds `P4_E0`, `P4_E0_RERUN`, `P4_E0_failed_infra`, `P4_E2`, `P4_F1`, `P4_E3`
and `P4_E4`. `P4_E0_failed_infra` and the `*.failed.json` files in `P4_F1` are the runs stopped by
infrastructure failures (a client timeout and a provider spending cap); they were rerun with the
same settings and are kept for transparency, not analysed.
