# Fixed2 coralligenous test embedding export

Upload this complete folder as BT_test_411_fixed2 directly inside
/bettik/PROJECTS/pr-qiepb/lampertl/BT_ordination_eDNA on the server.

This exports exactly the same28 coralligenous sample IDs for each of the four
fixed2 encoders. It performs no encoder or classifier training and uses no labels.
The already completed fixed2 checkpoints must remain at:

    runs_bt_final_411_fixed2/fold_01/seed_0/final.ckpt

and the corresponding fold_02, fold_03 and fold_04 paths. The original config.json,
sample_roles.csv and training_complete.json must remain beside each checkpoint.

## Submit all four jobs

```bash
cd /bettik/PROJECTS/pr-qiepb/lampertl/BT_ordination_eDNA/BT_test_411_fixed2
chmod +x submit_all.sh run_test_fold*.sh
./submit_all.sh
```

This submits four independent jobs: one GPU,24 hours, project pr-qiepb, conda
zioboia. OAR determines actual start times. Fold numbers are written directly
inside their SH files. To submit an individual job instead, use:

```bash
oarsub -S ./run_test_fold01.sh
```

Do not submit both all jobs and those same individual jobs. No server job is
submitted by preparing or verifying this bundle locally.

## Outputs

The server output root is:

    /bettik/PROJECTS/pr-qiepb/lampertl/BT_ordination_eDNA/test_embeddings_411_fixed2

For each fold, the unified files are:

    fold_01/embeddings/embeddings_preprojector_256D.csv
    fold_01/embeddings/embeddings_projector_64D.csv
    fold_01/embeddings/embedding_qc.csv
    fold_01/embeddings/export_protocol.json
    fold_01/embeddings/manifest.json

Each CSV contains28 test samples, role=test. Mean and SD are exported; local
classification uses the256D means and frozen classifiers/scalers. Download all
four fold folders after completion. The _samples cache can stay on the server;
the unified CSVs and manifests are sufficient for local classification.

## Identity and resume

The driver verifies fixed views, exactly two completed epochs, seed0, the411
training/development role assignments, and checkpoint/config hashes against the
already classified development exports shipped in development_exports.json.
It also checks numerical generator and current model/representation/sequence-
mapper source hashes. A different checkpoint is rejected before inference.

Inference, validation and raw reads are staged on /var/tmp, one raw sample at a
time. Transfers to shared storage use retries and hash checks. Per-sample output
is cached. Relaunch the same SH to resume; completed exports are verified and
skipped. A folder containing only _samples has not completed its unified export.
24 hours is the requested walltime, not a guarantee of runtime.

The OAR .out file prints local logs and the final copy destination:

    BT_test_411_fixed2/job_logs/JOBID-test-411-fold01-fixed2/train.out
    BT_test_411_fixed2/job_logs/JOBID-test-411-fold01-fixed2/train.err

Export progress is in test_embeddings_411_fixed2/fold_01/progress.json (and
other folds). Logs are copied on exit; forced kill/node failure can interrupt
copying. The bundle contains no local classification command: classification
will use the frozen models in inner_duration_fixed2_411 after the exports return.

verification.json describes synthetic wrapper/routing tests; real GPU inference
on the28 samples has not been run locally. Numerical inference and I/O helpers
are copied unchanged from the tested fixed2 export bundle.
