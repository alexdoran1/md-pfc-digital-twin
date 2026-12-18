# Code and data for: A digital twin approach to model cognitive thalamocortical dynamics and optimize thalamic DBS

Simulation code, 29 trained network checkpoints, evaluation scripts and figure source data for the paper. This is the sealed review package of 26 Nov 2026. For publication, comments that recorded internal figure feedback were removed from ten scripts, and `SHA256SUMS` was regenerated; `RELEASE_MANIFEST.tsv` keeps the hashes of the sealed package.

## Figures

Create the verified CPU environment with `conda env create -f environment.yml` and activate `paper1-release`. Run `./reproduce-figure.sh 1 path/to/outputs`; use 2–6 for the other main figures, `rest-rates` for S01, `s2`–`s5` for S02–S05 `signatures` for S06, and `s7` for S07. Each render takes seconds on workpc and writes PNG, PDF and a JSON data/source record. Set `PAPER1_FONT_DIR` to the directory with the archived `arial.ttf` and `arialbd.ttf` for figures 3–6. Their expected SHA-256s are `edfbd22a3d088fc2f5d7c79b8c9c732df6dc878a60f0a80be0f92a3c7a634404` and `4d59199834e7439c67ea4949407639961060b21b173833f566eb60ac6fd8f5af`. Private workpc reference: `/var/tmp/alexdoran_figpolish_20261126/fp_fonts`. Provide your own authorised copies of the fonts.

## Run one checkpoint on CPU

Use a Linux Python environment with the numerical dependencies in `environment.yml`, plus Torch and Norse. The tested combination was Python 3.9.23, Torch 2.7.1+cu118 in CPU mode and Norse 1.1.0. The smoke check takes one trained checkpoint through generated task inputs, model inference and recorded trial scores. It needs no archived simulator or saved captures.

Run from the package root in Bash.

```bash
work=$(mktemp -d)
cell=20261006_182115_G3_s1001
mkdir -p "$work/checkpoints"
cp -R "data/checkpoints/$cell" "$work/checkpoints/"
env CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  PYTHONDONTWRITEBYTECODE=1 python model/scripts/CODE/train.py \
  --mode volatile_4afc --eval_only --device cpu --seed 1001 \
  --resume "$work/checkpoints/$cell/checkpoint_E13.pt" --save_dir "$work/outputs" \
  --audit_rule_switch --audit_block_len 2 --audit_n_blocks 2 --audit_batch_size 4
find "$work/checkpoints/rule_switch_audit" -name rule_switch.npz
```

The command writes 16 trial records, a summary and checkpoint provenance in the temporary directory. Keep `--save_dir` and omit `--run_name` so the existing launcher writes outside the package. This run checks installation and execution. The paper's cohort and stimulation checks use the archived input sets described below.

## Tables

Run `python scripts/connectivity/summ.py` for the model column of Table 1 (all six archived paired connectivity estimates). Its parent `fc.py` regenerates those estimates from the archived E and PV spikes. Run `python scripts/table2.py` to recover the recorded G3 training settings and 25-network CV2 results in Methods Table 2. Checkpoint hashes and receipt lineages for the other records are in the inventory.

## Archived scoring

From this directory, set `PAPER1_GAIN_ARCHIVE` to the folder containing the original `abs130_*` and `hold_*` captures. Run `python scripts/gain957/score_remaining.py check-pilot s1001` for the archived gain-loss and intact clock-free arms and the cue-weighted gain hold. Run `python scripts/gain957/score_remaining.py clock output.json` or `hold output.json` with the full raw roster.

Methods Table 2 pins the historical gain scorer (`score_remaining.py`, SHA-256 `2cf71cc910edea352282023cb9c37d0ca6fff13c1ab06e288b0b1a42bfc9182f`). Both archived result JSONs (`clock_results.json` and `hold_results.json`) record that hash. The byte-exact source is in `../verify/final-20261130-v49/scorer-lineage/score_remaining.py` for provenance. For reruns, use the portable `scripts/gain957/score_remaining.py` (SHA-256 `ccb23646c4b925529d9edffbb1fb574ece47a097d627672434986902db4b6a99`). It retains the original scoring functions, uses package-relative support code and reference data, accepts explicit archive and output paths, and adds `check-pilot`. That check matched all 40 s1001 clock-free score values and the complete gain-hold scores and audit.

Set `PAPER1_PV_ARCHIVE` to the folder with `eval/<seed>_<state>/` capture directories and run `python scripts/pv_calibration/pq_dosepick.py`. For the two s1001 directories on their own, add `--pilot`. The file uses the same score owner as the gain scripts. The clean phenotype-fit and locked noisy prediction modes are in `scripts/signature/recount_j3.py`. The printed noisy classification scores can be checked with the saved model-only features described below.

Set `OMP_NUM_THREADS=1` and `OPENBLAS_NUM_THREADS=1` for these CPU checks. The exact seed-957 GPU checks used the source dl RTX 4090 configuration with Python 3.9, Torch 2.7.1+cu118 and Norse 1.1.0. The staged code and checkpoints matched all six s1001 clock-free and all five s1001 cue-weighted hold conditions in the archived runtime. Twelve archive-backed score and table commands returned identical results with the package and capture inputs relocated. The full capture archives and some historical simulator runtime files are external. The bundled environment is for CPU rendering and scoring.

The recurrent-loss scorers live in `scripts/recurrent/`. Set `PAPER1_RECURRENT_ARCHIVE` to the archived repeated conditions, `PAPER1_RECURRENT_HOLD_ARCHIVE` to the PV-current hold captures and `PAPER1_RECURRENT_STEADY_ARCHIVE` to the whole-MD steady captures, as applicable. Set `PAPER1_SCORE_OUT` to a new JSON file; scores checked against the six original outputs are listed in the verification ledger.

For the finite-release calibration, run `scripts/pv_calibration/finite_release/rel_roster_score.py` with `PAPER1_PV_RELEASE_ROSTER` and `PAPER1_PV_DIRECT_EVAL` pointed to the original paired archives. For the uniform gain hold, run `scripts/gain957/uniform_hold/score_clock_hold.py` with `PAPER1_UNIFORM_HOLD_ARCHIVE` and the gain archive set as above. Each accepts `--pilot` for the staged s1001 reference check. See the origin ledgers for the exact paths and receipt hashes.

## Signed v61 and reproducibility scope

This private review candidate contains the files and exact hashes in RELEASE_MANIFEST.tsv and SHA256SUMS. FIGURE_MANIFEST.tsv ties each signed figure to its launcher mode, renderer and signed asset hashes. The pinned environment reproduced all six main and seven supplementary PNGs for the prior private baseline. The current proof and Fig. 5 verification are in the sibling `../verify/final-20261201-v76/` snapshot. The other launcher modes retain their existing version pins. Mode 2 draws the signed v60 artwork from the bundled v58 PDF. The signed TeX limits the print height of Fig. 2 to 0.87 of text height. Mode 3 draws the signed Fig. 3 v52, including the paired pulse strip built from `data/archived/signature/stimwatch/CODEX_C86_MECHANISM_20261126.json`. Its 12 points are absolute medians across the same 15 networks. The paired response slopes are distinct from those medians. Mode 4 draws Fig. 4 v07 from the bundled v04 base PDF and the 18-network PV hold scores. The signed TeX sets Fig. 4's print-height cap at 0.70 of text height. Mode 5 draws signed Fig. 5 v24 using the exact registered renderer with `--repair --absolute`, the v20 base PNG, and the two bundled behavior and coherence summaries. The renderer is copied into the temporary source tree for this mode. Other modes keep the prior portable renderer. Signed v24 PNG, PDF and JSON are in `data/archived/figure_recounts/`. Compact trial archives and the owner-only S8 materials are outside this package. The archived estimators and GPU checks are listed in the sibling verification ledger.

| Printed result family | Check available in this package |
|---|---|
| Figures 1–6 and S1–S7 | Exact CPU PNG re-renders from the signed inputs. Fig. 6B uses clean simulated fields; it does not display the noisy classifier. The portable submission ZIP contains the six byte-identical registered PDFs. |
| Cue reversal in Fig. 2A | `data/archived/figure_recounts/FIG2A_PAIRED_RULE_DISCRIMINATION_20261124.json` contains the frozen 22-network paired per-arm scores and archive hashes. Within `intact_reversal.rows`, take each arm's first-100 accuracy and subtract the fixed reciprocal-connection arm from the plastic reciprocal-connection arm within network. The exact field is `accuracy_first100_pct` under arms `mdonly` and `nomdplast`. Take the mean across the 22 pairs. The archived paired 95% interval is recorded under `intact_reversal.summary.accuracy_first100_pct`. The original evaluation captures remain in their archived locations. |
| Fig. 4B PV hold screen | `data/archived/figure_recounts/F2R2_STAGEA_SCORED_20261021_0054.csv` contains the original Stage A model scores. The renderer uses the pinned `stagea.per_network.pv_output_hypo` rows of `paper_workspace/FIG2_FIGURE_20261021/FIG2_LADDER_MOCKUP_v14_numbers.json` for all 18 screened networks. The held-input outcomes are descriptive. |
| Recording signature mechanisms | Figure 6 input bands are in `paper_workspace/FIG3_PARTS_20261108/EXPORT_READ_PANELD_MEASURE_VALUES_20261118.csv`. The delay current and firing links use `data/archived/signature/l1_primary_links.csv`, `l1_mechanism_values.csv` and `signature_mechanism-analyze.json`. `data/archived/signature/signature_gain.json` records the broadband response and the gain-hold control. |
| Table 1 connectivity and Methods training/physiology | CPU scoring from archived model-derived connectivity and physiology inputs, with the training configuration and 25-network summaries. |
| Gain loss and PV-output loss | Evaluation recipes, model outputs and archive-backed score checks for the cue-weighted and clock-free gain interventions, direct/finite-release PV inhibition, cue curves and gain holds. Full raw simulation captures remain at their recorded archive paths. |
| Weak recurrence | Model-only files map the 21-network steady MD1 result, timing and steady comparisons, the 16-network same-input PV and applied-gain holds, and the 21-network cue-only recurrent replay. D5 was independently rescored earlier. The newer control inputs, summaries and frozen scorer sources are staged with the original receipts; their raw capture paths are external. |
| Clean field/circuit results | Signed Fig. 6 clean inputs, clean phenotype folds, field and dose scoring and circuit measurements are present. |
| C78 noisy PV-like versus intact and other learned responses (v49 Abstract and Results) | Exact replay of predictions and scores from the saved simulated clean/noisy feature fixtures. All features came from modeled fields with synthesized perturbations. No mouse recordings or empirical traces were used as inputs to this scoring replay. |
| D2 noise-stressed gain versus recurrence (v49 Results) | Exact recomputation of 108 variants and 5,762 aggregate checks, and refit of 27,720 saved held-network prediction rows, from the bundled simulated feature fixture. This reproduces the printed model scores from the fixture. |
| v49 Supplementary comparisons | The 105-setting programming comparison is linked to its independent recount and the archived sweep export in `data/archived/figure_recounts/`. The model-background subtraction comparison is linked to its private evidence receipt. This package does not contain a runnable replay of that echo experiment. |

### Scoring the synthetic-noise fixtures

Run the commands from this directory in the pinned environment with OMP_NUM_THREADS=1 and OPENBLAS_NUM_THREADS=1.

    d=data/archived/signature
    python scripts/signature/recount_j3.py --stress-fixed "$d/c78_clean_models.json" "$d/c78_noise_rows.npz" "$d/state_rows_200ms.npz" /tmp/paper1_c78_score.json
    d="$d/clock_free_probe"
    python scripts/signature/clock_free_probe/signature_audit.py "$d/C86_D2_SCORE_20261126.json" "$d/C86_D2_PREDICTIONS_20261126.npz"

These fixtures contain outputs of model simulations and pseudorandom noise, keyed by model networks, arms and classification folds. The signed half-intact-field-SD scale specifies noise amplitude. The original C78 and D2 extractors also use the aggregate spectral shapes estimated from the mouse recordings, fixed random seed schedules and original simulated field captures. Neither assay needs the raw mouse recordings once the authorized summary spectrum and model inputs are available. This package can rescore both fixtures exactly. It cannot regenerate their original post-noise features from the model fields alone. Permission to distribute the small aggregate spectral parameter sets for MD and PFC is the specific pending decision. Session-level measurements, private noise calibration constants, and the four local recordings are excluded. Use the saved-feature commands above. The archived waveform scorer and the closed-loop noise branch require the omitted profiles and are unsupported in this review copy.

The pared evaluation code matched ten archived conditions across three A4000 cases. The two source-hardware RTX 4090 cases used the same staged payload. For exact commands and checksums, see the sibling `../inventory/CODEX_CODE_RELEASE_CHECK_20261126.md`. Some figure artwork is reused from the author slide deck. The signed proof and release folder have separate manifests.

### Proposed availability and licence language for approval

The code, selected trained checkpoints, evaluation configurations and simulation-derived figure data will be deposited at [repository and DOI] after author approval. We propose MIT for author-owned code and CC BY 4.0 for cleared checkpoints and simulation-derived figure data. Preserve upstream licence notices, credit figure assets separately and include only cleared materials. The four local mouse recordings and rights-uncertain derivatives are excluded. The data holder controls access to the recordings. [MIT](https://opensource.org/license/mit) and [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

Before posting, confirm copyright holders and notices for inherited model code, author slide art and any third-party material, approve the licences and exact payload, decide whether the compact aggregate noise profile can be redistributed, and choose the repository, DOI and publication date. The renderer expects separately supplied licensed Arial fonts.

## Credits

The spiking PFC-MD network code (`model/pfc-md/multi_4present_context/norse_lif_rnn.py`, `model/scripts/CODE/config_norse.py` and the parameter template in `model/pfc-md/pretrained_models/`) is adapted from the SRNN-2AFC model, https://github.com/Jakexxh/srnn-2afc. Spiking neurons use the Norse library (https://github.com/norse/norse), which is imported, not bundled.
