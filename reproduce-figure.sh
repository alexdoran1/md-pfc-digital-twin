#!/usr/bin/env bash
set -eu
if [[ $# != 2 ]]; then printf "Usage: %s {1|2|3|4|5|6|s2|s3|s4|s5|s7|rest-rates|signatures} OUTPUT_DIRECTORY\n" "$0" >&2; exit 2; fi
root=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$2"
output=$(cd "$2" && pwd)
work=$(mktemp -d "${TMPDIR:-/tmp}/paper1-figure.XXXXXXXX")
trap 'rm -rf -- "$work"' EXIT
py=${PYTHON:-python}
if [[ "$py" == */* ]]; then
    py="$(cd "$(dirname "$py")" && pwd)/$(basename "$py")"
fi
if [[ -n "${PAPER1_FONT_DIR:-}" ]]; then
    PAPER1_FONT_DIR=$(cd "$PAPER1_FONT_DIR" && pwd)
fi
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
figs=spiking-model-pfc-md-nov-2025/scripts/+++m_l_gating_reference/figures
current=paper_workspace/KEY_FIGURES_20261116/CURRENT
ladder=paper_workspace/FIG2_FIGURE_20261021/FIG2_LADDER_MOCKUP_v14.txt
repair=paper_workspace/FIG3_PARTS_20261108/_draft_map_scripts_20261113/render_fig3_consolidated.py
cp -a "$root/paper_workspace" "$root/spiking-model-pfc-md-nov-2025" "$work/"
cd "$work"
case "$1" in
  1) stem=01_fig1_model_task_v57; source="$current/$stem"
     nice -n 10 "$py" "$figs/code/make_FIG_01_substrate_v44.py" --paper-fig1-noD "$current" denseA ;;
  2) stem=02_fig2_behaviour_validation_v60; source="$current/$stem"
     cp "$root/data/archived/figure_recounts/02_fig2_behaviour_validation_v58.pdf" "$current/"
     nice -n 10 "$py" "$figs/code/make_FIG_01_substrate_v44.py" --paper-fig2-standard "$current" fillB ;;
  4) stem=03_fig3_fault_ladder_v07; source="$current/$stem"
     cp "$root/data/archived/figure_recounts/03_fig3_fault_ladder_v04.pdf" "$current/"
     FIG2_REPO_ROOT="$work" FIG2_FONT_DIR="${PAPER1_FONT_DIR:?Arial directory required}" nice -n 10 "$py" "$ladder" --paper-ladder-original --dense --pv-holds ;;
  3) stem=61_FIG_03_consolidated_v52; source="$figs/figure_3_panel_collection/FIG_03_consolidated_v52"
     cp -a "$root/_ARCHIVE" "$work/"
     cp "$root/data/archived/figure_recounts/EXPORT_COMMONMENU_ACC_SPLITHALF_20261118.csv" "$work/paper_workspace/FIG3_PARTS_20261108/"
     cp "$root/data/archived/signature/TARGET_break_cluster_20261113.json" "$work/paper_workspace/FIG3_PARTS_20261108/"
     cp "$root/data/archived/signature/stimwatch/CODEX_C86_MECHANISM_20261126.json" "$work/paper_workspace/FIG3_PARTS_20261108/"
     mkdir -p "$figs/figure_3_panel_collection"
     PAPER1_FONT_DIR="${PAPER1_FONT_DIR:?Arial directory required}" nice -n 10 "$py" "$repair" --lesions --slide19 --fault-symbols --pulse-strip ;;
  5) stem=60_FIG_04_repair_v24; source="$current/$stem"
     inputs="$root/data/archived/figure_recounts"
     cp "$inputs/fig5-v24/render_fig3_consolidated.py" "$repair"
     cp "$inputs/60_FIG_04_repair_v20.png" "$current/"
     cp "$inputs/FIG5_ABSOLUTE_BEHAVIOUR_20261201.json" "$inputs/FIG5_MATCHED_COHERENCE_20261201.json" "${repair%/*}/../"
     PAPER1_FONT_DIR="${PAPER1_FONT_DIR:?Arial directory required}" nice -n 10 "$py" "$repair" --repair --absolute "$current" ;;
  signatures) stem=39_FIG_03_signature_evidence_v11; source=FIG_03_signature_evidence_v11
     nice -n 10 "$py" "$figs/code/fig_state_trajectory_dbs_20261012.txt" --f3se_data paper_workspace/FIG4_PARTS_20261115/FIG4_ARTEFACT_COUPLING_RECEIPT_20261119.json --outdir . ;;
  6) stem=62_FIG_recording_signatures_v02; source="$current/$stem"
     PAPER1_FONT_DIR="${PAPER1_FONT_DIR:?Arial directory required}" nice -n 10 "$py" "${repair%/*}/render_cluster_signature.py" paper_signatures ;;
  s2|s3|s4|s5)
     case "$1" in
       s2) stem=S02_model_in_published_ranges_v01 ;;
       s3) stem=S03_pfc_spectral_slope_v01 ;;
       s4) stem=S04_stimulation_tuning_v01 ;;
       s5) stem=S05_relative_change_table_v01 ;;
     esac
     source="$current/$stem"
     nice -n 10 "$py" "$repair" --supplement-slides ;;
  s7) stem=S07_treatment_cue_curves_v01; source="$stem"
     nice -n 10 "$py" "$repair" --supplement-slides --cue-curves \
       "$root/data/archived/gain957/fresh_sequence/seq2curve_results.json" \
       "$root/data/archived/figure_recounts/15_PV_TRN_psychometric_curve.csv" \
       "$root/data/archived/figure_recounts/D5_MD1_CUE_CURVE_20261130.json" . ;;
  rest-rates) stem=S01_rest_task_rates_v01; source="$current/$stem"
     nice -n 10 "$py" "$figs/code/make_FIG_01_substrate_v44.py" --paper-fig1-noD "$current" ;;
  *) printf "Unknown figure %s\n" "$1" >&2; exit 2 ;;
esac
exec 9>"$output/.paper1-render.lock"
flock 9
for ext in png pdf json; do
  test -s "$source.$ext"
  test ! -e "$output/$stem.$ext"
done
for ext in png pdf json; do
  cp "$source.$ext" "$output/$stem.$ext"
done
printf "%s\n" "$output/$stem.png"
