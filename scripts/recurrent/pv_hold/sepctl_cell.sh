#!/bin/bash
# pvee_cell.sh NET STAGE SEED NB CK PVSEV GPU CORE OUTBASE REDIR SPECFILE
# v2 (after CODEX_PAPER1_PV_EE_FRESH_LAUNCH_SHEET_20261124): MW_GROUPS=pvx (only the named arms; the intact arm is the named arm intact_off), and the literal
# resolved command is written to <cell>/command.txt. Otherwise identical to pvee_cell.sh (sha256 6239cadac0ea...).
# One evaluation cell of the fresh PV-output-loss tests (plan key CODEX_PV_EE_SIGNED_DOSE_REUSE_AND_CROSSOVER_20261124). Evaluation only, no training.
# The evaluator line is the archive's own line from RF_COMMONMENU_20261114.sh (sha256 d3ea9fc5..., mode stream):
#   filtered delivery through model._dbs_protocol (MW_STIM_UNFILTERED unset), default cue (0.65), MW_NOWRITE=1 MW_W0=420 MW_W1=720,
#   --mode mechwire --ceilchk_run F2R4_pv_output_hypo_<NET> --fault pv_output_hypo --sev <PVSEV> --B 64 --checks 1 --sanity 0 --npz_lite 1 --save_current_fields 1
# Differences from that line, all listed here:
#   source      b13_source (dbs_eval_mechwire.py 15525046..., mechwire_core.py ac04c86b...) instead of source_canonfield_20261112 (same evaluator file, core 587c4f18...)
#   MW_GROUPS=pvx          no standard group (the archive used MW_GROUPS=healthy for its intact arm)
#   MW_MD_EPOCH_COUNTS=1   read-only integer MD1 and MD2 spike counts per epoch (md_emitted [n,4,2])
#   MW_SEED0, MW_NB        given per stage (the archive used the default seed 96000000 and MW_NB=4)
#   --name pvee_<STAGE>_<NET>_<SEED>, own output folder and log, timeout 1800, DBS_THREADS=1, PYTHONDONTWRITEBYTECODE=1
#   env -u of the optional switches MW_STIM_UNFILTERED MW_EEOP MW_GAIN_VIA_MD2_STP MW_MD1PV_TAU_DEP MW_EFFSCALE MW_TAG MW_ROUTE MW_A8_TELEMETRY
#   REDIR ('-' = none) a /var/tmp directory for the evaluator's sidecar json/npz and prov folder (workpc /home is nearly full)
# SPECFILE holds the MW_EXTRA_U arms, one per line: label:table_or_NONE:fault:severity:NET
NET=$1; STAGE=$2; SEED=$3; NB=$4; CK=$5; PVSEV=$6; GPU=$7; CORE=$8; OUTBASE=$9; REDIR=${10}; SPEC=${11}
[ "$REDIR" = "-" ] && REDIR=""
SRC=${MW_SRC_IN:-$HOME/b12_b15_20261123/b13_source}; PY=$HOME/miniconda3/envs/alex_env/bin/python; TL=1800
NAME="pvee_${STAGE}_${NET}_${SEED}"
OUT=$OUTBASE/out_${STAGE}_${NET}; LOG=$OUTBASE/logs/${STAGE}_${NET}.log
mkdir -p "$OUT" "$OUTBASE/logs"
if [ -e "$LOG" ] || [ -n "$(ls -A "$OUT" 2>/dev/null)" ]; then echo "refusing: $OUT or $LOG already used"; exit 3; fi
[ -f "$SPEC" ] || { echo "no spec file $SPEC"; exit 4; }
[ -f "$CK" ] || { echo "no checkpoint $CK"; exit 4; }
EXTRA=$(grep -v '^[[:space:]]*$' "$SPEC" | tr '\n' ';'); EXTRA=${EXTRA%;}
for p in $(echo "$EXTRA" | tr ';' '\n' | cut -d: -f2 | sort -u); do [ "$p" = "NONE" ] || [ -f "$p" ] || { echo "no such table $p"; exit 4; }; done
if [ -n "$REDIR" ]; then
  HERE=$HOME/remote-work/ZFINAL_20261001/scratchpad/opt/dbs
  mkdir -p "$REDIR/side" "$REDIR/prov_$NAME"
  for f in dbs_$NAME.json dbs_$NAME.npz; do
    if [ -e "$HERE/$f" ] || [ -L "$HERE/$f" ]; then echo "refusing: $HERE/$f exists"; exit 3; fi
    ln -s "$REDIR/side/$f" "$HERE/$f"
  done
  if [ -e "$HERE/prov/DBS_$NAME" ] || [ -L "$HERE/prov/DBS_$NAME" ]; then echo "refusing: prov/DBS_$NAME exists"; exit 3; fi
  ln -s "$REDIR/prov_$NAME" "$HERE/prov/DBS_$NAME"
fi
cp "$SPEC" "$OUT/extra_u_spec.txt"
{ echo "date $(date -Is) host $(hostname) net $NET stage $STAGE seed $SEED nb $NB gpu $GPU core $CORE pvsev $PVSEV"; sha256sum "$CK" "$SRC/dbs_eval_mechwire.py" "$SRC/mechwire_core.py" "$(readlink -f "$0")" "$SPEC" $(echo "$EXTRA" | tr ';' '\n' | cut -d: -f2 | sort -u | grep -v '^NONE$'); } > "$OUT/hashes.txt"
cd "$SRC"
CMD=(env -u MW_STIM_UNFILTERED -u MW_EEOP -u MW_GAIN_VIA_MD2_STP -u MW_MD1PV_TAU_DEP -u MW_EFFSCALE -u MW_TAG -u MW_ROUTE -u MW_A8_TELEMETRY MW_ROUTE="${MW_ROUTE_IN:-}" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 DBS_THREADS=1 EVAL_GPU="$GPU" MW_OUTD="$OUT" MW_GROUPS=pvx MW_NB="$NB" MW_NOWRITE=1 MW_W0="${MW_W0_IN:-420}" MW_W1="${MW_W1_IN:-720}" MW_SEED0="$SEED" MW_MD_EPOCH_COUNTS=1 MW_EXTRA_U="$EXTRA" nice -n 10 timeout $TL taskset -c "$CORE" "$PY" "$SRC/dbs_eval_mechwire.py" --mode mechwire --ckpt "$CK" --name "$NAME" --ceilchk_run "F2R4_pv_output_hypo_$NET" --fault pv_output_hypo --sev "$PVSEV" --B 64 --checks 1 --sanity 0 --npz_lite 1 --save_current_fields 1)
{ printf '%q ' "${CMD[@]}"; echo; } > "$OUT/command.txt"
"${CMD[@]}" > "$LOG" 2>&1 < /dev/null
rc=$?
echo "$rc" > "$OUT/exit_code.txt"
echo "EXIT $rc $(date +%T)" >> "$LOG"
exit $rc
