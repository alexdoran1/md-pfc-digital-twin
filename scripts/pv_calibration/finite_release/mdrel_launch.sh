#!/bin/bash
# MD inhibitory-conductance study copy of the A8 launch (2026-11-24). Required env: NET STATE(healthy|pv_output_hypo) GPU CORE OUT LOG DOSES
# DOSES = space-separated mean conductances (leak units, trial mean before the 1.5 cap), "0" allowed. Optional: REFTAB (whole-MD current table .npz;
# adds arms REFU = unfiltered delivery as in A8 and REF_filtconst = synaptic-filter delivery as in the common-menu runs), PLAN, WITHW=1 (default).
# Blind arms (everything except W and Z): no accuracy, no predictions or labels saved or printed.
set -euo pipefail
: "${NET:?}" "${STATE:?}" "${GPU:?}" "${CORE:?}" "${OUT:?}" "${LOG:?}" "${DOSES:?}"
case "$STATE" in healthy|pv_output_hypo) ;; *) exit 2;; esac
[[ ! -e "$OUT" && ! -e "$LOG" ]]
BASE="$HOME/b12_b15_20261123"; SRC="$BASE/mdrel_source_20261125"
PY="$HOME/miniconda3/envs/alex_env/bin/python"
PLAN=$(realpath "${PLAN:-$BASE/a8_run/PLAN_B12_B13_B15_MECHANISM_RUNS_20261123.json}")
OUT=$(realpath -m "$OUT"); LOG=$(realpath -m "$LOG")
read -r CK CK_SHA F_SEV < <("$PY" -c 'import json,sys; p=json.load(open(sys.argv[1],encoding="utf-8"))["A8_PAIRED_HARM_20261124"]; n=p["roster"][sys.argv[2]]; s=n["states"][sys.argv[3]]; print(n["checkpoint"],n["checkpoint_sha256"],s["severity"])' "$PLAN" "$NET" "$STATE")
FAULT="$STATE"; [[ "$STATE" != healthy ]] || FAULT=""
printf '%s  %s\n' "$CK_SHA" "$CK" | sha256sum --check -
( cd "$SRC" && sha256sum --check SHA256SUMS.txt )
read -r PLAN_MD5 _ < <(md5sum "$PLAN")
mkdir -- "$OUT"
EXTRA="W:NONE:$FAULT:$F_SEV:$NET;Z:NONE:$FAULT:$F_SEV:$NET"
MDC="Z:0"; BL=""
for d in $DOSES; do
  [[ "$d" != 0 ]] || continue
  lab="G${d//./p}"; EXTRA="$EXTRA;$lab:NONE:$FAULT:$F_SEV:$NET"; MDC="$MDC;$lab:$d"; BL="$BL,$lab"
done
if [[ -n "${REFTAB:-}" ]]; then
  EXTRA="$EXTRA;REFU:$REFTAB:$FAULT:$F_SEV:$NET;REF_filtconst:$REFTAB:$FAULT:$F_SEV:$NET"; BL="$BL,REFU,REF_filtconst"
fi
REL=""
for d in ${RELDOSES:-}; do
  lab="R${d//./p}"; EXTRA="$EXTRA;$lab:NONE:$FAULT:$F_SEV:$NET"; REL="${REL:+$REL;}$lab:$d"; BL="$BL,$lab"
done
BL="${BL#,}"
[[ "${MDCOND_UNBLIND:-0}" != 1 ]] || BL=""   # outcome cells only (added line; the reviewed launcher is unchanged)
cd "$SRC"
rc=0
mkdir -p "$OUT/dbs_write"
env -u MW_TAG -u MW_MD_EPOCH_COUNTS -u MW_ROUTE_SAVE -u MW_SOMHOLD -u MW_SOMIN -u MW_GAIN_VIA_MD2_STP -u MW_MD1PV_TAU_DEP -u MW_EFFSCALE -u MW_A8_TELEMETRY \
  PYTHONDONTWRITEBYTECODE=1 MDCOND_WRITE="$OUT/dbs_write" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 DBS_THREADS=1 EVAL_GPU="$GPU" \
  MW_OUTD="$OUT" MW_GROUPS=a8 MW_NOWRITE=1 MW_W0="${WIN0:-420}" MW_W1="${WIN1:-720}" MW_SEED0="${SEED0:-95700000}" MW_NB=4 MW_EEOP=0 \
  MW_MDREL="$REL" MW_MDREL_P="${RELP:-0.5}" MW_MDREL_U="${RELU:-0.35}" MW_MDREL_REC="${RELREC:-100}" MW_MDREL_DECAY="${RELDECAY:-10}" MW_MDREL_MATCHMEAN="${RELMATCHMEAN:-}" \
  MW_FROZEN_MD5="$PLAN_MD5" MW_ROUTE="W:rec:SOM" MW_STIM_UNFILTERED=1 MW_EXTRA_U="$EXTRA" MW_MDCOND="$MDC" MW_BLIND="$BL" \
  nice -n 10 timeout 1800 taskset -c "$CORE" "$PY" "$SRC/dbs_eval_mechwire.py" --mode mechwire --ckpt "$CK" \
  --name "mdcond_${STATE}_${NET}_${SEED0:-95700000}" --ceilchk_run "F2R4_pv_output_hypo_$NET" --fault pv_output_hypo --sev 0.3 \
  --B 64 --pcoh_conflict 0.65 --checks 1 --sanity 0 --npz_lite 1 --save_current_fields 1 >"$LOG" 2>&1 || rc=$?
printf '%s\n' "$rc" > "$OUT/exit_code.txt"
exit "$rc"
