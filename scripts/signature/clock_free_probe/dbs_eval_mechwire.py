#!/usr/bin/env python
"""dbs_eval.py -- eval-only CLOSED-LOOP DBS harness on the spiking PFC-MD model. ZDBS lane, DBS chat W4, 2026-10-01.
Derived from policy_eval_ORIG_from_ZHANGSW.py (kept unedited next to this file): same bootstrap (train.py --eval_only
--resume <hardlink>, flags from hp.json, write_provenance hooked at 'eval:rule_switch_audit', model / shared_head taken
from the caller frame), same FrameAcc gain recorder, same pass-through observer and Mazzoni proxy kernels, same fault
install / bit-exact restore discipline. The open-loop current-injection matrix of the original is replaced by:
  chain  B parallel chains of K consecutive HL trials. init_dynamics = model._final_dynamics, model._carry_md_state =
         True (MD STP + 18 ms MD->PFC delay ring carried), device clock continuous (g = k*820 + t*10 + s). Device windows
         of --win_substeps (500 = 1 s) run across trial boundaries; a controller decides at each window end.
  map    open-loop read map: fault@sev x form x amp, each arm one chain under OpenLoop(amp).
  smoke  hard checks, then one chain per controller (CPU, small B).
STIMULATION goes only through PulsePatternDevice (W1, scripts/OUTPUT/dbs_extension/dbs_stimulation.py): pulses via
model._dbs_vkick (direct membrane depolarisation, refractoriness applies), DC via model._dbs_protocol -> current().
DEVICE CONTACTS: MUA = summed spikes of the 32 read cells (every 8th MD cell: 16 MD1 + 16 MD2) with a 5 ms causal
exponential (MD is read as spikes, never as a field). FLD = the causal Mazzoni proxy over the E synaptic currents,
computed ONLINE each substep from the pass-through observer and fed to the device (dev.feed_field) ONE SUBSTEP LATE so
that its blank status is known (blanked samples are fed as NaN). BLANKING = pulse substep + next (4 ms); every window
read drops blanked samples using dev.blank_mask. Raw per-substep signals and the masks are saved for offline reads.
PREREG: HERE/PREREG_DBS.txt + PREREG_DBS.sha256 are written and locked by the hub. Until they exist only --name SMOKE*
runs are allowed and every log says "UNLOCKED, smoke only".
W6 (DBS chat, 2026-10-02) brought the harness into line with PREREG_DBS.txt + ADDENDUM (D03, D04, D05, A3(h)):
  prereg_verify (prereg + addendum LAST-line hash, both recorded); paired 1000-resample bootstrap in map (unit = trial)
  and chain (unit = sequence); append-only ARM_LEDGER.tsv + provenance (env, device, PID) in every JSON; gbar_e checked
  unchanged per chain and per run; field relative power from the W3 gap-filled Hann Welch (interaction_measures); controllers
  never see trial, condition, context or epoch (only Oracle gets the fault clock; hard check (6) shuffles the labels);
  make_schedule to prereg s5; controllers to prereg s4 / A3(h) (10 s decisions, 2-decision hysteresis, PI target from the
  commissioning operating point, PowerThreshold from OTHER networks' healthy windows, SAFETY STOP above the upper-bound MUA
  rate); M1 DRIVE (transmitted MD1->PV, MD2->VIP current after STP, observer, bit-identity checked); level / shape rule;
  --mode ladder (severity calibration) and --mode powref (healthy-window relpow reference); one charge unit for dc + pulses.
The pure parts (controllers, schedules, reads, bootstrap, shape rule, charge, ledger, prereg check) import without the
model: `import dbs_eval` runs no argparse and loads no checkpoint (test_w6_harness.py relies on this).
"""
import argparse
import hashlib
import json
import os
import re
import sys
import time
import warnings
from datetime import datetime
# [2026-10-05 validation chat] intra-op threads forced to 1 BEFORE numpy/torch import (override with DBS_THREADS). Measured on workpc under
# load: 46 s wall / 45 core-s vs 78 s / 153 core-s at 4 threads for the same chain; 18 spike/pred/gain hashes bit-identical, acc identical.
os.environ['OMP_NUM_THREADS'] = os.environ['MKL_NUM_THREADS'] = os.environ['OPENBLAS_NUM_THREADS'] = os.environ.get('DBS_THREADS', '1')

os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'; os.environ['CUDA_VISIBLE_DEVICES'] = os.environ.get('EVAL_GPU', '')
ROOT = os.path.expanduser('~/remote-work/ZFINAL_20261001')
CODE = os.path.join(ROOT, 'scripts', 'CODE')
HERE = os.path.join(ROOT, 'scratchpad', 'opt', 'dbs')
DBSX = os.path.join(ROOT, 'scripts', 'OUTPUT', 'dbs_extension')
for _p in (DBSX, HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import disease_perturbations as DP    # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--ckpt', required=True)
ap.add_argument('--name', required=True)
ap.add_argument('--mode', default='smoke', choices=['smoke', 'chain', 'map', 'sanity', 'ladder', 'powref', 'calib', 'ceil', 'ceilchk', 'mechwire', 'resetfree'])
ap.add_argument('--ceilchk_run', default='', help='[ceilchk] name of a finished --mode ceil run')
ap.add_argument('--ceil_fault', default='', help='[step 9] NAME@SEV for --mode ceil')
ap.add_argument('--ceil_steps', type=int, default=200)
ap.add_argument('--ceil_lr', type=float, default=1e-2)
ap.add_argument('--ceil_B', type=int, default=128, help='train batch (conflict trials, seed A)')
ap.add_argument('--ceil_lam', type=float, default=1e-3, help='charge penalty on mean(u^2)')
ap.add_argument('--ceil_eval_n', type=int, default=512, help='held-out conflict trials (seed B)')
ap.add_argument('--ceil_seed_train', type=int, default=71000000)
ap.add_argument('--ceil_seed_eval', type=int, default=93000000)
ap.add_argument('--ceil_val_every', type=int, default=0, help='[run 2] validate every N steps and keep the best u (0 = off)')
ap.add_argument('--ceil_val_n', type=int, default=256)
ap.add_argument('--ceil_seed_val', type=int, default=51000000)
ap.add_argument('--ceil_clip', type=float, default=0.0, help='[run 2] gradient-norm clip on u (0 = off)')
ap.add_argument('--ceil_param', default='cell', choices=['cell', 'pop', 'whole', 'whole_c'],
                help='[CEILP 2026-10-12] parameterisation of u: cell (frozen), pop, whole (one waveform for all MD), whole_c')
ap.add_argument('--ceil_nonneg', type=int, choices=[0, 1], default=0,
                help='[CEILP 2026-10-12] 1 = project u onto >= 0 after every step (excitatory-only electrode)')
ap.add_argument('--ceil_report_last', type=int, choices=[0, 1], default=0,
                help='[CEILV 2026-10-12] 1 = also score and save the LAST-step u beside the validation-selected one (same eval trials, same bootstrap)')
ap.add_argument('--ceil_init', default='zero', choices=['zero', 'multistart'],
                help='[CEILFIX 2026-10-13] zero (frozen) or multistart: score zero, constants 0.01/0.02/0.04/0.06/0.08 and the --ceil_init_files waveforms at x0.5/x1/x2/x3 on VALIDATION trials (seeds ceil_seed_val + j) and start from the lowest paired CE; needs --ceil_param whole')
ap.add_argument('--ceil_init_files', default='', help='[CEILFIX] comma list of dbs_CEIL_*.npz waveforms (column 0) used as multistart candidates')
ap.add_argument('--ceil_init_n', type=int, default=256, help='[CEILFIX] validation trials (first batches of the validation stream) used to score each multistart candidate')
ap.add_argument('--ceil_lr_sched', default='const', choices=['const', 'cosine'], help='[CEILFIX] const (frozen) or cosine from --ceil_lr to --ceil_lr_end')
ap.add_argument('--ceil_lr_end', type=float, default=0.0, help='[CEILFIX] final lr of the cosine schedule')
ap.add_argument('--ceil_grad_avg', type=int, default=1, help='[CEILFIX] average the gradient over K train batches per step (train seeds ceil_seed_train + step*K + k; K=1 is the frozen stream)')
ap.add_argument('--ceil_w1', type=float, default=1.0, help='[CEILP] whole/whole_c: weight of the current on MD1 cells (directional bias)')
ap.add_argument('--ceil_w2', type=float, default=1.0, help='[CEILP] whole/whole_c: weight of the current on MD2 cells (directional bias)')
ap.add_argument('--ceil_search', default='grad', choices=['grad', 'df'],
                help="[CEILDF 2026-10-14] grad (frozen) or df: derivative-free pattern search over a piecewise-constant non-negative whole-MD current (needs --ceil_param whole --ceil_nonneg 1)")
ap.add_argument('--ceil_df_bins', default='0,10,20,30,42,52,62,72,77,82', help='[CEILDF] frame edges of the bins (82 frames x sub substeps); default = 4 cue bins, 3 delay bins, stim, resp')
ap.add_argument('--ceil_df_epochs', default='0:4,4:7,7:8,8:9', help='[CEILDF] bin index ranges (cue, delay, stim, resp) of the epoch-grid screen')
ap.add_argument('--ceil_df_epoch_levels', default='0.015,0.03', help='[CEILDF] non-zero levels of the epoch-grid screen (each epoch takes 0 or one of these)')
ap.add_argument('--ceil_df_nval', type=int, default=256, help='[CEILDF] SEARCH trials (seeds ceil_seed_val + j)')
ap.add_argument('--ceil_df_nsel', type=int, default=512, help='[CEILDF] SELECTION trials (seeds ceil_df_seed_sel + j), finalists only')
ap.add_argument('--ceil_df_seed_sel', type=int, default=51000100)
ap.add_argument('--ceil_df_cap', type=float, default=0.20, help='[CEILDF] per-bin amplitude cap (the filed waveforms peak at 0.10)')
ap.add_argument('--ceil_df_tau', type=float, default=0.01, help='[CEILDF] a move is accepted only if it lowers the search objective (error rate + 1e-3 CE) by more than this (0.01 = 2.6 trials of 256)')
ap.add_argument('--ceil_df_maxeval', type=int, default=200, help='[CEILDF] evaluation budget (unique waveforms scored on the search set)')
ap.add_argument('--ceil_df_dmin', type=float, default=0.0075, help='[CEILDF] stop when the step falls below this')
ap.add_argument('--ceil_df_ref', default='', help='[CEILDF] npz waveform (column 0), scored as a REPORT-ONLY reference arm (never a candidate)')
ap.add_argument('--ceil_df_cands', default='', help='[CEILDF] JSON list of 9-vectors scored on the SELECTION trials under the fault; no search, record only')
ap.add_argument('--ceil_df_card', default='', help='[CEILDF] comma list of the bin levels of a FROZEN card: no search, the card is the selected arm')
ap.add_argument('--ceil_df_card_faults', default='', help='[CEILDF] comma list of name@sev: the frozen card is also scored fault vs fault+card on the REPORT trials')
ap.add_argument('--B', type=int, default=2, help='parallel chains (batch)')
ap.add_argument('--K', type=int, default=3, help='trials per chain')
ap.add_argument('--chain_conds', default='easy,conflict', help='per-trial condition drawn from this list (seeded)')
ap.add_argument('--pcoh_conflict', type=float, default=0.65)
ap.add_argument('--seq_seed', type=int, default=9191)
ap.add_argument('--dev_seed', type=int, default=4242)
ap.add_argument('--win_substeps', type=int, default=500, help='device window (500 substeps = 1 s)')
ap.add_argument('--checks', type=int, default=1, help='run the hard checks before chain / map (smoke always runs them)')
ap.add_argument('--save_raw', type=int, default=1, help='save per-substep device signals + masks into the NPZ')
ap.add_argument('--save_current_fields', type=int, choices=[0, 1], default=0,
                help='offline validation: save signed MD synaptic-current proxies, causal PFC Mazzoni field and pulse/blank masks, also with npz_lite')
# device (W1 PulsePatternDevice constructor)
ap.add_argument('--form', default='train')
ap.add_argument('--target', default='all_md')
ap.add_argument('--amp', type=float, default=1.5)
ap.add_argument('--freq', type=float, default=125.0)
ap.add_argument('--antidromic', type=float, default=0.0)
ap.add_argument('--band', default='6,14', help='device phase band (phase_locked forms)')
ap.add_argument('--phase_deg', type=float, default=0.0)
ap.add_argument('--burst_n', type=int, default=4)
ap.add_argument('--burst_isi', type=int, default=3)
ap.add_argument('--burst_hz', type=float, default=5.0)
ap.add_argument('--probe_hz', type=float, default=1.0)
ap.add_argument('--dc', type=float, default=0.0)
ap.add_argument('--v_gap', type=float, default=0.025)
# controller (W6: prereg s4 / A3(h); every closed-loop controller decides once per --agg_windows 1 s windows)
ap.add_argument('--ctrl', default='openloop', choices=['openloop', 'gated', 'pi', 'power', 'oracle', 'random'])
ap.add_argument('--rt_ref', default='', help='random-trigger (A3 H1): dbs_<name>.json:LABEL of the gated chain whose on-time + dose it matches')
ap.add_argument('--match_ref', default='', help='open-loop arm at equal charge to a reference chain: dbs_<name>.json:LABEL '
                '(per-chain amplitude from the realised q of that chain; A3 REGION / BAND / H2)')
ap.add_argument('--map_comparators', default='', help="map: 'region125,band' adds per arm open-loop 125 Hz all-MD (A4 region level) and 6.25 / 10 / 20 Hz all-MD trains at equal charge")
ap.add_argument('--probe_on', type=int, default=0, help='A3(l): concurrent probe device (1 Hz single pulses, +-25 %% jitter) on every arm')
ap.add_argument('--probe_k_sigma', type=float, default=1.0, help='probe amplitude in sigma of the MD1 field')
ap.add_argument('--probe_sigma', type=float, default=0.0, help='sigma of the MD1 field (model current); else --probe_sigma_json')
ap.add_argument('--probe_sigma_json', default='', help='comma list of dbs_<powref>.json; sigma = mean of their probe_sigma_md1_field')
ap.add_argument('--agg_windows', type=int, default=10, help='1 s windows per decision (10 = one decision per 10 s, prereg s4)')
ap.add_argument('--op_json', default='', help='commissioning operating point {"dose_amp", "mua_hz", "upper_bound_amp", '
                '"upper_bound_mua_hz"[, "pi_kp", "pi_ki"]}; required by gated / pi / power outside SMOKE runs')
ap.add_argument('--openloop_safety', type=int, default=0, help='1 = SAFETY STOP also on open-loop arms (needs --op_json)')
ap.add_argument('--gate_read', default='mua_rate_hz')
ap.add_argument('--gate_W', type=int, default=10, help='pre-stimulation 1 s windows that define the band (multiple of agg_windows)')
ap.add_argument('--gate_thr', type=float, default=2.0, help='band half-width in baseline SDs (prereg: mean +- 2 SD)')
ap.add_argument('--gate_sd_unit', default='window', choices=['window', 'aggregate'],
                help='band SD over the pre-stimulation 1 s windows (window) or over their agg_windows means (aggregate)')
ap.add_argument('--gate_dir', default='abs', choices=['below', 'above', 'abs'], help='which side of the band counts as out')
ap.add_argument('--gate_on_amp', type=float, default=1.5, help='SMOKE only; real runs take dose_amp from --op_json')
ap.add_argument('--gate_hyst_n', type=int, default=2, help='hysteresis: consecutive decisions before a state change (prereg: 2)')
ap.add_argument('--pi_target', default='', help='MUA Hz at the commissioning operating point (else op_json mua_hz); never auto')
ap.add_argument('--pi_kp', type=float, default=0.05, help='amp per Hz (op_json pi_kp wins when present)')
ap.add_argument('--pi_ki', type=float, default=0.02, help='amp per Hz per decision (op_json pi_ki wins when present)')
ap.add_argument('--pi_umax', type=float, default=3.0, help='SMOKE only; real runs take upper_bound_amp from --op_json')
ap.add_argument('--pow_band', default='6,14', help='FIXED band for PowerThreshold (relative FLD power); prereg 6-14 Hz')
ap.add_argument('--pow_ref_json', default='', help='comma list of dbs_<name>.json from --mode powref on the OTHER networks')
ap.add_argument('--pow_thr', default='', help='SMOKE only: numeric placeholder threshold when no --pow_ref_json')
ap.add_argument('--pow_pct', type=float, default=95.0, help='percentile of the other networks healthy decision reads')
ap.add_argument('--pow_amp', default='match', help="'match' = op_json dose_amp (the arm it is matched against), or a number")
ap.add_argument('--oracle_json', default='', help='{"setpoint_mua_hz": x, "dose": {fault: {sev: amp}}, "trim_kp": 0}')
# fault + drift schedule (W6: prereg s5)
# [2026-10-04] select mode: no model, no run. Reads M2 map JSONs and applies the prereg s2 selection rule.
# [2026-10-04 D08] deliverability: scores saved phase_locked runs against the A1 rule. No model, no run.
ap.add_argument('--deliv_json', default='', help='comma list of dbs_<name>.json from a phase_locked map run (needs its NPZ, --save_raw 1)')
ap.add_argument('--deliv_tol_deg', type=float, default=45.0, help='A1: pulses must land within +-this of the target phase')
ap.add_argument('--deliv_min_frac', type=float, default=0.85, help='A1: fraction of pulses inside the tolerance to be DELIVERABLE')
ap.add_argument('--sel_json', default='', help="select mode: comma list 'net=path.json[,path.json]'; several files per net are merged")
ap.add_argument('--sel_targets', default='all_md', help='deployable targets selection may choose from (md1 / md2 are bounds)')
ap.add_argument('--sel_rf_min', type=float, default=0.3, help='prereg s2: a class with no arm reaching this RF (CI excl 0) is WITHHOLD')
ap.add_argument('--fault', default='none')
ap.add_argument('--schedule', default='constant', choices=['constant', 'randomwalk', 'episodic', 'healthy'])
ap.add_argument('--sev', type=float, default=0.5, help='s* = the chosen severity')
ap.add_argument('--rw_start', default='uniform', choices=['uniform', 'sstar'],
                help='randomwalk start: uniform on [0, s*] (the stationary law of the reflecting walk) or s*')
ap.add_argument('--ep_init', default='random', choices=['random', 'on', 'off'], help='episodic initial state (random = p 0.5)')
ap.add_argument('--ep_min', type=int, default=20)
ap.add_argument('--ep_max', type=int, default=60)
ap.add_argument('--sched_seed', type=int, default=777)
ap.add_argument('--chain_refs', type=int, default=1, help='chain mode: also run untreated + healthy references on the same sequences')
ap.add_argument('--chain_reps', type=int, default=1, help='chain mode: independent schedule realisations (cid 0..n-1), pooled')
ap.add_argument('--nboot', type=int, default=1000)
# map
ap.add_argument('--map_faults', default='none@0;md_excitability@0.5;md2_gain_row_permute@0.5',
                help="fault@sev;... ; sev 'ladder' = the chosen severity from --sev_json")
ap.add_argument('--map_forms', default='train')
ap.add_argument('--map_amps', default='0.5,1,1.5', help='amp 0 is the untreated (no-device) fault base and is not re-run')
ap.add_argument('--sev_json', default='', help='dbs_<name>.json from --mode ladder (its ladder.chosen table)')
ap.add_argument('--shape_perm', type=int, default=200)
# ladder (W6: prereg s1 severity rule)
ap.add_argument('--ladder', default='md_excitability:0.1,0.2,0.3,0.5,0.7,1.0;md2_gain_row_permute:0.1,0.2,0.3,0.5,0.7,1.0',
                help='fault:rung,rung;...  (conflict trials only)')
ap.add_argument('--ladder_fixed', default='md_pv_contact_loss_syn=0.36,pyr_synaptic_gain_loss=0.23',
                help='fault=sev fixed paper severities: used as given, cost reported')
ap.add_argument('--ladder_band', default='10,20', help='cost band in pp; else the rung closest to the midpoint, flagged')
# smoke
ap.add_argument('--smoke_ctrls', default='openloop,gated,random,pi,power,oracle,band')
# SANITY row (hub 2026-10-01, report only): MD2-targeted stimulation should move VIP UP and SOM DOWN (MD2 -> VIP -> SOM)
ap.add_argument('--sanity', type=int, default=1, help='run the MD2 -> VIP / SOM sign sanity arms with the hard checks')
ap.add_argument('--san_freq', type=float, default=25.0)
ap.add_argument('--san_amp', type=float, default=1.5)
# [2026-10-04 D07] calib mode: per arm x target, the amplitude (dc for 'dc') that raises the TARGET MD population rate by each
# --calib_pcts %, healthy network, separate trials (cid 1), antidromic OFF (the dose is the dial value; antidromic arms reuse it).
ap.add_argument('--calib_arms', default='train:125,train:50,train:20,train:10,train:5,burst:5,poisson:125,poisson:20,dc')
ap.add_argument('--calib_targets', default='all_md,md1,md2')
ap.add_argument('--calib_pcts', default='5,12,25,40')
ap.add_argument('--calib_grid', default='0.005,0.01,0.02,0.035,0.05,0.075,0.1,0.15,0.2,0.3,0.45,0.7,1.0')
ap.add_argument('--calib_dc_grid', default='0.0005,0.001,0.002,0.004,0.006,0.008,0.012,0.016,0.024,0.032,0.048')
# [2026-10-04 D11] map from a calib table: every arm key x dose x antidromic in one run, sharing the healthy and fault bases.
# [2026-10-04] FLIP POINT (prereg s2, required item 3): fault MIXTURES. A --map_faults token may name several faults
# joined by '+', each with its own absolute severity, e.g. 'md_excitability@0.5+drive_half@0.3'. --flip_grid expands a
# PAIR into the preregistered 4 x 4 grid at fractions 0, 1/3, 2/3, 1 of each fault's chosen (ladder) severity.
# [2026-10-04] ROUTE CONTRAST at MATCHED CHARGE (prereg s2 route selection, required item 3). --route_ref names the
# reference arm key from the calib table and the dose that sets the charge; every --route_arms key is then run at THAT
# charge via amps_for_q, so the frequencies differ and the delivered charge does not. Scored on operator recovery.
ap.add_argument('--route_ref', default='', help="'train:125|all_md@25' = the arm key and dose whose charge every route arm matches")
ap.add_argument('--route_arms', default='train:125|all_md,train:50|all_md,train:20|all_md,train:10|all_md,train:5|all_md,burst:5|all_md')
ap.add_argument('--flip_grid', default='', help="'levelfault:drivefault[,levelfault:patternfault]'; severities come from "
                                                '--sev_json, expanded at fractions 0, 1/3, 2/3, 1 of each')
ap.add_argument('--flip_fracs', default='0,0.3333333333,0.6666666667,1.0')
ap.add_argument('--map_calib_json', default='', help='dbs_<calib>.json; with --map_arms it replaces --map_forms / --map_amps')
ap.add_argument('--map_arms', default='', help="'ALL' or comma list of calib keys 'form:freq|target' (e.g. train:125|all_md)")
ap.add_argument('--map_doses', default='5,12,25,40', help='target-population rate rises (%%) from the calib table')
ap.add_argument('--allow_antidromic', type=int, default=0, help='1 = permit antidromic > 0 (PFC E recruitment; opt-in, never headline)')
ap.add_argument('--map_antidromic', default='0', help='antidromic recruitment beside every pulsed arm (dc: 0 only)')
ap.add_argument('--rt_win', type=int, choices=[0, 1], default=0,
                help='[ROUTE TIMING rule 0410d22da591f95a] save the per-SUBSTEP route channels (mean E->E gain, pooled '
                     'MD field, per-population spike counts, realised MD STP factors, gated recurrent E current). '
                     'Saved as the full [K*Tsub, B] series, NOT pre-windowed around pulses: the pulse onsets are '
                     'already in the NPZ and dbs_reads.echo3 does its own windowing from them, so pre-windowing here '
                     'would be a second copy of that logic that could drift from it.')
ap.add_argument('--rt_win_max_gb', type=float, default=4.0,
                help='cap on the total --rt_win bytes a run may hold (the channels are a full per-substep series, '
                     '39,360 x B bytes per trial, so a long chain is large). Predicted per chain and enforced before '
                     'the chain runs, so the run stops with a number instead of being OOM-killed with no traceback.')
ap.add_argument('--npz_lite', type=int, default=0, help='1 = per-trial arrays only in the NPZ (no gain maps, lfpe or raw)')
# [RESET-FREE 2026-10-27, study copy only] --mode resetfree: carried state, seeded idle gaps with field capture, r300 table at a
# field-triggered onset; arms on identical sequences. Code in mechwire_core.run_resetfree; no existing mode reads these flags.
ap.add_argument('--rf_conds', default='healthy', help='[resetfree] comma list: healthy or FAULT@SEV')
ap.add_argument('--rf_arms', default='nodevice,withhold,triggered,timed', help='[resetfree] arms, run on identical sequences')
ap.add_argument('--rf_wave', default=os.path.join(ROOT, 'scratchpad/opt/dbs_mechwire_F2R4/timing_gate_20261026/pv_contact_radial_r300_s20261025.npz'))
ap.add_argument('--rf_wave_rows', default='100,150', help='[resetfree] inclusive rows of u used as the pulse (r300: 51 nonzero substeps)')
ap.add_argument('--rf_timed_onset', type=int, default=100, help='[resetfree] timed arm: onset substep after TRIAL start (cue at 20)')
ap.add_argument('--rf_gap_min', type=int, default=10, help='[resetfree] idle gap before each trial, frames (20 ms), uniform min')
ap.add_argument('--rf_gap_max', type=int, default=50, help='[resetfree] idle gap, frames, uniform max (inclusive)')
ap.add_argument('--rf_gap_seed', type=int, default=20261027, help='[resetfree] gap-length RNG seed (independent of the device clock)')
ap.add_argument('--rf_dev_on_trial', type=int, default=2, help='[resetfree] device delivers from the gap before this trial (warm-up)')
ap.add_argument('--rf_cid', type=int, default=0, help='[resetfree] sequence id (trial seeds as chain mode cid)')
ap.add_argument('--rf_trig', default='pfc_dev', choices=['pfc_dev'], help='[resetfree] trigger rule (mechwire_core.TRIGGERS)')
ap.add_argument('--rf_trig_src', default='pfc', choices=['pfc', 'md'], help='[resetfree] field the default rule thresholds')
ap.add_argument('--rf_tau_f', type=float, default=5.0, help='[resetfree] causal EMA smoothing, substeps')
ap.add_argument('--rf_tau_b', type=float, default=250.0, help='[resetfree] trailing baseline EMA, substeps')
ap.add_argument('--rf_theta', type=float, default=3.0, help='[resetfree] z threshold')
ap.add_argument('--rf_sign', type=int, default=0, choices=[-1, 0, 1], help='[resetfree] +1 rise, -1 fall, 0 either')
ap.add_argument('--rf_refr', type=int, default=1000, help='[resetfree] refractory after a fire, substeps (>= trial length 820)')
ap.add_argument('--rf_warm_samples', type=int, default=500, help='[resetfree] samples before the rule may fire')
ap.add_argument('--rf_delay', type=int, default=0, help='[resetfree] onset = fire sample + 1 + delay')
ap.add_argument('--rf_join', type=int, default=1, choices=[0, 1], help='[resetfree] 1 = gap + trial in one forward call (call boundary at '
                'the gap start); 0 = separate calls (boundary 20 substeps before each cue)')
ap.add_argument('--rf_outd', default='', help='[resetfree] directory for RF_<name>_<cond>.npz (default scratchpad/opt/dbs)')
# [RF2 2026-10-28, study copy source_resetfree2 only] continuity carry across forward calls + constrained / free-running arms.
ap.add_argument('--rf2_carry', default='all', help='[RF2] per-call state carried across calls: all, or a comma list of mdstate,spikes,ou,rng,mgate,epv')
ap.add_argument('--rf2_cc_segs', type=int, default=3, help='[RF2] hard check (4): joined vs split over the first N segments (0 = skip)')
ap.add_argument('--rf2_split_frame', type=int, default=1, help='[RF2] continuity check: split each segment after this many frames (capped at the gap)')
ap.add_argument('--rf2_contcheck', type=int, default=0, choices=[0, 1], help='[RF2] 1 = run only the continuity table (no carry / full / leave-one-out) and exit')
ap.add_argument('--rf_fr_period', type=int, default=0, help='[RF2] free_running arm period, substeps (0 = --rf_refr)')
ap.add_argument('--rf_fr_seed', type=int, default=20261028, help='[RF2] free_running initial-phase seed (independent of the task sequence)')
ap.add_argument('--rf_mb_file', default='', help='[RF2] matched_burden: JSON of delivery counts per chain ({cond_tag: [..]}, {"all": [..]} or a list)')
ap.add_argument('--rf_mb_seed', type=int, default=20261029, help='[RF2] matched_burden placement seed')
# [RF3 2026-10-28, study copy source_resetfree3 only] '+'-joined mixture conditions, protocol aliases, complete-state branching
# (--rf_branch) and two matched action primitives (packet / distributed). Code in mechwire_core (RF3 block); inert unless set.
ap.add_argument('--rf_cond_alias', default='G=gain_half@0.55,P=pv_output_hypo@0.30,E=pyr_synaptic_gain_loss@0.45',
                help='[RF3] PROTOCOL.json d=(g,p,e) at 1: an --rf_conds entry H or any string of G/P/E letters (e.g. GPE) expands to the joined mixture')
ap.add_argument('--rf5_rec', type=int, default=0, choices=[0, 1], help='[RF5 2026-10-29] 1 = record, per chain and substep, the E and I gate means and the E-cell mean of raw and gained E->E recurrent input (read-only observers) and write them plus a meta record to RF_*.npz; accuracy is NOT printed or stored in the json (no interim look at benefit)')
ap.add_argument('--rf_branch', type=int, default=0, choices=[0, 1], help='[RF3] 1 = withhold chain with complete-state snapshots and branches, then exit')
ap.add_argument('--rf_br_trials', default='4,12,20', help='[RF3] decision trials (indices, fixed in advance)')
ap.add_argument('--rf_br_subs', default='100,600', help='[RF3] decision substeps inside each decision trial (multiples of 10; 100 = r300 onset, cue+80)')
ap.add_argument('--rf_br_actions', default='withhold,r300', help='[RF3] branch actions: withhold, r300, packet, distributed; packet@A / distributed@A overrides the amplitude')
ap.add_argument('--rf_br_horizon', type=int, default=2, help='[RF3] trials scored per branch (the decision trial and the next), no further stimulation')
ap.add_argument('--rf_br_resp', type=int, default=200, help='[RF3] response window after the decision, substeps (series saved per branch)')
ap.add_argument('--rf_br_hist', type=int, default=1600, help='[RF3] pre-decision causal field history saved per decision point, substeps (readers use 1600)')
ap.add_argument('--rf_br_reps', type=int, default=4, help='[RF3] future repeats per state: rep 0 = the chain own noise; rep r>=1 reseeds the future '
                '(decision-trial remainder and horizon trials) with seeds fixed by (trial, substep, r); identical across actions within a rep')
ap.add_argument('--rf_br_useful', default='60,120', help='[RF3] reader-record s_phase = useful when the decision substep is in this inclusive trial-substep range '
                '(r300 PV plateau, TEACHER_WINDOWS_AND_BASELINES.md), else other; a teacher label, never a reader input')
ap.add_argument('--rf_net_id', default='', help='[RF3] network id written to the reader records (default: sNNNN parsed from --ckpt)')
ap.add_argument('--rf_tonic_amp', type=float, default=0.005, help='[RF3] tonic arm: constant model current per substep per targeted MD cell from device-on')
ap.add_argument('--rf_tonic_mask', default='r300', choices=['r300', 'all'], help='[RF3] tonic arm targets: the 179 r300 cells or all 256 MD cells')
ap.add_argument('--rf_state_amp', default='', help="[STATEAMP 2026-11-19] default off. 'G=a,H=b,P=c': current per MD cell per substep of the gate, loop and replay arms by decided state (a value 'Nx' is N times --rf_tonic_amp; a missing letter is 0). Loop and gate arms decide ON or OFF only: ON applies G, OFF applies H, P is unused; the told arm applies the true block state; replays of a loop record apply G where it was ON and H where it was OFF. The tonic arm keeps --rf_tonic_amp.")
ap.add_argument('--rf_loop_rule_p', default='', help='[BNECK3 2026-11-19] default off. Frozen PV-loss rule JSON of the arm loop3 (three-state controller: gain loss by --rf_loop_rule, PV loss by this rule, else neither; amounts from --rf_state_amp)')
ap.add_argument('--rf_loop_rule_on', default='', help='[BNECK4 2026-11-19] default off. Gain-loss rule JSON used by arm loop4 while the device delivers current (--rf_loop_rule is used while it delivers none)')
ap.add_argument('--rf_loop_rule_on_sha', default='', help='[BNECK4] expected sha256 of --rf_loop_rule_on (empty = record only)')
ap.add_argument('--rf_loop_moff', type=int, default=1, help='[BNECK4] arm loop4: consecutive low decisions needed to leave the gain-loss state')
ap.add_argument('--rf_allow_negative_amp', type=int, default=0, choices=[0, 1], help='[BNECK4] 1 = --rf_state_amp may hold negative (MD-lowering) amounts: model-only, labelled (the author 19 Nov 2026 19:59)')
ap.add_argument('--rf_loop_rule_p_sha', default='', help='[BNECK3] expected sha256 of --rf_loop_rule_p (empty = record only)')
# [GATE 2026-11-18 PREREG_FIG4_ONLINE_PFC_GATED_CURRENT_20261118] gated and replay arms (gate_above, gate_below, shift_above, shift_below, other_above);
# every flag is inert unless one of those arms is named in --rf_arms. Code: mechwire_core GateProto / ReplayProto.
ap.add_argument('--rf_gate_fast', type=float, default=25.0, help='[GATE] fast moving average time constant, substeps (a = exp(-1/tau))')
ap.add_argument('--rf_gate_slow', type=float, default=1000.0, help='[GATE] slow moving average time constant, substeps')
ap.add_argument('--rf_gate_block', type=int, default=25, help='[GATE] decision block, substeps of the device clock (block 0 starts at substep 0 of the session)')
ap.add_argument('--rf_gate_warm', type=int, default=500, help='[GATE] both averages are set at the end of substep warm-1 to the mean of the field over substeps 2..warm-1 and run from substep warm')
ap.add_argument('--rf_shift_min', type=int, default=1000, help='[GATE] shift arms: smallest circular shift, substeps (a multiple of 25 is drawn from [min, length-min])')
ap.add_argument('--rf_other_off', type=int, default=16, help='[GATE] other_above: chain b replays the sequence of chain (b + off) mod B')
ap.add_argument('--rf_gate_force', default='none', choices=['none', 'on', 'off'], help='[GATE] SELF-TEST ONLY: force every gate decision on or off')
ap.add_argument('--rf_shift_zero', type=int, default=0, help='[GATE] SELF-TEST ONLY: shift arms replay with shift 0')
# [EQCHARGE 2026-11-20] arms replay_exact / replay_shift replay an EXTERNAL per-chain, per-substep whole-MD current schedule (npz with level [G, B] float32, g_on) as the same flat current; inert unless named in --rf_arms.
ap.add_argument('--rf_replay_file', default='', help='[EQCHARGE] schedule npz of the arm replay_exact (keys level [G,B] float32 = current per masked MD cell per substep, g_on)')
ap.add_argument('--rf_replay_file_sha', default='', help='[EQCHARGE] expected sha256 of --rf_replay_file (empty = record only)')
ap.add_argument('--rf_replay_shift_file', default='', help='[EQCHARGE] schedule npz of the arm replay_shift (same format; must hold the same per-chain multiset of current levels as --rf_replay_file)')
ap.add_argument('--rf_replay_shift_file_sha', default='', help='[EQCHARGE] expected sha256 of --rf_replay_shift_file (empty = record only)')
ap.add_argument('--rf_sched', default='', help="[LOOP1] damage schedule inside one carried session, e.g. 'G:2-35,H:36-69,P:70-103' (H healthy, G gain_half, P pv_output_hypo; inclusive trial ranges covering 0..K-1; empty = off). Needs --rf_conds healthy, --rf_join 1, --rf2_cc_segs 0")
ap.add_argument('--rf_sched_doses', default='', help="[LOOP1] doses for the schedule letters, 'G=0.5464,P=0.5948' (read from the common-menu table by the launcher)")
ap.add_argument('--rf_sched_force', type=int, default=0, choices=[0, 1], help='[LOOP1] SELF-TEST ONLY: also fault_off + fault_on at every schedule block start even when the state letter does not change')
ap.add_argument('--rf_loop_rule', default='', help="[LOOP1] frozen Stage 0 rule JSON for the arms loop and diagonce")
ap.add_argument('--rf_loop_rule_sha', default='', help='[LOOP1] expected sha256 of the rule file (empty = record only)')
ap.add_argument('--rf_loop_im', default='', help='[LOOP1] pinned measure owner file (interaction_measures_pinned_20261119.py), loaded under its own module name')
ap.add_argument('--rf_loop_im_sha', default='', help='[LOOP1] expected sha256 of the pinned measure owner (empty = record only)')
ap.add_argument('--rf_loop_k', type=float, default=0.0, help='[LOOP1] in-loop recording noise level k (SD of the noise = k x SDh); 0 = none')
ap.add_argument('--rf_loop_sdh', type=float, default=0.0, help='[LOOP1] SDh: healthy withhold PFC field SD of this network (from the saved FIN healthy file)')
ap.add_argument('--rf_loop_noise_seed', type=int, default=0, help='[LOOP1] base noise seed of this network; each arm derives its own seed from it')
ap.add_argument('--rf_blockshift_trials', type=int, default=34, help='[LOOP1] blockshift arm: circular shift of the loop record in trials (one block)')
ap.add_argument('--rf_permute_seed', type=int, default=20261119, help='[LOOP1] permute arm: seed of the run shuffle')
ap.add_argument('--rf_dbg_alter_g', type=int, default=-1, help='[GATE] SELF-TEST ONLY: from this device substep add 3x the flat current to every MD cell on every chain (causality test)')
ap.add_argument('--rf_prim_amp', type=float, default=0.0, help='[RF3] primitive amplitude (model current per targeted cell; 0 = refuse packet/distributed)')
ap.add_argument('--rf_prim_n', type=int, default=5, help='[RF3] primitives per action (packet and distributed alike)')
ap.add_argument('--rf_pk_period', type=int, default=4, help='[RF3] packet inter-pulse period, substeps (4 = 8 ms = 125 Hz; 5 pulses within 40 ms)')
ap.add_argument('--rf_dist_span', type=int, default=150, help='[RF3] distributed: pulses spread evenly over this many substeps (150 = 300 ms)')
ap.add_argument('--dump_every', type=int, default=1, help='write JSON/NPZ every N recorded chains (always at the end)')
ap.add_argument('--model_attr', default='', help='eval-only model attribute overrides k=v[,k=v] (e.g. gain_es_lambda=0), applied after load, printed and recorded')
ap.add_argument('--axon_pulse_kappa', type=float, default=0.0,
                help='evaluation-only one-substep all-MD output-spike equivalent at substep 100; sensitivity, not electrode recruitment')
ap.add_argument('--san_targets', default='5,12,25,40', help='sanity mode: target %% rise of MD2 rate (prereg doses)')
ap.add_argument('--san_amp_grid', default='0.25,0.5,0.75,1,1.25,1.5,2,3')
ap.add_argument('--san_dc_grid', default='0.001,0.002,0.004,0.008,0.012,0.016,0.024,0.032')
ap.add_argument('--san_ncal', type=int, default=32, help='sanity mode: calibration trials per grid point (separate seeds)')
ap.add_argument('--san_dc', type=float, default=0.016, help='DC current on MD2 (model current units, policy_eval cal_grid range)')

import numpy as np   # noqa: E402
import torch         # noqa: E402
from scipy.signal import lfilter   # noqa: E402
warnings.filterwarnings('ignore')


# ------------------------------------------------------------------ prereg gate (hub writes + locks; agents never do)
def prereg_verify(here, smoke):
    """[W6 D04] PREREG_DBS.txt against the first token of PREREG_DBS.sha256 AND PREREG_DBS_ADDENDUM.txt against the LAST
    line of PREREG_DBS_ADDENDUM.sha256 (earlier lines are superseded hashes: line 1 cd872f52 = the A1-only text). Non-SMOKE
    runs refuse unless both match. Any run refuses a prereg mismatch; a SMOKE run records an addendum mismatch and goes on.
    Returns the record that goes into every output JSON."""
    pth = {k: os.path.join(here, f) for k, f in (('txt', 'PREREG_DBS.txt'), ('lock', 'PREREG_DBS.sha256'),
                                                  ('add', 'PREREG_DBS_ADDENDUM.txt'), ('addlock', 'PREREG_DBS_ADDENDUM.sha256'))}
    o = {'prereg_sha256': None, 'prereg_locked': None, 'prereg_ok': False, 'addendum_sha256': None,
         'addendum_locked_last_line': None, 'addendum_superseded_lines': [], 'addendum_ok': False}
    if os.path.exists(pth['txt']) and os.path.exists(pth['lock']):
        o['prereg_sha256'] = hashlib.sha256(open(pth['txt'], 'rb').read()).hexdigest()
        o['prereg_locked'] = open(pth['lock']).read().split()[0]
        if o['prereg_sha256'] != o['prereg_locked']:
            raise SystemExit('[DBS] PREREG_DBS.txt sha256 %s != locked %s' % (o['prereg_sha256'], o['prereg_locked']))
        o['prereg_ok'] = True
    if os.path.exists(pth['add']) and os.path.exists(pth['addlock']):
        lines = [ln.split() for ln in open(pth['addlock']).read().splitlines() if ln.strip()]
        o['addendum_sha256'] = hashlib.sha256(open(pth['add'], 'rb').read()).hexdigest()
        if lines:
            o['addendum_locked_last_line'] = lines[-1][0]
            o['addendum_superseded_lines'] = [ln[0] for ln in lines[:-1]]
        o['addendum_ok'] = bool(o['addendum_sha256'] == o['addendum_locked_last_line'])
    if not smoke:
        if not o['prereg_ok']:
            raise SystemExit('[DBS] PREREG_DBS.txt + PREREG_DBS.sha256 not locked by the hub: only --name SMOKE* runs allowed')
        if not o['addendum_ok']:
            raise SystemExit('[DBS] PREREG_DBS_ADDENDUM.txt sha256 %s != LAST line of PREREG_DBS_ADDENDUM.sha256 %s: '
                             'non-SMOKE runs refuse' % (o['addendum_sha256'], o['addendum_locked_last_line']))
    o['state'] = ('LOCKED sha256 %s + addendum %s (%s)' % (o['prereg_sha256'], o['addendum_sha256'],
                  'matches last line' if o['addendum_ok'] else 'ADDENDUM MISMATCH, smoke only')
                  if o['prereg_ok'] else 'UNLOCKED, smoke only')
    return o


# ------------------------------------------------------------------ W1 device (PulsePatternDevice) behind a per-chain bank
from dbs_stimulation import PulsePatternDevice   # noqa: E402  (W1 landed 2026-10-01 ~23:25; the local stub was removed)
DEVICE_SRC = 'W1 dbs_stimulation.PulsePatternDevice via ChainBank (B single-chain devices)'


class ChainBank(object):
    """B independent single-chain W1 devices behind the W1 interface. Three adaptations of W1 for the chained closed loop:
    (1) per-chain enabled / amp (W1 set_amp and enabled are scalars, but every chain has its own controller);
    (2) ONE continuous device clock per chain: each device is built with frames_per_trial = K*82 and reset_trial(0) is
        called once; the harness maps (trial k, frame t) to device frame k*82 + t, so g = k*820 + t*10 + s and the device
        never sees a trial boundary (W1 reset_trial re-arms the phase estimator and its 0.44 s warm-up = task-locked);
    (3) amp 0 = device disabled (W1 logs, blanks and counts zero-amplitude pulses).
    blank_window() builds each window mask incrementally from the devices' own pulse_log with their BLANK_SUBSTEPS rule
    (W1 blank_mask scans the whole log on every call); the chain compares it with W1 blank_mask(0, G) at the end.
    [W6 A3(l)] probe_kw adds a SECOND device per chain (form 'probe', always on at its own amp, never touched by the
    controller): kicks add, blanking is the union of both pulse logs, charge is the sum (the probe part is also reported
    alone, so probe charge counts toward the healthy-schedule cap)."""
    VECTOR_AMP = True

    def __init__(self, kw, Bn, K, nfr, sub, seed, probe_kw=None):
        self.B = Bn; self.nfr = nfr; self.k = 0; self.devs = []; self.probes = []
        for b in range(Bn):
            d = PulsePatternDevice(B=1, seed=int(seed) + 1000 * b, frames_per_trial=K * nfr, substeps_per_frame=sub, **kw)
            d.reset_trial(0); self.devs.append(d)
            if probe_kw is not None:
                p = PulsePatternDevice(B=1, seed=int(seed) + 1000 * b + 500, frames_per_trial=K * nfr, substeps_per_frame=sub, **probe_kw)
                p.reset_trial(0); self.probes.append(p)
        self.n_total = self.devs[0].n_total; self.BS = int(self.devs[0].BLANK_SUBSTEPS); self.cur = [0] * Bn
        self.pcur = [0] * Bn
        self.tcols = np.asarray(self.devs[0]._tcols); self.target = self.devs[0].target

    def reset_trial(self, k):            # harness-side only; the devices keep one continuous clock
        self.k = int(k)

    def _t(self, t):
        return self.k * self.nfr + int(t)

    def apply(self, en, amp):
        for b, d in enumerate(self.devs):
            d.enabled = bool(en[b] and amp[b] != 0.0); d.set_amp(float(amp[b]))

    def _stack(self, outs):
        if all(o is None for o in outs):
            return None
        return torch.cat([o.reshape(1, -1).float() if o is not None else torch.zeros(1, self.n_total) for o in outs], 0)

    def vkick(self, t, s):
        a = self._stack([d.vkick(self._t(t), s) for d in self.devs])
        if not self.probes:
            return a
        p = self._stack([d.vkick(self._t(t), s) for d in self.probes])
        return p if a is None else (a if p is None else a + p)

    def current(self, t, s):
        return self._stack([d.current(self._t(t), s) for d in self.devs])

    def feed_field(self, x):
        for b, d in enumerate(self.devs):
            d.feed_field(np.asarray(x[b:b + 1], dtype=np.float64))
        for b, d in enumerate(self.probes):
            d.feed_field(np.asarray(x[b:b + 1], dtype=np.float64))

    def _blank_from_logs(self, devs, cur, g0, g1, M):
        for b, d in enumerate(devs):
            log = d.pulse_log; i = cur[b]
            while i < len(log) and log[i][0] + self.BS - 1 < g0:    # entries that can no longer reach a window
                i += 1
            cur[b] = i
            for g, m in log[i:]:
                if g >= g1:
                    break
                if bool(np.asarray(m).reshape(-1)[0]):
                    M[b, max(g, g0) - g0:min(g + self.BS, g1) - g0] = True
        return M

    def blank_window(self, g0, g1):
        M = self._blank_from_logs(self.devs, self.cur, g0, g1, np.zeros((self.B, g1 - g0), dtype=bool))
        return self._blank_from_logs(self.probes, self.pcur, g0, g1, M) if self.probes else M

    def blank_mask(self, g0, g1):        # W1 authority, one call per device
        M = np.concatenate([np.asarray(d.blank_mask(g0, g1), dtype=bool).reshape(1, -1) for d in self.devs], 0)
        if self.probes:
            M = M | np.concatenate([np.asarray(d.blank_mask(g0, g1), dtype=bool).reshape(1, -1) for d in self.probes], 0)
        return M

    @staticmethod
    def _charge(devs):
        return {k: np.array([float(d.charge[k]) for d in devs]) for k in ('md', 'antidromic_e', 'pulses', 'pulse_substeps', 'dc')}

    @property
    def charge(self):                    # stimulation + probe (both devices), as metered by the harness
        c = self._charge(self.devs)
        if self.probes:
            p = self._charge(self.probes)
            c = {k: c[k] + p[k] for k in c}
        return c

    @property
    def charge_stim(self):
        return self._charge(self.devs)

    @property
    def charge_probe(self):
        return self._charge(self.probes) if self.probes else None

    def pulse_log_g(self, which='probe'):
        devs = self.probes if which == 'probe' else self.devs
        return [[int(g) for g, m in d.pulse_log if bool(np.asarray(m).reshape(-1)[0])] for d in devs]

    def describe(self):
        d = dict(self.devs[0].describe(), n_devices=self.B, seeds=[d.seed for d in self.devs])
        if self.probes:
            d['probe'] = dict(self.probes[0].describe(), seeds=[p.seed for p in self.probes])
        return d


# [W6 D04] the W3 estimator is REQUIRED (field relative power is read with it), so a missing file fails fast here
import interaction_measures as IM   # noqa: E402
_W3 = True
FAULT_CLASS = {n: c for c, ns in (getattr(DP, 'FAULT_CLASS', {}) or {}).items() for n in ns}   # W2 stores {class: names}


# ------------------------------------------------------------------ field kernels (policy_eval / g1_collect.py:107-130)
FS = 500.0
DT_S = 1.0 / FS


def _biexp(tr, td, L=40):
    k = np.arange(0, L, 1000.0 / FS)
    h = np.exp(-k / td) - np.exp(-k / tr)
    return (h / h.sum()).astype(np.float64)


AMPA, GABA = _biexp(0.5, 3.0), _biexp(0.5, 6.0)
DA = int(round(6 * FS / 1000))
MUA_DECAY = float(np.exp(-2.0 / 5.0))
PN = ['E', 'PV', 'SOM', 'VIP', 'MD1', 'MD2']
RW = ['cue', 'delay', 'stim', 'trial']
GW = ['cue', 'delay', 'late', 'trial']     # 'late' = late delay frames 62-72 (the Methods level / shape window)
DW = ['cue', 'delay', 'late', 'stim', 'trial']   # windows of the M1 DRIVE currents
GAIN_REST = 0.5                            # rest of the sigmoid gate (interaction_measures.gain_level_shape: level = g - 0.5)
READ_KEYS = ('blank_frac', 'n_keep', 'mua_rate_hz', 'mua_filt_mean', 'mua_filt_sd', 'fld_mean', 'fld_sd', 'fld_relpow')
RELPOW_TOTAL = tuple(IM.DBS_TOTAL_BAND)    # relative power denominator (W3: [2, 80) Hz)


def mazzoni_causal(exc, inh):
    """exc, inh [Tsub, B] summed recurrent currents onto E (inh <= 0) -> |AMPA*exc delayed 6 ms| + 1.65|GABA*(-inh)|."""
    a = lfilter(AMPA, [1.0], exc.astype(np.float64), axis=0)
    a = np.concatenate([np.zeros((DA,) + a.shape[1:]), a[:-DA]], axis=0)
    g = lfilter(GABA, [1.0], (-inh).astype(np.float64), axis=0)
    return np.abs(a) + 1.65 * np.abs(g)


def current_field_record(md1, md2, exc, inh, n_md1, n_md, blank=None, pulse=None):
    """Package offline current proxies on the continuous device clock. No controller input is changed.
    MD inputs are population-mean signed i_syn, not extracellular potentials; PFC uses the existing causal kernel.
    Masks describe pulse blanking only: the model does not simulate electrical stimulation artifacts."""
    arrays = [np.asarray(x, dtype=np.float64) for x in (md1, md2, exc, inh)]
    shape = arrays[0].shape
    if len(shape) != 2 or not shape[0] or not shape[1] or any(x.shape != shape or not np.isfinite(x).all() for x in arrays):
        raise ValueError('current fields need finite matched [substep, batch] arrays')
    if not 0 < n_md1 < n_md:
        raise ValueError('current fields need both MD populations')
    blank = np.zeros(shape, dtype=bool) if blank is None else np.asarray(blank, dtype=bool)
    pulse = np.zeros(shape, dtype=bool) if pulse is None else np.asarray(pulse, dtype=bool)
    if blank.shape != shape or pulse.shape != shape:
        raise ValueError('current field masks must match the signals')
    md1, md2, exc, inh = arrays
    fields = {'field_md1_current': md1, 'field_md2_current': md2,
              'field_md_current': (n_md1 * md1 + (n_md - n_md1) * md2) / n_md,
              'field_pfc_mazzoni': mazzoni_causal(exc, inh), 'field_exc': exc, 'field_inh': inh}
    fields = {k: v.astype(np.float32) for k, v in fields.items()}
    fields.update({'field_blank': blank, 'field_pulse': pulse})
    return fields


def relpow(x, keep, band):
    """[W6 D04] relative power of one window x [L] in band [lo, hi), the prereg s3 estimator under blanking: W3
    interaction_measures.gapfill_linear (blanked samples, keep False, linearly filled) + interp_welch_psd (Hann, one
    periodogram per 1 s window) + band_powers (denominator RELPOW_TOTAL = [2, 80) Hz). NaN when fewer than a quarter of the
    samples are unblanked (W3 device_window_reads min_good_frac 0.25)."""
    keep = np.asarray(keep, bool)
    L = len(x)
    if keep.sum() < max(8, L // 4):
        return float('nan')
    f, P = IM.interp_welch_psd(np.asarray(x, float), ~keep, fs=FS)
    return float(IM.band_powers(f, P, bands={'b': tuple(band)}, total=RELPOW_TOTAL)['rel']['b'])


def window_reads(spk, fld, mask, y0, n_read, band):
    """ONE device window. spk (read-cell spike counts), fld (Mazzoni field) [L, B]; mask [L, B] True = blanked, dropped
    (MUA spikes in blanked substeps are lost, field samples removed). y0 [B] = MUA filter output before the window
    (the 5 ms filter runs continuously on the device clock). Returns (reads {key: [B]}, y_end [B])."""
    keep = ~mask
    nk = keep.sum(0).astype(float)
    s = np.where(keep, spk, 0.0).astype(np.float64)
    mf, _ = lfilter([1.0], [1.0, -MUA_DECAY], s, axis=0, zi=(MUA_DECAY * y0)[None, :])
    with np.errstate(invalid='ignore', divide='ignore'):
        mk = np.where(keep, mf, np.nan); fk = np.where(keep, fld, np.nan)
        r = {'blank_frac': mask.mean(0), 'n_keep': nk, 'mua_rate_hz': s.sum(0) / (n_read * nk * DT_S),
             'mua_filt_mean': np.nanmean(mk, 0), 'mua_filt_sd': np.nanstd(mk, 0),
             'fld_mean': np.nanmean(fk, 0), 'fld_sd': np.nanstd(fk, 0),
             'fld_relpow': np.array([relpow(fld[:, b], keep[:, b], band) for b in range(fld.shape[1])])}
    return r, mf[-1].copy()


class _Done(BaseException):
    pass


class FrameAcc(object):
    """list stand-in for model._g_record_full: per-frame means of the first ncol columns (as in mdinh_g.py).

    [ROUTE TIMING, rule 0410d22da591f95a, 2026-10-10] Two OPTIONAL recorders were added in place. Both default OFF and
    both are additive: with sub1 False and cellmean_range None every line below runs exactly as before and frames() is
    byte-identical, so the existing gw / G-hash path is untouched.
      sub1=True            keeps the SUBSTEP series of the mean gain over the first ncol columns, [Tsub, B] float32.
                           The spec asks for "mean g over E->E columns" at 2 ms resolution; the per-frame buffer is
                           20 ms, coarser than the 18 ms md_loop_delay the rule is trying to resolve. The column MEAN
                           is taken here on purpose: the full per-substep tensor is [Tsub, B, ncol], 688 MB float32 at
                           Tsub 820, B 256, ncol 820, which is the silent-OOM class.
      cellmean_range=(a,b) accumulates the FULL per-cell gain vector averaged over trials and over substeps [a, b), as
                           [n_col_full] float64. This is the frozen vector of Amendment 2 (f4038f5632a41c8a): it is
                           what `model._forced_l_gain` takes, a per-cell vector with no time index.
    h_fb is NOT recorded: under CANON4 (zhang_sigmoid_gate True, l_gain_min 0.0, l_gain_max 1.0, e_gain_link sigmoid)
    g = sigmoid(h_fb) exactly: MEASURED at `norse_lif_rnn.py:4718-4723`, _p = (0.5 - 0.0) / 1.0 = 0.5 and the link bias
    is log(_p / (1 - _p)) = 0, so g = 0 + 1 * sigmoid(h_fb + 0). h_fb = logit(g) is therefore recoverable from g and a
    second channel would be a second copy of the same number. The caller asserts those flags. Note logit(g) recovers the
    EFFECTIVE pre-sigmoid drive, i.e. it includes _state_noise_std (added to h_fb at `:4697`, before the gate) when that
    hook is on; that is the quantity that actually sets the gain, so it is the one the rule wants."""

    def __init__(self, ncol, sub, sub1=False, cellmean_range=None):
        self.ncol = ncol; self.sub = sub; self.k = 0; self.buf = []; self.cur = None
        self.s1 = [] if sub1 else None
        self.cmr = None if cellmean_range is None else (int(cellmean_range[0]), int(cellmean_range[1]))
        self.csum = None; self.csum_b = None; self.cn = 0

    def append(self, t):
        if self.s1 is not None:                                  # read-only views, no RNG, no in-place write on t
            self.s1.append(t[:, :self.ncol].float().mean(1).cpu().numpy().astype(np.float32))
        if self.cmr is not None and self.cmr[0] <= self.k < self.cmr[1]:
            vb = t.double()          # [FIX64 2026-10-21] float64 accumulation of both cell-mean sums (csum, csum_b); read-only
            v = vb.mean(0)           # observer, dynamics untouched; stored gain changes only at rounding level
            self.csum = v.clone() if self.csum is None else self.csum + v
            self.csum_b = vb.clone() if self.csum_b is None else self.csum_b + vb
            self.cn += 1
        x = t[:, :self.ncol].float()
        self.cur = x.clone() if self.cur is None else self.cur + x
        self.k += 1
        if self.k % self.sub == 0:
            self.buf.append((self.cur / float(self.sub)).cpu().numpy().astype(np.float32)); self.cur = None

    def frames(self):
        return np.stack(self.buf)      # [T, B, ncol]

    def substeps(self):
        if self.s1 is None:
            raise ValueError('FrameAcc was built with sub1 False, so there is no substep series')
        return np.stack(self.s1)       # [Tsub, B]

    def cellmean(self):
        """[n_col_full] float64, averaged over batch and substeps."""
        if self.csum is None:
            return None
        return (self.csum / float(self.cn)).double().cpu().numpy()

    def cellmean_batch(self):
        """[B, n_col_full] float64, averaged over substeps but retaining each trial."""
        if self.csum_b is None:
            return None
        return (self.csum_b / float(self.cn)).double().cpu().numpy()


class Obs(object):
    """pass-through observer on model._compute_gated_recurrence (policy_eval): the summed recurrent excitatory /
    inhibitory current onto E per substep, handed to the Rig, which builds the Mazzoni field online. Returns the original
    tensor untouched (check (0) proves it). inh = s_I @ colsum(weight_hh[E, I]); exc = sum_E i_rec - inh (exact when the only
    negative presynaptic columns are I; MD->E, if on (F6), is excitatory and counted in exc; csI recomputed after every fault install).
    [W6 D03, M1 DRIVE] when drv is given and drive_on: the TRANSMITTED MD1->PV and MD2->VIP synaptic current per substep,
    summed over the PV (VIP) cells. `spikes` here is the model's spikes_for_rec, whose MD columns are already raw x x_md_pv
    (MD1) and raw x u_md_vip x x_md_vip (MD2) (norse_lif_rnn.py MD STP block), and with gain_ee_only the PV / VIP rows of
    i_rec are matmul(raw pre-gain spikes, w_eff.t()) with no gain: MD1->PV = s[:, MD1] @ W[PV, MD1].T. Every substep the
    full PV and VIP rows are rebuilt from s (E columns x x_std when STD is on) and compared with the model's own i_rec
    rows (recon_err_max, relative): the measured block is the one the model used. Read only: bit-identity is check (0b)."""

    def __init__(self, model, n_e, n_rnn, drv=None):
        self.model = model; self.n_e = n_e; self.n_rnn = n_rnn; self.drv = drv
        self.on = False; self.k = 0; self.Tsub = 0; self.csI = None; self.rig = None
        self.current_capture = None; self.n_current = 0
        self.drive_on = drv is not None; self.dbuf = None; self.recon_err = 0.0; self._dk = 0
        self.wspk = None; self.wstp = None; self.wstpn = None; self.wexc = None; self.wnames = None
        self.wpops = None; self._wk = 0
        self._orig = model._compute_gated_recurrence
        ob = self

        def _cgr(spikes, psp_trace, v, x_std=None):
            out = ob._orig(spikes, psp_trace, v, x_std=x_std)
            if ob.on:
                ob._rec(spikes, out)
            if ob.drive_on and ob.dbuf is not None:
                ob._drive(spikes, out, x_std)
            if ob.wspk is not None:
                ob._win(spikes, out)
            ob.k += 1
            return out
        model._compute_gated_recurrence = _cgr
        self.installed = True

    def set_weights(self, weight_hh):
        with torch.no_grad():
            self.csI = weight_hh[:self.n_e, self.n_e:self.n_rnn].sum(0).detach().clone()
            if self.drv is not None:
                w = weight_hh.detach()
                if bool(getattr(self.model, 'functional_hh_mask', False)) and hasattr(self.model, 'hh_mask'):
                    w = w * self.model.hh_mask.to(w.device)
                if bool(getattr(self.model, 'use_eligibility', False)):
                    raise SystemExit('[DBS] M1 DRIVE assumes a static w_eff (use_eligibility adds per-step fast weights)')
                self.W_pv = w.index_select(0, self.drv['pv']).float().clone()
                self.W_vip = w.index_select(0, self.drv['vip']).float().clone()

    def reset(self, Tsub, on, rig, capture_current=False, Bn=None):
        self.k = 0; self.Tsub = Tsub; self.on = bool(on or capture_current); self.rig = rig
        self.n_current = 0
        if capture_current and (Bn is None or int(Bn) <= 0):
            raise ValueError('current capture needs a positive batch size')
        self.current_capture = np.zeros((2, Tsub, int(Bn)), dtype=np.float64) if capture_current else None

    def _rec(self, spikes, i_out):
        if self.k >= self.Tsub or (self.rig is None and self.current_capture is None):
            return
        with torch.no_grad():
            s = spikes.float()
            inh = s[:, self.n_e:self.n_rnn] @ self.csI
            exc = i_out[:, :self.n_e].float().sum(1) - inh
        exc, inh = exc.double().cpu().numpy(), inh.double().cpu().numpy()
        if self.current_capture is not None:
            self.current_capture[:, self.k] = (exc, inh); self.n_current += 1
        if self.rig is not None:
            self.rig.on_rec(self.k, exc, inh)

    def start_drive(self, Tsub, Bn):
        self.dbuf = np.zeros((Tsub, Bn, 2)); self.recon_err = 0.0; self._dk = 0

    def _drive(self, spikes, i_out, x_std):
        if self._dk >= self.dbuf.shape[0]:
            return
        with torch.no_grad():
            s = spikes.float()
            if x_std is not None and getattr(self.model, 'use_std', False) and getattr(self.model, 'use_cell_types', False):
                s = s.clone(); e = self.drv['e']; s[:, e] = s[:, e] * x_std[:, e].float()
            fpv = s @ self.W_pv.t(); fvip = s @ self.W_vip.t()
            ipv = i_out.index_select(1, self.drv['pv']).float(); ivip = i_out.index_select(1, self.drv['vip']).float()
            sc = float(torch.maximum(ipv.abs().max(), ivip.abs().max())) + 1e-12
            err = max(float((fpv - ipv).abs().max()), float((fvip - ivip).abs().max())) / sc
            m1, m2 = self.drv['md1'], self.drv['md2']
            d1 = (s[:, m1] @ self.W_pv[:, m1].t()).sum(1); d2 = (s[:, m2] @ self.W_vip[:, m2].t()).sum(1)
        self.recon_err = max(self.recon_err, err)
        self.dbuf[self._dk, :, 0] = d1.double().cpu().numpy(); self.dbuf[self._dk, :, 1] = d2.double().cpu().numpy()
        self._dk += 1

    def start_win(self, Tsub, Bn, pops, names):
        """[ROUTE TIMING, rule 0410d22da591f95a] per-SUBSTEP channels the rule asks for that nothing else stores.
        Default OFF: wspk stays None until this is called and `_cgr` then skips `_win` entirely, so the existing
        capture path is unchanged. Channels, all [Tsub, B, ...]:
          wspk  population spike counts in the order `names` (MD1 / MD2 are VALIDATION ONLY per the device rule).
          wstp  SUM over MD columns of the model's own `spikes_for_rec`, whose MD entries are already raw x x_md_pv
                (MD1) and raw x u_md_vip x x_md_vip (MD2), and wstpn the COUNT of nonzero entries. Raw spikes are
                binary, so each nonzero entry IS that synapse's realised STP factor and the mean factor is
                wstp / wstpn. The two are stored separately on purpose: the ratio is 0/0 on a substep with no MD
                spike, and dividing here would bury that as a nan instead of letting the consumer see the zero count.
          wexc  the gated recurrent EXCITATORY current onto E, sum_E i_rec - inh, i.e. the same quantity `_rec`
                builds for the Mazzoni field. With gain_ee_only this is the gain-scaled E->E current (MD->E is
                frozen at md_e_rel 0 in the G3 design nets). Computed here rather than read from `_rec` so the
                channel does not depend on `on` being set by a rig or a current capture."""
        self.wnames = list(names)
        # float32, not float64: every channel is saved as float32, the spike counts are small integers that are
        # exact in float32, and wexc is summed in float32 on the torch side, so a float64 buffer would only
        # widen and narrow the same value. The in-RAM buffers halve, 18.5 MB -> 10.1 MB per trial at B 256.
        self.wspk = np.zeros((Tsub, Bn, len(self.wnames)), dtype=np.float32)
        self.wstp = np.zeros((Tsub, Bn, 2), dtype=np.float32); self.wstpn = np.zeros((Tsub, Bn, 2), dtype=np.float32)
        self.wexc = np.zeros((Tsub, Bn), dtype=np.float32); self._wk = 0
        self.wpops = pops
        miss = [n for n in list(self.wnames) + ['MD1', 'MD2'] if n not in pops]
        if miss:
            raise ValueError('start_win got no column index for %s' % (miss,))
        if self.csI is None:
            raise ValueError('start_win needs set_weights first: wexc subtracts the I->E column sums')

    def _win(self, spikes, i_out):
        if self._wk >= self.wspk.shape[0]:
            return
        with torch.no_grad():
            s = spikes.float()
            for j, nm in enumerate(self.wnames):
                self.wspk[self._wk, :, j] = s[:, self.wpops[nm]].sum(1).double().cpu().numpy()
            # wpops, not drv: _win must use the indices start_win validated, or that check covers nothing
            for j, m in enumerate((self.wpops['MD1'], self.wpops['MD2'])):
                v = s[:, m]
                self.wstp[self._wk, :, j] = v.sum(1).double().cpu().numpy()
                self.wstpn[self._wk, :, j] = (v != 0).sum(1).double().cpu().numpy()
            inh = s[:, self.n_e:self.n_rnn] @ self.csI
            self.wexc[self._wk] = (i_out[:, :self.n_e].float().sum(1) - inh).double().cpu().numpy()
        self._wk += 1

    def stop_win(self):
        self.wspk = None; self.wstp = None; self.wstpn = None; self.wexc = None; self.wnames = None; self._wk = 0

    def uninstall(self):
        if '_compute_gated_recurrence' in self.model.__dict__:
            del self.model.__dict__['_compute_gated_recurrence']
        self.installed = False

    def install(self):
        if not self.installed:
            Obs.__init__(self, self.model, self.n_e, self.n_rnn, self.drv)


def _vec(x, Bn, dt=float):
    return np.broadcast_to(np.asarray(x, dtype=dt), (Bn,)).copy()


def apply_decision(dev, en, amp, Bn):
    """controller decision -> ChainBank (per-chain enabled / amp; amp 0 = that chain's device disabled)."""
    en = _vec(en, Bn, bool); amp = np.where(en, _vec(amp, Bn, float), 0.0)
    dev.apply(en, amp)
    return en, amp


class Rig(object):
    """model._dbs_protocol stand-in for ONE chain. __call__ is the per-substep clock (field fed one substep late, window
    close + controller decision at every window end, DC current from the device); vkick = model._dbs_vkick (device
    pulses, metered); feed_spikes = the MUA contact (32 read cells). The model swallows exceptions raised in feed_*
    hooks, so feed_spikes records its own errors in self.err and the chain raises them after the trial.
    [W6] region target (pfc_e, A3(f)): the pulse lands on E columns 0..n_e-1, so a pulse substep is flagged from those
    columns too (antidromic is refused for pfc_e, so no E kick is antidromic) and the E-column kicks are metered as target
    charge. The window clock (trial, fault, severity) goes to the Oracle only; it is logged for every chain."""

    def __init__(self, dev, ctrl, Bn, K, tsub, sub, L, read_md, band, sev, fault, n_rnn, n_e=None):
        self.dev = dev; self.ctrl = ctrl; self.B = Bn; self.K = K; self.tsub = tsub; self.sub = sub; self.L = L
        self.G = G = K * tsub; self.n_rnn = n_rnn
        self.region = getattr(dev, 'target', None) == 'pfc_e'; self.n_e = n_e
        if self.region and not n_e:
            raise SystemExit('[DBS] region target needs n_e')
        self.read_md = torch.as_tensor(np.asarray(read_md), dtype=torch.long); self.n_read = len(read_md); self.band = band
        self.sev = sev; self.fault = fault
        self.spk = np.zeros((G, Bn), np.float32); self.exc = np.zeros((G, Bn)); self.inh = np.zeros((G, Bn))
        self.fld = np.zeros((G, Bn)); self.pulse = np.zeros((G, Bn), dtype=bool)
        self.vk_md = np.zeros(Bn); self.vk_pfc = np.zeros(Bn); self.cur_meter = np.zeros(Bn)
        self.k = 0; self.g = -1; self.n_call = 0; self.n_vk = 0; self.n_spk = 0; self.n_rec = 0; self.fed_held = 0; self.hold = None
        self.wmask = []
        self.err = []; self.windows = []; self.y = np.zeros(Bn); self.wstart = 0
        self.en = np.zeros(Bn, dtype=bool); self.amp = np.zeros(Bn)

    def set_decision(self, en, amp):
        self.en, self.amp = apply_decision(self.dev, en, amp, self.B)

    def on_rec(self, kk, exc, inh):                       # observer, substep kk of trial self.k
        g = self.k * self.tsub + kk
        self.exc[g] = exc; self.inh[g] = inh
        ja = g - DA - np.arange(len(AMPA)); va = ja >= 0
        jg = g - np.arange(len(GABA)); vg = jg >= 0
        a = AMPA[va] @ self.exc[ja[va]] if va.any() else np.zeros(self.B)
        b = GABA[vg] @ (-self.inh[jg[vg]])
        self.fld[g] = np.abs(a) + 1.65 * np.abs(b)
        self.n_rec += 1

    def blank_h(self, g):                                 # harness-side blank status of substep g (pulse at g or g-1)
        b = self.pulse[g].copy()
        if g >= 1:
            b |= self.pulse[g - 1]
        return b

    def _feed(self, gq):
        """field sample gq to the device; blanked samples are replaced by the last unblanked sample (zero-order hold), so
        the device estimator never sees a blanked substep and its IIR state stays finite."""
        x = self.fld[gq].copy(); bl = self.blank_h(gq)
        if self.hold is None:
            self.hold = x.copy()
        x = np.where(bl, self.hold, x); self.hold = x.copy(); self.fed_held += int(bl.sum())
        self.dev.feed_field(x)

    def __call__(self, t, s):
        g = self.k * self.tsub + t * self.sub + s
        self.g = g; self.n_call += 1
        self._feed(g - 1 if g >= 1 else 0)             # one substep late (g = 0 feeds sample 0: nothing is blanked yet)
        if g > 0 and g % self.L == 0:
            self.close_window(g, decide=True)
        cur = self.dev.current(t, s)
        if cur is not None:
            c = cur.detach().double().cpu()
            c = c.expand(self.B, -1) if c.shape[0] == 1 else c
            self.cur_meter += c.abs().sum(1).numpy()
        return cur

    def vkick(self, t, s):
        vk = self.dev.vkick(t, s)
        self.n_vk += 1
        if vk is None:
            return None
        g = self.k * self.tsub + t * self.sub + s
        v = vk.detach().double().cpu()
        v = v.unsqueeze(0) if v.dim() == 1 else v
        v = v.expand(self.B, -1) if v.shape[0] == 1 else v
        self.vk_md += v[:, self.n_rnn:].abs().sum(1).numpy(); self.vk_pfc += v[:, :self.n_rnn].abs().sum(1).numpy()
        p = (v[:, self.n_rnn:] != 0).any(1)                           # MD columns: the antidromic E kick lands at g+1
        if self.region:
            p = p | (v[:, :self.n_e] != 0).any(1)                     # pfc_e region pulses (no antidromic term exists)
        self.pulse[g] = p.numpy()
        return vk

    def feed_spikes(self, md_spk):
        try:
            idx = self.read_md.to(md_spk.device)
            self.spk[self.g] = md_spk[:, idx].sum(1).float().cpu().numpy()
            self.n_spk += 1
        except Exception as e:   # noqa: BLE001  (re-raised by the chain; the model would swallow it)
            self.err.append('feed_spikes g=%d: %r' % (self.g, e))

    def close_window(self, g1, decide):
        g0 = self.wstart
        M = self.dev.blank_window(g0, g1)                                  # [B, L] from the devices' own pulse_log
        self.wmask.append(M)
        r, self.y = window_reads(self.spk[g0:g1], self.fld[g0:g1], M.T, self.y, self.n_read, self.band)
        kk = min(self.k, self.K - 1)
        wclock = {'w': len(self.windows), 'g0': g0, 'g1': g1, 'trial': kk, 'fault': self.fault, 'sev': float(self.sev[kk]),
                  'partial': (g1 - g0) != self.L}
        rec = {'w': wclock['w'], 'g0': g0, 'g1': g1, 'trial_at_end': kk, 'sev_at_end': wclock['sev'], 'partial': wclock['partial'],
               'enabled_during': self.en.tolist(), 'amp_during': self.amp.tolist(),
               'reads': {k: np.asarray(v, dtype=float).tolist() for k, v in r.items()}}
        if decide:
            r2 = dict(r)
            if self.ctrl.kind == 'oracle':                            # [W6] the fault clock is the Oracle's privilege only
                r2['_ctx'] = wclock
            en, amp = self.ctrl.decide(r2)
            self.set_decision(en, amp)
            rec['decision'] = {'enabled': self.en.tolist(), 'amp': self.amp.tolist()}
            rec['ctrl_state'] = self.ctrl.state()
        self.windows.append(rec); self.wstart = g1
        return r


# ------------------------------------------------------------------ controllers: decide(window_reads) -> (enabled, amp)
# [W6 A3(h), prereg s4] Vectorised over the B chains. decide() gets the 1 s window reads ONLY: trial index, condition,
# task context and epoch never reach a controller (the Rig adds '_ctx' for the Oracle alone, and _Ctrl refuses it
# anywhere else; hard check (6) shuffles the labels and requires an identical controller trace).
# Decision clock: one decision per `agg` consecutive 1 s windows (10 = 10 s) from the nanmean of their reads; the
# decision holds until the next one. SAFETY STOP: when any 1 s window of a decision period had a blanked MUA rate above
# the upper-bound rate ub_hz (commissioning operating point), stimulation is OFF for the next decision period.
class _Ctrl(object):
    kind = 'base'

    def __init__(self, Bn, agg=1, ub_hz=None):
        self.B = int(Bn); self.agg = int(agg); self.ub = None if ub_hz is None else float(ub_hz)
        if self.agg < 1:
            raise ValueError('agg_windows must be >= 1')
        self.buf = []; self.n_win = 0; self.n_dec = 0; self._ctx = None
        self.safety_stops = np.zeros(self.B, dtype=int); self.safe_off = np.zeros(self.B, dtype=bool)
        self.cur = self.initial()

    def initial(self):
        return np.zeros(self.B, dtype=bool), np.zeros(self.B)

    def on_trial(self, k, sev):          # Oracle privilege only; the chain calls it for kind == 'oracle' alone
        return None

    def _window(self, r):                # per 1 s window hook (baselines); r has no '_ctx'
        return None

    def _decide(self, agg):
        raise NotImplementedError

    def decide(self, r):
        if '_ctx' in r and self.kind != 'oracle':
            raise RuntimeError('[DBS] LEAK: window clock (_ctx) reached a %s controller' % self.kind)
        self._ctx = r.get('_ctx')
        w = {k: np.asarray(v, dtype=float) for k, v in r.items() if k != '_ctx'}
        self.n_win += 1
        self._window(w)
        self.buf.append(w)
        if len(self.buf) < self.agg:
            return self.cur
        agg = {k: np.nanmean(np.stack([x[k] for x in self.buf]), 0) for k in self.buf[0]}
        mua = np.stack([x['mua_rate_hz'] for x in self.buf])
        mx = np.where(np.isfinite(mua), mua, -np.inf).max(0)
        self.buf = []; self.n_dec += 1
        en, amp = self._decide(agg)
        en = np.asarray(en, dtype=bool).copy(); amp = np.asarray(amp, dtype=float).copy()
        if self.ub is not None:
            stop = mx > self.ub
            self.safety_stops += stop.astype(int); self.safe_off = stop
            en = en & ~stop
        self.cur = (en, np.where(en, amp, 0.0))
        return self.cur

    def _base_state(self):
        return {'agg_windows': self.agg, 'n_windows': self.n_win, 'n_decisions': self.n_dec, 'ub_hz': self.ub,
                'safety_stops': self.safety_stops.tolist(), 'safety_off_now': self.safe_off.tolist()}

    def state(self):
        return self._base_state()


class OpenLoop(_Ctrl):
    """fixed amp, always on (SAFETY STOP only when ub_hz is given: --openloop_safety 1)."""
    kind = 'openloop'

    def __init__(self, Bn, amp, agg=1, ub_hz=None):
        self.a = _vec(amp, Bn, float)                   # scalar, or one amplitude per chain (charge-matched arms)
        _Ctrl.__init__(self, Bn, agg, ub_hz)

    def initial(self):
        return np.ones(self.B, dtype=bool), self.a.copy()

    def _decide(self, agg):
        return self.initial()


class GatedFixed(_Ctrl):
    """prereg s4 arm A. Band = baseline mean +- thr SD of the read over the first W pre-stimulation 1 s windows (device off;
    sd_unit 'window' = SD of those 1 s windows, 'aggregate' = SD of their agg-window means). Each decision compares the
    agg-window mean of the read with the band (dir: below / above / abs = which side counts as out). Hysteresis = n_hyst
    CONSECUTIVE decisions: off -> on after n_hyst out-of-band decisions, on -> off after n_hyst in-band decisions. ON at
    on_amp = the commissioning dose."""
    kind = 'gated'

    def __init__(self, Bn, read, W, thr, on_amp, n_hyst, direction, agg=10, ub_hz=None, sd_unit='window'):
        self.read = read; self.W = int(W); self.thr = float(thr); self.on_amp = float(on_amp); self.n_hyst = int(n_hyst)
        self.dir = direction; self.sd_unit = sd_unit; self.hist = []; self.mu = None; self.sd = None
        self.on = np.zeros(Bn, dtype=bool); self.dev = np.full(Bn, np.nan)
        self.n_out = np.zeros(Bn, dtype=int); self.n_in = np.zeros(Bn, dtype=int)
        if self.W < int(agg) or self.W % int(agg):
            raise ValueError('gate_W (%d) must be a positive multiple of agg_windows (%d)' % (self.W, agg))
        if sd_unit == 'aggregate' and self.W < 2 * int(agg):
            raise ValueError('gate_sd_unit aggregate needs gate_W >= 2 x agg_windows')
        if self.n_hyst < 1:
            raise ValueError('gate_hyst_n must be >= 1')
        _Ctrl.__init__(self, Bn, agg, ub_hz)
        self.baseline_done_at = None

    def _window(self, w):
        if self.mu is None:
            self.hist.append(w[self.read])
            if len(self.hist) >= self.W:
                H = np.stack(self.hist)                                           # [W, B]
                if self.sd_unit == 'aggregate':
                    sd = np.nanstd(np.nanmean(H.reshape(self.W // self.agg, self.agg, self.B), 1), 0, ddof=1)
                else:
                    sd = np.nanstd(H, 0, ddof=1)
                self.mu = np.nanmean(H, 0)
                self.sd = np.maximum(np.nan_to_num(sd), 1e-3 * np.abs(self.mu) + 1e-9)
                self.baseline_done_at = self.n_win

    def _decide(self, agg):
        if self.mu is None or self.baseline_done_at == self.n_win:   # the baseline period itself is never a decision
            return self.initial()
        x = agg[self.read]
        z = (x - self.mu) / self.sd
        d = -z if self.dir == 'below' else (z if self.dir == 'above' else np.abs(z))
        fin = np.isfinite(d)
        out = fin & (d > self.thr); inn = fin & ~(d > self.thr)
        self.n_out = np.where(out, self.n_out + 1, np.where(fin, 0, self.n_out))
        self.n_in = np.where(inn, self.n_in + 1, np.where(fin, 0, self.n_in))
        self.on = np.where(self.on, ~(self.n_in >= self.n_hyst), self.n_out >= self.n_hyst)
        self.dev = d
        return self.on.copy(), np.where(self.on, self.on_amp, 0.0)

    def state(self):
        f = (lambda v: None if v is None else np.asarray(v, dtype=float).tolist())
        return dict(self._base_state(), mu=f(self.mu), sd=f(self.sd), sd_unit=self.sd_unit, band_sd=self.thr,
                    on=self.on.tolist(), dev_sd=f(self.dev), n_out=self.n_out.tolist(), n_in=self.n_in.tolist())


class TrackPI(_Ctrl):
    """prereg s4 arm B. u = clip(kp e + ki (I + e), 0, umax), e = target - MUA rate (Hz, agg-window mean); target = the MUA
    rate at the commissioning operating point (a number: --pi_target or op_json mua_hz; never read from the device-off
    windows); umax = the upper bound (largest healthy-safe dose); conditional-integration anti-windup."""
    kind = 'pi'

    def __init__(self, Bn, target, kp, ki, umax, agg=10, ub_hz=None, target_src='given'):
        if target is None or not np.all(np.isfinite(np.asarray(target, dtype=float))):
            raise ValueError('TrackPI needs a numeric commissioning target (never auto)')
        self.target = _vec(float(target), Bn); self.kp = float(kp); self.ki = float(ki); self.umin = 0.0
        self.umax = float(umax); self.target_src = target_src
        self.I = np.zeros(Bn); self.u = np.zeros(Bn); self.e = np.full(Bn, np.nan)
        _Ctrl.__init__(self, Bn, agg, ub_hz)

    def _decide(self, agg):
        x = agg['mua_rate_hz']
        e = np.where(np.isfinite(x), self.target - x, 0.0)
        uu = self.kp * e + self.ki * (self.I + e)
        u = np.clip(uu, self.umin, self.umax)
        integ = ((uu > self.umin) & (uu < self.umax)) | ((uu >= self.umax) & (e < 0)) | ((uu <= self.umin) & (e > 0))
        self.I = np.where(integ, self.I + e, self.I); self.u = u; self.e = e
        return u > 0, u

    def state(self):
        return dict(self._base_state(), target=self.target.tolist(), target_src=self.target_src, kp=self.kp, ki=self.ki,
                    umax=self.umax, I=self.I.tolist(), u=self.u.tolist(), e=self.e.tolist())


class PowerThreshold(_Ctrl):
    """prereg s5 comparator. One contact (FLD), relative power in ONE FIXED band (6-14 Hz); ON at amp (= the matched arm's
    amplitude) when the agg-window mean is above thr. thr = the pct percentile of the OTHER networks' healthy decision
    reads (powref_threshold); one threshold for every fault, no per-fault band."""
    kind = 'power'

    def __init__(self, Bn, thr, amp, agg=10, ub_hz=None, thr_src='given'):
        self.thr = float(thr); self.a = float(amp); self.thr_src = thr_src; self.on = np.zeros(Bn, dtype=bool)
        _Ctrl.__init__(self, Bn, agg, ub_hz)

    def _decide(self, agg):
        x = agg['fld_relpow']
        self.on = np.where(np.isfinite(x), x > self.thr, self.on)
        return self.on.copy(), np.where(self.on, self.a, 0.0)

    def state(self):
        return dict(self._base_state(), thr=self.thr, thr_src=self.thr_src, amp=self.a, on=self.on.tolist())


class RandomTrigger(_Ctrl):
    """A3(p) H1, R4 extra arm: the SAME on-time and dose as a reference gated chain, with the ON decision periods placed at
    random. Chain b is ON for exactly on_counts[b] of the decision periods 1..n_periods (period 0 = the initial off period,
    as in every controller), drawn without replacement from default_rng([seed, 31, b]) (seed = the device seed)."""
    kind = 'random'

    def __init__(self, Bn, on_counts, n_periods, amp, seed, agg=10, ub_hz=None):
        oc = _vec(on_counts, Bn, int); self.n_periods = int(n_periods); self.a = _vec(amp, Bn, float)
        if np.any(oc < 0) or np.any(oc > self.n_periods):
            raise ValueError('on_counts must be in [0, n_periods]')
        self.sched = np.zeros((Bn, self.n_periods + 1), dtype=bool)
        for b in range(Bn):
            pos = np.random.default_rng([int(seed), 31, b]).choice(self.n_periods, size=int(oc[b]), replace=False)
            self.sched[b, 1 + pos] = True
        self.on_counts = oc; self.seed = int(seed)
        _Ctrl.__init__(self, Bn, agg, ub_hz)

    def _decide(self, agg):
        on = self.sched[:, self.n_dec].copy() if self.n_dec <= self.n_periods else np.zeros(self.B, dtype=bool)
        return on, np.where(on, self.a, 0.0)

    def state(self):
        return dict(self._base_state(), on_counts=self.on_counts.tolist(), n_periods=self.n_periods, seed=self.seed)


class Oracle(_Ctrl):
    """knows the fault and its current severity (the ONLY controller given the window clock '_ctx'). amp = dose table (JSON
    {fault: {sev: amp}}, linear in severity) plus an optional trim toward the healthy MUA setpoint (trim_kp * (setpoint -
    MUA rate), default 0). Decides at every window (agg 1) and at trial boundaries (on_trial)."""
    kind = 'oracle'

    def __init__(self, Bn, table, fault, umax, ub_hz=None):
        self.fault = fault; self.umax = float(umax)
        self.setpoint = table.get('setpoint_mua_hz'); self.trim = float(table.get('trim_kp', 0.0))
        d = {float(k): float(v) for k, v in (table.get('dose', {}).get(fault, {}) or {}).items()}
        self.sv = np.array(sorted(d)); self.am = np.array([d[k] for k in sorted(d)]); self.a = np.zeros(Bn)
        _Ctrl.__init__(self, Bn, 1, ub_hz)

    def dose(self, sev):
        if len(self.sv) == 0 or sev <= 0:
            return 0.0
        return float(np.interp(sev, self.sv, self.am))

    def on_trial(self, k, sev):
        self.a = np.clip(np.full(self.B, self.dose(sev)), 0.0, self.umax)
        en = (self.a > 0) & ~self.safe_off
        return en, np.where(en, self.a, 0.0)

    def _decide(self, agg):
        a = np.full(self.B, self.dose(self._ctx['sev']))
        if self.trim and self.setpoint is not None:
            x = agg['mua_rate_hz']
            a = a + self.trim * np.where(np.isfinite(x), float(self.setpoint) - x, 0.0)
        self.a = np.clip(a, 0.0, self.umax)
        return self.a > 0, self.a

    def state(self):
        return dict(self._base_state(), amp=self.a.tolist(), setpoint_mua_hz=self.setpoint, table_sev=self.sv.tolist())


def load_op(path):
    """[W6] commissioning operating point (prereg s4(c)): dose_amp (the chosen dose), mua_hz (blanked MUA rate at that
    dose), upper_bound_amp (largest healthy-safe dose), upper_bound_mua_hz (MUA rate at the upper bound; the SAFETY STOP
    level); optional pi_kp / pi_ki. No healthy-network value may enter it (prereg s4(c), A3(m))."""
    d = json.load(open(path))
    miss = [k for k in ('dose_amp', 'mua_hz', 'upper_bound_amp', 'upper_bound_mua_hz') if k not in d]
    if miss:
        raise SystemExit('[DBS] operating-point JSON %s lacks %s' % (path, miss))
    # [2026-10-04 audit finding 28] mua_hz and upper_bound_mua_hz are ABSOLUTE Hz compared against window_reads
    # mua_rate_hz, which is the MEAN PER-CELL rate over the 32 read cells. interaction_measures.device_window_reads
    # reports a POOLED rate for the same name, 32x larger, so an operating point taken from an M3 read table would put
    # the SAFETY STOP 32x too high and it would never fire. The file must therefore declare its convention, name its
    # network and seed, and not be a placeholder.
    if str(d.get('mua_convention', '')) != 'per_cell_32_read_cells':
        raise SystemExit('[DBS] %s must carry "mua_convention": "per_cell_32_read_cells" (audit finding 28): mua_hz and '
                         'upper_bound_mua_hz are compared against the MEAN PER-CELL read of window_reads, not the pooled '
                         'rate that interaction_measures reports under the same name' % path)
    if 'note' in d and 'SMOKE' in str(d['note']).upper():
        raise SystemExit('[DBS] %s is a SMOKE placeholder (note: %r) and is never a commissioning operating point' % (path, d['note']))
    return d


def powref_threshold(paths, own_net, own_seed, agg, pct=95.0, allow_own=False):
    """[W6 A3(h)] PowerThreshold threshold = the pct percentile of the OTHER networks' healthy decision reads. Each path is
    a dbs_<name>.json from --mode powref; its powref.relpow_windows_per_chain (full 1 s windows, device off) is cut into
    consecutive non-overlapping blocks of agg windows per chain and block-averaged, i.e. the same statistic the controller
    decides on. Refuses the own network (same run directory or same seed) unless allow_own (SMOKE only), a duplicate
    network, or references that disagree on the band."""
    vals, nets, band = [], [], None
    for p in [q for q in paths if q]:
        d = json.load(open(p)); pr = d.get('powref')
        if pr is None:
            raise SystemExit('[DBS] %s has no powref block (make it with --mode powref)' % p)
        if (pr['network'] == own_net or int(pr['seed']) == int(own_seed)) and not allow_own:
            raise SystemExit('[DBS] PowerThreshold reference %s is the OWN network (%s, seed %s): the threshold must come '
                             'from the other networks' % (p, pr['network'], pr['seed']))
        if pr['network'] in nets:
            raise SystemExit('[DBS] duplicate PowerThreshold reference network %s' % pr['network'])
        if band is not None and list(pr['band']) != band:
            raise SystemExit('[DBS] PowerThreshold references disagree on the band')
        band = list(pr['band']); nets.append(pr['network'])
        for seq in pr['relpow_windows_per_chain']:
            x = np.asarray(seq, dtype=float); n = len(x) // int(agg)
            if n:
                v = np.nanmean(x[:n * int(agg)].reshape(n, int(agg)), 1)
                vals.extend(v[np.isfinite(v)].tolist())
    if not vals:
        raise SystemExit('[DBS] PowerThreshold references hold no full %d-window block' % agg)
    return float(np.percentile(vals, pct)), {'networks': nets, 'band': band, 'n_blocks': len(vals), 'agg_windows': int(agg),
                                             'pct': float(pct), 'own_network_allowed_SMOKE': bool(allow_own)}


def make_schedule(kind, K, sstar, rng, rw_start='uniform', ep_init='random', ep_min=20, ep_max=60):
    """[W6 D05] per-trial fault severity, prereg s5 (no task timing, no labels: kind, K, s*, rng only).
    healthy = 0; constant = s*;
    randomwalk = start (uniform on [0, s*] = the stationary law of a reflecting walk, or s*), then N(0, (s*/10)^2) steps per
      trial, REFLECTED at 0 and s*;
    episodic = fault on (s*) / off (0) in blocks whose lengths are uniform on the integers ep_min..ep_max, alternating,
      initial state random (p 0.5), on or off.
    Returns (sev [K], info) with the start value, initial state and block lengths for the log."""
    s = float(sstar)
    info = {'kind': kind, 'sstar': s, 'K': int(K)}
    if kind == 'healthy':
        return np.zeros(K), info
    if kind == 'constant':
        return np.full(K, s), info
    if kind == 'randomwalk':
        sd = s / 10.0
        x = np.empty(K)
        x[0] = rng.uniform(0.0, s) if rw_start == 'uniform' else s
        nref = 0
        for k in range(1, K):
            y = x[k - 1] + rng.normal(0.0, sd)
            while y < 0.0 or y > s:
                y = -y if y < 0.0 else 2.0 * s - y
                nref += 1
            x[k] = y
        info.update({'start_rule': rw_start, 'start_value': float(x[0]), 'step_sd': sd, 'bounds': [0.0, s],
                     'boundary': 'reflecting', 'n_reflections': nref})
        return x, info
    if kind == 'episodic':
        on = bool(rng.rand() < 0.5) if ep_init == 'random' else (ep_init == 'on')
        info.update({'init_rule': ep_init, 'initial_state': 'on' if on else 'off', 'block_min': int(ep_min),
                     'block_max': int(ep_max)})
        out, blocks, st = [], [], on
        while len(out) < K:
            L = int(rng.randint(int(ep_min), int(ep_max) + 1))
            blocks.append([('on' if st else 'off'), L]); out.extend([s if st else 0.0] * L); st = not st
        info['blocks'] = blocks
        info['last_block_truncated_to'] = int(K - (len(out) - blocks[-1][1]))
        return np.array(out[:K]), info
    raise SystemExit('[DBS] unknown schedule %r' % kind)


# ------------------------------------------------------------------ [W6] statistics: paired bootstrap, level / shape, M1
def boot_idx(n, nboot, seed):
    """[W6 D04] nboot x n resample indices (paired: the same rows index every arm)."""
    return np.random.RandomState(int(seed)).randint(0, int(n), size=(int(nboot), int(n)))


def ci(point, samples):
    s = np.asarray(samples, dtype=float); s = s[np.isfinite(s)]
    return {'point': (None if point is None or not np.isfinite(point) else float(point)),
            'lo': float(np.percentile(s, 2.5)) if s.size else None, 'hi': float(np.percentile(s, 97.5)) if s.size else None,
            'n_boot_finite': int(s.size)}


def excl0(c):
    return bool(c['lo'] is not None and c['hi'] is not None and (c['lo'] > 0 or c['hi'] < 0))


def _rf(t, f, h):
    d = h - f
    return (t - f) / d if d != 0 else float('nan')


def shape_rule(G, ctx, n_perm=200, seed=0):
    """[W6 D03] Methods level / shape rule on the late-delay gain pattern (spec 19c), line for line the shape_rule block of
    interaction_measures.gain_level_shape with the same rng sequence (test_w6_harness checks equality): G [N, n_e] = the
    late-delay mean E gain per trial; shape = pattern minus its own cell mean; between-context distance of the unit mean
    shapes vs an n_perm context-label permutation null, and the half-sample between-context distance vs the within-context
    split-half distance. pass = p_perm < 0.05 AND half-sample between >= 2 x within."""
    rng = np.random.default_rng(seed)
    Gf = np.asarray(G, dtype=np.float32)
    Sw = (Gf - Gf.mean(axis=1, keepdims=True)).astype(np.float64)
    ctx = np.asarray(ctx).astype(int).ravel()
    N = Sw.shape[0]
    hA = np.zeros(N, bool)
    for c in (0, 1):
        ii = rng.permutation(np.nonzero(ctx == c)[0])
        hA[ii[: ii.size // 2]] = True
    hB = ~hA

    def _du(m0, m1):
        return float(np.linalg.norm(m0 / (np.linalg.norm(m0) + 1e-12) - m1 / (np.linalg.norm(m1) + 1e-12)))
    d_ctx = _du(Sw[ctx == 0].mean(0), Sw[ctx == 1].mean(0))
    d_bh = float(np.mean([_du(Sw[hA & (ctx == 0)].mean(0), Sw[hB & (ctx == 1)].mean(0)),
                          _du(Sw[hB & (ctx == 0)].mean(0), Sw[hA & (ctx == 1)].mean(0))]))
    d_w = float(np.mean([_du(Sw[hA & (ctx == c)].mean(0), Sw[hB & (ctx == c)].mean(0)) for c in (0, 1)]))
    dn = np.empty(n_perm)
    for i in range(n_perm):
        cp_ = rng.permutation(ctx)
        dn[i] = _du(Sw[cp_ == 0].mean(0), Sw[cp_ == 1].mean(0))
    p = float((1 + np.sum(dn >= d_ctx)) / (1 + n_perm))
    return {"d_ctx": d_ctx, "d_between_half": d_bh, "d_within": d_w, "d_null_p95": float(np.percentile(dn, 95)), "p_perm": p,
            "ratio_to_within": (d_bh / d_w) if d_w > 0 else None, "pass": bool(p < 0.05 and d_bh >= 2.0 * d_w),
            "rule": "p_perm < 0.05 AND half-sample between-context distance >= 2 x within-context; 2 of 3 seeds",
            "n_perm": int(n_perm), "n_trials": int(N)}


def m1_operator(H, F, nboot=1000, seed=0, n_perm=200, win='gcue'):
    """[W6 D03] prereg s1 operator ground truth, fault F minus healthy H, paired over the SAME trials (dict arrays with one row
    per trial: 'gcue' / 'glate' [n, n_e] cue-window / late-delay E gain (win picks; A4(1): cue primary for v2, late reported
    beside by m1_both), 'ctx' [n], 'drive' [n, 2] = trial-mean transmitted MD1->PV and MD2->VIP
    current). level = relative change of the mean E gain above rest (GAIN_REST); pattern = change of dir_corr (the
    correlation of the fault's per-context gain-difference map with the healthy one; healthy vs itself = 1) plus the
    level / shape rule on each arm; drive = relative change of each transmitted current. Classification as prereg s1:
    LEVEL |level| >= 10 % CI excl 0; PATTERN dir_corr change <= -0.2 CI excl 0 with |level| < 10 %; DRIVE either current
    |change| >= 20 % CI excl 0; >1 = mixed; 0 = none."""
    n = len(H['ctx'])
    if len(F['ctx']) != n or not np.array_equal(H['ctx'], F['ctx']):
        raise ValueError('m1_operator needs the same trials in both arms')
    c = np.asarray(H['ctx']).astype(int)
    Hg = np.asarray(H[win], dtype=np.float64); Fg = np.asarray(F[win], dtype=np.float64)
    lh = Hg.mean(1) - GAIN_REST; lf = Fg.mean(1) - GAIN_REST
    dh = np.asarray(H['drive'], dtype=np.float64); df = np.asarray(F['drive'], dtype=np.float64)
    m0, m1 = (c == 0).astype(float), (c == 1).astype(float)

    def stats(w):                              # w = resample counts per trial (bincount), so means are weighted sums
        sw = w.sum()
        lev = (w @ lf) / (w @ lh) - 1.0 if (w @ lh) != 0 else np.nan
        a0, a1 = w * m0, w * m1
        if a0.sum() > 0 and a1.sum() > 0:
            dF = (a0 @ Fg) / a0.sum() - (a1 @ Fg) / a1.sum(); dH = (a0 @ Hg) / a0.sum() - (a1 @ Hg) / a1.sum()
            dir_ = _corr(dF, dH); dir_ = np.nan if dir_ is None else dir_
        else:
            dir_ = np.nan
        drv = (w @ df) / (w @ dh) - 1.0 if sw > 0 else np.full(2, np.nan)
        return lev, dir_ - 1.0, drv[0], drv[1]
    pt = stats(np.ones(n))
    bs = np.array([stats(np.bincount(ix, minlength=n).astype(float)) for ix in boot_idx(n, nboot, seed)])
    names = ('level_rel', 'dir_corr_change', 'drive_md1_pv_rel', 'drive_md2_vip_rel')
    out = {k: ci(pt[i], bs[:, i]) for i, k in enumerate(names)}
    out['dir_corr_point'] = None if not np.isfinite(pt[1]) else float(pt[1] + 1.0)
    out['shape_rule_fault'] = shape_rule(F[win], c, n_perm, seed)
    out['shape_rule_healthy'] = shape_rule(H[win], c, n_perm, seed)
    out['gain_window'] = {'gcue': 'cue', 'glate': 'late delay'}[win]
    L, P, D1, D2 = (out[k] for k in names)
    lvl = abs(L['point'] or 0) >= 0.10 and excl0(L)
    pat = (P['point'] is not None and P['point'] <= -0.2 and P['hi'] is not None and P['hi'] < 0 and abs(L['point'] or 0) < 0.10)
    drv = any(abs(d['point'] or 0) >= 0.20 and excl0(d) for d in (D1, D2))
    cls = [k for k, v in (('level', lvl), ('pattern', pat), ('drive', drv)) if v]
    out['flags'] = {'level': bool(lvl), 'pattern': bool(pat), 'drive': bool(drv)}
    out['class'] = 'none' if not cls else (cls[0] if len(cls) == 1 else 'mixed')
    out['class_detail'] = cls
    out['n_trials'] = int(n); out['nboot'] = int(nboot); out['unit'] = 'trial (paired)'
    return out


def boot_operator_recovery(H, B, T, nboot=1000, seed=0, win='gcue'):
    """[2026-10-04, prereg s2 route selection] OPERATOR recovery fraction with a CI, for the faults whose behavioural cost
    A3(e) suppresses. H / B / T are the per-trial dicts of the healthy reference, the untreated fault base and the treated
    arm, all on the SAME trials (cid 0), so one resample index set serves all three.

    For each operator measure m (E gain level above rest in `win`, transmitted MD1->PV current, transmitted MD2->VIP
    current): RF_m = (m_treated - m_base) / (m_healthy - m_base), the same form as the behavioural RF. 1 means the arm put
    the operator back where healthy is, 0 means it did nothing, negative means it moved further away. The denominator is
    the fault's own damage to that measure, so an undamaged measure gives a NaN rather than a flattering number: a
    denominator smaller than `min_damage` of the healthy value is reported as not_damaged and never scored.
    """
    n = len(H['ctx'])
    if not (len(B['ctx']) == len(T['ctx']) == n):
        raise ValueError('boot_operator_recovery needs the same trials in all three arms')
    g = {k: np.asarray(v[win], dtype=np.float64).mean(1) - GAIN_REST for k, v in (('h', H), ('b', B), ('t', T))}
    d = {k: np.asarray(v['drive'], dtype=np.float64) for k, v in (('h', H), ('b', B), ('t', T))}
    I = boot_idx(n, nboot, seed)
    out = {'unit': 'trial (paired)', 'nboot': nboot, 'gain_window': {'gcue': 'cue', 'glate': 'late delay'}[win],
           'definition': 'RF_m = (treated - untreated) / (healthy - untreated) per operator measure'}
    series = [('gain_level', g['h'], g['b'], g['t'])]
    for j, nm in enumerate(('drive_md1_pv', 'drive_md2_vip')):
        series.append((nm, d['h'][:, j], d['b'][:, j], d['t'][:, j]))
    for nm, h_, b_, t_ in series:
        dam = float(h_.mean() - b_.mean())
        rel = abs(dam) / max(abs(float(h_.mean())), 1e-12)
        # [2026-10-04 FIX, found by D12] the floor was 2 %, which let a barely-moved measure through and the recovery ratio
        # then explodes (s404 gain_half MD2->VIP read +2.3 to +3.0 because its denominator was just above the old floor).
        # 10 % of the healthy value is the floor, and the damage magnitude is reported on every scored row regardless.
        if rel < 0.10:                        # the fault did not move this measure by 10 % of healthy: nothing to recover
            out[nm] = {'not_damaged': True, 'damage_abs': dam, 'damage_rel_to_healthy': rel}
            continue
        pt = (float(t_.mean()) - float(b_.mean())) / dam
        floor = 0.10 * max(abs(float(h_.mean())), 1e-12)      # [2026-10-04 audit C5] same floor on every resample
        bs = []
        for i in I:
            di = h_[i].mean() - b_[i].mean()
            bs.append((t_[i].mean() - b_[i].mean()) / di if abs(di) >= floor and np.sign(di) == np.sign(dam) else np.nan)
        o = ci(pt, bs); o.update({'not_damaged': False, 'damage_abs': dam, 'damage_rel_to_healthy': rel,
                                  'n_boot_floored_out': int(sum(1 for v in bs if v != v)),
                                  'healthy': float(h_.mean()), 'untreated': float(b_.mean()), 'treated': float(t_.mean())})
        out[nm] = o
    return out


def m1_both(H, F, nboot=1000, seed=0, n_perm=200):
    """[2026-10-04, A4(1)] M1 on the CUE-window gain (primary: governs class) with the late-delay result beside it."""
    out = m1_operator(H, F, nboot, seed, n_perm, win='gcue')
    out['late_window'] = m1_operator(H, F, nboot, seed, n_perm, win='glate')
    return out


def m3ii_shuffle_null(features, labels, groups, n_perm=200, seed=0, **kw):
    """[W6 A3(p) H3] shuffled-label null for operator identification (prereg s3(ii)): the observed leave-one-network-out
    accuracy (interaction_measures.operator_identification; 'mixed' is just another class, A3(k)) against n_perm refits
    with the labels permuted WITHIN each network (as in operator_identification n_perm). Offline; returns the null too."""
    obs = IM.operator_identification(features, labels, groups, n_perm=0, rng_seed=seed, **kw)
    lab = np.asarray(labels); grp = np.asarray(groups); rng = np.random.default_rng(seed)
    nul = np.empty(int(n_perm))
    for i in range(int(n_perm)):
        yp = lab.copy()
        for g in np.unique(grp):
            ix = np.nonzero(grp == g)[0]
            yp[ix] = rng.permutation(lab[ix])
        nul[i] = IM.operator_identification(features, yp, groups, classes=obs['classes'], n_perm=0, rng_seed=seed, **kw)['accuracy']
    return {'accuracy': obs['accuracy'], 'balanced_accuracy': obs['balanced_accuracy'], 'classes': obs['classes'],
            'chance': obs['chance'], 'null_mean': float(np.nanmean(nul)), 'null_p95': float(np.nanpercentile(nul, 95)),
            'p': float((1 + np.sum(nul >= obs['accuracy'])) / (1 + len(nul))), 'n_perm': int(n_perm), 'null': nul.tolist(),
            'pass_0p60': bool(obs['accuracy'] >= 0.60), 'confusion': np.asarray(obs['confusion']).tolist()}


# ------------------------------------------------------------------ [W6 A3(i)] one charge unit, probe amplitude, matching
def charge_factors(model, n_rnn, n_e, dt_sub_ms):
    """ONE CHARGE UNIT for dc and pulsed arms: q = model input current (i_total units) x ms x cells.
    dc: the device adds I to i_total of each target cell every substep -> q = |I| x n_target x dt per substep.
    pulse: the device adds dv = amp x v_gap directly to the membrane. A current I held for one substep enters i_syn
      (i_syn <- (1 - a_syn) i_syn + I, total i_syn area I / a_syn) and moves v by a_mem R i_syn per substep, so the
      non-leaky dv of charge q = I x dt is a_mem R q / (a_syn dt); the pulse of dv therefore carries
      q = dv x a_syn / (a_mem R) x dt per cell. a_mem is per cell (alpha_mem_heterogeneous; MD has md_tau_mem, E cells are
      heterogeneous), so the factor is summed over the target cells: K_target = sum_i a_syn / (a_mem_i R) x dt and
      q_pulse = amp x v_gap x K_target per pulse. Pulse COUNT is kept separate."""
    _f = lambda x: float(x.detach().double().mean()) if torch.is_tensor(x) else float(np.mean(x))   # noqa: E731 (no float32 detour)
    am = getattr(model, 'alpha_mem_heterogeneous', None)
    am = am.detach().double().cpu().numpy() if am is not None else np.full(n_rnn + int(model.n_md), _f(model.alpha_mem))
    a_syn = _f(model.alpha_syn_ex); R = float(model.R)
    k = a_syn / (am * R) * float(dt_sub_ms)                                 # q per unit dv, per cell
    n_md = int(model.n_md); n_md1 = int(getattr(model, 'n_md1', n_md // 2))
    cols = {'all_md': np.arange(n_rnn, n_rnn + n_md), 'md1': np.arange(n_rnn, n_rnn + n_md1),
            'md2': np.arange(n_rnn + n_md1, n_rnn + n_md), 'pfc_e': np.arange(0, n_e)}
    return {'unit': 'model input current (i_total units) x ms x cells', 'dt_sub_ms': float(dt_sub_ms), 'alpha_syn_ex': a_syn,
            'R': R, 'alpha_mem_md_mean': float(am[n_rnn:].mean()), 'alpha_mem_e_mean': float(am[:n_e].mean()),
            'K_per_dv_per_pulse': {t: float(k[c].sum()) for t, c in cols.items()},
            'n_target': {t: int(len(c)) for t, c in cols.items()},
            'q_dc_per_unit_current_cell_substep': float(dt_sub_ms),
            'formula': 'q_pulse = amp x v_gap x K_per_dv_per_pulse[target] per pulse; q_dc = |dc| x n_target x dt_ms per substep'}


def q_of_device(raw, target, v_gap, CF):
    """device charge dict (ChainBank.charge, per chain) -> q in the one unit. raw['md'] = sum amp x n_target over pulses (the
    'md' key also carries pfc_e region pulses), raw['dc'] = sum |dc| x n_target over substeps."""
    kp = CF['K_per_dv_per_pulse'][target] / CF['n_target'][target]          # mean per-cell factor x 1 cell
    return np.asarray(raw['md'], dtype=float) * float(v_gap) * kp + np.asarray(raw['dc'], dtype=float) * CF['dt_sub_ms']


def amp_for_q(q_per_pulse_target, target, v_gap, CF):
    """amplitude whose single pulse carries q_per_pulse_target (one unit) on `target` (charge matching across targets / rates)."""
    return float(q_per_pulse_target) / (float(v_gap) * CF['K_per_dv_per_pulse'][target])


def probe_amp(sigma_md1_field, k_sigma, v_gap, CF):
    """A3(l) probe: a single 1-substep current delta of k x sigma (sigma = per-trial SD of the MD1 field, i.e. the MD1-mean
    i_syn, over the delay window, then the mean over trials: train.py --audit_delta_impulse sigma_ongoing) into every MD
    cell, expressed as the vkick of the same charge: dv = a_mem_MD R (k sigma) / a_syn -> amp = dv / v_gap."""
    dv = CF['alpha_mem_md_mean'] * CF['R'] * float(k_sigma) * float(sigma_md1_field) / CF['alpha_syn_ex']
    return float(dv / float(v_gap))


# ------------------------------------------------------------------ [W6 D04] append-only arm-count ledger + provenance
LEDGER_COLS = ('timestamp', 'name', 'ckpt', 'mode', 'arm', 'n_trials', 'B', 'K', 'pid', 'device', 'MD_EXPRESSION_FRACTION',
               'DISEASE_PERTURBATION_STRICT', 'smoke', 'script')


def env_prov(device):
    return {'pid': os.getpid(), 'device': str(device), 'host': os.uname()[1] if hasattr(os, 'uname') else '',
            'MD_EXPRESSION_FRACTION': os.environ.get('MD_EXPRESSION_FRACTION', 'unset (default %s)' % getattr(DP, 'MD_EXPRESSION_FRACTION', '?')),
            'MD_EXPRESSION_FRACTION_effective': getattr(DP, 'MD_EXPRESSION_FRACTION', None),
            'DISEASE_PERTURBATION_STRICT': os.environ.get('DISEASE_PERTURBATION_STRICT', 'unset (default 1)'),
            'CUDA_VISIBLE_DEVICES': os.environ.get('CUDA_VISIBLE_DEVICES', ''), 'EVAL_GPU': os.environ.get('EVAL_GPU', ''),
            'OMP_NUM_THREADS': os.environ.get('OMP_NUM_THREADS', ''), 'script': os.path.abspath(__file__)}


def ledger_append(path, row):
    """one line per arm run, never rewritten (header written once when the file is created)."""
    new = not os.path.exists(path)
    with open(path, 'a') as f:
        if new:
            f.write('\t'.join(LEDGER_COLS) + '\n')
        f.write('\t'.join(str(row.get(c, '')).replace('\t', ' ') for c in LEDGER_COLS) + '\n')


def gbar_snapshot(model):
    """[W6 D04] the F2 per-E-cell EMA buffer (frozen at eval): None when the model has no gbar_e (F2 off at construction)."""
    g = getattr(model, 'gbar_e', None)
    if g is None:
        return None
    a = g.detach().double().cpu().numpy()
    return {'sha1': hashlib.sha1(np.ascontiguousarray(g.detach().cpu().numpy()).tobytes()).hexdigest(), 'n': int(a.size),
            'mean': float(np.nanmean(a)), 'min': float(np.nanmin(a)), 'max': float(np.nanmax(a)), 'n_nan': int(np.isnan(a).sum())}


def shuffle_trial_labels(tr, Bn, nfr, rs):
    """[W6 D04 leakage audit] permute every label-like field of a generated trial (target, modality / polarity / context,
    rule ids, targets y...) across the batch, leaving x (what the network sees) and epochs untouched. Returns the names."""
    perm = rs.permutation(Bn)
    while Bn > 1 and np.array_equal(perm, np.arange(Bn)):
        perm = rs.permutation(Bn)
    done = []
    for k, v in list(vars(tr).items()):
        if k in ('x', 'epochs') or not isinstance(v, np.ndarray) or v.ndim == 0:
            continue
        if v.shape[0] == Bn and v.shape[0] != nfr:
            setattr(tr, k, v[perm]); done.append(k)
        elif v.ndim >= 2 and v.shape[0] == nfr and v.shape[1] == Bn:
            setattr(tr, k, v[:, perm]); done.append(k)
    return done


def boot_map_arrays(a_, b_, h_, nboot, labels=(None, None, None)):
    """unit = TRIAL (chain element), paired: every arm of a map shares cid 0, so trial (k, b) is the same trial in the
    arm, its untreated fault base and the healthy reference. 95 % CI from nboot resamples of the trials."""
    Bn, K = a_['B'], a_['K']
    cond = np.repeat(np.asarray(a_['conds']), Bn)
    sets = {'all': np.arange(K * Bn), 'conflict': np.nonzero(cond == 'conflict')[0], 'easy': np.nonzero(cond == 'easy')[0]}
    fl = lambda x: x.reshape((K * Bn,) + x.shape[2:]).astype(np.float64)   # noqa: E731
    ca, cb, chh = fl(a_['cor']), fl(b_['cor']), fl(h_['cor'])
    ra, rh = fl(a_['rates']), fl(h_['rates']); qa, na = fl(a_['q']), fl(a_['npulse'])
    o = {'unit': 'trial (paired across arms, cid 0)', 'nboot': nboot, 'arm': labels[0], 'base': labels[1], 'healthy_ref': labels[2]}
    for sn, ss in sets.items():
        if not len(ss):
            continue
        I = ss[boot_idx(len(ss), nboot, 20261002 + len(ss))]
        o['acc_' + sn] = ci(ca[ss].mean(), ca[I].mean(1))
        o['dacc_%s_pp_vs_base' % sn] = ci(100 * (ca[ss] - cb[ss]).mean(), 100 * (ca[I] - cb[I]).mean(1))
        o['dacc_%s_pp_vs_healthy' % sn] = ci(100 * (ca[ss] - chh[ss]).mean(), 100 * (ca[I] - chh[I]).mean(1))
        if sn == 'conflict':
            o['RF_conflict'] = ci(_rf(ca[ss].mean(), cb[ss].mean(), chh[ss].mean()),
                                  [_rf(ca[i].mean(), cb[i].mean(), chh[i].mean()) for i in I])
            o['fault_cost_conflict_pp'] = ci(100 * (chh[ss] - cb[ss]).mean(), 100 * (chh[I] - cb[I]).mean(1))
    I = boot_idx(K * Bn, nboot, 20261003)
    for i, p in enumerate(PN):
        o['rate_%s_hz' % p] = ci(ra[:, i].mean(), ra[I, i].mean(1))
        o['rate_%s_pct_vs_healthy' % p] = ci(100 * (ra[:, i].mean() / rh[:, i].mean() - 1),
                                             100 * (ra[I, i].mean(1) / rh[I, i].mean(1) - 1))
    o['q_per_trial'] = ci(qa.mean(), qa[I].mean(1)); o['pulses_per_trial'] = ci(na.mean(), na[I].mean(1))
    hd = o.get('dacc_conflict_pp_vs_healthy')
    if a_['fault'] == 'none' and hd:
        o['healthy_safe'] = bool(hd['point'] is not None and hd['point'] >= -1.0 and hd['lo'] is not None and hd['lo'] > -2.0)
    return o


ARM_RE = re.compile(r'^MAP_(?P<fault>[^@]+)@(?P<sev>-?[\d.]+)_(?P<atag>.+)$')
COMP_RE = re.compile(r'^(?P<atag>.+?)_(?P<comp>REGION125|BAND[\d.]+)$')


def parse_map_json(paths):
    """[2026-10-04] M2 arm rows from one network's map JSONs: {fault: {atag: {comp_or_'': row}}} plus the network id.
    A row carries RF_conflict, dacc CIs, q_per_trial, the rates and (healthy state only) healthy_safe."""
    out, net, seeds = {}, None, set()
    for pth in paths:
        d = json.load(open(pth))
        if d.get('smoke_only'):
            raise SystemExit('[DBS] %s is SMOKE: never used for inference (prereg s7)' % pth)
        seeds.add(d['seed']); net = net or os.path.basename(os.path.dirname(d['ckpt']))
        for lab, bo in (d.get('bootstrap_map') or {}).items():
            m = ARM_RE.match(lab)
            if not m or lab.endswith('_untreated'):
                continue
            atag, comp = m.group('atag'), ''
            cm = COMP_RE.match(atag)
            if cm:
                atag, comp = cm.group('atag'), cm.group('comp')
            row = dict(bo); row['label'] = lab; row['sev'] = float(m.group('sev')); row['source'] = os.path.basename(pth)
            key = '%s@%s' % (m.group('fault'), m.group('sev'))
            prev = out.setdefault(key, {}).setdefault(atag, {}).get(comp)
            if prev is not None and prev['label'] != lab:
                raise SystemExit('[DBS] duplicate arm %s / %s in %s and %s' % (key, comp or atag, prev['source'], row['source']))
            out[key][atag][comp] = row
    if len(seeds) != 1:
        raise SystemExit('[DBS] one network per --sel_json entry, got seeds %s' % sorted(seeds))
    return {'network': net, 'seed': seeds.pop(), 'states': out}


def select_arms(P, targets=('all_md',), rf_min=0.3, min_boot=900, require_expressed=True):
    """[2026-10-04, prereg s2 verbatim] per fault state of ONE network: among DEPLOYABLE arms (target in `targets`) that are
    HEALTHY-SAFE (the same atag on the healthy state: dAcc conflict point >= -1 pp and CI lo > -2 pp) and have RF CI lo > 0,
    the winner is the largest RF per unit charge; arms whose RF CIs overlap the leader's are TIED and the lower-charge one
    wins. A state with no arm reaching RF >= rf_min with CI excluding 0 is WITHHOLD. Comparators (REGION125 / BAND*) are
    never selected; the winner's own comparator rows are reported beside it."""
    H = {a: r.get('') for a, r in P['states'].get('none@0', {}).items()}
    out = {}
    for key, arms in sorted(P['states'].items()):
        if key == 'none@0':
            continue
        rows, excl = [], []
        # [2026-10-04 audit fix (e)] A3(e) in code, not by reporting discipline: a fault whose own cost CI includes 0 is
        # NOT EXPRESSED on this network, so no arm is selected and no RF is reported (md_hypofunction substitutes in R4).
        cost = next((v[''].get('fault_cost_conflict_pp') for v in arms.values() if v.get('')), None)
        if require_expressed and not (cost and excl0(cost)):
            out[key] = {'not_expressed': True, 'fault_cost_conflict_pp': cost, 'withhold': True, 'winner': None,
                        'n_arms_scored': 0, 'n_arms_excluded': len(arms), 'excluded': [], 'arms': [],
                        'rule': 'A3(e): the fault cost CI includes 0, so the fault is not expressed here'}
            continue
        for atag, comps in sorted(arms.items()):
            r = comps.get('')
            if r is None:
                continue
            if not any(('_%s_' % t) in ('_%s_' % atag) or ('_%s_d' % t) in atag for t in targets):
                excl.append([atag, 'bound target (not deployable)']); continue
            h = H.get(atag)
            if h is None:
                excl.append([atag, 'no healthy row at this dose']); continue
            if not h.get('healthy_safe'):
                excl.append([atag, 'not healthy-safe (healthy dAcc %s)' % (h.get('dacc_conflict_pp_vs_healthy') or {}).get('point')]); continue
            rf = r.get('RF_conflict') or {}
            if rf.get('lo') is None or rf['lo'] <= 0:
                excl.append([atag, 'RF CI includes 0 (RF %s)' % rf.get('point')]); continue
            if rf.get('n_boot_finite') is not None and rf['n_boot_finite'] < min_boot:
                # [fix (d)] _rf is NaN whenever a resample gives healthy == faulted, so a barely expressed fault could
                # otherwise show a confident-looking CI built from a handful of surviving resamples.
                excl.append([atag, 'RF CI rests on %d finite resamples, below %d' % (rf['n_boot_finite'], min_boot)])
                continue
            q = (r.get('q_per_trial') or {}).get('point')
            if not q or not np.isfinite(q) or q <= 0:
                # [fix (c)] rf_per_charge is undefined, and the old sort key fell back to atag order with RF ignored.
                excl.append([atag, 'charge per trial is %r, so RF per unit charge is undefined' % q])
                continue
            rows.append({'atag': atag, 'RF': rf, 'q_per_trial': q, 'rf_per_charge': (None if not q else rf['point'] / q),
                         'label': r['label'], 'healthy_dacc_conflict_pp': h.get('dacc_conflict_pp_vs_healthy'),
                         'dacc_conflict_pp_vs_base': r.get('dacc_conflict_pp_vs_base'),
                         'operator_recovery_class': (r.get('operator_recovery') or {}).get('class'),
                         'comparators': {c: {'RF_conflict': v.get('RF_conflict'), 'q_per_trial': v.get('q_per_trial')}
                                         for c, v in arms[atag].items() if c}})
        reach = [x for x in rows if (x['RF'].get('point') or 0) >= rf_min and (x['RF'].get('lo') or 0) > 0]
        # [fix (b)] when the class is treatable the DEPLOYED arm must itself clear the bar. Read literally the prereg is two
        # separate tests, which allowed a treatable class to report an arm at a tenth of the bar (P 0.60 q 10 vs
        # Q 0.10 [0.02, 0.18] q 1 returned Q). The conservative reading is taken.
        pool = reach if reach else rows

        def overlap(x, y):
            return (x['RF']['lo'] <= y['RF']['hi']) and (x['RF']['hi'] >= y['RF']['lo'])
        best, tied, seen = None, [], set()
        if pool:
            best = max(pool, key=lambda x: x['rf_per_charge'])
            while True:
                # [fix (a)] iterate the tie rule to a FIXED POINT. One pass compares every arm to the ORIGINAL leader, so a
                # third arm that ties the arm which displaced it, and is cheaper, was never seen (X 0.60 [0.50, 0.70] q 10,
                # Y 0.40 [0.35, 0.52] q 8, Z 0.28 [0.24, 0.44] q 5 returned Y although Z ties Y and is cheaper).
                seen.add(best['atag'])
                tied = [x for x in pool if x is not best and overlap(x, best)]
                cheaper = [x for x in tied if x['q_per_trial'] < best['q_per_trial'] and x['atag'] not in seen]
                if not cheaper:
                    break
                best = min(cheaper, key=lambda x: x['q_per_trial'])
        out[key] = {'n_arms_scored': len(rows), 'n_arms_excluded': len(excl), 'excluded': excl, 'arms': rows,
                    'withhold': not reach, 'rf_min': rf_min, 'not_expressed': False,
                    'fault_cost_conflict_pp': cost, 'min_boot_finite': min_boot,
                    'winner': (None if not reach else best), 'tied_with_winner': [x['atag'] for x in tied],
                    'rule': 'prereg s2: healthy-safe, RF CI lo > 0, largest RF per unit charge, ties to lower charge; WITHHOLD if no RF >= %g with CI excluding 0' % rf_min}
    return out


def phase_deliverability(npz_path, labels, band, target_deg, tol_deg=45.0, min_frac=0.85, fs=500.0):
    """[2026-10-04, addendum A1] offline deliverability of a phase_locked arm, scored against an ACAUSAL zero-phase
    reference, which is what A1 specifies and what no device can compute. Per arm label: take the saved field (raw, as the
    device was fed it), linearly gap-fill the blanked samples, band-pass it zero-phase and take the Hilbert phase, then read
    that phase at every substep where the device actually delivered a pulse. DELIVERABLE if >= min_frac of pulses lie within
    +-tol_deg of the target. Also returns the circular mean and resultant length of the delivered phases, and the fraction a
    uniform placement would score (2*tol/360), so a near-chance result is visible as such."""
    Z = np.load(npz_path)
    lo, hi = float(band[0]), float(band[1])
    tol = np.deg2rad(tol_deg); tgt = np.deg2rad(target_deg)
    out = {}
    for lab in labels:
        need = [lab + '|fld', lab + '|pulse', lab + '|blank']
        if any(k not in Z for k in need):
            out[lab] = {'scored': False, 'why': 'NPZ lacks %s (needs --save_raw 1 and npz_lite 0)' % [k for k in need if k not in Z]}
            continue
        F = np.asarray(Z[lab + '|fld'], float); P = np.asarray(Z[lab + '|pulse']).astype(bool); Bk = np.asarray(Z[lab + '|blank']).astype(bool)
        err, nb = [], 0
        for b in range(F.shape[1]):
            g = np.nonzero(P[:, b])[0]
            if not g.size:
                continue
            ph = IM._bandpass_phase(IM.gapfill_linear(F[:, b], Bk[:, b]), fs, lo, hi)
            err.append(np.angle(np.exp(1j * (ph[g] - tgt)))); nb += 1
        if not err:
            out[lab] = {'scored': False, 'why': 'no pulses in the record'}
            continue
        e = np.concatenate(err)
        frac = float((np.abs(e) <= tol).mean())
        R = np.exp(1j * e).mean()
        out[lab] = {'scored': True, 'n_pulses': int(e.size), 'n_chains': nb, 'band': [lo, hi], 'target_deg': float(target_deg),
                    'tol_deg': float(tol_deg), 'frac_within_tol': frac, 'min_frac': float(min_frac),
                    'deliverable': bool(frac >= min_frac), 'chance_frac': float(2.0 * tol_deg / 360.0),
                    'mean_phase_error_deg': float(np.rad2deg(np.angle(R))), 'resultant_length': float(np.abs(R)),
                    'reference': 'acausal zero-phase Butterworth + Hilbert on the linearly gap-filled field (A1)'}
    return out


def boot_rf_diff(a_, c_, b_, h_, nboot, labels=(None, None)):
    """[2026-10-04, fixes the missing difference test] PAIRED RF difference between two arms of the SAME map run, on
    CONFLICT trials: both arms, the untreated fault base and the healthy reference share cid 0, so trial (k, b) is the same
    trial everywhere and one resample index set serves all four. A4 ("the policy must beat it, RF difference CI excluding
    0"), prereg s2 route selection and prereg s5 are all stated as a difference CI, which comparing two overlapping
    per-arm CIs does not test."""
    Bn, K = a_['B'], a_['K']
    cond = np.repeat(np.asarray(a_['conds']), Bn)
    ss = np.nonzero(cond == 'conflict')[0]
    if not len(ss):
        return {'unit': 'trial (paired)', 'arms': list(labels), 'why': 'no conflict trials in this run'}
    fl = lambda x: x.reshape((K * Bn,) + x.shape[2:]).astype(np.float64)   # noqa: E731
    ca, cc, cb, ch = fl(a_['cor']), fl(c_['cor']), fl(b_['cor']), fl(h_['cor'])
    qa, qc = fl(a_['q']), fl(c_['q'])
    I = ss[boot_idx(len(ss), nboot, 20261007 + len(ss))]
    d_rf = ci(_rf(ca[ss].mean(), cb[ss].mean(), ch[ss].mean()) - _rf(cc[ss].mean(), cb[ss].mean(), ch[ss].mean()),
              [_rf(ca[i].mean(), cb[i].mean(), ch[i].mean()) - _rf(cc[i].mean(), cb[i].mean(), ch[i].mean()) for i in I])
    d_acc = ci(100 * (ca[ss] - cc[ss]).mean(), 100 * (ca[I] - cc[I]).mean(1))
    return {'unit': 'trial (paired, conflict only)', 'nboot': nboot, 'arm': labels[0], 'other': labels[1],
            'RF_diff_arm_minus_other': d_rf, 'dacc_conflict_pp_arm_minus_other': d_acc,
            'arm_beats_other': bool(excl0(d_rf) and (d_rf['point'] or 0) > 0), 'excludes_0': bool(excl0(d_rf)),
            'q_per_trial_arm': float(qa.mean()), 'q_per_trial_other': float(qc.mean()),
            'q_ratio_other_over_arm': float(qc.mean() / qa.mean()) if qa.mean() else None}


def boot_chain_arrays(arms, unt, hea, nboot):
    """unit = SEQUENCE: chain element b of repetition r is one sequence of K trials (prereg s5, A3(j)); arms / unt / hea
    are lists of per-chain array dicts, one per repetition (same cid within a repetition = the same trials and
    schedule)."""
    def seqs(labs):
        c_, n_, ca_, na_, q_, qh_, np_, rt_ = [], [], [], [], [], [], [], []
        for X in labs:
            conf = np.asarray(X['conds']) == 'conflict'; healthy_k = np.asarray(X['sev']) == 0
            c_.append(X['cor'][conf].sum(0)); n_.append(np.full(X['B'], conf.sum()))
            ca_.append(X['cor'].sum(0)); na_.append(np.full(X['B'], X['K']))
            q_.append(X['q'].sum(0)); qh_.append(X['q'][healthy_k].sum(0)); np_.append(X['npulse'].sum(0))
            rt_.append(X['rates'].mean(0))
        cat = lambda L: np.concatenate(L, 0).astype(np.float64)               # noqa: E731
        return {'c': cat(c_), 'n': cat(n_), 'ca': cat(ca_), 'na': cat(na_), 'q': cat(q_), 'qh': cat(qh_), 'np': cat(np_),
                'rt': cat(rt_)}
    a_ = seqs(arms); u_ = seqs(unt) if unt else None; h_ = seqs(hea) if hea else None
    ns = len(a_['c']); I = boot_idx(ns, nboot, 20261004); al = np.arange(ns)
    acc = lambda d, ix: d['c'][ix].sum(-1) / np.maximum(d['n'][ix].sum(-1), 1)   # noqa: E731
    o = {'unit': 'sequence (chain element x repetition)', 'n_sequences': int(ns), 'nboot': nboot}
    o['acc_conflict'] = ci(acc(a_, al), acc(a_, I))
    o['acc_all'] = ci(a_['ca'].sum() / a_['na'].sum(), a_['ca'][I].sum(1) / a_['na'][I].sum(1))
    if u_ is not None and h_ is not None:
        o['RF_conflict'] = ci(_rf(acc(a_, al), acc(u_, al), acc(h_, al)), [_rf(acc(a_, i), acc(u_, i), acc(h_, i)) for i in I])
        o['dacc_conflict_pp_vs_untreated'] = ci(100 * (acc(a_, al) - acc(u_, al)), 100 * (acc(a_, I) - acc(u_, I)))
        o['fault_cost_conflict_pp'] = ci(100 * (acc(h_, al) - acc(u_, al)), 100 * (acc(h_, I) - acc(u_, I)))
        for i, p in enumerate(PN):
            o['rate_%s_pct_vs_healthy' % p] = ci(100 * (a_['rt'][:, i].mean() / h_['rt'][:, i].mean() - 1),
                                                 100 * (a_['rt'][I, i].mean(1) / h_['rt'][I, i].mean(1) - 1))
    for i, p in enumerate(PN):
        o['rate_%s_hz' % p] = ci(a_['rt'][:, i].mean(), a_['rt'][I, i].mean(1))
    o['q_per_sequence'] = ci(a_['q'].mean(), a_['q'][I].mean(1))
    o['q_in_healthy_trials_per_sequence'] = ci(a_['qh'].mean(), a_['qh'][I].mean(1))
    o['pulses_per_sequence'] = ci(a_['np'].mean(), a_['np'][I].mean(1))
    return o


def ladder_choose(costs, sevs, lo=10.0, hi=20.0, fixed=False):
    """[W6 D03, prereg s1] severity rule: the smallest severity whose conflict-accuracy cost (pp, point estimate) is in
    [lo, hi]; if none, the rung closest to the band midpoint, flagged out of band; a fixed paper severity (one rung) is
    used as given. Returns (index, flag)."""
    if fixed:
        return 0, 'fixed_paper_severity'
    inb = [i for i, c in enumerate(costs) if lo <= c <= hi]
    if inb:
        return min(inb, key=lambda i: sevs[i]), 'in_band'
    mid = 0.5 * (lo + hi)
    return int(np.argmin([abs(c - mid) for c in costs])), 'OUT_OF_BAND_closest_to_%g' % mid


def run(model, head, hp, skip_head):
    t0 = time.time()
    devc = next(model.parameters()).device
    n_rnn, n_md = int(hp['n_rnn']), int(hp['n_md'])
    n_tot = n_rnn + n_md
    if not bool(hp.get('zhang_readout', False)):
        raise SystemExit('[DBS] not a zhang_readout checkpoint')
    model.eval(); head.eval()
    GB0 = gbar_snapshot(model)                                        # [W6 D04] before any override or forward
    for _kv in [v for v in A.model_attr.split(',') if v.strip()]:   # [hub 2026-10-02] eval-only overrides
        _k, _v = _kv.split('=')
        if not hasattr(model, _k.strip()):
            raise SystemExit('[DBS] --model_attr: model has no attribute %r' % _k)
        _old = getattr(model, _k.strip()); setattr(model, _k.strip(), type(_old)(float(_v)) if not isinstance(_old, bool) else bool(int(_v)))
        print('[DBS] MODEL_ATTR OVERRIDE (eval only) %s: %r -> %r' % (_k.strip(), _old, getattr(model, _k.strip())), flush=True)
    if A.axon_pulse_kappa != 0.0:
        if not np.isfinite(A.axon_pulse_kappa) or A.axon_pulse_kappa < 0.0 or model.md_output_kappa != 0.0:
            raise SystemExit('[DBS] axon pulse needs finite nonnegative kappa and zero preexisting MD-output kappa')
        model.md_output_kappa = A.axon_pulse_kappa
        model.md_output_kappa_pops = 'all_md'
        model.md_output_kappa_win = (100, 101)
        model.md_output_kappa_blocks = None
        model.md_output_kappa_block_trials = 0
        model.md_output_kappa_stp = 'pre'
        model._mdk_gate = True
        model._mdk_checked = False
        model._mdk_live_printed = False
        model._mdk_carry_end = 0.0
        print('[DBS] EVAL-ONLY MD axon-output sensitivity: kappa=%g, all MD, one substep at 100; no electrode calibration'
              % A.axon_pulse_kappa, flush=True)
    if skip_head is not None:
        skip_head.eval()
    idx = {k: model.idx[k].cpu().numpy() for k in ('E', 'PV', 'SOM', 'VIP')}
    n_md1 = int(getattr(model, 'n_md1', n_md // 2))
    n_e = len(idx['E'])
    if n_md1 != n_md // 2 or not np.array_equal(idx['E'], np.arange(n_e)):
        raise SystemExit('[DBS] layout: n_md1 %d, E not the first n_e indices' % n_md1)
    if not np.array_equal(np.sort(np.concatenate([idx['PV'], idx['SOM'], idx['VIP']])), np.arange(n_e, n_rnn)):
        raise SystemExit('[DBS] PV/SOM/VIP do not tile [n_e, n_rnn)')
    for k, v in (('gain_src_md2', True), ('gain_ee_only', True), ('zhang_sigmoid_gate', True), ('l_zhang', True)):
        if bool(getattr(model, k, False)) != v:
            raise SystemExit('[DBS] model.%s != %r (the observer exc/inh split assumes it)' % (k, v))
    if bool(getattr(model, 'l_additive', False)) or bool(getattr(model, 'l_hadamard', False)):
        raise SystemExit('[DBS] M1 DRIVE assumes the gain_ee_only matmul split (no l_additive / l_hadamard)')
    with torch.no_grad():
        _mde = model.weight_hh.detach()[:n_e, n_rnn:]
        if float(_mde.abs().max()) != 0.0:
            # [hub 2026-10-02] F6 recipes (MD->E synapses on): the MD columns are excitatory, so their current onto E
            # lands in exc = sum_E i_rec - inh, i.e. the field includes the thalamic afferent current (Mazzoni AMPA term).
            if float(_mde.min()) < 0.0:
                raise SystemExit('[DBS] MD->E weights have negative entries; the exc/inh split needs them excitatory')
            print('[DBS] MD->E synapses ON (max %.3g): field exc term includes the MD->E thalamic afferent current'
                  % float(_mde.max()), flush=True)
        W0 = model.weight_hh.data.clone(); GM0 = model.W_MD_to_pfc.data.clone()
        WIH0 = model.weight_ih.data.clone() if getattr(model, 'weight_ih', None) is not None else None
        E2MD = model.weight_hh.detach()[n_rnn:, :n_e].abs().sum(0).cpu().numpy().astype(np.float64)   # W1 e_to_md_w
    pops = dict(idx); pops['MD1'] = np.arange(n_rnn, n_rnn + n_md1); pops['MD2'] = np.arange(n_rnn + n_md1, n_tot)
    read_md = np.arange(0, n_md, 8)
    if (int((read_md < n_md1).sum()), int((read_md >= n_md1).sum())) != (16, 16):
        raise SystemExit('[DBS] read cells are not 16 MD1 + 16 MD2: %s' % read_md)
    sub = int(getattr(model, 'substeps_per_frame', 10))
    dt = float(hp.get('dt', 20))
    if abs(dt / sub - 2.0) > 1e-9:
        raise SystemExit('[DBS] substep %.3f ms; the device, blanking and the 5 ms MUA filter assume 2 ms' % (dt / sub))
    NFR, TSUB = 82, 82 * sub
    WIN = {'cue': (2, 42), 'delay': (42, 72), 'late': (62, 72), 'stim': (72, 82), 'trial': (0, 82)}
    LWIN = int(A.win_substeps)
    band = tuple(float(v) for v in A.band.split(',')); POWB = tuple(float(v) for v in A.pow_band.split(','))
    if POWB != (6.0, 14.0) and not SMOKE:
        raise SystemExit('[DBS] PowerThreshold band is FIXED at 6-14 Hz (prereg s5); got %s' % (POWB,))
    CF = charge_factors(model, n_rnn, n_e, dt / sub)                  # [W6 A3(i)] one charge unit
    PROVN = env_prov(devc)
    v2keys = ('gain_balanced_map', 'gain_es_lambda', 'gain_es_momentum', 'md_ctx_balance_eps', 'md_ctx_balance_weight',
              'md_output_kappa', 'md_output_kappa_blocks', 'md_output_kappa_pops', 'md_output_kappa_stp', 'md_output_kappa_win')
    flags = {k: getattr(T.args, k, None) for k in v2keys}
    flags.update({'model.' + k: (lambda v: v if isinstance(v, (int, float, str, bool, type(None))) else str(v))(getattr(model, k, None))
                  for k in ('md_output_kappa', 'md_output_kappa_pops', 'use_trn', 'use_md_stp', 'md_loop_delay', 'gain_src_md2',
                            'gain_es_lambda', 'gain_balanced_map', 'gain_via_md2_stp')})
    info = {'seed': seed, 'device': str(devc), 'n_rnn': n_rnn, 'n_md': n_md, 'n_md1': n_md1, 'n_e': n_e, 'sub': sub, 'dt_ms': dt,
            'skip_head': skip_head is not None, 'trial_substeps': TSUB, 'win_substeps': LWIN, 'read_md_cells': read_md.tolist(),
            'device_src': DEVICE_SRC, 'prereg': PREREG_STATE, 'w3_present': _W3, 'fault_class': FAULT_CLASS,
            'resolved_flags': flags, 'field': 'online causal Mazzoni proxy (observer), fed to dev.feed_field one substep late; inside a blanked '
                      'substep the device is fed a ZERO-ORDER HOLD of the last unblanked sample (counted as fed_held), not '
                      'a NaN; the window reads drop blanked samples outright (window_reads)',
            'relpow': 'W3 gapfill_linear + interp_welch_psd (Hann, one 1 s periodogram) + band_powers, denominator %s Hz' % (RELPOW_TOTAL,),
            'charge_unit': CF, 'gbar_e_before': GB0,
            'uncarried_state_note': 'not in _final_dynamics: last-substep spikes (init_state zeros), TRN h_gate / trn_gaba (use_trn), OU process state'}
    print('[DBS] info ' + json.dumps(info), flush=True)
    print('[DBS] RESOLVED v2-relevant flags ' + json.dumps(flags), flush=True)
    print('[DBS] PROVENANCE ' + json.dumps(PROVN), flush=True)
    _ix = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.long, device=devc)   # noqa: E731
    OB = Obs(model, n_e, n_rnn, drv={'pv': _ix(idx['PV']), 'vip': _ix(idx['VIP']), 'e': _ix(idx['E']),
                                     'md1': slice(n_rnn, n_rnn + n_md1), 'md2': slice(n_rnn + n_md1, n_tot)})
    OB.set_weights(model.weight_hh.data)
    # [ROUTE TIMING, rule 0410d22da591f95a] column indices for the per-substep spike channels. MD1 / MD2 are
    # VALIDATION ONLY (the device reads two pooled fields and stimulates MD; MD spikes are never a device read).
    WNAMES = ['E', 'PV', 'VIP', 'MD1', 'MD2']
    WPOPS = {'E': _ix(idx['E']), 'PV': _ix(idx['PV']), 'VIP': _ix(idx['VIP']),
             'MD1': slice(n_rnn, n_rnn + n_md1), 'MD2': slice(n_rnn + n_md1, n_tot)}
    # [ROUTE TIMING] the channels are saved as the FULL trial series, 12 float32 planes of [Tsub, B] per trial:
    # MEASURED 39,360 x B bytes per trial, 10.08 MB at B 256, 2.02 GB for a K 200 chain and about 26 GB over
    # 13 chains, and the NPZ holds every chain at once. That is the silent-OOM class, so the cost is predicted
    # before the chain runs and the run stops with the number rather than being killed with no traceback.
    # Raise the cap deliberately, lower K / B, or window the save around the pulses.
    RT_BUDGET = {'cap': float(A.rt_win_max_gb) * 1e9, 'used': 0.0}
    hp['cue_uncertainty'] = 1.0; hp['p_coh_mix'] = None; hp['sparsity_mix'] = None; hp['sparsity_HL'] = 0.0; hp['reversal'] = False
    PC = {'easy': 1.0, 'conflict': float(A.pcoh_conflict)}
    CC = [c for c in A.chain_conds.split(',') if c.strip()]

    def gen_hl(s, pc, Bn):
        hp['p_coh'] = float(pc)
        rs = np.random.RandomState(s); hp['rng'] = rs; np.random.seed(s)
        return T.task_module.generate_trials('HL_task', hp, 'random', batch_size=Bn, noise_on=False)

    # ------------------------------------------------------------------ one trial (fresh or chained state)
    def forward_trial(tr, tseed, Bn, init, rig, drive=True, capture_current=None, win=False, cellmean_range=None,
                      allow_forced=False):
        torch.manual_seed(tseed)
        # [ROUTE TIMING, rule 0410d22da591f95a] win False and cellmean_range None is the pre-existing path, byte for
        # byte. win True adds the substep channels the rule needs; proof of no dynamics change is check (0w) below.
        if win:
            for nm, want in (('zhang_sigmoid_gate', True),):
                if bool(getattr(model, nm, False)) is not want:
                    raise SystemExit('[DBS] route timing needs %s %s: h_fb = logit(g) only holds there' % (nm, want))
            if str(getattr(model, 'e_gain_link', 'sigmoid')) == 'relu':
                raise SystemExit('[DBS] route timing is not defined on e_gain_link relu: the forced-gain branch '
                                 'bypasses the ReLU-on-E link, so the arms are not comparable')
            if float(getattr(model, 'l_gain_min', 0.0)) != 0.0 or float(getattr(model, 'l_gain_max', 1.0)) != 1.0:
                raise SystemExit('[DBS] route timing assumes l_gain bounds [0, 1] (CANON4) so logit(g) is exact')
            # MEASURED 2026-10-10 on s7 E13: `gain_e_post_const` is ALWAYS a float (`norse_lif_rnn.py:502`,
            # hp.get default 0.5), so testing it for None fires on every net. The flag that actually splits the gain
            # into g_pre and g_post is `gain_e_pre_only` (`:4772`, default OFF); with it off,
            # `g_pre = g_post = g_zhang` (`:4771`) and the single recorded tensor is the only gain acting.
            if getattr(model, 'gain_e_pre_only', False):
                raise SystemExit('[DBS] gain_e_pre_only splits g into g_pre and a frozen g_post on the E rows '
                                 '(norse_lif_rnn.py:4772-4777), so the one recorded tensor is not the only gain '
                                 'acting and "mean g over E->E columns" is ambiguous')
            for nm in ('_forced_l_gain', '_controller_drift_noise', '_transient_probe'):
                if getattr(model, nm, None) is not None and not (nm == '_forced_l_gain' and allow_forced):
                    raise SystemExit('[DBS] %s is set: it rewrites g and would make the recorded gain not the '
                                     'arm being measured' % nm)
            if float(getattr(model, '_l_gain_scale', 1.0)) != 1.0:
                raise SystemExit('[DBS] _l_gain_scale is not 1.0: g is rescaled after the gate')
        gacc = FrameAcc(n_e, sub, sub1=bool(win), cellmean_range=cellmean_range)
        model._g_record_full = gacc; model._store_lfp_pfc = True
        capture_current = bool(A.save_current_fields if capture_current is None else capture_current) and OB.installed
        OB.reset(TSUB, rig is not None, rig, capture_current=capture_current, Bn=Bn)
        OB.drive_on = bool(drive)
        if drive:
            OB.start_drive(TSUB, Bn)
        if win and OB.installed:
            OB.start_win(TSUB, Bn, WPOPS, WNAMES)
        try:
            with torch.no_grad():
                x = torch.from_numpy(tr.x).float().to(devc)
                sc = model.forward_rnn(x, torch.zeros(Bn, n_tot, device=devc), init_dynamics=init)
                pfc = torch.stack(sc[1:])[:, :, :n_rnn]
                T._set_readout_cues_for_trial(head, tr, devc)
                li, lg = None, []
                for k in range(pfc.shape[0]):
                    lt, li = head(pfc[k], li)
                    if skip_head is not None:
                        lt = lt + skip_head(x[k])
                    lg.append(lt)
                pred = torch.stack(lg)[-5:].mean(0).argmax(-1).cpu().numpy().astype(int)
                cnt = model.spike_counts.cpu().numpy()
                fd = model._final_dynamics
                lfpe = model._lfp_pfc
                lmd1 = model._lfp_md1
                lmd2 = model._lfp_md2 if capture_current else None
        finally:
            model._g_record_full = None; model._store_lfp_pfc = False; OB.on = False; OB.rig = None
            _ws = None
            if win and OB.installed:
                _ws = (OB.wspk.copy(), OB.wstp.copy(), OB.wstpn.copy(), OB.wexc.copy(), OB._wk)
                OB.stop_win()
        if int(cnt.shape[0]) != NFR:
            raise SystemExit('[DBS] %d frames, expected %d' % (cnt.shape[0], NFR))
        ep = tr.epochs
        if (int(ep['cue_stimulus'][0][0]), int(ep['cue_stimulus'][1][0]), int(ep['stimulus'][0][0])) != (2, 42, 72):
            raise SystemExit('[DBS] trial epochs are not (2, 42, 72) frames')
        if gacc.k != TSUB or (OB.installed and OB.k != TSUB):
            raise SystemExit('[DBS] gain recorder %d / observer %d calls, expected %d' % (gacc.k, OB.k, TSUB))
        if lfpe is None or tuple(lfpe.shape) != (TSUB, Bn):
            raise SystemExit('[DBS] _lfp_pfc missing or wrong shape')
        G = gacc.frames()
        r = {'pred': pred, 'fd': fd, 'lfpe': lfpe.float().cpu().numpy(),
             'h': (hashlib.sha1(np.ascontiguousarray(cnt).tobytes()).hexdigest(),
                   hashlib.sha1(np.ascontiguousarray(pred).tobytes()).hexdigest(), hashlib.sha1(G.tobytes()).hexdigest())}
        r['rates'] = np.stack([np.stack([cnt[WIN[w][0]:WIN[w][1], :, pops[p]].sum(2).sum(0) /
                                         (len(pops[p]) * (WIN[w][1] - WIN[w][0]) * dt / 1000.0)
                                         for p in PN], 1) for w in RW], 2).astype(np.float32)        # [B, 6, 4]
        r['gw'] = {w: G[WIN[w][0]:WIN[w][1]].mean(0) for w in GW}                                     # [B, n_e]
        if win:
            if gacc.s1 is None or len(gacc.s1) != TSUB:
                raise SystemExit('[DBS] substep gain series has %s rows, expected %d'
                                 % (None if gacc.s1 is None else len(gacc.s1), TSUB))
            r['g_sub'] = gacc.substeps()                                                   # [Tsub, B] mean g over E->E
            if lmd1 is None:
                raise SystemExit('[DBS] route timing needs the pooled MD field: model._lfp_md1 is None. It is one of '
                                 'the two device contacts, so this is a failure and not an optional channel')
            if not capture_current:            # with capture_current on, r['current']['md1'] below IS this array
                r['lfp_md1_sub'] = lmd1.float().cpu().numpy()                               # [Tsub, B] pooled MD field
            if cellmean_range is not None:
                cm = gacc.cellmean()
                if cm is None:
                    raise SystemExit('[DBS] cellmean_range %s never fired in %d substeps' % (cellmean_range, TSUB))
                r['g_cellmean'] = cm; r['g_cellmean_n'] = int(gacc.cn)
                r['g_cellmean_batch'] = gacc.cellmean_batch()
            if OB.installed:
                if _ws is None or _ws[4] != TSUB:
                    raise SystemExit('[DBS] route-timing window recorder saw %s substeps, expected %d'
                                     % (None if _ws is None else _ws[4], TSUB))
                r['w_spk'], r['w_stp'], r['w_stpn'], r['w_exc'] = _ws[0], _ws[1], _ws[2], _ws[3]
                r['w_names'] = list(WNAMES)
        if drive and OB.installed:
            if OB._dk != TSUB:
                raise SystemExit('[DBS] M1 DRIVE recorder saw %d substeps, expected %d' % (OB._dk, TSUB))
            r['drive'] = np.stack([OB.dbuf[WIN[w][0] * sub:WIN[w][1] * sub].mean(0) for w in DW], -1)  # [B, 2, len(DW)]
            r['recon_err'] = float(OB.recon_err)
        if lmd1 is not None:                         # probe sigma (A3(l)): per-trial SD of the MD1 field over the delay window
            r['sig_md1'] = lmd1.float().cpu().numpy()[WIN['delay'][0] * sub:WIN['delay'][1] * sub].std(0)
        if capture_current:
            if OB.n_current != TSUB or any(x is None or tuple(x.shape) != (TSUB, Bn) for x in (lmd1, lmd2)):
                raise SystemExit('[DBS] current field capture is incomplete or has mismatched MD channels')
            r['current'] = {'md1': lmd1.float().cpu().numpy(), 'md2': lmd2.float().cpu().numpy(),
                            'exc': OB.current_capture[0].copy(), 'inh': OB.current_capture[1].copy()}
        return r

    # ------------------------------------------------------------------ faults (disease_perturbations incl. the W2 additions)
    CHK = {'install_moved': [], 'restore_bitexact': [], 'fault_src': {}, 'gbar_unchanged': [], 'recon_err': []}

    def _ou_repr():
        v = getattr(model, 'md_ou_boost', None)
        if v is None:
            return None
        return float(v) if isinstance(v, float) else 'tensor[%d]:%.9g' % (int(v.numel()), float(v.double().sum()))

    OU0 = _ou_repr()

    def parse_fault_spec(name, sev):
        """[2026-10-04] fault spec -> [(fault, severity), ...]. 'none' or severity 0 gives []. A single name takes `sev`.
        A '+'-joined spec carries its own absolute severity per part ('a@0.5+b@0.3'); `sev` is then a SCALE on every part,
        so a schedule that varies severity moves the whole mixture proportionally (declared, prereg s5)."""
        if not name or name == 'none' or float(sev) == 0.0:
            return []
        if '+' not in name:
            return [(name, float(sev))]
        out = []
        for part in name.split('+'):
            if '@' not in part:
                raise SystemExit('[DBS] mixture part %r needs its own severity, as a@0.5+b@0.3' % part)
            nm, sv = part.rsplit('@', 1)
            out.append((nm, float(sv) * float(sev)))
        return out

    def fault_on(name, sev):
        """returns (saved, info); restore is checked bit-exact in fault_off. A '+'-joined name installs a MIXTURE through
        disease_perturbations.apply_perturbations, which clears once, applies each fault with _skip_clear and composes the
        hook faults (its own liveness assertion counts hooks requested against hooks reachable from the model)."""
        # [2026-10-04 FIX] every weight tensor any fault in disease_perturbations can write is saved here, so the
        # liveness count and the bit-exact restore check see all of them. weight_ih was missing, which is why
        # md_cue_flatten_cells (the only fault that writes weight_ih) was reported "moved nothing" and killed the ladder.
        saved = {}
        for _a in ('weight_hh', 'weight_ih', 'W_MD_to_pfc', 'W_MD_to_PFC_add'):
            _t = getattr(model, _a, None)
            if _t is not None:
                saved[_a] = _t.data.clone()
        if 'weight_hh' not in saved or 'W_MD_to_pfc' not in saved:
            raise SystemExit('[DBS] the model lacks weight_hh or W_MD_to_pfc')
        fi = {'name': name, 'severity': float(sev), 'md_ou_boost_before': _ou_repr(), 'class': FAULT_CLASS.get(name)}
        parts = parse_fault_spec(name, sev)
        for nm, _sv in parts:
            if nm not in DP.PERTURBATION_NAMES:
                raise SystemExit('[DBS] unknown fault %r (not in disease_perturbations.PERTURBATION_NAMES)' % nm)
        if len(parts) > 1:
            if len({nm for nm, _ in parts}) != len(parts):
                raise SystemExit('[DBS] a mixture names the same fault twice: %s' % parts)
            raw = DP.apply_perturbations(model, parts)
            fi['mixture'] = [[nm, sv_] for nm, sv_ in parts]
            fi['class'] = sorted({FAULT_CLASS.get(nm) for nm, _ in parts} - {None})
        else:
            raw = DP.apply_perturbation(model, parts[0][0], parts[0][1])
        fi['src'] = 'disease_perturbations'
        fi['info'] = {k: (v if isinstance(v, (int, float, str, bool, type(None), list, dict)) else str(v)) for k, v in raw.items()}
        if raw.get('applied') is False:
            raise SystemExit('[DBS] fault %s@%g not applied: %s' % (name, sev, raw.get('reason')))
        nz = sum(int((getattr(model, a).data != saved[a]).sum()) for a in saved)
        fi['n_entries_changed'] = nz; fi['md_ou_boost_after'] = _ou_repr()
        moved = bool(nz > 0 or fi['md_ou_boost_after'] != fi['md_ou_boost_before'] or
                     getattr(model, '_disease_perturbation', None) is not None)
        fi['moved'] = moved
        CHK['install_moved'].append(moved); CHK['fault_src'][name] = fi['src']
        if not moved:
            raise SystemExit('[DBS] LIVENESS FAIL: %s@%g moved nothing' % (name, sev))
        OB.set_weights(model.weight_hh.data)
        return saved, fi

    def fault_off(name, saved):
        DP.clear_perturbation(model)
        with torch.no_grad():
            for a, t in saved.items():
                getattr(model, a).data.copy_(t)
        ok = all(bool(torch.equal(getattr(model, a).data, t)) for a, t in saved.items())
        ok = ok and bool(torch.equal(model.weight_hh.data, W0)) and bool(torch.equal(model.W_MD_to_pfc.data, GM0))
        if WIH0 is not None:                      # [2026-10-04] md_cue_flatten_cells writes weight_ih; check it restores
            ok = ok and bool(torch.equal(model.weight_ih.data, WIH0))
        ok = ok and (_ou_repr() == OU0) and getattr(model, '_disease_perturbation', None) is None
        CHK['restore_bitexact'].append(ok)
        OB.set_weights(model.weight_hh.data)
        if not ok:
            raise SystemExit('[DBS] RESTORE FAIL after fault %s (md_ou_boost %r vs %r)' % (name, _ou_repr(), OU0))

    # ------------------------------------------------------------------ device, operating point, probe, matching
    OP = None
    if A.op_json:
        OP = load_op(A.op_json)
    elif SMOKE:
        _opj = os.path.join(HERE, 'SMOKE_operating_point.json')
        OP = {'note': 'SMOKE placeholder, NOT a commissioning operating point', 'dose_amp': A.gate_on_amp, 'mua_hz': 20.0,
              'upper_bound_amp': A.pi_umax, 'upper_bound_mua_hz': 400.0}
        json.dump(OP, open(_opj, 'w'), indent=1)
    PROBE = None
    if A.probe_on:
        if A.probe_sigma > 0:
            _sig, _ssrc = float(A.probe_sigma), 'given'
        else:
            _sj = [json.load(open(p)) for p in A.probe_sigma_json.split(',') if p.strip()]
            if not _sj:
                raise SystemExit('[DBS] --probe_on needs --probe_sigma or --probe_sigma_json (dbs_<powref>.json files)')
            _sig = float(np.mean([d['powref']['probe_sigma_md1_field'] for d in _sj]))
            _ssrc = 'mean of %s' % [d['powref']['network'] for d in _sj]
        PROBE = {'sigma_md1_field': _sig, 'sigma_src': _ssrc, 'k_sigma': A.probe_k_sigma, 'probe_hz': A.probe_hz,
                 'jitter': '+-25 % (device form probe)', 'amp': probe_amp(_sig, A.probe_k_sigma, A.v_gap, CF), 'target': 'all_md',
                 'counts_toward_healthy_cap': True}
        print('[DBS] PROBE (A3(l)) %s' % json.dumps(PROBE), flush=True)

    def make_device(spec, Bn, cid, K, probe=True):
        kw = dict(form=spec['form'], target=spec['target'], amp=spec['amp'], freq_hz=spec['freq'], n_rnn=n_rnn, n_md=n_md,
                  n_md1=n_md1, e_to_md_w=(E2MD if spec['antidromic'] else None), antidromic_gain=spec['antidromic'], allow_antidromic=bool(A.allow_antidromic), band=band,
                  phase_deg=A.phase_deg, burst_n=A.burst_n, burst_isi_substeps=A.burst_isi, burst_hz=A.burst_hz,
                  probe_hz=A.probe_hz, dc=spec.get('dc', A.dc), dt_ms=dt / sub, v_gap=A.v_gap)
        if spec['target'] == 'pfc_e':
            raise SystemExit('[DBS] the PFC is never stimulated (user rule): pfc_e is retired')
        pkw = None
        if probe and PROBE is not None:
            pkw = dict(form='probe', target='all_md', amp=PROBE['amp'], probe_hz=A.probe_hz, n_rnn=n_rnn, n_md=n_md, n_md1=n_md1,
                       dt_ms=dt / sub, v_gap=A.v_gap)
        return ChainBank(kw, Bn, K, NFR, sub, A.dev_seed + 7 * cid, probe_kw=pkw)

    def devspec(**kw):
        d = {'form': A.form, 'target': A.target, 'amp': A.amp, 'freq': A.freq, 'antidromic': A.antidromic, 'dc': A.dc}
        d.update(kw)
        if d['target'] == 'pfc_e' and d['antidromic']:
            raise SystemExit('[DBS] target pfc_e has no antidromic term (A3(f))')
        return d

    def dry_pulse_counts(spec, Bn, cid, K):
        """pulses per chain the device WOULD deliver over the chain at amp 1 (no model; the schedule is a function of the
        device clock and seed). Refused for phase-locked forms (pulses depend on the field)."""
        if spec['form'] in ('phase_locked', 'phase_shuffled'):
            raise SystemExit('[DBS] charge matching needs a field-independent schedule (form %s)' % spec['form'])
        bank = make_device(dict(spec, amp=1.0), Bn, cid, K, probe=False)
        G = K * TSUB
        if spec['form'] == 'train':                  # g fires when (g - phase0) % P == 0 (W1 _pulse_mask), phase0 < P
            return np.array([float(len(range(int(d._phase0), G, int(d._P)))) for d in bank.devs])
        for g in range(G):
            for d in bank.devs:
                d.vkick(g // sub, g % sub)
        return np.array([float(d.charge['pulses']) for d in bank.devs])

    def amps_for_q(spec, q_ref, Bn, cid, K):
        """[W6 A3(f)(g)(p)] per-chain amplitude (or dc) that delivers q_ref[b] (one charge unit) with this arm's schedule."""
        q_ref = _vec(q_ref, Bn, float)
        if spec['form'] == 'dc':
            n_t = CF['n_target'][spec['target']]
            return q_ref / (n_t * CF['dt_sub_ms'] * K * TSUB), None
        n = dry_pulse_counts(spec, Bn, cid, K)
        if np.any(n == 0):
            raise SystemExit('[DBS] charge match: a chain gets no pulse (%s)' % n.tolist())
        return q_ref / (n * A.v_gap * CF['K_per_dv_per_pulse'][spec['target']]), n

    def ref_chain(spec_str):
        """'dbs_<name>.json:LABEL' -> that chain's record (read only)."""
        pth, lab = spec_str.rsplit(':', 1)
        d = json.load(open(pth))
        if lab not in d['chains']:
            raise SystemExit('[DBS] reference chain %s not in %s' % (lab, pth))
        return d['chains'][lab], d

    OUT = {'name': A.name, 'mode': A.mode, 'ckpt': ck, 'resume_hardlink': link_ck, 'seed': seed, 'args': vars(A), 'info': info,
           'prereg': PREREG_STATE, 'prereg_sha256': PREREG_SHA, 'prereg_record': PRE, 'smoke_only': SMOKE,
           'provenance': PROVN, 'operating_point': OP, 'probe': PROBE, 'checks': {}, 'chains': {}}
    NPZ = {}
    HEALTHY_G = {}
    ARR = {}                                    # [W6] per-trial arrays per chain label, for the paired bootstraps

    def dump(npz=True):
        OUT['runtime_s'] = time.time() - t0
        json.dump(OUT, open(OUT_JSON, 'w'), indent=1)
        if npz and NPZ:
            np.savez_compressed(OUT_NPZ, **NPZ)

    # ------------------------------------------------------------------ one chain of K trials (B parallel chains)
    def chain(label, cid, dspec, cspec, fault, sched, K, Bn, carry=True, probe_trial=None, nodevice=False, sev0=None,
              healthy_ref=False, cc=None, shuffle_labels=False, probe=None):
        tc = time.time()
        probe = (PROBE is not None) if probe is None else bool(probe)
        if nodevice and probe:                  # [W6 A3(l)] a probed run probes every arm, references included (amp 0 stim)
            nodevice = False; dspec = devspec(amp=0.0); cspec = {'kind': 'openloop', 'amp': 0.0}
        sev0 = A.sev if sev0 is None else float(sev0)
        if fault != 'none':
            sev, sinfo = make_schedule(sched, K, sev0, np.random.RandomState(A.sched_seed + 31 * cid), rw_start=A.rw_start,
                                       ep_init=A.ep_init, ep_min=A.ep_min, ep_max=A.ep_max)
        else:
            sev, sinfo = np.zeros(K), {'kind': 'healthy', 'K': int(K)}
        ccl = CC if cc is None else list(cc)
        conds = [ccl[i] for i in np.random.RandomState(A.seq_seed + 17 * cid).randint(0, len(ccl), size=K)]
        conds_lab = list(conds)
        if shuffle_labels:                      # labels only: generation keeps the true condition (the network input)
            conds_lab = [conds[i] for i in np.random.RandomState(99 + cid).permutation(K)]
        lab_rs = np.random.RandomState(4321 + cid)
        dev = rig = ctrl = None
        gb_a = gbar_snapshot(model)
        if not nodevice:
            dev = make_device(dspec, Bn, cid, K, probe=probe); ctrl = make_ctrl(cspec, Bn, fault)
            rig = Rig(dev, ctrl, Bn, K, TSUB, sub, LWIN, read_md, POWB, sev, fault, n_rnn, n_e=n_e)
            rig.set_decision(*ctrl.initial())
            model._dbs_protocol = rig; model._dbs_vkick = rig.vkick
        model._carry_md_state = bool(carry)
        fd = None; TRL = []; HS = []; installs = []; probe_rec = None; shuffled = []
        P = {'pred': [], 'tg': [], 'ctx': [], 'cor': [], 'rates': [], 'gw': [], 'lfpe': [], 'drive': [], 'q': [], 'npulse': [],
             'sig': []}
        if A.rt_win:
            P['rt'] = []
            RT_BUDGET['used'] += 12.0 * 4.0 * TSUB * Bn * K
            if RT_BUDGET['used'] > RT_BUDGET['cap']:
                raise SystemExit('[DBS] --rt_win would hold %.2f GB after this chain (cap %.2f GB, --rt_win_max_gb): '
                                 '%d trials x %d batch x %d substeps x 12 float32 planes. Lower --K / --B, raise the '
                                 'cap deliberately, or window the save around the pulses.'
                                 % (RT_BUDGET['used'] / 1e9, RT_BUDGET['cap'] / 1e9, K, Bn, TSUB))
        if A.save_current_fields:
            P['current'] = []
        q_prev = np.zeros(Bn); npl_prev = np.zeros(Bn)
        try:
            for k in range(K):
                saved = None
                if fault != 'none' and sev[k] > 0:
                    saved, fi = fault_on(fault, sev[k]); installs.append(fi)
                try:
                    if rig is not None:
                        rig.k = k; dev.reset_trial(k)
                        if ctrl.kind == 'oracle':        # [W6] only the Oracle is told the fault clock
                            d = ctrl.on_trial(k, float(sev[k]))
                            if d is not None:
                                rig.set_decision(*d)
                    ts = A.seq_seed * 7919 + 100000 * (cid + 1) + k
                    tr = gen_hl(ts, PC[conds[k]], Bn)
                    if shuffle_labels:
                        shuffled = shuffle_trial_labels(tr, Bn, NFR, lab_rs)
                    if probe_trial == k:
                        model._mdk_probe = []; model._mdk_probe_full = 1
                    tt = time.time()
                    r = forward_trial(tr, ts, Bn, fd if (carry and k > 0) else None, rig, win=bool(A.rt_win))
                    r['wall'] = time.time() - tt
                    if probe_trial == k:
                        probe_rec = {'row0': model._mdk_probe[0] if model._mdk_probe else None, 'fd_prev': fd}
                        model._mdk_probe = None
                finally:
                    if saved is not None:
                        fault_off(fault, saved)
                if rig is not None and rig.err:
                    raise SystemExit('[DBS] device hook error(s) in %s trial %d: %s' % (label, k, rig.err[:3]))
                fd = r['fd']
                tg = np.asarray(tr.target_choice).astype(int) - 1
                ctx = (tg >= 2).astype(int); cor = (r['pred'] == tg)
                for key, v in (('pred', r['pred']), ('tg', tg), ('ctx', ctx), ('cor', cor), ('rates', r['rates']), ('lfpe', r['lfpe'])):
                    P[key].append(v)
                if A.rt_win:
                    P['rt'].append(dict((k_, r[k_]) for k_ in ('g_sub', 'lfp_md1_sub', 'w_spk', 'w_stp', 'w_stpn',
                                                               'w_exc', 'w_names') if k_ in r))
                P['gw'].append(np.stack([r['gw'][w] for w in GW]))
                P['drive'].append(r['drive']); CHK['recon_err'].append(r['recon_err'])
                P['sig'].append(r.get('sig_md1', np.full(Bn, np.nan)))
                if A.save_current_fields:
                    P['current'].append(r['current'])
                if rig is not None:                       # [W6 A3(i)] per-trial charge in the one unit, pulses separate
                    ch = dev.charge
                    q_now = q_of_device(dev.charge_stim, dev.target, A.v_gap, CF)
                    if dev.probes:
                        q_now = q_now + q_of_device(dev.charge_probe, 'all_md', A.v_gap, CF)
                    P['q'].append(q_now - q_prev); P['npulse'].append(ch['pulses'] - npl_prev); q_prev = q_now; npl_prev = ch['pulses'].copy()
                else:
                    P['q'].append(np.zeros(Bn)); P['npulse'].append(np.zeros(Bn))
                HS.append(list(r['h']))
                TRL.append({'k': k, 'cond': conds_lab[k], 'sev': float(sev[k]), 'acc': float(cor.mean()), 'cor': cor.astype(int).tolist(),
                            'ctx': ctx.tolist(), 'rates_trial_hz': {p: float(r['rates'][:, i, 3].mean()) for i, p in enumerate(PN)},
                            'gain_level': {w: float(r['gw'][w].mean()) for w in GW}, 'wall_s': r['wall'],
                            'drive_trial': {'md1_pv': float(r['drive'][:, 0, DW.index('trial')].mean()),
                                            'md2_vip': float(r['drive'][:, 1, DW.index('trial')].mean())}})
                print('[DBS] %-22s trial %d/%d %-8s sev %.3f acc %.2f | Hz MD1 %.2f MD2 %.2f E %.2f | g cue %.3f | %s | %.1f s' % (
                    label, k + 1, K, conds[k], sev[k], cor.mean(), TRL[-1]['rates_trial_hz']['MD1'], TRL[-1]['rates_trial_hz']['MD2'],
                    TRL[-1]['rates_trial_hz']['E'], TRL[-1]['gain_level']['cue'],
                    ('amp %s' % np.round(rig.amp, 3).tolist()) if rig is not None else 'no device', r['wall']), flush=True)
        finally:
            model._dbs_protocol = None; model._dbs_vkick = None; model._carry_md_state = False; model._mdk_probe = None
        if rig is not None and rig.wstart < rig.G:
            rig.close_window(rig.G, decide=False)
        gb_b = gbar_snapshot(model); gb_ok = bool(gb_a == gb_b); CHK['gbar_unchanged'].append(gb_ok)
        if not gb_ok:                           # [W6 D04] eval must never commit F2: fail fast
            raise SystemExit('[DBS] F2 gbar_e changed during chain %s: %s -> %s' % (label, gb_a, gb_b))
        COR = np.stack(P['cor']); CTX = np.stack(P['ctx'])
        S = {'label': label, 'cid': cid, 'device': None if nodevice else dict(dspec, src=DEVICE_SRC, probe=bool(probe and PROBE)),
             'ctrl': cspec, 'fault': fault, 'schedule': sched if fault != 'none' else 'healthy', 'schedule_info': sinfo,
             'sev': sev.tolist(), 'conds': conds_lab, 'K': K, 'B': Bn, 'carry': bool(carry), 'acc': float(COR.mean()), 'trials': TRL,
             'fault_installs': installs, 'hash': HS, 'gbar_e_before': gb_a, 'gbar_e_after': gb_b, 'labels_shuffled': shuffled}
        for c in ('easy', 'conflict'):
            m = [k for k in range(K) if conds_lab[k] == c]
            S['acc_' + c] = float(COR[m].mean()) if m else None; S['n_' + c] = len(m) * Bn
        RT = np.stack(P['rates'])
        S['rates_trial_hz'] = {p: float(RT[:, :, i, 3].mean()) for i, p in enumerate(PN)}
        S['rates_trial_hz_b'] = {p: RT[:, :, i, 3].mean(0).tolist() for i, p in enumerate(PN)}   # per chain (= per trial at K=1)
        GWA = np.stack(P['gw'])                                                    # [K, len(GW), B, n_e]
        DRV = np.stack(P['drive'])                                                 # [K, B, 2, len(DW)]
        S['drive_m1'] = {w: {'md1_pv': float(DRV[:, :, 0, j].mean()), 'md2_vip': float(DRV[:, :, 1, j].mean())} for j, w in enumerate(DW)}
        SIG = np.stack(P['sig'])
        S['sigma_md1_field_delay'] = float(np.nanmean(SIG)) if np.isfinite(SIG).any() else None
        S['gain'] = {}
        for wi, w in enumerate(GW):
            X = GWA[:, wi].reshape(-1, n_e); c = CTX.reshape(-1)
            gd = {'level': float(X.mean())}
            if (c == 0).any() and (c == 1).any():
                gv, ga = X[c == 0].mean(0), X[c == 1].mean(0)
                gd.update({'mean_vis': float(gv.mean()), 'mean_aud': float(ga.mean()), 'D': float(np.abs(gv - ga).mean()),
                           'signed_vis_minus_aud': float(gv.mean() - ga.mean()), 'R_vis_aud': _corr(gv, ga)})
                if w in HEALTHY_G:
                    hv, ha = HEALTHY_G[w]
                    gd.update({'R_vs_healthy_vis': _corr(gv, hv), 'R_vs_healthy_aud': _corr(ga, ha),
                               'dir_corr_vs_healthy': _corr(gv - ga, hv - ha), 'D_healthy': float(np.abs(hv - ha).mean()),
                               'dlevel_vs_healthy': float(0.5 * (gv.mean() + ga.mean()) - 0.5 * (hv.mean() + ha.mean()))})
                if healthy_ref:
                    HEALTHY_G[w] = (gv, ga)
            S['gain'][w] = gd
        walls = [t_['wall_s'] for t_ in TRL]
        S['wall_s'] = time.time() - tc; S['s_per_trial_batch'] = float(np.mean(walls)); S['s_per_chain_trial'] = float(np.mean(walls) / Bn)
        QK = np.stack(P['q']); NPK = np.stack(P['npulse'])                         # [K, B]
        ARR[label] = {'cor': COR.astype(np.int8), 'ctx': CTX.astype(np.int8), 'conds': list(conds_lab), 'sev': sev.copy(),
                      'rates': RT[:, :, :, 3].astype(np.float32), 'q': QK, 'npulse': NPK, 'K': K, 'B': Bn, 'cid': cid,
                      'glate': GWA[:, GW.index('late')].astype(np.float16), 'gcue': GWA[:, GW.index('cue')].astype(np.float16), 'drive': DRV[:, :, :, DW.index('trial')].astype(np.float64),
                      'fault': fault}
        NPZ.update({label + '|pred': np.stack(P['pred']).astype(np.int8), label + '|tg': np.stack(P['tg']).astype(np.int8),
                    label + '|ctx': CTX.astype(np.int8), label + '|cor': COR.astype(np.int8), label + '|sev': sev.astype(np.float32),
                    label + '|rates': RT.astype(np.float16), label + '|drive': DRV.astype(np.float32),
                    label + '|q_trial': QK.astype(np.float64), label + '|npulse_trial': NPK.astype(np.float32)})
        if not A.npz_lite or A.save_current_fields:  # paired operator ground truth for offline sensor validation
            NPZ.update({label + '|gw': GWA.astype(np.float16), label + '|lfpe': np.concatenate(P['lfpe'], 0).astype(np.float32)})
        if A.rt_win and P['rt']:
            # [ROUTE TIMING] same convention as lfpe: concatenate the per-trial series along time, giving [K*Tsub, B]
            # (and [K*Tsub, B, C] for the per-population channels), so a reader indexes it with the pulse onsets the
            # NPZ already carries. float32 on save: the spike counts are small integers and exact in float32, and the
            # float64 buffers are an accumulation choice, not a precision claim.
            for key in ('g_sub', 'lfp_md1_sub', 'w_spk', 'w_stp', 'w_stpn', 'w_exc'):
                _have = sum(1 for d in P['rt'] if key in d)
                if _have == len(P['rt']):          # every trial, not just trial 0: a partial list would KeyError
                    NPZ[label + '|' + key] = np.concatenate([d[key] for d in P['rt']], 0).astype(np.float32)
                elif _have:
                    raise SystemExit('[DBS] route-timing channel %s is on %d of %d trials in chain %s. A channel is '
                                     'either recorded for the whole chain or not at all.'
                                     % (key, _have, len(P['rt']), label))
            S['rt_win'] = {'channels': {'g_sub': 'mean gain over the E->E columns, per substep (2 ms)',
                                        'lfp_md1_sub': 'pooled MD field per substep (omitted when save_current_fields '
                                                       'already writes the identical array as current|md1)',
                                        'w_spk': 'spike counts per substep, channel order w_names (MD1 / MD2 are '
                                                 'VALIDATION ONLY, never a device read)',
                                        'w_stp': 'sum over MD columns of the model spikes_for_rec, whose MD entries '
                                                 'already carry the realised STP factor',
                                        'w_stpn': 'count of nonzero MD entries; the mean realised factor is w_stp / '
                                                  'w_stpn, left undivided so a zero-spike substep is visible',
                                        'w_exc': 'gated recurrent excitatory current onto E (sum_E i_rec - inh)'},
                           # no default: the order comes from the run that recorded it, or the key is absent
                           'w_names': (P['rt'][0]['w_names'] if 'w_names' in P['rt'][0] else None),
                           'h_fb': 'NOT saved: g = sigmoid(h_fb) exactly under CANON4 (norse_lif_rnn.py:4718-4723, '
                                   'l_gain_min 0.0 / l_gain_max 1.0 / link bias log(0.5/0.5) = 0), so h_fb = logit(g)',
                           'windowing': 'none applied here; the series is the full trial and the reader windows it on '
                                        'the pulse onsets already in the NPZ',
                           'fs_hz': FS, 'substep_ms': 1000.0 / FS}
        if probe_rec is not None:
            r0, fdp = probe_rec['row0'], probe_rec['fd_prev']
            got = None if r0 is None else (int(r0['k']), r0['stp_md1'], r0['stp_md2'])
            want = (0, float(fdp['x_md_pv'].mean()), float((fdp['u_md_vip'] * fdp['x_md_vip']).mean()))
            ring = ('md_loop_ring' in fdp) if int(getattr(model, 'md_loop_delay', 0)) > 0 else True
            S['carry_probe'] = {'trial': probe_trial, 'start_of_trial': got, 'end_of_previous': want, 'ring_exported': ring,
                                'carry_flag': bool(carry), 'equal': bool(got == want and ring)}
        S['checks'] = {'gbar_e_unchanged': gb_ok}
        if A.save_current_fields:
            raw = {key: np.concatenate([r_[key] for r_ in P['current']], axis=0) for key in ('md1', 'md2', 'exc', 'inh')}
            masks = {} if rig is None else {'blank': np.asarray(dev.blank_mask(0, rig.G), dtype=bool).T, 'pulse': rig.pulse}
            fields = current_field_record(raw['md1'], raw['md2'], raw['exc'], raw['inh'], n_md1, n_md, **masks)
            NPZ.update({label + '|' + key: value for key, value in fields.items()})
            S['current_fields'] = {'scope': 'offline research validation; no device certification; MD current proxy is biologically provisional',
                                   'units': 'model current units; PFC weighted filtered summed E currents', 'fs_hz': FS,
                                   'shape': list(fields['field_md_current'].shape), 'axis': ['continuous_substep', 'parallel_chain'],
                                   'md_source': 'model._lfp_md1/_lfp_md2: population-mean signed i_syn; cell-count-weighted pooling',
                                   'md_population_sizes': [n_md1, n_md - n_md1],
                                   'pfc_source': 'Obs: summed excitatory and inhibitory recurrence onto E; mazzoni_causal over the full chain',
                                   'pfc_kernel': {'ampa_ms': [0.5, 3.0], 'gaba_ms': [0.5, 6.0], 'exc_delay_ms': 6.0, 'inh_weight': 1.65},
                                   'mask': 'pulse substep + next; saved signals unblanked, mask applies to both channels; no simulated stimulation artifact',
                                   'keys': list(fields)}
            S['checks']['current_fields_finite_matched'] = True  # packager rejects mismatched/nonfinite signals
            if rig is not None:
                S['checks']['current_capture_matches_online_currents'] = bool(np.array_equal(raw['exc'], rig.exc) and np.array_equal(raw['inh'], rig.inh))
        if rig is not None:
            G = rig.G
            Mf = np.asarray(dev.blank_mask(0, G), dtype=bool).T                    # [G, B]
            Hm = rig.pulse.copy(); Hm[1:] |= rig.pulse[:-1]
            off = mazzoni_causal(rig.exc, rig.inh)
            ferr = float(np.max(np.abs(off - rig.fld))); fsc = max(1.0, float(np.max(np.abs(off))))
            ch = dev.charge                                                         # W1 dict, per chain via ChainBank (stim + probe)
            dch = {'md_x_vgap': ch['md'] * A.v_gap, 'antidromic_x_kick': ch['antidromic_e'] * PulsePatternDevice.ANTIDROMIC_KICK * A.v_gap,
                   'dc': ch['dc']}
            if rig.region:                      # region pulses land on E columns: target charge = MD probe kicks + E kicks
                met = {'md_x_vgap': rig.vk_md + rig.vk_pfc, 'antidromic_x_kick': np.zeros(Bn), 'dc': rig.cur_meter}
            else:
                met = {'md_x_vgap': rig.vk_md, 'antidromic_x_kick': rig.vk_pfc, 'dc': rig.cur_meter}
            q_stim = q_of_device(dev.charge_stim, dev.target, A.v_gap, CF)
            q_probe = q_of_device(dev.charge_probe, 'all_md', A.v_gap, CF) if dev.probes else np.zeros(Bn)
            Wm = np.concatenate(rig.wmask, 1).T if rig.wmask else np.zeros((0, Bn), dtype=bool)
            W = rig.windows
            com = [w_ for w_ in W if not w_['partial'] and not any(w_['enabled_during'])]
            S['device_summary'] = {
                'blank_frac': float(Mf.mean()), 'blank_frac_per_chain': Mf.mean(0).tolist(), 'n_pulses_per_chain': rig.pulse.sum(0).tolist(),
                'charge_device': {k: v.tolist() for k, v in dch.items()}, 'charge_harness': {k: v.tolist() for k, v in met.items()},
                'charge_device_raw': {k: v.tolist() for k, v in ch.items()}, 'field_samples_held': rig.fed_held,
                'q_per_chain': {'stim': q_stim.tolist(), 'probe': q_probe.tolist(), 'total': (q_stim + q_probe).tolist(),
                                'unit': CF['unit']},
                'pulses_per_chain': {'stim': dev.charge_stim['pulses'].tolist(),
                                     'probe': (dev.charge_probe['pulses'].tolist() if dev.probes else None)},
                'device_describe': dev.describe(), 'ctrl_final_state': ctrl.state(),
                'n_windows': len(W), 'commissioning_mua_hz': (np.nanmean([w_['reads']['mua_rate_hz'] for w_ in com], 0).tolist() if com else None),
                'commissioning_relpow': (np.nanmean([w_['reads']['fld_relpow'] for w_ in com], 0).tolist() if com else None),
                'online_field_max_abs_err': ferr, 'windows': W}
            if rig.region:                             # region: no MD kick except the probe's
                no_off = bool(dev.probes or np.all(rig.vk_md == 0))
            else:
                no_off = bool(dspec['antidromic'] or np.all(rig.vk_pfc == 0))
            S['checks'].update({'clock_counts_ok': bool(rig.n_call == G and rig.n_vk == G and rig.n_spk == G and rig.n_rec == G),
                                'blank_mask_matches_pulse_log': bool(np.array_equal(Mf, Hm)),
                                'online_field_equals_offline': bool(ferr <= 1e-9 * fsc),
                                'window_masks_equal_device_blank_mask': bool(np.array_equal(Wm, Mf)),
                                'charge_exact': bool(all(np.all(np.abs(dch[k] - met[k]) <= 1e-6 * np.maximum(1.0, np.abs(met[k]))) for k in met)),
                                'pulse_count_matches_device': bool(np.array_equal(ch['pulses'], rig.pulse.sum(0).astype(float))),
                                'no_offtarget_charge': no_off,
                                'q_trials_sum_to_chain': bool(np.allclose(QK.sum(0), q_stim + q_probe, rtol=1e-9, atol=1e-9)),
                                'no_hook_errors': not rig.err})
            for key in READ_KEYS:
                NPZ[label + '|win_' + key] = np.array([w_['reads'][key] for w_ in W], dtype=np.float32)
            NPZ[label + '|win_en'] = np.array([w_['enabled_during'] for w_ in W], dtype=bool)
            NPZ[label + '|win_amp'] = np.array([w_['amp_during'] for w_ in W], dtype=np.float32)
            NPZ[label + '|win_g'] = np.array([[w_['g0'], w_['g1']] for w_ in W], dtype=np.int64)
            if dev.probes:                             # probe pulse substeps (device clock) for the pulse-locked reliability read
                pl = dev.pulse_log_g('probe')
                NPZ[label + '|probe_g'] = np.concatenate([np.asarray(x, dtype=np.int64) for x in pl]) if pl else np.zeros(0, np.int64)
                NPZ[label + '|probe_n'] = np.array([len(x) for x in pl], dtype=np.int64)
            if A.save_raw and not A.npz_lite:
                NPZ.update({label + '|mua_spk': rig.spk.astype(np.int16), label + '|fld': rig.fld.astype(np.float32),
                            label + '|exc': rig.exc.astype(np.float32), label + '|inh': rig.inh.astype(np.float32),
                            label + '|blank': Mf, label + '|pulse': rig.pulse})
            try:                                       # W3 offline reads on the same raw record (add-on, never aborts)
                w3 = []
                for b in range(Bn):
                    d3 = IM.device_window_reads(rig.spk[:, b].astype(float), rig.fld[:, b], Mf[:, b], win=LWIN, step=LWIN, fs=FS)
                    w3.append({k: np.asarray(v, dtype=float).tolist() for k, v in d3['table'].items()})
                S['w3_device_window_reads'] = {'win': LWIN, 'step': LWIN, 'per_chain': w3, 'families': d3.get('families')}
            except Exception as e:   # noqa: BLE001
                S['w3_device_window_reads'] = {'error': repr(e)}
                print('[DBS] W3 device_window_reads failed on %s: %r (raw record saved; recompute offline)' % (label, e), flush=True)
            S['_rig'] = rig
        return S

    def record(S):
        rig = S.pop('_rig', None)
        OUT['chains'][S['label']] = S
        ds = S.get('device_summary') or {}
        ledger_append(LEDGER, {'timestamp': datetime.now().strftime('%Y-%m-%d_%H:%M:%S'), 'name': A.name, 'ckpt': ck, 'mode': A.mode,
                               'arm': S['label'], 'n_trials': S['K'] * S['B'], 'B': S['B'], 'K': S['K'], 'pid': PROVN['pid'],
                               'device': PROVN['device'], 'MD_EXPRESSION_FRACTION': PROVN['MD_EXPRESSION_FRACTION'],
                               'DISEASE_PERTURBATION_STRICT': PROVN['DISEASE_PERTURBATION_STRICT'], 'smoke': SMOKE,
                               'script': os.path.basename(PROVN['script'])})
        print('[DBS] CHAIN %-24s acc %.3f (easy %s conflict %s) | blank %s | pulses %s | q %s | %s | %.2f s/trial-batch (B=%d)' % (
            S['label'], S['acc'], S['acc_easy'], S['acc_conflict'], ('%.3f' % ds['blank_frac']) if ds else '-',
            (ds.get('n_pulses_per_chain', ['-'])[:3] if ds else '-'), np.round(ds['q_per_chain']['total'][:3], 4).tolist() if ds else '-',
            json.dumps(S.get('checks', {})), S['s_per_trial_batch'], S['B']), flush=True)
        if len(OUT['chains']) % max(1, A.dump_every) == 0:
            dump()
        return rig

    def _trace(S):
        W = S['device_summary']['windows']
        return json.dumps([[w_.get('decision'), w_.get('ctrl_state'), w_['enabled_during'], w_['amp_during'], w_['reads']] for w_ in W],
                          sort_keys=True), S['device_summary']['charge_device_raw'], S['device_summary']['n_pulses_per_chain']

    def hard_checks(Kc, Bn):
        C = OUT['checks']
        tr0 = gen_hl(31337, 1.0, Bn)                                  # (0) observer is pass-through (drive recorder ON)
        ra = forward_trial(tr0, 31337, Bn, None, None, drive=True)
        OB.uninstall(); rb = forward_trial(tr0, 31337, Bn, None, None, drive=False)
        OB.install(); OB.set_weights(model.weight_hh.data)
        C['(0) observer pass-through (spike counts, preds, gain frames)'] = bool(ra['h'] == rb['h'])
        rc = forward_trial(tr0, 31337, Bn, None, None, drive=False)   # (0b) M1 DRIVE recorder on vs off, observer installed
        C['(0b) M1 drive recorder on vs off bit-identical'] = bool(ra['h'] == rc['h'])
        C['(0b) M1 drive rows rebuild the model PV/VIP i_rec (max rel err)'] = ra['recon_err']
        C['(0b) M1 drive rebuild error <= 1e-4'] = bool(ra['recon_err'] <= 1e-4)
        # (0w) [ROUTE TIMING rule 0410d22da591f95a] the per-substep recorder must not change the dynamics. ra is the
        # SAME trial with win off, so this is the on-vs-off comparison, not a comparison against a second seed.
        rw = forward_trial(tr0, 31337, Bn, None, None, drive=True, win=True, cellmean_range=(0, 1))
        C['(0w) route-timing recorder on vs off: counts, preds, gain frames bit-identical'] = bool(ra['h'] == rw['h'])
        _dfl = float(np.abs(ra['lfpe'] - rw['lfpe']).max())
        C['(0w) route-timing recorder on vs off: PFC field max abs diff'] = _dfl
        C['(0w) route-timing recorder on vs off: PFC field bit-identical'] = bool(_dfl == 0.0)
        if not (ra['h'] == rw['h'] and _dfl == 0.0):
            raise SystemExit('[DBS] the route-timing recorder CHANGED the dynamics (hash equal %s, field max abs diff '
                             '%.3e). It is eval-only instrumentation, so any difference is a defect and the run stops.'
                             % (bool(ra['h'] == rw['h']), _dfl))
        # (0w2) AMENDMENT 2 (f4038f5632a41c8a) GUARD CHECK 1: the forced vector is what actually multiplies the
        # recurrence, i.e. the clamp at norse_lif_rnn.py:4735 does not alter a legal forced value. Exactness: the
        # forced branch expands ONE vector over the batch, so every row is identical and cellmean_range (0, 1) reduces
        # to a mean over Bn identical float32 values, which is exact for a power-of-two Bn. The constancy half of
        # "at every substep" is the peak-to-peak of the substep series, computed in the same code path.
        # MEASURED 2026-10-10 (s7 E13, CPU): `_forced_l_gain` must be width n_rnn + n_md = n_tot (1280 here), because
        # the gate runs at the FULL width of effective_spikes, while `_g_record_full` stores only `g_zhang[:, :n_pfc]`
        # (norse_lif_rnn.py:4803), width n_pfc = 1024. A vector of the recorded width raises
        # "size of tensor a (1280) must match tensor b (1024)" at `:4870`. The MD tail is padded with 1.0, which is
        # also what the model itself writes at `:4761` (`g_zhang[:, n_pfc:] = 1.0`), so the padding is immaterial;
        # the comparison below is made on the recorded n_pfc part, which is the gain onto PFC.
        _gcm = np.asarray(rw['g_cellmean'], dtype=np.float32)
        _fvn = np.ones(n_tot, dtype=np.float32); _fvn[:_gcm.size] = _gcm
        _fv = torch.as_tensor(_fvn, device=devc)
        model._forced_l_gain = _fv
        try:
            rf = forward_trial(tr0, 31337, Bn, None, None, drive=True, win=True, cellmean_range=(0, 1),
                               allow_forced=True)
        finally:
            model._forced_l_gain = None
        _dg = float(np.abs(np.asarray(rf['g_cellmean']) - _gcm).max())
        _dptp = float(np.ptp(rf['g_sub'], axis=0).max())
        _pow2 = (Bn & (Bn - 1)) == 0
        C['(0w2) guard 1: recorded g == forced vector (max abs diff)'] = _dg
        C['(0w2) guard 1: substep series constant under a forced vector (max ptp)'] = _dptp
        C['(0w2) guard 1: batch is a power of two so the comparison is exact'] = bool(_pow2)
        C['(0w2) guard 1 passes'] = bool(_dptp == 0.0 and (_dg == 0.0 if _pow2 else _dg <= 1e-6))
        for fn in ('md_excitability', 'md2_gain_row_permute'):         # (5) install moves something, restore bit-exact
            saved, fi = fault_on(fn, 0.5); fault_off(fn, saved)
            C['(5) %s@0.5 install moved + restore bit-exact' % fn] = bool(fi['moved'] and CHK['restore_bitexact'][-1])
            C['(5) %s source' % fn] = fi['src']
        Sn = chain('CHK_nodevice', 0, None, None, 'none', 'healthy', Kc, Bn, nodevice=True, healthy_ref=True, probe=False)
        record(Sn)
        S0 = chain('CHK_amp0', 0, devspec(amp=0.0), {'kind': 'openloop', 'amp': 0.0}, 'none', 'healthy', Kc, Bn, probe_trial=1, probe=False)
        fdl = model._final_dynamics
        rig0 = record(S0)
        C['(1) amp 0 bit-identical to no device (every trial: spike counts, preds, gain frames)'] = bool(S0['hash'] == Sn['hash'])
        ok2 = (not rig0.pulse.any()) and (not np.asarray(rig0.dev.blank_mask(0, rig0.G)).any())
        y = np.zeros(Bn)
        for w in rig0.windows:                                        # (2) no pulses: blanked read == unblanked read
            rnb, y = window_reads(rig0.spk[w['g0']:w['g1']], rig0.fld[w['g0']:w['g1']],
                                  np.zeros((w['g1'] - w['g0'], Bn), dtype=bool), y, rig0.n_read, POWB)
            for key in READ_KEYS:
                ok2 = ok2 and bool(np.array_equal(np.asarray(w['reads'][key], dtype=float), np.asarray(rnb[key], dtype=float), equal_nan=True))
        C['(2) no pulses: blanked read == unblanked read (all windows, all reads)'] = bool(ok2)
        C['(3) carry: STP at start of trial k+1 == end of trial k (carry on)'] = (S0.get('carry_probe') or {}).get('equal')
        model._carry_md_state = False; model._mdk_probe = []; model._mdk_probe_full = 1   # (3b) flag off -> rested start
        try:
            forward_trial(gen_hl(4243, 1.0, Bn), 4243, Bn, fdl, None)
            r0 = model._mdk_probe[0] if model._mdk_probe else None
        finally:
            model._mdk_probe = None
        C['(3b) carry flag off: trial starts with rested MD STP (stp_md1 == 1)'] = bool(r0 is not None and r0['stp_md1'] == 1.0 and
                                                                                     float(fdl['x_md_pv'].mean()) != 1.0)
        OUT['carry_off_probe'] = None if r0 is None else {'stp_md1': r0['stp_md1'], 'stp_md2': r0['stp_md2'],
                                                          'carried_would_be': float(fdl['x_md_pv'].mean())}
        # (6) [W6 D04] context-label leakage: the same chain with every label permuted (targets, context, condition names;
        # the network input x is unchanged) must give an IDENTICAL controller trace (reads, decisions, controller state,
        # pulses, charge). A PI controller at 1-window decisions so the dose moves with every read.
        lspec = {'kind': 'pi', 'target': OP['mua_hz'] if OP else 20.0, 'kp': A.pi_kp, 'ki': A.pi_ki, 'umax': OP['upper_bound_amp'] if OP else A.pi_umax,
                 'agg': 1, 'ub_hz': None, 'target_src': 'leak check'}
        La = chain('CHK_leak_ref', 0, devspec(amp=0.0), lspec, 'none', 'healthy', Kc, Bn, probe=False); record(La)
        Lb = chain('CHK_leak_shuffled', 0, devspec(amp=0.0), lspec, 'none', 'healthy', Kc, Bn, shuffle_labels=True, probe=False)
        record(Lb)
        C['(6) label shuffle: fields permuted'] = Lb['labels_shuffled']
        C['(6) context labels shuffled: controller trace identical (reads, decisions, state, pulses, charge)'] = bool(
            _trace(La) == _trace(Lb) and [[h[0], h[2]] for h in La['hash']] == [[h[0], h[2]] for h in Lb['hash']]
            and len(Lb['labels_shuffled']) > 0)
        print('[DBS] HARD CHECKS (pre) ' + json.dumps({k: v for k, v in C.items()}), flush=True)
        dump()
        if A.sanity:
            sanity_md2(Kc, Bn, Sn)

    def sanity_md2(Kc, Bn, Sn):
        """REPORT-ONLY sanity row (hub 2026-10-01): MD2-targeted stimulation vs the same network unstimulated (paired trials,
        same chain seeds). Literature sign = VIP UP, SOM DOWN (MD2 -> VIP -> SOM; Mukherjee 2021, Anastasiades 2021).
        Never discards a run and never enters ALL_HARD_PASS."""
        R = {}
        for lab, spec in (('SAN_train%g_md2_a%g' % (A.san_freq, A.san_amp), devspec(form='train', target='md2', freq=A.san_freq, amp=A.san_amp)),
                          ('SAN_dc%g_md2' % A.san_dc, devspec(form='dc', target='md2', amp=1.0, dc=A.san_dc))):
            S = chain(lab, 0, spec, {'kind': 'openloop', 'amp': spec['amp']}, 'none', 'healthy', Kc, Bn, probe=False)
            record(S)
            pc = {p: (100.0 * (S['rates_trial_hz'][p] / Sn['rates_trial_hz'][p] - 1.0) if Sn['rates_trial_hz'][p] > 0 else None)
                  for p in ('VIP', 'SOM', 'MD2', 'MD1', 'E', 'PV')}
            ok = bool(pc['VIP'] is not None and pc['SOM'] is not None and pc['VIP'] > 0 and pc['SOM'] < 0)
            R[lab] = {'pct_change_vs_unstimulated_whole_trial': pc, 'literature_sign_ok': ok, 'n_trials': Kc * Bn}
            print('[DBS] SANITY (report only) %s: VIP %+.1f%% SOM %+.1f%% (MD2 %+.1f%%, E %+.1f%%) literature_sign_ok=%s' % (
                lab, pc['VIP'], pc['SOM'], pc['MD2'], pc['E'], ok), flush=True)
        OUT['sanity_md2_vip_som'] = {'report_only': True, 'expected': 'VIP up, SOM down (MD2 -> VIP -> SOM)',
                                     'reference_arm': Sn['label'], 'arms': R}
        dump()

    def finalize():
        C = OUT['checks']
        agg = {}
        for S in OUT['chains'].values():
            for kk, v in (S.get('checks') or {}).items():
                agg.setdefault(kk, []).append(bool(v))
        for kk, v in agg.items():
            C['(chain) %s [all %d chains]' % (kk, len(v))] = bool(all(v))
        C['(5) every install moved something'] = bool(all(CHK['install_moved'])) if CHK['install_moved'] else None
        C['(5) every restore bit-exact (n=%d)' % len(CHK['restore_bitexact'])] = bool(all(CHK['restore_bitexact'])) if CHK['restore_bitexact'] else None
        C['fault_sources'] = CHK['fault_src']
        GB1 = gbar_snapshot(model)
        OUT['gbar_e_after_run'] = GB1
        C['(gbar) gbar_e unchanged over the whole run (eval never commits F2)'] = bool(GB0 == GB1)
        if GB0 != GB1:
            dump()
            raise SystemExit('[DBS] F2 gbar_e changed during the run: %s -> %s' % (GB0, GB1))
        C['(gbar) gbar_e unchanged in every chain (n=%d)' % len(CHK['gbar_unchanged'])] = bool(all(CHK['gbar_unchanged'])) if CHK['gbar_unchanged'] else None
        re_ = [v for v in CHK['recon_err'] if v is not None]
        C['(0b) M1 drive rebuild max rel err over all trials'] = float(max(re_)) if re_ else None
        C['(0b) M1 drive rebuild <= 1e-4 on every trial'] = bool(max(re_) <= 1e-4) if re_ else None
        C['ALL_HARD_PASS'] = bool(all(v for v in C.values() if isinstance(v, bool)))
        print('[DBS] CHECKS ' + json.dumps(C), flush=True)
        dump()

    # ------------------------------------------------------------------ controllers from the CLI + operating point
    def ctrl_spec(kind, ref=None):
        ub = OP['upper_bound_mua_hz'] if OP else None
        need_op = kind in ('gated', 'pi', 'power', 'random')
        if need_op and OP is None:
            raise SystemExit('[DBS] --ctrl %s needs --op_json (commissioning operating point) outside SMOKE runs' % kind)
        if kind == 'openloop':
            return {'kind': 'openloop', 'amp': A.amp, 'agg': A.agg_windows, 'ub_hz': ub if A.openloop_safety else None}
        if kind == 'gated':
            return {'kind': 'gated', 'read': A.gate_read, 'W': A.gate_W, 'thr': A.gate_thr, 'on_amp': OP['dose_amp'],
                    'n_hyst': A.gate_hyst_n, 'dir': A.gate_dir, 'agg': A.agg_windows, 'ub_hz': ub, 'sd_unit': A.gate_sd_unit}
        if kind == 'pi':
            tgt = float(A.pi_target) if A.pi_target else float(OP['mua_hz'])
            return {'kind': 'pi', 'target': tgt, 'target_src': '--pi_target' if A.pi_target else 'op_json mua_hz',
                    'kp': float(OP.get('pi_kp', A.pi_kp)), 'ki': float(OP.get('pi_ki', A.pi_ki)), 'umax': float(OP['upper_bound_amp']),
                    'agg': A.agg_windows, 'ub_hz': ub, 'gains_src': 'op_json' if 'pi_kp' in OP else 'CLI'}
        if kind == 'power':
            if A.pow_ref_json:
                thr, tinfo = powref_threshold(A.pow_ref_json.split(','), os.path.basename(run_dir), seed, A.agg_windows, A.pow_pct,
                                              allow_own=SMOKE)
                tsrc = tinfo
            elif SMOKE:
                thr, tsrc = float(A.pow_thr or 0.05), 'SMOKE placeholder (no --pow_ref_json)'
            else:
                raise SystemExit('[DBS] --ctrl power needs --pow_ref_json (powref runs of the OTHER networks)')
            amp = float(OP['dose_amp']) if A.pow_amp == 'match' else float(A.pow_amp)
            return {'kind': 'power', 'band': list(POWB), 'thr': thr, 'thr_src': tsrc, 'amp': amp,
                    'amp_rule': 'matched to op_json dose_amp' if A.pow_amp == 'match' else 'given', 'agg': A.agg_windows, 'ub_hz': ub}
        if kind == 'random':
            if ref is None:
                if not A.rt_ref:
                    raise SystemExit('[DBS] --ctrl random needs --rt_ref dbs_<name>.json:LABEL (the gated chain it matches)')
                ref, _ = ref_chain(A.rt_ref)
            W = ref['device_summary']['windows']; ag = int(ref['ctrl'].get('agg', A.agg_windows))
            en = np.array([w_['enabled_during'] for w_ in W], dtype=bool); am = np.array([w_['amp_during'] for w_ in W], dtype=float)
            per = [en[j * ag] for j in range(1, len(W) // ag + (1 if len(W) % ag else 0)) if j * ag < len(W)]
            oc = np.sum(per, 0).astype(int) if per else np.zeros(en.shape[1], int)
            on_amp = np.where(en.any(0), np.nanmax(np.where(en, am, np.nan), 0), float(OP['dose_amp']))
            return {'kind': 'random', 'on_counts': oc.tolist(), 'n_periods': len(per), 'amp': on_amp.tolist(), 'agg': ag,
                    'ub_hz': ub, 'ref': ref['label'], 'seed': A.dev_seed}
        if kind == 'oracle':
            js = A.oracle_json
            if not js:
                if not SMOKE:
                    raise SystemExit('[DBS] --ctrl oracle needs --oracle_json (dose table) outside smoke runs')
                js = os.path.join(HERE, 'SMOKE_oracle_dose.json')     # SMOKE placeholder table, not calibrated
                json.dump({'note': 'SMOKE placeholder, NOT a calibrated dose table', 'setpoint_mua_hz': None, 'trim_kp': 0.0,
                           'dose': {'md_excitability': {'0.25': 0.5, '0.5': 1.0, '1.0': 2.0},
                                    'md2_gain_row_permute': {'0.25': 0.5, '0.5': 1.0, '1.0': 2.0}}}, open(js, 'w'), indent=1)
            return {'kind': 'oracle', 'json': js, 'umax': OP['upper_bound_amp'] if OP else A.pi_umax, 'ub_hz': ub}
        raise SystemExit('[DBS] unknown controller %r' % kind)

    def make_ctrl(spec, Bn, fault):
        k = spec['kind']; ag = int(spec.get('agg', 1)); ub = spec.get('ub_hz')
        if k == 'openloop':
            return OpenLoop(Bn, spec['amp'], ag, ub)
        if k == 'gated':
            return GatedFixed(Bn, spec['read'], spec['W'], spec['thr'], spec['on_amp'], spec['n_hyst'], spec['dir'], ag, ub,
                              spec.get('sd_unit', 'window'))
        if k == 'pi':
            return TrackPI(Bn, spec['target'], spec['kp'], spec['ki'], spec['umax'], ag, ub, spec.get('target_src', 'given'))
        if k == 'power':
            return PowerThreshold(Bn, spec['thr'], spec['amp'], ag, ub, str(spec.get('thr_src')))
        if k == 'random':
            return RandomTrigger(Bn, spec['on_counts'], spec['n_periods'], spec['amp'], spec['seed'], ag, ub)
        if k == 'oracle':
            return Oracle(Bn, json.load(open(spec['json'])), fault, spec['umax'], ub)
        raise SystemExit('[DBS] unknown controller %r' % k)

    # ------------------------------------------------------------------ [W6 D04] paired bootstraps
    def boot_map(lab, base, href):
        o = boot_map_arrays(ARR[lab], ARR[base], ARR[href], A.nboot, (lab, base, href)); o['q_unit'] = CF['unit']
        return o

    def boot_chain(arms, unt, hea):
        o = boot_chain_arrays([ARR[x] for x in arms], [ARR[x] for x in unt] if unt else None,
                              [ARR[x] for x in hea] if hea else None, A.nboot)
        o.update({'arms': arms, 'untreated': unt, 'healthy': hea, 'q_unit': CF['unit']})
        return o

    def _flat(X):                              # [K, B, ...] -> one row per trial, (k, b) order
        return {'glate': X['glate'].reshape(-1, n_e), 'gcue': X['gcue'].reshape(-1, n_e), 'ctx': X['ctx'].reshape(-1),
                'drive': X['drive'].reshape(-1, 2)}

    # ------------------------------------------------------------------ modes
    if A.match_ref and A.ctrl != 'openloop':
        raise SystemExit('[DBS] --match_ref sets an open-loop amplitude; it needs --ctrl openloop')
    # [2026-10-04 audit finding 9] PulsePatternDevice.set_amp sets self.amp, but a dc arm delivers the construction-time
    # self.dc, so a controller's amplitude would only switch a dc arm on and off while the run reported PI state as if it
    # had tracked. Refuse the combination rather than report a degenerate arm.
    if A.form == 'dc' and A.ctrl in ('gated', 'pi', 'oracle'):
        raise SystemExit('[DBS] --form dc cannot be amplitude-controlled (set_amp does not change dc): --ctrl %s would '
                         'degenerate to on / off while reporting controller state. Use a pulsed form, or --ctrl openloop.' % A.ctrl)
    def arm_spec(form, fr, tgt, val, ad):
        """[2026-10-04] one calib / map arm: val = pulse amplitude, or the dc current for form 'dc' (amp 1, no antidromic)."""
        if form == 'dc':
            return devspec(form='dc', target=tgt, amp=1.0, dc=float(val), antidromic=0.0)
        if form == 'burst' and abs(fr - A.burst_hz) > 1e-9:
            raise SystemExit('[DBS] arm burst:%g needs --burst_hz %g' % (fr, fr))
        return devspec(form=form, freq=(A.freq if form == 'burst' else fr), target=tgt, amp=float(val), antidromic=float(ad))

    def parse_arm(ak):
        return ('dc', 0.0) if ak == 'dc' else (ak.split(':')[0], float(ak.split(':')[1]))

    def map_arm_list():
        """[2026-10-04 D11] (tag, devspec) per arm: from --map_calib_json + --map_arms (dose x antidromic), else the legacy
        --map_forms x --map_amps grid. Doses the calib table could not bracket are listed as unavailable, never extrapolated."""
        arms, unav = [], []
        if not A.map_arms:
            for form in [v for v in A.map_forms.split(',') if v.strip()]:
                for amp in [float(v) for v in A.map_amps.split(',') if v.strip()]:
                    if amp == 0.0:
                        print('[DBS] MAP amp 0 skipped: the untreated (no-device) base is that arm (check (1))', flush=True)
                        continue
                    arms.append(('%s_a%g' % (form, amp), devspec(form=form, amp=amp)))
            return arms, unav
        CJ = json.load(open(A.map_calib_json))['calib']
        if CJ['network'] != os.path.basename(run_dir):
            raise SystemExit('[DBS] calib table is for %s, this run is %s' % (CJ['network'], os.path.basename(run_dir)))
        keys = list(CJ['arms']) if A.map_arms == 'ALL' else [k.strip() for k in A.map_arms.split(',') if k.strip()]
        for key in keys:
            ak, tgt = key.split('|'); form, fr = parse_arm(ak); ent = CJ['arms'][key]
            for d in [float(v) for v in A.map_doses.split(',') if v.strip()]:
                val = ent['amp_for_pct'].get('%g' % d)
                if val is None:
                    unav.append('%s d%g' % (key, d)); continue
                for ad in ([0.0] if form == 'dc' else [float(v) for v in A.map_antidromic.split(',') if v.strip()]):
                    arms.append(('%s_%s_d%g_ad%g' % (ak.replace(':', ''), tgt, d, ad), arm_spec(form, fr, tgt, val, ad)))
        return arms, unav

    Kc = max(2, min(A.K, 3))
    if A.mode == 'smoke' or (A.checks and A.mode not in ('powref', 'calib')):
        hard_checks(Kc if A.mode != 'smoke' else max(2, A.K), A.B)
    if A.mode == 'smoke':
        plan = {'openloop': ('OL_%s_%s_a%g' % (A.form, A.target, A.amp), 'none', 'healthy'),
                'gated': ('GATED_%s' % A.gate_read, 'md_excitability', 'randomwalk'),
                'random': ('RANDOM_vs_gated', 'md_excitability', 'randomwalk'),
                'pi': ('PI_mua', 'md2_gain_row_permute', 'constant'),
                'power': ('POWER_relpow', 'md_excitability', 'constant'),
                'oracle': ('ORACLE_dose', 'md_excitability', 'episodic'),
                'region': ('REGION_pfc_e_qmatch', 'none', 'healthy'),
                'band': ('BAND_train10_qmatch', 'none', 'healthy')}
        gref = None; oref = None
        for kind in [c for c in A.smoke_ctrls.split(',') if c.strip()]:
            lab, fl, sc = plan[kind]
            if kind == 'random':
                if gref is None:
                    raise SystemExit('[DBS] smoke: random needs gated earlier in --smoke_ctrls')
                record(chain(lab, 0, devspec(), ctrl_spec('random', ref=gref), fl, sc, A.K, A.B))
                continue
            if kind in ('region', 'band'):                # [W6 A3(f)(g)] q-matched to the open-loop reference arm
                if oref is None:
                    raise SystemExit('[DBS] smoke: %s needs openloop earlier in --smoke_ctrls' % kind)
                qref = np.asarray(oref['device_summary']['q_per_chain']['stim'], dtype=float)
                spec = devspec(target='pfc_e', antidromic=0.0) if kind == 'region' else devspec(form='train', freq=10.0, target='all_md')
                amps, npl = amps_for_q(spec, qref, A.B, 0, A.K)
                S = chain(lab, 0, spec, {'kind': 'openloop', 'amp': amps.tolist()}, fl, sc, A.K, A.B)
                S['q_match'] = {'ref': oref['label'], 'q_ref': qref.tolist(), 'amp': amps.tolist(), 'dry_pulses': None if npl is None else npl.tolist(),
                                'q_realised': S['device_summary']['q_per_chain']['stim']}
                record(S)
                continue
            S = chain(lab, 0, devspec(), ctrl_spec(kind), fl, sc, A.K, A.B)
            if kind == 'gated':
                gref = dict(S, device_summary=S['device_summary'])
            if kind == 'openloop':
                oref = S
            record(S)
    elif A.mode == 'chain':
        # [W6] R4 form: arm + (untreated, healthy) references on the SAME sequences, --chain_reps independent schedule
        # realisations (cid r), bootstrap over sequences. --match_ref sets the arm's per-chain amplitude for equal charge.
        arms, unt, hea = [], [], []
        spec = devspec()
        for r in range(int(A.chain_reps)):
            cs = ctrl_spec(A.ctrl)
            mq = None
            if A.match_ref:
                rc, _ = ref_chain(A.match_ref)
                qref = np.asarray(rc['device_summary']['q_per_chain']['stim'], dtype=float)
                if len(qref) != A.B:
                    raise SystemExit('[DBS] --match_ref has %d chains, this run B=%d' % (len(qref), A.B))
                amps, npl = amps_for_q(spec, qref, A.B, r, A.K)
                if spec['form'] == 'dc':
                    spec = dict(spec, dc=float(np.mean(amps))); cs = dict(cs, amp=1.0)
                else:
                    cs = dict(cs, amp=amps.tolist())
                mq = {'ref': A.match_ref, 'q_ref': qref.tolist(), 'amp_or_dc': amps.tolist(),
                      'dry_pulses': None if npl is None else npl.tolist()}
            lab = 'CHAIN_%s_%s_%s_%s_r%d' % (A.ctrl, spec['form'], A.fault, A.schedule, r)
            S = chain(lab, r, spec, cs, A.fault, A.schedule, A.K, A.B)
            if mq is not None:
                mq['q_realised'] = S['device_summary']['q_per_chain']['stim']; S['q_match'] = mq
            record(S); arms.append(lab)
            if A.chain_refs:
                if A.fault != 'none':
                    lu = 'CHAINREF_untreated_%s_%s_r%d' % (A.fault, A.schedule, r)
                    record(chain(lu, r, None, None, A.fault, A.schedule, A.K, A.B, nodevice=True)); unt.append(lu)
                lh = 'CHAINREF_healthy_r%d' % r
                record(chain(lh, r, None, None, 'none', 'healthy', A.K, A.B, nodevice=True)); hea.append(lh)
        OUT['bootstrap_chain'] = boot_chain(arms, unt or (hea if A.fault == 'none' else None), hea or None)
        dump()
    elif A.mode == 'sanity':
        # [hub 2026-10-02] SOM-sign arm (prereg 6b, report-only): MD2 train and MD2 constant current at the doses that raise
        # MD2 rate by san_targets %, calibrated on separate seeds (cid 1), never extrapolated; scored on cid 0 with B fresh
        # trials (K=1), paired with the no-device reference; 95 % bootstrap CI over trials of each % change.
        tg = [float(v) for v in A.san_targets.split(',') if v.strip()]
        forms = (('train%g_md2' % A.san_freq, [float(v) for v in A.san_amp_grid.split(',')],
                  lambda a: devspec(form='train', target='md2', freq=A.san_freq, amp=a)),
                 ('dc_md2', [float(v) for v in A.san_dc_grid.split(',')],
                  lambda a: devspec(form='dc', target='md2', amp=1.0, dc=a)))
        cref = chain('SANCAL_ref', 1, None, None, 'none', 'healthy', 1, A.san_ncal, nodevice=True, healthy_ref=True, probe=False); record(cref)
        ref = chain('SAN_ref', 0, None, None, 'none', 'healthy', 1, A.B, nodevice=True, healthy_ref=True, probe=False); record(ref)
        rb = {q: np.asarray(ref['rates_trial_hz_b'][q], dtype=float) for q in PN}
        rs = np.random.RandomState(20261002); SAN = {}
        for fname, grid, mk in forms:
            md2 = []
            for g in grid:
                spec = mk(g)
                S = chain('SANCAL_%s_%g' % (fname, g), 1, spec, {'kind': 'openloop', 'amp': spec['amp']}, 'none', 'healthy', 1, A.san_ncal, probe=False)
                record(S); md2.append(100.0 * (S['rates_trial_hz']['MD2'] / cref['rates_trial_hz']['MD2'] - 1.0))
            for t in tg:
                gi = next((i for i in range(1, len(grid)) if (md2[i - 1] - t) * (md2[i] - t) <= 0), None)
                if gi is None:
                    SAN['%s@+%g%%' % (fname, t)] = {'unavailable': True, 'cal_md2_pct': md2}
                    print('[DBS] SAN %s target MD2 +%g%%: UNAVAILABLE on the grid (cal %s)' % (fname, t, np.round(md2, 1).tolist()), flush=True)
                    continue
                g = grid[gi - 1] + (t - md2[gi - 1]) * (grid[gi] - grid[gi - 1]) / (md2[gi] - md2[gi - 1])
                spec = mk(g)
                S = chain('SAN_%s_t%g' % (fname, t), 0, spec, {'kind': 'openloop', 'amp': spec['amp']}, 'none', 'healthy', 1, A.B, probe=False)
                record(S); sb = {q: np.asarray(S['rates_trial_hz_b'][q], dtype=float) for q in PN}
                row = {'dose': g, 'cal_grid': grid, 'cal_md2_pct': md2, 'n_trials': A.B}
                idx_bs = [rs.randint(0, A.B, A.B) for _ in range(1000)]
                for q in PN:
                    bs = [100.0 * (sb[q][ix].mean() / rb[q][ix].mean() - 1.0) for ix in idx_bs]
                    row[q] = [100.0 * (sb[q].mean() / rb[q].mean() - 1.0), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
                SAN['%s@+%g%%' % (fname, t)] = row
                print('[DBS] SAN %s MD2 target +%g%% dose %.4g: MD2 %+.1f | VIP %+.1f [%+.1f, %+.1f] | SOM %+.1f [%+.1f, %+.1f] | '
                      'E %+.1f [%+.1f, %+.1f] | PV %+.1f' % ((fname, t, g, row['MD2'][0]) + tuple(row['VIP']) + tuple(row['SOM'])
                                                         + tuple(row['E']) + (row['PV'][0],)), flush=True)
        OUT['sanity_dose_table'] = {'report_only': True, 'model_attr': A.model_attr, 'expected': 'VIP up, SOM down', 'rows': SAN}
        dump()
    elif A.mode == 'ladder':
        # [W6 D03 / prereg s1] severity calibration on CONFLICT trials, each rung paired with the healthy reference (same
        # cid = the same trials); chosen = smallest rung whose cost (pp, point) is in the band, else the rung closest to
        # the band midpoint, flagged; fixed paper severities are used as given with their cost reported.
        lo, hi = (float(v) for v in A.ladder_band.split(','))
        href = 'LADDER_healthy_conflict'
        record(chain(href, 0, None, None, 'none', 'healthy', A.K, A.B, nodevice=True, healthy_ref=True, cc=['conflict']))
        LAD = {}
        spec_l = [(f.split(':')[0], [float(v) for v in f.split(':')[1].split(',') if v.strip()], False)
                  for f in A.ladder.split(';') if f.strip()]
        spec_l += [(f.split('=')[0], [float(f.split('=')[1])], True) for f in A.ladder_fixed.split(',') if f.strip()]
        for fn, rungs, fixed in spec_l:
            rows = []
            for sv in rungs:
                lab = 'LADDER_%s@%g' % (fn, sv)
                try:
                    record(chain(lab, 0, None, None, fn, 'constant', A.K, A.B, nodevice=True, sev0=sv, cc=['conflict']))
                except SystemExit as e:
                    msg = str(e)
                    if 'LIVENESS FAIL' not in msg and 'not applied' not in msg:
                        raise
                    rows.append({'sev': sv, 'label': lab, 'not_live': True, 'why': msg, 'cost_pp': None})
                    print('[DBS] LADDER %s@%g NOT LIVE, rung skipped and never scored: %s' % (fn, sv, msg), flush=True)
                    continue
                h_, f_ = ARR[href], ARR[lab]
                ch_, cf_ = h_['cor'].reshape(-1).astype(float), f_['cor'].reshape(-1).astype(float)
                I = boot_idx(len(ch_), A.nboot, 20261005)
                rows.append({'sev': sv, 'label': lab, 'cost_pp': ci(100 * (ch_ - cf_).mean(), 100 * (ch_[I] - cf_[I]).mean(1)),
                             'acc_healthy': float(ch_.mean()), 'acc_fault': float(cf_.mean()), 'n_trials': int(len(ch_))})
            live = [r_ for r_ in rows if not r_.get('not_live')]
            if not live:
                LAD[fn] = {'rungs': rows, 'chosen_sev': None, 'chosen_cost_pp': None, 'flag': 'NO_LIVE_RUNG',
                           'expressed': False, 'band_pp': [lo, hi], 'class_a_priori': FAULT_CLASS.get(fn),
                           'n_not_live': len(rows)}
                print('[DBS] LADDER %s: NO LIVE RUNG, fault carries no severity and is excluded downstream' % fn, flush=True)
                continue
            ci_, flag = ladder_choose([r_['cost_pp']['point'] for r_ in live], [r_['sev'] for r_ in live], lo, hi, fixed)
            rows, _all_rows = live, rows
            LAD[fn] = {'rungs': _all_rows, 'n_not_live': len(_all_rows) - len(rows),
                       'chosen_sev': rows[ci_]['sev'], 'chosen_cost_pp': rows[ci_]['cost_pp'], 'flag': flag,
                       'expressed': excl0(rows[ci_]['cost_pp']), 'band_pp': [lo, hi], 'class_a_priori': FAULT_CLASS.get(fn)}
            print('[DBS] LADDER %s: chosen s=%g cost %.1f pp [%s, %s] (%s)' % (fn, LAD[fn]['chosen_sev'], rows[ci_]['cost_pp']['point'],
                  rows[ci_]['cost_pp']['lo'], rows[ci_]['cost_pp']['hi'], flag), flush=True)
        OUT['ladder'] = {'faults': LAD, 'chosen': {k: v['chosen_sev'] for k, v in LAD.items() if v['chosen_sev'] is not None},
                         'no_live_rung': [k for k, v in LAD.items() if v['chosen_sev'] is None], 'unit': 'trial (paired)',
                         'conditions': 'conflict only', 'rule': 'prereg s1: smallest rung with cost in [%g, %g] pp, else closest to %g, flagged; fixed paper severities as given' % (lo, hi, 0.5 * (lo + hi))}
        dump()
    elif A.mode == 'ceil':
        # [2026-10-05 WORKPC_JOB step 9, validation chat] OPTIMAL-MD-INPUT CEILING. All weights frozen; the fault is installed
        # with fault_on (bit-exact restore in fault_off); a learnable current u[substep, n_md] (init 0) enters through
        # model._dbs_protocol (added to i_total on the MD slice, norse_lif_rnn DBS current injection) and is the ONLY tensor
        # with grad. Loss = CE(mean of the last-5-frame logits, label) + ceil_lam * mean(u^2), Adam, on TRAIN conflict trials
        # (seeds ceil_seed_train + step). Scored on ceil_eval_n HELD-OUT conflict trials (seeds ceil_seed_eval + j), paired:
        # healthy (no fault, u off), fault (u off), fault + u. RF = (fault+u - fault) / (healthy - fault), trial bootstrap CI.
        nm_c, sv_c = A.ceil_fault.rsplit('@', 1)
        for p_ in model.parameters():
            p_.requires_grad_(False)
        if skip_head is not None:
            for p_ in skip_head.parameters():
                p_.requires_grad_(False)
        for p_ in head.parameters():
            p_.requires_grad_(False)
        # [CEILP 2026-10-12] u is BUILT from the parameter tensor U; for ceil_param cell, _build() returns U itself, which is
        # the frozen behaviour. UB['u'] holds the expanded [TSUB, n_md] current of the current forward pass.
        _pshape = {'cell': (TSUB, n_md), 'pop': (TSUB, 2), 'whole': (TSUB, 1), 'whole_c': (1, 1)}[A.ceil_param]
        U = torch.zeros(*_pshape, device=devc, requires_grad=True)
        _pidx = torch.cat([torch.zeros(n_md1), torch.ones(n_md - n_md1)]).long().to(devc)
        _wvec = torch.cat([torch.full((n_md1,), float(A.ceil_w1)), torch.full((n_md - n_md1,), float(A.ceil_w2))]).to(devc)
        if A.ceil_param in ('cell', 'pop') and (A.ceil_w1 != 1.0 or A.ceil_w2 != 1.0):
            raise SystemExit('[CEILP] --ceil_w1/--ceil_w2 apply to whole and whole_c only')

        def _build():
            if A.ceil_param == 'cell':
                return U
            if A.ceil_param == 'pop':
                return U[:, _pidx]
            return U.expand(TSUB, n_md) * _wvec
        opt_c = torch.optim.Adam([U], lr=A.ceil_lr)
        U_ON = {'on': False}
        UB = {'u': None}

        def _uproto(t, s_):
            return UB['u'][t * sub + s_] if U_ON['on'] else None

        def _fwd(tr, Bn, grad):
            x = torch.from_numpy(tr.x).float().to(devc)
            y = torch.from_numpy(tr.y).float()
            lab = T.extract_labels_FIXED(tr, y).to(devc).long()
            ctx_ = torch.enable_grad() if grad else torch.no_grad()
            with ctx_:
                UB['u'] = _build()
                sc = model.forward_rnn(x, torch.zeros(Bn, n_tot, device=devc), init_dynamics=None)
                pfc = torch.stack(sc[1:])[:, :, :n_rnn]
                T._set_readout_cues_for_trial(head, tr, devc)
                li, lg = None, []
                for k in range(pfc.shape[0]):
                    lt, li = head(pfc[k], li)
                    if skip_head is not None:
                        lt = lt + skip_head(x[k])
                    lg.append(lt)
                logit = torch.stack(lg)[-5:].mean(0)
            md_hz = float(model.spike_counts[:, :, n_rnn:n_tot].float().mean()) * (1000.0 / dt)
            return logit, lab, md_hz

        def _eval(tag, faulted, u_on):
            cor, hz = [], []
            sv_ = fi_ = None
            if faulted:
                sv_, fi_ = fault_on(nm_c, float(sv_c))
            U_ON['on'] = bool(u_on)
            model._dbs_protocol = _uproto
            try:
                nb_ = (A.ceil_eval_n + A.B - 1) // A.B
                for j in range(nb_):
                    tr = gen_hl(A.ceil_seed_eval + j, PC['conflict'], A.B)
                    torch.manual_seed(A.ceil_seed_eval + j)
                    lgt, lab, h_ = _fwd(tr, A.B, False)
                    cor.append((lgt.argmax(-1) == lab).cpu().numpy()); hz.append(h_)
            finally:
                model._dbs_protocol = None; U_ON['on'] = False
                if faulted:
                    fault_off(nm_c, sv_)
            c_ = np.concatenate(cor)[:A.ceil_eval_n].astype(float)
            print('[CEIL] eval %-12s acc %.4f  MD %.2f Hz  (n %d)' % (tag, c_.mean(), float(np.mean(hz)), len(c_)), flush=True)
            return c_, float(np.mean(hz)), fi_

        t0c = time.time()
        c_h, hz_h, _ = _eval('healthy', False, False)
        c_f, hz_f, fi_c = _eval('fault', True, False)
        saved_c, _ = fault_on(nm_c, float(sv_c))
        hist = []
        hval = []
        best = {'acc': -1.0, 'step': -1, 'U': None}

        def _val(stp):
            if not A.ceil_val_every:
                return None
            cor = []
            with torch.no_grad():
                for j in range((A.ceil_val_n + A.B - 1) // A.B):
                    tr_v = gen_hl(A.ceil_seed_val + j, PC['conflict'], A.B)
                    torch.manual_seed(A.ceil_seed_val + j)
                    lg_v, lab_v, _h = _fwd(tr_v, A.B, False)
                    cor.append((lg_v.argmax(-1) == lab_v).cpu().numpy())
            a_v = float(np.concatenate(cor)[:A.ceil_val_n].mean())
            if a_v > best['acc']:
                best.update(acc=a_v, step=stp, U=U.detach().clone())
            print('[CEIL] val step %3d acc %.4f (best %.4f @ %d)' % (stp, a_v, best['acc'], best['step']), flush=True)
            return a_v

        # ---- [CEILFIX 2026-10-13] default-OFF additions. With --ceil_init zero --ceil_lr_sched const --ceil_grad_avg 1 the training
        # path below performs the previous operations on the previous seeds in the previous order (regression-checked bit-identical).
        CEIL_INIT_CONSTS = (0.01, 0.02, 0.04, 0.06, 0.08)
        CEIL_INIT_SCALES = (0.5, 1.0, 2.0, 3.0)
        INIT_REC = {'mode': 'zero', 'val_ce': None}
        if A.ceil_grad_avg < 1:
            raise SystemExit('[CEILFIX] --ceil_grad_avg must be >= 1')
        if A.ceil_init == 'multistart' and A.ceil_param != 'whole':
            raise SystemExit('[CEILFIX] --ceil_init multistart needs --ceil_param whole')

        def _multistart_init():
            """Score every candidate on the SAME validation trials (seeds ceil_seed_val + j, j < ceil(ceil_init_n / B); the eval
            seeds are never used), paired CE per trial, and load the lowest-CE candidate into U. Zero is a candidate and wins ties."""
            nb_ = (A.ceil_init_n + A.B - 1) // A.B
            if A.ceil_seed_val <= A.ceil_seed_eval < A.ceil_seed_val + nb_:
                raise SystemExit('[CEILFIX] the validation seeds would overlap the eval seeds')
            files_ = [q.strip() for q in A.ceil_init_files.split(',') if q.strip()]
            cands_ = [('zero', np.zeros((TSUB, 1), dtype=np.float32))]
            for c_ in CEIL_INIT_CONSTS:
                cands_.append(('const%g' % c_, np.full((TSUB, 1), c_, dtype=np.float32)))
            for p_ in files_:
                w_ = np.load(os.path.abspath(os.path.expanduser(p_)))['u']
                if w_.ndim != 2 or w_.shape[0] != TSUB:
                    raise SystemExit('[CEILFIX] %s: waveform shape %s, expected (%d, n)' % (p_, w_.shape, TSUB))
                w_ = w_[:, :1].astype(np.float32)
                for sc_ in CEIL_INIT_SCALES:
                    cands_.append(('%s x%g' % (os.path.basename(p_), sc_), (w_ * sc_).astype(np.float32)))
            if A.ceil_nonneg:
                cands_ = [(n_, np.maximum(u_, 0.0)) for n_, u_ in cands_]
            res_ = {}
            z_ce = None
            U0_ = U.detach().clone()
            for nm_, uc_ in cands_:
                U.data.copy_(torch.as_tensor(uc_, dtype=torch.float32, device=devc).reshape(U.shape))
                ces_, cors_, hzs_ = [], [], []
                for j_ in range(nb_):
                    s_ = A.ceil_seed_val + j_
                    tr_ = gen_hl(s_, PC['conflict'], A.B)
                    torch.manual_seed(s_)
                    lg_, lb_, hh_ = _fwd(tr_, A.B, False)
                    ces_.append(torch.nn.functional.cross_entropy(lg_, lb_, reduction='none').detach().cpu().numpy())
                    cors_.append((lg_.argmax(-1) == lb_).cpu().numpy().astype(float)); hzs_.append(hh_)
                ce_i = np.concatenate(ces_)[:A.ceil_init_n]; cor_i = np.concatenate(cors_)[:A.ceil_init_n]
                if nm_ == 'zero':
                    z_ce = ce_i
                d_ = ce_i - z_ce
                res_[nm_] = {'val_ce': float(ce_i.mean()), 'val_acc': float(cor_i.mean()), 'md_hz': float(np.mean(hzs_)),
                             'u_rms': float(np.sqrt((uc_ ** 2).mean())), 'd_ce_vs_zero': float(d_.mean()),
                             'd_ce_se': float(d_.std(ddof=1) / np.sqrt(len(d_))) if len(d_) > 1 else 0.0, 'n': int(len(ce_i))}
                print('[CEILX] init cand %-60s u_rms %.4f  valCE %.4f (d %+.4f +- %.4f)  acc %.3f  MD %.2f Hz  n %d' % (
                    nm_, res_[nm_]['u_rms'], res_[nm_]['val_ce'], res_[nm_]['d_ce_vs_zero'], res_[nm_]['d_ce_se'],
                    res_[nm_]['val_acc'], res_[nm_]['md_hz'], len(ce_i)), flush=True)
            pick_ = min(res_, key=lambda k_: res_[k_]['val_ce'])
            U.data.copy_(torch.as_tensor(dict(cands_)[pick_], dtype=torch.float32, device=devc).reshape(U.shape))
            print('[CEILX] INIT PICK %s (valCE %.4f vs zero %.4f); training starts from it' % (
                pick_, res_[pick_]['val_ce'], res_['zero']['val_ce']), flush=True)
            return {'mode': 'multistart', 'pick': pick_, 'val_ce': res_[pick_]['val_ce'], 'val_acc': res_[pick_]['val_acc'],
                    'zero_val_ce': res_['zero']['val_ce'], 'd_ce_vs_zero': res_[pick_]['d_ce_vs_zero'], 'd_ce_se': res_[pick_]['d_ce_se'],
                    'n_trials': res_[pick_]['n'], 'val_seeds': '%d+j' % A.ceil_seed_val, 'files': files_,
                    'consts': list(CEIL_INIT_CONSTS), 'scales': list(CEIL_INIT_SCALES), 'table': res_}

        def _df_run():
            """[CEILDF 2026-10-14] derivative-free ceiling search. Returns the record; leaves U = the final incumbent (the 'last' arm)
            and sets best['U'] = the arm selected on the SELECTION set (finalists only), so the existing final evaluation reports it."""
            if A.ceil_param != 'whole' or not A.ceil_nonneg:
                raise SystemExit('[CEILDF] needs --ceil_param whole --ceil_nonneg 1')
            edges = [int(q) * sub for q in A.ceil_df_bins.split(',')]
            if edges[0] != 0 or edges[-1] != TSUB or any(edges[i] >= edges[i + 1] for i in range(len(edges) - 1)):
                raise SystemExit('[CEILDF] --ceil_df_bins must start at 0, end at the trial length in frames and increase')
            nbin = len(edges) - 1
            nb_s = (A.ceil_df_nval + A.B - 1) // A.B
            nb_l = (A.ceil_df_nsel + A.B - 1) // A.B
            nb_e = (A.ceil_eval_n + A.B - 1) // A.B
            rngs = {'search': (A.ceil_seed_val, nb_s), 'selection': (A.ceil_df_seed_sel, nb_l), 'report': (A.ceil_seed_eval, nb_e)}
            ks = list(rngs)
            for i_ in range(3):
                for j_ in range(i_ + 1, 3):
                    a0, an = rngs[ks[i_]]; b0, bn = rngs[ks[j_]]
                    if a0 < b0 + bn and b0 < a0 + an:
                        raise SystemExit('[CEILDF] seed ranges %s and %s overlap' % (ks[i_], ks[j_]))
            cap = float(A.ceil_df_cap); tau = float(A.ceil_df_tau)

            def a2u(a):
                u_ = np.zeros((TSUB, 1), dtype=np.float32)
                for k_ in range(nbin):
                    u_[edges[k_]:edges[k_ + 1], 0] = float(a[k_])
                return u_
            def _min_rec(a_sel_, tags_, log_, extra_):
                u_s = a2u(a_sel_)
                return {'selected': {'a': [float(q) for q in a_sel_], 'tags': tags_, 'eval_index': -1, 'sel_acc': None, 'is_zero': bool(np.max(a_sel_) < 1e-9),
                                     'u_rms': float(np.sqrt((u_s ** 2).mean())), 'u_max': float(np.max(a_sel_)), 'frac_substeps_u_lt_1e-3': float((u_s[:, 0] < 1e-3).mean()),
                                     'at_cap': bool(np.max(a_sel_) >= cap - 1e-9)}, 'n_evals': len(log_), 'n_accepted_moves': 0, 'moved_from_start': False,
                        'finalists': [], 'log': log_, 'runtime_search_s': 0.0, '_extra': extra_}
            if A.ceil_df_card:
                a_c = np.array([float(q) for q in A.ceil_df_card.split(',')])
                if len(a_c) != nbin:
                    raise SystemExit('[CEILDF] --ceil_df_card needs %d levels' % nbin)
                a_c = np.clip(a_c, 0.0, cap)
                best.update(acc=-1.0, step=-1, U=torch.as_tensor(a2u(a_c), dtype=torch.float32, device=devc).reshape(U.shape).clone())
                U.data.copy_(best['U'])
                r_ = _min_rec(a_c, ['frozen_card'], [], [])
                r_['card'] = True
                return r_
            cache = {}
            t0d = time.time()

            def score(a, seed0, nb, n):
                key = (tuple(np.round(np.asarray(a, dtype=np.float64), 6).tolist()), seed0, nb, n)
                if key in cache:
                    return cache[key]
                u_ = a2u(a)
                U.data.copy_(torch.as_tensor(u_, dtype=torch.float32, device=devc).reshape(U.shape))
                ces_, cors_ = [], []
                for j_ in range(nb):
                    s_ = seed0 + j_
                    tr_ = gen_hl(s_, PC['conflict'], A.B)
                    torch.manual_seed(s_)
                    lg_, lb_, _hh = _fwd(tr_, A.B, False)
                    ces_.append(torch.nn.functional.cross_entropy(lg_, lb_, reduction='none').detach().cpu().numpy())
                    cors_.append((lg_.argmax(-1) == lb_).cpu().numpy().astype(float))
                out_ = (np.concatenate(ces_)[:n], np.concatenate(cors_)[:n], float((u_ ** 2).mean()))
                cache[key] = out_
                return out_
            zero = np.zeros(nbin)
            ce0, cor0, _m0 = score(zero, A.ceil_seed_val, nb_s, A.ceil_df_nval)
            J0 = float((1.0 - cor0.mean()) + 1e-3 * ce0.mean())
            log = []
            seen = {}

            def J(a, stage):
                a = np.clip(np.asarray(a, dtype=np.float64), 0.0, cap)
                key = tuple(np.round(a, 6).tolist())
                if key in seen:
                    return seen[key]['J']
                ce_, cor_, msq_ = score(a, A.ceil_seed_val, nb_s, A.ceil_df_nval)
                Jv = float((1.0 - cor_.mean()) + 1e-3 * ce_.mean() + A.ceil_lam * msq_)
                d_ = ce_ - ce0
                rec_ = {'i': len(log), 'stage': stage, 'a': [float(x) for x in a], 'J': Jv, 'acc': float(cor_.mean()), 'd_acc': float(cor_.mean() - cor0.mean()), 'd_ce': float(d_.mean()),
                        'd_ce_se': float(d_.std(ddof=1) / np.sqrt(len(d_))) if len(d_) > 1 else 0.0, 't': time.time() - t0d}
                log.append(rec_); seen[key] = rec_
                print('[CEILDF] ev %3d %-6s J %.4f dAcc %+.3f dCE %+.4f +-%.4f acc %.3f  a=%s  %.0fs' % (
                    rec_['i'], stage, Jv, rec_['d_acc'], rec_['d_ce'], rec_['d_ce_se'], rec_['acc'], np.round(a, 3).tolist(), rec_['t']), flush=True)
                return Jv
            J(zero, 'zero')
            if A.ceil_df_cands:
                cl_ = json.load(open(A.ceil_df_cands))
                cres_ = []
                ces0s_, cors0s_, _m = score(zero, A.ceil_df_seed_sel, nb_l, A.ceil_df_nsel)
                for q_, a_ in enumerate(cl_):
                    a_ = np.clip(np.asarray(a_, dtype=np.float64), 0.0, cap)
                    ce_, cor_, msq_ = score(a_, A.ceil_df_seed_sel, nb_l, A.ceil_df_nsel)
                    cres_.append({'i': q_, 'a': [float(x) for x in a_], 'sel_acc': float(cor_.mean()), 'sel_ce': float(ce_.mean()), 'zero_sel_acc': float(cors0s_.mean())})
                    print('[CEILDF] cand %3d sel acc %.4f (zero %.4f) CE %.4f a=%s' % (q_, cor_.mean(), cors0s_.mean(), ce_.mean(), np.round(a_, 3).tolist()), flush=True)
                best.update(acc=-1.0, step=-1, U=torch.zeros_like(U.detach()))
                U.data.zero_()
                r_ = _min_rec(zero, ['cands_only_zero_selected'], log, [])
                r_['cands'] = cres_
                return r_
            # S0: constants (the whole-trial level), S1: every contiguous bin window at one level, S2: compass descent from the best point
            CONSTS = [c_ for c_ in (0.01, 0.015, 0.02, 0.03, 0.04, 0.06, 0.08, 0.10, 0.13, 0.16, 0.20) if c_ <= cap + 1e-12]
            for c_ in CONSTS:
                J(np.full(nbin, c_), 'const')
            const_recs = [r_ for r_ in log if r_['stage'] == 'const']
            bc = min(const_recs, key=lambda r_: r_['J'])
            eps_ = [tuple(int(q) for q in e_.split(':')) for e_ in A.ceil_df_epochs.split(',')]
            lv_ = [0.0] + [float(q) for q in A.ceil_df_epoch_levels.split(',')]
            import itertools
            for combo_ in itertools.product(range(len(lv_)), repeat=len(eps_)):
                if not any(combo_):
                    continue
                a_ = np.zeros(nbin)
                for (b0_, b1_), ci_ in zip(eps_, combo_):
                    a_[b0_:b1_] = lv_[ci_]
                J(a_, 'epoch')
            start = min(log, key=lambda r_: r_['J'])
            x = np.array(start['a']); fx = float(start['J'])
            delta = float(min(cap / 2.0, max(0.02, 0.5 * x.max())))
            delta0 = delta
            n_acc = 0
            sweeps = 0
            while len(log) < A.ceil_df_maxeval and delta >= A.ceil_df_dmin:
                improved = False
                sweeps += 1
                for k_ in range(nbin):
                    for sg_ in (1.0, -1.0):
                        y_ = x.copy(); y_[k_] = float(np.clip(y_[k_] + sg_ * delta, 0.0, cap))
                        if abs(y_[k_] - x[k_]) < 1e-9 or len(log) >= A.ceil_df_maxeval:
                            continue
                        fy = J(y_, 'cd')
                        if fy < fx - tau:
                            x, fx = y_, fy; improved = True; n_acc += 1
                            break
                if not improved:
                    delta *= 0.5
            x_last = x.copy()
            # finalists -> SELECTION set (fresh trials), selection = highest accuracy, ties by lower CE
            order = sorted(log, key=lambda r_: r_['J'])
            fin = []
            def _add(a_, tag):
                a_ = np.clip(np.asarray(a_, dtype=np.float64), 0.0, cap)
                for f_ in fin:
                    if np.max(np.abs(f_['a'] - a_)) < 1e-6:
                        f_['tags'].append(tag); return
                fin.append({'a': a_, 'tags': [tag]})
            _add(zero, 'zero'); _add(bc['a'], 'best_const'); _add(x_last, 'last_incumbent'); _add(start['a'], 'screen_winner')
            for r_ in order:
                if len([f_ for f_ in fin if 'top' in f_['tags']]) >= 5:
                    break
                a_ = np.asarray(r_['a'])
                if all(np.max(np.abs(f_['a'] - a_)) >= 0.004 for f_ in fin):
                    _add(a_, 'top')
            ces0, cors0, _ = score(zero, A.ceil_df_seed_sel, nb_l, A.ceil_df_nsel)
            for f_ in fin:
                ce_, cor_, msq_ = score(f_['a'], A.ceil_df_seed_sel, nb_l, A.ceil_df_nsel)
                f_['sel_acc'] = float(cor_.mean()); f_['sel_ce'] = float(ce_.mean()); f_['sel_d_acc_vs_zero'] = float(cor_.mean() - cors0.mean())
                f_['search_J'] = float(seen[tuple(np.round(f_['a'], 6).tolist())]['J'])
                print('[CEILDF] FINALIST %-34s sel acc %.4f (vs zero %+.4f) CE %.4f  search J %.4f  a=%s' % (
                    '+'.join(f_['tags']), f_['sel_acc'], f_['sel_d_acc_vs_zero'], f_['sel_ce'], f_['search_J'], np.round(f_['a'], 3).tolist()), flush=True)
            pick = max(fin, key=lambda f_: (round(f_['sel_acc'], 9), -f_['sel_ce']))
            a_sel = pick['a']
            u_sel = a2u(a_sel)
            ev_idx = seen[tuple(np.round(a_sel, 6).tolist())]['i']
            best.update(acc=pick['sel_acc'], step=int(ev_idx), U=torch.as_tensor(u_sel, dtype=torch.float32, device=devc).reshape(U.shape).clone())
            U.data.copy_(torch.as_tensor(a2u(x_last), dtype=torch.float32, device=devc).reshape(U.shape))    # U_last = the final incumbent
            extra = []
            if bc['J'] < J0 - tau:
                extra.append(('best_const', a2u(bc['a'])))
            if A.ceil_df_ref:
                w_ = np.load(os.path.abspath(os.path.expanduser(A.ceil_df_ref)))['u']
                if w_.ndim != 2 or w_.shape[0] != TSUB:
                    raise SystemExit('[CEILDF] --ceil_df_ref waveform shape %s' % (w_.shape,))
                w_ = w_[:, :1].astype(np.float32)
                extra.append(('ref', w_))
            msq_sel = float((u_sel ** 2).mean())
            rec_out = {
                'family': 'piecewise-constant non-negative whole-MD current, %d bins, edges (frames) %s, cap %.3f' % (nbin, A.ceil_df_bins, cap),
                'seed_ranges': {k_: [int(v_[0]), int(v_[1]), int(v_[1] * A.B)] for k_, v_ in rngs.items()},
                'J0_zero_search_ce': J0, 'n_evals': len(log), 'delta_start': delta0,
                'delta_end': float(delta), 'sweeps': sweeps, 'n_accepted_moves': n_acc, 'moved_from_start': bool(n_acc > 0),
                'screen_winner': {'a': start['a'], 'stage': start['stage'], 'J': start['J'], 'd_ce': start['d_ce']},
                'best_const': {'a': bc['a'], 'J': bc['J'], 'd_ce': bc['d_ce'], 'helps': bool(bc['J'] < J0 - tau)},
                'last_incumbent': [float(q) for q in x_last], 'search_J_last': float(fx),
                'finalists': [{'tags': f_['tags'], 'a': [float(q) for q in f_['a']], 'sel_acc': f_['sel_acc'], 'sel_ce': f_['sel_ce'],
                               'sel_d_acc_vs_zero': f_['sel_d_acc_vs_zero'], 'search_J': f_['search_J']} for f_ in fin],
                'selected': {'a': [float(q) for q in a_sel], 'tags': pick['tags'], 'eval_index': int(ev_idx), 'sel_acc': pick['sel_acc'],
                             'is_zero': bool(np.max(a_sel) < 1e-9), 'u_rms': float(np.sqrt(msq_sel)), 'u_max': float(a_sel.max()),
                             'frac_substeps_u_lt_1e-3': float((u_sel[:, 0] < 1e-3).mean()), 'at_cap': bool(a_sel.max() >= cap - 1e-9)},
                'log': log, 'runtime_search_s': time.time() - t0d, '_extra': extra}
            return rec_out

        DFREC = None
        model._dbs_protocol = _uproto; U_ON['on'] = True
        try:
            _v0 = _val(0)
            if _v0 is not None:
                hval.append([0, _v0])
            if A.ceil_init == 'multistart':
                INIT_REC = _multistart_init()
                if INIT_REC['pick'] != 'zero':
                    _vi = _val(-1)                      # step -1 = the picked start, before any gradient step
                    INIT_REC['val_acc_after_pick'] = _vi
                    if _vi is not None:
                        hval.append([-1, _vi])
            if A.ceil_search == 'df':
                DFREC = _df_run()
            for st in range(0 if A.ceil_search == 'df' else A.ceil_steps):
                if A.ceil_lr_sched == 'cosine':
                    _lr_t = A.ceil_lr_end + 0.5 * (A.ceil_lr - A.ceil_lr_end) * (1.0 + float(np.cos(np.pi * st / max(1, A.ceil_steps - 1))))
                    for _g in opt_c.param_groups:
                        _g['lr'] = _lr_t
                opt_c.zero_grad(set_to_none=True)
                _ce_l, _loss_l, _acc_l, _hz_l = [], [], [], []
                for _kb in range(A.ceil_grad_avg):
                    _sd = A.ceil_seed_train + st * A.ceil_grad_avg + _kb
                    tr = gen_hl(_sd, PC['conflict'], A.ceil_B)
                    torch.manual_seed(_sd)
                    lgt, lab, h_ = _fwd(tr, A.ceil_B, True)
                    ce = torch.nn.functional.cross_entropy(lgt, lab)
                    loss = ce + A.ceil_lam * (UB['u'] ** 2).mean()
                    (loss if A.ceil_grad_avg == 1 else loss / A.ceil_grad_avg).backward()
                    _ce_l.append(float(ce)); _loss_l.append(float(loss)); _hz_l.append(h_)
                    _acc_l.append(float((lgt.argmax(-1) == lab).float().mean()))
                _gnorm = float(U.grad.detach().norm()); _gpos = float((U.grad.detach() > 0).float().mean())    # raw, before the clip
                if A.ceil_clip > 0:
                    torch.nn.utils.clip_grad_norm_([U], A.ceil_clip)
                opt_c.step()
                if A.ceil_nonneg:
                    with torch.no_grad():
                        U.clamp_(min=0.0)
                _fcl = float((U.detach() <= 0).float().mean()) if A.ceil_nonneg else None     # fraction of entries at the clamp
                if A.ceil_val_every and (st + 1) % A.ceil_val_every == 0:
                    hval.append([st + 1, _val(st + 1)])
                acc_tr = float(np.mean(_acc_l))
                hist.append({'step': st, 'loss': float(np.mean(_loss_l)), 'ce': float(np.mean(_ce_l)), 'acc_train': acc_tr,
                             'md_hz': float(np.mean(_hz_l)), 'u_l2': float(_build().detach().pow(2).mean().sqrt()),
                             'gnorm': _gnorm, 'gpos': _gpos, 'frac_clamped': _fcl, 'lr': float(opt_c.param_groups[0]['lr'])})
                if st % 10 == 0 or st == A.ceil_steps - 1:
                    print('[CEIL] step %3d loss %.4f ce %.4f acc_train %.3f MD %.2f Hz |u|rms %.4f  %.0fs' % (
                        st, hist[-1]['loss'], hist[-1]['ce'], acc_tr, hist[-1]['md_hz'], hist[-1]['u_l2'], time.time() - t0c), flush=True)
                    print('[CEILX] step %3d lr %.2e raw|g| %.3e frac(g>0) %.3f frac_at_clamp %s' % (
                        st, hist[-1]['lr'], _gnorm, _gpos, 'n/a' if _fcl is None else '%.3f' % _fcl), flush=True)
        finally:
            model._dbs_protocol = None; U_ON['on'] = False
            fault_off(nm_c, saved_c)
        U_last = U.detach().clone() if A.ceil_report_last else None
        if best['U'] is not None:
            U.data.copy_(best['U'])
        c_u, hz_u, _ = _eval('fault+u', True, True)
        I = boot_idx(len(c_h), A.nboot, 20261009)
        rf = ci(_rf(c_u.mean(), c_f.mean(), c_h.mean()), [_rf(c_u[i].mean(), c_f[i].mean(), c_h[i].mean()) for i in I])
        cost = ci(100 * (c_h - c_f).mean(), 100 * (c_h[I] - c_f[I]).mean(1))
        Ud = _build().detach().cpu().numpy()
        np.savez_compressed(os.path.join(HERE, 'dbs_CEIL_%s.npz' % A.name), u=Ud.astype(np.float32), sub=sub, n_rnn=n_rnn,
                            n_md1=n_md1, n_md=n_md)
        LAST = None
        if U_last is not None:
            U.data.copy_(U_last)
            c_ul, hz_ul, _ = _eval('fault+u_last', True, True)
            rf_l = ci(_rf(c_ul.mean(), c_f.mean(), c_h.mean()), [_rf(c_ul[i].mean(), c_f[i].mean(), c_h[i].mean()) for i in I])
            Ul = _build().detach().cpu().numpy()
            np.savez_compressed(os.path.join(HERE, 'dbs_CEIL_%s_last.npz' % A.name), u=Ul.astype(np.float32), sub=sub, n_rnn=n_rnn,
                                n_md1=n_md1, n_md=n_md)
            LAST = {'step': A.ceil_steps, 'rf': rf_l['point'], 'rf_lo': rf_l['lo'], 'rf_hi': rf_l['hi'], 'acc_fault_u': float(c_ul.mean()),
                    'md_hz_fault_u': hz_ul, 'u_l2': float(np.sqrt((Ul ** 2).mean())), 'u_npz': 'dbs_CEIL_%s_last.npz' % A.name}
            print('[CEIL] LAST-step u: RF %.3f [%.3f, %.3f] (selected step %d RF %.3f)' % (rf_l['point'], rf_l['lo'], rf_l['hi'], best['step'], rf['point']), flush=True)
        _frac_pin = float(np.mean([h_['u_l2'] < 1e-3 for h_ in hist])) if hist else 0.0     # [CEILFIX] u_rms < 1e-3 on more than half the steps
        OUT['ceil'] = {'fault': nm_c, 'sev': float(sv_c), 'rf': rf['point'], 'rf_lo': rf['lo'], 'rf_hi': rf['hi'], 'rf_ci': rf,
                       'cost_pp': cost, 'acc_healthy': float(c_h.mean()), 'acc_fault': float(c_f.mean()), 'acc_fault_u': float(c_u.mean()),
                       'md_hz': {'healthy': hz_h, 'fault': hz_f, 'fault_u': hz_u},
                       'md_rise_pct': 100.0 * (hz_u / hz_f - 1.0) if hz_f > 0 else None,
                       'u_l2': float(np.sqrt((Ud ** 2).mean())), 'u_mean_md1': float(Ud[:, :n_md1].mean()), 'u_mean_md2': float(Ud[:, n_md1:].mean()),
                       'config': {'steps': A.ceil_steps, 'lr': A.ceil_lr, 'B_train': A.ceil_B, 'lam': A.ceil_lam, 'n_eval': A.ceil_eval_n,
                                  'seed_train': A.ceil_seed_train, 'seed_eval': A.ceil_seed_eval, 'pcoh_conflict': PC['conflict'],
                                  'param': A.ceil_param, 'nonneg': int(A.ceil_nonneg), 'w1': float(A.ceil_w1), 'w2': float(A.ceil_w2),
                                  'init': A.ceil_init, 'init_files': A.ceil_init_files, 'init_n': A.ceil_init_n, 'lr_sched': A.ceil_lr_sched,
                                  'lr_end': A.ceil_lr_end, 'grad_avg': A.ceil_grad_avg},
                       'final_loss': hist[-1]['loss'] if hist else None, 'history': hist, 'fault_info': fi_c,
                       'val': hval, 'selected_step': best['step'], 'val_acc_best': best['acc'],
                       'run2': {'val_every': A.ceil_val_every, 'val_n': A.ceil_val_n, 'seed_val': A.ceil_seed_val, 'clip': A.ceil_clip},
                       'u_npz': 'dbs_CEIL_%s.npz' % A.name, 'runtime_s': time.time() - t0c,
                       'last': LAST, 'report_last': int(A.ceil_report_last),
                       'pinned': bool(_frac_pin > 0.5), 'frac_steps_u_rms_lt_1e-3': _frac_pin, 'init': INIT_REC}
        print('[CEIL] %s@%s cost %.1f pp RF %.3f [%.3f, %.3f] MD rise %s %%' % (nm_c, sv_c, cost['point'], rf['point'], rf['lo'], rf['hi'],
              OUT['ceil']['md_rise_pct']), flush=True)
        if A.ceil_search == 'df' and DFREC is not None:
            DFREC['heldout'] = {'n': int(len(c_h)), 'cor_healthy': [int(q) for q in c_h], 'cor_fault': [int(q) for q in c_f],
                                'cor_fault_u': [int(q) for q in c_u], 'rec_pp': 100.0 * float(c_u.mean() - c_f.mean()),
                                'rec_pp_ci': ci(100.0 * float(c_u.mean() - c_f.mean()), [100.0 * (c_u[i].mean() - c_f[i].mean()) for i in I])}
            if U_last is not None:
                DFREC['heldout']['cor_fault_last'] = [int(q) for q in c_ul]
                DFREC['heldout']['rec_pp_last'] = 100.0 * float(c_ul.mean() - c_f.mean())
            DFREC['extra_arms'] = {}
            _ud = Ud.astype(np.float32)[:, :1]
            c_hs, hz_hs, _ = None, None, None
            U.data.copy_(torch.as_tensor(_ud, dtype=torch.float32, device=devc).reshape(U.shape))
            c_hs, hz_hs, _ = _eval('healthy+u(selected)', False, True)
            DFREC['harm_selected'] = {'acc_healthy_u': float(c_hs.mean()), 'harm_pp': 100.0 * float(c_h.mean() - c_hs.mean()), 'md_hz_healthy_u': hz_hs,
                                      'cor': [int(q) for q in c_hs], 'harm_pp_ci': ci(100.0 * float(c_h.mean() - c_hs.mean()), [100.0 * (c_h[i].mean() - c_hs[i].mean()) for i in I])}
            if U_last is not None:
                U.data.copy_(torch.as_tensor(Ul.astype(np.float32)[:, :1], dtype=torch.float32, device=devc).reshape(U.shape))
                c_hl, hz_hl, _ = _eval('healthy+u(last)', False, True)
                DFREC['harm_last'] = {'acc_healthy_u': float(c_hl.mean()), 'harm_pp': 100.0 * float(c_h.mean() - c_hl.mean()), 'md_hz_healthy_u': hz_hl}
            for nm_x, u_x in DFREC.pop('_extra'):
                U.data.copy_(torch.as_tensor(u_x, dtype=torch.float32, device=devc).reshape(U.shape))
                c_x, hz_x, _ = _eval('fault+' + nm_x, True, True)
                rf_x = ci(_rf(c_x.mean(), c_f.mean(), c_h.mean()), [_rf(c_x[i].mean(), c_f[i].mean(), c_h[i].mean()) for i in I])
                DFREC['extra_arms'][nm_x] = {'rf': rf_x['point'], 'rf_lo': rf_x['lo'], 'rf_hi': rf_x['hi'], 'acc_fault_u': float(c_x.mean()),
                                             'rec_pp': 100.0 * float(c_x.mean() - c_f.mean()), 'u_rms': float(np.sqrt((u_x ** 2).mean())),
                                             'md_hz': hz_x, 'cor': [int(q) for q in c_x]}
                c_xh, hz_xh, _ = _eval('healthy+' + nm_x, False, True)
                DFREC['extra_arms'][nm_x]['harm_pp'] = 100.0 * float(c_h.mean() - c_xh.mean())
                DFREC['extra_arms'][nm_x]['md_hz_healthy_u'] = hz_xh
                print('[CEILDF] arm %s RF %.3f [%.3f, %.3f] rec %.1f pp, healthy harm %.1f pp' % (nm_x, rf_x['point'], rf_x['lo'], rf_x['hi'], DFREC['extra_arms'][nm_x]['rec_pp'], DFREC['extra_arms'][nm_x]['harm_pp']), flush=True)
            if A.ceil_df_card_faults and A.ceil_df_card:
                DFREC['card_faults'] = {}
                nm0_, sv0_ = nm_c, sv_c
                for f_ in [q.strip() for q in A.ceil_df_card_faults.split(',') if q.strip()]:
                    nm_c, sv_c = f_.rsplit('@', 1)
                    U.data.copy_(best['U'])
                    c_ff, hz_ff, _ = _eval('fault[%s]' % f_, True, False)
                    c_fc, hz_fc, _ = _eval('fault[%s]+card' % f_, True, True)
                    DFREC['card_faults'][f_] = {'acc_fault': float(c_ff.mean()), 'acc_fault_card': float(c_fc.mean()), 'rec_pp': 100.0 * float(c_fc.mean() - c_ff.mean()),
                                                'cor_fault': [int(q) for q in c_ff], 'cor_fault_card': [int(q) for q in c_fc], 'md_hz_fault': hz_ff, 'md_hz_fault_card': hz_fc}
                nm_c, sv_c = nm0_, sv0_
            OUT['ceil']['df'] = DFREC
            OUT['ceil']['search'] = 'df'
        dump()
    elif A.mode == 'mechwire':
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import mechwire_core as MWC
        MWC.run_mode(dict(A=A, torch=torch, model=model, head=head, skip_head=skip_head, fault_on=fault_on, fault_off=fault_off,
                          forward_trial=forward_trial, gen_hl=gen_hl, PC=PC, devc=devc, T=T, sub=sub, n_md=n_md, n_md1=n_md1, n_rnn=n_rnn,
                          n_e=n_e, TSUB=TSUB, NFR=NFR, dt=dt, DBS=HERE, DBSX=DBSX, OUT=OUT, dump=dump, CF=CF, pops=pops))
    elif A.mode == 'resetfree':
        # [RESET-FREE 2026-10-27, study copy only] all logic in mechwire_core.run_resetfree; uses forward_trial unchanged and
        # the same Obs capture; no existing numeric path is touched.
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import mechwire_core as MWC
        MWC.run_resetfree(dict(A=A, torch=torch, model=model, fault_on=fault_on, fault_off=fault_off, forward_trial=forward_trial,
                               gen_hl=gen_hl, PC=PC, devc=devc, T=T, sub=sub, n_md=n_md, n_md1=n_md1, n_tot=n_tot, TSUB=TSUB,
                               OB=OB, mazzoni_causal=mazzoni_causal, OUT=OUT, dump=dump, HERE=HERE, head=head,
                               skip_head=skip_head, n_rnn=n_rnn, NFR=NFR, n_e=n_e, pops=pops, Rig=Rig))
    elif A.mode == 'ceilchk':
        jr = json.load(open(os.path.join(HERE, 'dbs_%s.json' % A.ceilchk_run)))['ceil']
        Uf = torch.as_tensor(np.load(os.path.join(HERE, jr['u_npz']))['u'], dtype=torch.float32, device=devc)
        nm_c, sv_c = jr['fault'], float(jr['sev'])
        n2_ = n_md - n_md1
        Upop = torch.cat([Uf[:, :n_md1].mean(1, keepdim=True).expand(-1, n_md1), Uf[:, n_md1:].mean(1, keepdim=True).expand(-1, n2_)], 1).contiguous()
        Ucon = torch.cat([Uf[:, :n_md1].mean().expand(Uf.shape[0], n_md1), Uf[:, n_md1:].mean().expand(Uf.shape[0], n2_)], 1).contiguous()
        for p_ in model.parameters():
            p_.requires_grad_(False)
        cur = {'u': None}

        def _uproto2(t, s_):
            return None if cur['u'] is None else cur['u'][t * sub + s_]

        def _fwd2(tr, Bn):
            x = torch.from_numpy(tr.x).float().to(devc)
            y = torch.from_numpy(tr.y).float()
            lab = T.extract_labels_FIXED(tr, y).to(devc).long()
            with torch.no_grad():
                sc = model.forward_rnn(x, torch.zeros(Bn, n_tot, device=devc), init_dynamics=None)
                pfc = torch.stack(sc[1:])[:, :, :n_rnn]
                T._set_readout_cues_for_trial(head, tr, devc)
                li, lg = None, []
                for k in range(pfc.shape[0]):
                    lt, li = head(pfc[k], li)
                    if skip_head is not None:
                        lt = lt + skip_head(x[k])
                    lg.append(lt)
                logit = torch.stack(lg)[-5:].mean(0)
            return logit, lab

        def _ev(tag, faulted, uv):
            sv_ = None
            if faulted:
                sv_, _fi = fault_on(nm_c, sv_c)
            cur['u'] = uv
            model._dbs_protocol = _uproto2
            cor = []
            try:
                for j in range((A.ceil_eval_n + A.B - 1) // A.B):
                    tr = gen_hl(A.ceil_seed_eval + j, PC['conflict'], A.B)
                    torch.manual_seed(A.ceil_seed_eval + j)
                    lgt, lab = _fwd2(tr, A.B)
                    cor.append((lgt.argmax(-1) == lab).cpu().numpy())
            finally:
                model._dbs_protocol = None
                cur['u'] = None
                if faulted:
                    fault_off(nm_c, sv_)
            c_ = np.concatenate(cor)[:A.ceil_eval_n].astype(float)
            print('[CEILCHK] %-14s acc %.4f' % (tag, c_.mean()), flush=True)
            return c_

        t0k = time.time()
        R_ = {'healthy': _ev('healthy', False, None), 'fault': _ev('fault', True, None), 'healthy+u': _ev('healthy+u', False, Uf),
              'fault+u': _ev('fault+u', True, Uf), 'fault+u_pop': _ev('fault+u_pop', True, Upop), 'fault+u_const': _ev('fault+u_const', True, Ucon)}
        I = boot_idx(len(R_['healthy']), A.nboot, 20261010)
        h, f = R_['healthy'], R_['fault']
        res = {}
        for k in ('fault+u', 'fault+u_pop', 'fault+u_const'):
            res[k] = {'acc': float(R_[k].mean()), 'RF': ci(_rf(R_[k].mean(), f.mean(), h.mean()), [_rf(R_[k][i].mean(), f[i].mean(), h[i].mean()) for i in I])}
        res['healthy+u'] = {'acc': float(R_['healthy+u'].mean()), 'd_vs_healthy_pp': ci(100 * (R_['healthy+u'] - h).mean(), 100 * (R_['healthy+u'][I] - h[I]).mean(1))}
        res['acc_healthy'] = float(h.mean())
        res['acc_fault'] = float(f.mean())
        OUT['ceilchk'] = {'run': A.ceilchk_run, 'fault': nm_c, 'sev': sv_c, 'results': res, 'n_eval': int(len(h)), 'u_rms': float(Uf.pow(2).mean().sqrt()),
                          'u_pop_rms': float(Upop.pow(2).mean().sqrt()), 'u_const_md1_md2': [float(Ucon[0, 0]), float(Ucon[0, -1])],
                          'ceil_run_rf': {'rf': jr['rf'], 'lo': jr['rf_lo'], 'hi': jr['rf_hi']}, 'runtime_s': time.time() - t0k}
        dump()
    elif A.mode == 'calib':
        # [2026-10-04 D07 / prereg s2 doses] per arm x target the value (pulse amp, or dc current) that raises the TARGET MD
        # population rate by each --calib_pcts % on the healthy network: separate trials (cid 1, paired with the cid-1
        # no-device reference), antidromic OFF, the grid walked upward from the anchor (0, 0 %) (amp 0 is bit-identical to no
        # device, check (1)) and stopped once the rise passes 1.25 x the largest target; first bracketing crossing, linear
        # interpolation, never extrapolated (unbracketed = None = that dose is unavailable for the arm).
        pcts = [float(v) for v in A.calib_pcts.split(',') if v.strip()]
        n_md2 = n_md - n_md1

        def pop_rate(R):
            return {'all_md': (n_md1 * R['MD1'] + n_md2 * R['MD2']) / n_md, 'md1': R['MD1'], 'md2': R['MD2']}
        cref = chain('CAL_ref', 1, None, None, 'none', 'healthy', A.K, A.B, nodevice=True, healthy_ref=True, probe=False); record(cref)
        r0 = pop_rate(cref['rates_trial_hz']); CAL = {}
        for ak in [v.strip() for v in A.calib_arms.split(',') if v.strip()]:
            form, fr = parse_arm(ak)
            grid = [float(v) for v in (A.calib_dc_grid if form == 'dc' else A.calib_grid).split(',') if v.strip()]
            for tgt in [v.strip() for v in A.calib_targets.split(',') if v.strip()]:
                key = '%s|%s' % (ak, tgt); used, rise = [0.0], [0.0]
                for g in grid:
                    spec = arm_spec(form, fr, tgt, g, 0.0)
                    S = chain('CAL_%s_%s_%g' % (ak.replace(':', ''), tgt, g), 1, spec, {'kind': 'openloop', 'amp': spec['amp']},
                              'none', 'healthy', A.K, A.B, probe=False)
                    record(S); used.append(g); rise.append(100.0 * (pop_rate(S['rates_trial_hz'])[tgt] / r0[tgt] - 1.0))
                    if rise[-1] >= 1.25 * max(pcts):
                        break
                amp_for = {}
                for t in pcts:
                    gi = next((i for i in range(1, len(used)) if (rise[i - 1] - t) * (rise[i] - t) <= 0 and rise[i] != rise[i - 1]), None)
                    amp_for['%g' % t] = None if gi is None else float(used[gi - 1] + (t - rise[gi - 1]) * (used[gi] - used[gi - 1]) / (rise[gi] - rise[gi - 1]))
                CAL[key] = {'form': form, 'freq': fr, 'target': tgt, 'value_is': 'dc' if form == 'dc' else 'amp', 'grid': used,
                            'rise_pct': rise, 'amp_for_pct': amp_for}
                print('[DBS] CALIB %s: rise %s -> %s' % (key, np.round(rise, 1).tolist(), amp_for), flush=True)
        OUT['calib'] = {'network': os.path.basename(run_dir), 'seed': seed, 'ckpt': ck, 'ref_rates_hz': r0, 'pcts': pcts,
                        'antidromic': 0.0, 'cid': 1, 'n_trials_per_point': A.K * A.B, 'arms': CAL,
                        'rule': 'prereg s2 doses; healthy, separate trials (cid 1), antidromic off, first bracketing crossing from the (0, 0) anchor, linear, never extrapolated'}
        dump()
    elif A.mode == 'powref':
        # [W6 A3(h)] healthy-window FLD relative power (6-14 Hz) of THIS network, device off (amp 0, bit-identical to no device
        # by check (1)), full 1 s windows only: the reference the OTHER networks' PowerThreshold reads. Also the probe sigma
        # (A3(l)): per-trial SD of the MD1 field over the delay window, mean over trials.
        if POWB != (6.0, 14.0) and not SMOKE:
            raise SystemExit('[DBS] powref is defined for the 6-14 Hz band')
        S = chain('POWREF_healthy_amp0', 0, devspec(amp=0.0), {'kind': 'openloop', 'amp': 0.0}, 'none', 'healthy', A.K, A.B,
                  healthy_ref=True, probe=False)
        W = S['device_summary']['windows']
        rp = np.array([w_['reads']['fld_relpow'] for w_ in W if not w_['partial']], dtype=float)   # [n_win, B]
        record(S)
        OUT['powref'] = {'network': os.path.basename(run_dir), 'seed': seed, 'ckpt': ck, 'band': list(POWB), 'win_substeps': LWIN,
                         'relpow_windows_per_chain': rp.T.tolist(), 'n_windows_per_chain': int(rp.shape[0]), 'B': A.B, 'K': A.K,
                         'own_p95_info_only': float(np.nanpercentile(rp, 95)) if rp.size else None,
                         'probe_sigma_md1_field': S['sigma_md1_field_delay'],
                         'probe_sigma_def': 'per-trial SD of the MD1 field (MD1-mean i_syn) over the delay window (frames 42-72), mean over trials (= train.py --audit_delta_impulse sigma_ongoing)'}
        dump()
    else:
        # MAP: healthy reference, one untreated (no-device) fault base per fault@sev, then the device arms; [W6] paired
        # trial bootstrap per arm vs its own fault base and the healthy reference; M1 operator ground truth per fault;
        # optional A3(f)(g) comparators per arm: REGION (same pattern into pfc_e at equal charge) and BAND (all-MD trains at
        # 6.25 / 10 / 20 Hz at the arm's charge).
        SEVJ = (json.load(open(A.sev_json)).get('ladder', {}).get('chosen', {}) if A.sev_json else {})
        FL = [v for v in A.map_faults.split(';') if v.strip()]
        if A.flip_grid:
            # [2026-10-04, prereg s2] 4 x 4 grid per pair at fractions of each fault's chosen severity. A cell with both
            # fractions 0 is the healthy reference, which the map records anyway, so it is not emitted twice.
            fr = [float(v) for v in A.flip_fracs.split(',') if v.strip()]
            FL = []
            for pair in [q.strip() for q in A.flip_grid.split(',') if q.strip()]:
                fa, fb = pair.split(':')
                for q_ in (fa, fb):
                    if q_ not in SEVJ:
                        raise SystemExit('[DBS] --flip_grid needs %s in --sev_json chosen %s' % (q_, sorted(SEVJ)))
                sa, sb = float(SEVJ[fa]), float(SEVJ[fb])
                for x in fr:
                    for y in fr:
                        if x == 0 and y == 0:
                            continue
                        if y == 0:
                            FL.append('%s@%.6g' % (fa, x * sa))
                        elif x == 0:
                            FL.append('%s@%.6g' % (fb, y * sb))
                        else:
                            FL.append('%s@%.6g+%s@%.6g@1' % (fa, x * sa, fb, y * sb))
            print('[DBS] FLIP GRID %d cells: %s' % (len(FL), FL), flush=True)
        href = 'MAP_ref_nodevice'
        record(chain(href, 0, None, None, 'none', 'healthy', A.K, A.B, nodevice=True, healthy_ref=True))
        comps = [c.strip() for c in A.map_comparators.split(',') if c.strip()]
        ARMS, UNAV = map_arm_list()
        ROUTE = None
        if A.route_ref:
            if not A.map_calib_json:
                raise SystemExit('[DBS] --route_ref needs --map_calib_json (the reference dose comes from the calib table)')
            rk, rd = A.route_ref.rsplit('@', 1)
            CJ = json.load(open(A.map_calib_json))['calib']
            if rk not in CJ['arms']:
                raise SystemExit('[DBS] --route_ref arm %r is not in the calib table' % rk)
            rv = CJ['arms'][rk]['amp_for_pct'].get('%g' % float(rd))
            if rv is None:
                raise SystemExit('[DBS] --route_ref dose +%s %% is unavailable for %s in the calib table' % (rd, rk))
            rform, rfr = parse_arm(rk.split('|')[0]); rtgt = rk.split('|')[1]
            ROUTE = {'ref_key': rk, 'ref_dose_pct': float(rd), 'ref_value': rv,
                     'ref_spec': arm_spec(rform, rfr, rtgt, rv, 0.0),
                     'arms': [k.strip() for k in A.route_arms.split(',') if k.strip()]}
            ARMS = [('ROUTEREF_%s_d%g' % (rk.replace(':', '').replace('|', '_'), float(rd)), ROUTE['ref_spec'])]
            print('[DBS] ROUTE contrast: charge reference %s at +%g %% (value %.5g); arms matched to its charge: %s'
                  % (rk, float(rd), rv, ROUTE['arms']), flush=True)
        OUT['map_arms'] = [[t_, sp_] for t_, sp_ in ARMS]; OUT['map_unavailable'] = UNAV
        print('[DBS] MAP %d arms per fault state; unavailable doses: %s' % (len(ARMS), UNAV), flush=True)
        BOOT, M1 = {}, {}
        for fs in FL:
            fn, sv = fs.rsplit('@', 1)                 # '+'-joined mixtures carry their own severities and end with '@1'
            if sv == 'ladder':
                if fn not in SEVJ:
                    raise SystemExit('[DBS] %s@ladder but %s is not in --sev_json chosen %s' % (fn, fn, SEVJ))
                sv = float(SEVJ[fn])
            sv = float(sv)
            fault = fn if sv > 0 else 'none'
            base = href if fault == 'none' else 'MAP_%s@%g_untreated' % (fn, sv)
            if fault != 'none':
                record(chain(base, 0, None, None, fn, 'constant', A.K, A.B, nodevice=True, sev0=sv))
                M1['%s@%g' % (fn, sv)] = m1_both(_flat(ARR[href]), _flat(ARR[base]), A.nboot, 20261006, A.shape_perm)
                M1['%s@%g' % (fn, sv)]['class_a_priori'] = FAULT_CLASS.get(fn)
                BOOT[base] = boot_map(base, base, href)
            for atag, spec in ARMS:
                    lab = 'MAP_%s@%g_%s' % (fn, sv, atag)
                    S = chain(lab, 0, spec, {'kind': 'openloop', 'amp': spec['amp']}, fault, 'constant', A.K, A.B, sev0=sv)
                    record(S); BOOT[lab] = boot_map(lab, base, href)
                    BOOT[lab]['operator_recovery'] = m1_both(_flat(ARR[href]), _flat(ARR[lab]), A.nboot, 20261006, A.shape_perm)  # [2026-10-06] healthy arms too
                    if fault == 'none':
                        BOOT[lab]['operator_change_healthy'] = BOOT[lab]['operator_recovery']  # retain local reader compatibility
                    if fault != 'none':
                        # [2026-10-04, required item 3] operator RECOVERY with a CI, which is the only scorable quantity
                        # for a fault whose behavioural cost A3(e) suppresses (md_pv_contact_loss_syn is exactly that).
                        BOOT[lab]['operator_rf'] = boot_operator_recovery(_flat(ARR[href]), _flat(ARR[base]),
                                                                          _flat(ARR[lab]), A.nboot, 20261008)
                    if ROUTE is not None:                     # matched-charge frequency twins of the reference arm
                        qref = np.asarray(S['device_summary']['q_per_chain']['stim'], dtype=float)
                        for rkey in ROUTE['arms']:
                            rf_, rt_ = rkey.split('|'); rform, rfreq = parse_arm(rf_)
                            rspec = arm_spec(rform, rfreq, rt_, 1.0, 0.0)
                            amps, npl = amps_for_q(rspec, qref, A.B, 0, A.K)
                            if rspec['form'] == 'dc':
                                rspec = dict(rspec, dc=float(np.mean(amps))); camp = 1.0
                            else:
                                camp = amps.tolist()
                            lr = '%s_ROUTE_%s' % (lab, rf_.replace(':', ''))
                            Sr = chain(lr, 0, rspec, {'kind': 'openloop', 'amp': camp}, fault, 'constant', A.K, A.B, sev0=sv)
                            Sr['q_match'] = {'ref': lab, 'q_ref': qref.tolist(), 'amp': amps.tolist(),
                                             'dry_pulses': None if npl is None else npl.tolist(),
                                             'q_realised': Sr['device_summary']['q_per_chain']['stim']}
                            record(Sr); BOOT[lr] = boot_map(lr, base, href)
                            if fault != 'none':
                                BOOT[lr]['operator_rf'] = boot_operator_recovery(_flat(ARR[href]), _flat(ARR[base]),
                                                                                  _flat(ARR[lr]), A.nboot, 20261008)
                                BOOT[lr]['rf_diff_vs_route_ref'] = boot_rf_diff(ARR[lr], ARR[lab], ARR[base], ARR[href],
                                                                                A.nboot, (lr, lab))
                    qref = np.asarray(S['device_summary']['q_per_chain']['stim'], dtype=float)
                    cl = []
                    if 'region125' in comps:      # [2026-10-04, A4] region-level MD stimulation: open-loop 125 Hz all-MD, equal charge
                        cl.append(('REGION125', devspec(form='train', freq=125.0, target='all_md', antidromic=spec['antidromic'])))
                    if 'band' in comps:
                        cl += [('BAND%g' % f, devspec(form='train', freq=f, target='all_md', antidromic=spec['antidromic']))
                               for f in (6.25, 10.0, 20.0)]
                    for tag, cs_ in cl:
                        amps, npl = amps_for_q(cs_, qref, A.B, 0, A.K)
                        lc = '%s_%s' % (lab, tag)
                        Sc = chain(lc, 0, cs_, {'kind': 'openloop', 'amp': amps.tolist()}, fault, 'constant', A.K, A.B, sev0=sv)
                        Sc['q_match'] = {'ref': lab, 'q_ref': qref.tolist(), 'amp': amps.tolist(),
                                         'dry_pulses': None if npl is None else npl.tolist(),
                                         'q_realised': Sc['device_summary']['q_per_chain']['stim']}
                        record(Sc); BOOT[lc] = boot_map(lc, base, href)
        OUT['bootstrap_map'] = BOOT; OUT['m1_operator'] = M1
        if ROUTE is not None:
            OUT['route_contrast'] = ROUTE
        dump()
    finalize()
    print('[DBS] wrote %s and %s (%.0f s) | %s' % (OUT_JSON, OUT_NPZ, time.time() - t0, PREREG_STATE), flush=True)
    raise _Done()


def _corr(a, b):
    a = np.asarray(a, dtype=float); b = np.asarray(b, dtype=float)
    if a.std() == 0 or b.std() == 0:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def _hook(*a, **kw):
    r = _orig_wp(*a, **kw)
    if kw.get('tag') == 'eval:rule_switch_audit':
        L = sys._getframe(1).f_locals
        if 'model' not in L or 'shared_head' not in L or L['shared_head'] is None:
            raise SystemExit('[DBS] could not reach model/shared_head in the eval frame')
        run(L['model'], L['shared_head'], L.get('hp', T.hp), L.get('skip_head', None))
        raise _Done()
    return r


if __name__ == '__main__':
    # [W6] every executable statement lives here, so `import dbs_eval` (test_w6_harness.py) loads no model and parses no CLI
    A = ap.parse_args()
    # [hub 2026-10-02, USER RULE] the PFC is NEVER stimulated: the device writes only into MD. The pfc_e region arm is retired.
    # [2026-10-04 fix] this guard sat at column 0, which closed the __main__ block: every run since 2026-10-02 16:17 exited 0 silently.
    if 'region' in A.map_comparators.split(',') or 'region' in A.smoke_ctrls.split(',') or A.target == 'pfc_e':
        raise SystemExit('[DBS] the PFC is never stimulated (user rule): region / pfc_e arms are retired')
    # [W6] file arguments are resolved against the launch directory NOW: the train.py bootstrap below chdirs to ROOT
    _abs = lambda p: os.path.abspath(os.path.expanduser(p)) if p else p    # noqa: E731
    for _k in ('op_json', 'oracle_json', 'sev_json', 'map_calib_json'):
        setattr(A, _k, _abs(getattr(A, _k)))
    for _k in ('pow_ref_json', 'probe_sigma_json'):
        setattr(A, _k, ','.join(_abs(q.strip()) for q in getattr(A, _k).split(',') if q.strip()))
    for _k in ('rt_ref', 'match_ref'):
        if getattr(A, _k):
            _p, _l = getattr(A, _k).rsplit(':', 1); setattr(A, _k, _abs(_p) + ':' + _l)
    torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', '2')))
    SMOKE = A.name.startswith('SMOKE')
    PRE = prereg_verify(HERE, SMOKE)
    PREREG_SHA, PREREG_STATE = PRE['prereg_sha256'], PRE['state']
    print('[DBS] PREREG %s | addendum superseded hashes %s' % (PREREG_STATE, PRE['addendum_superseded_lines']), flush=True)
    if PRE['prereg_ok']:
        print(open(os.path.join(HERE, 'PREREG_DBS.txt')).read(), flush=True)
    # [2026-10-04] the reader branches (--deliv_json, --sel_json) load no model and have no mode, so the smoke-name rule
    # (which exists to stop a real-looking name running the smoke protocol) does not apply to them.
    if A.mode == 'smoke' and not SMOKE and not (A.deliv_json or A.sel_json):
        raise SystemExit('[DBS] --mode smoke needs --name SMOKE*')
    LEDGER = os.path.join(HERE, 'ARM_LEDGER.tsv')
    print('[DBS] device: %s | W3 interaction_measures: present | W2 FAULT_CLASS: %s' % (
        DEVICE_SRC, 'present' if FAULT_CLASS else 'absent'), flush=True)
    if A.deliv_json:
        # [2026-10-04 D08 / A1] DELIVERABILITY of saved phase_locked runs. No model is loaded. Each run is one band x target
        # phase (band and phase_deg come from that run's own args), so the rule is applied exactly as preregistered.
        DEL = {}
        for pth in [os.path.abspath(os.path.expanduser(q.strip())) for q in A.deliv_json.split(',') if q.strip()]:
            d = json.load(open(pth))
            if d.get('smoke_only'):
                raise SystemExit('[DBS] %s is SMOKE: never used for inference (prereg s7)' % pth)
            ar = d['args']; bd = [float(v) for v in str(ar['band']).split(',')]
            # [2026-10-04 audit finding 18] A1's 85 %-within-45-deg gate applies ONLY to phase_locked arms. A
            # phase_shuffled control places one pulse at a uniformly random substep of each band-centre cycle, so it scores
            # at chance by construction and can never pass; gating it would mark every equal-charge control NOT DELIVERABLE
            # and delete the only control the phase_locked arm has. Shuffled arms are scored for the record and INHERIT the
            # locked arm's verdict.
            dv = {k: (v.get('device') or {}).get('form') for k, v in d['chains'].items()}
            labs = [k for k, f_ in dv.items() if f_ == 'phase_locked']
            shuf = [k for k, f_ in dv.items() if f_ == 'phase_shuffled']
            if not labs:
                raise SystemExit('[DBS] %s has no phase_locked chain (A1 gates the locked arm, not the shuffled control)' % pth)
            r = phase_deliverability(pth.replace('.json', '.npz'), labs + shuf, bd, ar['phase_deg'], A.deliv_tol_deg, A.deliv_min_frac)
            gate = all(r[k].get('deliverable') for k in labs if r[k].get('scored'))
            for k in shuf:
                if r[k].get('scored'):
                    r[k].update({'gated': False, 'deliverable': bool(gate), 'inherits_from': labs,
                                 'role': 'equal-charge phase_shuffled control: scored for the record, never gated by A1 '
                                         '(uniform phase placement scores at chance by construction)'})
            DEL[os.path.basename(pth)] = {'network': os.path.basename(os.path.dirname(d['ckpt'])), 'seed': d['seed'],
                                          'band': bd, 'phase_deg': ar['phase_deg'], 'arms': r}
            for lab, v in r.items():
                if not v['scored']:
                    print('[DBS] DELIV %-44s NOT SCORED: %s' % (lab, v['why']), flush=True); continue
                print('[DBS] DELIV %-44s band %s phase %g deg: %.1f %% of %d pulses within +-%g deg (chance %.1f %%) -> %s'
                      ' | mean error %+.1f deg, R %.2f' % (lab, bd, v['target_deg'], 100 * v['frac_within_tol'], v['n_pulses'],
                      v['tol_deg'], 100 * v['chance_frac'], 'DELIVERABLE' if v['deliverable'] else 'NOT DELIVERABLE',
                      v['mean_phase_error_deg'], v['resultant_length']), flush=True)
        json.dump({'name': A.name, 'mode': 'deliverability', 'prereg': PREREG_STATE, 'prereg_sha256': PREREG_SHA,
                   'prereg_record': PRE, 'provenance': env_prov('cpu'), 'rule': 'addendum A1: >= %g of pulses within +-%g deg '
                   'of target against an acausal zero-phase reference, else NOT DELIVERABLE and excluded from selection; the '
                   'three preregistered bands are never moved' % (A.deliv_min_frac, A.deliv_tol_deg), 'runs': DEL},
                  open(os.path.join(HERE, 'dbs_%s.json' % A.name), 'w'), indent=1)
        print('[DBS] wrote %s' % os.path.join(HERE, 'dbs_%s.json' % A.name), flush=True)
        print('[DBS] DONE')
        sys.exit(0)
    if A.sel_json:
        # [2026-10-04] SELECT: reads map JSONs and applies prereg s2 per network, then the >= 2 of 3 rule. No model is loaded.
        tg = tuple(v.strip() for v in A.sel_targets.split(',') if v.strip())
        NETS = {}
        for ent in [v for v in A.sel_json.split(';') if v.strip()]:
            nm, paths = ent.split('=', 1)
            P = parse_map_json([os.path.abspath(os.path.expanduser(q.strip())) for q in paths.split(',') if q.strip()])
            NETS[nm.strip()] = {'parsed': {'network': P['network'], 'seed': P['seed']},
                                'select': select_arms(P, tg, A.sel_rf_min)}
        # [2026-10-04 FIX] group the consensus by FAULT NAME, not by fault@severity. Each network chooses its own severity
        # from its own ladder by design, so drive_half is 'drive_half@0.75' on s456 and 'drive_half@1' on s21 / s404;
        # keying on the full state meant the >= 2-of-3 rule could never find two networks in one bucket and every
        # ladder-chosen fault was reported NO CONSENSUS on a single network. Each network's own severity is kept.
        fkey = lambda k: k.split('@')[0]                                       # noqa: E731
        states = sorted({fkey(k) for v in NETS.values() for k in v['select']})
        CONS = {}
        for st in states:
            per, sev_used = {}, {}
            for n, v in NETS.items():
                hit = [k for k in v['select'] if fkey(k) == st]
                if not hit:
                    continue
                if len(hit) > 1:
                    raise SystemExit('[DBS] %s has %d severities for fault %s in one network: %s' % (n, len(hit), st, hit))
                per[n] = v['select'][hit[0]]; sev_used[n] = hit[0].split('@')[1]
            wins = {n: (None if not r or r['withhold'] else r['winner']['atag']) for n, r in per.items() if r}
            wh = [n for n, r in per.items() if r and r['withhold']]
            cnt = {}
            for n, w in wins.items():
                if w:
                    cnt[w] = cnt.get(w, 0) + 1
            top = max(cnt.items(), key=lambda kv: kv[1], default=(None, 0))
            CONS[st] = {'winner_per_network': wins, 'withhold_networks': wh, 'n_networks': len(per),
                        'severity_per_network': sev_used,
                        'not_expressed_networks': [n for n, r in per.items() if r and r.get('not_expressed')],
                        'consensus_arm': (top[0] if top[1] >= 2 else None), 'n_agreeing': top[1],
                        'withhold_consensus': len(wh) >= 2,
                        'rule': 'prereg s0: a result holds only on >= 2 of 3 networks'}
            ne = CONS[st]['not_expressed_networks']
            print('[DBS] SELECT %-24s %-22s | sev %s | winners %s%s%s' % (
                st, ('WITHHOLD (>= 2 of 3)' if CONS[st]['withhold_consensus'] else
                     ('%s (%d of %d)' % (top[0], top[1], len(per)) if CONS[st]['consensus_arm'] else 'NO CONSENSUS')),
                json.dumps(sev_used), json.dumps(wins), (' | withhold %s' % wh) if wh else '',
                (' | NOT EXPRESSED %s' % ne) if ne else ''), flush=True)
        json.dump({'name': A.name, 'mode': 'select', 'prereg': PREREG_STATE, 'prereg_sha256': PREREG_SHA,
                   'prereg_record': PRE, 'provenance': env_prov('cpu'), 'targets': list(tg), 'rf_min': A.sel_rf_min,
                   'networks': NETS, 'consensus': CONS},
                  open(os.path.join(HERE, 'dbs_%s.json' % A.name), 'w'), indent=1)
        print('[DBS] wrote %s' % os.path.join(HERE, 'dbs_%s.json' % A.name), flush=True)
        print('[DBS] DONE')
        sys.exit(0)
    # ------------------------------------------------------------------ checkpoint + bootstrap (as policy_eval)
    ck = os.path.abspath(os.path.expanduser(A.ckpt))
    run_dir = os.path.dirname(ck)
    hpj = json.load(open(os.path.join(run_dir, 'hp.json')))
    seed = int(hpj['args']['seed'])
    if hpj['args'].get('mode') != 'volatile_4afc':
        raise SystemExit('checkpoint mode is %r, not volatile_4afc' % hpj['args'].get('mode'))
    LINKS = os.path.join(HERE, 'links', os.path.basename(run_dir))
    os.makedirs(LINKS, exist_ok=True)
    for _fn in (os.path.basename(ck), 'hp.json'):
        _src = os.path.join(run_dir, _fn); _dst = os.path.join(LINKS, _fn)
        if not os.path.exists(_dst):
            try:
                os.link(_src, _dst)
            except FileExistsError:            # [2026-10-04] two launches on the same network race here; samefile below decides
                pass
        if not os.path.samefile(_src, _dst):
            raise SystemExit('[DBS] %s exists and is not a hard link of %s' % (_dst, _src))
    link_ck = os.path.join(LINKS, os.path.basename(ck))
    PROV = os.path.join(HERE, 'prov', 'DBS_' + A.name)
    OUT_JSON = os.path.join(HERE, 'dbs_%s.json' % A.name)
    OUT_NPZ = os.path.join(HERE, 'dbs_%s.npz' % A.name)
    print('[DBS] args %s' % json.dumps(vars(A)), flush=True)
    sys.argv = ['train.py', '--eval_only', '--resume', link_ck, '--seed', str(seed), '--audit_rule_switch', '--save_dir', PROV]
    os.chdir(ROOT)
    sys.path.insert(0, CODE)
    import train as T    # noqa: E402
    _orig_wp = T.write_provenance
    T.write_provenance = _hook
    if T.args.mode != 'volatile_4afc':
        raise SystemExit('resolved mode %r' % T.args.mode)
    try:
        T.mode_volatile_4afc()
    except _Done:
        print('[DBS] DONE')
        sys.exit(0)
    raise SystemExit('[DBS] train.py returned without reaching the rule-switch eval branch')
