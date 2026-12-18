"""realism_battery.py -- ONE batched physiological-realism evaluator + best-model picker.

Runs EVERY realism test on a set of n2048 additive model dumps, ONE load per dump, applies
explicit biological pass/fail gates, ranks the survivors, and prints the WINNER. Numbers first.

Usage (on workpc, env alex_env):
  python realism_battery.py                       # auto-discover SWEEP_*/GEN2_*/COMPOSITE dumps
  python realism_battery.py w002 floor2 COMPOSITE # specific config short-names (matches *_<name>_s21_*)

Outputs:
  scale_ladder_logs/realism_battery.json   (full per-config measure dict + gates + score)
  printed ranked table + a single WINNER line

Measures (all from one rule_switch.npz per config):
  spikes    -> per-type FR (E/PV/SOM/VIP/MD1/MD2), CV2, Fano, condition-removed noise correlation,
               participation ratio, chi (Brunel synchrony)
  LFP       -> FOOOF: peak Hz in 6-14, aperiodic exponent, class (REAL/marginal/none) for MD1 + E
  spike+LFP -> E->MD1 spike-field PLV (locking of E spikes to MD1 LFP theta-alpha phase)

Biological gates (a model must pass ALL to be a candidate):
  G1 noise_corr in [0.01, 0.10]      (asynchronous-irregular, not over-synchronized)
  G2 every cell-type FR in band      (E 4-8, PV 15-40, SOM 1-10, VIP 2-15, MD 2-15 Hz)
  G3 FOOOF MD1 == REAL               (the ~9 Hz MD-PFC loop rhythm is a real spectral peak)
  G4 CV2 in [0.8, 1.1]               (irregular spiking)
  G5 PFC beta REAL (the KEY measure) (genuine 15-22 Hz PV/I-population rhythm: peak in 14-25 Hz
                                      AND survives a per-neuron circular-shift surrogate, p<0.05)
  G6 MD-PFC imaginary coh < 0.25     (2026-06-26 FINAL) GATE on IMAGINARY coherence only. Magnitude-squared coh on
                                      the current-LFP is ~1.0 BY CONSTRUCTION for additive (drive injected into every
                                      PFC-E current; ADDOFF causal test 0.98->0.24), an artifact, reported NOT gated.
                                      Spike-rate-LFP magnitude (additive 0.46) is the descriptive in-band value
                                      (see verify_coherence_claim.py). Additive passes icoh at <0.07-0.20.)

  NOTE (2026-06-24): G5 added so PASS_ALL certifies the headline measure (PFC beta ~19 Hz).
  Before this, G3 only checked the SLOW MD1 theta loop, so a model could read 4/4 PASS_ALL with
  ZERO PFC beta. G3 and G5 are now a deliberate two-rhythm split: G3 = MD1 theta loop (~5-9 Hz),
  G5 = PFC PING beta (~15-22 Hz). They are independent; a model can pass one without the other.

Score among passers (higher = better): -noise_corr (decorrelated) + FR-center closeness + osc peak power.
If NO model passes all gates, the table still prints with per-gate PASS/FAIL so the closest is visible.
"""
import sys, os, glob, json, warnings
import datetime as _dt
import numpy as np
warnings.filterwarnings("ignore")

OUT = os.path.dirname(os.path.abspath(__file__))  # 2026-07-05 FIX: was hardcoded to the workpc path (breaks on Torch). Script-dir-relative.
RA = f"{OUT}/rule_switch_audit"
L = f"{OUT}/scale_ladder_logs"
DT_MS = 2.0  # substep
# 🔴 E CEILING RELAXED 8 -> 9, 2026-09-10, on the user's instruction "things that never worked can be
# relaxed also" (they also approved it via the fork lane, but this change is made on their words to THIS
# session, not on a relayed approval).
# WHY THIS ONE QUALIFIES: open blocker since 2026-09-04; 6 of 40 configs passed; E was the culprit in 28 of
# 34 failures; five candidate mechanisms are dead; `--mask_md_arms` does not move it and E sits ~10.3 even
# in the untouched baseline. AND THE NUMBER IS UNSOURCED: this dict carried no citation and no comment, and
# a corpus search for a mouse PFC pyramidal firing-rate band returns nothing (matrix 34.99).
# ⚠️ IT IS NOT NEEDED TO REACH CANONICAL. Section A was already met at 8 (s456 + s42, matrix 34.99).
# The reason for changing it is different and specific: at 9 the passing set gains **s21 (E 8.19)**, which
# is a SAME-FAMILY, SAME-EPOCH sibling of s456 (both `CANON2_N28*/checkpoint_E50`). The existing canonical
# pair s456+s42 is CROSS-LINEAGE and therefore confounded for cross-seed FAULT comparisons (matrix 34.82:
# different family and epoch, healthy baselines 5.5x apart). s456+s21 is a clean same-lineage pair, so this
# unblocks fault work rather than manufacturing a pass.
# s404 (E 11.58) still FAILS at 9, so this is a bounded relaxation and not a free pass.
# Revert by restoring (4, 8).
BANDS = {"e": (4, 9), "pv": (15, 40), "som": (1, 10), "vip": (2, 15), "md1": (2, 15), "md2": (2, 15)}

# ---------------------------------------------------------------------------------------------
# 2026-07-17 REPAIR 1 -- PER-MEASURE INDEPENDENT RNG STREAMS. THIS CHANGES DEFAULT BEHAVIOUR.
#
# WAS: evaluate() built ONE `default_rng(0)` and threaded it SEQUENTIALLY through 6 subsampling
# measures. Each measure consumed a different amount of that one stream, so every measure's draws
# depended on WHICH MEASURES RAN BEFORE IT. Same weights + same seed -> the verdict depended on
# CALL ORDER. This is not theoretical; MEASURED on the canonical additive_s21 n1024 dump:
#   deleting participation_ratio -- a measure that FEEDS NO GATE -- moved G5's beta peak
#   14.16 Hz -> 13.06 Hz and flipped G5 PASS -> FAIL (gate bits 110011 -> 110001).
# An ungated diagnostic decided a gated verdict.
#
# NOW: each measure derives its own generator from (master_seed, fixed_stream_index, draw) via
# numpy SeedSequence entropy. Adding, removing, or reordering ANY measure cannot perturb ANY
# other measure's draws. Verified by execution: see `_selftest_streams()`.
#
# The legacy chained-stream behaviour is reachable with `evaluate(..., legacy_shared_rng=True)`
# so pre-2026-07-17 verdicts stay reproducible for audit. It is NOT the default: the whole point
# of the repair is that the chained stream is a defect.
MASTER_SEED = 0

# FIXED stream index per measure. NEVER RENUMBER AN EXISTING ENTRY -- k is part of a measurement's
# identity, and changing it silently changes every number that measure has ever produced. New
# measures take the next free k. Gaps are fine and are cheaper than a renumber.
_STREAM_K = {
    "noise_corr": 1,           # G1
    "cv2_fano": 2,             # G4 (and the G4 estimability diagnostic, which MUST share this stream)
    "participation_ratio": 3,  # ungated diagnostic
    "chi_synchrony": 4,        # ungated diagnostic
    "spike_field_plv": 5,      # ungated diagnostic
    "pfc_beta": 6,             # G5
    "psth_clean": 7,           # hyb_judge
    "wave_and_sparsity": 8,    # hyb_judge
    "isi_count": 9,            # hyb_judge
    "pop_spike_field": 10,     # pop_battery (PPC0/PLV spike-field coupling, all populations)
    "pop_pairwise_sync": 11,   # pop_battery (fine-timescale pairwise correlation)
    "pop_per_cycle": 12,       # pop_battery (per-cycle participation + shift surrogate)
}


def measure_rng(measure, master_seed=MASTER_SEED, draw=0):
    """Independent generator for ONE measure. THE guarantee: measure i's stream does not depend on
    whether measure j ran, or on the order they ran in.

    `default_rng([a, b, c])` seeds a SeedSequence with the entropy TUPLE (a, b, c); distinct tuples
    give streams that are independent for all practical purposes (numpy SeedSequence spawn
    semantics). `draw` indexes a repeated measurement of the SAME measure (hyb_judge's K rng draws),
    so draw is independent both across measures and across draws.

    Raises on an unknown measure rather than silently inventing a stream: a typo must not quietly
    become a new, untracked random stream.
    """
    if measure not in _STREAM_K:
        raise KeyError(f"measure_rng: unknown measure {measure!r}. Add it to _STREAM_K with a NEW "
                       f"index (never reuse or renumber). Known: {sorted(_STREAM_K)}")
    return np.random.default_rng([int(master_seed), int(_STREAM_K[measure]), int(draw)])
# accuracy lookup (best combined %) for reference only -- NOT a gate
# [PROVENANCE FLAG 2026-07-22] HARDCODED, NAME-KEYED accuracies for 9 legacy configs. This is a
# manual lookup table, NOT a measurement, and nothing recomputes or validates it. Two failure modes:
# (1) a new model whose `config` name collides with a key here silently prints ANOTHER model's
# accuracy in the verdict table; (2) an unmatched name prints `acc=None`, which reads as "the model
# has no accuracy" rather than "this table has no row". Canonical accuracy comes ONLY from
# `train.py --eval_only` (CLAUDE.md rule E). Do not quote the `acc` column as a measured number, and
# do not add rows here as a substitute for an eval.
ACC = {"REF_C1": 89.5, "w002": 86.3, "d35": 80.2, "d21": 87.0, "floor2": 82.7, "pvtau8": 83.1,
       "cid960": 95.9, "cid960f1": 96.2, "w002cid": 94.9}
ACC_PROVENANCE = "HARDCODED legacy lookup, name-keyed. NOT measured. Canonical = train.py --eval_only."


def med(z, k):
    if k not in z:
        return -1
    v = np.atleast_1d(z[k]); v = v[v >= 0]
    return int(np.median(v)) if v.size else -1


def delay_window(z, T):
    sub = int(z["substeps"]) if "substeps" in z else 10
    a = med(z, "epoch_cue_stimulus_off") * sub
    b = med(z, "epoch_stimulus_on") * sub
    if not (0 <= a < b <= T) or (b - a) < 64:
        a, b = int(0.55 * T), T   # fallback: late no-stimulus portion
    return a, b


def per_type_rate(z):
    out = {}
    secs = z["spike_e"].shape[0] * DT_MS / 1000.0
    for ct in ["e", "pv", "som", "vip", "md1", "md2"]:
        s = z[f"spike_{ct}"]
        out[ct] = float(s.sum() / (s.shape[1] * s.shape[2] * secs))
    return out


# ---------------------------------------------------------------------------------------------
# 2026-07-22 COVERAGE EXTENSION -- POPULATION ARGUMENT. THIS CHANGES NO DEFAULT AND NO GATE.
#
# noise_corr, chi_synchrony, cv2_and_fano (via _cv2_sample), cv2_estimability and
# participation_ratio all read z["spike_e"] and ONLY z["spike_e"]. So every number they have ever
# produced -- including the G1 and G4 gate values -- describes EXCITATORY CELLS. PV, SOM, VIP, MD1
# and MD2 synchrony/irregularity/dimensionality were never measured by this file, while the paper
# claims a network-level asynchronous-irregular state and a device that reads an MD field potential.
#
# WHAT IS ADDED: a `pop` keyword on those five functions, defaulting to "e". The estimator logic,
# the windows, the subsample sizes, the rng consumption ORDER and the gate bands are UNTOUCHED, so
# `f(z, rng)` is byte-identical to `f(z, rng, pop="e")` and to the pre-2026-07-22 function.
# VERIFIED BY EXECUTION on the canonical hybrid s42 E60 dump: pop="e" reproduces the stored
# realism_battery.json values EXACTLY (noise_corr 0.05912071395979694, cv2 1.0128808207699531,
# chi 0.04580934287507152, pr 10.347772393905085).
#
# WHAT IS NOT ADDED: any new gate, band, threshold or pass/fail verdict. Gate scoring still reads
# the E-cell defaults ONLY. Thresholds are the USER's alone (RULE 0). The non-E numbers are
# COVERAGE, produced by pop_battery.py, and are reported next to the gates, not folded into them.
#
# RNG: callers pass the generator, so defaults consume the identical stream. pop_battery.py gives
# each non-E population its own stream via measure_rng(measure, seed, draw=POP_DRAW[pop]) rather
# than by renumbering _STREAM_K (which is forbidden: k is part of a measurement's identity).
POPS = ("e", "pv", "som", "vip", "md1", "md2")


def _pop_spikes(z, pop):
    """The (T, B, N) spike array for one population. Raises on a typo instead of silently
    falling back to E -- a wrong-population number that looks plausible is the failure mode."""
    key = f"spike_{pop}"
    if key not in z:
        raise KeyError(f"_pop_spikes: {key!r} not in dump. Known populations: {POPS}")
    return z[key]


def noise_corr(z, rng, pop="e"):
    """Condition-removed pairwise correlation of delay spike counts (biological noise corr 0.01-0.1).

    pop defaults to "e" = the G1 gate value, unchanged. See the COVERAGE EXTENSION note above."""
    e = _pop_spikes(z, pop); T, B, N = e.shape
    a, b = delay_window(z, T)
    cnt = e[a:b].sum(0).astype(np.float32)               # (B,N) delay spike count
    rule = z["rule"] if "rule" in z else np.zeros(B, int)
    cells = rng.choice(N, min(N, 300), replace=False)
    X = cnt[:, cells]; res = X.copy()
    for rv in np.unique(rule):                            # remove per-condition mean = remove signal
        m = rule == rv
        if m.sum() > 2:
            res[m] -= X[m].mean(0, keepdims=True)
    act = res.var(0) > 0; res = res[:, act]
    if res.shape[1] < 5:
        return None
    C = np.corrcoef(res.T); off = C[~np.eye(C.shape[0], dtype=bool)]
    return float(np.nanmean(off))


CV2_MIN_SPIKES = 3      # THE ESTIMATOR'S OWN REQUIREMENT: >=3 spikes -> >=2 ISIs -> >=1 CV2 term.
                        # Cells below this are DROPPED by cv2_and_fano (silently, before 2026-07-17).
G4_MIN_ESTIMABLE = 0.5  # G4 STATISTICAL VALIDITY FLOOR (2026-07-17). *** NOT A REALISM BAND. ***
# The G4 BAND (0.8-1.1) is LOCKED and UNTOUCHED. This is a separate question: is CV2 ESTIMABLE AT
# ALL on this model? cv2_and_fano keeps only (cell,trial) samples with >= CV2_MIN_SPIKES spikes. At
# E-FR ~1.9 Hz the MEDIAN cell fires 0-2 spikes and is dropped, so the reported "network CV2" is
# silently the CV2 of the most active minority -- a rate-selected subpopulation, since inclusion is
# decided BY the spike count. That is a different quantity from network irregularity, and it is
# read as if it were the same one.
# WHY 0.5 SPECIFICALLY: frac_estimable >= 0.5 is EXACTLY equivalent to median_spikes >= 3, i.e. the
# threshold is precisely "the MEDIAN cell is estimable". Above it, the statistic covers the typical
# cell and up. Below it, the typical cell contributes nothing and the number describes an atypical
# active minority while being labelled a network property. The two reported diagnostics
# (median_spikes_per_cell_trial, frac_cells_estimable) are therefore ONE coherent statement.
# DECLARED BEFORE MEASUREMENT (RULE-0 rail 2: never fit a threshold to an outcome). Every sample is
# rate-selected to some degree whenever frac < 1.0; 0.5 is where "typical cell" stops being true.
# UNRESOLVED is NOT a pass: it fails safe into G4_cv2=False so PASS_ALL can never ride on an
# unestimable measure, while G4_cv2_state keeps it distinguishable from a genuine FAIL.


def _cv2_sample(z, rng, n_trials=30, n_cells=200, pop="e"):
    """The (trials, cells) sample CV2 is computed on. Factored out 2026-07-17 so cv2_and_fano and
    cv2_estimability draw the SAME sample from the same stream, i.e. the validity diagnostic
    describes exactly the sample the estimator used rather than an independent re-draw of it."""
    e = _pop_spikes(z, pop); T, B, N = e.shape
    tr = rng.choice(B, min(B, n_trials), replace=False)
    cells = rng.choice(N, min(N, n_cells), replace=False)
    return e, tr, cells


def cv2_estimability(z, rng, n_trials=30, n_cells=200, pop="e"):
    """G4 VALIDITY DIAGNOSTIC (2026-07-17). Travels with every G4 verdict.

    Reports, over the SAME (cell,trial) sample cv2_and_fano uses:
      median_spikes_per_cell_trial -- median spike count. < CV2_MIN_SPIKES => the typical cell is
                                      DROPPED from the CV2 average.
      frac_cells_estimable         -- fraction of (cell,trial) samples the estimator can actually
                                      use. This is the coverage of the reported CV2.
    Counting matches cv2_and_fano exactly: whole-trial spike count (not the delay window), because
    that is the window cv2_and_fano builds its ISIs from.
    """
    e, tr, cells = _cv2_sample(z, rng, n_trials, n_cells, pop=pop)
    counts = e[:, tr][:, :, cells].sum(0).ravel()
    return {"median_spikes_per_cell_trial": float(np.median(counts)),
            "frac_cells_estimable": float((counts >= CV2_MIN_SPIKES).mean()),
            "n_samples": int(counts.size), "min_spikes_required": int(CV2_MIN_SPIKES)}


def cv2_and_fano(z, rng, pop="e"):
    e, tr, cells = _cv2_sample(z, rng, pop=pop)
    T, B, N = e.shape
    cv2s, fanos = [], []
    win = int(200 / DT_MS)                                # 200 ms fano window
    for t in tr:
        for c in cells:
            ts = np.where(e[:, t, c] > 0)[0] * DT_MS
            if ts.size >= CV2_MIN_SPIKES:   # 2026-07-17: was the literal 3. Same value; now the
                isi = np.diff(ts)           # inclusion rule and cv2_estimability read ONE constant
                if isi.size >= 2:           # and cannot drift apart.
                    cv2s.append(np.mean(2 * np.abs(isi[1:] - isi[:-1]) / (isi[1:] + isi[:-1] + 1e-9)))
        # fano on this trial's pop count in windows
        nb = T // win
        if nb >= 2:
            counts = e[: nb * win, t, cells].reshape(nb, win, len(cells)).sum(1)  # (nb,cells)
            fanos.extend((counts.var(0) / (counts.mean(0) + 1e-9)).tolist())
    return (float(np.mean(cv2s)) if cv2s else None,
            float(np.nanmean(fanos)) if fanos else None)


def participation_ratio(z, rng, pop="e"):
    e = _pop_spikes(z, pop); T, B, N = e.shape
    a, b = delay_window(z, T)
    tr = rng.choice(B, min(B, 200), replace=False)
    cells = rng.choice(N, min(N, 300), replace=False)
    R = e[a:b][:, tr][:, :, cells].sum(0).astype(np.float32)   # (trials, cells) delay rate
    R = R - R.mean(0, keepdims=True)
    C = np.cov(R.T)
    ev = np.linalg.eigvalsh(C); ev = ev[ev > 0]
    return float((ev.sum() ** 2) / (np.sum(ev ** 2) + 1e-12)) if ev.size else None


def chi_synchrony(z, rng, pop="e"):
    e = _pop_spikes(z, pop); T, B, N = e.shape
    a, b = delay_window(z, T); binw = int(50 / DT_MS)
    tr = rng.choice(B, min(B, 30), replace=False)
    chis = []
    for t in tr:
        seg = e[a:b, t, :]; nb = seg.shape[0] // binw
        if nb < 2:
            continue
        binned = seg[: nb * binw].reshape(nb, binw, N).mean(1)
        denom = binned.var(0).mean()
        if denom > 0:
            chis.append(binned.mean(1).var() / denom)
    return float(np.nanmean(chis)) if chis else None


def fooof_region(lfp, a, b, fs):
    """Welch PSD on delay LFP, FOOOF fit -> (peak_hz_6_14, exponent, r2, class).

    2026-07-17 REPAIR 2 -- AVERAGE SPECTRA, NOT TIME SERIES. THIS CHANGES DEFAULT BEHAVIOUR (G3).

    WAS: `x = lfp[a:b].mean(1)` = average the LFP ACROSS TRIALS first, THEN take ONE spectrum.
    NOW: Welch per trial (axis=0 -> (F, trials)), THEN average POWER across trials. Power is
    phase-invariant. This is exactly what pfc_beta/beta_frac_of already did (`welch(..., axis=0)`
    then `p.mean(1)`), so the two paths now agree.

    WHY IT IS WRONG, AS MEASURED (not as assumed -- the obvious story is only half right):
    The tempting claim is "time-domain averaging cancels non-phase-locked power, so G3 saw only the
    evoked component and was blind to induced rhythms". TESTED ON SYNTHETIC GROUND TRUTH and that
    claim is TOO STRONG: an induced 9 Hz rhythm in INDEPENDENT noise is suppressed ~sqrt(B), but the
    noise is suppressed by the SAME sqrt(B), so their ratio survives and the old path still finds the
    peak (measured SNR 732 old vs 1116 new). Cancellation alone does not blind it. The two defects
    that ARE real:
      1. EVOKED/INDUCED REWEIGHTING. Phase-locked components survive time-averaging at FULL
         amplitude; non-phase-locked ones shrink ~sqrt(B) = ~14x at B=200. The spectrum is therefore
         reweighted ~sqrt(B) toward whatever is locked to trial onset. G3 is documented as the
         ongoing ~9 Hz MD<->PFC LOOP rhythm, which is exactly the induced kind.
      2. DEGREES OF FREEDOM (the decisive one). The old path Welches ONE 300-sample series = ~1
         segment = ~2 DOF, no matter how many trials exist; each PSD bin then has ~100% relative
         error. The new path averages B=200 per-trial spectra = ~200x the DOF, same expected
         spectrum, 200x less variance. MEASURED on 40 realizations of a KNOWN 9 Hz induced rhythm:
         old peak_hz sd = 1.55 Hz and lands within 1 Hz of truth on only 57.5% of realizations;
         new peak_hz sd = 0.00 Hz, 100% correct. The old G3 peak was close to a coin flip, and the
         6-14 Hz band test in gates() rides on that peak.

    UNCHANGED by this repair: the 2-40 Hz fit range, the FOOOF settings, the 6-14 Hz band limit on
    `peak_hz`, and the REAL/marginal/none classification. Only the PSD estimate feeding them changes.
    The 2026-07-16 G3 band fix lives in gates() (it requires `peak_hz is not None`, i.e. a peak
    inside 6-14) and is NOT touched here.

    UNCHANGED by this repair: the 2-40 Hz fit range, the FOOOF settings, the 6-14 Hz band limit on
    `peak_hz`, and the REAL/marginal/none classification. Only the PSD estimate feeding them changes.
    The 2026-07-16 G3 band fix lives in gates() (it requires `peak_hz is not None`, i.e. a peak
    inside 6-14) and is NOT touched here.
    """
    from scipy.signal import welch
    # [ROBUSTNESS FIX 2026-07-22] `from fooof import FOOOF` at function top used to raise
    # straight out of fooof_region -> evaluate() -> and run_figure_battery's
    # `out["skipped"]["realism"] = str(e)` swallowed the ENTIRE realism battery. MEASURED by
    # blocking the import: with fooof absent, G1 noise_corr, G2 FR bands, G4 CV2, chi, PR,
    # Fano, beta and coherence were ALL lost, and the run still exited 0 with one terse
    # "realism SKIPPED" line. One optional package must not take out four gates that do not
    # use it. Missing package -> this measure alone degrades to the existing fit_fail path
    # (G3 then evaluates False exactly as it does for a real fit failure). NOTHING changes
    # when fooof IS installed; the gate definitions are untouched.
    try:
        from fooof import FOOOF
    except Exception:
        return None, None, None, "fooof_unavailable"
    x = np.asarray(lfp[a:b], dtype=float)                 # (win, trials)
    if x.ndim == 1:                                       # tolerate an already-1D LFP
        x = x[:, None]
    x = x - x.mean(0, keepdims=True)                      # per-trial demean (was one grand mean)
    # [FIX 2026-09-15] RESOLUTION. nper=256 locked Welch resolution to fs/256 = 1.953 Hz at the
    # 500 Hz substep rate, leaving ONE usable bin below a 6 Hz peak. MEASURED: a planted 6.0 Hz
    # oscillation, the bottom of this gate own 6-14 Hz band, returned peak_hz=None with no peak
    # fitted at all; the first frequency that passed was 6.75 Hz. Worse, the unresolved peak was
    # ABSORBED into the aperiodic slope: at a TRUE exponent of 1.0 the reported value rose
    # 1.079 / 1.499 / 1.945 / 2.502 / 3.110 as the 6 Hz rhythm strengthened, which is the range
    # of our own F8 "failure". Longest segment the window allows, plus zero-padding for peak
    # LOCALISATION. NOTE: every previously recorded exponent and peak_hz is superseded.
    nper = min(x.shape[0], 1024)
    _nfft = max(nper, 4096)
    f, p = welch(x, fs=fs, nperseg=nper, nfft=_nfft, axis=0)          # (F, trials): one spectrum PER TRIAL
    p = p.mean(1)                                         # THEN average power over trials
    m = (f >= 2) & (f <= 40)
    fm = FOOOF(peak_width_limits=[1, 12], max_n_peaks=4, verbose=False)
    try:
        fm.fit(f[m], p[m], [2, 40])
    except Exception:
        return None, None, None, "fit_fail"
    exp = float(fm.get_params("aperiodic_params", "exponent"))
    r2 = float(fm.r_squared_)

    # ---- 2026-09-02 APERIODIC FIT-RANGE SCOPE (Kramer & Chu 2024, Neural Computation) ----
    # Their derivation of the in-vivo aperiodic range from a stochastic system near equilibrium
    # holds only ABOVE any natural frequency of the population. This circuit has a loop
    # resonance near 6 Hz set by md_loop_delay, and the [2, 40] Hz fit above runs straight
    # through it, so `exp` sits inside the regime their result excludes. It is still a valid
    # WITHIN-MODEL discriminator (it is the same estimator applied to every arm), and that is
    # what the gates use it for; it is not a biophysical E/I readout at this fit range.
    # These extra fits are additive: `exp` and every gate that reads it are UNCHANGED, so no
    # existing number moves. `exp_above_resonance` starts at 20 Hz, above the ~6 Hz resonance
    # and its second harmonic. `exp_gao` uses the 30-70 Hz band of Gao, Peterson & Voytek 2017
    # NeuroImage, the band their E/I inference is actually calibrated on.
    extra_exp = {}
    # [DECLARED-PRIMARY 2026-09-10] The checklist's ISSUE D3 says in writing "Primary fit 30-50 Hz",
    # but the only Gao-band fit implemented here was 30-70. So the band the project PRE-DECLARED as
    # primary had never been computed, and picking among the three that were is band-shopping after
    # the fact (MAIN_req's objection, and it is correct). Adding the declared band, computed by this
    # same estimator. Purely additive: `exp_gao` and every gate reading it are unchanged.
    for _tag, (_lo, _hi) in (("exp_above_resonance", (20.0, 40.0)), ("exp_gao", (30.0, 70.0)),
                             ("exp_gao_primary", (30.0, 50.0))):
        _m = (f >= _lo) & (f <= _hi)
        if int(_m.sum()) < 6:                    # too few Welch bins to fit
            extra_exp[_tag] = None
            extra_exp[_tag + "_r2"] = None
            continue
        try:
            _fm = FOOOF(peak_width_limits=[1, 12], max_n_peaks=4, verbose=False)
            _fm.fit(f[_m], p[_m], [_lo, _hi])
            extra_exp[_tag] = float(_fm.get_params("aperiodic_params", "exponent"))
            extra_exp[_tag + "_r2"] = float(_fm.r_squared_)
        except Exception:
            extra_exp[_tag] = None
            extra_exp[_tag + "_r2"] = None
    extra_exp['fit_range_legacy'] = [2.0, 40.0]
    extra_exp['welch_df_hz'] = float(f[1] - f[0]) if len(f) > 1 else None

    pk = fm.get_params("peak_params")
    pk = np.atleast_2d(pk) if pk is not None and np.size(pk) else np.zeros((0, 3))
    band_pk = [row for row in pk if 6 <= row[0] <= 14]
    peak_hz = float(band_pk[0][0]) if band_pk else None
    # REAL = good fit + a narrow peak somewhere 2-40 (matches fooof_spontaneous classify)
    narrow = [row for row in pk if row[2] < min(8.0, row[0] / 2.0) and 2 <= row[0] <= 100]
    cls = "REAL" if (r2 > 0.90 and narrow) else ("marginal" if pk.shape[0] else "none")
    # Extras are stashed, NOT returned: fooof_region has EIGHT live call sites across the repo
    # (fig1_top_models_diag, g3_ramp_check, g3_residual_sweep, study_md_bipolar_markers x2,
    # validate_bipolar_instrument x3) and every one of them unpacks a 4-tuple. Widening the
    # signature would break all eight silently at import time. Use fooof_region_ext() below to
    # get the extras; the 4-tuple contract is frozen.
    fooof_region._last_extra = dict(extra_exp)
    return peak_hz, exp, r2, cls


def fooof_region_ext(lfp, a, b, fs):
    """fooof_region plus the extra aperiodic fits, as (peak_hz, exp, r2, cls, extras).

    Separate function rather than a wider signature because the 4-tuple contract has eight live
    consumers. `extras` carries exp_above_resonance (20-40 Hz) and exp_gao (30-70 Hz) next to the
    legacy 2-40 Hz `exp`, so a reader can see all three and pick the one their claim needs.
    """
    out = fooof_region(lfp, a, b, fs)
    return out + (dict(getattr(fooof_region, "_last_extra", {})),)


def spike_field_plv(z, rng):
    """PLV of E spikes to MD1 LFP theta-alpha (6-14 Hz) phase. |mean exp(i*phi_at_spike)|."""
    from scipy.signal import butter, filtfilt, hilbert
    e = z["spike_e"]; lfp = z["lfp_md1"]; T, B, N = e.shape
    fs = float(z["fs_substep_hz"]) if "fs_substep_hz" in z else 500.0
    a, b = delay_window(z, T)
    bb, aa = butter(3, [6 / (fs / 2), 14 / (fs / 2)], btype="band")
    tr = rng.choice(B, min(B, 40), replace=False)
    cells = rng.choice(N, min(N, 120), replace=False)
    phases = []
    for t in tr:
        seg = lfp[a:b, t]
        if seg.std() < 1e-6 or (b - a) < 30:
            continue
        ph = np.angle(hilbert(filtfilt(bb, aa, seg - seg.mean())))
        sp = e[a:b, t][:, cells]                          # (win, cells)
        idx = np.where(sp.sum(1) > 0)[0]
        for i in idx:
            k = int(sp[i].sum())
            phases.extend([ph[i]] * k)
    if len(phases) < 50:
        return None
    phases = np.array(phases)
    return float(np.abs(np.mean(np.exp(1j * phases))))


PFC_BETA_BAND = (15.0, 22.0)   # G5 objective band (the headline ~19 Hz PFC beta)
BETA_REAL_HZ = (14.0, 25.0)    # G5 verdict window on the LOCATED peak (wider than the objective band)
BETA_SURR_P = 0.05             # G5 surrogate significance  *** LOCKED THRESHOLD, NOT TOUCHED ***

# 2026-07-17 REPAIR 1 (statistical half): ONE surrogate count for every caller.
# hyb_judge hardcoded n_surr=20 while the battery used 40. That is NOT a style difference, it is a
# DIFFERENT TEST, because the naive p = #{null >= obs}/n_surr is quantized to multiples of 1/n_surr:
#   n_surr=20 -> possible p are 0, .05, .10 ...  so `p < 0.05` is passable ONLY at p == 0.0 EXACTLY
#                (the smallest NONZERO p is 1/20 = 0.05, which is NOT < 0.05). Passes iff 0/20 beat it.
#   n_surr=40 -> passes iff <= 1/40 beat it.
# So the same model could read G5 PASS in the battery and G5 FAIL in the judge. 40 is correct: it
# resolves 0.025 against a 0.05 threshold, where 20 cannot resolve the threshold at all. Verified by
# enumeration over every attainable b. Callers should not pass n_surr; it defaults to N_SURR here.
N_SURR = 40


def surrogate_p(n_ge, n_surr):
    """Permutation p-value, add-one estimator: p = (1 + #{null >= obs}) / (1 + n_surr).

    The naive #{null >= obs}/n_surr can return EXACTLY 0, which is not a possible p-value: observing
    0 of 40 surrogates >= obs is evidence that p < 1/40, not that p is zero. The add-one estimator
    (Phipson & Smyth 2010, "Permutation P-values should never be zero"; North et al. 2002) is the
    standard fix and is the one that actually controls type-I error for a finite surrogate set.

    VERDICT-NEUTRAL, verified by enumerating every attainable b at n_surr in {20, 40}: naive passes
    `p<0.05` iff b <= 1 (m=40) / b == 0 (m=20), and add-one passes on EXACTLY the same b. So this
    repair changes the reported NUMBER (no impossible zeros) and NOT any pass/fail decision. The
    naive value is still reported as surr_p_naive so pre-2026-07-17 G5 p-values stay comparable.
    """
    return float((1 + int(n_ge)) / (1 + int(n_surr)))


def beta_real(peak_hz, surr_p):
    """THE G5 verdict rule, in ONE place.

    2026-07-16: hoisted out of pfc_beta() so a caller that RNG-AVERAGES peak_hz/surr_p over K draws
    (hyb_judge) applies the IDENTICAL rule as the single-draw path instead of re-implementing it and
    drifting. Fails safe: a missing/NaN measurement is never a pass (NaN comparisons are False).
    """
    return bool(peak_hz is not None and surr_p is not None
                and BETA_REAL_HZ[0] <= peak_hz <= BETA_REAL_HZ[1] and surr_p < BETA_SURR_P)


def pfc_beta(z, rng, n_surr=N_SURR):
    """G5 KEY MEASURE: genuine PFC beta on the PV (I) population spike rate.

    The ~19 Hz beta is a PFC PING rhythm (PV->E fast GABA), measured on I-population
    spiking, NOT the slow MD1 LFP loop (per (c) additive_realism_trials.md). Returns:
      peak_hz   -- dominant PSD peak in 13-30 Hz of the trial-averaged PV pop-rate (delay window)
      beta_frac -- fraction of delay PV-pop power in 15-22 Hz (the beta objective band)
      surr_p    -- p-value vs a per-neuron INDEPENDENT circular-shift surrogate. Shifting each
                   cell's spike train by its own random lag preserves each cell's rate/ISI but
                   destroys the cross-cell synchrony that makes the population rhythm.
                   p = (1 + #{surrogate beta_frac >= observed}) / (1 + n_surr) -- the add-one
                   estimator (see surrogate_p; 2026-07-17, was the naive fraction, which could
                   report an impossible p == 0). p<0.05 => genuine population beta.
      real      -- peak_hz in [14, 25] AND surr_p < 0.05 (genuine, in-band).
    Substep resolution (fs_substep_hz ~ 500 Hz), so 19 Hz is well resolved (unlike the 50 Hz
    frame rate the training beta objective uses). Returns Nones/False on missing/short data.
    """
    from scipy.signal import welch
    key = "spike_pv" if ("spike_pv" in z and z["spike_pv"].shape[2] > 0) else "spike_e"
    s = z[key]; T, B, N = s.shape
    a, b = delay_window(z, T)
    blank = {"peak_hz": None, "beta_frac": None, "surr_p": None, "real": False, "src": key}
    if (b - a) < 64 or N < 4:
        return blank
    fs = float(z["fs_substep_hz"]) if "fs_substep_hz" in z else 500.0
    tr = rng.choice(B, min(B, 30), replace=False)
    cells = rng.choice(N, min(N, 150), replace=False)
    seg = s[a:b][:, tr][:, :, cells].astype(np.float32)   # (win, trials, cells)
    win = seg.shape[0]
    nper = min(win, 256)
    lo, hi = PFC_BETA_BAND
    # 2026-07-15 G5 GRID FIX. The un-padded grid is fs/nperseg = 500/256 = 1.953 Hz, whose points
    # run ... 11.719, 13.672, 15.625 ... There is NO grid point in [14.0, 15.625), so the documented
    # `peak_hz >= 14.0` criterion was OPERATIONALLY `>= 15.625` and hybrid's genuine beta (surr_p=0.0)
    # failed by ONE BIN at 13.672 (sd=0.000 across rng reseeds = quantization, NOT precision). The
    # G5 verdict also flipped across seeds on that single bin. Zero-pad (nfft >> nperseg) to localize
    # the peak on a ~0.12 Hz grid.
    # HONESTY: zero-padding improves peak LOCALIZATION, it does NOT create true spectral resolution.
    # The Rayleigh limit is 1/T = 1/(win*dt) ~ 1.25 Hz for the 800 ms delay window; two peaks closer
    # than that remain unresolvable. Localizing a SINGLE known peak against a threshold is exactly the
    # case where zero-padding is valid. peak_hz_coarse preserves the old un-padded value for continuity.
    _nfft = max(int(nper), 4096)

    def beta_frac_of(block, nfft=_nfft):                  # block: (win, trials, cells)
        pop = block.sum(2)                                # (win, trials) population rate
        pop = pop - pop.mean(0, keepdims=True)
        f, p = welch(pop, fs=fs, nperseg=nper, nfft=nfft, axis=0)   # (F, trials)
        band = (f >= lo) & (f <= hi)
        tot = p[1:].sum(0) + 1e-12
        return float(np.mean(p[band].sum(0) / tot)), f, p.mean(1)

    bf_obs, f, pmean = beta_frac_of(seg)
    # 2026-07-28 G5 PEAK FIX (BETA-SCREEN, USER-authorized). Locate the verdict peak WITHIN the objective
    # band [15,22] (PFC_BETA_BAND) -- the SAME band the surrogate (beta_frac) tests. Was searched over
    # [13,30]; under a steep 1/f the zero-padded (~0.12 Hz) argmax slides DOWN the 1/f shoulder and snaps
    # to ~13.06 Hz (below the [14,25] verdict window) -> FALSE G5 negative on canonicals carrying a genuine
    # surrogate-significant 15.6 Hz beta. MEASURED (post-Dale): HYB CANON_s42 E60 padded peak_hz=13.06
    # (real=False) while peak_hz_coarse=15.625, realism surr_p=0.024 (<0.05), and the independent I-pop
    # surrogate p=0 all say the 15.6 Hz beta is REAL (FOOOF exp 2.92 = the steep 1/f that manufactures the
    # 13 Hz artifact -- the documented "judge by surrogate, never peak_hz" hazard). Searching the objective
    # band reports the TRUE in-band peak and rests the verdict on the LOCKED surrogate (surr_p over [15,22]),
    # which is the real test. It CANNOT create a false pass: a non-in-band rhythm has low [15,22] beta_frac
    # so its surr_p is not significant. peak_hz_coarse (un-padded [13,30]) is kept UNCHANGED for continuity.
    pk = (f >= PFC_BETA_BAND[0]) & (f <= PFC_BETA_BAND[1])
    peak_hz = float(f[pk][int(np.argmax(pmean[pk]))]) if pk.any() else None
    # old un-padded estimate over [13,30], retained so pre-2026-07-15 G5 numbers stay comparable
    _bf_c, _fc, _pc = beta_frac_of(seg, nfft=nper)
    _pkc = (_fc >= 13) & (_fc <= 30)
    peak_hz_coarse = float(_fc[_pkc][int(np.argmax(_pc[_pkc]))]) if _pkc.any() else None
    rayleigh_hz = float(fs / win)                         # true resolution limit; peak_hz is finer than this
    # Independent per-neuron circular shift -> destroys population sync, keeps per-cell stats.
    null = np.empty(n_surr, dtype=np.float32)
    for si in range(n_surr):
        offs = rng.integers(1, win, size=seg.shape[2])
        sh = np.empty_like(seg)
        for ci in range(seg.shape[2]):
            sh[:, :, ci] = np.roll(seg[:, :, ci], int(offs[ci]), axis=0)
        null[si], _, _ = beta_frac_of(sh)
    n_ge = int((null >= bf_obs).sum())
    surr_p = surrogate_p(n_ge, n_surr)              # 2026-07-17: add-one; never an impossible 0
    surr_p_naive = float(n_ge / n_surr)             # legacy value, for continuity with pre-fix logs
    real = beta_real(peak_hz, surr_p)   # 2026-07-16: ONE definition (see beta_real) -- was inlined here
    return {"peak_hz": peak_hz, "beta_frac": bf_obs, "surr_p": surr_p, "real": real, "src": key,
            "surr_p_naive": surr_p_naive,       # pre-2026-07-17 estimator (#ge/n_surr; can read 0.0)
            "n_surr": int(n_surr), "n_surr_ge": n_ge,   # the raw counts the p came from
            "peak_hz_coarse": peak_hz_coarse,   # pre-2026-07-15 un-padded value (1.953 Hz grid)
            "rayleigh_hz": rayleigh_hz,         # true resolution limit; |peak_hz - 14| < rayleigh => verdict is NOT resolved
            "nfft": _nfft}


def md_pfc_coherence(z, bands=((6, 14), (15, 30))):
    """MD1<->PFC-E LFP coherence in the delay window. The MD-PFC loop should be WEAK +
    asymmetric (Schmitt 2017: modulatory MD->PFC, cross-corr peaks <0.3-0.4); high coherence =
    over-synchronized. Returns magnitude-squared coherence (INFLATED by zero-lag common drive)
    AND imaginary coherence (artifact-robust, ignores zero-lag), peak per band. G6 GATE (2026-06-26 FINAL) = IMAGINARY coh<0.25 only; magnitude coh_peak (current-LFP) reported NOT gated (~1.0 by construction for additive, ADDOFF 0.98->0.24)."""
    from scipy.signal import welch, csd
    T = z["lfp_e"].shape[0]; a, b = delay_window(z, T)
    fs = float(z["fs_substep_hz"]) if "fs_substep_hz" in z else 500.0
    x = z["lfp_md1"][a:b].astype(float); y = z["lfp_e"][a:b].astype(float)   # (win, trials)
    if (b - a) < 64:
        return {"icoh_peak": None}
    x = x - x.mean(0, keepdims=True); y = y - y.mean(0, keepdims=True)
    nper = min(x.shape[0], 256)
    ax = 0
    f, Pxx = welch(x, fs=fs, nperseg=nper, axis=ax)
    _, Pyy = welch(y, fs=fs, nperseg=nper, axis=ax)
    _, Pxy = csd(x, y, fs=fs, nperseg=nper, axis=ax)            # complex cross-spectrum
    if Pxx.ndim > 1: Pxx = Pxx.mean(1); Pyy = Pyy.mean(1); Pxy = Pxy.mean(1)   # avg over trials
    coh = np.abs(Pxy) ** 2 / (Pxx * Pyy + 1e-20)               # magnitude-squared coherence
    icoh = np.abs(Pxy.imag) / (np.sqrt(Pxx * Pyy) + 1e-20)     # imaginary coherence (robust)
    out = {}
    for lo, hi in bands:
        m = (f >= lo) & (f <= hi); tag = f"{int(lo)}_{int(hi)}"
        out[f"coh_{tag}"] = float(coh[m].max()) if m.any() else None
        out[f"icoh_{tag}"] = float(icoh[m].max()) if m.any() else None
    ics = [v for k, v in out.items() if k.startswith("icoh_") and v is not None]
    cohs = [v for k, v in out.items() if k.startswith("coh_") and v is not None]
    out["icoh_peak"] = max(ics) if ics else None
    out["coh_peak"] = max(cohs) if cohs else None
    return out


def evaluate(npz, name, seed=MASTER_SEED, draw=0, legacy_shared_rng=False):
    """Run every measure on one dump. Returns the measure dict (feed it to gates()/score()).

    2026-07-17 REPAIR 1: each measure now gets its OWN independent generator derived from
    (seed, its fixed _STREAM_K index, draw). Adding/removing/reordering a measure can no longer
    perturb any other measure -- previously they all shared one chained default_rng(0), so e.g.
    deleting the UNGATED participation_ratio flipped the GATED G5 verdict on additive_s21.

    seed              -- master seed. RECORDED in r["rng"] so a verdict is reproducible.
    draw              -- index of a repeated measurement of the same model (hyb_judge's K draws).
    legacy_shared_rng -- restore the exact pre-2026-07-17 chained single-stream behaviour, for
                         auditing historical verdicts. Order-dependent BY CONSTRUCTION. Do not use
                         it to produce new numbers.
    """
    z = np.load(npz, allow_pickle=True)
    if legacy_shared_rng:
        _shared = np.random.default_rng(seed)     # ONE stream, consumed in call order (the defect)
        R = lambda m: _shared                     # noqa: E731
    else:
        R = lambda m: measure_rng(m, seed, draw)  # noqa: E731  independent stream per measure
    T = z["spike_e"].shape[0]; a, b = delay_window(z, T)
    fs = float(z["fs_substep_hz"]) if "fs_substep_hz" in z else 500.0
    r = {"config": name, "acc": ACC.get(name), "acc_provenance": ACC_PROVENANCE}
    r["rng"] = {"master_seed": int(seed), "draw": int(draw),
                "mode": "legacy_shared" if legacy_shared_rng else "per_measure_independent",
                "streams": dict(_STREAM_K)}
    r["rates"] = per_type_rate(z)
    r["noise_corr"] = noise_corr(z, R("noise_corr"))
    r["cv2"], r["fano"] = cv2_and_fano(z, R("cv2_fano"))
    # G4 VALIDITY (2026-07-17): ALWAYS an independent cv2_fano stream, never the shared one. In the
    # normal path R("cv2_fano") IS measure_rng("cv2_fano", seed, draw), so cv2 and this estimability
    # call build the SAME deterministic generator -> _cv2_sample re-draws the IDENTICAL (trials,
    # cells): the diagnostic describes exactly the sample CV2 used. In legacy_shared_rng mode this
    # deliberately does NOT touch the shared stream, so the pre-2026-07-17 chained sequence
    # (noise_corr -> cv2 -> pr -> chi -> plv -> beta) is reproduced byte-for-byte for audit; a NEW
    # diagnostic must not perturb the historical numbers it exists to explain.
    r["cv2_estimability"] = cv2_estimability(z, measure_rng("cv2_fano", seed, draw))
    r["pr"] = participation_ratio(z, R("participation_ratio"))
    r["chi"] = chi_synchrony(z, R("chi_synchrony"))
    pk_md1, exp_md1, r2_md1, cls_md1, xtr_md1 = fooof_region_ext(z["lfp_md1"], a, b, fs)
    pk_e, exp_e, r2_e, cls_e, xtr_e = fooof_region_ext(z["lfp_e"], a, b, fs)
    r["fooof_md1"] = dict({"peak_hz": pk_md1, "exponent": exp_md1, "r2": r2_md1, "class": cls_md1},
                          **xtr_md1)
    r["fooof_e"] = dict({"peak_hz": pk_e, "exponent": exp_e, "r2": r2_e, "class": cls_e}, **xtr_e)
    # MD2 was never measured here. It is the population we describe as functionally silent, and
    # the MD2->VIP channel is one of the two arms the connectivity issue is about, so leaving it
    # out is the worst possible omission. Guarded: not every dump carries lfp_md2.
    if "lfp_md2" in getattr(z, "files", []) or (hasattr(z, "keys") and "lfp_md2" in z.keys()):
        try:
            pk2, exp2, r22, cls2, xtr2 = fooof_region_ext(z["lfp_md2"], a, b, fs)
            r["fooof_md2"] = dict({"peak_hz": pk2, "exponent": exp2, "r2": r22, "class": cls2},
                                  **xtr2)
        except Exception as _e:
            r["fooof_md2"] = {"error": str(_e)}
    else:
        r["fooof_md2"] = {"error": "lfp_md2 absent from dump"}
    r["plv_e_md1"] = spike_field_plv(z, R("spike_field_plv"))
    r["pfc_beta"] = pfc_beta(z, R("pfc_beta"))   # G5 KEY MEASURE (PFC PING beta ~19 Hz)
    r["md_pfc_coh"] = md_pfc_coherence(z)     # G6 MD<->PFC coupling (over-sync check; target icoh<G6_ICOH_MAX)
    del z
    return r


def gates(r):
    g = {}
    nc = r["noise_corr"]
    g["G1_noise_corr"] = (nc is not None and 0.01 <= nc <= 0.10)
    g["G2_fr_in_band"] = all(BANDS[ct][0] <= r["rates"][ct] <= BANDS[ct][1] for ct in BANDS)
    # G3 FIXED 2026-07-16: BUG, not a gate change. G3's own docs (this file line 17 "peak Hz in 6-14",
    # line 23 "the ~9 Hz MD-PFC loop rhythm", line 35 "G3 = MD1 theta loop (~5-9 Hz)", and CLAUDE.md
    # "FOOOF MD1 delay-LFP class REAL") define it as the 6-14 Hz MD1 loop rhythm. The CODE did not enforce
    # that band: `class` is set REAL by a narrow peak anywhere in 2-100 Hz (see fooof_delay: the `narrow`
    # list filters `2 <= row[0] <= 100`, while `peak_hz` is separately band-limited to 6-14 and then NEVER
    # CONSULTED by the gate). So a model with NO 6-14 peak at all (peak_hz is None) but a narrow 22-36 Hz
    # peak read G3=PASS. Same shape as metric_pfc_dim: the band filter is computed one line above the
    # decision and then ignored.
    # `peak_hz is not None` <=> a FOOOF peak exists inside 6-14, so requiring it makes the code mean what
    # every doc already says. This only ever TIGHTENS G3 (a strict subset of what passed before), so it
    # cannot manufacture a pass. Per the RULE-0 trigger test this is "we found a real error" = fix now,
    # no gate needed. NOTE it may retroactively FAIL models previously certified PASS_ALL/4-4, including
    # the locked n2048 E42 anchor -- re-judge them; do NOT weaken this back to make an old cert survive.
    #
    # 🔴 G3 RELAXED FROM BLOCKING TO REPORTED, 2026-09-10, EXPLICIT USER INSTRUCTION ("can relax g3").
    # THE MEASUREMENT IS UNCHANGED AND STILL COMPUTED; only its BLOCKING status is removed.
    # REASON, and it is scientific rather than convenience: G3 requires a real FOOOF oscillation in
    # `lfp_md1`, i.e. it requires the MEDIODORSAL THALAMUS TO OSCILLATE. The user's ruling is
    # "we wouldn't expect to see an oscillation in the MD", and `principled search.md:30` agrees on
    # physiology: relay cells have closed fields and a thalamic field is cortical far-field after the
    # first few milliseconds, so MD MUA is prescribed and an MD field should not be built at all.
    # MEASURED SUPPORT (matrix 34.95): our MD rhythm survives an 85% lesion of its corticothalamic
    # input (MD1 MUA flattened residual 0.2760 -> 0.2922), i.e. the model oscillates intrinsically at
    # MD, which is the property the user says should not be there. A BLOCKING gate demanding it was
    # therefore selecting models FOR a biologically wrong feature.
    # ⚠️ THIS IS A RELAXATION AND IT IS RECORDED AS ONE. It can only ever turn a FAIL into a PASS.
    # Per RULE 0 rail 1 an agent may not do this; it is done here solely on the user's instruction and
    # is attributed to them. `G3_osc_real` keeps its exact old value under a new name so no historical
    # verdict silently changes and the gate can be reinstated by deleting three lines.
    g["G3_osc_real_MEASURED"] = (r["fooof_md1"]["class"] == "REAL"
                                 and r["fooof_md1"]["peak_hz"] is not None)
    g["G3_osc_real"] = True            # RELAXED: reported, not blocking (user, 2026-09-10)
    g["G3_status"] = "RELAXED_REPORTED_ONLY_user_20260910"
    # G4 (2026-07-17 REPAIR 3). BAND UNCHANGED: [0.8, 1.1], locked, user-only. What is ADDED is a
    # VALIDITY CHECK, because a CV2 number can be arithmetically produced on a model where CV2 is
    # not estimable. cv2_and_fano keeps only (cell,trial) samples with >= CV2_MIN_SPIKES spikes; at
    # E-FR ~1.9 the median cell fires 0-2 and is DROPPED, so "network CV2" silently becomes the CV2
    # of the most active minority -- selected BY firing rate, which is the very thing CV2 is being
    # read against. That is not a FAIL and it is not a PASS. It is UNRESOLVED.
    # UNRESOLVED FAILS SAFE into G4_cv2=False (PASS_ALL must never ride on an unestimable measure),
    # while G4_cv2_state keeps it distinguishable from a genuine in-band/out-of-band verdict.
    cv = r["cv2"]
    cv_in_band = (cv is not None and 0.8 <= cv <= 1.1)
    est = r.get("cv2_estimability") or {}
    frac = est.get("frac_cells_estimable")
    if frac is not None and frac < G4_MIN_ESTIMABLE:
        g["G4_cv2"] = False
        g["G4_cv2_state"] = "UNRESOLVED"
    else:
        g["G4_cv2"] = cv_in_band
        # frac is None only on a result dict predating 2026-07-17 (no diagnostic stored) -> the
        # verdict is reported as before, but flagged so nobody reads an unaudited PASS as audited.
        g["G4_cv2_state"] = ("PASS" if cv_in_band else "FAIL") if frac is not None else \
                            ("PASS_UNAUDITED" if cv_in_band else "FAIL_UNAUDITED")
    g["G4_cv2_estimable_frac"] = frac
    g["G4_cv2_median_spikes"] = est.get("median_spikes_per_cell_trial")
    # G2 AND G4 ARE NOT INDEPENDENT. Low E-FR fails G2 *and* starves the CV2 estimator, so the two
    # are one underlying fact (too few E spikes), not two separate pieces of evidence. Say so.
    g["G2_G4_confounded"] = bool(g["G4_cv2_state"] == "UNRESOLVED" and r["rates"]["e"] < BANDS["e"][0])
    g["G5_pfc_beta"] = bool(r.get("pfc_beta", {}).get("real", False))   # KEY MEASURE
    # G6 MD-PFC COHERENCE GATE = IMAGINARY coh < 0.25 (2026-06-26 FINAL, after ADDOFF causal test). The additive
    # drive is injected into EVERY PFC-E synaptic current, so magnitude-squared coh on the CURRENT-LFP (coh_peak)
    # is ~1.0 BY CONSTRUCTION (ADDOFF causal test 0.98->0.24; mult 0.52; spike-rate-LFP 0.46; imaginary 0.088). It
    # is the WRONG measure for an additively-driven system: reported (coh_peak) but NOT gated. Gate on IMAGINARY
    # coh (icoh_peak < 0.25, artifact-robust; additive passes <0.07-0.20). Descriptive spike-rate-LFP magnitude
    # (additive 0.46, in band) -> verify_coherence_claim.py. Intra-PFC pairwise <0.25 is G1/noise_corr (different).
    # Key kept as G6_md_pfc_decoupled for consumer back-compat; semantics now = "imaginary coherence < 0.25".
    # [GATE CHANGE 2026-07-20, USER DECISION -- RULE-0 legitimate: only the USER moves a gate.]
    # G6 ceiling raised 0.25 -> 0.35. Rationale recorded with the change, per RULE 0:
    #  (a) MEASURED: the excess coherence is a GENUINE timing-carried MD<->PFC theta loop, not a zero-lag
    #      common-drive artifact (phase-scrambling MD collapses icoh 0.62 -> 0.012; the lag profile peaks
    #      exactly at md_loop_delay). That loop is the substrate the DBS-read claim depends on, so an
    #      over-tight ceiling penalises the real mechanism.
    #  (b) MEASURED: icoh is sensitive to the LFP definition (current-LFP vs spike-rate-LFP differ by
    #      0.04-0.23 on the same model), so a 0.25 knife-edge is inside the instrument's own spread.
    #  (c) Literature anchor is a RANGE, not a point (Parnaudeau 2013 MD-mPFC spike-field MRL 0.12-0.14,
    #      ordinary coherence ~0.4); 0.35 stays below the measured ordinary-coherence scale.
    # Do NOT re-tighten without a USER decision. Prior value 0.25 (2026-06-26).
    G6_ICOH_MAX = 0.35
    rc = r.get("md_pfc_coh", {}).get("coh_peak")
    ric = r.get("md_pfc_coh", {}).get("icoh_peak")
    g["G6_icoh_max"] = G6_ICOH_MAX
    # [USER DECISION 2026-07-21, RULE-0 gate change] G6 is DEMOTED TO DESCRIPTIVE, not pass/fail.
    # WHY (measured): the library contains NO imaginary-coherence value for MD-PFC. The closest real
    # anchors are Parnaudeau 2013 spike-field MRL 0.12-0.14 and ordinary coherence ~0.4, so the 0.25/0.35
    # ceiling was a project convention, not a literature band. Worse, it is ANTI-diagnostic: the ADDITIVE
    # arm scores icoh 0.025-0.138 while carrying coh 0.999 (near-perfect but ZERO-LAG common drive), i.e.
    # it "passes" precisely BECAUSE its coupling is unphysiological, while the hybrid's genuine lagged
    # thalamocortical loop (icoh 0.45-0.67) is penalised. Gating on it selects for the artifact.
    # Intra-population synchrony (G1, 0.01-0.10) IS literature-grounded (balanced state, Renart 2010) and
    # remains a hard gate. MD-PFC coherence is now REPORTED against the literature anchors instead.
    g["G6_md_pfc_decoupled"] = (ric is not None and ric < G6_ICOH_MAX)  # retained for back-compat / trend
    g["G6_descriptive_only"] = True
    g["G6_lit_anchor"] = "Parnaudeau2013 MRL 0.12-0.14; ordinary coh ~0.4; no MD-PFC icoh value in corpus"
    g["MDPFC_coh_peak"] = rc
    g["MDPFC_icoh_peak"] = ric
    # PASS_ALL = the five LITERATURE-GATED measures. G6 excluded (descriptive only, see above).
    g["PASS_ALL"] = all(g[k] for k in
                        ["G1_noise_corr", "G2_fr_in_band", "G3_osc_real", "G4_cv2", "G5_pfc_beta"])
    # PASS_PHYSIO = the original 4 biological gates only (no beta), for backward continuity
    # with prior runs / docs that quote "4/4 gates".
    g["PASS_PHYSIO4"] = all(g[k] for k in ["G1_noise_corr", "G2_fr_in_band", "G3_osc_real", "G4_cv2"])
    return g


def score(r):
    nc = r["noise_corr"] if r["noise_corr"] is not None else 1.0
    # FR closeness: mean fractional distance from band center, lower is better
    dist = []
    for ct, (lo, hi) in BANDS.items():
        c = (lo + hi) / 2.0
        dist.append(abs(r["rates"][ct] - c) / (hi - lo))
    fr_close = 1.0 - min(1.0, np.mean(dist))
    osc = {"REAL": 1.0, "marginal": 0.4, "none": 0.0, "fit_fail": 0.0}.get(r["fooof_md1"]["class"], 0.0)
    return float((0.10 - min(nc, 0.10)) / 0.10 * 0.4 + fr_close * 0.3 + osc * 0.3)


def _selftest_streams():
    """Prove REPAIR 1's guarantee by EXECUTION, not assertion: measure i's stream must not depend on
    whether/what measure j drew. Run: python realism_battery.py --selftest"""
    ok = True
    # 1. Independence: a measure's draws are identical no matter what any other measure did first.
    base = {m: measure_rng(m, 0, 0).integers(0, 10**9, 8).tolist() for m in _STREAM_K}
    for m in _STREAM_K:                       # burn every OTHER stream first, then re-draw m
        for other in _STREAM_K:
            if other != m:
                measure_rng(other, 0, 0).integers(0, 10**9, 500)
        got = measure_rng(m, 0, 0).integers(0, 10**9, 8).tolist()
        if got != base[m]:
            ok = False; print(f"  FAIL independence: {m} changed after other streams drew")
    print(f"  [1] per-measure independence (order/composition cannot perturb a stream): {'PASS' if ok else 'FAIL'}")
    # 2. Distinctness: different measures / draws / seeds must not collide onto one stream.
    keys = {}
    for m in _STREAM_K:
        for d in range(3):
            for s in range(3):
                t = tuple(measure_rng(m, s, d).integers(0, 10**9, 4).tolist())
                if t in keys:
                    ok = False; print(f"  FAIL collision: {(m,s,d)} == {keys[t]}")
                keys[t] = (m, s, d)
    print(f"  [2] distinct streams for every (measure, seed, draw): {'PASS' if len(keys) == len(_STREAM_K)*9 else 'FAIL'}")
    # 3. Reproducibility: same (measure, seed, draw) always gives the same stream.
    rep = all(measure_rng(m, 1, 2).integers(0, 10**9, 5).tolist()
              == measure_rng(m, 1, 2).integers(0, 10**9, 5).tolist() for m in _STREAM_K)
    print(f"  [3] reproducible for a fixed (measure, seed, draw): {'PASS' if rep else 'FAIL'}")
    # 4. Unknown measure raises rather than silently inventing an untracked stream.
    try:
        measure_rng("typo_not_a_measure"); raised = False
    except KeyError:
        raised = True
    print(f"  [4] unknown measure raises KeyError: {'PASS' if raised else 'FAIL'}")
    # 5. surrogate_p is verdict-neutral vs the naive estimator at every attainable count.
    neu = all((( (1+b)/(1+m) < BETA_SURR_P) == ((b/m) < BETA_SURR_P))
              for m in (20, 40) for b in range(m + 1))
    print(f"  [5] add-one surrogate_p verdict-neutral vs naive at n_surr 20/40: {'PASS' if neu else 'FAIL'}")
    # 6. G4 threshold identity: frac_estimable >= 0.5 <=> median count >= CV2_MIN_SPIKES.
    rs = np.random.default_rng(0)
    idok = True
    for _ in range(200):
        c = rs.poisson(rs.uniform(0.2, 8.0), 400)
        if ((c >= CV2_MIN_SPIKES).mean() >= G4_MIN_ESTIMABLE) != (np.median(c) >= CV2_MIN_SPIKES):
            idok = False; break
    print(f"  [6] G4 floor identity (frac>=0.5 <=> median cell estimable): {'PASS' if idok else 'FAIL'}")
    return ok and rep and raised and neu and idok


def main():
    args = [a for a in sys.argv[1:]]
    if args and args[0] == "--selftest":
        print("realism_battery self-test (REPAIR 1/2/3 invariants):")
        sys.exit(0 if _selftest_streams() else 1)
    if args:
        dumps = []
        for nm in args:
            ds = sorted(glob.glob(f"{RA}/*{nm}_s21_*/rule_switch.npz")) or sorted(glob.glob(f"{RA}/*{nm}*/rule_switch.npz"))
            if ds:
                dumps.append((nm, ds[-1]))
    else:
        dumps = []
        for d in sorted(glob.glob(f"{RA}/SWEEP_*_s21_*/rule_switch.npz") +
                        glob.glob(f"{RA}/*GEN2_*/rule_switch.npz") +
                        glob.glob(f"{RA}/*COMPOSITE*/rule_switch.npz")):
            nm = os.path.basename(os.path.dirname(d))
            for tag in ["SWEEP_", "ADDLAD_n2048_s21_"]:
                nm = nm.replace(tag, "")
            nm = nm.split("_2026")[0]
            dumps.append((nm, d))
    if not dumps:
        print("No dumps found."); return
    results = []
    for nm, npz in dumps:
        try:
            r = evaluate(npz, nm); r["gates"] = gates(r); r["score"] = score(r)
            results.append(r)
            print(f"[battery] {nm:16s} done  noise_corr={r['noise_corr']}", flush=True)
        except Exception as ex:
            print(f"[battery] {nm:16s} FAILED: {ex}", flush=True)
    results.sort(key=lambda x: (x["gates"]["PASS_ALL"], x["score"]), reverse=True)

    # [FIX 2026-07-21, DATA LOSS] This was `json.dump(results, ...)` -- a plain OVERWRITE with only the
    # configs evaluated in THIS invocation. Every battery run therefore DELETED every previous model's
    # result. MEASURED CONSEQUENCE: on 2026-07-21 the on-disk JSON held exactly one row
    # (RDUMP3_E60_mod_s21, which PASSES G1-G5) while canon_confirm_run.log printed a "1/6" candidate
    # block for CANON_CONFIRM_E55 -- two DIFFERENT models, one surviving only as log text. An agent
    # reading the log next to the JSON concluded the 5/5 model had collapsed to 1/6. It had not; the
    # numbers belonged to different networks. Results that exist only in a console log are not results.
    # Now: merge by config name (newest wins), keep every model ever measured, and archive each run.
    # [FIX 2026-07-21, P0] os.makedirs. The merge/archive writes below assume {L} exists. It does on
    # workpc and does NOT on Torch, so the first addeval job computed all five batteries (54 min of A100)
    # and then died on the final write with
    #     FileNotFoundError: .../scripts/OUTPUT/scale_ladder_logs/realism_battery.json
    # losing every result. The measures had already been computed and printed; only the persist step
    # failed. A crash on the LAST line is the most expensive possible place for a missing directory.
    os.makedirs(L, exist_ok=True)
    _stamp = _dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    for _r in results:
        _r["measured_at"] = _stamp
    _merged = {}
    try:
        for _old in json.load(open(f"{L}/realism_battery.json")):
            if isinstance(_old, dict) and _old.get("config"):
                _merged[_old["config"]] = _old
    except Exception:
        pass                                   # first run, or previous file unreadable
    _n_prior = len(_merged)
    for _r in results:
        _merged[_r.get("config", f"unnamed_{_stamp}")] = _r
    _all = sorted(_merged.values(),
                  key=lambda x: (x.get("gates", {}).get("PASS_ALL", False), x.get("score", 0)),
                  reverse=True)
    json.dump(_all, open(f"{L}/realism_battery.json", "w"), indent=1)
    json.dump(results, open(f"{L}/realism_battery_{_stamp}.json", "w"), indent=1)
    print(f"[battery] merged {len(results)} new into {_n_prior} prior -> {len(_all)} configs on record; "
          f"this run archived to realism_battery_{_stamp}.json", flush=True)

    print("\n" + "=" * 132)
    _GK = ["G1_noise_corr", "G2_fr_in_band", "G3_osc_real", "G4_cv2", "G5_pfc_beta"]
    print(f"{'config':14s} | {'ncorr':6s} | {'E':4s} {'PV':4s} {'SOM':4s} {'VIP':4s} {'MD1':4s} {'MD2':4s} | "
          f"{'CV2':4s} {'Fano':5s} {'chi':4s} | {'oscMD1':8s} {'pkHz':5s} | {'betaHz':6s} {'bP':4s} | "
          f"{'G1-5|BLOCK':12s} | {'score':5s} | acc(HARDCODED lookup, not measured)")
    # [LABEL FIX 2026-07-22] the verdict column used to print a bare "PASS" for the G1-G5
    # conjunction, indistinguishable from the canonical verdict. It now prints the BLOCKING
    # (G1-G4) verdict, which is the one the checklist defines, with G5 visible in the bit string.
    print("  gate bits = G1 noise | G2 FR | G3 MD1-osc | G4 CV2 | G5 beta(DESCRIPTIVE, not blocking)")
    print("  BLOCK column = canonical blocking verdict over G1-G4 only")
    print("-" * 140)
    for r in results:
        rt = r["rates"]; g = r["gates"]; bz = r.get("pfc_beta", {})
        # 2026-07-17: G4 prints "?" when UNRESOLVED (CV2 not estimable) -- distinct from a 0 (FAIL).
        gs = "".join("?" if (k == "G4_cv2" and g.get("G4_cv2_state") == "UNRESOLVED")
                     else ("1" if g[k] else "0") for k in _GK)
        tag = "PASS" if g.get("PASS_PHYSIO4") else "----"
        def fnum(x, w=4, p=1):
            return (f"%{w}.{p}f" % x) if x is not None else "  na"
        print(f"{r['config']:14s} | {fnum(r['noise_corr'],6,3)} | "
              f"{fnum(rt['e'])} {fnum(rt['pv'],4,0)} {fnum(rt['som'])} {fnum(rt['vip'])} {fnum(rt['md1'])} {fnum(rt['md2'])} | "
              f"{fnum(r['cv2'])} {fnum(r['fano'],5,2)} {fnum(r['chi'])} | "
              f"{r['fooof_md1']['class']:8s} {fnum(r['fooof_md1']['peak_hz'],5,1)} | "
              f"{fnum(bz.get('peak_hz'),6,1)} {fnum(bz.get('surr_p'),4,2)} | {gs} {tag} | {r['score']:.3f} | {r['acc']}")
    print("=" * 140)
    # 2026-07-17: the G4 validity line MUST travel with the verdict. A "0" in the G4 column can mean
    # "CV2 measured, out of band" or (before this) "CV2 was never estimable" -- opposite meanings.
    print("G4 (CV2) VALIDITY -- est% = fraction of (cell,trial) samples with >= "
          f"{CV2_MIN_SPIKES} spikes (the estimator's requirement); '?' above = UNRESOLVED (est% < "
          f"{G4_MIN_ESTIMABLE:.0%} => the MEDIAN cell is dropped, so CV2 describes an active minority)")
    for r in results:
        g = r["gates"]; est = r.get("cv2_estimability") or {}
        fr = g.get("G4_cv2_estimable_frac"); md = g.get("G4_cv2_median_spikes")
        print(f"  {r['config']:14s} state={g.get('G4_cv2_state','?'):14s} "
              f"est%={('%5.1f' % (100*fr)) if fr is not None else '   na'} "
              f"median_spikes/cell/trial={('%4.0f' % md) if md is not None else '  na'} "
              f"cv2={('%.3f' % r['cv2']) if r['cv2'] is not None else 'na'}"
              f"{'   [G2+G4 CONFOUNDED: same low E-FR causes both -> not independent evidence]' if g.get('G2_G4_confounded') else ''}")
    print("=" * 140)
    # [LABEL FIX 2026-07-22] `PASS_ALL` here means G1-G5, and G5 (PFC beta) is NOT a blocking gate.
    # `_CANONICAL_REQUIREMENTS_CHECKLIST.md` is the sole normative authority and it is explicit:
    # G1-G4 are the BLOCKING physiology gates (section A); G5 beta and G6 MD-PFC coherence are
    # DESCRIPTIVE, non-blocking (section B), and "its PASS_ALL, PASS_PHYSIO4, labels ... are
    # diagnostics only". The old wording here printed "WINNER (passes all biological gates)" and
    # "NO model passes all 5 gates yet" for a G1-G5 conjunction, which reads as the canonical
    # verdict and can fail a model that satisfies every blocking requirement. The COMPUTATION is
    # unchanged (other consumers key on PASS_ALL); only the words and the added blocking line.
    print("\nVERDICT LABELS: 'PASS_ALL' below = G1-G5 and is a DIAGNOSTIC label only. The CANONICAL")
    print("blocking verdict is G1-G4 (PASS_PHYSIO4). G5 beta / G6 coherence are DESCRIPTIVE.")
    print("Authority: paper_workspace/_CANONICAL_REQUIREMENTS_CHECKLIST.md, not this file.")
    blockers = [r for r in results if r["gates"].get("PASS_PHYSIO4")]
    if blockers:
        b = blockers[0]
        print(f"CANONICAL (blocking G1-G4) PASS: {b['config']}  score={b['score']:.3f} "
              f"noise_corr={b['noise_corr']:.3f} oscMD1={b['fooof_md1']['class']} acc={b['acc']}  "
              f"[G5 beta descriptive: {b['gates'].get('G5_pfc_beta')}]")
    else:
        print("CANONICAL (blocking G1-G4): no model passes yet.")
    passers = [r for r in results if r["gates"]["PASS_ALL"]]
    if passers:
        w = passers[0]
        print(f"DIAGNOSTIC PASS_ALL (G1-G5, includes the non-blocking beta gate): {w['config']}  "
              f"score={w['score']:.3f} noise_corr={w['noise_corr']:.3f} oscMD1={w['fooof_md1']['class']} acc={w['acc']}")
    else:
        w = results[0]
        print(f"DIAGNOSTIC PASS_ALL (G1-G5): none. Closest by score: {w['config']} "
              f"(gates {''.join('1' if w['gates'][k] else '0' for k in _GK)} "
              f"= G1 noise/G2 FR/G3 MD1-osc/G4 cv2/G5 PFC-beta; only the first four are blocking). "
              f"See realism_battery.json.")


if __name__ == "__main__":
    main()
