"""
interaction_measures.py -- reusable why-INTERACTION measures for the XOR-contingency experiments.
Built 2026-07-17. Incorporates the workflow corrections (LIVE_FACTS 2026-07-17 registry / stale_claims
STALE_0717d):
  - Non-separability = Sobol S_cs > 0 = centered-INTERACTION-matrix rank >= 1. RAW response-tensor rank is
    the WRONG object (additive [[0,1],[1,2]] and XOR [[0,1],[1,0]] are BOTH rank 2). Use the ANOVA-centered
    interaction matrix.
  - S_cs is a MULTIPLICATIVE property (pure product gives S_cs=0.333), NOT hybrid-specific. It separates
    additive (S_cs=0) from {mult, hybrid} (S_cs>0); it does NOT prove why-HYBRID.
  - Discriminate WHY-HYBRID by the COUPLING-LOCUS mixed partial d2 i_rec/d(gain)d(add) in a TRAINED net,
    NOT by readout S_cs (an additive-COUPLED net solves XOR via recurrence with a rank-2 readout, so
    readout S_cs measures task success/failure, not coupling type). That measure lives in train.py (needs
    the model forward + autograd); this module covers the readout/behavioral interaction measures only.

Estimators (all take a per-trial scalar response y and integer factor labels ctx, stim in {0,1,...}):
  sobol_scs        -- ANOVA-unbiased 2nd-order interaction variance fraction, with a within-stim
                      permutation null p-value.
  centered_interaction_matrix / _rank -- the ANOVA-centered interaction matrix and its numerical rank.
  additive_r2      -- fraction of variance a best additive model a(ctx)+g(stim) explains (= 1 - S_cs for 2x2).
Self-test (`python interaction_measures.py`) checks additive / product / XOR against known values.
"""
import numpy as np


def _cell_means(y, ctx, stim):
    cvals, svals = np.unique(ctx), np.unique(stim)
    M = np.full((len(cvals), len(svals)), np.nan)
    counts = np.zeros_like(M)
    for i, cc in enumerate(cvals):
        for j, ss in enumerate(svals):
            m = (ctx == cc) & (stim == ss)
            if m.sum() > 0:
                M[i, j] = y[m].mean()
                counts[i, j] = m.sum()
    return M, counts, cvals, svals


def centered_interaction_matrix(y, ctx, stim):
    """ANOVA-centered interaction matrix: cell_mean - row_marginal - col_marginal + grand_mean.
    This is the object whose rank/norm equals non-separability. Zero iff y = a(ctx) + b(stim)."""
    M, counts, _, _ = _cell_means(y, ctx, stim)
    grand = np.nanmean(M)
    row = np.nanmean(M, axis=1, keepdims=True)
    col = np.nanmean(M, axis=0, keepdims=True)
    return M - row - col + grand


def centered_interaction_rank(y, ctx, stim, rel_tol=0.1):
    """Numerical rank of the ANOVA-centered interaction matrix, using a tolerance RELATIVE to the cell-mean
    scale so that a near-zero (noise-only) interaction reads rank 0. rel_tol = fraction of the largest
    cell-mean singular value below which an interaction singular value counts as zero."""
    M, _, _, _ = _cell_means(y, ctx, stim)
    M = np.nan_to_num(M, nan=0.0)
    C = np.nan_to_num(centered_interaction_matrix(y, ctx, stim), nan=0.0)
    m_scale = np.linalg.svd(M, compute_uv=False).max() if M.size else 0.0
    s = np.linalg.svd(C, compute_uv=False)
    thr = rel_tol * max(m_scale, 1e-12)
    return int(np.sum(s > thr))


def sobol_scs(y, ctx, stim, permute=True, nperm=500, seed=0):
    """Unbiased 2nd-order Sobol interaction fraction S_cs, with a within-stim permutation null.
    Returns (S_cs, p_value). S_cs in [0,1]; 0 = separable, higher = more interaction."""
    M, counts, cvals, svals = _cell_means(y, ctx, stim)
    if np.isnan(M).any():
        return np.nan, np.nan
    grand = y.mean()
    row = {i: y[ctx == cvals[i]].mean() for i in range(len(cvals))}
    col = {j: y[stim == svals[j]].mean() for j in range(len(svals))}
    inter = {(i, j): M[i, j] - (row[i] + col[j] - grand)
             for i in range(len(cvals)) for j in range(len(svals))}
    ss_inter = sum(counts[i, j] * inter[(i, j)] ** 2
                   for i in range(len(cvals)) for j in range(len(svals)))
    ss_tot = np.sum((y - grand) ** 2)
    n = len(y)
    df_inter = (len(cvals) - 1) * (len(svals) - 1)
    # unbiased: subtract df_inter * MSE (within-cell error)
    sse = 0.0
    for i, cc in enumerate(cvals):
        for j, ss in enumerate(svals):
            m = (ctx == cc) & (stim == ss)
            sse += np.sum((y[m] - M[i, j]) ** 2)
    mse = sse / max(n - len(cvals) * len(svals), 1)
    ss_inter_unb = max(ss_inter - df_inter * mse, 0.0)
    scs = ss_inter_unb / max(ss_tot, 1e-12)
    if not permute:
        return scs, np.nan
    rng = np.random.default_rng(seed)
    null = np.empty(nperm)
    for k in range(nperm):
        sp = stim.copy()
        for cc in cvals:
            m = ctx == cc
            sp[m] = rng.permutation(sp[m])
        null[k] = sobol_scs(y, ctx, sp, permute=False)[0]
    p = (np.sum(null >= scs) + 1) / (nperm + 1)
    return scs, float(p)


def additive_r2(y, ctx, stim):
    """Fraction of variance the best additive model a(ctx)+g(stim) explains. 1 - additive_r2 ~ S_cs (2x2)."""
    grand = y.mean()
    row = {cc: y[ctx == cc].mean() for cc in np.unique(ctx)}
    col = {ss: y[stim == ss].mean() for ss in np.unique(stim)}
    pred = np.array([row[c] + col[s] - grand for c, s in zip(ctx, stim)])
    ss_res = np.sum((y - pred) ** 2)
    ss_tot = np.sum((y - grand) ** 2)
    return 1.0 - ss_res / max(ss_tot, 1e-12)


def selection_vector_rotation(states_ctx0, states_ctx1):
    """Angle (deg) between the mean-difference axes in two conditions. Used to quantify how far the
    routing/flip axis rotates (e.g. intact vs timing-destroyed). states_* : [n_trials, n_features]."""
    def axis(X):
        v = X.mean(axis=0)
        n = np.linalg.norm(v)
        return v / n if n > 0 else v
    a, b = axis(states_ctx0), axis(states_ctx1)
    cos = np.clip(np.dot(a, b), -1.0, 1.0)
    return float(np.degrees(np.arccos(cos)))


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    N = 4000
    ctx = rng.integers(0, 2, N)
    stim = rng.integers(0, 2, N)
    noise = rng.normal(0, 0.05, N)

    cases = {
        "additive  y=c+s":       (ctx + stim).astype(float),
        "product   y=c*s":       (ctx * stim).astype(float),
        "XOR       y=c+s-2cs":   (ctx + stim - 2 * ctx * stim).astype(float),
        "gain(no flip) y=2cs":   (2.0 * ctx * stim).astype(float),
    }
    print("interaction_measures.py self-test (expected: additive S_cs=0 rank=0; product/XOR/gain S_cs>0 rank=1)")
    print(f"{'case':<24} {'S_cs':>7} {'p':>7} {'cent.rank':>10} {'add_R2':>8}")
    ok = True
    for name, y in cases.items():
        y = y + noise
        scs, p = sobol_scs(y, ctx, stim, nperm=300)
        rk = centered_interaction_rank(y, ctx, stim)
        r2 = additive_r2(y, ctx, stim)
        print(f"{name:<24} {scs:>7.3f} {p:>7.3f} {rk:>10d} {r2:>8.3f}")
        if name.startswith("additive"):
            ok &= (scs < 0.05 and rk == 0)
        else:
            ok &= (scs > 0.1 and rk == 1 and p < 0.05)
    print(f"\nSELF-TEST: {'PASS -- measures correctly separate additive (S_cs=0,rank=0) from interaction (S_cs>0,rank=1)' if ok else 'FAIL'}")
    print("NOTE: S_cs>0 = a product is needed (why-MULT). It does NOT prove why-HYBRID; for that, measure the")
    print("coupling-locus mixed partial d2 i_rec/d(gain)d(add) in the TRAINED model (train.py), not readout S_cs.")


# ============================================================================================
# PARNAUDEAU-COMPARABLE MD->PFC SPIKE-FIELD MEASURES (added 2026-09-06)
# ============================================================================================
# WHY THIS EXISTS. Our G6 number is a FIELD-FIELD imaginary coherence. The only mouse anchor for
# MD-PFC coupling (Parnaudeau et al. 2013 Neuron 77:1151-1162, chemogenetic MD inhibition) is a
# SPIKE-FIELD phase-locking measure, scored as the FRACTION OF MD UNITS whose locking increases at
# choice, plus a lag. Comparing our field-field number to their spike-field number by magnitude is
# a category error, so these functions compute THEIR quantity in THEIR bands.
#
# THEIR NUMBERS, from the PDF (paper_workspace/_PERTURBATION_SIGNATURE_MATRIX.md PART 8, 6a):
#   bands            theta 4-12, beta 13-30, gamma 40-60   (NOT our 6-14 / 15-30)
#   healthy          42.5% of MD units significantly INCREASE beta locking at choice (40 units)
#   MD inhibited     6.1% (33 units), OR = 0.09, p < 0.001
#   theta and gamma  NO CHANGE under the lesion
#   LFP power        NO CHANGE under the lesion  <- a power biomarker would have seen nothing
#   lag              MD LEADS mPFC by +20 +- 1.4 ms in beta (76 units, Wilcoxon p < 0.05)
PARNAUDEAU_BANDS = {"theta": (4.0, 12.0), "beta": (13.0, 30.0), "gamma": (40.0, 60.0)}

_EPOCH_FALLBACK_WARNED = set()


def _epoch_frame(z, key, default, ctx=""):
    """Read an epoch boundary from the dump. LOUD when it falls back, never silent.

    🔴 WHY (2026-09-16). A parallel lane found its window reader asking for
    `epoch_cue_on` / `epoch_cue_off` / `epoch_delay_on` / `epoch_delay_off`, **none of which exist in
    any dump**, so every window came from the function's own hardcoded fallbacks. It was harmless
    only by coincidence: their fallbacks happened to equal the stored boundaries (2/42, 42/72,
    77/82), so no number moved. **A silent fallback is a measurement reading a constant while
    appearing to read the data.**

    AUDITED HERE THE SAME DAY: this module requests `epoch_cue_stimulus_on`,
    `epoch_cue_stimulus_off`, `epoch_stimulus_on` and `epoch_response_off`, and all four are PRESENT
    in the dumps (2 / 42 / 72 / 82), so nothing in this file was affected. But the same silent
    `try/except -> default` pattern appeared in twelve places, and it would have hidden the defect
    just as effectively had a key been wrong.

    This helper keeps the default (so a dump genuinely lacking a key still runs) but WARNS ONCE per
    key so a fallback can never pass unnoticed, and records it in `_EPOCH_FALLBACK_WARNED` so a
    caller can assert the set is empty when it wants strictness.
    """
    try:
        import numpy as _np
        return int(_np.asarray(z[key]).flat[0])
    except Exception:
        tag = "%s::%s" % (ctx or "?", key)
        if tag not in _EPOCH_FALLBACK_WARNED:
            _EPOCH_FALLBACK_WARNED.add(tag)
            print("  [EPOCH FALLBACK] %s missing from the dump; using the hardcoded default %s. "
                  "THIS IS A MEASUREMENT READING A CONSTANT, NOT THE DATA." % (tag, default))
        return default


def mazzoni_weighted_field(z, ckpt_path, include_md_additive=False):
    """THE DEFENSIBLE PFC FIELD. Use this, not the stored `lfp_e`.

    Ported 2026-09-14 from `tmp/canon_decide/weighted_field.py::weighted_field` so the central
    measure module owns it instead of a scratch script (CLAUDE.md: keep code consolidated in
    central files). Behaviour is unchanged; only the checkpoint path is now an argument rather
    than a module constant, so it runs on any arm.

    WHY THE STORED FIELD IS NOT USABLE. Checklist caveat 33.289: `lfp_e` is a signed i_syn proxy
    that Mazzoni et al. 2015 explicitly reject as a field model, and it correlates with this
    weighted build at only r = -0.07 in the beta band. They are different physical quantities, so
    a coupling number is meaningless until its field object is named. The project's own history
    shows the cost: a disease beta effect read -50% on `lfp_e`, then "neither band" on an
    unweighted spike-sum at n=300, then -18.8% resolved on this weighted build at 1536 trials.

    WHAT IT COMPUTES. Presynaptic drive onto E cells, using the column sums of `weight_hh` onto the
    E rows per presynaptic population, delayed one substep, with MD delayed by `md_loop_delay`.
    Then the Mazzoni rectified sum:
        |AMPA(0.5/3.0 ms) * (E-drive + MD-drive), delayed 6 ms| + 1.65 * |GABA(0.5/6.0 ms) * (PV+SOM+VIP drive)|
    ⚠️ [2026-09-14] ON THE CANONICAL THE VIP->E BLOCK IS IDENTICALLY ZERO (max|w| = 0.0, frac
    nonzero = 0.0000), so the GABA term is PV+SOM ONLY. Measured column sums onto E: PV -255.9,
    SOM -23.8, VIP +0.0, E +147.8. The field is ~99.7% its GABA term (delay-window theta variance
    85.66 of 85.38 total, with the whole AMPA term contributing 0.15%). It is an inhibition meter.
    The 1.65 weight and the 6 ms AMPA delay are Mazzoni's, not ours.

    Returns an array shaped like the stored fields, (substeps, trials), ready to pass as the
    `field` argument of `collect_all_requirements` or as an injected LFP elsewhere.
    """
    import numpy as _np
    import torch as _torch
    from scipy.signal import fftconvolve as _fftconvolve

    ck = _torch.load(ckpt_path, map_location="cpu", weights_only=False)
    hp, sd = ck["hp"], ck["model_state_dict"]
    W = sd["weight_hh"].numpy().astype(_np.float64)
    n_rnn, n_md = int(hp["n_rnn"]), int(hp["n_md"])
    n_e = int(n_rnn * float(hp["e_prop"]))
    one = (n_rnn - n_e) // 3
    IDX = dict(E=_np.arange(0, n_e), PV=_np.arange(n_e, n_e + one),
               SOM=_np.arange(n_e + one, n_e + 2 * one), VIP=_np.arange(n_e + 2 * one, n_rnn),
               MD=_np.arange(n_rnn, n_rnn + n_md))
    md_delay = int(hp.get("md_loop_delay", 0) or 0)
    colsum = {k: W[_np.ix_(IDX["E"], cols)].sum(0) for k, cols in IDX.items()}

    fs = float(_np.asarray(z["fs_substep_hz"]).flat[0])

    # 🔴 [FIX 2026-09-16] MEMORY. THIS FUNCTION WAS UNRUNNABLE ON A REAL DUMP AND DIED WITH NO
    # TRACEBACK, which is what an OOM SIGKILL looks like from the outside. MEASURED on an RT3 dump:
    # the arrays are uint8 and shaped (820, 15360, 819), i.e. 15,360 trials, so spike_e alone is
    # 10.32 GB and the six populations are 16.1 GB. The previous two lines cast ALL of them to
    # float32 (a silent 4x = 64 GB) and held all five simultaneously, and the MD concatenate added a
    # third copy. Peak was ~90 GB and a single-seed build was killed on a 125 GB machine.
    # Each population is only ever needed to produce one (substeps, trials) drive vector, so the
    # array is now streamed in trial chunks, cast one chunk at a time, and freed immediately.
    # Peak is ~13 GB. The result differs only by float64 summation order (~1e-16 relative), because
    # MD is now accumulated md1-then-md2 instead of as one concatenated dot product.
    _CH = 1024

    def _proj(keys, vecs):
        """Project the populations named in `keys` (concatenated along the unit axis, in order)
        onto each column vector in `vecs`. Returns one (substeps, trials) float64 array per vec.
        Takes a LIST of vecs so MD is read off disk once even when the additive path is included."""
        outs, off = None, 0
        for kk in keys:
            a = z["spike_" + kk]                     # uint8 on disk, materialised once
            T_, B_, N_ = a.shape
            if outs is None:
                outs = [_np.zeros((T_, B_), dtype=_np.float64) for _ in vecs]
            for j, v in enumerate(vecs):
                vv = _np.asarray(v[off:off + N_], dtype=_np.float64)
                for b0 in range(0, B_, _CH):
                    b1 = min(b0 + _CH, B_)
                    outs[j][:, b0:b1] += a[:, b0:b1, :].astype(_np.float32) @ vv
            off += N_
            del a
        return outs

    def _roll1(d):
        """The one-substep presynaptic delay every drive term carries."""
        d = _np.roll(d, 1, axis=0)
        d[0] = 0
        return d.astype(_np.float32)

    def _drive(k):
        return _roll1(_proj([k.lower()], [colsum[k]])[0])

    def _biexp(tr, td, L=40):
        t = _np.arange(0, L, 1000.0 / fs)
        h = _np.exp(-t / td) - _np.exp(-t / tr)
        return h / h.sum()

    # MD is projected onto BOTH column vectors in a single pass over spike_md1/spike_md2, because
    # re-reading them per vector doubles the only other large read in this function.
    _md_vecs, _addc = [colsum["MD"]], None
    if include_md_additive:
        _add = sd.get("W_MD_to_PFC_add")
        if _add is None:
            raise KeyError("W_MD_to_PFC_add absent from this checkpoint; cannot include the additive MD path")
        _addc = _add.numpy().astype(_np.float64)[:, :n_e].sum(axis=1)   # per-MD-unit current onto E
        _md_vecs.append(_addc)
    _mdout = _proj(["md1", "md2"], _md_vecs)
    A_e, A_md = _drive("E"), _roll1(_mdout[0])

    # 🔴 [2026-09-14, PART 33.97] THE MD TERM ABOVE IS BUILT FROM weight_hh[E rows, MD cols], WHICH IS
    # NOT MD'S PATHWAY TO CORTEX. Measured on CANON2_N28_s456/checkpoint_E50.pt:
    #     weight_hh[E,MD]      max|w| 5.63e-05    <- what the line above uses
    #     W_MD_to_PFC_add      max|w| 2.27        =  40,343x larger, an ADDITIVE CURRENT into PFC
    #     W_MD_to_pfc          max|w| 6.59        = 117,020x larger, a MULTIPLICATIVE GAIN (softplus)
    # Consequence: the MD term supplies 3.9e-09 of the field's delay-window theta variance, and
    # deleting it entirely leaves the field unchanged (corr = 1.0000). The field therefore carries MD
    # only INDIRECTLY, through MD -> PFC cells -> their own synaptic currents.
    #
    # `include_md_additive=True` adds W_MD_to_PFC_add to the AMPA term. That path injects CURRENT into
    # PFC cells, and in Mazzoni's formulation the LFP IS the synaptic current onto pyramidal cells, so
    # it belongs. W_MD_to_pfc is deliberately NOT added: it sets gain through a softplus rather than
    # injecting current, so excluding it from an LFP model is a defensible modelling choice, but it is
    # a CHOICE and is stated here rather than silently inherited.
    # Default stays False so no number recorded before 2026-09-14 moves under anyone's feet.
    if include_md_additive:
        # [FIX 2026-09-15] _drive() rolls every presynaptic drive by 1 substep; this path bypassed it,
        # so the additive MD current arrived 2 ms EARLIER than every other term in the same sum.
        # MEASURED before the fix: onset 424 substeps with include_md_additive=False, 423 with True.
        # The roll now comes from the shared _roll1, so the two MD terms cannot drift apart again.
        A_md = A_md + _roll1(_mdout[1])

    if md_delay > 0:
        A_md = _np.roll(A_md, md_delay, axis=0)
        A_md[:md_delay] = 0
    G = -(_drive("PV") + _drive("SOM") + _drive("VIP"))
    dA = int(round(6 * fs / 1000.0))
    # [FIX 2026-09-15] CAUSALITY. mode="same" returns full[(L-1)//2:], so the synaptic filter responded
    # 9 substeps = 18.0 ms BEFORE its input: for a spike at t=400 the first nonzero output was at 393
    # (GABA) and 396 (AMPA). A field that precedes its own input cannot support ANY lag or
    # directionality claim, and this is the object USER RULING 1 locked for every coupling number.
    # mode="full" truncated to T is the causal convolution.
    _T = (A_e + A_md).shape[0]
    Ia = _fftconvolve(A_e + A_md, _biexp(0.5, 3.0).reshape(-1, 1), mode="full", axes=0)[:_T]
    Ia = _np.roll(Ia, dA, axis=0)
    Ia[:dA] = 0
    Ig = _fftconvolve(G, _biexp(0.5, 6.0).reshape(-1, 1), mode="full", axes=0)[:_T]
    return _np.abs(Ia) + 1.65 * _np.abs(Ig)


def intracortical_only_field(z, tau_ms=35.0, pop="spike_e", filtered=True, unit_idx=None,
                             inhib_weight=0.0, inhib_pops=("spike_pv", "spike_som", "spike_vip")):
    """MD-FREE cortical field: the E population spike sum, low-passed at the excitatory synaptic tau.

    WHY THIS EXISTS (2026-09-09, matrix 34.35c/34.36). `lfp_e` in every dump is `i_syn[:, E].mean()`
    (norse_lif_rnn.py:2494), the NET SYNAPTIC CURRENT onto E cells. MD-derived current is a COMPONENT
    of that signal, by two routes read from source: the multiplicative arm scales each E cell's
    recurrent current by an MD-derived gain (`i_rec * g_post`, :4020 region) and the additive arm adds
    an MD-derived offset to the presynaptic vector before the matmul (`effective_spikes + _add_off`).
    Either way a copy of the MD-driven waveform sits inside the signal we call the cortical field, so
    "MD spikes locked to the cortical field" contains a SHARED-SOURCE term that is not coupling.

    This proxy contains NO thalamic current by construction: it is built from CORTICAL OUTPUT
    (E spikes) rather than from cortical input current. It is not the same signal as `lfp_e` (the two
    correlate about 0.65, matrix 34.30), so a PARTIAL change is not interpretable. The two extremes
    are: if MD's spike-field locking SURVIVES here the across term is genuine coupling; if it
    COLLAPSES the across term was substantially shared-source.

    CAVEAT THAT MUST TRAVEL WITH ANY WITHIN-AREA NUMBER COMPUTED ON THIS FIELD. An E cell's own
    spikes are inside the sum (1 of 819), so the within term is biased UP here, while the across term
    loses its shared-source inflation. BOTH biases push toward RESOLVING an observed within/across
    inversion, so an inversion that survives on this field survived a test stacked against it.


    🔴 NEVER USE **ANY** FIELD IN THIS MODEL FOR A LAG OR LATENCY MEASUREMENT WITHOUT A
    DIFFERENTIAL CONTRAST. THIS IS NOT A PROPERTY OF THIS FUNCTION.
    [WIDENED 2026-09-09 by the DBS lane, checklist ISSUE E.] The first version of this warning was
    scoped to this function and that was too narrow. `lfp_e` is `i_syn` on E cells with
    `tau_syn_ex = 0.035` (norse_lif_rnn.py:513, `ex_tau_scale` unset on every canonical arm), i.e.
    EXACTLY the 35 ms default used here, because this field was built to mimic the model's own
    accumulator and it succeeds. **So the standard field manufactures the same delay, and carries
    shared-source contamination on top.** The hazard is any spike-field lag against any LFP in this
    model, including the one everyone already uses.
    Added 2026-09-09 at the loop lane's request after their 33.104 retraction, which this function caused.
    With `filtered=True` this is a ONE-POLE LOW-PASS, and a one-pole low-pass DELAYS its output by
    arctan(w*tau)/w, saturating at a quarter period. Verified numerically here:

        21.5 Hz, tau 35 ms  ->  10.08 ms delay   (quarter period 11.63 ms)
        21.5 Hz, tau  5 ms  ->   4.40 ms delay
         8.0 Hz, tau 35 ms  ->  20.97 ms delay   (quarter period 31.25 ms)

    A DELAYED FIELD MAKES ANY SPIKE TRAIN LOOK EARLIER THAN IT. The retracted lag values were +8 to
    +24 ms, the same size as the artifact, and they tracked tau rather than the circuit.

    ⚠️ AND THE THETA NUMBER IS A TRAP SPECIFIC TO THIS PROJECT: 20.97 ms at 8 Hz is almost exactly
    Parnaudeau's +20 ms MD-leads-PFC anchor. A filtered-field lag measurement at theta would REPRODUCE THE
    ANCHOR FROM THE FILTER ALONE. Treat any such agreement as an artifact until proven otherwise.

    THE FIX IS A DIFFERENTIAL, because the filter delay is common to every spike train measured against
    the same field and cancels in a difference: build the field from a random half of E cells with
    `unit_idx`, then compare the lag of the cross-region train against the lag of the DISJOINT other half
    of E units. Measured that way, cortical units showed the SAME OR A LARGER apparent lead than MD units.

    STANDING RULE the loop lane proposed and this lane adopts: no field proxy has an ABSOLUTE value
    recorded until it has been scored by a differential contrast against a disjoint within-region spike
    train.

    WHAT IS UNAFFECTED: the shared-source argument this function was built for, and every PPC result that
    rests on it. PPC magnitude is invariant to a delay common to all spikes; only PHASE-RESPONSE
    quantities (lag, latency, directionality) are corrupted. `filtered=False` has no filter delay, but the
    retracted table shows the unfiltered lags were unstable for other reasons, so the differential is
    required either way.

    Use it by adding the result to a dict-like copy of the dump under a new key and passing that key
    as `lfp_key`; the measures below take the field by name and need no other change.

    Returns float32 [T, B], matching `lfp_e`'s shape.
    """
    import numpy as _np
    _s = z[pop]                                                   # [T, B, N] uint8
    if unit_idx is not None:
        # Build the field from a SUBSET of cells. Used for the disjoint-half control: measure
        # units from half B against a field built only from half A, which removes the
        # self-contribution bias exactly rather than bounding it.
        _s = _s[:, :, _np.asarray(unit_idx)]
    # Reduce IN the accumulator dtype. `asarray(..., float32).mean(2)` would materialise a
    # 4x copy of a ~1 GB spike array before reducing it.
    x = _s.sum(axis=2, dtype=_np.float32) / float(_s.shape[2])   # [T, B] population spike rate
    if inhib_weight:
        # 🔴 AN E-ONLY FIELD IS BLIND TO INHIBITION, AND THAT MATTERS FOR ANY FAULT THAT MOVES E/I
        # BALANCE (loop lane 33.106, 2026-09-09). Restoring inhibition recovered ~69% of the gap between
        # this field and a current-based control under `md_excitability`. A real electrode records
        # inhibitory synaptic current too, with the opposite sign at the soma, so it is subtracted.
        # ⚠️ `inhib_weight` IS AN UNKNOWN, NOT A CONSTANT. A spike sum is not a current and the true
        # relative weight of inhibitory contributions to a field is not 1. Do not pick a value and quote
        # a number: SWEEP it and report how far the conclusion survives (matrix 34.45).
        for _p in inhib_pops:
            if _p in getattr(z, "files", z):
                _i = z[_p]
                if unit_idx is None:
                    x = x - float(inhib_weight) * (_i.sum(axis=2, dtype=_np.float32) / float(_i.shape[2]))
    if not filtered:
        return x
    fs = float(_np.asarray(z["fs_substep_hz"]).flat[0])
    dt_s = 1.0 / fs
    alpha = dt_s / (float(tau_ms) / 1000.0)                       # model form: alpha = dt / tau_syn
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"tau_ms={tau_ms} gives alpha={alpha:.4f}; need 0 < dt/tau < 1")
    from scipy.signal import lfilter
    # Matches the model's own accumulator: i_syn[t] = (1 - alpha) * i_syn[t-1] + drive[t]
    return lfilter([1.0], [1.0, -(1.0 - alpha)], x, axis=0).astype(_np.float32)

PARNAUDEAU_ANCHOR = {"beta_frac_units_locked_healthy": 0.425, "beta_frac_units_locked_mdinhib": 0.061,
                     "md_leads_pfc_beta_ms": 20.0, "md_leads_pfc_beta_ms_sem": 1.4}


def _bandpass_phase(x, fs, lo, hi):
    """Analytic phase of x in [lo, hi]. x is 1-D."""
    from scipy.signal import butter, filtfilt, hilbert
    import numpy as _np
    ny = fs / 2.0
    bb, aa = butter(3, [lo / ny, min(hi / ny, 0.99)], btype="band")
    return _np.angle(hilbert(filtfilt(bb, aa, x - x.mean())))


def md_spike_to_pfc_field_mrl(z, band="beta", window="choice", spike_key="spike_md1",
                              lfp_key="lfp_e", n_units=60, n_trials=60, rng_seed=0,
                              min_spikes=25, n_perm=200, units=None, trials=None,
                              shuffle_null=False, weight_by_value=False, spike_cap=None):
    """Parnaudeau's measure: MD single-unit spike to PFC LFP phase locking, PER UNIT.

    Returns dict with the per-unit mean resultant lengths, the population median, and the
    FRACTION OF UNITS SIGNIFICANTLY LOCKED by a per-unit phase-shuffle test. That fraction is the
    quantity Parnaudeau reports (42.5% healthy / 6.1% under MD inhibition), NOT the raw MRL.

    🔴 `shuffle_null=True` IS THE ONLY VALID BASELINE FOR THIS MEASURE ON EPOCHED DATA, AND IT IS
    OPT-IN ONLY SO THAT NO RECORDED NUMBER MOVES WITHOUT ITS AUTHOR RE-RUNNING IT.
    Added 2026-09-10 after two lanes independently found that the raw value in a task window is largely
    TASK-LOCKED CO-MODULATION rather than coupling: pairing spikes from trial i with the field from
    trial j reproduces essentially the whole number (real 0.844 / 0.699 / 0.744 against shuffled
    0.856 / 0.704 / 0.787 on three seeds). **A p-value against ZERO does not test this and neither does
    the 25-spike rule, an across-unit interval, or a per-unit permutation null: all of them pass the
    artifact through untouched.**
    When True the measure is also computed with the FIELD's trial axis permuted, and the return carries
    `ppc_median_shuffled` and `ppc_excess`. **Quote the EXCESS, and report the shuffle VALUE beside it,
    because the shuffle magnitude is the diagnostic for how much task structure the window carries.**

    ⚠️ TWO KNOWN LIMITATIONS OF THIS FUNCTION THAT THE SHUFFLE DOES NOT FIX, both open as of
    2026-09-10 and both under active dispute between lanes, so neither is changed here:
      1. BAND-PASS ORDERING. Line ~326 slices the window and band-passes a 100-sample segment. Filtering
         the full trial first gives very different numbers (within-region terms move up to 3000x, across
         only ~10%). One lane proposed the reorder, then withdrew it on measuring that neither ordering
         beats its own trial shuffle. **Do not change it without both lanes agreeing.**
      2. WINDOW LENGTH. The choice window is 100 samples = 0.80 THETA cycles at the band's low edge.
         Phase cannot be estimated on less than one cycle by any ordering or any null. The `b - a < 40`
         fallback exists but 100 clears it, so theta in the choice window is currently a phase measure
         computed on under one cycle.

    `window` selects the epoch: 'choice' = response, 'sample' = cue, 'delay', or 'all'.
    A unit with fewer than `min_spikes` spikes in the window is EXCLUDED and counted, exactly as an
    experimental unit-inclusion criterion would be; the count is returned so it can be reported.
    """
    import numpy as _np
    rng = _np.random.default_rng(rng_seed)
    lo, hi = PARNAUDEAU_BANDS[band]
    fs = float(_np.asarray(z["fs_substep_hz"]).flat[0])
    spk = z[spike_key]; lfp = z[lfp_key]
    T, B = lfp.shape[0], lfp.shape[1]
    N = spk.shape[2]

    def _ep(k, default):
        try: return int(_np.asarray(z[k]).flat[0])
        except Exception: return default
    sub = max(1, T // _ep("epoch_response_off", 82))
    W = {"sample": (_ep("epoch_cue_stimulus_on", 2), _ep("epoch_cue_stimulus_off", 42)),
         "delay":  (_ep("epoch_cue_stimulus_off", 42), _ep("epoch_stimulus_on", 72)),
         "choice": (_ep("epoch_stimulus_on", 72), _ep("epoch_response_off", 82)),
         "all":    (0, _ep("epoch_response_off", 82))}[window]
    a, b = W[0] * sub, W[1] * sub
    if b - a < 40:                      # too short to resolve a beta cycle reliably
        a, b = 0, T

    # [2026-09-08] n_units=40/n_trials=40 excluded half the MD1 units (<25 spikes) and the
    # median over ~20 units wandered 0.06-0.12 across draws (matrix 33.34). Callers that want a
    # stable read pass n_units=N (all units) and n_trials>=300; `units`/`trials` pin a set so the
    # sample and choice windows are measured on the same cells.
    units = _np.asarray(units) if units is not None else rng.choice(N, min(N, n_units), replace=False)
    trials = _np.asarray(trials) if trials is not None else rng.choice(B, min(B, n_trials), replace=False)
    phase_cache = {}
    for t in trials:
        seg = _np.asarray(lfp[a:b, t], dtype=float)
        if seg.std() < 1e-9: continue
        phase_cache[t] = _bandpass_phase(seg, fs, lo, hi)

    mrls, sig, excluded = [], 0, 0
    used_units, sig_flags, n_spk, ppcs = [], [], [], []
    # [2026-09-14] `weight_by_value` exists ONLY for continuous-valued inputs (a rate twin).
    # THE DEFECT IT FIXES, located by reading after every unit of a --rate_twin dump was excluded:
    # the spike path below does `ph.extend([phv[i]] * int(s[i]))`. That is correct and exact for a
    # BINARY train (int(1) == 1) and for multi-spike bins (repeat the phase), but a rate twin's
    # activation lies in [0, 0.5], so `int(s[i])` is 0 for EVERY sample, `ph` stays empty, and all
    # 128 units fall below min_spikes. The measure returned NaN with no error.
    # 🔴 THIS IS A DIFFERENT ESTIMATOR, NOT A PARAMETER TWEAK. The spike-field MRL is a circular
    # average over SPIKE phases and is UNDEFINED when there are no spikes. What this computes is the
    # RATE-WEIGHTED resultant, sum(s*exp(i*phase)) / sum(s), the natural continuous generalisation.
    # ABSOLUTE VALUES ARE NOT COMPARABLE with the spiking measure. Only the WITHIN-MODEL change
    # between two arms is, because the estimator is then identical and only the arm differs.
    # Default stays False so no recorded number moves.
    for u in units:
        if weight_by_value:
            acc, wsum, nobs = 0.0 + 0.0j, 0.0, 0
            for t, phv in phase_cache.items():
                s = _np.asarray(spk[a:b, t, u], dtype=float)
                m = s > 0
                if not m.any():
                    continue
                acc += _np.sum(s[m] * _np.exp(1j * phv[m])); wsum += float(s[m].sum()); nobs += int(m.sum())
            # min_spikes is a COUNT threshold; for continuous input the comparable quantity is the
            # summed weight, so it is applied to wsum and the raw sample count is reported as n_spk.
            if wsum < min_spikes:
                excluded += 1; continue
            obs = float(_np.abs(acc / wsum))
            ph = _np.empty(0)
            n_eff = nobs
        else:
            ph = []
            for t, phv in phase_cache.items():
                s = _np.asarray(spk[a:b, t, u], dtype=float)
                idx = _np.nonzero(s > 0)[0]
                for i in idx:
                    ph.extend([phv[i]] * int(s[i]))
            if len(ph) < min_spikes:
                excluded += 1; continue
            ph = _np.asarray(ph)
            # [2026-09-15] COUNT MATCHING. MRL is biased UP at small n (E[MRL] ~ sqrt(pi)/(2 sqrt(n))), so a
            # fault that LOWERS the firing rate raises the raw MRL even with no change in coupling. Every
            # healthy-vs-fault comparison of this measure is therefore confounded unless the arms are matched
            # on spike count. `spike_cap` subsamples each unit's spikes to a fixed budget before the average:
            # pass an int for a common budget, or a dict {unit_index: budget} to match unit-by-unit against
            # the other arm's counts (which is what `count_matched_windows` does). PPC is unbiased in n and is
            # the other half of the defence; both are reported. Default None leaves every recorded number put.
            _cap = spike_cap.get(int(u)) if isinstance(spike_cap, dict) else spike_cap
            if _cap is not None and len(ph) > int(_cap):
                if int(_cap) < min_spikes:
                    excluded += 1; continue
                ph = rng.choice(ph, int(_cap), replace=False)
            obs = float(_np.abs(_np.mean(_np.exp(1j * ph))))
            n_eff = len(ph)
        # [2026-09-09] PPC alongside MRL. MRL is BIASED UPWARD at small n (E[MRL] ~ sqrt(pi)/(2 sqrt(n))
        # for uniform phases), so populations with different spike counts CANNOT be compared with it:
        # measured on the canonical, PV fires 1662 spikes (chance MRL 0.022) against PFC-E's 81 (chance
        # 0.099), so PV's smaller raw MRL is actually 2.6x chance where E's larger one is 1.1x. PPC
        # (Vinck 2010) is unbiased in n and is what Parnaudeau used for their own spike-count control.
        # Exact and free here: PPC = (R^2 - n) / (n(n-1)) with R = MRL*n.
        # [2026-09-14] `n_eff` not `len(ph)`. In the weight_by_value path `ph` is deliberately empty
        # (phases are weighted, not repeated), so len(ph) would be 0 and both the PPC and the null
        # would silently become NaN -- the same class of failure as the int() truncation above.
        # n_eff is the spike count in the binary path and the contributing-sample count in the
        # weighted path. NOTE the PPC's unbiasedness argument is derived for SPIKE COUNTS; on the
        # weighted path it is an approximation and should not be compared across the two paths.
        _n = n_eff; _R = obs * _n
        ppcs.append(float((_R * _R - _n) / (_n * (_n - 1))) if _n > 1 else float("nan"))
        mrls.append(obs); used_units.append(int(u)); n_spk.append(int(n_eff))
        # per-unit null: same spike count, phases drawn uniformly. Tests locking, not rate.
        null = _np.abs(_np.mean(_np.exp(1j * rng.uniform(-_np.pi, _np.pi, (n_perm, max(1, n_eff)))), axis=1))
        _is_sig = float((null >= obs).mean()) < 0.05
        sig_flags.append(bool(_is_sig))
        if _is_sig:
            sig += 1
    n_used = len(mrls)
    _shuf = None
    if shuffle_null:
        # Permute the FIELD's trial axis: spikes from trial t now see the field from trial perm[t].
        # Destroys trial-by-trial coupling, preserves every bit of average task structure.
        _lfp_s = _np.asarray(lfp)[:, rng.permutation(lfp.shape[1])]
        _zs = dict(z) if isinstance(z, dict) else {k: z[k] for k in ("fs_substep_hz",)}
        class _V:                      # minimal view so the recursive call sees the permuted field
            def __init__(self, base, key, arr): self._b, self._k, self._a = base, key, arr
            def __getitem__(self, k): return self._a if k == self._k else self._b[k]
        _shuf = md_spike_to_pfc_field_mrl(
            _V(z, lfp_key, _lfp_s), band=band, window=window, spike_key=spike_key, lfp_key=lfp_key,
            n_units=n_units, n_trials=n_trials, rng_seed=rng_seed + 1, min_spikes=min_spikes,
            n_perm=1, units=units, trials=trials, shuffle_null=False)
    return {"band": band, "band_hz": (lo, hi), "window": window,
            "ppc_median_shuffled": (_shuf["ppc_median"] if _shuf else None),
            "ppc_excess": ((float(_np.nanmedian(ppcs)) - _shuf["ppc_median"])
                           if (_shuf and ppcs and _shuf["ppc_median"] is not None) else None),
            "n_units_used": n_used, "n_units_excluded": excluded,
            "mrl_median": float(_np.median(mrls)) if n_used else None,
            "mrl_mean": float(_np.mean(mrls)) if n_used else None,
            "frac_units_significantly_locked": float(sig / n_used) if n_used else None,
            "n_trials_used": len(phase_cache),
            "ppc_median": (float(_np.nanmedian(ppcs)) if ppcs else None),
            "mrl_per_unit": mrls, "ppc_per_unit": ppcs, "units_used": used_units,
            "sig_per_unit": sig_flags, "n_spikes_per_unit": n_spk}


def md_locking_sliding(z, band="beta", win_ms=200.0, step_ms=50.0, spike_key="spike_md1",
                       lfp_key="lfp_e", n_trials=200, rng_seed=0, min_spikes=8, n_shuffle=20,
                       blank_hz=0.0, blank_ms=1.0, thin_p=1.0):
    """DEVICE READ for required item 2: MD-spike to PFC-field locking in a SLIDING WINDOW.

    WHY THIS EXISTS AND WHY IT IS NOT `md_spike_to_pfc_field_mrl`. Every locking measure in this file
    takes `window=` an EPOCH ('choice', 'sample', 'delay'). The user's standing constraint is that a
    device CANNOT KNOW THE TASK EPOCH, so those are VALIDATION measures and none of them can be the
    read. This one slides a fixed window across the whole trial with no epoch input at all, which is
    what an implanted device could actually compute.

    It satisfies the four hard constraints in the notes:
      - epoch-agnostic: the window schedule is `win_ms`/`step_ms`, never an epoch boundary;
      - single-trial: locking is computed per trial per window, and the per-trial series is returned;
      - MD read as MULTI-UNIT SPIKES, never as a field (`spike_key` pools MD units);
      - coupling, not power.

    🔴 IT RETURNS THE TRIAL-SHUFFLE EXCESS, NOT THE RAW MRL, AND THAT IS NOT OPTIONAL HERE.
    `md_spike_to_pfc_field_mrl`'s own docstring records why: on epoched data the raw value is largely
    TASK-LOCKED CO-MODULATION, and pairing spikes from trial i with the field from trial j reproduces
    essentially the whole number. A sliding window does not fix that, it spreads it across time, so the
    null is computed in EVERY window and the excess is what is returned. `raw` is returned beside it so
    the shuffle magnitude stays visible, because that magnitude is the diagnostic for how much task
    structure a window carries.

    BLANKING (`blank_hz` > 0). The read is taken WHILE STIMULATING, so a candidate measure must survive
    having the stimulus-contaminated samples removed. This simulates the SAMPLE-LOSS half of that: a
    `blank_ms` window is deleted at every stimulus pulse at `blank_hz`, the field is linearly interpolated
    across each gap exactly as a real blanking pipeline does, and MD spikes landing inside a blank are
    discarded because the device would never see them.
    WHAT THIS DOES AND DOES NOT TEST, stated so the result is not over-claimed: it tests whether the
    measure survives losing those samples and having phase interpolated through the gaps, which is what
    breaks phase estimation. It does NOT test ARTEFACT CONTAMINATION, because a healthy dump contains no
    stimulus artefact to leak. A clean result here is necessary, not sufficient, and the artefact half
    still needs a stimulated dump.

    Returns dict:
      t_ms          window centres, ms from trial start
      excess        (n_windows,) mean over trials of (raw - shuffled)
      excess_trials (n_windows, n_trials) the single-trial series, which is the device-legal quantity
      raw, shuffled the two components, same shape as `excess`
      n_units_used, n_trials_used, win_cycles  provenance for the window-length caveat below

    WINDOW LENGTH CAVEAT, carried from the same docstring: phase cannot be estimated on less than one
    cycle. `win_cycles` reports win_ms against the band's LOW edge; if it is under ~1.0 the number is
    not a phase measure and the caller is told so rather than left to discover it.
    """
    import numpy as _np
    rng = _np.random.default_rng(rng_seed)
    lo, hi = PARNAUDEAU_BANDS[band]
    fs = float(_np.asarray(z["fs_substep_hz"]).flat[0])
    sp = _np.asarray(z[spike_key])                      # (T, trials, units)
    lf = _np.asarray(z[lfp_key])                        # (T, trials)
    T = sp.shape[0]
    ntr = min(n_trials, sp.shape[1])
    tr = rng.choice(sp.shape[1], size=ntr, replace=False)
    sp = sp[:, tr, :]; lf = lf[:, tr]
    w = max(8, int(round(win_ms * fs / 1000.0)))
    st = max(1, int(round(step_ms * fs / 1000.0)))
    win_cycles = (win_ms / 1000.0) * lo
    # Phase is computed on the FULL trial then sliced, not band-passed per window: a 3rd-order filter
    # on a short segment has edge transients comparable to the signal.
    # RATE CONTROL (thin_p < 1), added 2026-09-16 from the figures lane. A fault that LOWERS the MD
    # firing rate changes the spike count every locking estimate is computed from, so a dose-response in
    # the excess can be a rate artefact rather than a coupling change. Thinning keeps each spike with
    # probability thin_p, reproducing the FAULT'S SPIKE COUNT on the HEALTHY dump while leaving its
    # coupling untouched. If the thinned healthy read matches the fault read the dose-response is rate;
    # if it stays at the healthy value it is coupling. Bernoulli thinning, not a rate rescale, because
    # the estimator sees individual spikes. MEASURED on md_excitability_uniform: healthy thinned to the
    # fault rate stays flat at 0.0152-0.0156 across a 2.3x spike-count range while the fault itself
    # rises 0.01681 -> 0.06064, so that dose-response is coupling.
    if thin_p is not None and thin_p < 1.0:
        sp = (rng.random(sp.shape) < (sp * float(thin_p))).astype(sp.dtype)
    blank = None
    if blank_hz and blank_hz > 0:
        period = max(1, int(round(fs / float(blank_hz))))
        nb = max(1, int(round(blank_ms * fs / 1000.0)))
        blank = _np.zeros(T, dtype=bool)
        for a0 in range(0, T, period):
            blank[a0:min(T, a0 + nb)] = True
        good = _np.nonzero(~blank)[0]
        lfb = lf.copy()
        for j in range(ntr):                       # linear interpolation across each blanked gap
            lfb[:, j] = _np.interp(_np.arange(T), good, lf[good, j])
        lf = lfb
        sp = sp.copy(); sp[blank, :, :] = 0        # a spike inside a blank is never seen by the device
    ph = _np.stack([_bandpass_phase(lf[:, j], fs, lo, hi) for j in range(ntr)], axis=1)
    starts = list(range(0, max(1, T - w + 1), st))
    raw = _np.full((len(starts), ntr), _np.nan)
    shf = _np.full((len(starts), ntr), _np.nan)
    # [2026-09-29 Fig 2 lane, reuse audit] COUNT-ROBUST companion: weighted pairwise phase consistency, the PPC formula of
    # md_spike_to_pfc_field_mrl (:601) generalised to weighted bins, (|sum w e^{i phi}|^2 - sum w^2) / (N^2 - sum w^2).
    # Unlike the weighted MRL, its expectation does not grow with spike count, which matters when arms differ in MD
    # rate (Fig 2 route arms: up to ~2x). New keys only; every existing key is unchanged.
    praw = _np.full((len(starts), ntr), _np.nan)
    pshf = _np.full((len(starts), ntr), _np.nan)

    def _ppc(w, ph_):
        n_, s2_ = w.sum(), (w * w).sum()
        return float((_np.abs((w * _np.exp(1j * ph_)).sum()) ** 2 - s2_) / (n_ * n_ - s2_)) if n_ * n_ > s2_ else _np.nan
    for wi, a in enumerate(starts):
        b = a + w
        sl = sp[a:b]                                    # (w, trials, units)
        cnt = sl.sum(axis=(0, 2))                       # MULTI-UNIT: pool units, per trial
        for j in range(ntr):
            if cnt[j] < min_spikes:
                continue
            idx = _np.nonzero(sl[:, j, :].sum(axis=1))[0]
            wts = sl[:, j, :].sum(axis=1)[idx]
            pj = ph[a:b, j][idx]
            v = _np.abs((wts * _np.exp(1j * pj)).sum()) / wts.sum()
            raw[wi, j] = v
            praw[wi, j] = _ppc(wts, pj)
            acc, pacc = [], []
            for _k in range(n_shuffle):                 # field from a DIFFERENT trial, same window
                jj = int(rng.integers(0, ntr))
                if jj == j:
                    continue
                pk = ph[a:b, jj][idx]
                acc.append(_np.abs((wts * _np.exp(1j * pk)).sum()) / wts.sum())
                pacc.append(_ppc(wts, pk))
            if acc:
                shf[wi, j] = _np.mean(acc)
                pshf[wi, j] = _np.nanmean(pacc)
    exc = raw - shf
    out = {"t_ms": _np.array([(a + w / 2.0) * 1000.0 / fs for a in starts]),
           "excess": _np.nanmean(exc, axis=1), "excess_trials": exc,
           "raw": _np.nanmean(raw, axis=1), "shuffled": _np.nanmean(shf, axis=1),
           "ppc_raw": _np.nanmean(praw, axis=1), "ppc_shuffled": _np.nanmean(pshf, axis=1),
           "ppc_excess": _np.nanmean(praw - pshf, axis=1), "ppc_excess_trials": praw - pshf,
           "n_units_used": int(sp.shape[2]), "n_trials_used": int(ntr),
           "win_cycles": float(win_cycles), "band": band, "win_ms": float(win_ms),
           "blank_hz": float(blank_hz), "blank_frac": (float(blank.mean()) if blank is not None else 0.0)}
    if win_cycles < 1.0:
        out["WARNING"] = ("win_ms %.0f is %.2f cycles at the %s low edge (%.1f Hz); phase cannot be "
                          "estimated on under one cycle, so this is not a phase measure."
                          % (win_ms, win_cycles, band, lo))
    return out


def md_locking_increase_at_choice(z, band="beta", spike_key="spike_md1", lfp_key="lfp_e",
                                  n_trials=300, rng_seed=0, min_spikes=25, n_perm=200):
    """Parnaudeau's ACTUAL headline quantity: the FRACTION OF MD UNITS whose beta locking
    INCREASES from the sample (cue) window to the choice window. Mouse: 17/40 = 42.5% saline,
    2/33 = 6.1% under MD inhibition (OR 0.09, p<0.001); MRL 0.120 -> 0.130 (paired t p<0.01).
    `frac_units_significantly_locked` above is a DIFFERENT quantity (its mouse anchor is the
    61/69 = 88% beta-locked fraction in TRAINED animals), added 2026-09-08 after the two were
    conflated in the collector.

    Per unit: d = MRL_choice - MRL_sample, tested against a label-shuffle null that pools the
    unit's sample and choice phases and re-splits them at the observed counts (n_perm draws).
    One-sided p<0.05 -> increase; mirror -> decrease; else unchanged. Same units and the same
    trials in both windows. Uses ALL units and up to n_trials trials (see 33.34 on sampling).
    """
    import numpy as _np
    rng = _np.random.default_rng(rng_seed)
    lo, hi = PARNAUDEAU_BANDS[band]
    fs = float(_np.asarray(z["fs_substep_hz"]).flat[0])
    spk = z[spike_key]; lfp = z[lfp_key]
    T, B = lfp.shape[0], lfp.shape[1]
    N = spk.shape[2]

    def _ep(k, default):
        try: return int(_np.asarray(z[k]).flat[0])
        except Exception: return default
    sub = max(1, T // _ep("epoch_response_off", 82))
    wins = {"sample": (_ep("epoch_cue_stimulus_on", 2) * sub, _ep("epoch_cue_stimulus_off", 42) * sub),
            "choice": (_ep("epoch_stimulus_on", 72) * sub, _ep("epoch_response_off", 82) * sub)}
    trials = rng.choice(B, min(B, n_trials), replace=False)
    phases = {w: {} for w in wins}
    for t in trials:
        for w, (a, b) in wins.items():
            seg = _np.asarray(lfp[a:b, t], dtype=float)
            if seg.std() < 1e-9:
                continue
            phases[w][t] = _bandpass_phase(seg, fs, lo, hi)

    def _r(x):
        return float(_np.abs(_np.mean(_np.exp(1j * x))))

    inc = dec = same = excluded = 0
    d_all, m_s, m_c = [], [], []
    for u in range(N):
        ph = {}
        for w, (a, b) in wins.items():
            lst = []
            for t, phv in phases[w].items():
                s_ = _np.asarray(spk[a:b, t, u], dtype=float)
                idx = _np.nonzero(s_ > 0)[0]
                for i in idx:
                    lst.extend([phv[i]] * int(s_[i]))
            ph[w] = _np.asarray(lst)
        if len(ph["sample"]) < min_spikes or len(ph["choice"]) < min_spikes:
            excluded += 1
            continue
        rs, rc = _r(ph["sample"]), _r(ph["choice"])
        d_obs = rc - rs
        pool = _np.concatenate([ph["sample"], ph["choice"]]); ns = len(ph["sample"])
        null = _np.empty(n_perm)
        for k in range(n_perm):
            rng.shuffle(pool)
            null[k] = _r(pool[ns:]) - _r(pool[:ns])
        p_inc = float((null >= d_obs).mean()); p_dec = float((null <= d_obs).mean())
        if p_inc < 0.05:
            inc += 1
        elif p_dec < 0.05:
            dec += 1
        else:
            same += 1
        d_all.append(d_obs); m_s.append(rs); m_c.append(rc)
    n = inc + dec + same
    return {"band": band, "band_hz": (lo, hi), "windows": wins,
            "n_units_used": n, "n_units_excluded": excluded, "n_trials_used": int(len(trials)),
            "frac_increase": (inc / n) if n else None, "frac_decrease": (dec / n) if n else None,
            "frac_unchanged": (same / n) if n else None,
            "mrl_sample_median": float(_np.median(m_s)) if n else None,
            "mrl_choice_median": float(_np.median(m_c)) if n else None,
            "delta_median": float(_np.median(d_all)) if n else None,
            "mouse": {"saline_increase": 17 / 40, "cno_increase": 2 / 33,
                      "mrl_sample": 0.120, "mrl_choice": 0.130}}


def _dominant_freq(lfp, a, b, trials, fs, lo, hi):
    """Peak IN-BAND frequency of the field, measured from the data rather than assumed to be the
    band centre. Aliasing in a narrowband cross-correlation is set by the ACTUAL rhythm, so this
    must be measured. Returns None when no in-band power is resolvable."""
    import numpy as _np
    from scipy.signal import welch as _welch
    try:
        tt = list(trials)[:64] if len(trials) else [0]
        seg = _np.asarray(lfp[a:b][:, tt], dtype=float)
        if seg.ndim == 1:
            seg = seg[:, None]
        nper = min(seg.shape[0], 512)
        f, P = _welch(seg - seg.mean(0, keepdims=True), fs=fs, nperseg=nper,
                      nfft=max(nper, 4096), axis=0)
        P = P.mean(1) if P.ndim > 1 else P
        m = (f >= lo) & (f <= hi)
        if not m.any():
            return None
        return float(f[m][int(_np.argmax(P[m]))])
    except Exception:
        return None


def md_spike_field_lag_xcorr_ms(z, band="beta", window="choice", spike_key="spike_md1",
                                lfp_key="lfp_e", n_trials=300, rng_seed=0, max_lag_ms=60,
                                min_spikes=25, units=None, trials=None):
    """SPIKE-FIELD LAG, by cross-correlation. THE REPLACEMENT for md_spike_field_lag_ms.

    WHY THE OLD ONE WAS RETIRED (2026-09-15, closed-form proof, matrix 34.34). The shift-the-spikes
    estimator maximised MRL over a grid of time shifts. For a field of stable frequency f0, shifting
    every spike by s rotates EVERY phase by the same 2*pi*f0*s, so

        MRL(s) = |exp(i*2*pi*f0*s)| * |mean exp(i*phi)| = MRL(0)    EXACTLY

    The statistic it maximised is mathematically invariant to the quantity it measured. MEASURED flat
    to 0.022% over a +-24 ms grid at 95,000 pooled spikes; at a planted lag of ZERO it read
    -12.88 +- 7.10 ms across 8 seeds; sensitivity to a real 12 ms lag was slope 0.145 where 1.0 is
    required. More data made it worse. 33-62% of units pinned to the grid rails, which is the same
    artefact as the recorded +84 / -84 / +34 ms medians.

    WHAT THIS DOES INSTEAD. Bin each unit's spikes into a rate signal on the same timebase as the
    field, band-pass BOTH, and take the lag at the peak of their cross-correlation. This is the
    identical machinery as md_pfc_lag_ms, which the same audit proved EXACT at every planted lag
    from 0 to +-60 ms and robust to independent per-channel noise down to an amplitude ratio of 1/4.
    Cross-correlation is identifiable because shifting one signal moves the peak; MRL is not.

    CONVENTION, matching md_pfc_lag_ms: a POSITIVE lag means the SPIKES LEAD the field.

    BOUNDARY, inherited and mandatory to report: the estimate is unique only for
    |lag| < 1/(2*f_osc), which is 25 ms at 20 Hz and about 62 ms at 8 Hz. Beyond that it returns the
    period-wrapped value unless the shared component carries >= 12 Hz of in-band bandwidth. A reading
    at or near max_lag_ms is a rail, not a measurement, and `frac_at_rail` is returned so a caller
    can see it without inspecting the distribution.
    """
    import numpy as _np
    from scipy.signal import butter as _butter, filtfilt as _filtfilt
    rng = _np.random.default_rng(rng_seed)
    lo, hi = PARNAUDEAU_BANDS[band]
    fs = float(_np.asarray(z["fs_substep_hz"]).flat[0])
    spk, lfp = z[spike_key], z[lfp_key]
    T, B = lfp.shape[0], lfp.shape[1]
    N = spk.shape[2]

    def _ep(k, d):
        return _epoch_frame(z, k, d, ctx=__name__)
    sub = max(1, T // _ep("epoch_response_off", 82))
    W = {"sample": (_ep("epoch_cue_stimulus_on", 2), _ep("epoch_cue_stimulus_off", 42)),
         "delay": (_ep("epoch_cue_stimulus_off", 42), _ep("epoch_stimulus_on", 72)),
         "choice": (_ep("epoch_stimulus_on", 72), _ep("epoch_response_off", 82)),
         "all": (0, _ep("epoch_response_off", 82))}[window]
    a, b = W[0] * sub, W[1] * sub
    if b - a < 40:
        a, b = 0, T

    trials = _np.asarray(trials) if trials is not None else rng.choice(B, min(B, n_trials), replace=False)
    units = _np.asarray(units) if units is not None else _np.arange(N)
    bn, an = _butter(3, [lo / (fs / 2), hi / (fs / 2)], btype="band")
    # [FIX 2026-09-16, after an adversarial attack broke the first version in three regimes.]
    # (1) CYCLE ALIASING. The cross-correlation of two NARROWBAND signals is itself periodic at
    #     1/f0 with a slowly decaying envelope, so the +1-cycle alias sits at 0.996 of the true
    #     peak and the per-unit argmax becomes a coin flip. MEASURED at the old default
    #     max_lag_ms=60: 30 of 90 seed-conditions wrong by more than 5 ms INCLUDING SIGN FLIPS,
    #     with frac_at_rail reading 0.00-0.23 so the existing warning never fired. Capping the
    #     search to half the dominant period drove the alias fraction to 0.00 at every frequency.
    # (2) SILENT PERIOD WRAP. Beyond |lag| > 1/(2*f0) the estimate wraps with no flag: a planted
    #     80 ms read +20.0 ms, numerically identical to the Parnaudeau +20 anchor. Now flagged.
    # The dominant frequency is measured FROM THE DATA, not assumed to be the band centre, because
    # aliasing is set by the actual rhythm.
    _pf = _dominant_freq(lfp, a, b, trials, fs, lo, hi)
    _cap = 1000.0 / (2.0 * _pf) if (_pf and _pf > 0) else max_lag_ms
    _capped = bool(_cap < max_lag_ms)
    max_lag_ms = min(max_lag_ms, _cap)
    mx = max(1, int(round(max_lag_ms * fs / 1000.0)))
    ms_per_step = 1000.0 / fs

    lags, n_used, n_rail = [], 0, 0
    peak_ratios = []
    # [FIX 2026-09-16] The first version of the identifiability check compared the reported peak
    # against the strongest competitor INSIDE the cap, and read "not identifiable" on synthetic data
    # where the planted +12 ms is recovered EXACTLY. That metric was wrong: inside half a period the
    # only competitor is the ANTIPHASE TROUGH, which is present in ANY narrowband cross-correlation
    # by construction and is not a competitor for argmax(cc) at all. The question that actually
    # matters is whether the CYCLE is determined, and that can only be asked by looking OUTSIDE the
    # cap. Accumulate over a wide range, report the lag from inside the cap as before, and score
    # identifiability as in-cap peak versus the best competing peak a cycle or more away.
    _mw = max(mx, int(round(150.0 * fs / 1000.0)))
    for u in units:
        acc = _np.zeros(2 * _mw + 1)
        tot = 0
        for t in trials:
            s = _np.asarray(spk[a:b, t, u], dtype=float)
            if s.sum() < 1:
                continue
            x = _np.asarray(lfp[a:b, t], dtype=float)
            if x.std() < 1e-12:
                continue
            xf = _filtfilt(bn, an, x - x.mean())
            sf = _filtfilt(bn, an, s - s.mean())
            if sf.std() < 1e-12 or xf.std() < 1e-12:
                continue
            xf = (xf - xf.mean()) / (xf.std() + 1e-12)
            sf = (sf - sf.mean()) / (sf.std() + 1e-12)
            c = _np.correlate(xf, sf, mode="full") / len(xf)
            mid = len(c) // 2
            _w = min(_mw, mid)
            if _w < _mw:
                acc[_mw - _w: _mw + _w + 1] += c[mid - _w: mid + _w + 1]
            else:
                acc += c[mid - _mw: mid + _mw + 1]
            tot += int(s.sum())
        if tot < min_spikes:
            continue
        # the REPORTED lag still comes from inside the cap, unchanged
        _inlo, _inhi = _mw - mx, _mw + mx
        k = _inlo + int(_np.argmax(acc[_inlo:_inhi + 1]))
        lag = (k - _mw) * ms_per_step
        # [ADDED 2026-09-16] IDENTIFIABILITY. MEASURED on three real dumps (lock CANON2 s456 E50 and
        # the C7/C8 screen cells): the delay-window beta cross-correlation of MD multi-unit against
        # lfp_e has its top two peaks within 8-18% of each other, about ONE BETA CYCLE apart, with a
        # third in antiphase. An argmax over that is a coin flip, and two lanes running two estimators
        # produced 100% vs 65.8% leading on the same model because of it. The cap (T17) makes this
        # estimator SELF-CONSISTENT, not correct: it reliably picks whichever alias falls inside the
        # cap, which reads as a confident 100% while reporting the cap rather than the circuit.
        # For a narrowband signal at f0 the lag is only determined MODULO 1/f0, so what is measurable
        # is a PHASE and converting it to a millisecond lag needs an independent choice of cycle.
        # Compare the reported peak against the strongest competitor at least `_sep_ms` away, in
        # ABSOLUTE value, because an antiphase trough half a cycle away is exactly the competitor
        # that flips a sign under an argmax|cc| rule.
        _out = _np.ones_like(acc, dtype=bool)
        _out[_inlo:_inhi + 1] = False          # everything at least one half-period away
        if _out.any() and acc[k] > 0:
            _comp = acc[_out].max()            # best COMPETING peak in another cycle, same sign
            _ratio = acc[k] / max(_comp, 1e-12) if _comp > 0 else _np.inf
        else:
            _ratio = _np.inf
        peak_ratios.append(float(_ratio))
        lags.append(float(lag))
        n_used += 1
        if abs(lag) >= max_lag_ms - ms_per_step:
            n_rail += 1

    if not lags:
        return {"error": "no unit met min_spikes", "band": band, "window": window}
    L = _np.asarray(lags, dtype=float)
    try:
        from scipy.stats import wilcoxon as _wil
        p = float(_wil(L).pvalue) if len(L) > 5 and _np.any(L != 0) else None
    except Exception:
        p = None
    _med = float(_np.median(L))
    # A reading within 25% of the cap cannot be distinguished from its period-wrapped alias, and
    # once the search is capped, ANY true lag beyond the cap is unrecoverable in principle.
    # MEASURED miss at 0.9: f0=28 gives a cap of 17.86 ms and a reading of 16.0 slipped through.
    _wrap = bool(_pf and abs(_med) > 0.75 * max_lag_ms)
    _unres = bool(_capped)
    return {"band": band, "band_hz": (lo, hi), "window": window, "per_unit_lag_ms": lags,
            "dominant_hz": _pf, "search_capped_to_half_period": _capped,
            "wrap_ambiguous": _wrap, "unresolvable_beyond_ms": float(max_lag_ms),
            "search_was_capped": _unres,
            "phase_caveat": "narrowband xcorr returns a PHASE offset in ms; it equals -lag - mu/(2*pi*f0)*1000 for preferred phase mu, so it is a conduction delay only when mu is 0, and the phase term scales as 1/f0",
            "median_lag_ms": float(_np.median(L)), "mean_lag_ms": float(L.mean()),
            "sem_ms": float(L.std(ddof=1) / _np.sqrt(len(L))) if len(L) > 1 else None,
            "frac_positive": float((L > 0).mean()), "frac_at_rail": float(n_rail / max(1, n_used)),
            # [2026-09-16] `p` was computed above and then DROPPED on the floor. Returned now, under
            # the key the retired estimator used, so a repointed call site keeps its significance
            # test instead of silently reading None.
            "wilcoxon_p_vs_0": p,
            # [2026-09-16, T18] `frac_positive` is a STRICT inequality on a quantity discretised to
            # one substep, so a true lag near zero puts a large ATOM exactly on the boundary and the
            # fraction collapses to ~0 while the median is correctly 0.00. MEASURED at a planted zero
            # lag: 95% of units read exactly 0.0 ms and frac_positive read 0.000. Carry the atom so
            # nobody reads a lead fraction near zero lag without seeing why it is meaningless.
            "frac_at_exactly_zero": float((L == 0).mean()),
            # IDENTIFIABILITY, and it OUTRANKS every lag number in this dict. A ratio near 1 means
            # the argmax chose between near-equal alternatives one cycle apart, so the ms value is
            # one member of an equivalence class and its SIGN is not determined. Refuse to quote a
            # lag or a lead fraction when `lag_identifiable` is False.
            "median_peak_ratio": float(_np.median(peak_ratios)) if peak_ratios else None,
            "frac_units_lag_identifiable": (float((_np.asarray(peak_ratios) >= 1.25).mean())
                                            if peak_ratios else None),
            "lag_identifiable": (bool(_np.median(peak_ratios) >= 1.25) if peak_ratios else None),
            "frac_positive_interpretable": bool(float((L == 0).mean()) < 0.25),
            "n_units_used": n_used, "n_trials_used": int(len(trials)),
            "max_lag_ms": float(max_lag_ms),
            "validity_boundary_ms": "unique only for |lag| < 1/(2*f_osc); 25 ms at 20 Hz, 62 ms at 8 Hz",
            "convention": "positive = SPIKES LEAD the field",
            "mouse": {"parnaudeau_fig5c_mean_lag_ms": 20.0, "sem": 1.4, "n": 76}}


def md_spike_field_lag_ms(z, band="beta", window="choice", spike_key="spike_md1", lfp_key="lfp_e",
                          n_trials=300, rng_seed=0, min_spikes=25, max_shift_ms=None, step_ms=2):
    """DISQUALIFIED 2026-09-15. DO NOT USE. See md_spike_field_lag_xcorr_ms above.

    CLOSED-FORM PROOF THAT THIS CANNOT WORK (matrix 34.34): for a field of stable frequency f0,
    shifting every spike by s rotates EVERY phase by the same 2*pi*f0*s, so
        MRL(s) = |exp(i*2*pi*f0*s)| * |mean exp(i*phi)| = MRL(0)   EXACTLY.
    The statistic this maximises is invariant to the lag it measures. MEASURED flat to 0.022% over
    a +-24 ms grid at 95,000 spikes; at a planted ZERO lag it reads -12.88 +- 7.10 ms over 8 seeds;
    slope against a real lag is 0.145 where 1.0 is required; 33-62% of units pin to the grid rails.
    EVERY NUMBER THIS PRODUCED IS NOISE, including the -10 / -20 / +2 ms trio scored against
    Parnaudeau +20 +- 1.4 ms. Kept only so old call sites fail loudly rather than silently.

    Original docstring follows.
    Parnaudeau 2013 Fig 5C / Siapas 2005: per MD unit, phase-locking (MRL) to the PFC LFP is
    recomputed after shifting the unit's spikes forward and backward in time; the shift at peak
    locking is that unit's lag. Mouse: MD units lock best to the mPFC beta of the FUTURE, mean lag
    +20 +- 1.4 ms, Wilcoxon signed-rank p < 0.05, n = 76 (distribution -80..+80 ms, Fig 5C).

    Convention: shift s > 0 pairs a spike at time t with the LFP phase at t + s, so a POSITIVE lag
    means the spike precedes the field it locks to, i.e. MD LEADS. This is a SPIKE-FIELD lag; the
    field-field cross-correlation lag in md_pfc_lag_ms is a different quantity with no mouse anchor
    (added 2026-09-08 after the two were conflated; matrix 33.35).
    Returns the per-unit lags, their median / mean / SEM, the fraction positive, and a Wilcoxon
    signed-rank p-value against zero.
    """
    # ===================================================================================
    # [2026-09-16] THE DISQUALIFICATION IS NOW ENFORCED, NOT MERELY DECLARED.
    # This function was retired on 2026-09-15 and its docstring above claims it is "kept only so old
    # call sites fail loudly rather than silently". THAT CLAIM WAS FALSE FOR A FULL DAY. It had no
    # raise, so it returned ordinary-looking numbers, and TWO LIVE SCORING PATHS went on calling it:
    #   collect_all_requirements() -> out["lag_spikefield_beta_ms"], tagged "# SCORED row (14-26)"
    #   canon_verdict.item1_lane() -> the (b) arm, under a printed line saying "Item 1 rests on (b)"
    # A retired instrument that still answers is worse than one that was never retired, because the
    # ledger says the number is dead while the code keeps producing it. The docstring was the only
    # thing standing between a mathematically impossible estimator and the item-1 verdict, and a
    # docstring is not an enforcement mechanism.
    # THE ONLY CORRECT CALL IS md_spike_field_lag_xcorr_ms, which is proven by T8 (magnitude and
    # sign, worst error 0.00000 ms at 13 and 16 Hz) and T9 (the per-unit fraction, 0.50000 on a
    # planted 50/50 population, so it does not saturate).
    # ===================================================================================
    raise RuntimeError(
        "md_spike_field_lag_ms is DISQUALIFIED (2026-09-15, closed-form proof in matrix 34.34): "
        "for a field of stable frequency f0, shifting every spike by s rotates every phase equally, "
        "so MRL(s) == MRL(0) EXACTLY and the statistic it maximises is invariant to the lag it "
        "claims to measure. Measured flat to 0.022%% over a +-24 ms grid; reads -12.88 +- 7.10 ms at "
        "a planted lag of ZERO. Use md_spike_field_lag_xcorr_ms instead (proven by T8/T9). "
        "Key renames: lag_ms_median -> median_lag_ms, lag_ms_mean -> mean_lag_ms, "
        "lag_ms_sem -> sem_ms; wilcoxon_p_vs_0 is unchanged. There is no mean_curve_over_units: "
        "the replacement is a cross-correlation, not a shift grid, so the periodicity and "
        "edge-pinned diagnostics do not port and must be dropped rather than translated."
    )

    import numpy as _np
    rng = _np.random.default_rng(rng_seed)
    lo, hi = PARNAUDEAU_BANDS[band]

    # 🔴 CYCLE-WRAP GUARD (2026-09-08, found by a synthetic ground-truth test).
    # A shift-based spike-field lag is only unique within ONE cycle of the band. Beta 13-30 Hz has a
    # period of 33-77 ms, so the previous +-80 ms search spanned up to 3 cycles and the argmax could
    # land on the wrong one. MEASURED on synthetic spikes built to lead the field by +12 ms at 20 Hz
    # (period 50 ms): the old settings returned -40 ms, which is +12 wrapped by exactly one cycle.
    # Restricting the search to +-half the band-centre period makes the lag unambiguous.
    _f_c = 0.5 * (lo + hi)
    _half_period_ms = 0.5 * 1000.0 / _f_c
    max_shift_ms = _half_period_ms if max_shift_ms is None else min(max_shift_ms, _half_period_ms)
    fs = float(_np.asarray(z["fs_substep_hz"]).flat[0])
    spk = z[spike_key]; lfp = z[lfp_key]
    T, B = lfp.shape[0], lfp.shape[1]
    N = spk.shape[2]

    def _ep(k, default):
        try: return int(_np.asarray(z[k]).flat[0])
        except Exception: return default
    sub = max(1, T // _ep("epoch_response_off", 82))
    W = {"sample": (_ep("epoch_cue_stimulus_on", 2), _ep("epoch_cue_stimulus_off", 42)),
         "delay":  (_ep("epoch_cue_stimulus_off", 42), _ep("epoch_stimulus_on", 72)),
         "choice": (_ep("epoch_stimulus_on", 72), _ep("epoch_response_off", 82)),
         "all":    (0, _ep("epoch_response_off", 82))}[window]
    a, b = W[0] * sub, W[1] * sub
    if b - a < 40:
        a, b = 0, T
    trials = rng.choice(B, min(B, n_trials), replace=False)
    # full-trial phase per trial so that shifted indices stay inside the trace
    P = _np.full((len(trials), T), _np.nan)
    for j, t in enumerate(trials):
        seg = _np.asarray(lfp[:, t], dtype=float)
        if seg.std() < 1e-9:
            continue
        P[j] = _bandpass_phase(seg - seg.mean(), fs, lo, hi)
    ms_per_step = 1000.0 / fs
    shifts = _np.arange(-int(round(max_shift_ms / ms_per_step)), int(round(max_shift_ms / ms_per_step)) + 1,
                        max(1, int(round(step_ms / ms_per_step))))
    lags, curves, excluded = [], [], 0
    for u in range(N):
        tr_idx, t_idx = [], []
        for j, t in enumerate(trials):
            s_ = _np.asarray(spk[a:b, t, u], dtype=float)
            idx = _np.nonzero(s_ > 0)[0]
            for i in idx:
                c = int(s_[i])
                tr_idx.extend([j] * c); t_idx.extend([a + i] * c)
        if len(t_idx) < min_spikes:
            excluded += 1
            continue
        tr_idx = _np.asarray(tr_idx); t_idx = _np.asarray(t_idx)
        mrl = _np.empty(len(shifts))
        for k, sft in enumerate(shifts):
            ii = t_idx + sft
            ok = (ii >= 0) & (ii < T)
            ph = P[tr_idx[ok], ii[ok]]
            ph = ph[~_np.isnan(ph)]
            mrl[k] = _np.abs(_np.mean(_np.exp(1j * ph))) if len(ph) >= min_spikes else _np.nan
        if _np.all(_np.isnan(mrl)):
            excluded += 1
            continue
        kbest = int(_np.nanargmax(mrl))
        lags.append(float(shifts[kbest] * ms_per_step))
        curves.append(mrl)
    lags = _np.asarray(lags)
    out = {"band": band, "band_hz": (lo, hi), "window": window, "shift_grid_ms": (float(-max_shift_ms), float(max_shift_ms), float(step_ms)),
           "n_units_used": int(len(lags)), "n_units_excluded": int(excluded), "n_trials_used": int(len(trials)),
           "lag_ms_median": float(_np.median(lags)) if len(lags) else None,
           "lag_ms_mean": float(_np.mean(lags)) if len(lags) else None,
           "lag_ms_sem": float(_np.std(lags, ddof=1) / _np.sqrt(len(lags))) if len(lags) > 1 else None,
           "frac_positive": float((lags > 0).mean()) if len(lags) else None,
           "lags_per_unit_ms": lags.tolist(),
           "mean_curve_over_units": (_np.nanmean(_np.vstack(curves), axis=0).tolist() if curves else None),
           "shifts_ms": (shifts * ms_per_step).tolist(),
           "convention": "positive = MD spikes lock to the FUTURE PFC field = MD leads (Parnaudeau +20 +- 1.4 ms)"}
    try:
        from scipy.stats import wilcoxon as _wx
        out["wilcoxon_p_vs_0"] = float(_wx(lags).pvalue) if len(lags) > 5 and _np.any(lags != 0) else None
    except Exception:
        out["wilcoxon_p_vs_0"] = None
    return out


def md_pfc_lag_ms(z, band="beta", lfp_a="lfp_md1", lfp_b="lfp_e", max_lag_ms=60,
                  n_trials=80, rng_seed=0):
    """Lag at peak cross-correlation of the band-filtered MD and PFC fields, in ms.

    POSITIVE means MD LEADS PFC, matching Parnaudeau's +20 +- 1.4 ms convention. Reported as the
    median over trials with a bootstrap interval, because a single-trial lag is noisy.
    """
    import numpy as _np
    from scipy.signal import butter, filtfilt
    rng = _np.random.default_rng(rng_seed)
    lo, hi = PARNAUDEAU_BANDS[band]
    fs = float(_np.asarray(z["fs_substep_hz"]).flat[0])
    x_all, y_all = z[lfp_a], z[lfp_b]
    T, B = x_all.shape[0], x_all.shape[1]
    ny = fs / 2.0
    bb, aa = butter(3, [lo / ny, min(hi / ny, 0.99)], btype="band")
    mx = int(round(max_lag_ms * fs / 1000.0))
    lags = []
    for t in rng.choice(B, min(B, n_trials), replace=False):
        x = _np.asarray(x_all[:, t], dtype=float); y = _np.asarray(y_all[:, t], dtype=float)
        if x.std() < 1e-9 or y.std() < 1e-9: continue
        x = filtfilt(bb, aa, x - x.mean()); y = filtfilt(bb, aa, y - y.mean())
        x = (x - x.mean()) / (x.std() + 1e-12); y = (y - y.mean()) / (y.std() + 1e-12)
        c = _np.correlate(y, x, mode="full") / len(x)
        mid = len(c) // 2
        seg = c[mid - mx: mid + mx + 1]
        lags.append((int(_np.argmax(seg)) - mx) * 1000.0 / fs)
    if not lags: return {"band": band, "lag_ms_median": None}
    lags = _np.asarray(lags)
    boot = [float(_np.median(rng.choice(lags, len(lags)))) for _ in range(400)]
    return {"band": band, "band_hz": (lo, hi), "n_trials": int(len(lags)),
            "lag_ms_median": float(_np.median(lags)),
            "lag_ms_ci95": [float(_np.percentile(boot, 2.5)), float(_np.percentile(boot, 97.5))],
            "convention": "positive = MD leads PFC (Parnaudeau +20 +- 1.4 ms in beta)"}


# ============================================================================================
# COMPLETE REQUIREMENT COLLECTOR (added 2026-09-08)
# ============================================================================================
# ONE entry point that collects EVERY locked requirement in
# paper_workspace/_CANONICAL_REQUIREMENTS_CHECKLIST.md Sections A / A1 / B, PLUS the mouse
# anchors from _PERTURBATION_SIGNATURE_MATRIX.md PART 8 6a (Parnaudeau 2013).
# Reuses realism_battery for G1-G4/G5/G6 rather than reimplementing them (RULE 0b).
# The gaps this closes, none of which were being collected: silent-cell fraction,
# population-rate CV, per-population ISI-CV ordering, per-population Fano, and the
# aperiodic-flattened residual follow-up that Section A mandates whenever peak_hz is None.
def locking_band_ratio(z, spike_key="spike_md1", lfp_key="lfp_e", window="choice",
                       n_units=200, n_trials=200, rng_seed=0, spike_cap=None, shuffle_null=True,
                       field=None):
    """Theta : beta : gamma MD-spike-to-PFC-field locking, as a RATIO to gamma.

    WHY THIS MEASURE EXISTS. _LITERATURE_VALIDITY_AUDIT_20260915.md reduces every dynamics failure of
    the twin to ONE defect, the SHAPE of the locking spectrum across bands, not the level in any one
    band. The mouse is flat: Parnaudeau 2013 Fig 5A saline choice reads 0.130 theta / 0.135 beta /
    0.125 gamma = 1.04 : 1.08 : 1. Our locked seeds are theta-dominated (s456 8.07 : 3.42 : 1, s404
    18.76 : 6.06 : 1, s42 14.88 : 2.50 : 1). Theta over-locking, the absent gamma biomarker, the
    within/across inversion at beta and the steep aperiodic exponent all follow from that one shape,
    so the ratio is the thing to move and the thing to score.

    WHAT IT RETURNS. Per band: raw MRL median, raw PPC median, shuffled PPC median, PPC EXCESS and
    the locked fraction, plus the ratio to gamma computed on each. SCORE ratio_ppc_excess. The raw
    ratio is kept because the published seed numbers are raw and must stay comparable, but on epoched
    data the raw value is largely TASK-LOCKED CO-MODULATION rather than coupling (see the red block in
    md_spike_to_pfc_field_mrl), so shuffle_null=True is the default and the excess is the honest one.

    NOT A LOCKED GATE. No band-ratio row is added to REQUIREMENTS: the checklist is the USER's and
    only the USER changes it. This function measures, it does not certify.

    THE RATIO IS NOT AN ESTIMATOR ARTIFACT. A count-preserving null on the delayed-loop harness
    (matrix 34.21), spike times drawn independently of the field, reads MRL 1.04 : 0.96 : 1 and PPC
    about zero in all three bands. The band asymmetry is a property of the model. MRL's upward bias at
    small n is real but is not frequency-dependent here; use the PPC columns regardless.
    """
    # USER RULING 1 of 2026-09-15: the field object is the weighted Mazzoni field WITH the MD
    # additive term. Pass it as `field` and it is substituted for `lfp_key` without copying the
    # dump. MEASURED cost of ignoring this (matrix 34.21d): the locked model reads gamma -1.21 dB
    # on the stored lfp_e and +0.28 dB on the ruled field, i.e. "suppressed" versus "weak", and the
    # exponent lever flips from the fast synapse to the loop delay. Numbers built on lfp_e are
    # SUPERSEDED and must not be quoted.
    zz = z if field is None else _FieldView(z, lfp_key, field)
    out = {"field_object": lfp_key if field is None else (lfp_key + " (INJECTED weighted Mazzoni + MD)")}
    for band in ("theta", "beta", "gamma"):
        r = md_spike_to_pfc_field_mrl(zz, band=band, window=window, spike_key=spike_key,
                                      lfp_key=lfp_key, n_units=n_units, n_trials=n_trials,
                                      rng_seed=rng_seed, spike_cap=spike_cap,
                                      shuffle_null=shuffle_null)
        out[band] = {"mrl": r.get("mrl_median"), "ppc": r.get("ppc_median"),
                     "ppc_shuffled": r.get("ppc_median_shuffled"), "ppc_excess": r.get("ppc_excess"),
                     "frac_locked": r.get("frac_units_significantly_locked"), "n_units": len(r.get("units_used") or [])}

    def _ratio(field):
        g = out["gamma"].get(field)
        if g is None or g != g or g <= 0:
            return None      # gamma at or below zero: the ratio is undefined. Say so, never print inf.
        vals = [out[b].get(field) for b in ("theta", "beta", "gamma")]
        if any(v is None or v != v for v in vals):
            return None
        return [float(v) / float(g) for v in vals]

    out["ratio_mrl"] = _ratio("mrl")
    out["ratio_ppc"] = _ratio("ppc")
    out["ratio_ppc_excess"] = _ratio("ppc_excess")
    out["mouse_ratio"] = [1.04, 1.08, 1.0]     # Parnaudeau 2013 Fig 5A, saline, choice window
    return out


def synth_locked_dump(kappa=1.0, f0=20.0, n_units=40, n_trials=120, T=820, fs=500.0,
                      spikes_per_unit_trial=6, mu=0.7, seed=0, aperiodic_exponent=1.0,
                      lag_ms=0.0):
    """A synthetic dump whose answer is known ANALYTICALLY, for proving an instrument.

    WHY THIS EXISTS (USER 2026-09-15, after a day in which every apparent model failure was
    fifty-fifty a measurement bug): "run every measure on a synthetic signal with a planted effect
    of known size and sign; any measure that cannot recover it is not allowed to score the model."
    Model and instrument cannot both be unknown at once. This freezes the instrument.

    WHAT IS PLANTED. The field is a pure sinusoid at `f0` plus 1/f^`aperiodic_exponent` noise.
    Spike phases are drawn from a von Mises distribution with concentration `kappa` about phase
    `mu`, so the TRUE mean resultant length is exactly MRL = I1(kappa) / I0(kappa): 0.0 at kappa=0
    (no locking) and 0.4464 at kappa=1. `lag_ms` shifts spikes in time against the field, giving a
    lag estimator a known target too.

    Returns a dict carrying the same keys the measures read off a real npz, plus `_truth`.
    """
    import numpy as _np
    from scipy.special import i0 as _i0, i1 as _i1
    rng = _np.random.default_rng(seed)
    t = _np.arange(T) / fs
    W = _np.fft.rfft(rng.standard_normal((T, n_trials)), axis=0)
    fr = _np.fft.rfftfreq(T, 1.0 / fs)
    fr[0] = fr[1]
    W *= (1.0 / fr[:, None] ** (aperiodic_exponent / 2.0))
    noise = _np.fft.irfft(W, n=T, axis=0)
    noise /= (noise.std() + 1e-12)
    # [FIX 2026-09-15, caught by the self-test itself] EVERY TRIAL MUST GET ITS OWN OSCILLATOR
    # PHASE. With one shared phase the sinusoid is identical on every trial, so a trial-shuffled
    # null preserves the spike-to-phase relationship exactly and `ppc_excess` collapses to ~0 even
    # at a planted MRL of 0.45. The first run of this harness read PPCx 0.001 where 0.19 was
    # planted, and that was the HARNESS being degenerate, not the instrument.
    trial_phase = rng.uniform(-_np.pi, _np.pi, size=n_trials)
    osc = _np.sin(2 * _np.pi * f0 * t[:, None] + trial_phase[None, :])
    lfp = (osc + 0.6 * noise).astype(_np.float64)

    spk = _np.zeros((T, n_trials, n_units), dtype=_np.float32)
    shift = int(round(lag_ms * fs / 1000.0))
    per_cycle = fs / f0
    n_cycles = int(T / per_cycle) - 2
    for u in range(n_units):
        for b in range(n_trials):
            k = spikes_per_unit_trial
            phs = rng.vonmises(mu, kappa, size=k) if kappa > 0 else rng.uniform(-_np.pi, _np.pi, size=k)
            cyc = rng.integers(1, max(2, n_cycles), size=k)
            # place each spike at the requested phase OF ITS OWN TRIAL cycle
            off = (-trial_phase[b]) / (2 * _np.pi) * per_cycle
            idx = _np.round(cyc * per_cycle + off
                            + (phs + _np.pi / 2) / (2 * _np.pi) * per_cycle).astype(int) + shift
            idx = idx[(idx >= 0) & (idx < T)]
            spk[idx, b, u] += 1.0

    mrl_true = float(_i1(kappa) / _i0(kappa)) if kappa > 0 else 0.0
    return {
        "lfp_e": lfp, "spike_md1": spk, "spike_md2": spk,
        "fs_substep_hz": _np.array([fs]),
        "epoch_cue_stimulus_on": _np.array([2]), "epoch_cue_stimulus_off": _np.array([42]),
        "epoch_stimulus_on": _np.array([72]), "epoch_response_off": _np.array([82]),
        "substeps": _np.array([10]),
        "_truth": {"mrl": mrl_true, "kappa": kappa, "f0": f0, "mu": mu, "lag_ms": lag_ms,
                   "aperiodic_exponent": aperiodic_exponent,
                   "spikes_per_unit": spikes_per_unit_trial * n_trials},
    }


def synth_window_locking_dump(f0=20.0, n_units=60, n_trials=100, T=820, fs=500.0, seed=0,
                              kappa_sample=0.8, kappa_choice=0.8, n_changed=0,
                              kappa_changed_sample=0.2, kappa_changed_choice=2.0,
                              spikes_sample=2, spikes_choice=2, aperiodic_exponent=1.0):
    """Synthetic dump with a PER-WINDOW, PER-UNIT planted locking change, for proving
    `md_locking_increase_at_choice`. `synth_locked_dump` plants ONE kappa for the whole trial and
    therefore cannot test a measure whose entire output is a sample-to-choice DIFFERENCE.

    WHY THIS MEASURE NEEDS ITS OWN GENERATOR AND ITS OWN TESTS (2026-09-16). The fraction of MD
    units whose beta locking RISES from sample to choice is Parnaudeau's actual headline quantity
    (17/40 = 42.5% saline, 2/33 = 6.1% under MD inhibition) and it is the candidate measure named in
    the user's notes for REQUIRED ITEM 2. It had never been shown to recover a planted rise.

    THE CONFOUND THIS IS BUILT TO EXPOSE. The sample window is 40 frames and the choice window is
    10, so in a real dump the choice window holds FAR FEWER SPIKES. The mean resultant length is
    biased UPWARD at small n, by about sqrt(pi)/2/sqrt(n). A measure that compared raw MRLs across
    windows of unequal count would therefore manufacture a rise at choice out of the window lengths
    alone, and the item-2 headline would be an artefact of the task structure. `spikes_sample` and
    `spikes_choice` are separate arguments so exactly that can be planted and checked.

    The field is the same construction as `synth_locked_dump`: a sinusoid at `f0` with a per-trial
    phase, plus 1/f^`aperiodic_exponent` noise. `n_changed` units get `kappa_changed_*`; the rest
    get `kappa_sample` / `kappa_choice` in both windows.
    """
    import numpy as _np
    from scipy.special import i0 as _i0, i1 as _i1
    rng = _np.random.default_rng(seed)
    t = _np.arange(T) / fs
    W = _np.fft.rfft(rng.standard_normal((T, n_trials)), axis=0)
    fr = _np.fft.rfftfreq(T, 1.0 / fs)
    fr[0] = fr[1]
    W *= (1.0 / fr[:, None] ** (aperiodic_exponent / 2.0))
    noise = _np.fft.irfft(W, n=T, axis=0)
    noise /= (noise.std() + 1e-12)
    trial_phase = rng.uniform(-_np.pi, _np.pi, size=n_trials)
    lfp = (_np.sin(2 * _np.pi * f0 * t[:, None] + trial_phase[None, :]) + 0.6 * noise).astype(_np.float64)

    sub = max(1, T // 82)
    wins = {"sample": (2 * sub, 42 * sub, spikes_sample), "choice": (72 * sub, 82 * sub, spikes_choice)}
    per_cycle = fs / f0
    spk = _np.zeros((T, n_trials, n_units), dtype=_np.float32)
    for u in range(n_units):
        changed = u < n_changed
        kap = {"sample": kappa_changed_sample if changed else kappa_sample,
               "choice": kappa_changed_choice if changed else kappa_choice}
        for b in range(n_trials):
            off = (-trial_phase[b]) / (2 * _np.pi) * per_cycle
            for w, (a0, a1, k) in wins.items():
                c_lo = int(_np.ceil((a0 - off) / per_cycle))
                c_hi = int(_np.floor((a1 - 1 - off) / per_cycle))
                if c_hi < c_lo:
                    continue
                kk = kap[w]
                phs = (rng.vonmises(0.0, kk, size=k) if kk > 0
                       else rng.uniform(-_np.pi, _np.pi, size=k))
                cyc = rng.integers(c_lo, c_hi + 1, size=k)
                idx = _np.round(cyc * per_cycle + off
                                + (phs + _np.pi / 2) / (2 * _np.pi) * per_cycle).astype(int)
                idx = idx[(idx >= a0) & (idx < a1)]
                spk[idx, b, u] += 1.0

    def _mrl(k):
        return float(_i1(k) / _i0(k)) if k > 0 else 0.0
    return {
        "lfp_e": lfp, "spike_md1": spk, "spike_md2": spk,
        "fs_substep_hz": _np.array([fs]),
        "epoch_cue_stimulus_on": _np.array([2]), "epoch_cue_stimulus_off": _np.array([42]),
        "epoch_stimulus_on": _np.array([72]), "epoch_response_off": _np.array([82]),
        "substeps": _np.array([sub]),
        "_truth": {"f0": f0, "n_units": n_units, "n_changed": n_changed,
                   "frac_increase": n_changed / float(n_units),
                   "mrl_sample_unchanged": _mrl(kappa_sample),
                   "mrl_choice_unchanged": _mrl(kappa_choice),
                   "mrl_changed_sample": _mrl(kappa_changed_sample),
                   "mrl_changed_choice": _mrl(kappa_changed_choice),
                   "spikes_sample": spikes_sample, "spikes_choice": spikes_choice},
    }


def synth_broadband_delay_dump(delay_ms=0.0, n_units=40, n_trials=150, T=820, fs=500.0,
                               lo=5.0, hi=80.0, gain=2.5, base_rate=0.03, seed=0,
                               aperiodic_exponent=1.0):
    """BROADBAND field with a planted PURE DELAY, for proving a group-delay estimator.

    WHY `synth_locked_dump` CANNOT TEST THIS (2026-09-16). That generator plants spikes at a fixed
    phase of a SINGLE sinusoid, so the cross-spectrum has power at exactly one frequency and a slope
    across frequency is undefined. Worse, that is the very degeneracy that made the narrowband
    cross-correlation unidentifiable (34.76): with one carrier there is nothing to break the
    phase/(2*pi*f0) + k/f0 ambiguity. A group-delay read needs COUPLED POWER ACROSS A BAND, because
    the slope across many frequencies is what determines the delay uniquely.

    WHAT IS PLANTED. The field is band-passed white noise over [lo, hi] plus 1/f^exponent noise.
    Each unit's spike probability is a rectified linear function of the field DELAYED by `delay_ms`,
    so the spikes are a genuinely broadband, causally delayed copy of the field and the true
    cross-spectral phase is LINEAR in frequency with slope 2*pi*delay.
    Sign: a POSITIVE `delay_ms` means the SPIKES FOLLOW the field, i.e. spikes LAG.
    """
    import numpy as _np
    from scipy.signal import butter as _butter, filtfilt as _filtfilt
    rng = _np.random.default_rng(seed)
    W = _np.fft.rfft(rng.standard_normal((T, n_trials)), axis=0)
    fr = _np.fft.rfftfreq(T, 1.0 / fs)
    fr[0] = fr[1]
    pink = _np.fft.irfft(W * (1.0 / fr[:, None] ** (aperiodic_exponent / 2.0)), n=T, axis=0)
    bn, an = _butter(3, [lo / (fs / 2), min(hi, 0.95 * fs / 2) / (fs / 2)], btype="band")
    core = _filtfilt(bn, an, rng.standard_normal((T, n_trials)), axis=0)
    core = core / (core.std() + 1e-12)
    pink = pink / (pink.std() + 1e-12)
    lfp = (core + 0.5 * pink).astype(_np.float64)

    sh = int(round(delay_ms * fs / 1000.0))
    drive = _np.roll(core, sh, axis=0)
    if sh > 0:
        drive[:sh] = 0.0
    elif sh < 0:
        drive[sh:] = 0.0
    spk = _np.zeros((T, n_trials, n_units), dtype=_np.float32)
    for u in range(n_units):
        lam = _np.clip(base_rate * (1.0 + gain * drive), 0.0, 1.0)
        spk[:, :, u] = (rng.random((T, n_trials)) < lam).astype(_np.float32)
    return {"lfp_e": lfp, "spike_md1": spk, "spike_md2": spk,
            "fs_substep_hz": _np.array([fs]),
            "epoch_cue_stimulus_on": _np.array([2]), "epoch_cue_stimulus_off": _np.array([42]),
            "epoch_stimulus_on": _np.array([72]), "epoch_response_off": _np.array([82]),
            "substeps": _np.array([10]),
            "_truth": {"delay_ms": delay_ms, "spikes_lag_by_ms": delay_ms,
                       "spikes_lead_by_ms": -delay_ms, "band": (lo, hi)}}


def md_spike_field_group_delay_ms(z, band=(8.0, 45.0), window="delay", spike_key="spike_md1",
                                  lfp_key="lfp_e", n_trials=300, rng_seed=0, coh_thresh=0.02,
                                  nperseg=None, min_bins=6, multiunit=True, _consistency=True):
    """GROUP DELAY between MD spikes and the cortical field. THE IDENTIFIABLE REPLACEMENT for the
    argmax lag, built 2026-09-16 after 34.76 retracted the lag half of required item 1 in BOTH lanes.

    WHY THE ARGMAX ROUTE CANNOT BE REPAIRED. For a narrowband signal at f0 the cross-correlation is
    periodic at 1/f0, so what is measurable is a PHASE and the millisecond lag is
    phase/(2*pi*f0) + k/f0 for an unknown integer k. An argmax CHOOSES k, it does not measure it.
    MEASURED across-cycle peak ratios: 1.08 / 1.17 / 1.18 on three real models, and EXACTLY 1.00 on
    the synthetic harness, which is why T8/T9/T17 could never have established the cycle.

    WHY THIS IS DIFFERENT, AND IT IS NOT MERELY A BETTER ARGMAX. A pure delay tau makes the
    cross-spectral phase LINEAR in frequency, phi(f) = 2*pi*f*tau. Fitting the SLOPE uses the whole
    band at once, so the ambiguity is no longer 1/f0. It is set instead by the frequency RESOLUTION:
    adjacent-bin phase steps must stay below pi, i.e. |tau| < 1/(2*df) with df = fs/nfft. For a
    600 ms delay window that is about 250 ms rather than 70 ms.

    THE HAZARD THE FIGURES LANE NAMED, AND IT IS THE RIGHT ONE. Group delay removes the cycle
    ambiguity but ADDS a LINEARITY assumption, and it moves the k-problem into the UNWRAPPING step,
    because a wrap inside the fit range reproduces exactly the ambiguity we are escaping. Three
    guards, all REPORTED rather than assumed:
      `max_adjacent_phase_step_rad` - as this approaches pi the unwrap stops being trustworthy and
                                      `unwrap_safe` goes False.
      `r2` WITH `n_bins` and `fit_range_hz` - a high r2 over a NARROW band does not establish a pure
                                      delay, so these are returned together and must be quoted
                                      together. A high r2 at small n_bins is not evidence.
      `median_coherence_used` - a slope fitted through bins with no shared power is noise.

    CONVENTION, matching md_spike_field_lag_xcorr_ms: POSITIVE = SPIKES LEAD the field.
    MD is pooled to MULTI-UNIT by default, which is the device-legal object under the standing notes
    (MD is read as multi-unit spikes, never as a field).
    """
    import numpy as _np
    from scipy.signal import csd as _csd, welch as _welch
    rng = _np.random.default_rng(rng_seed)
    fs = float(_np.asarray(z["fs_substep_hz"]).flat[0])
    spk, lfp = z[spike_key], z[lfp_key]
    T, B = lfp.shape[0], lfp.shape[1]

    def _ep(k, d):
        return _epoch_frame(z, k, d, ctx="md_spike_field_group_delay_ms")
    sub = max(1, T // _ep("epoch_response_off", 82))
    WIN = {"sample": (_ep("epoch_cue_stimulus_on", 2), _ep("epoch_cue_stimulus_off", 42)),
           "delay": (_ep("epoch_cue_stimulus_off", 42), _ep("epoch_stimulus_on", 72)),
           "choice": (_ep("epoch_stimulus_on", 72), _ep("epoch_response_off", 82)),
           "all": (0, _ep("epoch_response_off", 82))}[window]
    a, b = WIN[0] * sub, WIN[1] * sub
    if b - a < 64:
        a, b = 0, T
    trials = rng.choice(B, min(B, n_trials), replace=False)
    npg = int(nperseg or min(256, b - a))

    Pxy = Pxx = Pyy = None
    f = None
    n_ok = 0
    for t in trials:
        x = _np.asarray(lfp[a:b, t], dtype=float)
        y = (_np.asarray(spk[a:b, t, :], dtype=float).sum(axis=1) if multiunit
             else _np.asarray(spk[a:b, t, 0], dtype=float))
        if x.std() < 1e-12 or y.sum() < 1:
            continue
        f, cxy = _csd(x - x.mean(), y - y.mean(), fs=fs, nperseg=npg)
        _, pxx = _welch(x - x.mean(), fs=fs, nperseg=npg)
        _, pyy = _welch(y - y.mean(), fs=fs, nperseg=npg)
        if Pxy is None:
            Pxy = _np.zeros_like(cxy)
            Pxx = _np.zeros_like(pxx)
            Pyy = _np.zeros_like(pyy)
        Pxy = Pxy + cxy
        Pxx = Pxx + pxx
        Pyy = Pyy + pyy
        n_ok += 1
    if not n_ok:
        return {"error": "no usable trial", "window": window}
    Pxy = Pxy / n_ok
    Pxx = Pxx / n_ok
    Pyy = Pyy / n_ok
    coh = (_np.abs(Pxy) ** 2) / _np.maximum(Pxx * Pyy, 1e-30)
    lo, hi = band
    inband = (f >= lo) & (f <= hi)
    m = inband & (coh >= coh_thresh)
    if int(m.sum()) < min_bins:
        return {"error": "too few coherent bins (%d < %d)" % (int(m.sum()), min_bins),
                "window": window, "band_requested": band,
                "median_coherence_in_band": (float(_np.median(coh[inband])) if inband.any() else None)}
    ff = f[m]
    raw = _np.angle(Pxy[m])
    ph = _np.unwrap(raw)
    wt = coh[m]
    # [FIX 2026-09-16] This was measured on the RAW WRAPPED phase, where a wrap is a normal ~2*pi
    # jump, so it read "unsafe" at planted +-20 and +-40 ms which are recovered to 0.2%. Measured on
    # the UNWRAPPED phase it is the real per-bin increment, but it CANNOT detect a failed unwrap,
    # because np.unwrap forces every diff below pi by construction. Informational only; the actual
    # guard is the cross-resolution check below.
    step = float(_np.max(_np.abs(_np.diff(ph)))) if m.sum() > 1 else 0.0
    X = 2.0 * _np.pi * ff
    wsum = wt.sum()
    mx_ = (wt * X).sum() / wsum
    my_ = (wt * ph).sum() / wsum
    sxx = (wt * (X - mx_) ** 2).sum()
    slope = ((wt * (X - mx_) * (ph - my_)).sum() / sxx) if sxx > 0 else float("nan")
    pred = my_ + slope * (X - mx_)
    ss_res = (wt * (ph - pred) ** 2).sum()
    ss_tot = (wt * (ph - my_) ** 2).sum()
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else float("nan")
    # Pxy = X conj(Y). Spikes DELAYED by tau give phase +2*pi*f*tau, so a positive slope means the
    # spikes LAG. The reported number flips that so positive = spikes LEAD, matching the xcorr fn.
    # [SIGN FIXED 2026-09-16 against the planted generator, the T8 way.] scipy's csd(x, y) uses
    # conj(X)*Y, so spikes delayed by tau give phase -2*pi*f*tau and the slope is NEGATIVE when the
    # spikes LAG. The first draft negated this and reported a lag as a lead: planted "+40 ms spikes
    # lag" came back +39.90 under a docstring promising "positive = spikes lead". Exact magnitude,
    # uniformly flipped sign, which is the signature of a convention error rather than an estimator
    # error. Verified after the fix against all seven planted values.
    lead_ms = float(slope * 1000.0)
    df = float(f[1] - f[0]) if len(f) > 1 else float("nan")
    # THE REAL UNWRAP GUARD, and it answers the figures lane's objection directly. No internal test
    # can detect a failed unwrap from one resolution, because the ambiguity depends on the TRUE delay
    # and a bad unwrap looks locally smooth. But the true delay CANNOT DEPEND ON df. Refit at half
    # the segment length, which halves the unambiguous range: an estimate inside both ranges is
    # reproduced, one that relied on a lucky unwrap moves. MEASURED: a planted 250 ms (outside the
    # coarse range) returns +15.17 at the fine resolution and disagrees at the coarse one, while
    # every value from -40 to +40 agrees to under a millisecond.
    coarse, consistent = None, None
    if _consistency and npg >= 64:
        _c = md_spike_field_group_delay_ms(z, band=band, window=window, spike_key=spike_key,
                                           lfp_key=lfp_key, n_trials=n_trials, rng_seed=rng_seed,
                                           coh_thresh=coh_thresh, nperseg=npg // 2,
                                           min_bins=min_bins, multiunit=multiunit,
                                           _consistency=False)
        if "error" not in _c:
            coarse = _c["group_delay_ms"]
            consistent = bool(abs(coarse - lead_ms) <= max(2.0, 0.25 * abs(lead_ms)))
    return {"group_delay_ms": lead_ms, "r2": r2, "n_bins": int(m.sum()),
            "group_delay_ms_coarse_df": coarse, "df_consistent": consistent,
            "fit_range_hz": (float(ff.min()), float(ff.max())), "band_requested": band,
            "freq_resolution_hz": df,
            "unambiguous_up_to_ms": (1000.0 / (2.0 * df)) if df == df and df > 0 else None,
            "max_adjacent_phase_step_rad": step,
            # INCONCLUSIVE COUNTS AS UNSAFE. When the coarse refit cannot be formed at all (too few
            # coherent bins at half the segment length) `consistent` is None, and that is exactly the
            # regime a large true delay produces. Falling back to the phase-step heuristic there
            # would report "safe" on the one case the guard exists to catch.
            "unwrap_safe": bool(consistent is True),
            "unwrap_guard": ("cross-resolution refit" if consistent is not None
                             else "INCONCLUSIVE: coarse refit unavailable, treated as unsafe"),
            "max_adjacent_phase_step_rad_note": "informational; unwrap failure is caught by "
                                                "df_consistent, not by this",
            "median_coherence_used": float(_np.median(wt)),
            "median_coherence_in_band": float(_np.median(coh[inband])),
            "n_trials_used": int(n_ok), "window": window, "multiunit": bool(multiunit),
            "convention": "positive = SPIKES LEAD the field",
            "quote_rule": "r2 is meaningless without n_bins and fit_range_hz; a delay whose "
                          "unwrap_safe is False is not a measurement",
            # [2026-09-29 Fig 2 lane] the data the slope is fitted to, for plotting (extra key; callers that keep
            # only scalars drop it). Same convention as group_delay_ms (lead_ms = slope of this phase against 2*pi*f),
            # so phase RISING with frequency = spikes lead.
            "phase_curve": {"f_hz": ff.tolist(), "phase_rad": ph.tolist(), "coherence": wt.tolist()}}


def separation_auc(h, f):
    """Tie-averaged Mann-Whitney AUC = P(fault > healthy). 0.5 is chance, 1.0 perfect.

    THE SEPARATION STATISTIC FOR REQUIRED ITEM 2, brought into the central measures file
    2026-09-16. It was previously defined in THREE figure renderers
    (`make_FIG_marker_selection_v4/v5/v6.py`) and canonically in `marker_rank_deployable.py:96`
    ON THE GPU HOST, with the renderers carrying a comment saying it was "reimplemented here
    rather than imported because that script lives on the GPU host". Meanwhile the matrix records
    "Checked my own code: no hand-rolled rank statistic anywhere; everything goes through
    interaction_measures", which was NOT true: no rank statistic existed here at all. The number
    that the retrain target is specified against (separation >= 0.65 on three seeds) was therefore
    produced by code that is uncentralised, duplicated four ways, and had no planted-effect test.

    TIE HANDLING IS THE LOAD-BEARING DETAIL AND IT HAS ALREADY FAILED ONCE. The matrix records:
    "AUC by argsort-of-argsort assigns ARBITRARY ranks to tied values: a constant column read
    0.990 instead of 0.500." Ranks are therefore MIDRANK-AVERAGED over tied runs here, and T22
    plants exactly that case so the bug cannot return silently.

    Implementation ported verbatim from `make_FIG_marker_selection_v6.py:364` so no recorded
    figure number moves.
    """
    import numpy as _np
    h = _np.asarray(h, float); f = _np.asarray(f, float)
    h = h[_np.isfinite(h)]; f = f[_np.isfinite(f)]
    if h.size < 2 or f.size < 2:
        return float("nan")
    allv = _np.concatenate([h, f])
    order = _np.argsort(allv, kind="mergesort")
    sv = allv[order]
    rank = _np.empty_like(allv)
    i = 0
    while i < sv.size:
        j = i
        while j + 1 < sv.size and sv[j + 1] == sv[i]:
            j += 1
        rank[i:j + 1] = 0.5 * (i + j) + 1.0      # MIDRANK over the tied run
        i = j + 1
    r = _np.empty_like(allv)
    r[order] = rank
    U = r[h.size:].sum() - f.size * (f.size + 1) / 2.0
    return float(U / (h.size * f.size))


def separation_auc_ci(h, f, n_boot=2000, alpha=0.05, rng_seed=0):
    """`separation_auc` with a percentile bootstrap CI, which is what Q2's bar is stated on.

    Q2 PASSES only if the 95% bootstrap LOWER BOUND of (AUC - 0.5) is >= 0.15, i.e. the lower
    bound of the AUC itself is >= 0.65. A POINT estimate of 0.65 does not pass and never did; the
    lock's recorded best of 0.634 to 0.664 is a point estimate, so it cannot clear a bar stated on
    a lower bound. Resampling is done WITHIN each arm, which is the paired structure the statistic
    has: the two arms are separate sets of windows, not a matched pair.
    """
    import numpy as _np
    h = _np.asarray(h, float); f = _np.asarray(f, float)
    h = h[_np.isfinite(h)]; f = f[_np.isfinite(f)]
    pt = separation_auc(h, f)
    if not _np.isfinite(pt) or h.size < 2 or f.size < 2:
        return {"auc": pt, "lo": float("nan"), "hi": float("nan"), "n_h": int(h.size),
                "n_f": int(f.size), "n_boot": 0, "separation": float("nan"),
                "separation_lo": float("nan")}
    rng = _np.random.default_rng(rng_seed)
    bs = _np.empty(n_boot)
    for b in range(n_boot):
        bs[b] = separation_auc(rng.choice(h, h.size, replace=True),
                               rng.choice(f, f.size, replace=True))
    bs = bs[_np.isfinite(bs)]
    lo, hi = (float(_np.percentile(bs, 100 * alpha / 2)),
              float(_np.percentile(bs, 100 * (1 - alpha / 2))))
    return {"auc": pt, "lo": lo, "hi": hi, "n_h": int(h.size), "n_f": int(f.size),
            "n_boot": int(bs.size), "separation": pt - 0.5, "separation_lo": lo - 0.5,
            "q2_bar": "PASS needs separation_lo >= 0.15, i.e. lo >= 0.65, on all three seeds"}


def import_provenance():
    """WHICH COPY OF THIS FILE IS ACTUALLY RUNNING, and how big it is.

    ADDED 2026-09-16. There are FOUR `_mech_data/interaction_measures.py` on workpc differing by up
    to 140 KB, and which one a lane imports decides which code runs. MEASURED that day:
    `~/remote-work/_mech_data` 205,358 B (canonical) against `PLAN_CODE_20260914/_mech_data`
    141,530 B (pre-merge). A lane reported a `NameError` that did not exist in the canonical tree,
    and this lane separately scored required item 1 on a superseded model family. Both are the same
    defect: **a check that passes tells you nothing unless you know which artefact it passed on.**
    Every selftest now prints this first, so a green run on the wrong tree is visible rather than
    reassuring.
    """
    import hashlib, os
    f = os.path.abspath(__file__)
    try:
        b = open(f, "rb").read()
        return {"path": f, "bytes": len(b), "md5_12": hashlib.md5(b).hexdigest()[:12],
                "n_selftests_declared": b.count(b'rows.append(("T')}
    except Exception as e:
        return {"path": f, "error": repr(e)[:80]}


def collector_smoke_test(npz_path=None, verbose=True):
    """RUN `collect_all_requirements` ON ONE DUMP AND SEE WHETHER IT RAISES. Seconds, not minutes.

    WHY THIS IS THE HIGHEST-VALUE CHECK IN THE FILE (2026-09-16, and the diagnosis is the USER's).
    One edit introduced an unbound name and killed the entire requirement battery on both machines;
    it went undetected because nobody ran the collector between that edit and a run hours later on 17
    canonical dumps. A planted-effect test cannot catch that, because the collector never gets far
    enough to produce a number. **Every other check in this file is a check on a VALUE. This is a
    check on whether the pipeline RUNS AT ALL**, which is the failure mode that costs whole sessions.

    It is deliberately OUTCOME-based. The same session produced three description-based checks that
    passed while the underlying state was wrong: a docstring declaring a function disqualified while
    it had no `raise`, a ledger line asserting "everything goes through interaction_measures" when no
    rank statistic existed here at all, and a report that backup files had been written when none
    had. A smoke test is the only one of those that cannot be satisfied by a description.

    Returns (ok, info). `npz_path=None` searches the usual audit trees and takes the smallest dump,
    because the point is speed, not a measurement.
    """
    import glob, os, time
    prov = import_provenance()
    if verbose:
        print("IMPORT PROVENANCE: %s" % prov.get("path"))
        print("  %s bytes, md5[:12] %s, %s selftest rows declared"
              % (prov.get("bytes"), prov.get("md5_12"), prov.get("n_selftests_declared")))
    if npz_path is None:
        cands = []
        for pat in ("~/remote-work/*/scripts/OUTPUT/rule_switch_audit/*/rule_switch.npz",
                    "../spiking-model-pfc-md-nov-2025/scripts/OUTPUT/rule_switch_audit/*/rule_switch.npz",
                    "./rule_switch_audit/*/rule_switch.npz"):
            cands += glob.glob(os.path.expanduser(pat))
        cands = [c for c in cands if os.path.getsize(c) > 1_000_000]
        if not cands:
            if verbose:
                print("COLLECTOR SMOKE TEST: SKIPPED, no dump found. This is NOT a pass.")
            return None, {"skipped": True, "provenance": prov}
        npz_path = min(cands, key=os.path.getsize)
    t0 = time.time()
    try:
        out = collect_all_requirements(npz_path, label="smoke")
        ok, err = True, None
    except Exception as e:
        import traceback
        out, ok, err = {}, False, traceback.format_exc().strip().splitlines()[-1]
    if verbose:
        print("COLLECTOR SMOKE TEST on %s" % os.path.basename(os.path.dirname(npz_path)))
        print("  %s  %d keys  %.1fs%s"
              % ("RAN" if ok else "RAISED", len(out), time.time() - t0,
                 "" if ok else "  -> " + str(err)[:110]))
    return ok, {"ok": ok, "n_keys": len(out), "error": err, "npz": npz_path,
                "provenance": prov, "seconds": time.time() - t0}


def instrument_selftest(verbose=True):
    """Prove every locking instrument against a planted effect. Returns (all_passed, rows).

    EVERY TOLERANCE IS FIXED BEFORE THE RUN and none may be widened after seeing a result. A
    measure that fails here is DISQUALIFIED from scoring the model until it is fixed.

    T1 RECOVERY          planted MRL 0.4464 (kappa=1) recovered to +-0.08
    T2 NULL              kappa=0: PPC excess within +-0.01 of zero
    T3 COUNT BIAS        same kappa, 4x fewer spikes: MRL must RISE while PPC excess stays within
                         30%. This decides which statistic may be quoted under a fault that changes
                         firing rate, and the whole beta/theta fault table rests on it.
    T4 BAND SPECIFICITY  locking planted at 20 Hz only: theta and gamma PPC excess below 20% of the
                         beta value. If this fails, no band-ratio number means anything.
    """
    import numpy as _np
    rows = []
    state = {"ok": True}

    def _chk(name, got, want, tol, note=""):
        good = (got == got) and abs(got - want) <= tol
        state["ok"] = state["ok"] and good
        rows.append((name, got, want, tol, "PASS" if good else "FAIL", note))
        return good

    z1 = synth_locked_dump(kappa=1.0, seed=1)
    r1 = md_spike_to_pfc_field_mrl(z1, band="beta", window="all", n_units=40, n_trials=120,
                                   lfp_key="lfp_e", shuffle_null=True)
    _chk("T1 recovery MRL", float(r1["mrl_median"]), z1["_truth"]["mrl"], 0.08,
         "planted kappa=1 so I1/I0 = %.4f" % z1["_truth"]["mrl"])

    z2 = synth_locked_dump(kappa=0.0, seed=2)
    r2 = md_spike_to_pfc_field_mrl(z2, band="beta", window="all", n_units=40, n_trials=120,
                                   lfp_key="lfp_e", shuffle_null=True)
    _chk("T2 null PPC excess", float(r2["ppc_excess"] or 0.0), 0.0, 0.01, "no locking planted")

    zA = synth_locked_dump(kappa=1.0, spikes_per_unit_trial=8, seed=3)
    zB = synth_locked_dump(kappa=1.0, spikes_per_unit_trial=2, seed=3)
    rA = md_spike_to_pfc_field_mrl(zA, band="beta", window="all", n_units=40, n_trials=120,
                                   lfp_key="lfp_e", shuffle_null=True)
    rB = md_spike_to_pfc_field_mrl(zB, band="beta", window="all", n_units=40, n_trials=120,
                                   lfp_key="lfp_e", shuffle_null=True)
    # [CORRECTED 2026-09-15, and this is a criterion fix, NOT a tolerance widening.]
    # The first version asked whether MRL inflates between 960 and 240 spikes on a LOCKED
    # population. It does not, and it should not: at those counts the estimator is well
    # resolved and the bias term is negligible against a true MRL of 0.45. MEASURED flat,
    # 0.4417 to 0.4275. The bias is only analytic under the NULL, where E[MRL] =
    # sqrt(pi)/2/sqrt(n) exactly, so that is where it must be tested. MEASURED against that
    # prediction, no locking planted: n=120 0.0595 vs 0.0809, n=240 0.0611 vs 0.0572,
    # n=960 0.0307 vs 0.0286, n=3600 0.0126 vs 0.0148. The instrument tracks theory; the old
    # criterion was simply asking the wrong question. The new test is STRICTER, not looser:
    # it demands agreement with a closed-form value rather than a direction.
    import numpy as _np2
    bias_rows = []
    for _k in (2, 8, 30):
        _z = synth_locked_dump(kappa=0.0, spikes_per_unit_trial=_k, n_trials=120, seed=11)
        _r = md_spike_to_pfc_field_mrl(_z, band="beta", window="all", n_units=40,
                                       n_trials=120, lfp_key="lfp_e", min_spikes=5)
        _n = _k * 120
        bias_rows.append((float(_r["mrl_median"]), float(_np2.sqrt(_np2.pi) / 2 / _np2.sqrt(_n))))
    _err = max(abs(g - w) / w for g, w in bias_rows)
    _bias_ok = _err <= 0.35
    rows.append(("T3 MRL null bias follows sqrt(pi)/2/sqrt(n)", _err, 0.0, 0.35,
                 "PASS" if _bias_ok else "FAIL",
                 " ".join("%.4f/%.4f" % gw for gw in bias_rows)))
    state["ok"] = state["ok"] and _bias_ok
    pa, pb = float(rA["ppc_excess"] or 0.0), float(rB["ppc_excess"] or 0.0)
    rel = abs(pb - pa) / max(abs(pa), 1e-9)
    ppc_flat = rel <= 0.30
    rows.append(("T3 PPC excess stable under count change", rel, 0.0, 0.30,
                 "PASS" if ppc_flat else "FAIL", "PPCx %.5f to %.5f" % (pa, pb)))
    state["ok"] = state["ok"] and ppc_flat

    # ------------------------------------------------------------------ T5 / T6 / T7
    # 🔴 ADDED 2026-09-16, AND THIS IS THE TEST THE HEADLINE CLAIM ACTUALLY DEPENDS ON.
    # T1 proves the instrument recovers a LEVEL at one kappa; T2 proves zero reads zero; T3
    # proves stability under a count change; T4 proves band specificity. NONE of them tests the
    # SIGN OF A DIFFERENCE BETWEEN TWO ARMS, which is the only thing a fault-versus-healthy
    # comparison ever does. Matrix 34.55 reports beta-choice coupling RISING under MD
    # hypoexcitability, against a mouse that abolishes it, and that claim is a sign of a delta.
    # An instrument that reported a decrease as an increase would invert it. So: plant a KNOWN
    # decrease, plant a KNOWN increase, and plant a pure RATE DROP with coupling held fixed.
    _D = dict(f0=20.0, n_units=40, n_trials=120, mu=0.7)

    def _ppcx(z, seed_off=0):
        r = md_spike_to_pfc_field_mrl(z, band="beta", window="all", n_units=40, n_trials=120,
                                      lfp_key="lfp_e", shuffle_null=True, rng_seed=seed_off)
        return float(r["ppc_excess"] or 0.0)

    # T5 a planted DECREASE in coupling must read as a decrease
    zhi = synth_locked_dump(kappa=1.2, seed=50, **_D)
    zlo = synth_locked_dump(kappa=0.5, seed=51, **_D)
    p_hi, p_lo = _ppcx(zhi), _ppcx(zlo)
    d_dec = p_lo - p_hi
    ok5 = (d_dec < 0) and (p_hi > 0)
    rows.append(("T5 planted coupling DECREASE reads NEGATIVE", d_dec, None, None,
                 "PASS" if ok5 else "FAIL",
                 "kappa 1.2->0.5, PPCx %.5f -> %.5f" % (p_hi, p_lo)))
    state["ok"] = state["ok"] and ok5

    # T6 a planted INCREASE must read as an increase (guards against a sign flip in the estimator)
    d_inc = p_hi - p_lo
    ok6 = d_inc > 0
    rows.append(("T6 planted coupling INCREASE reads POSITIVE", d_inc, None, None,
                 "PASS" if ok6 else "FAIL",
                 "kappa 0.5->1.2, PPCx %.5f -> %.5f" % (p_lo, p_hi)))
    state["ok"] = state["ok"] and ok6

    # T7 A PURE RATE DROP AT FIXED COUPLING MUST NOT MANUFACTURE A COUPLING CHANGE.
    # The fault in 34.55 lowers MD1 rate by 6.5 to 17.9%, and the observed coupling change is
    # about +33%. If an 18% spike-count drop alone produced anything of that size, the finding
    # would be a rate shadow. Same kappa, spikes per unit-trial 6 -> 5 (-16.7%).
    zr_hi = synth_locked_dump(kappa=1.0, spikes_per_unit_trial=6, seed=52, **_D)
    zr_lo = synth_locked_dump(kappa=1.0, spikes_per_unit_trial=5, seed=53, **_D)
    pr_hi, pr_lo = _ppcx(zr_hi), _ppcx(zr_lo)
    rate_art = 100.0 * (pr_lo - pr_hi) / max(abs(pr_hi), 1e-9)
    ok7 = abs(rate_art) <= 15.0
    rows.append(("T7 a 16.7% rate drop alone moves PPCx < 15%", rate_art, 0.0, 15.0,
                 "PASS" if ok7 else "FAIL",
                 "PPCx %.5f -> %.5f, observed model effect is +33%%" % (pr_hi, pr_lo)))
    state["ok"] = state["ok"] and ok7

    # ------------------------------------------------------------------ T8
    # 🔴 ADDED 2026-09-16. THE LAG ESTIMATOR NOW CARRIES REQUIRED ITEM 1 AND HAD NEVER BEEN PROVEN
    # AT THE MAGNITUDES OR FREQUENCIES IT IS BEING QUOTED AT. Matrix 34.60/34.61 report a
    # delay-period thalamic lead of +10 to +20 ms at a measured dominant frequency of 13 to 16 Hz,
    # and conclude that removing the interneuron -> MD limb doubles it onto the mouse anchor. The
    # estimator's docstring cites an audit that proved md_pfc_lag_ms exact from 0 to +-60 ms, but
    # that is a DIFFERENT function on a different signal pair, and the adversarial work at 34.36 was
    # done at the band defaults rather than at these specific values. A sign error or a systematic
    # bias of a few ms here would change the item-1 conclusion, so plant the exact values.
    lag_rows, lag_ok = [], True
    for _f0 in (13.0, 16.0):
        for _pl in (-20.0, -10.0, 10.0, 20.0):
            _zl = synth_locked_dump(kappa=1.0, f0=_f0, n_units=40, n_trials=200,
                                    spikes_per_unit_trial=8, mu=0.0, lag_ms=_pl, seed=60)
            _rl = md_spike_field_lag_xcorr_ms(_zl, band="beta", window="all",
                                              spike_key="spike_md1", lfp_key="lfp_e",
                                              n_trials=200)
            _got = _rl.get("median_lag_ms")
            if _got is None:
                lag_rows.append((_f0, _pl, None, None, False))
                lag_ok = False
                continue
            # 🔴 THE TWO CONVENTIONS ARE OPPOSITE BY CONSTRUCTION, AND THE FIRST VERSION OF THIS
            # TEST GOT IT BACKWARDS AND REPORTED A SIGN INVERSION ON ALL EIGHT CELLS.
            #   GENERATOR: `shift = round(lag_ms*fs/1000)` is ADDED to the spike index, so a
            #              POSITIVE lag_ms moves spikes LATER, i.e. the spikes LAG the field.
            #   ESTIMATOR: its stated convention is that a POSITIVE return means the spikes LEAD.
            # So the expected return is -lag_ms, and a test that demands matching signs will fail a
            # CORRECT estimator. The magnitudes were exact to 0.00000 throughout, which is what
            # showed this was a convention mismatch rather than a measurement error. Expect -_pl.
            _want = -_pl
            _sign_ok = (_got == 0 and _want == 0) or ((_got > 0) == (_want > 0))
            _mag_ok = abs(_got - _want) <= 4.0
            lag_rows.append((_f0, _pl, _got, _rl.get("dominant_hz"), _sign_ok and _mag_ok))
            lag_ok = lag_ok and _sign_ok and _mag_ok
    _worst = max((abs(g - (-pl)) for _, pl, g, _d, _o in lag_rows if g is not None),
                 default=float("nan"))
    rows.append(("T8 planted lag recovered (expect -lag_ms), <=4ms, 13/16 Hz", _worst, 0.0, 4.0,
                 "PASS" if lag_ok else "FAIL",
                 " ".join("%+.0f->%s" % (pl, ("%+.0f" % g) if g is not None else "None")
                          for _f, pl, g, _d, _o in lag_rows)))
    state["ok"] = state["ok"] and lag_ok

    # ------------------------------------------------------------------ T9 / T10
    # ADDED 2026-09-16. `md_delay_preference` SCORED THE MODEL BEFORE IT WAS PROVEN, which is
    # exactly what step 1 forbids. Its LAG-MEDIAN half delegates to md_spike_field_lag_xcorr_ms and
    # is covered by T8, but the two quantities the item-1 claim actually rests on were untested:
    #   `frac_units_leading` - the headline "100% of our MD units lead, the mouse has 45.0%"
    #   `frac_units_delay_preferring` - the delay-preferring subpopulation, 13.3% on the lock
    # The specific risk on the fraction is SATURATION. Every unit here sees the SAME field with the
    # SAME planted lag, so a per-unit argmax may agree almost always for trivial reasons, and 100%
    # would be an expected property of the estimator rather than a fact about the model. A MIXED
    # population is the only thing that separates those two readings.
    #
    # T9: splice the unit axes of two dumps with opposite planted lags, same seed so the field and
    # the phases are identical and ONLY the shift differs. A working estimator returns about 0.50.
    # Saturation returns ~1.00 or ~0.00 and disqualifies the fraction from scoring item 1.
    # mu=0 deliberately: the estimator returns a PHASE offset, which equals the lag only at mu=0.
    _mixkw = dict(kappa=1.0, f0=16.0, n_units=40, n_trials=150, spikes_per_unit_trial=8, mu=0.0)
    zlead = synth_locked_dump(lag_ms=-12.0, seed=70, **_mixkw)   # T8: -lag_ms, so this LEADS
    zlagg = synth_locked_dump(lag_ms=+12.0, seed=70, **_mixkw)
    zmix = dict(zlead)
    zmix["spike_md1"] = _np.concatenate([zlead["spike_md1"], zlagg["spike_md1"]], axis=2)
    _rmix = md_spike_field_lag_xcorr_ms(zmix, band="beta", window="all", spike_key="spike_md1",
                                        lfp_key="lfp_e", n_trials=150)
    _fmix = _rmix.get("frac_positive")
    ok9 = _fmix is not None and abs(_fmix - 0.5) <= 0.15
    rows.append(("T9 frac_units_leading recovers a 50/50 mixed population", _fmix, 0.5, 0.15,
                 "PASS" if ok9 else "FAIL",
                 "40 units planted leading + 40 lagging on one field; saturation would read ~1.0; "
                 "n_units_used %s" % _rmix.get("n_units_used")))
    state["ok"] = state["ok"] and ok9

    # T10: plant a delay preference in a KNOWN fraction of units and recover that fraction.
    # 18 of 60 units fire 3x faster in the delay than the cue, so their MI = (3-1)/(3+1) = +0.5,
    # well above the 0.2 threshold; the other 42 are flat at MI 0. Truth = 0.300 exactly.
    # This also proves the unequal window lengths (cue 40 frames, delay 30) are divided out: if the
    # measure used COUNTS instead of RATES, the flat units would read MI = -0.143 and the preferring
    # units +0.385, and the fraction would still be 0.30, so the extra check is the MEDIAN, which
    # must sit at 0.0 and would sit at -0.143 for a count-based measure.
    _Tt, _Bt, _Nt = 820, 150, 60
    _sub10, _cue10, _dly10 = 10, (2, 42), (42, 72)
    _rng10 = _np.random.default_rng(71)
    _spk10 = _np.zeros((_Tt, _Bt, _Nt), dtype=_np.float32)
    _npref = 18
    for _u in range(_Nt):
        _cr, _dr = 0.02, (0.06 if _u < _npref else 0.02)
        _spk10[_cue10[0] * _sub10:_cue10[1] * _sub10, :, _u] = (
            _rng10.random(((_cue10[1] - _cue10[0]) * _sub10, _Bt)) < _cr)
        _spk10[_dly10[0] * _sub10:_dly10[1] * _sub10, :, _u] = (
            _rng10.random(((_dly10[1] - _dly10[0]) * _sub10, _Bt)) < _dr)
    z10 = {"spike_md1": _spk10, "lfp_e": zlead["lfp_e"], "fs_substep_hz": _np.array([500.0]),
           "epoch_cue_stimulus_on": _np.array([2]), "epoch_cue_stimulus_off": _np.array([42]),
           "epoch_stimulus_on": _np.array([72]), "epoch_response_off": _np.array([82])}
    _r10 = md_delay_preference(z10, spike_key="spike_md1", lfp_key="lfp_e", n_trials=_Bt)
    _got10 = _r10["rate"]["frac_units_delay_preferring"]
    _med10 = _r10["rate"]["median_mi"]
    ok10 = (_got10 is not None and abs(_got10 - 0.30) <= 0.05
            and _med10 is not None and abs(_med10) <= 0.05)
    rows.append(("T10 MI recovers a planted 30% delay-preferring fraction", _got10, 0.30, 0.05,
                 "PASS" if ok10 else "FAIL",
                 "18/60 units at 3x delay rate; median MI %.4f must be ~0 (a COUNT-based "
                 "measure would read -0.143)" % (_med10 if _med10 is not None else float("nan"))))
    state["ok"] = state["ok"] and ok10

    # --------------------------------------------------------------- T11 / T12 / T13
    # ADDED 2026-09-16 by the step-1 COVERAGE AUDIT: step 1 is "every measure that scores the model
    # has a planted test", not "tests exist". `md_locking_increase_at_choice` is called by
    # canon_verdict and by collect_all_requirements, it is Parnaudeau's actual headline quantity
    # (17/40 = 42.5% saline vs 2/33 = 6.1% under MD inhibition), and it is the candidate measure the
    # user's notes name for REQUIRED ITEM 2. It had never been shown to recover a planted rise.
    #
    # TOLERANCES ARE FIXED FROM THEORY AND FROM A MEASURED SEED SPREAD, BEFORE SCORING.
    # T11 truth is 0.300 planted, but the 70% unchanged units contribute their own one-sided false
    # positives at 0.05, so the EXPECTED reading is 0.30 + 0.05*0.70 = 0.335, not 0.300. Quoting
    # 0.300 as the target would make a correctly working measure look biased high. Measured over 6
    # seeds: 0.3361 +- 0.0386, which is the theory value. Tolerance 0.12 is about 3 seed-sd.
    # T12/T13 null floor measured over the same 6 seeds: 0.0583 +- 0.0376 and 0.0611 +- 0.0328.
    _lk = dict(f0=20.0, n_units=60, n_trials=100, seed=80)
    _zrise = synth_window_locking_dump(n_changed=18, spikes_sample=2, spikes_choice=2, **_lk)
    _rrise = md_locking_increase_at_choice(_zrise, band="beta", n_trials=100, n_perm=300)
    _fr = _rrise["frac_increase"]
    ok11 = _fr is not None and abs(_fr - 0.335) <= 0.12
    rows.append(("T11 planted 30% locking RISE at choice is recovered", _fr, 0.335, 0.12,
                 "PASS" if ok11 else "FAIL",
                 "18/60 units kappa 0.2->2.0; MRL %.4f -> %.4f; frac_decrease %.4f"
                 % (_rrise["mrl_sample_median"], _rrise["mrl_choice_median"],
                    _rrise["frac_decrease"])))
    state["ok"] = state["ok"] and ok11

    # T12 THE MEASURE MUST NOT MANUFACTURE A RISE. Item 2's whole claim is a rise from sample to
    # choice, so a measure with an upward null bias would produce item 2 out of nothing.
    _znull = synth_window_locking_dump(n_changed=0, spikes_sample=2, spikes_choice=2, **_lk)
    _rnull = md_locking_increase_at_choice(_znull, band="beta", n_trials=100, n_perm=300)
    _fn = _rnull["frac_increase"]
    ok12 = _fn is not None and _fn <= 0.15
    rows.append(("T12 no planted change reads at the false-positive floor", _fn, 0.05, 0.10,
                 "PASS" if ok12 else "FAIL",
                 "identical kappa in both windows; MRL delta %+.4f (must be ~0)"
                 % (_rnull["mrl_choice_median"] - _rnull["mrl_sample_median"])))
    state["ok"] = state["ok"] and ok12

    # T13 THE WINDOW-LENGTH CONFOUND, AND IT IS THE ONE THAT DECIDES WHETHER ITEM 2 IS REAL.
    # The sample window is 40 frames and the choice window is 10, so a real dump holds far fewer
    # spikes at choice. MRL is biased UPWARD at small n by about sqrt(pi)/2/sqrt(n) (T3), so a
    # measure comparing raw MRLs across unequal counts would manufacture a choice-window rise out of
    # the TASK STRUCTURE alone and the item-2 headline would be an artefact. Plant a 4x count
    # asymmetry with NO locking change and require the reading not to move.
    _zcnf = synth_window_locking_dump(n_changed=0, spikes_sample=8, spikes_choice=2, **_lk)
    _rcnf = md_locking_increase_at_choice(_zcnf, band="beta", n_trials=100, n_perm=300)
    _fc = _rcnf["frac_increase"]
    _shift = (_fc - _fn) if (_fc is not None and _fn is not None) else None
    ok13 = _shift is not None and abs(_shift) <= 0.10 and _fc <= 0.15
    rows.append(("T13 a 4x sample:choice COUNT asymmetry does not fake a rise", _shift, 0.0, 0.10,
                 "PASS" if ok13 else "FAIL",
                 "unequal-count null %.4f vs equal-count null %.4f; the permutation re-splits at "
                 "the observed counts, which is what removes the small-n MRL bias" % (_fc, _fn)))
    state["ok"] = state["ok"] and ok13

    # --------------------------------------------------------------- T14
    # ADDED 2026-09-16, step-1 coverage audit. `locking_band_ratio` is called by canon_verdict and
    # carries the mdtau lane's PRE-REGISTERED prediction. It wraps md_spike_to_pfc_field_mrl, which
    # T1-T7 prove, so the estimator is covered; what was NEVER covered is THE RATIO ITSELF.
    #
    # WHY THAT IS THE LOAD-BEARING GAP. _LITERATURE_VALIDITY_AUDIT_20260915.md reduces every dynamics
    # failure of the twin to ONE defect: the SHAPE of the locking spectrum. The mouse is flat
    # (Parnaudeau 2013 Fig 5A saline choice, 1.04 : 1.08 : 1) and our seeds read theta-dominated
    # (s456 8.07 : 3.42 : 1). That entire diagnosis assumes a FLAT TRUTH WOULD READ FLAT. If the
    # instrument had a frequency-dependent gain, a perfectly mouse-like circuit would read
    # theta-dominated and the defect would be ours, not the model's.
    # T4 tests band SPECIFICITY (a beta effect does not leak into theta). It does NOT test band
    # FAIRNESS (equal coupling at different carriers reads equal). Those are different properties and
    # only the second one licenses a ratio.
    # Plant the SAME kappa at a carrier inside each band and require the three readings to agree.
    _fair, _carriers = {}, {"theta": 8.0, "beta": 20.0, "gamma": 50.0}
    for _bn, _f0 in _carriers.items():
        _zf0 = synth_locked_dump(kappa=1.0, f0=_f0, n_units=40, n_trials=120,
                                 spikes_per_unit_trial=6, mu=0.7, seed=90)
        _rf0 = md_spike_to_pfc_field_mrl(_zf0, band=_bn, window="all", n_units=40, n_trials=120,
                                         shuffle_null=True)
        _fair[_bn] = float(_rf0["ppc_excess"] or 0.0)
    _gam = _fair["gamma"] if _fair["gamma"] else 1e-9
    _rt, _rb = _fair["theta"] / _gam, _fair["beta"] / _gam
    _worstfair = max(abs(_rt - 1.0), abs(_rb - 1.0))
    ok14 = _worstfair <= 0.15
    rows.append(("T14 the band ratio is FREQUENCY-FAIR, a flat truth reads flat", _worstfair,
                 0.0, 0.15, "PASS" if ok14 else "FAIL",
                 "equal kappa at 8/20/50 Hz -> %.3f : %.3f : 1; the model reads 8.07 : 3.42 : 1, so "
                 "the instrumental share of that shape is at most %.0f%%" % (_rt, _rb, 100 * _worstfair)))
    state["ok"] = state["ok"] and ok14

    # --------------------------------------------------------------- T15
    # ADDED 2026-09-16, step-1 coverage audit, and this is the measure with the widest blast radius:
    # `mazzoni_weighted_field` is THE field object USER RULING 1 locked for every coupling number, so
    # every locking, lag and band-ratio result reads the model THROUGH it. It had no planted test.
    # It also cannot be tested by the synthetic-dump harness, because it takes a CHECKPOINT and
    # builds the field from that checkpoint's weights.
    #
    # THE TEST IS AN IMPULSE RESPONSE, which is the strongest available: build a tiny checkpoint
    # whose population column sums are set by hand, fire ONE spike, and require the field to equal
    # the analytic Mazzoni kernel placed at the analytically correct sample. Computing the expected
    # trace from the closed form (weight x kernel, shifted) rather than by re-running the same
    # convolution is what makes it a test rather than a restatement. In one shot it proves:
    #   the E/PV/SOM/VIP/MD index layout and the per-population column sums
    #   the one-substep presynaptic roll that every drive term carries
    #   the separate md_loop_delay on the MD term only
    #   the 6 ms AMPA delay, applied to AMPA and NOT to GABA
    #   the SIGN of the GABA term (G is negated, so inhibition ADDS to a rectified field)
    #   Mazzoni's 1.65 GABA weight
    #   CAUSALITY, the property a 2026-09-15 fix had to restore after the field responded 18 ms
    #   before its own input; a lag claim on an acausal field is meaningless
    import os as _os, tempfile as _tf
    try:
        import torch as _t
        _n_rnn, _n_md, _T15, _B15, _t0 = 12, 4, 400, 3, 100
        _fs15, _mdd = 500.0, 5
        _wE, _wPV, _wSOM, _wMD = 2.0, -3.0, -1.0, 1.0
        _W = _np.zeros((_n_rnn + _n_md, _n_rnn + _n_md), dtype=_np.float32)
        _W[0, 0:6] = _wE            # E columns, summed over E rows -> colsum E
        _W[0, 6:8] = _wPV           # PV
        _W[0, 8:10] = _wSOM         # SOM
        _W[0, 10:12] = 0.0          # VIP, zero on the canonical too
        _W[0, 12:16] = _wMD         # MD
        _ck15 = {"hp": {"n_rnn": _n_rnn, "n_md": _n_md, "e_prop": 0.5, "md_loop_delay": _mdd},
                 "model_state_dict": {"weight_hh": _t.from_numpy(_W)}}
        _fh = _tf.NamedTemporaryFile(suffix=".pt", delete=False); _fh.close()
        _t.save(_ck15, _fh.name)

        def _mkz(pop, unit=0):
            zz = {"fs_substep_hz": _np.array([_fs15])}
            for _k, _n in (("e", 6), ("pv", 2), ("som", 2), ("vip", 2), ("md1", 2), ("md2", 2)):
                zz["spike_" + _k] = _np.zeros((_T15, _B15, _n), dtype=_np.uint8)
            zz["spike_" + pop][_t0, 0, unit] = 1
            return zz

        def _biexp15(tr, td, L=40):
            _tt = _np.arange(0, L, 1000.0 / _fs15)
            _h = _np.exp(-_tt / td) - _np.exp(-_tt / tr)
            return _h / _h.sum()

        _dA = int(round(6 * _fs15 / 1000.0))
        _hA, _hG = _biexp15(0.5, 3.0), _biexp15(0.5, 6.0)
        # (pop, amplitude, kernel, total shift in substeps). GABA carries NO 6 ms AMPA delay, and G
        # is negated so a negative PV column sum produces a POSITIVE contribution.
        _arms = [("E   spike", "e",   abs(_wE) * 1.0,          _hA, 1 + _dA),
                 ("PV  spike", "pv",  abs(_wPV) * 1.65,        _hG, 1),
                 ("SOM spike", "som", abs(_wSOM) * 1.65,       _hG, 1),
                 ("MD1 spike", "md1", abs(_wMD) * 1.0,         _hA, 1 + _mdd + _dA)]
        _werr, _wcaus, _det = 0.0, 0.0, []
        for _tag, _pop, _amp, _h, _sh in _arms:
            _got = mazzoni_weighted_field(_mkz(_pop), _fh.name)[:, 0]
            _exp = _np.zeros(_T15)
            _s0 = _t0 + _sh
            _exp[_s0:_s0 + len(_h)] = _amp * _h[:max(0, _T15 - _s0)]
            _pk = max(_amp * _h.max(), 1e-12)
            _werr = max(_werr, float(_np.max(_np.abs(_got - _exp))) / _pk)
            # CAUSALITY, as a RELATIVE bound. The first draft of this test demanded absolute zero
            # before the input and read 2.2e-08, which is 0.2x FLOAT32 EPSILON against a peak of
            # 0.955: the drive terms are cast to float32 by _roll1 and the filter is an FFT
            # convolution, so an absolute zero is unachievable in principle and the 1e-12 bar was
            # mis-specified rather than failed. The bar is now 1e-6 OF THE PEAK, and its power is
            # verified below against the actual 2026-09-15 bug rather than asserted.
            _wcaus = max(_wcaus, float(_np.max(_np.abs(_got[:_s0]))) / _pk)
            _det.append("%s peak %.4f at %d (want %.4f at %d)"
                        % (_tag, _got.max(), int(_np.argmax(_got)), _exp.max(), int(_np.argmax(_exp))))
        # DOES THE CAUSALITY BAR STILL CATCH THE BUG IT EXISTS FOR? Reconstruct the pre-fix
        # behaviour: mode="same" returns full[(L-1)//2:], i.e. the response arrives (len(h)-1)//2 =
        # 9 substeps = 18 ms BEFORE its input. Feed that trace to the same criterion.
        _sh_bug = (len(_hA) - 1) // 2
        _bug = _np.zeros(_T15)
        _s0b = _t0 + 1 + _dA - _sh_bug
        _bug[_s0b:_s0b + len(_hA)] = abs(_wE) * _hA
        _caus_bug = float(_np.max(_np.abs(_bug[:_t0 + 1 + _dA]))) / max(abs(_wE) * _hA.max(), 1e-12)
        _os.unlink(_fh.name)
        _power_ok = _caus_bug > 1e-6                      # the bar must REJECT the acausal trace
        ok15 = _werr <= 1e-5 and _wcaus <= 1e-6 and _power_ok
    except Exception as _e15:
        _werr, _wcaus, _caus_bug, ok15 = float("nan"), float("nan"), float("nan"), False
        _det = ["ERROR " + repr(_e15)[:110]]
    rows.append(("T15 impulse response equals the analytic Mazzoni kernel", _werr, 0.0, 1e-5,
                 "PASS" if ok15 else "FAIL",
                 "pre-input leakage %.1e of peak (bar 1e-6; the 2026-09-15 acausal build scores "
                 "%.3f, so the bar rejects it by ~%.0e); " % (_wcaus, _caus_bug, _caus_bug / 1e-6)
                 + "; ".join(_det)))
    state["ok"] = state["ok"] and ok15

    # --------------------------------------------------------------- T16
    # ADDED 2026-09-16, and it exists because the step-1 coverage audit CAUGHT ITS OWN GAP: T14
    # proves the frequency-fairness PROPERTY but calls md_spike_to_pfc_field_mrl directly and never
    # calls `locking_band_ratio` at all, so the wrapper's own arithmetic was still untested. A
    # wrapper bug (dividing by the wrong band, returning `ppc` where `ppc_excess` was meant, or
    # emitting the vector in the wrong order) would pass T14 and still be wrong.
    #
    # THE ORDER CHECK IS THE LOAD-BEARING HALF. The vector is [theta, beta, gamma] and the model's
    # headline reading of it is "THETA-DOMINATED, 8.07 : 3.42 : 1". If slots 0 and 2 were transposed
    # anywhere in this wrapper that identical printout would mean GAMMA-dominated, and every
    # conclusion drawn from the locking-spectrum shape would invert. Both outer slots are planted.
    #
    # THE THIRD ARM IS A CONTRACT TEST, NOT A FAILURE. The first draft of T16 planted beta only and
    # read `ratio_ppc_excess = None`. That is CORRECT behaviour, not a bug: with nothing planted at
    # gamma the denominator sits at or below zero and `_ratio` refuses to divide rather than print
    # an infinity. It is pinned here because it has a live consequence -> see the note below.
    _bandfail, _bdet = False, []
    for _pb, _pf0, _pi in (("theta", 8.0, 0), ("gamma", 50.0, 2)):
        _zbr = synth_locked_dump(kappa=1.2, f0=_pf0, n_units=40, n_trials=120,
                                 spikes_per_unit_trial=6, mu=0.7, seed=95)
        _rbr = locking_band_ratio(_zbr, window="all", n_units=40, n_trials=120, shuffle_null=True)
        _vec = _rbr.get("ratio_ppc_excess")
        if _vec is None:
            _bandfail = True
            _bdet.append("%s planted -> ratio None (denominator non-positive)" % _pb)
            continue
        # (a) ARITHMETIC: the vector must BE the per-band excess divided by gamma's, exactly.
        _man = [_rbr[_b]["ppc_excess"] / _rbr["gamma"]["ppc_excess"] for _b in ("theta", "beta", "gamma")]
        _arith = max(abs(_vec[_i] - _man[_i]) for _i in range(3))
        # (b) ORDER: the planted band must land in its own slot, by a wide margin.
        _dom = int(_np.argmax(_vec))
        _margin = _vec[_pi] / max(max(_vec[_j] for _j in range(3) if _j != _pi), 1e-12)
        _okb = (_arith <= 1e-12) and (_dom == _pi) and (_margin > 5.0)
        _bandfail = _bandfail or not _okb
        _bdet.append("%s -> slot %d (want %d) margin %.0fx arith %.0e" % (_pb, _dom, _pi, _margin, _arith))
    # (c) CONTRACT: a non-positive gamma denominator must yield None, never an inf or a sign-flipped
    # ratio. Planting beta alone leaves gamma at the noise floor and exercises exactly that path.
    _zb1 = synth_locked_dump(kappa=1.2, f0=20.0, n_units=40, n_trials=120,
                             spikes_per_unit_trial=6, mu=0.7, seed=95)
    _rb1 = locking_band_ratio(_zb1, window="all", n_units=40, n_trials=120, shuffle_null=True)
    _gx = _rb1["gamma"]["ppc_excess"]
    _contract = (_rb1.get("ratio_ppc_excess") is None) if (_gx is None or _gx <= 0) else True
    _bandfail = _bandfail or not _contract
    _bdet.append("beta-only -> gamma excess %.5f, ratio %s (contract: None when denominator <= 0)"
                 % (_gx if _gx is not None else float("nan"),
                    "None" if _rb1.get("ratio_ppc_excess") is None else "value"))
    rows.append(("T16 locking_band_ratio: slot order, exact arithmetic, None contract", None, None,
                 None, "PASS" if not _bandfail else "FAIL", "; ".join(_bdet)))
    state["ok"] = state["ok"] and not _bandfail

    # --------------------------------------------------------------- T17 / T18
    # ADDED 2026-09-16 after the figures lane measured 65.8% where this lane measured 100% ON THE
    # SAME MODEL, with a different estimator, and correctly pointed out that neither of us had run a
    # null. Two implementations disagreeing by 34 points means at least one is wrong, and a planted
    # ground truth is the only thing that can say which.
    #
    # T17 IS THE ADJUDICATING TEST AND IT IS STRONGER THAN T9. T9 plants a BIMODAL +-12 ms split,
    # which proves the estimator does not saturate. It does NOT prove it recovers the WIDTH of a
    # distribution, and width is exactly what the dispute is about: both lanes agree the median lag
    # is positive, they disagree on what fraction of units sit above zero. Plant a CONTINUOUS spread
    # (discretised Gaussian, mean +8 ms, sd 14 ms, every value inside the half-period cap at 13 Hz)
    # and require the fraction back.
    #   MEASURED, 3 seeds, this estimator:            0.7143 / 0.7143 / 0.7143  (truth 0.7143)
    #   MEASURED, full-range +-60 ms argmax|cc|:      0.7286 / 0.5571 / 0.6000, median +28/+6/+25
    #                                                 against a true median of +4 ms
    # The full-range variant is biased toward 0.5 and its median is unstable, which is the CYCLE
    # ALIASING already documented in md_spike_field_lag_xcorr_ms: at max_lag_ms=60 the +1-cycle alias
    # sits at 0.996 of the true peak so the per-unit argmax becomes a coin flip. Taking argmax of
    # |cc| rather than cc makes it strictly worse, because the half-period TROUGH becomes a
    # legitimate competitor to the true peak.
    _TG, _NU = [-20, -12, -4, 4, 12, 20, 28], [2, 6, 12, 16, 16, 12, 6]
    _truth17 = sum(_n for _t, _n in zip(_TG, _NU) if _t > 0) / float(sum(_NU))
    _parts, _base = [], None
    for _t, _n in zip(_TG, _NU):
        # lag_ms=-t reads as +t (T8 convention); same seed so every part shares one field
        _d = synth_locked_dump(kappa=1.0, f0=13.0, n_units=_n, n_trials=150,
                               spikes_per_unit_trial=10, mu=0.0, lag_ms=-float(_t), seed=300)
        _parts.append(_d["spike_md1"]); _base = _d
    _z17 = dict(_base); _z17["spike_md1"] = _np.concatenate(_parts, axis=2)
    _r17 = md_spike_field_lag_xcorr_ms(_z17, band="beta", window="all", spike_key="spike_md1",
                                       lfp_key="lfp_e", n_trials=150)
    _f17 = _r17.get("frac_positive")
    ok17 = _f17 is not None and abs(_f17 - _truth17) <= 0.08
    rows.append(("T17 a CONTINUOUS spread of per-unit lags is recovered", _f17, _truth17, 0.08,
                 "PASS" if ok17 else "FAIL",
                 "70 units, Gaussian(+8,14) discretised; median %+.1f ms (truth +4.0); a full-range "
                 "+-60 ms argmax|cc| variant reads 0.63 +- 0.09 on the same data"
                 % _r17["median_lag_ms"]))
    state["ok"] = state["ok"] and ok17

    # T18 THE NULL THE FIGURES LANE ASKED FOR, AND IT FOUND A REAL DEFECT IN THE STATISTIC.
    # With locking planted but the TRUE LAG SET TO ZERO, `frac_positive` reads 0.029, not 0.50.
    # That is NOT a bias in the lag estimate: the median is +0.00 ms and 95% OF UNITS READ EXACTLY
    # 0.0 ms, correctly. It is that `frac_positive` is a STRICT inequality (L > 0) on a quantity
    # discretised to one substep, so a true lag of zero puts a large ATOM exactly on the boundary and
    # the fraction collapses. CONSEQUENCE, and it is a reporting rule, not a code change:
    # **`frac_units_leading` is only interpretable when the lag is resolvably away from zero.** Near
    # zero it reports the tie-breaking convention rather than the circuit. Quote frac_at_zero beside
    # it. With NO locking at all the fraction is unbiased (0.5125 +- 0.0905 over 6 seeds), so the
    # defect is specific to the zero-lag boundary, not general.
    _z18 = synth_locked_dump(kappa=1.0, f0=16.0, n_units=40, n_trials=120,
                             spikes_per_unit_trial=8, mu=0.0, lag_ms=0.0, seed=200)
    _r18 = md_spike_field_lag_xcorr_ms(_z18, band="beta", window="all", spike_key="spike_md1",
                                       lfp_key="lfp_e", n_trials=120)
    _L18 = _np.asarray(_r18["per_unit_lag_ms"], dtype=float)
    _atzero = float((_L18 == 0).mean())
    ok18 = abs(_r18["median_lag_ms"]) <= 2.0 and _atzero >= 0.5
    rows.append(("T18 at TRUE lag zero the median is 0 and the atom is visible", _atzero, 1.0, 0.5,
                 "PASS" if ok18 else "FAIL",
                 "median %+.2f ms, frac_at_exactly_zero %.3f, frac_positive %.3f -> frac_positive is "
                 "NOT interpretable near zero lag; report the zero atom with it"
                 % (_r18["median_lag_ms"], _atzero, _r18["frac_positive"])))
    state["ok"] = state["ok"] and ok18

    # --------------------------------------------------------------- T19 / T20 / T21
    # ADDED 2026-09-16, BEFORE this estimator was allowed to touch the model, which is the discipline
    # I broke with md_delay_preference (34.72) and the figures lane explicitly cautioned about here.
    # `md_spike_field_group_delay_ms` is the identifiable replacement for the argmax lag retracted in
    # 34.76. It needs `synth_broadband_delay_dump`, because a single-carrier dump has power at one
    # frequency and a slope across frequency is undefined there.
    #
    # T19 PURE DELAY RECOVERY, MAGNITUDE AND SIGN. The sign was WRONG on the first draft: scipy's
    # csd(x, y) uses conj(X)*Y, so a lagging spike train gives a NEGATIVE slope, and negating it
    # reported a lag as a lead. Planted "+40 ms spikes lag" came back +39.90 under a docstring
    # promising positive = lead. Exact magnitudes with a uniform sign flip is a CONVENTION error, the
    # same signature as T8, and it is caught only by planting a known sign.
    _gd_rows, _gd_worst, _gd_ok = [], 0.0, True
    for _pd in (-40.0, -10.0, 10.0, 40.0):
        _zg = synth_broadband_delay_dump(delay_ms=_pd, n_units=30, n_trials=100, seed=11)
        _rg = md_spike_field_group_delay_ms(_zg, band=(8.0, 45.0), window="all", n_trials=100)
        if "error" in _rg:
            _gd_ok = False
            _gd_rows.append("%+.0f->ERR" % _pd)
            continue
        _want = -_pd                      # generator plants LAG, estimator reports LEAD
        _err = abs(_rg["group_delay_ms"] - _want)
        _gd_worst = max(_gd_worst, _err)
        _gd_ok = _gd_ok and _err <= 1.5 and _rg["df_consistent"] is True
        _gd_rows.append("%+.0f->%+.1f" % (_want, _rg["group_delay_ms"]))
    rows.append(("T19 group delay recovers a planted PURE DELAY, sign and <=1.5ms",
                 _gd_worst, 0.0, 1.5, "PASS" if _gd_ok else "FAIL",
                 "broadband coupled field; " + " ".join(_gd_rows)
                 + "; all must also report df_consistent"))
    state["ok"] = state["ok"] and _gd_ok

    # T20 ZERO DELAY. The xcorr fraction was DEGENERATE at zero (T18: 95% of units on the boundary).
    # A slope estimator has no boundary atom, so zero must read zero. The r2 collapsing here is
    # CORRECT and is worth seeing: with no delay there is no slope to fit.
    _z20 = synth_broadband_delay_dump(delay_ms=0.0, n_units=30, n_trials=100, seed=11)
    _r20 = md_spike_field_group_delay_ms(_z20, band=(8.0, 45.0), window="all", n_trials=100)
    _g20 = _r20.get("group_delay_ms")
    ok20 = _g20 is not None and abs(_g20) <= 1.5
    rows.append(("T20 group delay at a planted ZERO reads zero", _g20, 0.0, 1.5,
                 "PASS" if ok20 else "FAIL",
                 "r2 %.3f (LOW is correct at zero delay: there is no slope); no boundary atom, "
                 "unlike frac_positive in T18" % _r20.get("r2", float("nan"))))
    state["ok"] = state["ok"] and ok20

    # T21 THE UNWRAP GUARD, AND ITS POWER IS VERIFIED RATHER THAN ASSERTED.
    # Group delay escapes the 1/f0 cycle ambiguity but moves the k-problem into the UNWRAP, which is
    # exactly what the figures lane warned. No single-resolution test can catch a failed unwrap,
    # because np.unwrap forces every adjacent difference below pi by construction. The true delay
    # cannot depend on df, so the guard refits at half the segment length. A planted 250 ms sits
    # outside the coarse range and is recovered as -15.17 ms, wrong by 235 ms, and MUST be flagged.
    _z21 = synth_broadband_delay_dump(delay_ms=250.0, n_units=30, n_trials=100, seed=11)
    _r21 = md_spike_field_group_delay_ms(_z21, band=(8.0, 45.0), window="all", n_trials=100)
    _bad_flagged = (("error" in _r21) or (_r21.get("unwrap_safe") is False))
    _z21c = synth_broadband_delay_dump(delay_ms=-20.0, n_units=30, n_trials=100, seed=11)
    _r21c = md_spike_field_group_delay_ms(_z21c, band=(8.0, 45.0), window="all", n_trials=100)
    _good_kept = (_r21c.get("unwrap_safe") is True)
    ok21 = _bad_flagged and _good_kept
    rows.append(("T21 the unwrap guard flags a wrapped delay and keeps a good one", None, None, None,
                 "PASS" if ok21 else "FAIL",
                 "planted 250 ms -> %s, flagged unsafe %s; control -20 ms -> %+.2f, kept safe %s"
                 % (("%+.2f" % _r21["group_delay_ms"]) if "error" not in _r21 else "ERROR",
                    _bad_flagged, _r21c.get("group_delay_ms", float("nan")), _good_kept)))
    state["ok"] = state["ok"] and ok21

    # --------------------------------------------------------------- T22 / T23 / T24
    # ADDED 2026-09-16. `separation_auc` IS REQUIRED ITEM 2's SCORING STATISTIC and it had no planted
    # test anywhere, because until today it did not live in this file at all: it was duplicated in
    # three figure renderers and canonically in `marker_rank_deployable.py` ON THE GPU HOST. The
    # retrain target "separation >= 0.65 on three seeds" is stated against it.
    #
    # T22 THE DEGENERATE CASES, AND THE FIRST ONE IS A BUG THAT ALREADY HAPPENED. The matrix records
    # "AUC by argsort-of-argsort assigns ARBITRARY ranks to tied values: a constant column read 0.990
    # instead of 0.500". An all-ties input is therefore planted explicitly.
    _con = _np.ones(50)
    _auc_tie = separation_auc(_con, _con.copy())
    _auc_hi = separation_auc(_np.arange(50.0), _np.arange(50.0) + 100.0)
    _auc_lo = separation_auc(_np.arange(50.0) + 100.0, _np.arange(50.0))
    ok22 = (abs(_auc_tie - 0.5) <= 1e-9 and abs(_auc_hi - 1.0) <= 1e-9
            and abs(_auc_lo - 0.0) <= 1e-9)
    rows.append(("T22 separation_auc: all-ties reads 0.5, not 0.99", _auc_tie, 0.5, 1e-9,
                 "PASS" if ok22 else "FAIL",
                 "constant column %.4f (the recorded bug read 0.990); perfect %.4f; reversed %.4f"
                 % (_auc_tie, _auc_hi, _auc_lo)))
    state["ok"] = state["ok"] and ok22

    # T23 ANALYTIC RECOVERY. For two unit-variance normals separated by d, the TRUE AUC is
    # Phi(d/sqrt(2)) exactly. At d=1 that is 0.760250. This is a closed-form target, not a
    # plausible-looking number.
    _rng23 = _np.random.default_rng(23)
    _h23 = _rng23.standard_normal(4000)
    _f23 = _rng23.standard_normal(4000) + 1.0
    _truth23 = 0.7602499389065233            # Phi(1/sqrt(2))
    _got23 = separation_auc(_h23, _f23)
    ok23 = abs(_got23 - _truth23) <= 0.02
    rows.append(("T23 separation_auc recovers the analytic Phi(d/sqrt2)", _got23, _truth23, 0.02,
                 "PASS" if ok23 else "FAIL",
                 "planted d=1.0 on n=4000 per arm; closed form 0.760250"))
    state["ok"] = state["ok"] and ok23

    # T24 PARITY AGAINST AN INDEPENDENT IMPLEMENTATION, plus the bootstrap the Q2 bar is stated on.
    # Parity is checked against scipy's mannwhitneyu rather than against my own restatement, because
    # a port verified against itself proves nothing. The CI legs matter because Q2 PASSES on a LOWER
    # BOUND, not a point estimate: a recorded point estimate of 0.634-0.664 cannot clear a 0.65 bar
    # stated on a lower bound, and that distinction is the whole verdict.
    try:
        from scipy.stats import mannwhitneyu as _mwu
        _u = _mwu(_f23, _h23, alternative="greater").statistic
        _par = abs(_got23 - float(_u) / (_f23.size * _h23.size))
    except Exception:
        _par = float("nan")
    _ci_sig = separation_auc_ci(_h23, _f23, n_boot=400, rng_seed=1)
    _hn = _rng23.standard_normal(600)
    _fn = _rng23.standard_normal(600)
    _ci_null = separation_auc_ci(_hn, _fn, n_boot=400, rng_seed=2)
    ok24 = (_par == _par and _par <= 1e-9
            and _ci_sig["lo"] > 0.5                      # a real effect clears chance
            and _ci_null["lo"] <= 0.5 <= _ci_null["hi"])  # the null CI covers chance
    rows.append(("T24 AUC parity with scipy + bootstrap CI behaves", _par, 0.0, 1e-9,
                 "PASS" if ok24 else "FAIL",
                 "parity %.2e; planted CI [%.4f, %.4f] lo>0.5; null CI [%.4f, %.4f] covers 0.5"
                 % (_par, _ci_sig["lo"], _ci_sig["hi"], _ci_null["lo"], _ci_null["hi"])))
    state["ok"] = state["ok"] and ok24

    # --------------------------------------------------------------- T25 / T26 / T27
    # ADDED 2026-09-16. `md_locking_sliding` is REQUIRED ITEM 2's DEVICE READ and had no planted test.
    #
    # WHICH GENERATOR IS VALID IS ITSELF A FINDING, and it cost a wrong first reading. This measure's
    # null is "the field from a DIFFERENT trial, same window". On `synth_locked_dump` every trial
    # carries the SAME fixed frequency, so swapping trials rotates every phase by a CONSTANT, and MRL
    # is rotation-invariant. The null therefore cannot destroy the locking it is meant to destroy.
    # MEASURED on a planted kappa=1.0: raw 0.4566, shuffled 0.4578, excess -0.0012, i.e. ZERO excess
    # in the presence of strong real locking. That is the same mathematical degeneracy that
    # disqualified md_spike_field_lag_ms (MRL invariant to a uniform phase rotation), reappearing in
    # a NULL rather than in an estimator.
    # On the BROADBAND generator a different trial has a different phase trajectory, so the null bites.
    # A PURE-SINUSOID HARNESS SILENTLY DISABLES ANY TRIAL-SHUFFLE NULL: the instrument is fine and the
    # harness was wrong. Carried as a caveat for real data too, since the more narrowband and
    # stationary a model's field, the more a trial-shuffle null under-estimates coupling.
    _zc = synth_broadband_delay_dump(delay_ms=0.0, n_units=30, n_trials=100, gain=3.0, seed=7)
    _z0 = synth_broadband_delay_dump(delay_ms=0.0, n_units=30, n_trials=100, gain=0.0, seed=7)
    _rc = md_locking_sliding(_zc, band="beta", n_trials=100)
    _r0 = md_locking_sliding(_z0, band="beta", n_trials=100)
    _ec, _e0 = float(_np.nanmean(_rc["excess"])), float(_np.nanmean(_r0["excess"]))
    ok25 = _ec >= 0.05 and abs(_e0) <= 0.02
    rows.append(("T25 md_locking_sliding: planted coupling in, none out", _ec, None, None,
                 "PASS" if ok25 else "FAIL",
                 "coupled excess %.4f vs uncoupled %.4f; on a PURE SINUSOID the same call reads "
                 "-0.0012 because the trial-shuffle null is degenerate there" % (_ec, _e0)))
    state["ok"] = state["ok"] and ok25

    # T26 BLANKING-LEGALITY, which Q2 REQUIRES: the read is taken WHILE STIMULATING, so it must
    # survive blanking. Drop 4 ms in every 10 ms = 40% sample loss, the exact protocol the ledger
    # records ("moves separations by 0.01-0.06 and changes no verdict").
    _rb = md_locking_sliding(_zc, band="beta", n_trials=100, blank_hz=100.0, blank_ms=4.0)
    _eb = float(_np.nanmean(_rb["excess"]))
    _shift = abs(_eb - _ec)
    ok26 = _shift <= 0.06 and _eb >= 0.05
    rows.append(("T26 survives 40% blanking, verdict unchanged", _shift, 0.0, 0.06,
                 "PASS" if ok26 else "FAIL",
                 "excess %.4f -> %.4f under 4ms/10ms blanking (blank_frac %.3f); still above the "
                 "0.05 detection floor" % (_ec, _eb, _rb.get("blank_frac", float("nan")))))
    state["ok"] = state["ok"] and ok26

    # T27 RATE CONTROL. The fault LOWERS MD rate, and PPC variance grows as counts fall, so an
    # unmatched statistic is a disguised rate read (USER ruling 3). `thin_p` exists to match the
    # budget. Thinning to 43.5% of spikes must NOT manufacture or destroy the coupling.
    _rt = md_locking_sliding(_zc, band="beta", n_trials=100, thin_p=0.435)
    _et = float(_np.nanmean(_rt["excess"]))
    ok27 = abs(_et - _ec) <= 0.08 and _et >= 0.03
    rows.append(("T27 thinning to 43.5% of spikes preserves the read", abs(_et - _ec), 0.0, 0.08,
                 "PASS" if ok27 else "FAIL",
                 "excess %.4f -> %.4f at thin_p 0.435; a rate-driven statistic would collapse"
                 % (_ec, _et)))
    state["ok"] = state["ok"] and ok27

    z4 = synth_locked_dump(kappa=1.2, f0=20.0, seed=4)
    band_px = {}
    for bnd in ("theta", "beta", "gamma"):
        rr = md_spike_to_pfc_field_mrl(z4, band=bnd, window="all", n_units=40, n_trials=120,
                                       lfp_key="lfp_e", shuffle_null=True)
        band_px[bnd] = float(rr["ppc_excess"] or 0.0)
    leak = max(abs(band_px["theta"]), abs(band_px["gamma"])) / max(abs(band_px["beta"]), 1e-9)
    band_ok = leak <= 0.20
    rows.append(("T4 out-of-band leakage", leak, 0.0, 0.20, "PASS" if band_ok else "FAIL",
                 "PPCx theta %.5f beta %.5f gamma %.5f"
                 % (band_px["theta"], band_px["beta"], band_px["gamma"])))
    state["ok"] = state["ok"] and band_ok

    if verbose:
        print("INSTRUMENT SELF-TEST. Tolerances fixed before the run; none may be widened after.")
        print("%-42s %12s %10s %8s  %s" % ("test", "got", "want", "tol", "verdict"))
        for n, g, w, t, v, note in rows:
            print("%-42s %12s %10s %8s  %-4s  %s"   # [FIX 2026-10-06 dbs] T16/T21 carry got=None; print '-'
                  % (n, ("%.5f" % g) if g is not None else "-", ("%.5f" % w) if w is not None else "-",
                     ("%.2f" % t) if t is not None else "-", v, note))
        print("")
        print("OVERALL: %s" % ("ALL INSTRUMENTS PROVEN" if state["ok"]
                               else "AT LEAST ONE INSTRUMENT IS DISQUALIFIED"))
    return state["ok"], rows


REQUIREMENTS = [
    # (key, label, lo, hi, tier)  tier: 'A'=blocking, 'A1'=anti-degeneracy, 'B'=descriptive, 'M'=mouse
    ("noise_corr",      "G1 clean noise corr",        0.01,  0.10,  "A"),
    ("fr_e",            "G2 PFC-E rate Hz",           4.0,   8.0,   "A"),
    ("fr_pv",           "G2 PV rate Hz",              15.0,  40.0,  "A"),
    ("fr_som",          "G2 SOM rate Hz",             1.0,   10.0,  "A"),
    ("fr_vip",          "G2 VIP rate Hz",             2.0,   15.0,  "A"),
    ("fr_md1",          "G2 MD1 rate Hz",             2.0,   15.0,  "A"),
    ("fr_md2",          "G2 MD2 rate Hz",             2.0,   15.0,  "A"),
    ("fooof_md1_r2",    "G3 MD1 FOOOF r2",            0.90,  1.01,  "A"),
    ("fooof_md1_exp",   "G3 MD1 aperiodic exponent",  0.0,   2.0,   "A"),
    ("cv2",             "G4 CV2",                     0.8,   1.1,   "A"),
    ("cv2_estimable",   "A1 CV2 estimable fraction",  0.50,  1.01,  "A1"),
    ("silent_e_frac",   "A1/B silent E fraction",     0.0,   0.05,  "A1"),
    ("pop_rate_cv",     "A1/B population-rate CV",    0.0,   1.05,  "A1"),
    ("chi",             "B chi synchrony",            0.0,   0.10,  "B"),
    ("isicv_pv",        "B ISI-CV PV",                1.4,   2.1,   "B"),
    ("isicv_som",       "B ISI-CV SOM",               1.0,   1.36,  "B"),
    ("isicv_vip",       "B ISI-CV VIP",               0.8,   1.2,   "B"),
    # [2026-09-09] DERIVED, not printed: 0.120 sample / 0.130 choice are a FIGURE-PANEL extraction from
    # Parnaudeau Fig 5A (y-axis 0.10-0.15); the paper's text layer prints no absolute MRL. Band kept wide
    # for that reason. Tag any prose use as DERIVED, never as a quoted value.
    ("beta_mrl",        "M beta MRL (DERIVED from Fig 5A)", 0.10, 0.17,  "M"),
    # [2026-09-08] the collector had one fraction and it was the WRONG quantity for the 0.425
    # anchor. Two rows now: sig.-locked fraction (mouse trained anchor 61/69 = 0.88, band left
    # as it was, USER to re-key) and the Parnaudeau increase-at-choice fraction (17/40 = 0.425).
    # [2026-09-09] RE-KEYED. This row inherited the 0.30-0.55 band from the 0.425 increase-at-choice
    # anchor, which is a DIFFERENT quantity. Its own anchor is the TRAINED-animal significantly-locked
    # fraction, 61/69 = 0.88 (against 15/59 = 0.25 while exploring), so the band is now set from that.
    ("beta_frac_locked","M frac sig. beta-locked (trained 0.88)", 0.70, 0.95, "M"),
    ("beta_frac_increase_choice", "M frac units +beta lock at choice", 0.30, 0.55, "M"),
    # [2026-09-08] Parnaudeau's +20 ms is a per-unit SPIKE-to-FIELD shift lag (Siapas 2005), not a
    # field-field cross-correlation lag. The anchored row is the spike-field one; the field-field
    # row is kept (band untouched, USER to re-key) and labelled for what it is.
    ("lag_spikefield_beta_ms", "M MD-leads-PFC spike-field lag ms", 14.0, 26.0, "M"),
    ("lag_beta_ms",     "M field-field xcorr lag ms (no anchor)", 14.0,  26.0,  "M"),
    ("theta_mrl",       "M theta MRL",                0.09,  0.18,  "M"),
    # AMPLITUDE (field-field magnitude) COHERENCE, read from the Parnaudeau PDF Fig 6A directly
    # (2026-09-08). Y-axis "Coherence" 0-1, MD vs mPFC LFP, trained/late training, saline.
    # Low band peaks near 0.8 at 0-5 Hz; beta and above settle at roughly 0.35-0.45 late,
    # 0.25-0.30 early. THESE ARE FIGURE-AXIS READS, so the bands below are deliberately wide.
    ("amp_coh_theta",   "M amplitude coh 6-14 (F6A)", 0.30,  0.60,  "M"),
    ("amp_coh_beta",    "M amplitude coh 15-30 (F6A)",0.25,  0.50,  "M"),
    ("phase_coh_beta",  "M phase coh 15-30",          0.05,  0.35,  "M"),
    # [2026-09-09] the last three rows of _CANONICAL_VALIDATION_MATRIX.md that had no collector entry
    ("gamma_mrl",       "M gamma MRL 40-60 (Fig 5A)", 0.09,  0.16,  "M"),
    ("within_over_across", "B within/across locking ratio (MRL, biased)", 2.0, 9.0, "B"),
    ("within_over_across_ppc", "B within/across ratio (PPC, SCORE THIS)", 2.0, 9.0, "B"),
    ("gamma_frac_locked", "M gamma frac locked (0.05 = chance)", 0.30, 1.01, "M"),
    ("ffi_E_to_PV_ms",  "B FFI E->PV delay ms (Delevich)", 2.0, 9.0, "B"),
    ("beta_frac_increase_at_choice", "M frac INCREASING at choice", 0.30, 0.55, "M"),
]

# Parnaudeau et al. 2013 Neuron 77:1151-1162, read from the PDF 2026-09-08 (pages 1155-1157).
# Mouse, awake, T-maze DNMS. These are the load-bearing cross-region anchors.
PARNAUDEAU_2013 = {
    "phase_locking_MRL": {                    # Fig 5A, y-axis 0.10-0.15
        "theta_4_12":  {"sample": 0.130, "choice": 0.130, "change": "none"},
        "beta_13_30":  {"sample": 0.120, "choice": 0.130, "change": "+p<0.01 paired t",
                        "group_x_taskphase": "p<0.05 repeated ANOVA"},
        "gamma_40_60": {"sample": 0.120, "choice": 0.122, "change": "none"},
        "n_cells": {"saline": 40, "cno": 33},
    },
    "frac_units_increasing_beta_locking_at_choice": {
        "saline": 17/40, "cno": 2/33,          # 42.5% vs 6.1%
        "odds_ratio": 0.09, "p": "<0.001",
        "saline_no_change": 18/40, "saline_decrease": 4/40,
        "cno_no_change": 27/33, "cno_no_change_OR": 5.5, "cno_no_change_p": "<0.01",
    },
    "md_leads_mpfc_beta_ms": {"mean": 20.0, "sem": 1.4, "n": 76,
                              "test": "Wilcoxon signed-rank p<0.05"},
    "beta_locked_fraction_trained_vs_exploring": {
        "trained": 61/69, "exploring": 15/59,   # 88% vs 25%
        "odds_ratio": 22.37, "p": "<0.001"},
    "amplitude_coherence_Fig6A": {             # field-field, MD vs mPFC LFP
        "low_0_5_peak": 0.80, "by_10Hz": 0.38,
        "beta_and_above_late": (0.35, 0.45), "beta_and_above_early": (0.25, 0.30),
        "note": "FIGURE-AXIS READ, approximate; the paper plots spectra, not a table."},
    "normalized_beta_coherence_rise_Fig6B": {"start": 1.0, "trained": 1.30, "cno": 1.20},
    "coherence_vs_choice_accuracy_Fig6C": {"saline_r": 0.30, "saline_p": "<0.05",
                                           "cno_r": 0.407, "cno_p": "<0.001"},
    "power_spectra_MD_and_PFC": "UNCHANGED by CNO (Fig S5D). A power biomarker sees nothing.",
}


def _silent_and_poprate(z, key="spike_e", fs=None):
    """A1: silent-cell fraction and population-rate CV. Neither was being collected."""
    import numpy as _np
    # STREAM OVER TRIALS. A full (820, 12800, 819) float32 load is 32 GB and dies; the whole
    # array is never needed at once because both statistics are sums over trials.
    s = z[key]
    T, B, N = s.shape
    step = max(1, min(256, B))
    per_cell = _np.zeros(N, dtype=_np.float64)
    pop_sum = _np.zeros(T, dtype=_np.float64)
    for i in range(0, B, step):
        blk = _np.asarray(s[:, i:i + step, :], dtype=_np.float32)
        per_cell += blk.sum(axis=(0, 1))
        pop_sum += blk.sum(axis=2).sum(axis=1)
    silent = float((per_cell == 0).mean())
    pop = pop_sum / float(B)
    cv = float(pop.std() / (pop.mean() + 1e-12))
    return silent, cv


def _isi_cv(z, key, n_cells=150, n_trials=60, rng_seed=0, min_isi=3):
    """B: per-population ISI coefficient of variation, median over cells with enough ISIs."""
    import numpy as _np
    rng = _np.random.default_rng(rng_seed)
    s = z[key]
    T, B, N = s.shape
    cells = rng.choice(N, min(N, n_cells), replace=False)
    trials = rng.choice(B, min(B, n_trials), replace=False)
    out = []
    for c in cells:
        isis = []
        for t in trials:
            idx = _np.nonzero(_np.asarray(s[:, t, c]) > 0)[0]
            if idx.size >= 2:
                isis.append(_np.diff(idx))
        if not isis:
            continue
        v = _np.concatenate(isis)
        if v.size >= min_isi:
            out.append(float(v.std() / (v.mean() + 1e-12)))
    return float(_np.median(out)) if out else None


def within_vs_across_locking(z, lfp_key="lfp_e", n_units=200, n_trials=200, band="beta",
                             rng_seed=0, min_spikes=25):
    """S11. Compare how strongly cells lock to their OWN area's field versus the other area's.

    Real circuits are far more locally coupled than they are across areas: Antzoulatos & Miller
    2016 report within-area coupling 2-9x cross-area. If our MD->PFC coupling equals intra-PFC
    coupling, the two regions are effectively one structure and every cross-region claim is
    suspect. Returns the two medians and their ratio.
    """
    import numpy as _np
    out = {}
    for tag, key in (("within_e", "spike_e"), ("within_pv", "spike_pv"), ("across_md1", "spike_md1"),
                     ("across_md2", "spike_md2")):
        if key not in getattr(z, "files", z):
            continue
        N = int(z[key].shape[2])
        r = md_spike_to_pfc_field_mrl(z, band=band, window="choice", spike_key=key,
                                      lfp_key=lfp_key, n_units=min(N, n_units),
                                      n_trials=n_trials, rng_seed=rng_seed, min_spikes=min_spikes)
        out[tag] = r["mrl_median"]                      # BIASED by spike count, kept for continuity
        out[tag + "_ppc"] = r.get("ppc_median")         # unbiased, this is what should be scored
        out[tag + "_n"] = r["n_units_used"]
        out[tag + "_spikes"] = (float(_np.median(r["n_spikes_per_unit"]))
                                if r.get("n_spikes_per_unit") else None)
        # [2026-09-10, tightened after 34.32c] "median PPC > 0" is too weak a bar: a median of
        # +0.0001 clears it while sitting on the noise floor, and the resulting quotient carries an
        # implicit certification it has not earned. PPC has mean zero under the null, so test the
        # per-unit distribution against zero directly. One-sided Wilcoxon signed-rank, p < 0.05.
        _pu = [v for v in (r.get("ppc_per_unit") or []) if v == v]      # drop NaN
        _p = None
        if len(_pu) >= 6:
            try:
                from scipy.stats import wilcoxon as _wx
                _p = float(_wx(_pu, alternative="greater").pvalue)
            except Exception:
                _p = None
        out[tag + "_ppc_p"] = _p
        out[tag + "_locked"] = (_p is not None and _p < 0.05)
    w = [out.get("within_e"), out.get("within_pv")]
    a = [out.get("across_md1"), out.get("across_md2")]
    w = [x for x in w if x]; a = [x for x in a if x]
    out["within_median"] = float(_np.median(w)) if w else None
    out["across_median"] = float(_np.median(a)) if a else None
    out["within_over_across"] = (out["within_median"] / out["across_median"]
                                 if (w and a and out["across_median"]) else None)
    wp = [out.get("within_e_ppc"), out.get("within_pv_ppc")]
    ap = [out.get("across_md1_ppc"), out.get("across_md2_ppc")]
    wp = [x for x in wp if x is not None]; ap = [x for x in ap if x is not None]
    out["within_ppc"] = float(_np.median(wp)) if wp else None
    out["across_ppc"] = float(_np.median(ap)) if ap else None
    # [2026-09-09] A RATIO OF TWO PPCs IS ONLY MEANINGFUL WHEN BOTH ARE ABOVE CHANCE. This is the exact
    # trap that produced 33.74's retracted lead: `pn0.03` scored 1.340 and was called "the only checkpoint
    # above 1" in three sections, when its across-PPC was -0.00067, i.e. its denominator was noise. A PPC at
    # or below zero means that population is NOT locked, and dividing by it yields a number whose sign and
    # magnitude are arbitrary. Refuse to emit one, and say why, rather than let a caller quote it.
    _wpm, _apm = out["within_ppc"], out["across_ppc"]
    # [2026-09-10] EVERY population in a group must clear the signed-rank test, not just one. The
    # reported statistic is the MEDIAN of the group's two populations, and with two members the
    # median is their mean, so one unlocked member makes it half noise. Caught in verification:
    # s42 sev0.35 at beta has PV locked but PFC-E at p=0.904, and an `any` rule emitted a ratio of
    # 0.0153 built on a within term that had not escaped chance. That is precisely the
    # noise-carrying-a-certification failure 34.32c warned about.
    def _grp(*keys):
        ps = [out.get(k + "_ppc_p") for k in keys if (k + "_ppc_p") in out]
        return (bool(ps) and all(p is not None and p < 0.05 for p in ps)), ps
    _wl, _wps = _grp("within_e", "within_pv")
    _al, _aps = _grp("across_md1", "across_md2")
    if _wpm is None or _apm is None:
        out["within_over_across_ppc"] = None
        out["ppc_ratio_note"] = "no units survived the min_spikes rule in one or both groups"
    elif not (_wl and _al) or _apm <= 0 or _wpm <= 0:
        _bad = "within" if (not _wl or _wpm <= 0) else "across"
        out["within_over_across_ppc"] = None
        out["ppc_ratio_note"] = (
            "WITHHELD: not every %s population is significantly above chance (within PPC %.5f, p per "
            "population %s; across PPC %.5f, p %s), so the median is part noise and the ratio is "
            "undefined. Report which population is unlocked, never a ratio. Try band='theta', where "
            "all four populations clear the test on all three canonical seeds (33.81)."
            % (_bad, _wpm, ["%.3g" % p if p is not None else None for p in _wps],
               _apm, ["%.3g" % p if p is not None else None for p in _aps]))
    else:
        out["within_over_across_ppc"] = _wpm / _apm
        out["ppc_ratio_note"] = "both groups significantly locked (signed-rank p<0.05); ratio is interpretable"
    out["spike_counts"] = {k: out.get(k + "_spikes") for k in
                           ("within_e", "within_pv", "across_md1", "across_md2")}
    out["mouse_ratio"] = "2-9x (Antzoulatos & Miller 2016)"
    return out


def ffi_timing_ms(z, src="spike_md1", n_trials=300, max_lag_ms=30, rng_seed=0):
    """S15. Feedforward-inhibition timing: how long after thalamic spiking the cortical
    excitatory and PV populations respond, and the delay between them.

    Delevich et al. 2015 J Neurosci 35:5743 measured, in mouse dACC slices, an MD-driven EPSC
    onset at 5.48 +- 0.12 ms and the PV-mediated IPSC at 10.24 +- 0.26 ms, an excitation-to-
    inhibition delay of 4.76 +- 0.23 ms (n=29 cells / 10 animals). That delay sets the window over
    which a pyramidal cell can integrate, which is the mechanism by which the thalamus controls
    what the cortex can add up.

    Here it is the population analogue, not the synaptic one: the peak of the cross-correlation
    between the thalamic population rate and each cortical population rate. Report it as a
    POPULATION latency and never as a synaptic current measurement; the two are different objects
    and only the ORDERING and the E-to-PV difference are comparable.
    """
    import numpy as _np
    rng = _np.random.default_rng(rng_seed)
    fs = float(_np.asarray(z["fs_substep_hz"]).flat[0])
    if src not in getattr(z, "files", z):
        return {"error": "%s absent" % src}
    B = int(z[src].shape[1])
    trials = rng.choice(B, min(B, n_trials), replace=False)
    mx = int(round(max_lag_ms * fs / 1000.0))
    ms_per_step = 1000.0 / fs

    def _rate(key):
        x = _np.asarray(z[key][:, trials, :], dtype=float).sum(axis=2)   # (T, trials)
        return x - x.mean(0, keepdims=True)

    a = _rate(src)
    out = {"source": src, "n_trials_used": int(len(trials)), "max_lag_ms": float(max_lag_ms),
           "mouse": {"EPSC_onset_ms": 5.48, "IPSC_onset_ms": 10.24, "E_to_I_delay_ms": 4.76,
                     "source": "Delevich 2015 Fig 1E/2C, n=29 cells/10 animals"}}
    for tag, key in (("to_E", "spike_e"), ("to_PV", "spike_pv"),
                     ("to_SOM", "spike_som"), ("to_VIP", "spike_vip")):
        if key not in getattr(z, "files", z):
            continue
        b = _rate(key)
        lags = []
        for j in range(a.shape[1]):
            x, y = a[:, j], b[:, j]
            if x.std() < 1e-9 or y.std() < 1e-9:
                continue
            x = (x - x.mean()) / (x.std() + 1e-12); y = (y - y.mean()) / (y.std() + 1e-12)
            c = _np.correlate(y, x, mode="full") / len(x)
            mid = len(c) // 2
            seg = c[mid: mid + mx + 1]          # causal side only: thalamus leads cortex
            lags.append(float(_np.argmax(seg) * ms_per_step))
        out[tag + "_peak_ms"] = float(_np.median(lags)) if lags else None
        out[tag + "_n"] = len(lags)
    if out.get("to_E_peak_ms") is not None and out.get("to_PV_peak_ms") is not None:
        out["E_to_PV_delay_ms"] = out["to_PV_peak_ms"] - out["to_E_peak_ms"]
    return out


class _FieldView:
    """Substitute an externally computed field for one LFP key, without copying the dump.

    Added 2026-09-14 so the requirement table can be scored on the WEIGHTED MAZZONI field instead
    of the stored `lfp_e`. Same shape as the `_V` view inside md_spike_to_pfc_field_mrl's
    shuffle_null branch; factored out here because two call sites now need it.
    """
    def __init__(self, base, key, arr):
        self._b, self._k, self._a = base, key, arr

    def __getitem__(self, k):
        return self._a if k == self._k else self._b[k]

    def __contains__(self, k):
        return k == self._k or k in self._b

    @property
    def files(self):
        f = list(getattr(self._b, "files", []))
        return f if self._k in f else f + [self._k]


def collect_all_requirements(npz_path, label="", rb=None, n_trials_locking=None, field=None,
                             field_key="lfp_e"):
    """Collect EVERY locked requirement on one dump and return {key: value}.

    Returns a dict of measured values keyed to REQUIREMENTS above. Missing measures come back
    as None rather than being silently skipped, so a gap is visible in the table instead of
    looking like a pass.

    🔴 TWO PARAMETERS ADDED 2026-09-14, BOTH CLOSING A DEFECT THIS FUNCTION SHIPPED WITH.

    `n_trials_locking` (default None = USE EVERY TRIAL IN THE DUMP). The three locking measures
    below were hardcoded at `n_trials=300`. The 2026-09-10 canonical lock requires **1536 trials**
    ("Rules: name the field object; 1536 trials; absolute PPC delta"), and a trial sweep shows why:
    `md_locking_increase_at_choice` on the healthy n1024 dump reads frac_increase 0.0917 at 200
    trials, 0.2185 at 600, 0.3140 at 1200 and 0.3361 at 1536, while the effect size (the ratio of
    median choice MRL to median sample MRL) stays flat at 1.16-1.29 throughout. A detection rate
    that triples while the effect size does not move is an underpowered test, not a weak effect.
    Every value this project recorded at 200-300 trials is therefore VOID, including the 0.1743
    stored in `tmp/validation_exs42_anchored.json` and the 0.1101 quoted in matrix PART 33.81.
    Pass an int only to reproduce a historical number deliberately.

    `field` (default None = the stored `lfp_e`). Checklist caveat 33.289: `lfp_e` is a signed i_syn
    proxy that **Mazzoni 2015 rejects**, and it correlates with the recommended weighted field at
    only r = -0.07 in beta, so the two are different quantities and a number carries no meaning
    until its field object is named. Pass the weighted Mazzoni field
    (|AMPA*(E+MD drive), +6 ms| + 1.65*|GABA*(PV+SOM+VIP drive)|, built by
    `tmp/canon_decide/weighted_field.py::weighted_field`) to score the table on a defensible field.
    The returned dict always records which object was used under `field_object`.
    """
    import numpy as _np
    import sys as _sys, os as _os
    if rb is None:
        _sys.path.append(_os.path.expanduser('~/remote-work/SPIKING_MODEL/scripts/OUTPUT'))
        import realism_battery as rb
    z = _np.load(npz_path, allow_pickle=True)
    r = rb.evaluate(npz_path, label or "collect")
    g = rb.gates(r)
    fr = r.get("rates") or r.get("fr") or {}
    fo1 = r.get("fooof_md1") or {}
    out = {
        "noise_corr": r.get("noise_corr"),
        "cv2": r.get("cv2"),
        "chi": r.get("chi"),
        "cv2_estimable": g.get("G4_cv2_estimable_frac"),
        "fooof_md1_r2": fo1.get("r2"),
        "fooof_md1_exp": fo1.get("exponent"),
        # [2026-09-09] the GATED exponent above is the legacy 2-40 Hz fit, which ISSUE D1 of the
        # checklist says has NO biophysical target ("valid only as a WITHIN-MODEL discriminator",
        # Kramer & Chu 2024 p.11: the asymptotic argument fails below the natural frequency, and our
        # loop resonance is ~6 Hz while the fit starts at 2 Hz). The battery already computes the two
        # ranges that ARE anchored (D2 above-resonance, D3 Gao 30-70) and nothing surfaced them, so
        # the only invariant blocking miss in the project was being scored on the unanchored fit
        # while the anchored ones sat unread in the same dict. Surface all three.
        "fooof_md1_exp_above_resonance": fo1.get("exp_above_resonance"),
        "fooof_md1_exp_gao": fo1.get("exp_gao"),
        "fooof_md1_peak": fo1.get("peak_hz"),
        "fooof_md1_class": fo1.get("class"),
        "gates_G1G2G3G4": "".join("1" if g.get(k) else "0" for k in
                                  ["G1_noise_corr", "G2_fr_in_band", "G3_osc_real", "G4_cv2"]),
    }
    for k in ("e", "pv", "som", "vip", "md1", "md2"):
        out["fr_" + k] = fr.get(k)
    # [2026-09-09] POOLED MD RATE, reported on every row so a fault's EFFECTIVE DOSE is visible.
    # A severity parameter is NOT a dose: `md_hypofunction` at severity 0.5 realises an MD-rate ratio of
    # 0.522 on s42 but 0.851 on s21 and 0.816 on s456, so a three-seed comparison at one severity compares
    # three different doses. The mouse anchor is a RATIO against each network's OWN healthy: Parnaudeau
    # p.1155 gives MD rate down 38.7 +- 5.3%, i.e. target ratio 0.613 [0.560, 0.666]. Always report the
    # realised ratio beside the severity, and dose per network to the ratio rather than to the parameter.
    _m1, _m2 = fr.get("md1"), fr.get("md2")
    out["md_pooled_hz"] = (float(_m1) + float(_m2)) / 2.0 if (_m1 is not None and _m2 is not None) else None
    out["silent_e_frac"], out["pop_rate_cv"] = _silent_and_poprate(z)
    for nm, key in (("pv", "spike_pv"), ("som", "spike_som"), ("vip", "spike_vip")):
        out["isicv_" + nm] = _isi_cv(z, key) if key in z.files else None
    # [2026-09-08] ALL MD1 units and up to 300 trials. The 40/40 read used ~20 units after the
    # min-spike exclusion and gave 0.061 on EVFINAL; at 128 units / 300 trials the same dump reads
    # 0.109-0.149 across seeds (matrix 33.34). n_units_used is returned so it is never hidden.
    _N1 = int(z["spike_md1"].shape[2])
    # [2026-09-14] trial count and field object are now explicit. See the docstring for why both
    # were defects: 300 trials underpowers every locking statistic, and `lfp_e` is a rejected field.
    _NT = int(z["spike_md1"].shape[1]) if n_trials_locking is None else int(n_trials_locking)
    _zf = z if field is None else _FieldView(z, field_key, field)
    out["field_object"] = field_key if field is None else (field_key + " (INJECTED, weighted)")
    out["locking_n_trials"] = _NT
    b = md_spike_to_pfc_field_mrl(_zf, band="beta", window="choice", n_units=_N1, n_trials=_NT,
                                  lfp_key=field_key)
    # [2026-09-14, PART 33.86] THETA IS SCORED IN THE DELAY WINDOW, NOT AT CHOICE, AND THIS IS A
    # CORRECTION not a convenience. The choice window is 100 samples = 200 ms = 0.80 THETA CYCLES at
    # the band's low edge (4 Hz). A phase statistic over less than one cycle is UNDEFINED: every spike
    # in the window sees nearly the same phase, so the resultant length inflates toward 1 whether or
    # not any coupling exists. That is the whole of the old "theta over-coupling" gap, which read
    # 0.476 at choice and reads 0.1760 in the delay window, inside the locked 0.09-0.18 band.
    # The delay window is 300 samples = 600 ms = 2.4 cycles at 4 Hz and 7.2 at 12 Hz.
    # RULE: score each band only where it gets >= 2 cycles at the band's low edge. Beta 13-30 needs
    # >= 77 samples so the choice window is legitimate for it, and beta is genuinely choice-specific
    # here (0.1331 at choice, 0.0708 in the delay), which is Parnaudeau's own result.
    # The choice-window value is kept as a labelled diagnostic so nothing is silently dropped.
    th = md_spike_to_pfc_field_mrl(_zf, band="theta", window="delay", n_units=_N1, n_trials=_NT,
                                   lfp_key=field_key)
    th_choice = md_spike_to_pfc_field_mrl(_zf, band="theta", window="choice", n_units=_N1,
                                          n_trials=_NT, lfp_key=field_key)
    out["beta_mrl"] = b["mrl_median"]
    out["beta_frac_locked"] = b["frac_units_significantly_locked"]
    out["beta_locking_n_units_used"] = b["n_units_used"]
    out["theta_mrl"] = th["mrl_median"]
    out["theta_mrl_window"] = "delay"
    out["theta_mrl_choice_UNDEFINED_0p8_cycles"] = th_choice["mrl_median"]
    inc = md_locking_increase_at_choice(_zf, band="beta", n_trials=_NT, lfp_key=field_key)
    out["beta_frac_increase_choice"] = inc["frac_increase"]
    out["beta_mrl_sample_to_choice"] = (inc["mrl_sample_median"], inc["mrl_choice_median"])
    # THE +20 ms ANCHOR IS A SPIKE-FIELD SHIFT LAG (Siapas 2005), NOT a field-field cross-correlation.
    # Using the field-field lag here was one of the three errors behind the false 2026-09-08 gap.
    # [REPOINTED 2026-09-16] This row is tagged SCORED, and until today it was produced by
    # md_spike_field_lag_ms, which was disqualified on 2026-09-15 by a closed-form proof that the
    # statistic it maximises is INVARIANT to the lag it measures. The retirement was recorded in the
    # ledger and in that function's docstring, but the function had no raise, so this scoring path
    # kept calling it and kept writing a number into a scored row. Every previously recorded value
    # of `lag_spikefield_beta_ms` is therefore VOID, not merely uncertain.
    # The replacement is proven: T8 recovers magnitude AND sign at 13 and 16 Hz with a worst error of
    # 0.00000 ms, and T9 shows the per-unit fraction does not saturate (0.50000 on a planted 50/50).
    import numpy as _np
    _sf = md_spike_field_lag_xcorr_ms(_zf, band="beta", window="choice", n_trials=_NT,
                                      lfp_key=field_key)
    out["lag_spikefield_beta_ms"] = _sf.get("median_lag_ms")                      # SCORED row (14-26)
    out["lag_spikefield_beta_mean_sem_n_p"] = (_sf.get("mean_lag_ms"), _sf.get("sem_ms"),
                                               _sf.get("n_units_used"), _sf.get("wilcoxon_p_vs_0"))
    # The fraction of units LEADING is a separately anchored quantity (Bolkan 2017 Fig 3: thalamus
    # leads on 246 of 547 units = 45.0%) and it is proven by T9, so it is scored beside the median
    # rather than left in the per-unit distribution where nothing reads it.
    out["lag_spikefield_beta_frac_leading"] = _sf.get("frac_positive")
    out["lag_spikefield_beta_frac_leading_vs_bolkan_45pct"] = (
        (_sf["frac_positive"] - 246.0 / 547.0) if _sf.get("frac_positive") is not None else None)
    # HONEST VALIDITY FLAGS FROM THE ESTIMATOR ITSELF, replacing the two grid diagnostics below.
    # The +-80 / +-32 shift grids, `lag_spikefield_curve_periodicity` and
    # `lag_spikefield_full80_edge_pinned` are DELETED, not translated: they were diagnostics OF the
    # shift-grid artefact, and a cross-correlation has no shift grid to be pinned to. The periodic
    # two-peak curve they were built to detect was the estimator's own invariance, not the model's.
    out["lag_spikefield_beta_dominant_hz"] = _sf.get("dominant_hz")
    out["lag_spikefield_beta_wrap_ambiguous"] = _sf.get("wrap_ambiguous")
    out["lag_spikefield_beta_frac_at_rail"] = _sf.get("frac_at_rail")
    out["lag_spikefield_beta_search_capped_ms"] = _sf.get("max_lag_ms")
    out["lag_spikefield_beta_pm32_ms"] = None            # RETIRED with the shift-grid estimator
    out["lag_spikefield_beta_pm32_mean_sem_n_p"] = None  # RETIRED with the shift-grid estimator
    out["lag_spikefield_full80_median"] = None           # RETIRED with the shift-grid estimator
    out["lag_spikefield_curve_periodicity"] = None       # RETIRED with the shift-grid estimator
    out["lag_spikefield_full80_edge_pinned"] = None      # RETIRED with the shift-grid estimator
    ga = md_spike_to_pfc_field_mrl(_zf, band="gamma", window="choice", n_units=_N1, n_trials=_NT, lfp_key=field_key)
    out["gamma_mrl"] = ga["mrl_median"]
    # [2026-09-09] the raw gamma MRL alone reads as "weakly coupled" when the truth is "not coupled":
    # the significant fraction sits at the 0.05 false-positive rate on all three canonical seeds and
    # the PPC is negative. Carry the fraction so absent is never mistaken for weak again (33.75a).
    out["gamma_frac_locked"] = ga["frac_units_significantly_locked"]
    out["gamma_ppc"] = ga["ppc_median"]
    _wa = within_vs_across_locking(z)
    out["within_over_across"] = _wa.get("within_over_across")
    # the MRL ratio is spike-count biased and PV fires ~20x PFC-E here, so it cannot be compared
    # across populations; the PPC ratio is the scorable one (33.74).
    out["within_over_across_ppc"] = _wa.get("within_over_across_ppc")
    out["within_across_detail"] = (_wa.get("within_median"), _wa.get("across_median"))
    _ffi = ffi_timing_ms(z)
    out["ffi_E_to_PV_ms"] = _ffi.get("E_to_PV_delay_ms")
    out["ffi_detail"] = (_ffi.get("to_E_peak_ms"), _ffi.get("to_PV_peak_ms"),
                         _ffi.get("to_SOM_peak_ms"), _ffi.get("to_VIP_peak_ms"))
    coh = r.get("md_pfc_coh") or {}
    out["phase_coh_theta"] = coh.get("icoh_6_14")
    out["phase_coh_beta"] = coh.get("icoh_15_30")
    out["amp_coh_theta"] = coh.get("coh_6_14")     # magnitude coherence = Parnaudeau Fig 6A quantity
    out["amp_coh_beta"] = coh.get("coh_15_30")
    pb = r.get("pfc_beta") or {}
    out["beta_real"] = pb.get("real")
    out["beta_peak_hz"] = pb.get("peak_hz")
    return out


def print_requirement_table(rows):
    """rows = {label: collect_all_requirements(...)}. Prints every requirement, PASS/FAIL/none."""
    names = list(rows.keys())
    print("%-30s %-9s %s" % ("requirement", "band", "  ".join("%-14s" % n[:14] for n in names)))
    print("-" * (42 + 16 * len(names)))
    tot = {n: [0, 0] for n in names}
    for key, lab, lo, hi, tier in REQUIREMENTS:
        cells = []
        for n in names:
            v = rows[n].get(key)
            if v is None:
                cells.append("%-14s" % "  -")
            else:
                ok = lo <= v <= hi
                if tier in ("A", "A1"):
                    tot[n][1] += 1
                    tot[n][0] += int(ok)
                cells.append("%-14s" % ("%.3f %s" % (v, "OK" if ok else "**")))
        print("%-30s %-9s %s" % (lab, "%g-%g" % (lo, hi), "  ".join(cells)))
    print("-" * (42 + 16 * len(names)))
    print("%-30s %-9s %s" % ("BLOCKING passed (A+A1)", "", "  ".join(
        "%-14s" % ("%d/%d" % (tot[n][0], tot[n][1])) for n in names)))


def pfc_connectivity_and_rate_by_epoch(z, spike_key="spike_e", n_cells=120, n_pairs=1500,
                                       rng_seed=0, condition_keys=("rule", "targets")):
    """Schmitt 2017 Fig 3b,c: the WITHIN-CORTEX dissociation. Returns, per task epoch, the mean
    pairwise spike-count correlation among PFC-E cells AND the population firing rate.

    THE REQUIREMENT (Schmitt Fig 3b,c): connectivity must RISE from baseline to task engagement and
    RISE FURTHER in the delay, while the excitatory RATE stays flat. Schmitt used Granger causality
    on RS spike trains; pairwise count correlation is the cheap proxy and is directional-only, so
    report the ORDERING across epochs, never the absolute value, and never call it Granger.

    [FIX 2026-09-16, three defects found by the pre-registration critic and confirmed in the code.]

    1. CONDITION REMOVAL, and this is the load-bearing one. The previous version subtracted only the
       GRAND mean across trials, so the returned number was signal PLUS noise correlation. Our own
       blocking gate G1 requires a CONDITION-REMOVED correlation precisely because the signal part
       moves whenever encoding changes. That matters here because the two arms of the held-out
       MD1/MD2 prediction are already known to move behaviour in OPPOSITE directions (switch
       accuracy 0.9656 against 0.9844), so a behaviourally driven change in context encoding would
       move the connectivity number with NO change in coupling. That is the exact route by which the
       already-seen behaviour leaks into a supposedly held-out measure.
       Now the per-trial counts are centred WITHIN each condition, where a condition is the tuple of
       `condition_keys` (default rule x target, 8 cells on these dumps). `conn` is the
       condition-removed value and is the one to score. `conn_raw` keeps the old grand-mean number
       so no recorded figure silently changes, and `conn_signal` = conn_raw - conn is the part that
       condition removal took out.

    2. NO CALLER, NO PROOF. This function appeared exactly once in the tree, at its own definition,
       and had no planted-effect harness. `connectivity_selftest()` below plants a known pairwise
       correlation and a known condition-driven confound and checks both are recovered.

    3. Every epoch now reports `n_conditions_used` and `min_trials_per_condition`, because condition
       removal is only meaningful when each cell has enough trials to estimate its own mean; with
       one trial per condition the centring removes everything and `conn` collapses toward zero.
    """
    import numpy as _np
    rng = _np.random.default_rng(rng_seed)
    s = z[spike_key]
    T, B, N = s.shape

    def _ep(k, d):
        return _epoch_frame(z, k, d, ctx=__name__)
    sub = max(1, T // _ep("epoch_response_off", 82))
    WIN = {"fixation": (0, _ep("epoch_cue_stimulus_on", 2)),
           "cue": (_ep("epoch_cue_stimulus_on", 2), _ep("epoch_cue_stimulus_off", 42)),
           "delay": (_ep("epoch_cue_stimulus_off", 42), _ep("epoch_stimulus_on", 72)),
           "response": (_ep("epoch_stimulus_on", 72), _ep("epoch_response_off", 82))}
    cells = rng.choice(N, min(N, n_cells), replace=False)
    fs = float(_np.asarray(z["fs_substep_hz"]).flat[0])

    # condition label per trial, from whatever keys are present
    labs = []
    for k in (condition_keys or ()):
        try:
            v = _np.asarray(z[k]).ravel()
            if v.shape[0] == B:
                labs.append(v)
        except Exception:
            pass
    if labs:
        cond = _np.zeros(B, dtype=_np.int64)
        for v in labs:
            u, idx = _np.unique(v, return_inverse=True)
            cond = cond * len(u) + idx
    else:
        cond = _np.zeros(B, dtype=_np.int64)
    uc, counts = _np.unique(cond, return_counts=True)

    def _meancorr(c):
        sd = c.std(axis=0)
        keep = _np.where(sd > 1e-9)[0]
        if keep.size < 3:
            return None, 0
        cc = c[:, keep] / sd[keep]
        C = (cc.T @ cc) / cc.shape[0]
        iu = _np.triu_indices(C.shape[0], k=1)
        v = C[iu]
        if v.size > n_pairs:
            v = v[rng.choice(v.size, n_pairs, replace=False)]
        return float(v.mean()), int(keep.size)

    out = {}
    for nm, (f0, f1) in WIN.items():
        a, b = f0 * sub, f1 * sub
        if b - a < 4:
            out[nm] = {"conn": None, "conn_raw": None, "rate_hz": None, "n_frames": b - a}
            continue
        cnt = _np.asarray(s[a:b][:, :, cells], dtype=_np.float32).sum(axis=0)   # (B, cells)
        rate = float(cnt.mean() / ((b - a) / fs))
        raw, n_raw = _meancorr(cnt - cnt.mean(axis=0, keepdims=True))
        cr = cnt.copy()
        for g in uc:
            m = (cond == g)
            if m.sum() >= 2:
                cr[m] -= cr[m].mean(axis=0, keepdims=True)
            else:
                cr[m] = 0.0
        cond_removed, n_cr = _meancorr(cr)
        out[nm] = {"conn": cond_removed, "conn_raw": raw,
                   "conn_signal": (None if (raw is None or cond_removed is None) else raw - cond_removed),
                   "rate_hz": rate, "n_frames": b - a, "n_cells_used": n_cr,
                   "n_conditions_used": int(len(uc)),
                   "min_trials_per_condition": int(counts.min()) if counts.size else 0}
    out["condition_keys_used"] = [k for k in (condition_keys or ()) if labs]
    return out


def connectivity_selftest(verbose=True):
    """Plant a known pairwise correlation and a known condition confound; check both are recovered.

    Closes the second of the three pre-registration defects: this instrument had no caller and no
    planted-effect test, so under the project's own rule it was not allowed to score the model.

    T1 RECOVERY        a shared latent of known strength gives a known pairwise correlation rho.
                       `conn_raw` must recover it within 0.05.
    T2 NO FALSE POSITIVE   independent cells, no shared latent, no condition structure: both `conn`
                       and `conn_raw` must sit within 0.02 of zero.
    T3 CONDITION CONFOUND  cells driven ONLY by the trial's condition, with NO shared trial-to-trial
                       noise. `conn_raw` must read HIGH (it is a signal correlation) while `conn`
                       must collapse to near zero. This is the defect the fix exists for, so the
                       test must show both halves.
    """
    import numpy as _np
    rows = []
    state = {"ok": True}

    def _mk(rho=0.0, cond_gain=0.0, B=480, N=60, T=820, seed=0):
        rng = _np.random.default_rng(seed)
        rule = rng.integers(0, 2, B)
        tgt = rng.integers(1, 5, B)
        lat = rng.standard_normal(B)                       # shared trial-to-trial latent
        condval = (rule * 2.0 + tgt * 0.5)                 # condition-driven signal
        base = 6.0
        lam = (base
               + (_np.sqrt(rho) * lat[:, None] * 2.0 if rho > 0 else 0.0)
               + cond_gain * (condval - condval.mean())[:, None])
        lam = _np.clip(lam, 0.2, None)
        lam = lam + (_np.sqrt(max(0.0, 1.0 - rho)) * rng.standard_normal((B, N)) * 2.0 if rho > 0 else
                     rng.standard_normal((B, N)) * 2.0)
        lam = _np.clip(lam, 0.2, None)
        cnt = rng.poisson(lam).astype(_np.float32)
        spk = _np.zeros((T, B, N), dtype=_np.float32)
        win = _np.arange(42 * 10, 72 * 10)
        for b in range(B):
            for n in range(N):
                k = int(cnt[b, n])
                if k:
                    idx = rng.choice(win, min(k, len(win)), replace=False)
                    spk[idx, b, n] += 1.0
        return {"spike_e": spk, "fs_substep_hz": _np.array([500.0]),
                "epoch_cue_stimulus_on": _np.array([2]), "epoch_cue_stimulus_off": _np.array([42]),
                "epoch_stimulus_on": _np.array([72]), "epoch_response_off": _np.array([82]),
                "rule": rule, "targets": tgt}

    def _chk(name, got, want, tol, note=""):
        good = got is not None and got == got and abs(got - want) <= tol
        state["ok"] = state["ok"] and good
        rows.append((name, got, want, tol, "PASS" if good else "FAIL", note))

    # [CORRECTED 2026-09-16, a criterion fix, not a tolerance widening.] The first version planted a
    # LATENT correlation of 0.30 and compared the instrument against that number. Poisson sampling
    # adds independent variance on top of the shared latent, so the COUNT correlation is strictly
    # lower than the latent one: Cov(count_i, count_j) = Cov(lam_i, lam_j) while
    # Var(count) = E[lam] + Var(lam). MEASURED 0.1292 against a planted latent 0.30, and the
    # instrument was right. The ground truth for a COUNT correlation is the empirical count
    # correlation of the generated data, computed here independently of the instrument.
    z1 = _mk(rho=0.30, seed=1)
    _c = _np.asarray(z1["spike_e"][420:720], dtype=float).sum(axis=0)
    _c = _c - _c.mean(axis=0, keepdims=True)
    _sd = _c.std(axis=0); _k = _np.where(_sd > 1e-9)[0]
    _cc = _c[:, _k] / _sd[_k]
    _C = (_cc.T @ _cc) / _cc.shape[0]
    _iu = _np.triu_indices(_C.shape[0], k=1)
    _truth = float(_C[_iu].mean())
    r1 = pfc_connectivity_and_rate_by_epoch(z1, n_cells=60, rng_seed=1)["delay"]
    _chk("T1 recovers the TRUE count correlation", r1["conn_raw"], _truth, 0.05,
         "planted latent 0.30 gives a true COUNT correlation of %.4f" % _truth)

    z2 = _mk(rho=0.0, seed=2)
    r2 = pfc_connectivity_and_rate_by_epoch(z2, n_cells=60, rng_seed=2)["delay"]
    _chk("T2a no false positive, raw", r2["conn_raw"], 0.0, 0.02, "independent cells")
    _chk("T2b no false positive, condition-removed", r2["conn"], 0.0, 0.02, "independent cells")

    z3 = _mk(rho=0.0, cond_gain=1.5, seed=3)
    r3 = pfc_connectivity_and_rate_by_epoch(z3, n_cells=60, rng_seed=3)["delay"]
    raw_high = r3["conn_raw"] is not None and r3["conn_raw"] > 0.05
    rows.append(("T3a condition confound INFLATES the raw value", r3["conn_raw"], None, None,
                 "PASS" if raw_high else "FAIL", "a pure signal correlation, no shared noise"))
    state["ok"] = state["ok"] and raw_high
    _chk("T3b condition removal REJECTS it", r3["conn"], 0.0, 0.03,
         "this is the defect the fix exists for")

    if verbose:
        print("CONNECTIVITY INSTRUMENT SELF-TEST. Tolerances fixed before the run.")
        print("%-46s %10s %8s %6s  %s" % ("test", "got", "want", "tol", "verdict"))
        for n, g, w, t, v, note in rows:
            print("%-46s %10s %8s %6s  %-4s  %s"
                  % (n, ("%.4f" % g) if g is not None else "None",
                     ("%.3f" % w) if w is not None else "-",
                     ("%.2f" % t) if t is not None else "-", v, note))
        print("")
        print("OVERALL: %s" % ("CONNECTIVITY INSTRUMENT PROVEN" if state["ok"] else "NOT CLEARED"))
    return state["ok"], rows




def compare_dumps(path_a, path_b, verbose=True, atol=0.0):
    """DIFFERENTIAL LIVENESS TEST: are two rule_switch.npz dumps the same data?

    WHY THIS IS CENTRAL AND NOT A SCRATCH SNIPPET. The project's own standard is that a flag is not
    implemented when it parses or prints, only when the OUTPUT BYTES MOVE. That makes dump-vs-dump
    comparison the primary instrument for every flag-liveness question, and it had no implementation
    anywhere, so it was hand-written per use and got written WRONG.

    🔴 THE TRAP THIS EXISTS TO CLOSE (2026-09-16). A naive `max(abs(a - b))` reports **nan** for any
    array containing NaN, because nan != nan. On the SW_noimd guarded-vs-unguarded comparison that
    produced three false "DIFFERS" verdicts on `adapt_loss`, `belief_alpha` and `pfc_fallback_loss`,
    each of which is 1536/1536 NaN in BOTH dumps, and briefly inverted the conclusion of the test.
    Equality here is NaN-aware: the NaN MASKS must match and the finite entries must match.

    Returns (identical, rows) where rows is one tuple per key:
        (key, shape, n_nan_a, n_nan_b, finite_max_abs_diff, verdict)
    `atol` > 0 allows a tolerance; the default 0.0 is exact equality, which is what a liveness test
    wants, because a flag that changes nothing changes NOTHING.
    """
    import numpy as _np
    za = _np.load(path_a, allow_pickle=True)
    zb = _np.load(path_b, allow_pickle=True)
    ka, kb = set(za.files), set(zb.files)
    rows, ident = [], True
    for k in sorted(ka - kb):
        rows.append((k, None, None, None, None, "ONLY IN A")); ident = False
    for k in sorted(kb - ka):
        rows.append((k, None, None, None, None, "ONLY IN B")); ident = False
    for k in sorted(ka & kb):
        a, b = za[k], zb[k]
        if a.shape != b.shape:
            rows.append((k, "%s vs %s" % (a.shape, b.shape), None, None, None, "SHAPE DIFFERS"))
            ident = False
            continue
        if a.dtype.kind in "OUSb":
            eq = bool(_np.array_equal(a, b))
            rows.append((k, a.shape, None, None, None, "same" if eq else "DIFFERS"))
            ident = ident and eq
            continue
        af, bf = a.astype(_np.float64), b.astype(_np.float64)
        ma, mb = _np.isnan(af), _np.isnan(bf)
        mask_ok = bool(_np.array_equal(ma, mb))
        fin = ~ma
        d = float(_np.max(_np.abs(af[fin] - bf[fin]))) if fin.any() else 0.0
        eq = mask_ok and d <= atol
        rows.append((k, a.shape, int(ma.sum()), int(mb.sum()), d,
                     "same" if eq else ("NaN PATTERN DIFFERS" if not mask_ok else "DIFFERS")))
        ident = ident and eq
    if verbose:
        print("DIFFERENTIAL DUMP COMPARISON (NaN-aware; nan != nan makes a plain max|a-b| lie)")
        print("  A: %s" % path_a)
        print("  B: %s" % path_b)
        print("")
        bad = [r for r in rows if r[5] != "same"]
        print("%-28s %-22s %9s %9s %13s  %s"
              % ("key", "shape", "nan_A", "nan_B", "finite maxdiff", "verdict"))
        for r in (bad if bad else rows[:5]):
            print("%-28s %-22s %9s %9s %13s  %s"
                  % (r[0], str(r[1]), r[2] if r[2] is not None else "-",
                     r[3] if r[3] is not None else "-",
                     ("%.6g" % r[4]) if r[4] is not None else "-", r[5]))
        if not bad:
            print("  (no differing keys; first rows shown for provenance)")
        print("")
        print("%d keys compared | %d identical | %d differing"
              % (len(rows), sum(r[5] == "same" for r in rows), len(bad)))
        print("VERDICT: %s" % ("IDENTICAL, the change produced NO effect on the output"
                               if ident else "THE DUMPS DIFFER, the change is LIVE"))
    return ident, rows


def condition_geometry_pca(z, spike_key="spike_e", window="delay", n_trials=1200, rng_seed=0,
                           condition_keys=("rule", "targets")):
    """Is RULE separated from CONTEXT in the cortical population geometry, and on which components?

    WHY THIS IS CENTRAL (2026-09-16). A replacement for the interneuron -> MD rate bound (matrix
    34.47: cutting that limb sends MD to 124 Hz and behaviour to chance) has to be checked for more
    than MD's firing rate. A bound that holds MD in band but flattens the cortical representation has
    not fixed the model. This is the cheap read on that, and it needs no dump beyond the healthy one.

    METHOD. Mean PFC-E population vector per condition in the window, PCA over those condition means,
    then the between-condition separation along each component decomposed into the RULE contrast and
    the CONTEXT (target) contrast. Single trials are projected on the SAME axes and the separation is
    recomputed, because a separation visible only in condition means can be a mean artefact.

    🔴 READ THE SINGLE-TRIAL NUMBERS, NOT THE CONDITION-MEAN ONES (2026-09-16, corrected by a
    parallel session). Eta squared computed on the CONDITION MEANS is inflated toward 1 almost by
    construction: with k conditions and k mean vectors, the between-group sum of squares IS nearly the
    total. This function first reported 0.99 and 0.93 that way, which hides the real structure. The
    same quantity on SINGLE-TRIAL projections onto the same axes reads 0.832 and 0.581, and that is
    the honest figure: the task-set code is real but markedly noisier per trial than the modality
    code, which the mean-level number conceals. `*_condition_means` fields are kept for provenance;
    `*_single_trials` is what any claim should quote.

    🔴 WHEN A RANGE STATISTIC IS SAFE, since the first version of this used one and was wrong.
    Peak-to-peak of the group means is comparable between two groupings ONLY when they have the SAME
    number of levels. Comparing a 4-level grouping against a 2-level one that way lets level count
    decide which axis "is" which; that is exactly how this function first mislabelled PC1. Two
    2-level groupings can legitimately be compared by a range. Eta squared is safe either way.

    🔴 AND A 4-LEVEL GROUPING THAT SCORES LIKE A NESTED 2-LEVEL ONE IS THE 2-LEVEL ONE. MEASURED on
    the lock: `z["targets"]` (4 levels) scores PC1 eta squared 0.8321 while the derived 2-level
    ATTENDED MODALITY, `(targets - 1) // 2`, scores 0.8319, so the extra levels contribute 0.0002;
    CHOICE WITHIN MODALITY, `(targets - 1) % 2`, scores 0.0074 and is inert. Reporting PC1 as the
    "targets" axis attributes it to levels that carry nothing. **PC1 is the ATTENDED MODALITY axis
    and PC2 is the TASK SET axis (`z["rule"]`).** This function therefore scores the derived
    groupings alongside the raw keys.

    ⚠️ NAME THE NPZ KEY, NEVER THE WORD. Two sessions used "rule" and "context" for opposite
    variables here: one follows Zhang's figure, where CONTEXT is CAC vs RDM = `z["rule"]` and RULE is
    attend-vision vs attend-audition = the derived modality. Every geometry statement must carry the
    key or the derivation.

    BASELINE on the locked model, delay window, two independent implementations on two dumps agreeing
    to three decimals: PC1 variance 0.9163 / 0.9199, modality eta squared (single trial) 0.8319 /
    0.8333; PC2 variance 0.0528 / 0.0542, task set eta squared 0.5807 / 0.5824.

    Returns per-component variance share and, per grouping, eta squared on condition means and on
    single trials.
    """
    import numpy as _np
    rng = _np.random.default_rng(rng_seed)
    s = z[spike_key]
    T, B, N = s.shape

    def _ep(k, d):
        return _epoch_frame(z, k, d, ctx=__name__)
    sub = max(1, T // _ep("epoch_response_off", 82))
    W = {"cue": (_ep("epoch_cue_stimulus_on", 2), _ep("epoch_cue_stimulus_off", 42)),
         "delay": (_ep("epoch_cue_stimulus_off", 42), _ep("epoch_stimulus_on", 72)),
         "choice": (_ep("epoch_stimulus_on", 72), _ep("epoch_response_off", 82))}[window]
    a, b = W[0] * sub, W[1] * sub
    trials = rng.choice(B, min(B, n_trials), replace=False)
    cnt = _np.asarray(s[a:b][:, trials, :], dtype=_np.float32).sum(axis=0)     # (trials, cells)

    labs = {}
    for k in condition_keys:
        try:
            v = _np.asarray(z[k]).ravel()
            if v.shape[0] == B:
                labs[k] = v[trials]
        except Exception:
            pass
    if len(labs) < 2:
        return {"error": "need both condition keys present", "found": sorted(labs)}
    rule = labs[condition_keys[0]]
    ctx = labs[condition_keys[1]]
    cond = _np.array(["%s|%s" % (r, c) for r, c in zip(rule, ctx)])
    uc = _np.unique(cond)
    means = _np.stack([cnt[cond == u].mean(axis=0) for u in uc])               # (n_cond, cells)
    ur = _np.array([u.split("|")[0] for u in uc])
    uk = _np.array([u.split("|")[1] for u in uc])

    mu = means.mean(axis=0, keepdims=True)
    Xc = means - mu
    U, S, Vt = _np.linalg.svd(Xc, full_matrices=False)
    var = (S ** 2) / max(1e-12, float((S ** 2).sum()))

    def _sep(proj, lab):
        """Between-group separation along one axis as ETA SQUARED: between-group sum of squares over
        total sum of squares, i.e. the fraction of the variance along this component explained by
        this grouping.

        🔴 [FIX 2026-09-16] THE FIRST VERSION USED PEAK-TO-PEAK OF THE GROUP MEANS AND WAS BIASED BY
        THE NUMBER OF LEVELS. `targets` has 4 levels and `rule` has 2, and the range over 4 groups is
        larger than over 2 by construction, so the comparison decided which axis "is" rule or context
        partly on level count. MEASURED: on the lock that bias alone flipped the PC1 label relative
        to a parallel session's independent implementation. Eta squared is level-count fair, is
        bounded in [0, 1], and is directly comparable between the two groupings on the same axis."""
        u = _np.unique(lab)
        if len(u) < 2:
            return 0.0
        gm = proj.mean()
        ssb = float(sum((proj[lab == g].mean() - gm) ** 2 * (lab == g).sum() for g in u))
        sst = float(((proj - gm) ** 2).sum())
        return ssb / sst if sst > 1e-12 else 0.0

    # Groupings scored on every component. The DERIVED two-level splits of the 4-level key are
    # included because the 4-level key's extra levels turn out to be inert (see the docstring).
    try:
        _t = ctx.astype(int)
        _mod_tr, _mod_cd = (_t - 1) // 2, (_np.array([int(u.split("|")[1]) for u in uc]) - 1) // 2
        _cho_tr, _cho_cd = (_t - 1) % 2, (_np.array([int(u.split("|")[1]) for u in uc]) - 1) % 2
    except (ValueError, TypeError):
        _mod_tr = _mod_cd = _cho_tr = _cho_cd = None

    comps = []
    tr_c = (cnt - mu)
    for i in range(min(4, Vt.shape[0])):
        ax = Vt[i]
        pm = Xc @ ax
        pt = tr_c @ ax
        c = {"component": i + 1, "variance_share": float(var[i]),
             "task_set_condition_means": _sep(pm, ur),
             "targets4_condition_means": _sep(pm, uk),
             "task_set_single_trials": _sep(pt, rule),
             "targets4_single_trials": _sep(pt, ctx)}
        if _mod_tr is not None:
            c["modality_condition_means"] = _sep(pm, _mod_cd)
            c["modality_single_trials"] = _sep(pt, _mod_tr)
            c["choice_within_modality_single_trials"] = _sep(pt, _cho_tr)
            c["targets4_excess_over_modality"] = c["targets4_single_trials"] - c["modality_single_trials"]
        # The label is decided on SINGLE TRIALS and prefers the parsimonious 2-level grouping.
        _cands = [("task_set", c["task_set_single_trials"])]
        if _mod_tr is not None:
            _cands.append(("attended_modality", c["modality_single_trials"]))
        else:
            _cands.append(("targets4", c["targets4_single_trials"]))
        c["axis_is"] = max(_cands, key=lambda q: q[1])[0]
        comps.append(c)
    return {"window": window, "n_conditions": int(len(uc)), "n_trials_used": int(len(trials)),
            "n_cells": int(N), "components": comps,
            "quote_which": "single_trials; condition-mean eta squared is inflated toward 1",
            "baseline_two_implementations_2026_09_16": {
                "PC1_variance": (0.9163, 0.9199), "PC1_modality_single_trial": (0.8319, 0.8333),
                "PC2_variance": (0.0528, 0.0542), "PC2_task_set_single_trial": (0.5807, 0.5824),
                "targets4_excess_over_modality_PC1": 0.0002,
                "choice_within_modality_PC1": 0.0074}}


def md_delay_preference(z, spike_key="spike_md1", lfp_key="lfp_e", band="beta",
                        n_trials=1300, mi_thresh=0.2, field=None):
    """REQUIRED ITEM 1, both halves, with the anchored half named as such.

    Item 1 asks whether MD sustains delay-period activity, "the operation's own signature", and
    states that the delay-period thalamic LEAD is absent. That is two questions and they have
    different evidential status, which is why they are returned separately here.

    HALF A, THE LAG, AND IT HAS A MOUSE ANCHOR.
        `frac_units_leading` = fraction of MD units whose delay-window lag against the cortical
        field is POSITIVE (spikes lead). **Bolkan 2017 Fig 3: thalamus leads by 14.8 ms on 246 of
        547 units = 45.0%**, P = 5e-6. That is the number to compare against, and the instrument
        must be the one that produced it (thalamic spikes against the cortical field).

    HALF B, THE RATE, AND IT HAS NO MOUSE ANCHOR IN THIS CORPUS.
        Per-unit modulation index MI = (delay - cue) / (delay + cue) on spike counts.
        `frac_units_delay_preferring` = fraction with MI > `mi_thresh`. A parallel session measured
        the lock at **13.1% above MI 0.2 with median MI -0.167**, the only model in nine with a
        delay-preferring subpopulation; limb-free cells had ZERO units above 0.2 with median MI
        0.032-0.040, i.e. a whole population drifting by a fraction of a percent.
        🔴 **No paper in the corpus reports a fraction of MD units preferring the delay in RATE**,
        so this half is scored as a within-model comparison only. **Do not compare it to Bolkan's
        246/547, which is a LAG fraction.** Conflating the two would be the same error as scoring a
        Parnaudeau anchor with a Bolkan instrument.

    WHY BOTH ARE NEEDED, measured 2026-09-16: removing the PFC-interneuron -> MD limb IMPROVES the
    lag (both channels +10/+8 -> +18/+20 ms, onto the mouse anchor) while FLATTENING the rate profile
    (pooled ratio toward 1.0, delay-preferring units removed). **A population can lead the field in
    phase while losing its delay preference in rate, so a single number cannot answer item 1.**
    """
    import numpy as _np
    src = field if field is not None else z
    out = {"band": band, "mi_threshold": mi_thresh,
           "mouse_lag_anchor": {"bolkan_2017_fig3": "MD leads 14.8 ms on 246/547 units",
                                "frac_units_leading": 246.0 / 547.0},
           "mouse_rate_anchor": None,
           "rate_anchor_note": "NO corpus paper reports a delay-preferring RATE fraction for MD; "
                               "this half is a within-model comparison only"}

    r = md_spike_field_lag_xcorr_ms(src, band=band, window="delay", spike_key=spike_key,
                                    lfp_key=lfp_key, n_trials=n_trials)
    if "error" not in r:
        out["lag"] = {"median_lag_ms": r["median_lag_ms"], "sem_ms": r.get("sem_ms"),
                      "frac_units_leading": r.get("frac_positive"),
                      # T18: near a true lag of zero the lead fraction reports the tie-breaking
                      # convention rather than the circuit. Never quote it against Bolkan's 45.0%
                      # without checking this flag first.
                      "frac_at_exactly_zero": r.get("frac_at_exactly_zero"),
                      # 2026-09-16: on all three real models measured so far this is FALSE, so the
                      # lag half of item 1 is currently UNSCOREABLE by cross-correlation argmax.
                      "lag_identifiable": r.get("lag_identifiable"),
                      "median_peak_ratio": r.get("median_peak_ratio"),
                      "frac_units_lag_identifiable": r.get("frac_units_lag_identifiable"),
                      "frac_units_leading_interpretable": r.get("frac_positive_interpretable"),
                      "n_units_used": r.get("n_units_used"),
                      "frac_at_rail": r.get("frac_at_rail"),
                      "dominant_hz": r.get("dominant_hz")}
        fl = r.get("frac_positive")
        if fl is not None:
            out["lag"]["vs_bolkan_45pct"] = fl - 246.0 / 547.0

    s = z[spike_key]
    T, B, N = s.shape
    sub = max(1, T // _epoch_frame(z, "epoch_response_off", 82, ctx="md_delay_preference"))
    cue = (_epoch_frame(z, "epoch_cue_stimulus_on", 2, ctx="md_delay_preference") * sub,
           _epoch_frame(z, "epoch_cue_stimulus_off", 42, ctx="md_delay_preference") * sub)
    dly = (_epoch_frame(z, "epoch_cue_stimulus_off", 42, ctx="md_delay_preference") * sub,
           _epoch_frame(z, "epoch_stimulus_on", 72, ctx="md_delay_preference") * sub)
    tr = _np.random.default_rng(0).choice(B, min(B, n_trials), replace=False)
    c = _np.asarray(s[cue[0]:cue[1]][:, tr, :], dtype=_np.float32).sum(axis=0).mean(axis=0)
    d = _np.asarray(s[dly[0]:dly[1]][:, tr, :], dtype=_np.float32).sum(axis=0).mean(axis=0)
    # per-unit RATES, so the unequal window lengths cannot masquerade as a preference
    c = c / max(1, cue[1] - cue[0])
    d = d / max(1, dly[1] - dly[0])
    keep = (c + d) > 0
    mi = _np.zeros(N)
    mi[keep] = (d[keep] - c[keep]) / (d[keep] + c[keep])
    out["rate"] = {"median_mi": float(_np.median(mi[keep])) if keep.any() else None,
                   "frac_units_delay_preferring": float((mi[keep] > mi_thresh).mean()) if keep.any() else None,
                   "frac_units_mi_positive": float((mi[keep] > 0).mean()) if keep.any() else None,
                   "n_units_scored": int(keep.sum()),
                   "pooled_cue_rate": float(c.mean()), "pooled_delay_rate": float(d.mean()),
                   "pooled_delay_over_cue": float(d.mean() / c.mean()) if c.mean() > 0 else None}
    return out


def zhang_tuning_2x2(z, window="delay", pops=("e", "pv", "som", "vip", "md1", "md2"),
                     p_thresh=0.05, eff_frac=0.25, drop_fr_pct=0.0, second="rule"):
    """ZHANG 2025 (Nat Commun 16:2640) CONTEXT vs RULE TUNING, in a NAMED TASK WINDOW.

    Ported from the figures lane 2026-09-16. Uses `_epoch_frame`, so a missing key warns once and is
    recorded in _EPOCH_FALLBACK_WARNED rather than silently substituting a constant.

    WHY THE WINDOW IS AN ARGUMENT AND NOT A CONSTANT. Figure 1 row F measured both variables in the
    DELAY and found MD tuned to RULE as strongly as to CONTEXT (|dprime| 0.67 vs 0.54), which
    contradicts Zhang, where MD carries the cueing context and PFC carries the rule. Before that is
    treated as a model defect it has to be separated from a MEASUREMENT choice: if the two variables
    are legible in different windows, scoring both in one window conflates them. MEASURED on the lock:
    the delay is the MOST favourable window for MD context (ratio 0.82 against 0.35 at the cue), so
    the row-F result is not a window choice.

    NAMING, which is the part that keeps getting inverted. In Zhang, CONTEXT is the cueing context
    (CAC vs RDM) and RULE is the attended modality (attend-vision vs attend-audition). In our dump the
    binary `rule` array is the TASK SET, i.e. Zhang's CONTEXT, and the attended modality comes from
    `targets` (1,2 = vision, 3,4 = audition). This returns ZHANG's names, not the dump's, so
    `tuned_context` is tuning to CAC-vs-RDM and `tuned_rule` is tuning to the attended modality.

    CRITERION, as Zhang states it: rank-sum p < p_thresh AND |dFR| > eff_frac x the cell's mean overall
    firing rate, with the lowest `drop_fr_pct` percentiles of firing rate dropped. The rank-sum alone is
    not a criterion at this trial count, which is why the effect-size term is not optional; `dprime` is
    returned beside the flags so the EFFECT SIZE can be read directly rather than inferred from a
    fraction that moves with n.

    There is no epoch named 'delay' in the dump; the delay is the gap between the cue offset and the
    stimulus onset.

    Returns {pop: {tuned_context, tuned_rule, dprime_context, dprime_rule, p_context, p_rule, mean_hz,
                   kept, fr_c<i>_r<j>}} plus 'n_trials', 'window' and 'window_frames'.

    [2026-10-02] second="choice" fills the second slot (keys still named *_rule, fr_c<i>_r<j>) with
    CHOICE = (targets - 1) % 2 instead of the attended modality. Needed for volatile_4afc models (v2), whose
    hidden context fixes the attended modality, so context and modality are the same variable there.
    Default "rule" is unchanged. out["second"] records which.
    """
    import numpy as _np
    from scipy.stats import ranksums as _rs
    fs = float(_np.asarray(z["fs_substep_hz"]).flat[0])
    _cue_on  = _epoch_frame(z, "epoch_cue_stimulus_on", 2, ctx="zhang_tuning_2x2")
    _cue_off = _epoch_frame(z, "epoch_cue_stimulus_off", 42, ctx="zhang_tuning_2x2")
    _stim_on = _epoch_frame(z, "epoch_stimulus_on", 72, ctx="zhang_tuning_2x2")
    _rsp_on  = _epoch_frame(z, "epoch_response_on", 77, ctx="zhang_tuning_2x2")
    _rsp_off = _epoch_frame(z, "epoch_response_off", 82, ctx="zhang_tuning_2x2")
    _EP = {"cue": (_cue_on, _cue_off), "delay": (_cue_off, _stim_on), "choice": (_rsp_on, _rsp_off)}
    if window not in _EP:
        raise ValueError("window must be one of %s" % sorted(_EP))
    f0, f1 = (int(round(float(v))) for v in _EP[window])
    ctx = _np.asarray(z["rule"]).astype(int).ravel()            # dump 'rule' = TASK SET = Zhang CONTEXT
    tg  = _np.asarray(z["targets"]).astype(int).ravel()
    rul = (tg >= 3).astype(int) if second == "rule" else ((tg - 1) % 2).astype(int)   # Zhang RULE, or CHOICE
    out = {"n_trials": int(ctx.size), "window_frames": (f0, f1), "window": window, "second": second}
    for pop in pops:
        k = "spike_" + pop
        if k not in z:
            continue
        sp = _np.asarray(z[k])                                  # (T substeps, trials, units)
        T = sp.shape[0]
        sub = max(1, int(round(T / 82.0)))                      # substeps per frame
        a, b = f0 * sub, min(T, f1 * sub)
        fr = sp[a:b].mean(axis=0) * fs                          # (trials, units) Hz in the window
        n = min(fr.shape[0], ctx.size, rul.size)
        fr, c, r = fr[:n], ctx[:n], rul[:n]
        mean_hz = fr.mean(axis=0)
        keep = (mean_hz >= _np.percentile(mean_hz, drop_fr_pct)) if drop_fr_pct > 0                else _np.ones(mean_hz.shape, bool)
        d = {"mean_hz": mean_hz, "kept": keep}
        for nm, lab in (("context", c), ("rule", r)):
            g0, g1 = fr[lab == 0], fr[lab == 1]
            pv = _np.array([_rs(g0[:, u], g1[:, u]).pvalue for u in range(fr.shape[1])])
            df = g1.mean(axis=0) - g0.mean(axis=0)
            sd = _np.sqrt(0.5 * (g0.var(axis=0, ddof=1) + g1.var(axis=0, ddof=1))) + 1e-12
            d["p_" + nm] = pv
            d["dprime_" + nm] = df / sd
            d["tuned_" + nm] = keep & (pv < p_thresh) & (_np.abs(df) > eff_frac * mean_hz)
        for ci in (0, 1):
            for ri in (0, 1):
                m = (c == ci) & (r == ri)
                d["fr_c%d_r%d" % (ci, ri)] = fr[m].mean(axis=0) if m.any() else _np.full(fr.shape[1], _np.nan)
        out[pop] = d
    return out


def fig2_model_characterization(npz_path, fold_trials=500, n_folds=4, min_spikes=25, n_outcome_draws=8,
                                gd_trials=2000, rng_seed=0, out_json=None):
    """FIGURE 2 PANEL DATA: the MD-PFC interaction in ONE healthy dump, model-only measures (2026-09-16).

    Scope (USER ruling 2026-09-16, `paper_workspace/_FIG2_SPEC_20260916.md` §7): what a cortical field and MD
    multi-unit spikes show about the loop. No literature anchor, no device framing. MD is ONE population
    (MD1 + MD2 concatenated), per the notes' Fig 2 direction "dont separate into cell populations".

    🔴 INPUT: the SPECTRAL-audit dump of the model on ITS OWN task (`HPC/CANON4_20260915.sh fig2dump`,
    `VOLATILE_4AFC_task.npz`). Do NOT pass an RT3 `rule_switch.npz`: the rule-switch audit alternates HL_task
    with RDM_task regardless of --audit_tasks, RT3 never trained on RDM, and those dumps carry rule1 at 0.43-0.49
    correct, so their "errors" are the untrained task (md5-identical dumps with and without the flag, 283aca73).

    FIELD. `intracortical_only_field` (E spike sum, contains no thalamic current): filtered at 35 ms for PPC,
    which a delay common to every spike leaves unchanged, and UNFILTERED for the group delay, where a filter
    delay would read as MD leading. The group delay is reported beside a WITHIN-CORTEX reference (a disjoint half
    of E units against a field built from the other half), because any bias shared by the two cancels in their
    difference. Context comes from `targets` (1,2 attend visual, 3,4 attend auditory); correct = preds == targets-1.

    Returns (and writes to `out_json`, default next to the dump) a JSON-able dict:
      behaviour       accuracy overall and per context, error count
      psth_hz         per-frame population rate of MD and E on correct trials
      window_rate_hz  MD / MD1 / MD2 / E rate in sample, delay, early and late delay (first / last 200 ms),
                      choice; delay/sample ratios; fraction of MD units whose delay rate >= their sample rate
      locking         band x window x fold on correct trials: PPC median, trial-shuffled PPC median, excess,
                      fraction significant, units used. Units pinned per band to those with >= min_spikes in
                      every window scored for that band in that fold, so window contrasts are paired. Theta is
                      not scored in the choice window (100 samples, under one theta cycle).
      outcome         PPC excess on ALL error trials vs context-matched correct draws of the same size, and a
                      correct-vs-correct split of that size as the null for the difference; MD delay rate on
                      error vs correct trials
      group_delay     multi-unit MD vs unfiltered field, and the E-half reference, in sample / delay / all
    """
    import json as _json
    import time as _time
    import numpy as _np
    from pathlib import Path as _P
    t0 = _time.time()
    rng = _np.random.default_rng(rng_seed)
    zf = _np.load(npz_path, allow_pickle=True)
    ep_keys = ["epoch_cue_stimulus_on", "epoch_cue_stimulus_off", "epoch_stimulus_on", "epoch_response_on",
               "epoch_response_off"]
    z = {k: zf[k] for k in ["preds", "targets", "fs_substep_hz"] + ep_keys}
    fs = float(_np.asarray(z["fs_substep_hz"]).flat[0])
    tg = _np.asarray(z["targets"]).astype(int)
    ok = _np.asarray(z["preds"]).astype(int) == (tg - 1)
    ctx = (tg >= 3).astype(int)
    md1, md2 = zf["spike_md1"], zf["spike_md2"]
    z["spike_md"] = _np.concatenate([md1, md2], axis=2)
    T, B, U = z["spike_md"].shape
    f_cue_on = _epoch_frame(z, "epoch_cue_stimulus_on", 2, ctx="fig2")
    f_cue_off = _epoch_frame(z, "epoch_cue_stimulus_off", 42, ctx="fig2")
    f_stim_on = _epoch_frame(z, "epoch_stimulus_on", 72, ctx="fig2")
    f_rsp_off = _epoch_frame(z, "epoch_response_off", 82, ctx="fig2")
    sub = max(1, T // f_rsp_off)
    fr200 = int(round(0.2 * 1000.0 / (1000.0 * sub / fs)))           # frames in 200 ms
    WIN = {"sample": (f_cue_on, f_cue_off), "delay": (f_cue_off, f_stim_on), "choice": (f_stim_on, f_rsp_off),
           "early_delay": (f_cue_off, f_cue_off + fr200), "late_delay": (f_stim_on - fr200, f_stim_on)}
    print("[FIG2] %s: trials=%d MD units=%d T=%d fs=%.0f acc=%.4f errors=%d windows(frames)=%s"
          % (npz_path, B, U, T, fs, ok.mean(), int((~ok).sum()), WIN))
    out = {"npz": str(npz_path), "n_trials": int(B), "n_md_units": int(U), "windows_frames": WIN,
           "behaviour": {"acc": float(ok.mean()), "acc_ctx0": float(ok[ctx == 0].mean()),
                         "acc_ctx1": float(ok[ctx == 1].mean()), "n_errors": int((~ok).sum())}}

    # ---- fields from E spikes; the 4 GB spike array is released as soon as they exist ----
    se = zf["spike_e"]
    zE = {"spike_e": se, "fs_substep_hz": z["fs_substep_hz"]}
    z["fld"] = intracortical_only_field(zE)
    z["fldu"] = intracortical_only_field(zE, filtered=False)
    perm = rng.permutation(se.shape[2])
    hA, hB = _np.sort(perm[: se.shape[2] // 2]), _np.sort(perm[se.shape[2] // 2:])
    z["fld_eA"] = intracortical_only_field(zE, filtered=False, unit_idx=hA)
    z["spk_eB_mu"] = se[:, :, hB].sum(axis=2, dtype=_np.float32)[:, :, None]
    del se, zE
    print("[FIG2] fields built %.0fs" % (_time.time() - t0))

    # ---- rates ----
    def _frames(x):                                                   # [T] per substep -> per frame
        return x[: (x.size // sub) * sub].reshape(-1, sub).mean(axis=1)
    md_pop = z["spike_md"].sum(axis=2, dtype=_np.float32) / U          # [T, B] spikes per unit per substep
    out["psth_hz"] = {"MD": (_frames(md_pop[:, ok].mean(axis=1)) * fs).tolist(),
                      "E": (_frames(z["fldu"][:, ok].mean(axis=1)) * fs).tolist()}
    wr = {}
    for nm, arr in (("MD", z["spike_md"]), ("MD1", md1), ("MD2", md2)):
        per_unit = {w: arr[a * sub:b * sub][:, ok, :].sum(axis=(0, 1), dtype=_np.float64)
                    / (float(ok.sum()) * (b - a) * sub) * fs for w, (a, b) in WIN.items()}
        wr[nm] = {w: float(v.mean()) for w, v in per_unit.items()}
        wr[nm]["delay_over_sample"] = wr[nm]["delay"] / max(wr[nm]["sample"], 1e-12)
        wr[nm]["late_over_early_delay"] = wr[nm]["late_delay"] / max(wr[nm]["early_delay"], 1e-12)
        wr[nm]["frac_units_delay_ge_sample"] = float((per_unit["delay"] >= per_unit["sample"]).mean())
    wr["E"] = {w: float(z["fldu"][a * sub:b * sub][:, ok].mean() * fs) for w, (a, b) in WIN.items()}
    wr["E"]["delay_over_sample"] = wr["E"]["delay"] / max(wr["E"]["sample"], 1e-12)
    out["window_rate_hz"] = wr

    # ---- locking by window, correct trials, disjoint folds ----
    BW = {"theta": ("sample", "delay"), "beta": ("sample", "delay", "choice"),
          "gamma": ("sample", "delay", "choice")}
    corr = _np.nonzero(ok)[0].copy()
    rng.shuffle(corr)
    folds = [corr[i * fold_trials:(i + 1) * fold_trials] for i in range(n_folds)
             if (i + 1) * fold_trials <= corr.size]

    def _counts(trials, w):
        a, b = WIN[w]
        return z["spike_md"][a * sub:b * sub][:, trials, :].sum(axis=(0, 1))

    def _lock(band, w, units, trials, seed, n_perm):
        if len(units) == 0:
            return None
        r = md_spike_to_pfc_field_mrl(z, band=band, window=w, spike_key="spike_md", lfp_key="fld",
                                      units=units, trials=trials, min_spikes=min_spikes, n_perm=n_perm,
                                      shuffle_null=True, rng_seed=seed)
        return {k: r[k] for k in ("ppc_median", "ppc_median_shuffled", "ppc_excess", "mrl_median",
                                  "frac_units_significantly_locked", "n_units_used", "n_trials_used")}
    lock = {}
    for fi, fold in enumerate(folds):
        cnt = {w: _counts(fold, w) for w in ("sample", "delay", "choice")}
        for band, wins in BW.items():
            units = _np.nonzero(_np.all([cnt[w] >= min_spikes for w in wins], axis=0))[0]
            for w in wins:
                lock.setdefault(band, {}).setdefault(w, []).append(
                    _lock(band, w, units, fold, rng_seed + 10 * fi, 200))
        print("[FIG2] fold %d/%d locking done %.0fs" % (fi + 1, len(folds), _time.time() - t0))
    out["locking"] = {"fold_trials": int(fold_trials), "n_folds": len(folds), "by_band_window": lock}

    # ---- outcome: error trials vs context-matched correct draws, and a correct-vs-correct null ----
    err = _np.nonzero(~ok)[0]
    OW = [("theta", "sample"), ("theta", "delay"), ("beta", "sample"), ("beta", "delay"), ("beta", "choice")]
    oc = {"%s_%s" % bw: {"error": [], "correct": [], "null_a": [], "null_b": []} for bw in OW}
    for d in range(n_outcome_draws):
        picks = []
        for c in (0, 1):
            n_c = int((ctx[err] == c).sum())
            pool = _np.nonzero(ok & (ctx == c))[0]
            picks.append(rng.choice(pool, 3 * n_c, replace=False) if 3 * n_c <= pool.size else None)
        if any(p is None for p in picks):
            break
        n_e = [int((ctx[err] == c).sum()) for c in (0, 1)]
        cs = _np.concatenate([picks[c][:n_e[c]] for c in (0, 1)])
        na = _np.concatenate([picks[c][n_e[c]:2 * n_e[c]] for c in (0, 1)])
        nb = _np.concatenate([picks[c][2 * n_e[c]:3 * n_e[c]] for c in (0, 1)])
        for band, w in OW:
            ce, cc, ca, cb = (_counts(s, w) for s in (err, cs, na, nb))
            u1 = _np.nonzero((ce >= min_spikes) & (cc >= min_spikes))[0]
            u0 = _np.nonzero((ca >= min_spikes) & (cb >= min_spikes))[0]
            key = "%s_%s" % (band, w)
            oc[key]["error"].append(_lock(band, w, u1, err, rng_seed + 1000 + d, 1))
            oc[key]["correct"].append(_lock(band, w, u1, cs, rng_seed + 2000 + d, 1))
            oc[key]["null_a"].append(_lock(band, w, u0, na, rng_seed + 3000 + d, 1))
            oc[key]["null_b"].append(_lock(band, w, u0, nb, rng_seed + 4000 + d, 1))
        print("[FIG2] outcome draw %d/%d done %.0fs" % (d + 1, n_outcome_draws, _time.time() - t0))
    a, b = WIN["delay"]
    rate_d = md_pop[a * sub:b * sub].mean(axis=0) * fs                  # [B] MD delay rate per trial
    from scipy.stats import mannwhitneyu as _mwu
    out["outcome"] = {"n_error": int(err.size), "by_band_window": oc,
                      "md_delay_rate_hz_error": float(rate_d[~ok].mean()),
                      "md_delay_rate_hz_correct": float(rate_d[ok].mean()),
                      "md_delay_rate_mwu_p": float(_mwu(rate_d[~ok], rate_d[ok]).pvalue)}

    # ---- cue strength: the difficulty each trial actually carried (dumps written after train.py ca6b435d) ----
    # Errors concentrate on weak cues, so an error-vs-correct contrast is confounded with cue strength unless the
    # correct draws are matched on it. The same variable is a within-dump difficulty axis: accuracy, MD rate and
    # locking by |cue| tercile on correct trials. Cue amplitude = input channel 0 mean over the cue epoch (p_coh 1).
    if "x_cue_mean" in getattr(zf, "files", []):
        cue = _np.abs(_np.asarray(zf["x_cue_mean"])[:, 0])
        edges = _np.quantile(cue, [0.0, 1 / 3, 2 / 3, 1.0])
        terc = _np.clip(_np.searchsorted(edges, cue, side="right") - 1, 0, 2)
        cs_out = {"cue_abs_tercile_edges": edges.tolist(),
                  "cue_abs_error_median": float(_np.median(cue[~ok])), "cue_abs_correct_median": float(_np.median(cue[ok])),
                  "by_tercile": {}}
        for q in range(3):
            sel = _np.nonzero(ok & (terc == q))[0]
            rng.shuffle(sel)
            sel = sel[:fold_trials]
            row = {"acc": float(ok[terc == q].mean()), "n_trials": int((terc == q).sum()),
                   "md_delay_rate_hz_correct": float(rate_d[ok & (terc == q)].mean())}
            cnt = {w: _counts(sel, w) for w in ("sample", "delay", "choice")}
            for band, w in (("theta", "sample"), ("theta", "delay"), ("beta", "choice")):
                units = _np.nonzero(cnt[w] >= min_spikes)[0]
                row["%s_%s" % (band, w)] = _lock(band, w, units, sel, rng_seed + 5000 + q, 1)
            cs_out["by_tercile"][str(q)] = row
        # error vs correct matched on context AND |cue| (nearest-cue correct trial per error, without replacement)
        mt = {}
        pool = {c: list(_np.nonzero(ok & (ctx == c))[0]) for c in (0, 1)}
        match = []
        for e in err[_np.argsort(cue[err])]:
            p = _np.asarray(pool[ctx[e]])
            if p.size == 0:
                continue
            j = int(_np.argmin(_np.abs(cue[p] - cue[e])))
            match.append(int(p[j])); pool[ctx[e]].pop(j)
        match = _np.asarray(match)
        for band, w in OW:
            ce, cm = _counts(err, w), _counts(match, w)
            units = _np.nonzero((ce >= min_spikes) & (cm >= min_spikes))[0]
            mt["%s_%s" % (band, w)] = {"error": _lock(band, w, units, err, rng_seed + 6000, 1),
                                       "correct_cue_matched": _lock(band, w, units, match, rng_seed + 7000, 1)}
        cs_out["outcome_cue_matched"] = mt
        cs_out["matched_cue_abs_median"] = float(_np.median(cue[match])) if match.size else None
        out["cue_strength"] = cs_out
        print("[FIG2] cue-strength block done %.0fs" % (_time.time() - t0))

    # ---- group delay ----
    gd = {}
    for w in ("sample", "delay", "all"):
        for nm, sk, lk in (("MD_vs_field", "spike_md", "fldu"), ("Ehalf_vs_Eotherhalf", "spk_eB_mu", "fld_eA")):
            r = md_spike_field_group_delay_ms(z, window=w, spike_key=sk, lfp_key=lk, n_trials=gd_trials,
                                              rng_seed=rng_seed)
            gd.setdefault(w, {})[nm] = {k: v for k, v in r.items() if not hasattr(v, "__len__") or isinstance(v, str)}
    out["group_delay"] = gd
    out["seconds"] = float(_time.time() - t0)

    def _clean(o):
        if isinstance(o, dict):
            return {str(k): _clean(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [_clean(v) for v in o]
        if isinstance(o, (_np.integer,)):
            return int(o)
        if isinstance(o, (_np.floating,)):
            return float(o)
        if isinstance(o, _np.bool_):
            return bool(o)
        return o
    out = _clean(out)
    dst = _P(out_json) if out_json else _P(npz_path).with_name("fig2_measures.json")
    dst.write_text(_json.dumps(out, indent=1))
    print("[FIG2] wrote %s (%.0fs)" % (dst, out["seconds"]))
    return out


def fig2_pulse_characterization(dir_a, dir_t=None, dir_g=None, out_json=None, n_boot=500, rng_seed=0):
    """FIGURE 2 PULSE PANELS: what a brief MD pulse shows about the loop, HEALTHY, one network (2026-09-16).

    Inputs are delta-impulse dumps from `HPC/CANON4_20260915.sh fig2pulse` (the probed-read flag sets):
      dir_a  amplitude ladder 0.25-4 sigma at delay_early + 1 sigma at 8 task onsets
      dir_t  single 4 sigma pulse, pulse pairs at 20/40/70/120/210 ms, 5-pulse trains at 125 Hz and 11.9 Hz (4 sigma)
      dir_g  41.7 Hz drive for 500 ms at 1 and 0.5 sigma
    Every response is L1: the pulse pass minus the PAIRED SHAM pass on the same trials, so it is causal and
    contains no task-locked activity. Signals are population rates (Hz): MD = mean of MD1 and MD2 (256 units,
    one population), E = pyramidal. No field and no weights are needed; `rate_*` in the dump is the fraction of
    cells spiking per 2 ms substep.

    Returns (and writes, default `fig2_pulse_measures.json` in dir_a):
      response      single-pulse E and MD traces (trial mean, 0-780 ms), E early (6-30 ms) and bulk (60-200 ms)
                    means, E centroid latency, MD direct (0-10 ms) response, MD post-pulse minimum and its time
      ringing       dominant frequency of the E response (FFT 2-40 Hz, 0-500 ms) and a damped-cosine fit (f, tau)
      paired        second-over-first ratio for MD direct and E early at each interval, with the first pulse's own
                    tail subtracted (pair trace minus single trace)
      amplitude     E early / E bulk / MD direct per amplitude; log-log slope of |E early| on amplitude
      trains        observed over linear-superposition prediction of the summed response over the train + 200 ms
      onsets        E early / bulk and MD direct at 1 sigma per task onset
      state         per-trial E bulk response regressed on the pre-pulse (50 ms, sham pass) E rate and MD rate:
                    slope with bootstrap CI and Spearman r. A gain predicts a response that scales with ongoing
                    activity; an offset predicts no dependence
      drive_41hz    inter-trial phase coherence of E and MD at the drive frequency during the drive, pulse pass vs sham
    """
    import json as _json
    import numpy as _np
    from pathlib import Path as _P
    from scipy.optimize import curve_fit as _cf
    from scipy.stats import spearmanr as _sp
    rng = _np.random.default_rng(rng_seed)
    FS = 500.0

    def _load(d):
        d = _P(d)
        return json.load(open(d / "delta_impulse.json")), _np.load(d / "delta_impulse.npz")

    def _sig(z, pre, pop):
        if pop == "MD":
            return FS * 0.5 * (z[pre + "rate_MD1"] + z[pre + "rate_MD2"])      # [T, B] Hz
        return FS * z[pre + "rate_" + pop]

    def _l1(z, tag, pop):
        return _sig(z, "probe__%s__" % tag, pop) - _sig(z, "sham__", pop)

    import json
    ma, za = _load(dir_a)
    out = {"dir_a": str(dir_a), "dir_t": str(dir_t), "dir_g": str(dir_g), "B": int(ma["B"]),
           "sigma_amp_unit": ma.get("sigma_amp_unit")}
    ms = lambda i: 2.0 * i                                                       # substeps -> ms

    def _cen(x, n):
        a = _np.abs(x[:n]); return float(2.0 * (_np.arange(len(a)) * a).sum() / max(a.sum(), 1e-12))

    def _summary(E, M):                                                         # E, M: trial-mean traces from onset
        sm = _np.convolve(M, _np.ones(5) / 5, mode="same")
        k = int(_np.argmin(sm[5:100])) + 5
        return {"E_early_hz": float(E[3:15].mean()), "E_bulk_hz": float(E[30:100].mean()),
                "E_centroid_ms": _cen(E, 150), "MD_direct_hz": float(M[0:5].mean()),
                "MD_post_min_hz": float(sm[k]), "MD_post_min_ms": ms(k),
                "MD_post_mean_25_200ms_hz": float(M[12:100].mean())}

    # ---- amplitude ladder and onsets (A) ----
    conds = {c["tag"]: c for c in ma["conditions"]}
    amp = {}
    for tag, c in conds.items():
        if c["onset_name"] != "delay_early":
            continue
        o = int(c["onset_substep"])
        E, M = _l1(za, tag, "E")[o:].mean(1), _l1(za, tag, "MD")[o:].mean(1)
        amp[str(c["amp_rel_sigma"])] = _summary(E, M)
    ks = sorted(amp, key=float)
    xa = _np.log([float(k) for k in ks]); ya = _np.log([max(abs(amp[k]["E_early_hz"]), 1e-9) for k in ks])
    out["amplitude"] = {"by_sigma": amp, "loglog_slope_E_early": float(_np.polyfit(xa, ya, 1)[0])}
    ons = {}
    for tag, c in conds.items():
        if float(c["amp_rel_sigma"]) != 1.0:
            continue
        o = int(c["onset_substep"]); W = min(390, za["sham__rate_E"].shape[0] - o)
        E, M = _l1(za, tag, "E")[o:o + W].mean(1), _l1(za, tag, "MD")[o:o + W].mean(1)
        ons[c["onset_name"]] = dict(_summary(E, M), onset_ms=ms(o), window_ms=ms(W))
    out["onsets"] = ons

    # ---- state dependence: per-trial response vs pre-pulse activity, 1 sigma at the three delay onsets ----
    st = {}
    for name in ("delay_early", "delay_mid", "delay_late"):
        tag = [t for t, c in conds.items() if c["onset_name"] == name and float(c["amp_rel_sigma"]) == 1.0]
        if not tag:
            continue
        o = int(conds[tag[0]]["onset_substep"])
        resp = _l1(za, tag[0], "E")[o + 30:o + 100].mean(0)                     # [B]
        row = {}
        for pop in ("E", "MD"):
            pre = _sig(za, "sham__", pop)[o - 25:o].mean(0)
            X = _np.c_[_np.ones_like(pre), pre]
            slope = float(_np.linalg.lstsq(X, resp, rcond=None)[0][1])
            bs = []
            for _ in range(n_boot):
                i = rng.integers(0, pre.size, pre.size)
                bs.append(_np.linalg.lstsq(X[i], resp[i], rcond=None)[0][1])
            row["pre_" + pop] = {"slope": slope, "ci95": [float(_np.percentile(bs, 2.5)), float(_np.percentile(bs, 97.5))],
                                 "spearman_r": float(_sp(pre, resp)[0]), "spearman_p": float(_sp(pre, resp)[1]),
                                 "pre_mean_hz": float(pre.mean()), "pre_sd_hz": float(pre.std())}
        row["response_mean_hz"] = float(resp.mean())
        st[name] = row
    out["state"] = st

    if dir_t:
        mt, zt = _load(dir_t)
        tc = {c["tag"]: c for c in mt["conditions"]}
        single = [t for t, c in tc.items() if c.get("train_period_substeps") == 1 and float(c["amp_rel_sigma"]) == 4.0][0]
        o = int(tc[single]["onset_substep"])
        Es, Ms = _l1(zt, single, "E")[o:].mean(1), _l1(zt, single, "MD")[o:].mean(1)
        rsp = _summary(Es, Ms)
        rsp["E_trace_hz"] = Es.tolist(); rsp["MD_trace_hz"] = Ms.tolist()
        out["response"] = rsp
        # state dependence at 4 sigma too (1 sigma responses are small against trial-to-trial variance)
        respT = _l1(zt, single, "E")[o + 30:o + 100].mean(0)
        preT = _sig(zt, "sham__", "E")[o - 25:o].mean(0)
        XT = _np.c_[_np.ones_like(preT), preT]
        bsT = [_np.linalg.lstsq(XT[i], respT[i], rcond=None)[0][1] for i in (rng.integers(0, preT.size, preT.size) for _ in range(n_boot))]
        out["state"]["single_4sigma_delay"] = {"pre_E": {
            "slope": float(_np.linalg.lstsq(XT, respT, rcond=None)[0][1]),
            "ci95": [float(_np.percentile(bsT, 2.5)), float(_np.percentile(bsT, 97.5))],
            "spearman_r": float(_sp(preT, respT)[0]), "spearman_p": float(_sp(preT, respT)[1]),
            "pre_mean_hz": float(preT.mean()), "pre_sd_hz": float(preT.std())},
            "response_mean_hz": float(respT.mean())}
        # ringing
        seg = Es[:250] - Es[:250].mean()
        P = _np.abs(_np.fft.rfft(seg * _np.hanning(250))) ** 2; fr = _np.fft.rfftfreq(250, 1 / FS)
        kk = (fr >= 2) & (fr <= 40); fpk = float(fr[kk][P[kk].argmax()])
        t = _np.arange(5, 250) * 2e-3
        try:
            f_ = lambda tt, A, tau, f, ph, c: A * _np.exp(-tt / tau) * _np.cos(2 * _np.pi * f * tt + ph) + c
            p, _ = _cf(f_, t, Es[5:250], p0=[float(_np.abs(Es[5:50]).max()), 0.08, fpk, 0.0, 0.0], maxfev=20000)
            pred = f_(t, *p); r2 = 1 - ((Es[5:250] - pred) ** 2).sum() / max(((Es[5:250] - Es[5:250].mean()) ** 2).sum(), 1e-12)
            fit = {"f_hz": float(abs(p[2])), "tau_ms": float(abs(p[1]) * 1e3), "r2": float(r2)}
        except Exception as ex:
            fit = {"error": str(ex)}
        out["ringing"] = {"fft_peak_hz": fpk, "damped_fit": fit}
        # paired pulses and trains (4 sigma)
        # Paired pulses and trains (4 sigma). Every ratio is bootstrapped over trials (single, pair and sham passes
        # share the same trials, so indices are resampled jointly). Train summation is a MAGNITUDE ratio
        # ||observed|| / ||linear superposition|| (L2 over the train + 200 ms): a SIGNED sum is ill-conditioned here
        # because the single-pulse E response is excitation then inhibition and integrates to about zero
        # (measured s456: signed ratios of ~15). The MD per-pulse ratio is last pulse over first, 0-6 ms each.
        sE_tr, sM_tr = _l1(zt, single, "E")[o:], _l1(zt, single, "MD")[o:]      # [T', B]
        Bt = sE_tr.shape[1]
        boots = [rng.integers(0, Bt, Bt) for _ in range(n_boot)]

        def _ci(fn):
            v = _np.array([fn(i) for i in boots]); v = v[_np.isfinite(v)]
            return [float(_np.percentile(v, 2.5)), float(_np.percentile(v, 97.5))] if v.size else [None, None]
        pp, tr = {}, {}
        for tag, c in tc.items():
            if float(c["amp_rel_sigma"]) != 4.0 or c.get("train_period_substeps") == 1:
                continue
            dl = [int(x) for x in c["delivered_global_substeps"]]
            pE, pM = _l1(zt, tag, "E"), _l1(zt, tag, "MD")                        # [T, B]
            if len(dl) == 2:
                d = dl[1] - dl[0]

                def _ppr(idx, d=d, dl=dl, pE=pE, pM=pM):
                    Si, Mi = sE_tr[:, idx].mean(1), sM_tr[:, idx].mean(1)
                    PE, PM = pE[:, idx].mean(1), pM[:, idx].mean(1)
                    secM = PM[dl[1]:dl[1] + 5].mean() - Mi[d:d + 5].mean()
                    secE = PE[dl[1] + 3:dl[1] + 15].mean() - Si[d + 3:d + 15].mean()
                    return secM / Mi[0:5].mean(), secE / Si[3:15].mean()
                allidx = _np.arange(Bt); m0, e0 = _ppr(allidx)
                pp["%d_ms" % ms(d)] = {"ppr_MD_direct": float(m0), "ppr_MD_direct_ci95": _ci(lambda i: _ppr(i)[0]),
                                       "ppr_E_early": float(e0), "ppr_E_early_ci95": _ci(lambda i: _ppr(i)[1])}
            else:
                n = pE.shape[0]; W = min(dl[-1] - dl[0] + 100, n - dl[0])

                def _sum(idx, dl=dl, W=W, pE=pE, pM=pM):
                    Si, Mi = sE_tr[:, idx].mean(1), sM_tr[:, idx].mean(1)
                    linE = _np.zeros(W); linM = _np.zeros(W)
                    for x in dl:
                        k = x - dl[0]; m = min(W - k, Si.size)
                        linE[k:k + m] += Si[:m]; linM[k:k + m] += Mi[:m]
                    oE, oM = pE[dl[0]:dl[0] + W, idx].mean(1), pM[dl[0]:dl[0] + W, idx].mean(1)
                    pm = [pM[x:x + 3, idx].mean() for x in (dl[0], dl[-1])]
                    return (_np.linalg.norm(oE) / _np.linalg.norm(linE), _np.linalg.norm(oM) / _np.linalg.norm(linM),
                            pm[1] / pm[0])
                allidx = _np.arange(Bt); rE, rM, lf = _sum(allidx)
                tr["%.1f_hz_%d_pulses" % (1000.0 / ms(dl[1] - dl[0]), len(dl))] = {
                    "E_magnitude_over_linear": float(rE), "E_ci95": _ci(lambda i: _sum(i)[0]),
                    "MD_magnitude_over_linear": float(rM), "MD_ci95": _ci(lambda i: _sum(i)[1]),
                    "MD_last_over_first_pulse": float(lf), "MD_last_over_first_ci95": _ci(lambda i: _sum(i)[2]),
                    "window_ms": ms(W)}
        out["paired"] = pp; out["trains"] = tr

    if dir_g:
        mg, zg = _load(dir_g)
        dg = {}
        for c in mg["conditions"]:
            tag = c["tag"]; a, b = int(c["train_on_substep"]) + 25, int(c["train_off_substep"])
            f0 = 1000.0 / ms(int(c["train_period_substeps"]))
            n = b - a; tt = _np.arange(n) / FS; ph = _np.exp(-2j * _np.pi * f0 * tt)
            row = {"f0_hz": f0}
            for pop in ("E", "MD"):
                for lab, pre in (("pulse", "probe__%s__" % tag), ("sham", "sham__")):
                    x = _sig(zg, pre, pop)[a:b]
                    x = x - x.mean(0)
                    cplx = (x * ph[:, None]).sum(0)
                    row["itc_%s_%s" % (pop, lab)] = float(_np.abs((cplx / _np.maximum(_np.abs(cplx), 1e-12)).mean()))
                    row["evoked_amp_%s_%s" % (pop, lab)] = float(_np.abs(cplx.mean()) / n)
            dg[str(c["amp_rel_sigma"])] = row
        out["drive_41hz"] = dg

    dst = _P(out_json) if out_json else _P(dir_a) / "fig2_pulse_measures.json"
    dst.write_text(_json.dumps(out, indent=1, default=float))
    print("[FIG2P] wrote %s" % dst)
    return out


def md_pfc_amplitude_coherence_spectrum(z, window="delay", lfp_a="lfp_md1", lfp_b="lfp_e", nperseg=256,
                                        remove_evoked=True, fmin=4.0, fmax=80.0,
                                        bands=(("theta", 4, 8), ("alpha", 8, 13), ("beta", 13, 30),
                                               ("gamma", 30, 80)), n_boot=0, boot_seed=0):
    """FIGURE 1 rows C and E: MD-PFC AMPLITUDE coherence (magnitude-squared) spectrum, ONE definition for both.

    Added by the fig1 lane 2026-09-16. WHY: panel C drew the n1024 spectrum on lfp_e vs lfp_md1 while panel E drew
    the size ladder on the MD-free Mazzoni field, so the SAME model at the SAME size read additive theta 0.99 in C
    and 0.23 in E. One function, one field pair, one window now feeds both.

    METHOD = realism_battery.md_pfc_coherence (the G6 instrument): window cut from the dump epoch arrays,
    evoked response removed per sample (trial mean), Welch/CSD per trial (hann, nperseg 256, 50 pct overlap),
    spectra AVERAGED OVER TRIALS, MSC = |<Sxy>|^2 / (<Sxx><Syy>). Band value = MEAN over bins in [lo, hi).

    MEASURED on the matched PDLAD family (all 1536 trials, lfp_e vs lfp_md1), theta:
        delay window  hybrid 0.330 / 0.619 / 0.713 / 0.786 (n256/512/1024/2048), additive 0.993 / 0.968 / 0.989 / 0.999
        full trial    hybrid 0.738 / 0.564 / 0.504 / 0.291                          additive 0.988 / 0.956 / 0.986 / 0.997
    THE HYBRID SIZE TREND REVERSES WITH THE WINDOW. The delay window is the G6 convention and was the window of the
    pre-existing panel-C spectrum; it was not chosen for its trend. Quote the window with the number.
    lfp_e contains the MD additive current onto PFC-E, so additive near 1.0 is partly by construction; that is the
    additive mechanism and a real electrode would record it. The MD-free field gives additive theta 0.23.
    """
    import numpy as _np
    from scipy.signal import welch as _welch, csd as _csd
    x = _np.asarray(z[lfp_a], dtype=float)
    y = _np.asarray(z[lfp_b], dtype=float)
    T = x.shape[0]
    sub = max(1, T // _epoch_frame(z, "epoch_response_off", 82, ctx="md_pfc_amplitude_coherence_spectrum"))
    W = {"delay": ("epoch_cue_stimulus_off", 42, "epoch_stimulus_on", 72),
         "cue": ("epoch_cue_stimulus_on", 2, "epoch_cue_stimulus_off", 42),
         "full": None}[window]
    if W is None:
        a, b = 0, T
    else:
        a = _epoch_frame(z, W[0], W[1], ctx="md_pfc_amplitude_coherence_spectrum") * sub
        b = _epoch_frame(z, W[2], W[3], ctx="md_pfc_amplitude_coherence_spectrum") * sub
    fs = float(_np.asarray(z["fs_substep_hz"]).flat[0]) if "fs_substep_hz" in z else 500.0
    x = x[a:b]; y = y[a:b]
    if remove_evoked:
        x = x - x.mean(1, keepdims=True); y = y - y.mean(1, keepdims=True)
    nper = min(b - a, nperseg)
    f, Pxx = _welch(x, fs=fs, nperseg=nper, axis=0)
    _, Pyy = _welch(y, fs=fs, nperseg=nper, axis=0)
    _, Pxy = _csd(x, y, fs=fs, nperseg=nper, axis=0)
    msc = _np.abs(Pxy.mean(1)) ** 2 / (Pxx.mean(1) * Pyy.mean(1) + 1e-30)
    sel = (f >= fmin) & (f <= fmax)
    out = {"freq": f[sel], "msc": msc[sel], "window": window, "window_substeps": (int(a), int(b)),
           "fields": (lfp_a, lfp_b), "n_trials": int(x.shape[1]),
           "bands": {nm: float(msc[(f >= lo) & (f < hi)].mean()) for nm, lo, hi in bands}}
    if n_boot:
        # Trial bootstrap: resample trials with replacement, recompute the trial-averaged MSC. 95 % percentile band.
        rng = _np.random.default_rng(boot_seed)
        nt = x.shape[1]
        bs = _np.empty((n_boot, int(sel.sum())))
        bb = {nm: _np.empty(n_boot) for nm, _, _ in bands}
        for i in range(n_boot):
            ix = rng.integers(0, nt, nt)
            m = _np.abs(Pxy[:, ix].mean(1)) ** 2 / (Pxx[:, ix].mean(1) * Pyy[:, ix].mean(1) + 1e-30)
            bs[i] = m[sel]
            for nm, lo, hi in bands:
                bb[nm][i] = m[(f >= lo) & (f < hi)].mean()
        out["msc_ci"] = (_np.percentile(bs, 2.5, axis=0), _np.percentile(bs, 97.5, axis=0))
        out["bands_ci"] = {nm: (float(_np.percentile(v, 2.5)), float(_np.percentile(v, 97.5))) for nm, v in bb.items()}
        out["n_boot"] = int(n_boot)
    return out


def md_pfc_phase_coherence_spectrum(z, window="delay", lfp_a="lfp_md1", lfp_b="lfp_e", nperseg=256,
                                    remove_evoked=True, fmin=4.0, fmax=80.0,
                                    bands=(("theta", 4, 8), ("alpha", 8, 13), ("beta", 13, 30), ("gamma", 30, 80)),
                                    n_boot=0, boot_seed=0, shuffle_null=0):
    """MD-PFC PHASE coherence spectrum: |mean over trials of exp(i * phase(Sxy_trial))| per frequency.

    Added by the Fig 1 PI-rework lane 2026-11-11 as the phase counterpart of md_pfc_amplitude_coherence_spectrum
    (same window cut, same evoked removal, same Welch/CSD settings, so the two share one definition of everything
    except what they average). Amplitude coherence weights each trial by its power; this measure ignores amplitude
    and asks only whether the MD-PFC phase difference at a frequency is consistent across trials (a phase-locking
    value of the per-trial cross-spectrum). Chance level for n trials is about sqrt(pi/4)/sqrt(n).
    Not the imaginary part of coherence (banned wording): the full complex cross-spectrum phase is used.
    n_boot: trial bootstrap 95 pct band. shuffle_null: number of trial-pairing shuffles (MD of trial i with PFC of
    trial j != i); returns the 95th percentile band of the shuffled spectrum, the chance level for this n.
    """
    import numpy as _np
    from scipy.signal import csd as _csd
    x = _np.asarray(z[lfp_a], dtype=float)
    y = _np.asarray(z[lfp_b], dtype=float)
    T = x.shape[0]
    sub = max(1, T // _epoch_frame(z, "epoch_response_off", 82, ctx="md_pfc_phase_coherence_spectrum"))
    W = {"delay": ("epoch_cue_stimulus_off", 42, "epoch_stimulus_on", 72),
         "cue": ("epoch_cue_stimulus_on", 2, "epoch_cue_stimulus_off", 42), "full": None}[window]
    if W is None:
        a, b = 0, T
    else:
        a = _epoch_frame(z, W[0], W[1], ctx="md_pfc_phase_coherence_spectrum") * sub
        b = _epoch_frame(z, W[2], W[3], ctx="md_pfc_phase_coherence_spectrum") * sub
    fs = float(_np.asarray(z["fs_substep_hz"]).flat[0]) if "fs_substep_hz" in z else 500.0
    x = x[a:b]; y = y[a:b]
    if remove_evoked:
        x = x - x.mean(1, keepdims=True); y = y - y.mean(1, keepdims=True)
    nper = min(b - a, nperseg)
    f, Pxy = _csd(x, y, fs=fs, nperseg=nper, axis=0)
    ph = Pxy / (_np.abs(Pxy) + 1e-30)                       # (F, trials) unit phasors of the per-trial cross-spectrum
    sel = (f >= fmin) & (f <= fmax)
    pcs = _np.abs(ph.mean(1))
    out = {"freq": f[sel], "pcoh": pcs[sel], "window": window, "window_substeps": (int(a), int(b)),
           "fields": (lfp_a, lfp_b), "n_trials": int(x.shape[1]),
           "bands": {nm: float(pcs[(f >= lo) & (f < hi)].mean()) for nm, lo, hi in bands}}
    rng = _np.random.default_rng(boot_seed)
    nt = x.shape[1]
    if n_boot:
        bs = _np.empty((n_boot, int(sel.sum()))); bb = {nm: _np.empty(n_boot) for nm, _, _ in bands}
        for i in range(n_boot):
            m = _np.abs(ph[:, rng.integers(0, nt, nt)].mean(1))
            bs[i] = m[sel]
            for nm, lo, hi in bands:
                bb[nm][i] = m[(f >= lo) & (f < hi)].mean()
        out["pcoh_ci"] = (_np.percentile(bs, 2.5, axis=0), _np.percentile(bs, 97.5, axis=0))
        out["bands_ci"] = {nm: (float(_np.percentile(v, 2.5)), float(_np.percentile(v, 97.5))) for nm, v in bb.items()}
    if shuffle_null:
        sh = _np.empty((shuffle_null, int(sel.sum()))); sb = {nm: _np.empty(shuffle_null) for nm, _, _ in bands}
        for i in range(shuffle_null):
            perm = (_np.arange(nt) + int(rng.integers(1, nt))) % nt     # cyclic shift by a random nonzero offset: no trial keeps its own partner
            _, Ps = _csd(x, y[:, perm], fs=fs, nperseg=nper, axis=0)
            m = _np.abs((Ps / (_np.abs(Ps) + 1e-30)).mean(1))
            sh[i] = m[sel]
            for nm, lo, hi in bands:
                sb[nm][i] = m[(f >= lo) & (f < hi)].mean()
        out["pcoh_null95"] = _np.percentile(sh, 95, axis=0)
        out["bands_null95"] = {nm: float(_np.percentile(v, 95)) for nm, v in sb.items()}
    return out


def zhang_tdr_state_space(z, pops=("e", "pv", "som", "vip"), npc=12, smooth_frames=3, n_split=5,
                          rng_seed=0, order=("rule", "choice", "context"), correct_only=True,
                          vars=("context", "rule", "choice"), search_epochs=None, return_trials=False):
    """ZHANG 2025 Fig 3a-b STATE SPACE (targeted dimensionality reduction, Mante 2013), with held-out separation.

    Added by the fig1 lane 2026-09-16 for Figure 1 row F. Zhang Fig 3a-b: condition-average population
    trajectories, correct trials, from cue onset to the end of the target period, projected on the RULE and CHOICE
    axes, origin = cue onset, one panel per cueing context.

    NAMES ARE ZHANG NAMES (see zhang_tuning_2x2): CONTEXT = dump `rule` (0 HL/CAC, 1 RDM); RULE = attended
    modality (targets 1,2 vision / 3,4 audition); CHOICE = (targets - 1) % 2.

    METHOD. 20 ms frame counts, boxcar smoothed, z-scored per unit over the analysed trials and frames. Per frame,
    least squares of each unit on [context, rule, choice] coded +/-1 plus intercept. Denoise the coefficient
    vectors with the top `npc` PCs of the 8 condition means. Each variable's axis is its denoised coefficient at
    the frame of maximal norm, context and rule searched in cue+delay, choice in target+response. Axes are
    QR-orthogonalised in `order`. SEPARATION is held out: axes fit on half the trials, single trials of the other
    half projected, d' per frame averaged within each epoch, repeated `n_split` times.

    MEASURED on CANON2_N28_s456 E50 (3S_s456_healthy_20260915_094916), PFC all types, held-out d':
        rule    cue 3.74  delay 1.67  target -0.09
        context cue 0.56  delay 0.38  target 0.47     (MD population, preliminary split: 0.85 / 0.91 / 0.91)
        choice  target 1.17  response 1.44
    PFC carries the rule and holds the context weakly, which is the PFC/MD split of Zhang Fig 2j.

    [2026-10-02] vars= picks the regressors and the condition grid (default unchanged). volatile_4afc models
    (v2) use vars=("context", "choice"), order=("context", "choice"): their hidden context fixes the attended
    modality, so "rule" would duplicate "context" and leave empty conditions.

    [2026-11-11] search_epochs=None keeps the default windows above. A dict {var: (epoch_lo, epoch_hi)} with epoch names
    from cue/delay/target/response/end overrides the frame range in which that variable's axis (max-norm frame) is
    searched, e.g. {"context": ("delay", "end")} fits the context axis on the late code instead of the cue code. Fig 1 G
    (v2): the PFC context code flips sign between the cue and the late delay/target, so a cue-fitted axis reverses.
    return_trials=True adds "trial_proj" (kept trials, frames, len(order); in-sample, axes from the full fit, for drawing
    single trials), "trial_labels" (dict var -> 0/1 per kept trial). Nothing else changes.
    """
    import numpy as _np
    import itertools as _it
    ctx_all = _np.asarray(z["rule"]).astype(int).ravel()
    tg = _np.asarray(z["targets"]).astype(int).ravel()
    keep = _np.asarray(z["is_correct"]).astype(bool).ravel() if correct_only else _np.ones(tg.size, bool)
    idx = _np.where(keep)[0]
    lab = {"context": ctx_all[idx], "rule": (tg[idx] >= 3).astype(int), "choice": ((tg[idx] - 1) % 2).astype(int)}
    blocks = []
    for p in pops:
        s = _np.asarray(z["spike_" + p])
        T = s.shape[0]; sub = max(1, int(round(T / 82.0)))
        s = s[: (T // sub) * sub, idx, :]
        blocks.append(s.reshape(T // sub, sub, len(idx), s.shape[2]).sum(1).astype(_np.float32))
    X = _np.concatenate(blocks, axis=2)                                   # (frames, trials, units)
    if smooth_frames > 1:
        k = _np.ones(smooth_frames) / smooth_frames
        X = _np.apply_along_axis(lambda v: _np.convolve(v, k, mode="same"), 0, X)
    f_cue = _epoch_frame(z, "epoch_cue_stimulus_on", 2, ctx="zhang_tdr_state_space")
    f_del = _epoch_frame(z, "epoch_cue_stimulus_off", 42, ctx="zhang_tdr_state_space")
    f_tgt = _epoch_frame(z, "epoch_stimulus_on", 72, ctx="zhang_tdr_state_space")
    f_rsp = _epoch_frame(z, "epoch_response_on", 77, ctx="zhang_tdr_state_space")
    f_end = _epoch_frame(z, "epoch_response_off", 82, ctx="zhang_tdr_state_space")
    EP = {"cue": (f_cue, f_del), "delay": (f_del, f_tgt), "target": (f_tgt, f_rsp), "response": (f_rsp, f_end)}
    SEARCH = {"context": (f_cue, f_tgt), "rule": (f_cue, f_tgt), "choice": (f_tgt, f_end)}
    if search_epochs:
        _ef = {"cue": f_cue, "delay": f_del, "target": f_tgt, "response": f_rsp, "end": f_end}
        for _v, (_a, _b) in search_epochs.items():
            SEARCH[_v] = (_ef[_a], _ef[_b])
    VARS = tuple(vars)
    conds = list(_it.product((0, 1), repeat=len(VARS)))                     # default order = c, r, h nested

    def _fit(tr):
        Xt = X[:, tr, :]
        mu = Xt[f_cue:f_end].mean((0, 1)); sd = Xt[f_cue:f_end].std((0, 1)) + 1e-6
        Z = (Xt - mu) / sd
        F = _np.stack([2 * lab[v][tr] - 1 for v in VARS] + [_np.ones(len(tr))], 1)
        B = _np.einsum("vn,tnu->tvu", _np.linalg.pinv(F), Z)               # (frames, 4, units)
        Xc = _np.stack([Z[:, _np.logical_and.reduce([lab[v][tr] == cv for v, cv in zip(VARS, cd)]), :].mean(1)
                        for cd in conds])                                   # (2^len(VARS), frames, units)
        M = Xc[:, f_cue:f_end].reshape(-1, Xc.shape[2]); M = M - M.mean(0)
        _, S, Vt = _np.linalg.svd(M, full_matrices=False)
        D = Vt[:npc].T @ Vt[:npc]
        vec = {}
        for j, v in enumerate(VARS):
            Bp = B[:, j, :] @ D
            lo, hi = SEARCH[v]
            vec[v] = Bp[lo + int(_np.argmax(_np.linalg.norm(Bp[lo:hi], axis=1)))]
        Q, _ = _np.linalg.qr(_np.stack([vec[o] for o in order], 1))
        for k in range(Q.shape[1]):
            if Q[:, k] @ vec[order[k]] < 0:
                Q[:, k] *= -1
        return mu, sd, Q, Xc, float((S[:npc] ** 2).sum() / (S ** 2).sum())

    mu, sd, Q, Xc, ve = _fit(_np.arange(len(idx)))
    proj = _np.einsum("ctu,uk->ctk", Xc, Q)                                  # (8, frames, 3) in `order`
    _trial = ({"trial_proj": _np.einsum("tnu,uk->ntk", (X - mu) / sd, Q), "trial_labels": {v: lab[v] for v in VARS}}
              if return_trials else {})
    rng = _np.random.default_rng(rng_seed)
    dp = {v: {e: [] for e in EP} for v in VARS}
    dpt = {v: [] for v in VARS}           # [2026-09-29] per-frame held-out d', for "when does each variable separate"
    dptl = {v: [] for v in VARS}          # [2026-09-29] same, but on an axis fitted AT EACH FRAME (see below)
    for _ in range(n_split):
        perm = rng.permutation(len(idx)); A, Bh = perm[: len(perm) // 2], perm[len(perm) // 2:]
        muA, sdA, QA, _, _ = _fit(A)
        P = _np.einsum("tnu,uk->tnk", (X[:, Bh, :] - muA) / sdA, QA)
        for v in VARS:
            j = order.index(v); lv = lab[v][Bh]
            g0, g1 = P[:, lv == 0, j], P[:, lv == 1, j]
            per_t = (g1.mean(1) - g0.mean(1)) / _np.sqrt(0.5 * (g0.var(1) + g1.var(1)) + 1e-12)
            dpt[v].append(per_t)
            for e, (lo, hi) in EP.items():
                dp[v][e].append(float(_np.mean(per_t[lo:hi])))
        # TIME-LOCAL AXIS. The fixed axis above is taken at ONE frame (max coefficient norm). If the code for a
        # variable ROTATES over the trial (Zhang 2025 Fig 2i: the delay rule code is a SEQUENCE of PFC cells), a
        # fixed axis loses it even though the information is still there. Here the axis is the denoised regression
        # coefficient of that variable at the SAME frame, fitted on half A and scored on held-out half B.
        ZA = (X[:, A, :] - muA) / sdA; ZB = (X[:, Bh, :] - muA) / sdA
        FA = _np.stack([2 * lab[v][A] - 1 for v in VARS] + [_np.ones(len(A))], 1)
        BA = _np.einsum("vn,tnu->tvu", _np.linalg.pinv(FA), ZA)             # (frames, 4, units)
        for jv, v in enumerate(VARS):
            ax_t = BA[:, jv, :]
            ax_t = ax_t / (_np.linalg.norm(ax_t, axis=1, keepdims=True) + 1e-12)
            pb = _np.einsum("tnu,tu->tn", ZB, ax_t)
            lv = lab[v][Bh]
            g0, g1 = pb[:, lv == 0], pb[:, lv == 1]
            dptl[v].append((g1.mean(1) - g0.mean(1)) / _np.sqrt(0.5 * (g0.var(1) + g1.var(1)) + 1e-12))
    return {**_trial, "proj": proj, "axes": tuple(order), "conds": _np.array(conds), "cond_columns": VARS,
            "epoch_frames": EP, "var_explained_npc": ve, "npc": npc, "n_trials": int(len(idx)),
            "n_units": int(X.shape[2]), "pops": tuple(pops),
            "heldout_dprime": {v: {e: float(_np.mean(x)) for e, x in d.items()} for v, d in dp.items()},
            "heldout_dprime_t": {v: _np.mean(_np.stack(x), 0) for v, x in dpt.items()},
            "heldout_dprime_t_local": {v: _np.mean(_np.stack(x), 0) for v, x in dptl.items()}}


def virtual_circuit_divergence(W, G, ctx, frames=None, rest=0.5, per_trial_mean=True, n_perm=200,
                               top_frac=0.10, rng_seed=0, return_M=False):
    """FIGURE 2 PANEL C (virtual circuits, 2026-09-29): does MD's gain select a different EFFECTIVE cortical circuit in
    each context, inside the same structural wiring?

    ZCAN-family form (gain_ee_only, gain_src_md2): the E<-E current is g_i * g_j * W_ij * s_j, so the effective circuit
    on a trial is W o (g g^T), and averaged over the trials of one context it is W o E_c[g g^T].
      W    structural E<-E block [N_post, N_pre] (checkpoint weight_hh[:n_e, :n_e]; post-Dale, non-negative)
      G    recorded E gain [T, B, N] (frame means of norse `_g_record_full`, sliced to E cells)
      ctx  hidden context per trial [B] (0/1)
      frames  frame indices of the window to score (None = all)
      rest    gain when MD is silent (sigmoid gate rest 0.5 on ZCAN3), used for the MD-set share
      per_trial_mean  True: E[g g^T] from each trial's window-mean g (fast; ignores within-window co-fluctuation of g).
                      False: exact frame-level E[g g^T].
    Returns
      d_ctx          ||W o (M0 - M1)|| / mean(||W o M0||, ||W o M1||): how different the two contexts' circuits are
      d_null_mean, d_null_p95, p_perm   the same statistic with context labels permuted n_perm times
      d_within       split-half distance inside each context (a circuit against itself), mean of the two contexts
      md_share       ||W o (E[gg^T] - rest^2)|| / ||W o E[gg^T]||: share of the effective circuit MD sets above rest
      edge_jaccard   overlap of the top `top_frac` effective edges between contexts, with its permutation null mean
    Kill condition fixed before any model run (spec section 12, C G6): if d_ctx does not exceed its permutation null
    (p_perm < 0.05) in the late delay on at least 2 of 3 seeds, the Fig 2 headline is escalated to the user, not re-tuned.
    REUSE (RULE 0b): the algebra M = D_g W D_g = W o g g^T is the one verified in _mech_data/_spectral/m6_spectral.py
    (its docstring cites the norse lines). Spectra per context are NOT re-implemented here: pass return_M=True and feed
    out["C0"], out["C1"] (the two effective circuits) to m6_spectral.nonnormality / tau_intrinsic.
    VERIFIED ON THE ZCAN3 SOURCE 2026-09-29 (workpc ZHANGSW norse :4503-4504, :4760-4768): g_pre = g_post = g_zhang,
    E<-E current = g_post_i * sum_j W_ij g_pre_j x_j s_j (x_j = E short-term depression, applied to the spikes BEFORE the
    pre-gain snapshot, norse :4129-4133/:4147), so this function scores the MD-set part W o E[g g^T]; STD is excluded
    (spec section 12 user decision 1). W is [post, pre] but M is symmetric, so the convention does not change the result.
    d_shape = sqrt(2 - 2 cos_F(C0, C1)), the Frobenius cosine train.py's [W_EFF] diagnostic used (:20886-20901); cos_F is
    returned so the SIZE (cosine) is quoted beside the significance.
    NULLS, BOTH REPORTED, NEITHER CHOSEN AFTER THE FACT (reuse audit 2026-09-29): p_perm_shape (context-label permutation),
    d_shape_within (split-half inside each context, the spec section 12 'within-context null'), and p_cellshuf (cell-shuffled
    gain pattern against fixed wiring, m6_validate's control). The kill applies to d_shape against the within-context
    reference AND p_perm_shape, on >= 2 of 3 seeds.
    CAPTURE VALIDITY: `_g_record_full` is appended at norse :4531, BEFORE the arm hooks at :4561-4574 (mult_off,
    eval_l_gain_scale, mult weight). The recorded g is the APPLIED g only for intact and MD-silencing arms; under a hook
    arm it is the pre-hook g and this function would score a circuit the model never ran.
    d_within is split-half at HALF the trials of each context, so its sampling noise exceeds d_null's; it is an upper
    reference, and p_perm against d_null is the test.
    LEVEL VERSUS SHAPE (found on the first ZCAN3 render, 2026-09-29: every entry of the E4 context-difference matrix
    was positive). d_ctx counts a uniform gain LEVEL change between contexts (the same circuit turned up) as divergence.
    "A different working circuit per context" is a claim about SHAPE, so the headline is d_shape: each context's
    effective circuit scaled to unit Frobenius norm before the difference, with its own permutation null (p_perm_shape).
    level_ratio = ||W o M0|| / ||W o M1|| reports the level part separately. The Kill condition above applies to
    d_shape.
    """
    import numpy as _np
    rng = _np.random.default_rng(rng_seed)
    W = _np.asarray(W, dtype=_np.float64)
    G = _np.asarray(G, dtype=_np.float64)
    ctx = _np.asarray(ctx).astype(int).ravel()
    T, B, N = G.shape
    if W.shape != (N, N):
        raise ValueError("W is %s but G has N=%d cells" % (W.shape, N))
    if ctx.size != B or set(_np.unique(ctx).tolist()) - {0, 1}:
        raise ValueError("ctx must be a 0/1 label per trial")
    fr = _np.arange(T) if frames is None else _np.asarray(list(frames), dtype=int)
    S = G[fr]                                                   # [F, B, N]
    Y = S.mean(axis=0) if per_trial_mean else None              # [B, N]

    def _M(trials):
        X = Y[trials] if per_trial_mean else S[:, trials, :].reshape(-1, N)
        return (X.T @ X) / float(X.shape[0])

    def _d(A, Bm):
        Ea, Eb = W * A, W * Bm
        return float(_np.linalg.norm(Ea - Eb) / (0.5 * (_np.linalg.norm(Ea) + _np.linalg.norm(Eb)) + 1e-30))

    def _ds(A, Bm):
        # SHAPE divergence: each context's effective circuit scaled to unit Frobenius norm first, so a uniform gain
        # LEVEL change between contexts (same circuit, turned up) scores 0. Range [0, 2].
        Ea, Eb = W * A, W * Bm
        return float(_np.linalg.norm(Ea / (_np.linalg.norm(Ea) + 1e-30) - Eb / (_np.linalg.norm(Eb) + 1e-30)))

    def _top(E):
        v = _np.abs(E).ravel()
        k = max(1, int(top_frac * _np.count_nonzero(v)))
        return set(_np.argpartition(-v, k - 1)[:k].tolist())

    def _jac(A, Bm):
        a, b = _top(W * A), _top(W * Bm)
        return len(a & b) / float(max(1, len(a | b)))

    i0, i1 = _np.nonzero(ctx == 0)[0], _np.nonzero(ctx == 1)[0]
    if min(i0.size, i1.size) < 4:
        raise ValueError("need at least 4 trials per context")
    M0, M1 = _M(i0), _M(i1)
    d = _d(M0, M1)
    ds = _ds(M0, M1)
    jac = _jac(M0, M1)
    null_d, null_s, null_j = [], [], []
    for _ in range(int(n_perm)):
        p = rng.permutation(ctx)
        A, Bm = _M(_np.nonzero(p == 0)[0]), _M(_np.nonzero(p == 1)[0])
        null_d.append(_d(A, Bm))
        null_s.append(_ds(A, Bm))
        if len(null_j) < 50:
            null_j.append(_jac(A, Bm))
    null_d, null_s = _np.asarray(null_d), _np.asarray(null_s)
    # CELL-SHUFFLED-GAIN null (ported from _spectral/m6_validate.py:124-127, reuse audit 2026-09-29): one permutation of
    # cell identity applied to BOTH contexts' gain structure keeps W fixed and each context's gain distribution intact,
    # and breaks only the alignment of the gain pattern with the wiring. TWO-SIDED, found by its first planted test
    # (VC4, 2026-09-29, FAILED as written): a context gain that lands on the wiring's DOMINANT block changes the circuit's
    # SHAPE LESS than a relabelled pattern (it mostly rescales the part that already dominates), so alignment can put the
    # observed value at the BOTTOM of this null. Report cellshuf_percentile (share of shuffles below the observed value)
    # and the two-sided p; no directional claim without a stated reason.
    null_c = []
    for _ in range(int(n_perm)):
        pi = rng.permutation(N)
        null_c.append(_ds(M0[_np.ix_(pi, pi)], M1[_np.ix_(pi, pi)]))
    null_c = _np.asarray(null_c)
    within, within_s = [], []
    for idx in (i0, i1):
        q = rng.permutation(idx)
        h = q.size // 2
        Ma, Mb = _M(q[:h]), _M(q[h:2 * h])
        within.append(_d(Ma, Mb))
        within_s.append(_ds(Ma, Mb))
    Mall = _M(_np.arange(B))
    md_share = float(_np.linalg.norm(W * (Mall - rest ** 2)) / (_np.linalg.norm(W * Mall) + 1e-30))
    return {"d_ctx": d, "d_null_mean": float(null_d.mean()), "d_null_p95": float(_np.percentile(null_d, 95)),
            "p_perm": float((1 + (null_d >= d).sum()) / (1 + null_d.size)), "d_within": float(_np.mean(within)),
            "md_share": md_share, "edge_jaccard": float(jac), "edge_jaccard_null_mean": float(_np.mean(null_j)),
            "d_shape": ds, "d_shape_null_mean": float(null_s.mean()), "d_shape_null_p95": float(_np.percentile(null_s, 95)),
            "p_perm_shape": float((1 + (null_s >= ds).sum()) / (1 + null_s.size)),
            "level_ratio": float(_np.linalg.norm(W * M0) / (_np.linalg.norm(W * M1) + 1e-30)),
            "d_shape_within": float(_np.mean(within_s)), "cos_F": float(1.0 - ds ** 2 / 2.0),
            "d_shape_cellshuf_mean": float(null_c.mean()), "d_shape_cellshuf_p95": float(_np.percentile(null_c, 95)),
            "cellshuf_percentile": float((null_c < ds).mean()),
            "p_cellshuf": float(min(1.0, 2.0 * min((1 + (null_c >= ds).sum()) / (1 + null_c.size),
                                                   (1 + (null_c <= ds).sum()) / (1 + null_c.size)))),
            "n_frames": int(fr.size), "n_trials": [int(i0.size), int(i1.size)], "per_trial_mean": bool(per_trial_mean),
            **({"C0": W * M0, "C1": W * M1} if return_M else {})}


def readout_null_potent_timecourse(Wr, X, labels, n_split=20, n_rand=50, axis=None, rng_seed=0, n_perm_energy=50):
    """FIGURE 2 PANEL F (hold and release, 2026-09-29): is the context held in cortical activity the readout cannot see
    (readout-NULL) and released at the choice into activity it reads (readout-POTENT)?

      Wr      linear readout input weights [K, N] (zhang_readout: shared_head input_weights, K = 4 outputs)
      X       per-frame activity feeding the readout [T, B, N] (spike counts or rates, same cell order as Wr columns)
      labels  binary label per trial [B] (the hidden context)
      axis    optional [N] direction scored on its own (e.g. the modality axis w2 + w3 - w0 - w1)
    Adding the same vector to every output row changes no argmax, so the decision-POTENT space is the row space of
    Wr minus its mean row (rank K-1); the mean row (COMMON MODE) is scored separately; NULL is everything orthogonal to
    both. Per frame and per stratified half split, the label direction is the train-half class-mean difference inside a
    subspace, the held-out half is projected on it, and the score is signed d-prime = (m1 - m0) / sqrt((v1 + v0) / 2).
    CONTROL: n_rand random subspaces of the same dimension as the potent space, drawn inside the null space. A potent
    score above that control means the readout's own directions carry the label beyond what any (K-1)-D slice would.

    DIMENSION BIAS, found by the planted-effect test on its first run (2026-09-29): a d-prime computed along a direction
    ESTIMATED inside the null space (N - K dims) is attenuated by estimation noise that grows with dimension, so "null"
    d-prime cannot be compared with "potent" d-prime (K-1 dims). The planted null signal of 1.5 SD read 0.93. The
    dimension-fair quantity is the SPLIT-HALF SIGNAL ENERGY: with class-mean differences D_A, D_B from two disjoint
    halves, E[(P D_A).(P D_B)] = ||P D||^2 exactly for any projector P, because the halves' noise is independent.
    `energy_potent`, `energy_null`, `energy_common` are those unbiased energies (activity units squared), and
    `frac_potent` = energy_potent / (sum of the three) is the share of the label signal the readout can see. Quote
    frac_potent and the energies for hold-versus-release; `null` d-prime is kept only as a dimension-biased diagnostic.
    frac_potent is the RATIO OF SPLIT-MEAN ENERGIES (not a mean of per-split ratios, which explodes where the total is
    near zero) and is reported only in frames where the total label energy exceeds the 95th percentile of a
    label-permutation null (`signal_frames`); elsewhere it is NaN, because a share of no signal is undefined.
    The partition is exact: energy_potent + energy_null + energy_common == energy_total for every split.
    WHAT X MUST BE (ZCAN3 source, 2026-09-29): the tensor the shared head consumes, i.e. forward_rnn's
    states[1:, :, :n_rnn]. ZCAN3 builds NorseLIF_RNN with use_li_readout = direct_readout = False, so that tensor is
    psp_trace at the frame end (norse :3366-3372), over ALL 1024 PFC cells in model order (E, PV, SOM, VIP). Spike
    counts from an audit dump, or E cells alone, are a different variable and give a different answer.
    The held-out d-prime is the same formula as zhang_tdr_state_space (fit on one half, pooled-variance d-prime on the
    other); here splits are stratified by label. Split SEs reuse trials across splits, so they are repeat SEs, not
    sampling SEs; inference is across seeds.
    Degenerate common mode (mean row inside the potent span): the common direction is dropped (common = NaN,
    energy_common = 0) rather than normalising round-off into a random direction.
    Returns per-frame means over splits: potent, null (biased), common, axis, rand_mean, rand_p95, energy_potent,
    energy_null, energy_common, energy_total, energy_total_null_p95, signal_frames, frac_potent, plus split SEs.
    """
    import numpy as _np
    rng = _np.random.default_rng(rng_seed)
    Wr = _np.asarray(Wr, dtype=_np.float64)
    X = _np.asarray(X, dtype=_np.float64)
    y = _np.asarray(labels).astype(int).ravel()
    K, N = Wr.shape
    T, B, N2 = X.shape
    if N2 != N or y.size != B:
        raise ValueError("shape mismatch: Wr %s, X %s, labels %d" % (Wr.shape, X.shape, y.size))
    mrow = Wr.mean(axis=0)
    _, sv, Vt = _np.linalg.svd(Wr - mrow, full_matrices=False)
    r = int((sv > sv.max() * 1e-8).sum())
    Q = Vt[:r].T                                                # [N, r] potent basis
    cm = mrow - Q @ (Q.T @ mrow)
    has_cm = bool(_np.linalg.norm(cm) > 1e-8 * max(_np.linalg.norm(mrow), 1e-30))
    cm = cm / _np.linalg.norm(cm) if has_cm else _np.zeros(N)    # common mode, orthogonal to potent (or absent)

    def _null(Z):
        return Z - (Z @ Q) @ Q.T - _np.outer(Z @ cm, cm)

    R = []
    for _ in range(int(n_rand)):
        A = _null(rng.standard_normal((r, N))).T                # [N, r] inside the null space
        q, _ = _np.linalg.qr(A)
        R.append(q)
    Rall = _np.concatenate(R, axis=1)                           # [N, r * n_rand]
    ax = None if axis is None else _np.asarray(axis, dtype=_np.float64) / (_np.linalg.norm(axis) + 1e-30)

    def _dp(Ztr, ytr, Zte, yte):
        dvec = Ztr[ytr == 1].mean(axis=0) - Ztr[ytr == 0].mean(axis=0)
        nrm = _np.linalg.norm(dvec)
        if not nrm > 1e-12:
            return _np.nan
        p = Zte @ (dvec / nrm)
        a, b = p[yte == 1], p[yte == 0]
        return float((a.mean() - b.mean()) / _np.sqrt(0.5 * (a.var(ddof=1) + b.var(ddof=1)) + 1e-12))

    def _dp_fixed(p, yte):
        a, b = p[yte == 1], p[yte == 0]
        return float((a.mean() - b.mean()) / _np.sqrt(0.5 * (a.var(ddof=1) + b.var(ddof=1)) + 1e-12))

    splits = []
    for _ in range(int(n_split)):
        tr = _np.zeros(B, dtype=bool)
        for c in (0, 1):
            idx = rng.permutation(_np.nonzero(y == c)[0])
            tr[idx[: idx.size // 2]] = True
        splits.append(tr)
    acc = {k: _np.full((len(splits), T), _np.nan)
           for k in ("potent", "null", "common", "axis", "energy_potent", "energy_null", "energy_common")}
    rnd = _np.full((len(splits), int(n_rand), T), _np.nan)

    def _diff(Z, sel):
        return Z[sel & (y == 1)].mean(axis=0) - Z[sel & (y == 0)].mean(axis=0)

    for t in range(T):
        Z = X[t]
        P, Nz, C = Z @ Q, _null(Z), (Z @ cm)[:, None]
        RP = Z @ Rall
        pa = None if ax is None else Z @ ax
        for s, tr in enumerate(splits):
            te = ~tr
            acc["potent"][s, t] = _dp(P[tr], y[tr], P[te], y[te])
            acc["null"][s, t] = _dp(Nz[tr], y[tr], Nz[te], y[te])
            acc["common"][s, t] = _dp(C[tr], y[tr], C[te], y[te])
            acc["energy_potent"][s, t] = float(_diff(P, tr) @ _diff(P, te))
            acc["energy_null"][s, t] = float(_diff(Nz, tr) @ _diff(Nz, te))
            acc["energy_common"][s, t] = float(_diff(C, tr) @ _diff(C, te))
            if pa is not None:
                acc["axis"][s, t] = _dp_fixed(pa[te], y[te])
            for j in range(int(n_rand)):
                sl = RP[:, j * r:(j + 1) * r]
                rnd[s, j, t] = _dp(sl[tr], y[tr], sl[te], y[te])
    if ax is None:
        acc["axis"][:] = 0.0                                    # keeps nanmean quiet; reported as None below
    out = {k: _np.nanmean(v, axis=0) for k, v in acc.items()}
    if ax is None:
        out["axis"] = None
    tot = acc["energy_potent"] + acc["energy_null"] + acc["energy_common"]   # == full-space split-half energy
    etot = tot.mean(axis=0)
    null_tot = []                                               # label-permutation null of the split-mean total energy
    n_null_split = min(len(splits), 5)                          # fewer splits than observed -> wider null (conservative)
    for _ in range(int(n_perm_energy)):
        yp = rng.permutation(y)
        vals = []
        for _k in range(n_null_split):
            trp = _np.zeros(B, dtype=bool)
            for c in (0, 1):
                idx = rng.permutation(_np.nonzero(yp == c)[0])
                trp[idx[: idx.size // 2]] = True
            dA = X[:, trp & (yp == 1)].mean(axis=1) - X[:, trp & (yp == 0)].mean(axis=1)
            dB = X[:, ~trp & (yp == 1)].mean(axis=1) - X[:, ~trp & (yp == 0)].mean(axis=1)
            vals.append((dA * dB).sum(axis=1))
        null_tot.append(_np.mean(vals, axis=0))
    thr = _np.percentile(_np.asarray(null_tot), 95, axis=0) if int(n_perm_energy) > 0 else _np.zeros(T)
    sig = etot > thr
    out["energy_total"] = etot
    out["energy_total_null_p95"] = thr
    out["signal_frames"] = sig
    out["frac_potent"] = _np.where(sig, acc["energy_potent"].mean(axis=0) / _np.where(sig, etot, 1.0), _np.nan)
    fp = acc["energy_potent"] / _np.where(sig, etot, _np.nan)[None, :]
    out["frac_potent_se"] = _np.nanstd(fp, axis=0) / _np.sqrt(len(splits))
    out["potent_se"] = _np.nanstd(acc["potent"], axis=0) / _np.sqrt(len(splits))
    out["null_se"] = _np.nanstd(acc["null"], axis=0) / _np.sqrt(len(splits))
    rm = _np.nanmean(rnd, axis=0)                               # [n_rand, T]
    out["rand_mean"] = _np.nanmean(rm, axis=0)
    out["rand_p95"] = _np.nanpercentile(rm, 95, axis=0)
    out["potent_dim"] = r
    out["has_common_mode"] = has_cm
    return out


def md_stp_efficacy(spike_md, n_md1, stp):
    """Replay the model's MD short-term plasticity on captured per-substep MD spikes (Fig 2 lane, 2026-09-29).

    Same equations, order and clamps as the ZCAN norse STP block (ZHANGSW norse_lif_rnn.py:3208-3225): MD1->PV
    depressing (x), MD2->VIP facilitating (u) with slow depression (x). Initial state as norse :2212-2214 (x = 1,
    u = U_md_vip). The value returned per substep is the POST-update state, which is the factor that multiplies that
    substep's MD spike when norse builds spikes_for_rec on the next substep (:2580-2589):
      eff_pv  [T, B, n_md1] = x_md_pv          eff_vip [T, B, n_md2] = u_md_vip * x_md_vip
    plus the end-of-trial states, which must equal the model's own `_final_dynamics` (the capture saves them as
    stp_end_*): that equality is the exact check that the replay IS the model's STP.
      spike_md  [T, B, n_md] 0/1, MD1 first      stp  dict U_md_pv, decay_d_md_pv, U_md_vip, decay_f_md_vip, decay_d_md_vip
    """
    import numpy as _np
    s = _np.asarray(spike_md, dtype=_np.float32)
    T, B, M = s.shape
    n2 = M - int(n_md1)
    U1, dd1 = _np.float32(stp["U_md_pv"]), _np.float32(stp["decay_d_md_pv"])
    U2, df2, dd2 = _np.float32(stp["U_md_vip"]), _np.float32(stp["decay_f_md_vip"]), _np.float32(stp["decay_d_md_vip"])
    one = _np.float32(1.0)
    x1 = _np.ones((B, n_md1), _np.float32)
    u2 = _np.full((B, n2), U2, _np.float32)
    x2 = _np.ones((B, n2), _np.float32)
    e1 = _np.empty((T, B, n_md1), _np.float32)
    e2 = _np.empty((T, B, n2), _np.float32)
    for t in range(T):
        s1, s2 = s[t, :, :n_md1], s[t, :, n_md1:]
        x1 = x1 + (one - x1) * (one - dd1)
        x1 = _np.clip(x1 - U1 * x1 * s1, 0.0, 1.0)
        u2 = u2 + (U2 - u2) * (one - df2)
        u2 = _np.clip(u2 + U2 * (one - u2) * s2, 0.0, 1.0)
        x2 = x2 + (one - x2) * (one - dd2)
        x2 = _np.clip(x2 - u2 * x2 * s2, 0.0, 1.0)
        e1[t], e2[t] = x1, u2 * x2
    return {"eff_pv": e1, "eff_vip": e2, "x_md_pv": x1, "u_md_vip": u2, "x_md_vip": x2}


def _burst_stats_module():
    """The project's CENTRAL MD burst module (spiking-model-pfc-md-nov-2025/scripts/OUTPUT/dbs_extension/burst_stats.py:
    _sliding_prior, per_trial_burst_stats with the rate-corrected burst_index). Fig 2 panel S imports it instead of a
    local copy (reuse audit 2026-09-29: the local `_burst_spikes` duplicated `_sliding_prior` and used the 10 ms rule
    that sits below ZCAN's MD ISI floor)."""
    import sys as _sys
    from pathlib import Path as _P
    for c in (_P(__file__).resolve().parent.parent / "spiking-model-pfc-md-nov-2025" / "scripts" / "OUTPUT" / "dbs_extension",
              _P.home() / "remote-work" / "SPIKING_MODEL" / "scripts" / "OUTPUT" / "dbs_extension"):
        if (c / "burst_stats.py").exists():
            if str(c) not in _sys.path:
                _sys.path.insert(0, str(c))
            import burst_stats
            return burst_stats
    raise ImportError("dbs_extension/burst_stats.py not found beside the repo or under ~/remote-work/SPIKING_MODEL")


def md_route_spike_readout(spike_md, n_md1, g_E, eff_pv, eff_vip, substeps=10, fs=500.0, win_frames=10,
                           step_frames=5, burst_isi_ms=20.0, n_boot=200, rng_seed=0, frame_range=None):
    """FIGURE 2, THE SPIKING-TO-OPERATOR LINK (2026-09-29): what does each MD route READ from MD's spike train?

    The two ZCAN routes take MD's spikes through different filters:
      GAIN   E gain g_E (gain_src_md2): MD2's delayed rate trace -> sigmoid gate -> g_i g_j on E<-E synapses.
      DRIVE  MD1->PV and MD2->VIP synapses whose per-spike efficacy is set by short-term plasticity (depression on
             MD1->PV, facilitation with slow depression on MD2->VIP), i.e. by the INTERVALS between MD spikes.
    In sliding windows, per trial: MD1 and MD2 rate, MD BURST INDEX (burst_stats.per_trial_burst_stats: the share of a
    cell's spikes with a previous spike within burst_isi_ms MINUS the Poisson expectation at that cell's own rate,
    spike-weighted; the project's central rate-corrected read, 20 ms window), mean E gain, and mean per-spike efficacy
    on each drive synapse. [CORRECTED 2026-09-29 21:15: the first version used the raw ISI < 10 ms share. ZCAN's MD
    ISI floor is 4 substeps (8 ms), so only 0.45% of spikes qualified and 60.7% of windows had none: a zero-inflated,
    single-bin regressor. The E6 S numbers logged at 20:10 used it and are superseded.] Each
    quantity is centred within its window across trials, so task-epoch structure is removed and what remains is
    trial-to-trial variation at the same moment of the trial. Then per route, standardised OLS
      y ~ rate + burst_index
    with trial-bootstrap percentile CIs (whole trials resampled). beta_burst is how strongly the route reads spike
    PATTERN at a fixed rate; beta_rate how strongly it reads rate.
    Hypothesis written before any ZCAN3 run (the measurement decides): drive efficacy reads pattern at fixed rate
    (MD2->VIP beta_burst > 0, MD1->PV beta_burst < 0); E gain reads MD2 rate and pattern little. A gain that reads
    pattern, or a drive that does not, is reported as measured.
      spike_md [T*sub, B, n_md] 0/1 (MD1 first), g_E [T, B, n_e] frame means, eff_* from md_stp_efficacy.
    Returns per route {beta_rate, beta_burst, ci_rate, ci_burst, n}, plus partial-regression scatter data
    (burst residual vs y residual after regressing both on rate) for the renderer.
    """
    import numpy as _np
    rng = _np.random.default_rng(rng_seed)
    s = _np.asarray(spike_md)
    TS, B, M = s.shape
    T = TS // int(substeps)
    g = _np.asarray(g_E, dtype=_np.float32)
    if g.shape[0] != T or g.shape[1] != B:
        raise ValueError("g_E %s does not match spikes %s at %d substeps/frame" % (g.shape, s.shape, substeps))
    bst = _burst_stats_module()
    tau_sub = int(round(burst_isi_ms / 1000.0 * fs))
    # guard: the window must admit >= 2 realisable ISI bins above the data's own minimum ISI (refractory floor)
    probe = s[:, : min(B, 32), :].astype(_np.int32)
    tt, _, _ = _np.nonzero(probe)
    isis = []
    for bb_ in range(probe.shape[1]):
        for cc_ in range(probe.shape[2]):
            ts_ = _np.nonzero(probe[:, bb_, cc_])[0]
            if ts_.size > 1:
                isis.append(_np.diff(ts_).min())
    min_isi = int(min(isis)) if isis else 1
    if tau_sub - min_isi + 1 < 2:
        raise ValueError('burst window %d substeps admits < 2 ISI bins above the data minimum ISI %d substeps'
                         % (tau_sub, min_isi))
    lo_f, hi_f = (0, T) if frame_range is None else frame_range
    starts = list(range(lo_f, hi_f - win_frames + 1, step_frames))
    pops = {"md1": slice(0, n_md1), "md2": slice(n_md1, M)}
    feat = {k: _np.full((len(starts), B), _np.nan) for k in
            ("r_md1", "r_md2", "b_md1", "b_md2", "g_E", "eff_pv", "eff_vip")}
    dur = win_frames * substeps / fs
    for wi, f0 in enumerate(starts):
        a, b = f0 * substeps, (f0 + win_frames) * substeps
        for p, sl in pops.items():
            sp = s[a:b, :, sl].astype(_np.float32)
            n = sp.sum(axis=(0, 2))
            feat["r_" + p][wi] = n / (sp.shape[2] * dur)
            bsr = bst.per_trial_burst_stats(s[a:b, :, sl], dt=1.0 / fs, tau_ms=burst_isi_ms)
            with _np.errstate(invalid="ignore", divide="ignore"):
                feat["b_" + p][wi] = _np.where(n >= 3, bsr["burst_index"], _np.nan)
                eff = eff_pv if p == "md1" else eff_vip
                feat["eff_pv" if p == "md1" else "eff_vip"][wi] = _np.where(
                    n >= 3, (sp * eff[a:b]).sum(axis=(0, 2)) / n, _np.nan)
        feat["g_E"][wi] = g[f0:f0 + win_frames].mean(axis=(0, 2))
    C = {k: v - _np.nanmean(v, axis=1, keepdims=True) for k, v in feat.items()}   # centre within window
    ROUTES = {"gain_E": ("g_E", "r_md2", "b_md2"), "drive_vip": ("eff_vip", "r_md2", "b_md2"),
              "drive_pv": ("eff_pv", "r_md1", "b_md1")}

    def _fit(y, r, bb):
        m = _np.isfinite(y) & _np.isfinite(r) & _np.isfinite(bb)
        if m.sum() < 10:
            return _np.nan, _np.nan
        Y, R, Bb = y[m], r[m], bb[m]
        Z = lambda v: (v - v.mean()) / (v.std() + 1e-12)
        X = _np.column_stack([Z(R), Z(Bb), _np.ones(m.sum())])
        coef = _np.linalg.lstsq(X, Z(Y), rcond=None)[0]
        return float(coef[0]), float(coef[1])

    out = {"window_starts": starts, "win_frames": win_frames, "burst_isi_ms": burst_isi_ms, "min_isi_substeps": min_isi,
           "regressor": "burst_stats.per_trial_burst_stats burst_index (rate-corrected)",
           "window_mean": {k: _np.nanmean(v, axis=1).tolist() for k, v in feat.items()}}
    # ONE paired bootstrap for all routes (the same resampled trials), so route-versus-route contrasts have a CI
    BOOT = {r_: [] for r_ in ROUTES}
    for _ in range(int(n_boot)):
        idx = rng.integers(0, B, B)
        for rname, (yk, rk, bk) in ROUTES.items():
            BOOT[rname].append(_fit(C[yk][:, idx].ravel(), C[rk][:, idx].ravel(), C[bk][:, idx].ravel()))
    # Pre-set test (spec section 15): pattern separates the routes when the paired CI of
    # beta_burst(drive_vip) - beta_burst(gain_E) excludes 0 (sign reported as measured), on >= 2 of 3 seeds.
    dv = _np.asarray(BOOT["drive_vip"], float)[:, 1] - _np.asarray(BOOT["gain_E"], float)[:, 1]
    out["contrast_burst_vip_minus_gain"] = {"boot": dv.tolist(), "ci": _np.nanpercentile(dv, [2.5, 97.5]).tolist()}
    dp = _np.asarray(BOOT["drive_pv"], float)[:, 1] - _np.asarray(BOOT["gain_E"], float)[:, 1]
    out["contrast_burst_pv_minus_gain"] = {"boot": dp.tolist(), "ci": _np.nanpercentile(dp, [2.5, 97.5]).tolist()}
    for rname, (yk, rk, bk) in ROUTES.items():
        br, bb = _fit(C[yk].ravel(), C[rk].ravel(), C[bk].ravel())
        boots = _np.asarray(BOOT[rname], dtype=float)
        y, r, bb_ = C[yk].ravel(), C[rk].ravel(), C[bk].ravel()
        m = _np.isfinite(y) & _np.isfinite(r) & _np.isfinite(bb_)
        py = y[m] - _np.polyval(_np.polyfit(r[m], y[m], 1), r[m]) if m.sum() > 10 else _np.array([])
        pb = bb_[m] - _np.polyval(_np.polyfit(r[m], bb_[m], 1), r[m]) if m.sum() > 10 else _np.array([])
        out[rname] = {"beta_rate": br, "beta_burst": bb, "n": int(m.sum()),
                      "ci_rate": _np.nanpercentile(boots[:, 0], [2.5, 97.5]).tolist(),
                      "ci_burst": _np.nanpercentile(boots[:, 1], [2.5, 97.5]).tolist(),
                      "boot_burst": boots[:, 1].tolist(), "boot_rate": boots[:, 0].tolist(),
                      "partial_burst_resid": pb.tolist(), "partial_y_resid": py.tolist()}
    return out


def fig2_route_rate_effects(cnt, labels, ctx, pops, windows, frame_s=0.02, arms=None, min_range_hz=1.0):
    """FIGURE 2 PANELS A AND B (2026-09-29): where each MD route's input goes, and whether it acts as GAIN or OFFSET.

      cnt      dict arm -> frame spike counts [F, N, n_total] (paired stimuli and noise across arms)
      pops     dict name -> cell indices;  windows  dict name -> (f0, f1) frames
    A: per cell, window-mean rate (Hz) per arm and the change from intact, per population and window.
    B: per cell, condition means over (4 labels x windows) under intact (x) and under the arm (y), fitted y = a x + b.
       A multiplicative (gain-like) change moves the slope a with b near 0; an additive (drive-like) change moves the
       offset b with a near 1 (the McAdams-Maunsell / Silver 2010 gain-versus-offset test, applied per cell). Cells
       whose intact condition range is under min_range_hz are skipped (no slope is defined).
    REUSE (RULE 0b, reuse audit 2026-09-29): the per-cell fit IS `_figure_battery/_md_probe_affine.per_neuron_affine`
    (imported, not re-implemented), and `offset_frac` is that script's analyze() decomposition applied per cell:
    offset_power = mean_c(y - x)^2, gain_power = var_c(y - x), offset_frac = offset / (offset + gain).
    ⚠️ PRIOR NEGATIVE THIS RE-TESTS: the same measure was REFUTED as a mechanism on the old canonicals (STALE_073,
    2026-06-18: offset_frac and slope INVERTED, affine R2 0.155 / 0.335). Report R2 beside every slope, and read B as a
    re-test on ZCAN-family routes, never as a fresh measure. Pre-registration T1 (_PREREG_OPERATOR_READ_TESTS_20260917.md)
    bans scoring slope / offset against zero in a nonlinear network: compare the two ROUTES on the SAME population
    (res["fit"] holds every arm x population for that) and never a population-vs-population headline.
    Returns {"rates": {arm: {pop: {win: per-cell Hz}}}, "delta": {...},
             "fit": {arm: {pop: {"a","b","r2","offset_frac","n_fit"}}}}.
    """
    import numpy as _np
    import sys as _sys
    from pathlib import Path as _P
    _fb = str(_P(__file__).resolve().parent / "_figure_battery")
    if _fb not in _sys.path:
        _sys.path.insert(0, _fb)
    from _md_probe_affine import per_neuron_affine
    labels = _np.asarray(labels).astype(int)
    arms = [a for a in (arms or cnt.keys())]
    if "intact" not in cnt:
        raise ValueError("fig2_route_rate_effects needs the intact arm")
    res = {"rates": {}, "delta": {}, "fit": {}, "conditions": []}
    conds = [(l, w) for l in sorted(set(labels.tolist())) for w in windows]
    res["conditions"] = [[int(l), w] for l, w in conds]

    def _rate(c, idx, f0, f1, trials=None):
        x = c[f0:f1][:, trials if trials is not None else slice(None)][:, :, idx]
        return x.mean(axis=(0, 1)) / frame_s

    for a in arms:
        res["rates"][a] = {p: {w: _rate(cnt[a], ix, *windows[w]).tolist() for w in windows} for p, ix in pops.items()}
    for a in arms:
        if a == "intact":
            continue
        res["delta"][a] = {p: {w: (_np.asarray(res["rates"][a][p][w]) - _np.asarray(res["rates"]["intact"][p][w])).tolist()
                               for w in windows} for p in pops}
        res["fit"][a] = {}
        for p, ix in pops.items():
            X = _np.stack([_rate(cnt["intact"], ix, *windows[w], trials=_np.nonzero(labels == l)[0]) for l, w in conds])
            Y = _np.stack([_rate(cnt[a], ix, *windows[w], trials=_np.nonzero(labels == l)[0]) for l, w in conds])
            g, b, r2 = per_neuron_affine(X, Y)                             # (n_conditions, n_cells) -> per cell
            D = Y - X
            off_p, gain_p = (D.mean(axis=0) ** 2), D.var(axis=0)
            ofr = off_p / (off_p + gain_p + 1e-12)
            ok = (X.max(axis=0) - X.min(axis=0)) >= min_range_hz            # no slope is defined on a flat cell
            nan = _np.full(g.shape, _np.nan)
            res["fit"][a][p] = {"a": _np.where(ok, g, nan).tolist(), "b": _np.where(ok, b, nan).tolist(),
                                "r2": _np.where(ok, r2, nan).tolist(), "offset_frac": _np.where(ok, ofr, nan).tolist(),
                                "n_fit": int(ok.sum())}
    return res


SSV_PARSIMONY = 0.02       # scale+shift must cut held-out error by this fraction to beat the better one-parameter model


def ssv_winner(S_scale, S_shift, S_both, S_identity, margin=SSV_PARSIMONY):
    """Winner of scale / shift / both on held-out error, by the parsimony rule of crux rule 0b70f01eb6aa37a7: m1 = the
    lower of scale and shift; "both" only if S_both < (1 - margin) * S_m1; "none" if the winner does not beat identity."""
    m1 = "scale" if S_scale <= S_shift else "shift"
    S = {"scale": S_scale, "shift": S_shift, "both": S_both}
    w = "both" if S_both < (1.0 - margin) * S[m1] else m1
    return w if S[w] < S_identity else "none"


def fig2_scale_shift_cv(Rx, Ry, labels, min_range_hz=1.0, k=5, repeats=10, seed=20261015, unit="cond", n_boot=2000):
    """D1 MODEL-COMPARISON FORM (2026-10-15, crux rule 0b70f01eb6aa37a7): for each cell, is the rate under a route-off arm
    (Ry) a SCALE of the intact rate (Rx): y = a x, a SHIFT: y = x + b, or SCALE+SHIFT: y = a x + b, judged on HELD-OUT TRIALS.
      Rx, Ry  per-trial window rates [N trials, W windows, C cells] (Hz), same trials in both (paired arms)
      labels  [N] context-by-cue labels; conditions = sorted labels x windows (labels-major, the D1 grid)
      unit    "cond": models are fitted on, and scored against, condition means (label x window) of training and held-out
              trials; "trialwin": every (trial, window) is a row. ⚠️ "trialwin" is BIASED TOWARD "both" (assess-code
              2026-10-15): trial noise in x attenuates the fitted slope (errors-in-variables), so a pure shift and a null
              both return "both" on synthetic data; never use it for a verdict. "cond" recovers planted scale, shift and
              identity on the real s456 / s42 trial noise (split-half and planted-truth check, same date).
    k-fold over trials, stratified by label, `repeats` random fold assignments (seed + repeat). Cells whose full-data intact
    condition range is under min_range_hz are not fitted (the D1 inclusion; intact only, never a route arm).
    Returns S (mean and per-repeat held-out squared error in Hz^2 summed over fitted cells, per model incl. identity),
    winner via ssv_winner, repeat-wise winner counts, per-cell winner fractions, and full-data a / b / centre-shift medians
    with bootstrap 95 % intervals over cells; "arrays" carries the per-cell full-data fits (not JSON-serialisable)."""
    Rx, Ry = np.asarray(Rx, np.float64), np.asarray(Ry, np.float64)
    lab = np.asarray(labels).astype(int)
    N, W, C = Rx.shape
    if Ry.shape != Rx.shape or lab.size != N:
        raise ValueError("fig2_scale_shift_cv: shapes %s %s labels %d" % (Rx.shape, Ry.shape, lab.size))
    labs = sorted(set(lab.tolist()))
    few = {l_: int((lab == l_).sum()) for l_ in labs if (lab == l_).sum() < k}
    if few:                                            # a label with < k trials leaves a fold without it: nan condition means
        raise ValueError("fig2_scale_shift_cv: labels with fewer than k=%d trials %s" % (k, few))
    MODELS = ("scale", "shift", "both", "identity")

    def _cm(R, tr):                                    # [L*W, C] condition means over trials tr, labels-major
        return np.concatenate([R[tr[lab[tr] == l_]].mean(axis=0) for l_ in labs], axis=0)

    def _fit(X, Y):
        a_s = (X * Y).sum(0) / np.maximum((X * X).sum(0), 1e-12)
        b_h = (Y - X).mean(0)
        xm, ym = X.mean(0), Y.mean(0)
        vx = ((X - xm) ** 2).sum(0)
        a_b = np.where(vx > 1e-12, ((X - xm) * (Y - ym)).sum(0) / np.maximum(vx, 1e-12), 1.0)
        return a_s, b_h, a_b, ym - a_b * xm

    allt = np.arange(N)
    Xf, Yf = _cm(Rx, allt), _cm(Ry, allt)
    ok = (Xf.max(0) - Xf.min(0)) >= min_range_hz
    a_s, b_h, a_b, b_b = _fit(Xf, Yf)
    sse = {m_: np.zeros((repeats, C)) for m_ in MODELS}
    n_test = 0
    for r_ in range(repeats):
        rng = np.random.default_rng(seed + r_)
        fold = np.zeros(N, int)
        for l_ in labs:
            ix = np.nonzero(lab == l_)[0]
            rng.shuffle(ix)
            fold[ix] = np.arange(ix.size) % k
        for f_ in range(k):
            te, tr = np.nonzero(fold == f_)[0], np.nonzero(fold != f_)[0]
            if unit == "cond":
                Xtr, Ytr, Xte, Yte = _cm(Rx, tr), _cm(Ry, tr), _cm(Rx, te), _cm(Ry, te)
            else:
                Xtr, Ytr = Rx[tr].reshape(-1, C), Ry[tr].reshape(-1, C)
                Xte, Yte = Rx[te].reshape(-1, C), Ry[te].reshape(-1, C)
            cs, ch, cb0, cb1 = _fit(Xtr, Ytr)
            pred = {"scale": cs * Xte, "shift": Xte + ch, "both": cb0 * Xte + cb1, "identity": Xte}
            for m_ in MODELS:
                sse[m_][r_] += ((Yte - pred[m_]) ** 2).sum(0)
            if r_ == 0:
                n_test += Xte.shape[0]
    n_fit = int(ok.sum())
    S = {m_: {"per_repeat": sse[m_][:, ok].sum(1).tolist(), "mean": float(sse[m_][:, ok].sum(1).mean()),
              "sd": float(sse[m_][:, ok].sum(1).std())} for m_ in MODELS}
    win = ssv_winner(S["scale"]["mean"], S["shift"]["mean"], S["both"]["mean"], S["identity"]["mean"])
    rep_win = [ssv_winner(S["scale"]["per_repeat"][r_], S["shift"]["per_repeat"][r_], S["both"]["per_repeat"][r_],
                          S["identity"]["per_repeat"][r_]) for r_ in range(repeats)]
    cell_mean = {m_: sse[m_].mean(0)[ok] for m_ in MODELS}
    cw = [ssv_winner(cell_mean["scale"][i], cell_mean["shift"][i], cell_mean["both"][i], cell_mean["identity"][i])
          for i in range(n_fit)]
    rng = np.random.default_rng(0)

    def _bm(v):
        v = np.asarray(v, float)[ok]
        v = v[np.isfinite(v)]
        if v.size == 0:                                # no fitted cell: report nan, never a ValueError from integers(0, 0)
            return {"median": float("nan"), "ci95": [float("nan"), float("nan")]}
        mm = np.median(v[rng.integers(0, v.size, (n_boot, v.size))], axis=1)
        return {"median": float(np.median(v)), "ci95": [float(np.percentile(mm, 2.5)), float(np.percentile(mm, 97.5))]}

    ss_tot = ((Yf - Yf.mean(0)) ** 2).sum(0)
    r2_both = 1.0 - ((Yf - (a_b * Xf + b_b)) ** 2).sum(0) / np.maximum(ss_tot, 1e-12)
    return {
        "unit": unit, "n_trials": int(N), "n_conditions": int(len(labs) * W), "n_cells_total": int(C), "n_cells": n_fit,
        "k_folds": int(k), "repeats": int(repeats), "n_test_rows_per_cell_per_repeat": int(n_test),
        "S": S, "winner": win, "repeat_winner_counts": {w_: rep_win.count(w_) for w_ in ("scale", "shift", "both", "none")},
        "cell_winner_fractions": {w_: float(cw.count(w_)) / max(n_fit, 1) for w_ in ("scale", "shift", "both", "none")},
        "params_full_data": {"a_scale": _bm(a_s), "b_shift": _bm(b_h), "a_both": _bm(a_b), "b_both": _bm(b_b),
                             "centre_shift_m": _bm((Yf - Xf).mean(0)), "r2_both": _bm(r2_both),
                             "median_cell_mean_intact_rate": float(np.median(Xf.mean(0)[ok])) if n_fit else float("nan")},
        "arrays": {"ok": ok, "a_scale": a_s, "b_shift": b_h, "a_both": a_b, "b_both": b_b, "Xf": Xf, "Yf": Yf},
    }


def fig2_route_interaction(pfc, labels, ctx, readout_W, cnt=None, e_idx=None, late=(62, 72), choice=(77, 82),
                           frame_s=0.02, n_boot=500, rng_seed=0,
                           arms=("intact", "gain_rest", "drive_off", "gain_rest_drive_off"), return_trials=False):
    """FIGURE 2 PANEL E (2026-09-29): do the two routes combine superlinearly, measured on CIRCUIT readouts?

    Readouts per trial, all computed on the same paired trials in every arm:
      ctx_hold    held-out projection of late-delay PFC state on the INTACT context axis (axis fitted on a random half
                  of intact trials, signed by context, scored on the other half in every arm): how much of the healthy
                  context code each arm keeps.
      modality_ev choice-window readout evidence for the cued modality: mean over choice frames of
                  (logit mean of the cued pair - logit mean of the other pair), logits = readout_W @ pfc state.
                  A read of the circuit's output, not accuracy.
      e_rate      late-delay E rate (Hz), if cnt and e_idx are given.
    Interaction I = R(both) - R(drive_off) - R(gain_rest) + R(intact), with the single effects, from a paired trial
    bootstrap (the same resampled trials in every arm). ratio = (R(both) - R(intact)) / sum of single effects:
    > 1 superlinear, 1 additive, < 1 sublinear (reported only where the summed single effect is away from 0).
    """
    import numpy as _np
    rng = _np.random.default_rng(rng_seed)
    y = _np.asarray(ctx).astype(int)
    lab = _np.asarray(labels).astype(int)
    B = y.size
    half = _np.zeros(B, bool)
    for c in (0, 1):
        ii = rng.permutation(_np.nonzero(y == c)[0])
        half[ii[: ii.size // 2]] = True
    te = _np.nonzero(~half)[0]
    Xi = _np.asarray(pfc["intact"][late[0]:late[1]], dtype=_np.float64).mean(axis=0)
    ax = Xi[half & (y == 1)].mean(0) - Xi[half & (y == 0)].mean(0)
    ax /= (_np.linalg.norm(ax) + 1e-30)
    Wr = _np.asarray(readout_W, dtype=_np.float64)
    cued = _np.where(y[:, None] == 0, _np.array([[1, 1, 0, 0]]), _np.array([[0, 0, 1, 1]])).astype(bool)
    R = {}
    for a in arms:
        X = _np.asarray(pfc[a], dtype=_np.float64)
        hold = X[late[0]:late[1]].mean(axis=0) @ ax
        hold = _np.where(y == 1, hold, -hold)                          # signed toward the trial's own context
        lg = _np.einsum("tbn,kn->tbk", X[choice[0]:choice[1]], Wr).mean(axis=0)
        mev = _np.where(cued, lg, 0).sum(1) / 2.0 - _np.where(~cued, lg, 0).sum(1) / 2.0
        R[a] = {"ctx_hold": hold, "modality_ev": mev}
        if cnt is not None and e_idx is not None:
            R[a]["e_rate"] = _np.asarray(cnt[a][late[0]:late[1]][:, :, e_idx], dtype=_np.float64).mean(axis=(0, 2)) / frame_s
    out = {"late_frames": list(late), "choice_frames": list(choice), "n_test": int(te.size), "readouts": {}}
    if return_trials:   # 2026-10-01: per-trial readouts per arm (paired trials) for the per-trial drive-effect panel
        out["trials"] = {k: {a: R[a][k].tolist() for a in arms} for k in R["intact"]}
        out["trials_test_idx"] = te.tolist()
    for k in R["intact"]:
        def _stat(ii):
            m = {a: R[a][k][ii].mean() for a in arms}
            dg, dd = m["gain_rest"] - m["intact"], m["drive_off"] - m["intact"]
            both = m["gain_rest_drive_off"] - m["intact"]
            return dg, dd, both, both - dd - dg
        idx0 = te if k == "ctx_hold" else _np.arange(B)
        pt = _stat(idx0)
        bt = _np.asarray([_stat(rng.choice(idx0, idx0.size)) for _ in range(int(n_boot))])
        s_ = pt[0] + pt[1]
        # [reuse audit 2026-09-29] a both/sum ratio is only meaningful when the single effects share a sign; with
        # opposite signs (E6: gain -1.16, drive +0.26) "1.30" means drive removal's benefit VANISHES when the gain is at
        # rest, not that a joint loss exceeds two losses. So report the CONDITIONAL drive effect at each gain level (their
        # difference IS the interaction) and emit the ratio only for same-sign singles.
        same_sign = bool(_np.sign(pt[0]) == _np.sign(pt[1]) and pt[0] != 0)
        drv_gi, drv_gr = pt[1], pt[2] - pt[0]
        bt_gr = bt[:, 2] - bt[:, 0]
        out["readouts"][k] = {"intact_mean": float(R["intact"][k][idx0].mean()),
                              "d_gain": pt[0], "d_drive": pt[1], "d_both": pt[2], "interaction": pt[3],
                              "ratio": (float(pt[2] / s_) if same_sign and abs(s_) > 2 * _np.std(bt[:, 0] + bt[:, 1])
                                        else None),
                              "same_sign_singles": same_sign,
                              "drive_effect_gain_intact": drv_gi, "drive_effect_gain_rest": drv_gr,
                              "ci_drive_effect_gain_intact": _np.percentile(bt[:, 1], [2.5, 97.5]).tolist(),
                              "ci_drive_effect_gain_rest": _np.percentile(bt_gr, [2.5, 97.5]).tolist(),
                              "boot": {"d_gain": bt[:, 0].tolist(), "d_drive": bt[:, 1].tolist(),
                                       "d_both": bt[:, 2].tolist(), "interaction": bt[:, 3].tolist()},
                              "ci_interaction": _np.percentile(bt[:, 3], [2.5, 97.5]).tolist(),
                              "level_readout": k == "e_rate"}     # e_rate is a population level (common mode):
                                                                  # a control, never counted toward the interaction claim
    return out


def cv_logreg_acc(X, y, k=5, seed=0, return_pred=False):
    """5-fold CV accuracy of an L2 logistic decoder: a VERBATIM PORT of workpc ZHANGSW scratchpad/swl_ctxdecode.py
    _cv_logreg (:48-67; StandardScaler + LogisticRegression C=0.1, max_iter 2000, StratifiedKFold shuffled, seed 0),
    so Fig 2's per-frame context decode stays continuous with the CTXD reads in the code ledger (D.2026-09-29c/d).
    Ported rather than imported because the source is a workpc harness script that runs a model at import.
    return_pred (2026-11-03 pilotbat, default False = unchanged): also return the out-of-fold correctness of every
    trial ([N] 0/1, same folds for the same y and seed), so two arms decoded on the same trials can be contrasted with a
    paired bootstrap instead of the conservative independent-proportions interval."""
    import numpy as _np
    ok = _np.zeros(len(y))
    try:
        from sklearn.linear_model import LogisticRegression
        from sklearn.model_selection import StratifiedKFold
        from sklearn.preprocessing import StandardScaler
        accs = []
        for tr, te in StratifiedKFold(k, shuffle=True, random_state=seed).split(X, y):
            sc = StandardScaler().fit(X[tr])
            clf = LogisticRegression(C=0.1, max_iter=2000).fit(sc.transform(X[tr]), y[tr])
            hit = (clf.predict(sc.transform(X[te])) == y[te])
            ok[te] = hit
            accs.append(float(hit.mean()))
        return (float(_np.mean(accs)), ok) if return_pred else float(_np.mean(accs))
    except ImportError:
        rng = _np.random.RandomState(seed); idx = rng.permutation(len(y)); folds = _np.array_split(idx, k); accs = []
        for f in folds:
            tr = _np.setdiff1d(idx, f); mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
            Xt = (X[tr] - mu) / sd; Xe = (X[f] - mu) / sd; yt = 2.0 * y[tr] - 1
            w = _np.linalg.solve(Xt.T @ Xt + 10.0 * _np.eye(Xt.shape[1]), Xt.T @ yt)
            hit = ((Xe @ w > 0).astype(int) == y[f])
            ok[f] = hit
            accs.append(float(hit.mean()))
        return (float(_np.mean(accs)), ok) if return_pred else float(_np.mean(accs))


PSI_BANDS = {"theta": (4.0, 8.0), "alpha": (8.0, 13.0), "beta": (13.0, 30.0), "gamma": (30.0, 80.0)}


def _psi_trial_spectra(P, a, b, groups=None):
    """Per-trial Hann-windowed spectra of P[a:b] ([T, N, n_pop]) after removing each condition group's trial mean at
    every time point (the evoked part; condition-removed, as for noise correlations) and each trial's own DC.
    Returns F [N, n_pop, nf] complex and the rfft frequency grid in cycles per sample (nfft = next power of 2 >= L,
    as study_freq_coupling.phase_slope_index)."""
    X = np.asarray(P[a:b], dtype=np.float64).copy()
    g = np.zeros(X.shape[1], int) if groups is None else np.asarray(groups).ravel()
    for u in np.unique(g):
        m = g == u
        if m.sum() < 5:
            raise ValueError("condition group %r has %d trials (< 5): its mean is not an evoked estimate" % (u, m.sum()))
        X[:, m] -= X[:, m].mean(axis=1, keepdims=True)
    X -= X.mean(axis=0, keepdims=True)
    L = X.shape[0]
    nfft = 1 << int(np.ceil(np.log2(L)))
    F = np.fft.rfft(X * np.hanning(L)[:, None, None], n=nfft, axis=0)       # [nf, N, n_pop]
    return np.transpose(F, (1, 2, 0)), np.fft.rfftfreq(nfft)


def celltype_directed_psi(P, names, windows, fs, groups=None, bands=None, n_null=300, min_cycles=2.0, alpha=0.05,
                          rng_seed=0, P_ref=None, n_boot=200, null_chunk=50):
    """DIRECTED, FREQUENCY-RESOLVED INTERACTION BETWEEN CELL-TYPE POPULATIONS (Fig 2, user request 2026-09-29 night).

    Phase-slope index (Nolte et al. 2008, PRL 100:234101), ported from study_freq_coupling.phase_slope_index
    (repo root; its band-filtered time-domain 'Granger' is NOT reused, since filtering before Granger is not valid
    Granger). For every pair i < j of `names`, per window and band:
        C(f) = S_ij(f) / sqrt(S_ii(f) S_jj(f)),  S_ij = sum_trials X_i conj(X_j),  psi = Im sum_{f in band} conj(C(f)) C(f+df)
    psi > 0 means names[i] LEADS names[j] (checked on a planted lead, DI1). This is temporal precedence of shared
    fluctuations after the evoked mean is removed, not proof of a synaptic pathway.
      P        [T_sub, N, n_pop] population spike sums per substep (coherency is scale-free)
      windows  {name: (a, b)} in substeps; groups = per-trial condition label whose trial mean is removed first
      null     trial-shuffled pairing (S_ij recomputed with j's trials permuted; auto-spectra unchanged), n_null draws;
               z = (psi - null mean) / null sd; p_perm two-sided; sig = |z| > the two-sided Bonferroni normal quantile
               over that window's pair x band tests. n_null = 0 skips the null (z, p, sig = None).
      bands    measured only if the window holds >= min_cycles cycles of the band's low edge, else None
      lead_ms  |C|^2-weighted slope of the unwrapped cross-spectral phase over the band (> 0 = i leads j)
      P_ref    a second arm on the SAME trials (e.g. gain_rest): paired trial bootstrap of psi(P) - psi(P_ref),
               95 % CI -> diff, diff_ci, diff_sig (CI excludes 0); psi_ref = psi of P_ref.
    Returns {windows: {w: {band: {"i|j": {...}} or None}}, edges: {w: [significant edges, leader first]}, ...}.
    """
    from statistics import NormalDist

    def _psi(Sij, Sii, Sjj):
        C = Sij / np.sqrt(np.maximum(Sii * Sjj, 1e-30))
        return np.imag(np.sum(np.conj(C[..., :-1]) * C[..., 1:], axis=-1)), C
    bands = bands or PSI_BANDS
    rng = np.random.default_rng(rng_seed)
    names = [str(x) for x in names]
    npop = len(names)
    if P.shape[2] != npop or (P_ref is not None and P_ref.shape != P.shape):
        raise ValueError("P %s / P_ref %s do not match names %s" % (P.shape, None if P_ref is None else P_ref.shape, names))
    N = P.shape[1]
    pairs = [(i, j) for i in range(npop) for j in range(i + 1, npop)]
    out = {"names": names, "bands": {k: list(v) for k, v in bands.items()}, "fs": float(fs), "n_trials": int(N),
           "n_null": int(n_null), "alpha": alpha, "min_cycles": min_cycles, "windows_sub": {}, "windows": {},
           "edges": {}, "sign": "psi > 0 = first name of the pair leads", "estimator": "phase-slope index, Nolte 2008"}
    for wn, (a, b) in windows.items():
        L = int(b - a)
        F, fr = _psi_trial_spectra(P, a, b, groups)
        Fr = _psi_trial_spectra(P_ref, a, b, groups)[0] if P_ref is not None else None
        f_hz = fr * fs
        A = np.abs(F) ** 2                                               # [N, n_pop, nf]
        Sxx = A.sum(axis=0)
        Ar = np.abs(Fr) ** 2 if Fr is not None else None
        live = {bn: (lo * L / fs >= min_cycles) for bn, (lo, hi) in bands.items()}
        # rhythm strength per population (first-order strip, spec section 19): trial-mean power of the SAME
        # condition-removed spectra, relative to the 2-100 Hz total; a band below min_cycles is None
        fm = (f_hz >= 2.0) & (f_hz <= 100.0)
        psd = A.mean(axis=0)
        tot = np.maximum(psd[:, fm].sum(axis=1), 1e-30)
        out.setdefault("power", {})[wn] = {
            "f_hz": f_hz[fm].tolist(), "psd_rel": (psd[:, fm] / tot[:, None]).tolist(),
            "band_rel": {bn: ((psd[:, (f_hz >= lo) & (f_hz < hi)].sum(axis=1) / tot).tolist() if live[bn] else None)
                         for bn, (lo, hi) in bands.items()}}
        m_tests = max(1, len(pairs) * sum(live.values()))
        zc = NormalDist().inv_cdf(1.0 - alpha / (2.0 * m_tests))
        perms = np.stack([rng.permutation(N) for _ in range(n_null)]) if n_null > 0 else None
        Wb = (np.stack([np.bincount(rng.integers(0, N, N), minlength=N) for _ in range(n_boot)]).astype(np.float64)
              if Fr is not None else None)
        out["windows_sub"][wn] = [int(a), int(b)]
        res, edges = {}, []
        for bn, (lo, hi) in bands.items():
            idx = np.where((f_hz >= lo) & (f_hz < hi))[0]
            idx = idx[idx + 1 < f_hz.size]
            if not live[bn] or idx.size < 2:
                res[bn] = None
                continue
            sl = slice(int(idx[0]), int(idx[-1]) + 2)                    # band bins and the bin above each
            rb = {}
            for (i, j) in pairs:
                Xi, Xj = F[:, i, sl], F[:, j, sl]
                prod = Xi * np.conj(Xj)
                Sij = prod.sum(axis=0)
                psi, C = _psi(Sij, Sxx[i, sl], Sxx[j, sl])
                w2 = np.abs(C) ** 2
                ph = np.unwrap(np.angle(Sij))
                fb = f_hz[sl]
                wm = w2 / max(w2.sum(), 1e-30)
                fbar, pbar = (wm * fb).sum(), (wm * ph).sum()
                den = (wm * (fb - fbar) ** 2).sum()
                slope = (wm * (fb - fbar) * (ph - pbar)).sum() / den if den > 0 else np.nan
                e = {"psi": float(psi), "coh": float(np.abs(C[:-1]).mean()),
                     "lead_ms": float(slope / (2 * np.pi) * 1000.0)}
                if perms is not None:
                    nul = np.empty(n_null)
                    for c0_ in range(0, n_null, null_chunk):
                        pp = perms[c0_:c0_ + null_chunk]
                        Sp = np.einsum("nf,pnf->pf", Xi, np.conj(Xj[pp]))
                        nul[c0_:c0_ + null_chunk] = _psi(Sp, Sxx[i, sl][None], Sxx[j, sl][None])[0]
                    mu, sd = float(nul.mean()), float(nul.std())
                    zz = (psi - mu) / sd if sd > 0 else np.nan
                    e.update({"z": float(zz), "null_mean": mu, "null_sd": sd,
                              "p_perm": float((1 + np.sum(np.abs(nul - mu) >= abs(psi - mu))) / (1 + n_null)),
                              "sig": bool(np.isfinite(zz) and abs(zz) > zc)})
                    if e["sig"]:
                        lead, fol = (names[i], names[j]) if psi > 0 else (names[j], names[i])
                        edges.append({"from": lead, "to": fol, "band": bn, "z": abs(float(zz)),
                                      "lead_ms": abs(e["lead_ms"]), "coh": e["coh"]})
                if Fr is not None:
                    prodR = Fr[:, i, sl] * np.conj(Fr[:, j, sl])
                    psiR = _psi(prodR.sum(axis=0), Ar[:, i, sl].sum(0), Ar[:, j, sl].sum(0))[0]
                    bd = (_psi(Wb @ prod, Wb @ A[:, i, sl], Wb @ A[:, j, sl])[0]
                          - _psi(Wb @ prodR, Wb @ Ar[:, i, sl], Wb @ Ar[:, j, sl])[0])
                    lo_, hi_ = np.percentile(bd, [2.5, 97.5])
                    e.update({"psi_ref": float(psiR), "diff": float(psi - psiR), "diff_ci": [float(lo_), float(hi_)],
                              "diff_sig": bool(lo_ > 0 or hi_ < 0)})
                rb["%s|%s" % (names[i], names[j])] = e
            res[bn] = rb
        out["windows"][wn] = res
        out["edges"][wn] = sorted(edges, key=lambda d: -d["z"])
        out.setdefault("z_crit", {})[wn] = float(zc)
    return out


def fig2_first_order_rates(cnt, pops, n_rnn, n_md1, n_md, windows, frame_s):
    """FIG 2 first-order strip (spec section 19): per-cell firing rate (Hz) per cell type and window, one arm.
    cnt [frames, N, n_total] frame spike counts; pops = {E, PV, SOM, VIP: index arrays into the PFC axis}; MD1 are the
    n_md1 cells after n_rnn, MD2 the rest of the MD block."""
    groups = dict(pops)
    groups["MD1"] = np.arange(n_rnn, n_rnn + n_md1)
    groups["MD2"] = np.arange(n_rnn + n_md1, n_rnn + n_md)
    out = {}
    for wn, (f0, f1) in windows.items():
        c = np.asarray(cnt[f0:f1], dtype=np.float32).sum(axis=0)
        dur = (f1 - f0) * frame_s
        out[wn] = {g: (c[:, np.asarray(ix)].mean(axis=0) / dur).tolist() for g, ix in groups.items()}
    return out


def gain_pick_by_cell(G, cnt_ref, ctx, frames, n_e, cnt_int=None, n_perm=200, n_boot=500, top_frac=0.10, rng_seed=0):
    """FIG 2 option 11, 'which cells the gain picks' (the pre-stated fallback headline, spec section 19).
    Per E cell: dg = mean applied gain in context 0 minus context 1 over `frames` (intact arm; G [frames, N, >=n_e]);
    pref = the cell's own context preference, d' of its window spike count (context 0 vs 1), in a REFERENCE arm whose
    gain is held at rest (cnt_ref), so the preference is not created by the gain it is compared with. Split halves:
    dg from half A of the trials, pref from half B. rho = Spearman(dg, pref) over cells with spikes in the reference;
    null = context labels permuted (two-sided p); CI by cell bootstrap. aligned_top = among the top_frac cells by |pref|,
    the share whose gain is higher in their preferred context (0.5 = no alignment). rho_intact_pref repeats rho with the
    intact arm's preference (circular: the gain shapes that preference) for comparison only."""
    rng = np.random.default_rng(rng_seed)
    f0, f1 = frames
    gbar = np.asarray(G[f0:f1], dtype=np.float32).mean(axis=0)[:, :n_e]
    R = np.asarray(cnt_ref[f0:f1], dtype=np.float32).sum(axis=0)[:, :n_e]
    ctx = np.asarray(ctx).astype(int).ravel()
    keep = (R.sum(axis=0) > 0) & (gbar.std(axis=0) > 0)
    gbar, R = gbar[:, keep], R[:, keep]
    N = ctx.size
    perm = rng.permutation(N)
    hA, hB = np.sort(perm[:N // 2]), np.sort(perm[N // 2:])

    def _dg(ix, c):
        return gbar[ix[c[ix] == 0]].mean(0) - gbar[ix[c[ix] == 1]].mean(0)

    def _dp(M, ix, c):
        a, b = M[ix[c[ix] == 0]], M[ix[c[ix] == 1]]
        return (a.mean(0) - b.mean(0)) / np.sqrt(0.5 * (a.var(0) + b.var(0)) + 1e-9)

    def _rho(x, y):
        rx, ry = np.argsort(np.argsort(x)).astype(float), np.argsort(np.argsort(y)).astype(float)
        rx -= rx.mean(); ry -= ry.mean()
        d = np.sqrt((rx ** 2).sum() * (ry ** 2).sum())
        return float((rx * ry).sum() / d) if d > 0 else np.nan

    def _aligned(dg, pr):
        # on the SHAPE of dg (minus its mean over cells): a context difference in gain LEVEL gives every cell's dg one
        # sign and made this score read 0.12 on ZWN s456 E13 (2026-09-30), which is a level artefact, not anti-alignment
        k = max(1, int(round(top_frac * pr.size)))
        top = np.argsort(-np.abs(pr))[:k]
        dgs = dg - dg.mean()
        return float(np.mean(np.sign(dgs[top]) == np.sign(pr[top])))
    dgA, prB = _dg(hA, ctx), _dp(R, hB, ctx)
    rho, al = _rho(dgA, prB), _aligned(dgA, prB)
    nr, na = np.empty(n_perm), np.empty(n_perm)
    for i in range(n_perm):
        cp = rng.permutation(ctx)
        a_, b_ = _dg(hA, cp), _dp(R, hB, cp)
        nr[i], na[i] = _rho(a_, b_), _aligned(a_, b_)
    bs = np.empty(n_boot)
    for i in range(n_boot):
        j = rng.integers(0, dgA.size, dgA.size)
        bs[i] = _rho(dgA[j], prB[j])
    out = {"frames": [int(f0), int(f1)], "n_cells": int(keep.sum()), "n_cells_total": int(n_e), "rho": rho,
           "rho_ci": [float(np.nanpercentile(bs, 2.5)), float(np.nanpercentile(bs, 97.5))],
           "rho_null_p95_abs": float(np.nanpercentile(np.abs(nr), 95)),
           "p_perm": float((1 + np.sum(np.abs(nr) >= abs(rho))) / (1 + n_perm)),
           "aligned_top": al, "aligned_null_mean": float(np.nanmean(na)),
           "aligned_null_p95": float(np.nanpercentile(na, 95)), "top_frac": top_frac,
           "dg_full": _dg(np.arange(N), ctx).tolist(), "pref_full": _dp(R, np.arange(N), ctx).tolist(),
           "pref_arm": "reference arm (gain held at rest)"}
    if cnt_int is not None:
        Ri = np.asarray(cnt_int[f0:f1], dtype=np.float32).sum(axis=0)[:, :n_e][:, keep]
        out["rho_intact_pref"] = _rho(dgA, _dp(Ri, hB, ctx))
    return out


def fig2_same_rate_dynamics(Ppop, md_rate, window, fs, groups, arms=("intact", "gain_rest", "drive_off"), n_bins=8,
                            max_lag_ms=300.0, n_boot=200, n_cells=None, n_fam=4, rng_seed=0):
    """FIG 2 options 14 + 13: the same MD firing rate, different local dynamics in cortex.
    Ppop {arm: [T_sub, N]} E population spike sum per substep; md_rate {arm: [N]} per-trial MD2 rate (Hz) over the
    window; window = (a, b) in substeps; groups = per-trial condition whose mean time course is removed (from ALL of
    that arm's trials). Trials are MATCHED on MD2 rate across arms: quantile bins of the pooled rates, the same count per
    bin in every arm, drawn at random, so the analysed trials share one MD2 rate distribution.
    Per arm on the matched trials: E-population autocorrelation (per-trial FFT autocovariance averaged over trials,
    normalised at lag 1 substep because lag 0 carries the spike-count noise), lags up to max_lag_ms; tau_1e = first lag
    where it falls below 1/e (interpolated); tau_int = its integral up to the first zero crossing; E rate (Hz per cell if
    n_cells). Trial-bootstrap CIs for tau_1e and E rate, and per-lag bands for the curve."""
    rng = np.random.default_rng(rng_seed)
    a0, a1 = int(window[0]), int(window[1])
    L = a1 - a0
    dt_ms = 1000.0 / fs
    maxlag = int(min(round(max_lag_ms / dt_ms), L - 2))
    pooled = np.concatenate([np.asarray(md_rate[a], float) for a in arms])
    edges = np.quantile(pooled, np.linspace(0, 1, n_bins + 1))
    edges[-1] += 1e-9
    sel = {a: [] for a in arms}
    for k in range(n_bins):
        ins = {a: np.where((md_rate[a] >= edges[k]) & (md_rate[a] < edges[k + 1]))[0] for a in arms}
        m = min(len(v) for v in ins.values())
        for a in arms:
            if m > 0:
                sel[a].extend(rng.choice(ins[a], m, replace=False).tolist())
    g = np.asarray(groups).ravel()
    lags = np.arange(maxlag + 1)
    fam_edges = np.quantile(pooled, np.linspace(0, 1, n_fam + 1))
    fam_edges[-1] += 1e-9
    out = {"window_sub": [a0, a1], "n_bins": n_bins, "lag_ms": (lags[1:] * dt_ms).tolist(), "arms": {},
           "family_edges_hz": fam_edges.tolist(), "tau_def": "A exp(-t / tau) + floor fitted to the ACF from lag 1"}

    def _fit_exp(ac):
        from scipy.optimize import curve_fit
        t = (lags[1:] - 1) * dt_ms
        y = np.asarray(ac[1:], float)
        try:
            p_, _ = curve_fit(lambda t_, A_, tau_, c_: A_ * np.exp(-t_ / tau_) + c_, t, y,
                              p0=(max(1.0 - y[-1], 0.1), 20.0, y[-1]), bounds=([0.0, 0.5, -1.0], [2.0, 2000.0, 1.0]),
                              maxfev=5000)
            return float(p_[0]), float(p_[1]), float(p_[2])
        except (RuntimeError, ValueError):
            return np.nan, np.nan, np.nan

    def _tau(ac):
        below = np.where(ac[1:] < np.exp(-1))[0]
        if below.size == 0:
            return np.nan, np.nan
        k = below[0] + 1
        y0, y1 = ac[k - 1], ac[k]
        t1e = ((k - 1) + (y0 - np.exp(-1)) / (y0 - y1)) * dt_ms if y0 != y1 else k * dt_ms
        z = np.where(ac[1:] <= 0)[0]
        kz = (z[0] + 1) if z.size else ac.size
        # measured FROM LAG 1 (the normalising lag), so an exponential with time constant tau returns tau (SR1)
        return float(t1e - dt_ms), float(ac[1:kz].sum() * dt_ms)
    for a in arms:
        X = np.asarray(Ppop[a][a0:a1], dtype=np.float64).copy()
        for u in np.unique(g):
            mm = g == u
            X[:, mm] -= X[:, mm].mean(axis=1, keepdims=True)
        s = np.asarray(sel[a], int)
        # NO per-trial temporal demeaning: over a 300-sample window it biases the autocorrelation down (SR1 first run,
        # 2026-09-30: planted 39.0 ms read 30.5 ms, FAIL, kept as the record). Only the condition mean is removed; the
        # trial-level offsets that remain show up as a constant floor, which the exponential-plus-floor fit absorbs
        # (ZWN s456 E13 first run: gain_rest ACF never crossed 1/e, drive_off 250 ms = that floor).
        nfft = 1 << int(np.ceil(np.log2(2 * L)))
        Fx = np.fft.rfft(X, n=nfft, axis=0)
        Rall = np.fft.irfft(np.abs(Fx) ** 2, n=nfft, axis=0)[:maxlag + 1] / (L - lags)[:, None]   # [lags, all trials]
        Rk = Rall[:, s]

        def _acf(w, R_=Rk):
            r = R_ @ w / w.sum()
            return r / r[1]
        w1 = np.ones(s.size)
        ac = _acf(w1)
        t1e, tint = _tau(ac)
        fit = _fit_exp(ac)
        mr = np.asarray(md_rate[a], float)
        # families = equal-count MD2-rate bands WITHIN this arm (2026-10-01: pooled-quantile bands left 2-3 non-empty
        # families per arm on ZWN s456, too thin for panel D)
        fe_a = np.quantile(mr, np.linspace(0, 1, n_fam + 1))
        fe_a[-1] += 1e-9
        fam = []
        for k in range(len(fe_a) - 1):
            mk = (mr >= fe_a[k]) & (mr < fe_a[k + 1])
            if mk.sum() >= 10:
                acb_ = _acf(mk.astype(float), Rall)
                fam.append({"md2_lo": float(fe_a[k]), "md2_hi": float(fe_a[k + 1]), "n": int(mk.sum()),
                            "md2_mean": float(mr[mk].mean()), "acf": acb_[1:].tolist(), "tau_fit_ms": _fit_exp(acb_)[1]})
        er = np.asarray(Ppop[a][a0:a1, s], dtype=np.float64).sum(axis=0) / (L * dt_ms / 1000.0)
        if n_cells:
            er = er / n_cells
        bt, be, bac = np.empty(n_boot), np.empty(n_boot), np.empty((n_boot, maxlag))
        for i in range(n_boot):
            w = np.bincount(rng.integers(0, s.size, s.size), minlength=s.size).astype(float)
            acb = _acf(w)
            bt[i] = _fit_exp(acb)[1]
            be[i] = float((er * w).sum() / w.sum())
            bac[i] = acb[1:]
        out["arms"][a] = {"n_trials": int(s.size), "md2_rate_matched": float(np.mean(np.asarray(md_rate[a])[s])),
                          "md2_rate_matched_trials": np.asarray(md_rate[a], float)[s].tolist(),
                          "md2_rate_all": float(np.mean(md_rate[a])), "acf": ac[1:].tolist(),
                          "acf_lo": np.nanpercentile(bac, 2.5, axis=0).tolist(),
                          "acf_hi": np.nanpercentile(bac, 97.5, axis=0).tolist(),
                          "tau_1e_ms": t1e, "tau_fit_ms": fit[1], "fit_amp": fit[0], "fit_floor": fit[2],
                          "tau_fit_ci": [float(np.nanpercentile(bt, 2.5)), float(np.nanpercentile(bt, 97.5))],
                          "families": fam,
                          "tau_int_ms": tint, "e_rate": float(er.mean()),
                          "e_rate_ci": [float(np.nanpercentile(be, 2.5)), float(np.nanpercentile(be, 97.5))],
                          "e_rate_unit": "Hz per cell" if n_cells else "population spikes per s"}
    return out


def _spearman(x, y):
    rx, ry = np.argsort(np.argsort(x)).astype(float), np.argsort(np.argsort(y)).astype(float)
    rx -= rx.mean(); ry -= ry.mean()
    d = np.sqrt((rx ** 2).sum() * (ry ** 2).sum())
    return float((rx * ry).sum() / d) if d > 0 else np.nan


def md_context_split(cnt, ctx, n_rnn, n_md1, n_md, windows, frame_s):
    """FIG 2 v2 comparison (2026-10-02, validation v2 = ZWN + MD context-balance loss): does context sit in HOW MUCH MD
    fires or in WHICH MD cells fire? Per MD population (MD1 = the n_md1 cells after n_rnn, MD2 = the rest) and window: each
    cell's rate (Hz) in context 0 (attend vision) and context 1 (attend audition), the population rate ratio vis/aud, the
    share of cells firing more in vision trials, the share with |d'| > 0.5, and each cell's d'. cnt [frames, N, n_total]."""
    ctx = np.asarray(ctx).astype(int).ravel()
    out = {}
    for wn, (f0, f1) in windows.items():
        r = np.asarray(cnt[f0:f1], dtype=np.float32).sum(axis=0) / ((f1 - f0) * frame_s)
        out[wn] = {}
        for nm, ix in (("MD1", np.arange(n_rnn, n_rnn + n_md1)), ("MD2", np.arange(n_rnn + n_md1, n_rnn + n_md))):
            a0, a1 = r[ctx == 0][:, ix], r[ctx == 1][:, ix]
            v, u = a0.mean(axis=0), a1.mean(axis=0)
            dp = (v - u) / (np.sqrt(0.5 * (a0.var(axis=0) + a1.var(axis=0))) + 1e-9)
            out[wn][nm] = {"rate_vis": v.tolist(), "rate_aud": u.tolist(), "ratio": float(v.mean() / max(u.mean(), 1e-9)),
                           "frac_pref_vis": float(np.mean(v > u)), "frac_selective": float(np.mean(np.abs(dp) > 0.5)),
                           "dprime": dp.tolist(), "window": [int(f0), int(f1)]}
    return out


def md_count_decode_curve(cnt, ctx, n_rnn, n_md1, n_md, window, n_cells=(1, 2, 4, 8, 16, 32, 64, 128), n_rep=10,
                          rng_seed=0):
    """FIG 2 'what sets the gain' (2026-10-05, user decision): how much context is carried by WHICH MD cells fire versus
    HOW MUCH MD fires in total. Per MD population and trial: each cell's spike count in `window` (frames). For each n in
    n_cells (capped at the population size): n_rep random subsets of n cells, 5-fold CV logistic decode of context
    (cv_logreg_acc, the CTXD estimator) from the n per-cell counts -> mean and sd over subsets. 'total' = the same decode
    from the population's summed count (one feature: a rate read). cnt [frames, N, n_total]."""
    rng = np.random.default_rng(rng_seed)
    ctx = np.asarray(ctx).astype(int).ravel()
    f0, f1 = window
    out = {"window": [int(f0), int(f1)], "n_rep": int(n_rep)}
    for nm, ix in (("MD1", np.arange(n_rnn, n_rnn + n_md1)), ("MD2", np.arange(n_rnn + n_md1, n_rnn + n_md))):
        X = np.asarray(cnt[f0:f1][:, :, ix], dtype=np.float64).sum(axis=0)          # [N, cells]
        ns = [int(n) for n in n_cells if n <= ix.size]
        mean, sd = [], []
        for n in ns:
            reps = [cv_logreg_acc(X[:, rng.choice(ix.size, n, replace=False)], ctx)
                    for _ in range(1 if n == ix.size else int(n_rep))]
            mean.append(float(np.mean(reps))); sd.append(float(np.std(reps)))
        out[nm] = {"n_cells": ns, "acc_mean": mean, "acc_sd": sd,
                   "total": cv_logreg_acc(X.sum(axis=1, keepdims=True), ctx), "n_pop": int(ix.size),
                   "mean_spikes_per_cell": float(X.mean()),
                   # every single cell's own decode (the subset curve saturates by 2-4 cells on v2, so the per-cell
                   # distribution against the total-count decode is the readable form; 2026-10-05)
                   "per_cell": [cv_logreg_acc(X[:, [j]], ctx) for j in range(ix.size)]}
    return out


def pulse_evoked_response(X_pulse, X_base, pulse_t, which=(0,), pre=5, post=40, scale=None, dt_ms=2.0, n_boot=300,
                          rng_seed=0, per_trial=False, pre_state=None, state_series=0,
                          win_early=(0, 9), win_late=(10, None)):
    """FIG 2 panel I (2026-10-05, user: 'MD1 / MD2 probe pulse'; Sage: 'trigger average every time you stimulate ...
    peak, rise time rather than correlation'). X_pulse, X_base [T, N, P] (or [T, N]): per-substep series (population spike
    sums, or summed synaptic current onto E) of a pulsed arm and its unpulsed arm on the SAME trials and noise; they must be
    identical before the first pulse (checked, ValueError otherwise), so the difference is the pulse's own effect.
    Evoked e(k) = X_pulse(t + k) - X_base(t + k) for k = -pre..post substeps around each pulse t in pulse_t[:, which]
    ([N, n_pulses] global substeps), averaged over those pulses per trial, then over trials; scale [P] divides each series
    (cells x dt -> Hz per cell). Per series, from k >= 0: 'mean' trace and trial-bootstrap 95 % band ('lo', 'hi');
    'peak' = signed value of the largest |mean|, 'peak_ms'; 'onset_ms' = first k from which the band excludes 0 on two
    consecutive bins (None if never); 'rise_ms' = 10 % -> 90 % of |peak| between onset and peak; 'net' = mean over k =
    0..post (the overall push).

    per_trial (2026-10-17, Fig 2 K1/K4): ALSO return the PER-TRIAL window means that a slope needs, because an average
    cannot separate a multiplicative from an additive influence (the mean of each is one number holding both). Adds
    out['per_trial'] = {'state': [N] pre-pulse activity of series `state_series` averaged over k = -pre_state..-1 of the
    UNPULSED arm, i.e. the cortical state the pulse met, taken from the pulse-free reference so it is never contaminated
    by the pulse itself (for which=(0,) the two arms are additionally bit-identical over that window; for a LATER pulse
    the pulsed arm already carries an earlier pulse there, which is exactly why the state is read from X_base and not
    from X_pulse). It shares no substep with the evoked windows, which start at k = 0;
    'early': [N, P] and 'late': [N, P] = the evoked response averaged over
    win_early and win_late in substeps from the pulse. The default split is the MD loop delay (CANON4 md_loop_delay = 9
    substeps = 18 ms): k = 0..9 is before the loop closes and is feedforward-dominated, k >= 10 is recurrent. Regressing
    'early'/'late' on 'state' gives the drive and gain reads; the matched-pair construction already cancels the ongoing
    fluctuation common to both arms, so the surviving dependence on 'state' is the pulse's own state-dependence.
    Default per_trial=False leaves every existing output byte-identical."""
    Xp = np.asarray(X_pulse, np.float64)
    Xb = np.asarray(X_base, np.float64)
    if Xp.ndim == 2:
        Xp, Xb = Xp[..., None], Xb[..., None]
    pulse_t = np.asarray(pulse_t, int)
    sel = pulse_t[:, list(which)]
    if sel.min() - pre < 0 or sel.max() + post >= Xp.shape[0]:      # a negative index would wrap silently
        raise ValueError("pulse_evoked_response: window [-%d, +%d] leaves the trial for pulses %d..%d (T = %d)"
                         % (pre, post, sel.min(), sel.max(), Xp.shape[0]))
    ps = int(pre if pre_state is None else pre_state)
    if per_trial and sel.min() - ps < 0:                            # same wrap trap on the longer state window
        raise ValueError("pulse_evoked_response: pre_state window of %d substeps leaves the trial for pulse %d"
                         % (ps, sel.min()))
    if per_trial and ps < 1:
        raise ValueError("pulse_evoked_response: pre_state must be >= 1 substep, got %d" % ps)
    t_first = int(pulse_t.min())
    if not np.array_equal(Xp[:t_first], Xb[:t_first]):
        raise ValueError("pulse_evoked_response: pulsed and unpulsed arms differ before the first pulse (not paired)")
    N, P = Xp.shape[1], Xp.shape[2]
    ks = np.arange(-pre, post + 1)
    tr = np.arange(N)[:, None]
    D = np.mean([Xp[pulse_t[:, j][:, None] + ks[None, :], tr] - Xb[pulse_t[:, j][:, None] + ks[None, :], tr]
                 for j in which], axis=0)                                          # [N, L, P]
    if scale is not None:
        D = D / np.asarray(scale, float)[None, None, :]
    rng = np.random.default_rng(rng_seed)
    B = np.stack([D[rng.integers(0, N, N)].mean(0) for _ in range(int(n_boot))])    # [n_boot, L, P]
    mean, lo, hi = D.mean(0), np.percentile(B, 2.5, axis=0), np.percentile(B, 97.5, axis=0)
    out = {"lags_ms": (ks * dt_ms).tolist(), "which_pulses": list(which), "n_trials": int(N), "series": []}
    for p in range(P):
        m, l_, h_ = mean[pre:, p], lo[pre:, p], hi[pre:, p]
        j = int(np.argmax(np.abs(m)))
        pk = float(m[j])
        sig = (l_ > 0) | (h_ < 0)
        on = next((i for i in range(len(sig) - 1) if sig[i] and sig[i + 1]), None)
        rise = None
        if on is not None and on <= j and pk != 0:
            seg = m[on:j + 1] * np.sign(pk)
            i10 = int(np.argmax(seg >= 0.1 * abs(pk)))
            i90 = int(np.argmax(seg >= 0.9 * abs(pk)))
            rise = float((i90 - i10) * dt_ms)
        out["series"].append({"mean": mean[:, p].tolist(), "lo": lo[:, p].tolist(), "hi": hi[:, p].tolist(), "peak": pk,
                              "peak_ms": float(j * dt_ms), "onset_ms": None if on is None else float(on * dt_ms),
                              "rise_ms": rise, "net": float(m.mean())})
    if per_trial:
        if not (0 <= int(state_series) < P):
            raise ValueError("pulse_evoked_response: state_series %d is outside the %d series"
                             % (int(state_series), P))
        S = np.mean([Xb[pulse_t[:, j][:, None] + np.arange(-ps, 0)[None, :], tr][:, :, state_series].mean(1)
                     for j in which], axis=0)                                      # [N] cortical state the pulse met
        if scale is not None:
            sc_s = float(np.asarray(scale, float)[state_series])
            if sc_s == 0.0:
                raise ValueError("pulse_evoked_response: scale[%d] is 0, the state would be infinite" % state_series)
            S = S / sc_s
        L = D.shape[1]

        def _win(w):
            a = int(w[0]) + pre
            b = L if w[1] is None else int(w[1]) + pre + 1
            if not (pre <= a < b <= L):
                raise ValueError("pulse_evoked_response: window %s is outside k = %d..%d" % (str(w), -pre, post))
            return D[:, a:b, :].mean(1)                                            # [N, P]
        out["per_trial"] = {"state": S.tolist(), "state_series": int(state_series), "pre_state": int(ps),
                            "win_early": [int(win_early[0]), None if win_early[1] is None else int(win_early[1])],
                            "win_late": [int(win_late[0]), None if win_late[1] is None else int(win_late[1])],
                            "early": _win(win_early).tolist(), "late": _win(win_late).tolist(),
                            "n_trials": int(N), "dt_ms": float(dt_ms)}
    return out


def gain_level_shape(G, ctx, labels, readout_W, frames, n_e, G_ref=None, n_sub=96, n_perm=200, n_boot=300, kmax=4,
                     rng_seed=0):
    """FIG 2 HEADLINE, 'level versus shape of the gain' (user decision 2026-09-30, spec section 19c).
    G [T, N, >=n_e] applied E gain per frame (intact arm). Per trial and frame: level = mean E gain - 0.5 (the rest);
    shape = the gain pattern minus its own mean over cells. frames = the scoring window (late delay).
      (1) how many shapes, how consistent: cosine similarity of window-mean shapes for n_sub trials per context (sorted
          by context then target) -> 'sim' matrix; mean within- vs between-context similarity; split-half reliability of
          the context shape difference (correlation over cells of the difference from two disjoint trial halves);
          k-means on the unit shapes for k = 1..kmax (inertia, silhouette, adjusted Rand of k=2 against context).
      (2) level and shape through the trial: every trial's level per frame; every held-out trial's shape projected on
          the context shape axis (axis from the other half), per frame.
      (3) what the shapes turn up: per E cell, the context shape difference (context 0 minus 1, half A) against the
          cell's READOUT preference, ||W_readout to context 0's targets|| - ||to context 1's targets|| (targets 0,1 belong
          to context 0: swl_psycho checks lab // 2 == ctx); Spearman rho, label-permutation null, cell-bootstrap CI.
      G_ref {arm: G} adds each arm's mean level per frame (e.g. MD2 silenced, gain half)."""
    rng = np.random.default_rng(rng_seed)
    Gf = np.asarray(G, dtype=np.float32)[:, :, :n_e]
    T, N, _ = Gf.shape
    ctx = np.asarray(ctx).astype(int).ravel()
    lab = np.asarray(labels).astype(int).ravel()
    lev = Gf.mean(axis=2) - 0.5
    S = Gf - Gf.mean(axis=2, keepdims=True)
    del Gf
    f0, f1 = frames
    Sw = S[f0:f1].mean(axis=0).astype(np.float64)
    Swn = Sw / (np.linalg.norm(Sw, axis=1, keepdims=True) + 1e-12)
    hA = np.zeros(N, bool)
    for c in (0, 1):
        ii = rng.permutation(np.nonzero(ctx == c)[0])
        hA[ii[: ii.size // 2]] = True
    hB = ~hA

    def _diff(m, c):
        return Sw[m & (c == 0)].mean(0) - Sw[m & (c == 1)].mean(0)
    dA, dB = _diff(hA, ctx), _diff(hB, ctx)

    def _dunit(m0, m1):
        return float(np.linalg.norm(m0 / (np.linalg.norm(m0) + 1e-12) - m1 / (np.linalg.norm(m1) + 1e-12)))
    # SWITCH RULE on the gain SHAPE (spec 19c, fixed 2026-09-30 before the ZWN render): the between-context distance of
    # the unit mean shapes above its label-permutation null (p < 0.05) AND, at MATCHED sample size (half-trial means on
    # both sides), at least 2x the within-context split-half distance
    d_ctx = _dunit(Sw[ctx == 0].mean(0), Sw[ctx == 1].mean(0))
    d_between_h = float(np.mean([_dunit(Sw[hA & (ctx == 0)].mean(0), Sw[hB & (ctx == 1)].mean(0)),
                                 _dunit(Sw[hB & (ctx == 0)].mean(0), Sw[hA & (ctx == 1)].mean(0))]))
    d_within = float(np.mean([_dunit(Sw[hA & (ctx == c)].mean(0), Sw[hB & (ctx == c)].mean(0)) for c in (0, 1)]))
    dn = np.empty(n_perm)
    for i in range(n_perm):
        cp_ = rng.permutation(ctx)
        dn[i] = _dunit(Sw[cp_ == 0].mean(0), Sw[cp_ == 1].mean(0))
    p_rule = float((1 + np.sum(dn >= d_ctx)) / (1 + n_perm))
    shape_rule = {"d_ctx": d_ctx, "d_between_half": d_between_h, "d_within": d_within,
                  "d_null_p95": float(np.percentile(dn, 95)), "p_perm": p_rule,
                  "ratio_to_within": (d_between_h / d_within) if d_within > 0 else None,
                  "pass": bool(p_rule < 0.05 and d_between_h >= 2.0 * d_within),
                  "rule": "p_perm < 0.05 AND half-sample between-context distance >= 2 x within-context; 2 of 3 seeds"}
    ax = dA / (np.linalg.norm(dA) + 1e-12)
    proj = np.einsum("tnc,c->tn", S[:, hB], ax.astype(np.float32))
    pick = []
    for c in (0, 1):
        ii = np.nonzero(ctx == c)[0]
        ii = rng.choice(ii, min(n_sub, ii.size), replace=False)
        pick.extend(ii[np.argsort(lab[ii], kind="stable")].tolist())
    pick = np.asarray(pick)
    sim = Swn[pick] @ Swn[pick].T
    cp = ctx[pick]
    same = (cp[:, None] == cp[None, :]) & ~np.eye(pick.size, dtype=bool)
    diffm = cp[:, None] != cp[None, :]
    out = {"frames": [int(f0), int(f1)], "n_trials": int(N), "n_cells": int(n_e), "shape_rule": shape_rule,
           "sim_within": float(sim[same].mean()), "sim_between": float(sim[diffm].mean()),
           "split_half_r": float(np.corrcoef(dA, dB)[0, 1]),
           "pick_ctx": cp.tolist(), "pick_label": lab[pick].tolist(),
           "level_ctx_frame": {str(c): lev[:, ctx == c].mean(axis=1).tolist() for c in (0, 1)},
           "level_window_ctx": {str(c): float(lev[f0:f1][:, ctx == c].mean()) for c in (0, 1)},
           "proj_ctx": ctx[hB].tolist(), "ctx_all": ctx.tolist()}
    try:
        from sklearn.cluster import KMeans
        from sklearn.metrics import silhouette_score, adjusted_rand_score
        ks = {}
        for k in range(1, kmax + 1):
            km = KMeans(n_clusters=k, n_init=10, random_state=rng_seed).fit(Swn)
            ks[str(k)] = {"inertia": float(km.inertia_),
                          "silhouette": (float(silhouette_score(Swn, km.labels_)) if k > 1 else None),
                          "ari_vs_context": (float(adjusted_rand_score(ctx, km.labels_)) if k > 1 else None)}
        out["kmeans"] = ks
    except ImportError:
        out["kmeans"] = None
    W = np.asarray(readout_W, dtype=np.float64)[:, :n_e]
    rp = np.linalg.norm(W[[0, 1]], axis=0) - np.linalg.norm(W[[2, 3]], axis=0)
    rho = _spearman(dA, rp)
    nul = np.empty(n_perm)
    for i in range(n_perm):
        nul[i] = _spearman(_diff(hA, rng.permutation(ctx)), rp)
    bs = np.empty(n_boot)
    for i in range(n_boot):
        j = rng.integers(0, n_e, n_e)
        bs[i] = _spearman(dA[j], rp[j])
    out["meaning"] = {"rho_shape_vs_readout_pref": rho, "p_perm": float((1 + np.sum(np.abs(nul) >= abs(rho))) / (1 + n_perm)),
                      "null_p95_abs": float(np.percentile(np.abs(nul), 95)),
                      "ci": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                      "readout_pref_def": "||W to targets 0,1 (context 0)|| - ||W to targets 2,3 (context 1)||"}
    if G_ref:
        out["level_ref_frame"] = {a: (np.asarray(g, dtype=np.float32)[:, :, :n_e].mean(axis=2) - 0.5).mean(axis=1).tolist()
                                  for a, g in G_ref.items()}
    if G_ref:   # 2026-10-01: per-context level and shape-axis projection of each reference arm (user: reference lines in the
        out["proj_ref_frame"], out["level_ref_ctx_frame"] = {}, {}   # shape panel too); same trials, same axis as intact
        for a_, g_ in G_ref.items():
            Gr = np.asarray(g_, dtype=np.float32)[:, :, :n_e]
            pr = np.einsum("tnc,c->tn", Gr - Gr.mean(axis=2, keepdims=True), ax.astype(np.float32))
            lr = Gr.mean(axis=2) - 0.5
            out["proj_ref_frame"][a_] = {str(c): pr[:, ctx == c].mean(axis=1).tolist() for c in (0, 1)}
            out["level_ref_ctx_frame"][a_] = {str(c): lr[:, ctx == c].mean(axis=1).tolist() for c in (0, 1)}
            del Gr, pr, lr
    # 2026-10-01 (user: 'why is vision less vision-like in the cue?'): the late-delay axis is REVERSED in the cue, because the
    # context pattern flips at delay onset. Moment-by-moment axis instead: at each frame, the held-out vision-minus-audition
    # mean shape (half A) is the axis and half-B trials are projected on it, so vision > audition whenever the patterns differ;
    # a flat gain (no pattern) projects to 0. Reference arms use the same per-frame axes.
    mA0, mA1 = S[:, hA & (ctx == 0)].mean(axis=1), S[:, hA & (ctx == 1)].mean(axis=1)
    axt = mA0 - mA1
    axt = axt / (np.linalg.norm(axt, axis=1, keepdims=True) + 1e-12)
    proj_t = np.einsum("tnc,tc->tn", S[:, hB], axt.astype(np.float32))
    out["proj_t_ctx_frame"] = {str(c): proj_t[:, ctx[hB] == c].mean(axis=1).tolist() for c in (0, 1)}
    if G_ref:
        out["proj_t_ref_frame"] = {}
        for a_, g_ in G_ref.items():
            Gr = np.asarray(g_, dtype=np.float32)[:, :, :n_e]
            pr = np.einsum("tnc,tc->tn", Gr - Gr.mean(axis=2, keepdims=True), axt.astype(np.float32))
            out["proj_t_ref_frame"][a_] = {str(c): pr[:, ctx == c].mean(axis=1).tolist() for c in (0, 1)}
            del Gr, pr
    mats = {"ls_sim": sim.astype(np.float16), "ls_level": lev.astype(np.float16), "ls_proj": proj.astype(np.float16), "ls_proj_t": proj_t.astype(np.float16),
            "ls_dshape": dA.astype(np.float32), "ls_readout_pref": rp.astype(np.float32)}
    return out, mats


def ee_pair_coupling(cnt, ctx, labels, e_idx, windows, frame_s, n_cells=250, ratematch=("gain_rest", "drive_off"),
                     n_thin=5, n_boot=100, rng_seed=0, edges=None, min_spk=0.5, return_pairs=False):
    """FIG 2 panel (2026-10-02, user: 'swap in E-E coupling'): the DISTRIBUTION of E-E pair noise correlations per route arm
    and window, with a per-cell RATE-MATCHED control (the gain is a second-order operation: it scales E->E interactions).
    Estimator = signature_operator_map 'ncorr': the n_cells most active E cells of the intact arm (whole-trial counts),
    window spike counts, condition (ctx x label) means removed, Pearson r across trials, every pair i < j. Here every
    pair's r is kept (histogram on fixed edges + quartiles) instead of only the mean.
    Cells: of the selected cells a window uses those with >= min_spk mean spikes per trial in EVERY arm (a silent cell's r
    is undefined); n_cells_used is reported and the same pairs enter every arm (paired).
    Rate control: count correlations fall with spikes per window at a FIXED underlying coupling (thinning multiplies the
    covariance by p_i p_j but the variance less). For each arm in ratematch BOTH conditions are binomially thinned, cell by
    cell, to the LOWER of the two rates (m_i = min(mean_arm_i, mean_intact_i); intact p = m_i / mean_intact_i, arm p =
    m_i / mean_arm_i; n_thin draws each, r averaged pair-wise) -> 'intact@<arm>' and '<arm>@matched'. (2026-10-02 review
    fix: the first version thinned only the intact counts, so a cell whose rate ROSE in the arm kept its rate advantage;
    measured 19-94 % of cells for drive off. frac_capped = share of cells whose ARM was thinned.)
    diff[arm]: mean pair r(<arm>@matched) minus r(intact@<arm>) ('vs_matched', coupling change beyond the rate change) and
    raw r(arm) minus r(intact) ('vs_intact'), each with a paired trial bootstrap (the same resampled trials in every term;
    thinning draws fixed) -> se and z. cnt {arm: [frames, N, n_total]}; e_idx = E cell indices; windows {name: (f0, f1)}.
    return_pairs (2026-10-04, panel F distributions): res['pairs'] = per-pair r for 'intact', every arm, and the matched
    'intact@<arm>' / '<arm>@matched' (same pair order, float32); the caller moves them out of the JSON."""
    rng = np.random.default_rng(rng_seed)
    edges = np.linspace(-1.0, 1.0, 101) if edges is None else np.asarray(edges, float)   # full r range (choice pools anti-correlate)
    ctx = np.asarray(ctx).astype(int)
    grp = ctx * 4 + np.asarray(labels).astype(int)
    N = ctx.size
    e_idx = np.asarray(e_idx, int)
    arms = list(cnt.keys())
    if "intact" not in arms:
        raise ValueError("ee_pair_coupling: needs an intact arm")
    tot = np.asarray(cnt["intact"][:, :, e_idx], np.float64).sum(axis=(0, 1))
    sel = e_idx[np.argsort(-tot)[:n_cells]]
    Wb = np.stack([np.bincount(rng.integers(0, N, N), minlength=N) for _ in range(n_boot)]).astype(np.float64)
    ones = np.ones(N)

    def _decond(X):
        Y = np.asarray(X, np.float64).copy()
        for g in np.unique(grp):
            m = grp == g
            Y[m] -= Y[m].mean(0, keepdims=True)
        return Y

    def _summ(r, rate_hz):
        q25, q50, q75 = (float(x) for x in np.percentile(r, [25, 50, 75]))
        return {"hist": np.histogram(np.clip(r, edges[0], edges[-1]), edges)[0].tolist(), "median": q50, "q25": q25,
                "q75": q75, "mean": float(r.mean()), "rate_hz": float(rate_hz)}
    out = {"edges": edges.tolist(), "n_cells": int(sel.size), "min_spk": float(min_spk), "n_thin": int(n_thin),
           "n_boot": int(n_boot), "sel_E": sel.tolist(), "windows": {}}
    for w, (f0, f1) in windows.items():
        T_s = (int(f1) - int(f0)) * float(frame_s)
        X = {a: np.asarray(cnt[a][int(f0):int(f1)][:, :, sel], np.int64).sum(0) for a in arms}      # [N, C] counts
        mu = {a: X[a].mean(0) for a in arms}
        keep = np.all(np.stack([mu[a] >= min_spk for a in arms]), axis=0)
        C = int(keep.sum())
        res = {"n_cells_used": C, "window_frames": [int(f0), int(f1)], "arms": {}, "matched": {}, "diff": {},
               "frac_capped": {}}
        if C < 3:
            out["windows"][w] = res
            continue
        iu = np.triu_indices(C, 1)
        Xd = {a: _decond(X[a][:, keep]) for a in arms}
        pairs = {}
        for a in arms:
            r_a = _sig_wcorr(Xd[a], ones)[iu]
            res["arms"][a] = _summ(r_a, mu[a][keep].mean() / T_s)
            pairs[a] = r_a.astype(np.float32)
        for a in [x for x in ratematch if x in arms]:
            m_ = np.minimum(mu[a][keep], mu["intact"][keep])                     # each cell at the lower of its two rates
            p_i = m_ / np.maximum(mu["intact"][keep], 1e-12)
            p_a = m_ / np.maximum(mu[a][keep], 1e-12)
            res["frac_capped"][a] = float(np.mean(mu[a][keep] > mu["intact"][keep]))
            Xt = [_decond(rng.binomial(X["intact"][:, keep], p_i)) for _ in range(int(n_thin))]
            Xa = [_decond(rng.binomial(X[a][:, keep], p_a)) for _ in range(int(n_thin))]
            rt = np.mean([_sig_wcorr(x_, ones)[iu] for x_ in Xt], axis=0)
            ram = np.mean([_sig_wcorr(x_, ones)[iu] for x_ in Xa], axis=0)
            res["matched"]["intact@" + a] = _summ(rt, m_.mean() / T_s)            # expected thinned rate
            res["matched"][a + "@matched"] = _summ(ram, m_.mean() / T_s)
            pairs["intact@" + a], pairs[a + "@matched"] = rt.astype(np.float32), ram.astype(np.float32)
            bm, bi = [], []
            for b in range(int(n_boot)):
                wt = Wb[b]
                ra = _sig_wcorr(Xd[a], wt)[iu].mean()
                bm.append(np.mean([_sig_wcorr(x_, wt)[iu].mean() for x_ in Xa]) -
                          np.mean([_sig_wcorr(x_, wt)[iu].mean() for x_ in Xt]))
                bi.append(ra - _sig_wcorr(Xd["intact"], wt)[iu].mean())
            d_m = float(ram.mean()) - float(rt.mean())
            d_i = res["arms"][a]["mean"] - res["arms"]["intact"]["mean"]
            se_m, se_i = float(np.std(bm)), float(np.std(bi))
            res["diff"][a] = {"vs_matched": d_m, "se_matched": se_m, "z_matched": d_m / se_m if se_m > 0 else float("nan"),
                              "vs_intact": d_i, "se_intact": se_i, "z_intact": d_i / se_i if se_i > 0 else float("nan")}
        if return_pairs:
            res["pairs"] = pairs
        out["windows"][w] = res
    return out


def celltype_directed_lag(P, names, windows, fs, groups=None, max_lag_ms=60.0, n_null=200, alpha=0.05, rng_seed=0,
                          P_ref=None, n_boot=200, boot_W=None, return_xcorr=False):
    """DIRECTED CELL-TYPE INTERACTION IN THE TIME DOMAIN (user choice 2026-09-30: the model has no population rhythm, so
    arrows come from lags; band colour only where PSI shows one band dominating, decided in the renderer).
    For every pair i < j and window: condition-removed population signals, trial-summed cross-covariance
    c(k) = sum_t x_i(t) x_j(t + k) via FFT, normalised to a correlation r(k), lags |k| <= max_lag_ms.
      D = mean_{k=1..K} r(k) - mean_{k=1..K} r(-k): > 0 means i's past predicts j's future, i LEADS (sign checked on a
          planted lead, DL1). peak_lag_ms = lag of max |r| (> 0 = i leads). null = j's trials permuted; z; sig =
          |z| > two-sided Bonferroni over the window's pairs. P_ref (same trials, another arm): paired bootstrap of
          D - D_ref -> diff, diff_ci, diff_sig. boot_W [n_boot, N] trial resample counts (e.g. signature_operator_map's
          Wb): adds 'boot', D on each resample, so window contrasts of D are paired (no extra RNG draws).
          return_xcorr (2026-10-02): adds 'xcorr' (r(k), lags -K..K) and 'lags_ms' per pair. D is SIGNED: an inhibitory
          lead (i's spikes followed by LESS j) gives r(+k) < 0 and so D < 0, the same sign as 'j leads'. Read the
          lead direction from the curve or a sign-free estimator (group delay), never from the sign of D alone.
    Returns {windows: {w: {"i|j": {...}}}, edges: {w: [...]}}."""
    from statistics import NormalDist
    rng = np.random.default_rng(rng_seed)
    names = [str(x) for x in names]
    npop = len(names)
    N = P.shape[1]
    pairs = [(i, j) for i in range(npop) for j in range(i + 1, npop)]
    K = max(1, int(round(max_lag_ms * fs / 1000.0)))
    dt_ms = 1000.0 / fs
    out = {"names": names, "max_lag_ms": max_lag_ms, "n_null": n_null, "windows_sub": {}, "windows": {}, "edges": {},
           "sign": "D > 0 = first name of the pair leads"}

    def _prep(Pa, a, b):
        X = np.asarray(Pa[a:b], dtype=np.float64).copy()
        g = np.zeros(X.shape[1], int) if groups is None else np.asarray(groups).ravel()
        for u in np.unique(g):
            m = g == u
            X[:, m] -= X[:, m].mean(axis=1, keepdims=True)
        L = X.shape[0]
        nfft = 1 << int(np.ceil(np.log2(2 * L)))
        F = np.transpose(np.fft.rfft(X, n=nfft, axis=0), (1, 2, 0))           # [N, n_pop, nf]
        var = (X ** 2).sum(axis=0).mean(axis=0) / L                          # [n_pop]
        return F, var, L, nfft
    for wn, (a, b) in windows.items():
        F, var, L, nfft = _prep(P, a, b)
        Kw = min(K, L - 2)
        kk = np.arange(1, Kw + 1)
        norm_k = (L - kk).astype(float)

        def _D(Cs, vi, vj, n_tr):
            c = np.fft.irfft(Cs, n=nfft, axis=-1)
            s = np.sqrt(vi * vj) + 1e-30
            pos = c[..., kk] / (n_tr * norm_k) / s
            neg = c[..., nfft - kk] / (n_tr * norm_k) / s
            return pos.mean(-1) - neg.mean(-1), pos, neg, c[..., 0] / (n_tr * L) / s
        Fr, varr = (None, None)
        if P_ref is not None:
            Fr, varr, _, _ = _prep(P_ref, a, b)
            Wb = np.stack([np.bincount(rng.integers(0, N, N), minlength=N) for _ in range(n_boot)]).astype(np.float64)
        zc = NormalDist().inv_cdf(1.0 - alpha / (2.0 * max(1, len(pairs))))
        perms = np.stack([rng.permutation(N) for _ in range(n_null)]) if n_null > 0 else None
        res, edges = {}, []
        for (i, j) in pairs:
            prod = np.conj(F[:, i]) * F[:, j]
            D, pos, neg, r0 = _D(prod.sum(0), var[i], var[j], N)
            rr = np.concatenate([neg[::-1], [r0], pos])
            lags = np.concatenate([-kk[::-1], [0], kk]) * dt_ms
            pk = int(np.argmax(np.abs(rr)))
            e = {"D": float(D), "peak_lag_ms": float(lags[pk]), "r_peak": float(rr[pk]), "r0": float(r0)}
            if return_xcorr:
                e["xcorr"] = [float(x) for x in rr]
                e["lags_ms"] = [float(x) for x in lags]
            if boot_W is not None:
                e["boot"] = [float(x) for x in _D(np.asarray(boot_W, np.float64) @ prod, var[i], var[j], N)[0]]
            if perms is not None:
                nul = np.empty(n_null)
                nrr = []
                for c0_ in range(0, n_null, 50):
                    pp = perms[c0_:c0_ + 50]
                    Cs = np.einsum("nf,pnf->pf", np.conj(F[:, i]), F[pp, j])
                    Dn_, posn_, negn_, r0n_ = _D(Cs, var[i], var[j], N)
                    nul[c0_:c0_ + 50] = Dn_
                    if return_xcorr:
                        nrr.append(np.concatenate([negn_[:, ::-1], r0n_[:, None], posn_], axis=1))
                if return_xcorr:   # trial-shuffle band of r(k): 2.5 / 97.5 % over the n_null permutations
                    nrr = np.concatenate(nrr, axis=0)
                    e["xcorr_null_lo"] = [float(x) for x in np.percentile(nrr, 2.5, axis=0)]
                    e["xcorr_null_hi"] = [float(x) for x in np.percentile(nrr, 97.5, axis=0)]
                mu, sd = float(nul.mean()), float(nul.std())
                zz = (D - mu) / sd if sd > 0 else np.nan
                e.update({"z": float(zz), "sig": bool(np.isfinite(zz) and abs(zz) > zc)})
                if e["sig"]:
                    lead, fol = (names[i], names[j]) if D > 0 else (names[j], names[i])
                    edges.append({"from": lead, "to": fol, "z": abs(float(zz)), "peak_lag_ms": abs(e["peak_lag_ms"]),
                                  "r_peak": abs(e["r_peak"])})
            if Fr is not None:
                prodR = np.conj(Fr[:, i]) * Fr[:, j]
                DR = _D(prodR.sum(0), varr[i], varr[j], N)[0]
                bd = _D(Wb @ prod, var[i], var[j], N)[0] - _D(Wb @ prodR, varr[i], varr[j], N)[0]
                lo_, hi_ = np.percentile(bd, [2.5, 97.5])
                e.update({"D_ref": float(DR), "diff": float(D - DR), "diff_ci": [float(lo_), float(hi_)],
                          "diff_sig": bool(lo_ > 0 or hi_ < 0)})
            res["%s|%s" % (names[i], names[j])] = e
        out["windows_sub"][wn] = [int(a), int(b)]
        out["windows"][wn] = res
        out["edges"][wn] = sorted(edges, key=lambda d: -d["z"])
        out.setdefault("z_crit", {})[wn] = float(zc)
    return out


def lead_signfree(P, names, windows, fs, pair=("MD", "E"), groups=None, max_lag_ms=60.0, n_boot=200, rng_seed=0):
    """SIGN-FREE lead of pair[0] over pair[1] (fig2_1 request 2026-10-04: celltype_directed_lag's D is SIGNED, so an
    inhibitory lead scores like 'the other leads', and mixed-sign units bias D the same way). Same preprocessing as
    celltype_directed_lag (condition-removed pooled signals, trial-summed cross-covariance via FFT, r(k) for |k| <=
    max_lag_ms), but the direction is read from |r(k)|, not from r(k):
      peak_ms      lag of max |r(k)| over -K..K (> 0 = pair[0] leads, whatever the sign of r there); 0 = zero-lag peak
      centroid_ms  sum_k k |r(k)| / sum_k |r(k)| over -K..K: where the correlation MASS sits; > 0 = pair[0] leads
      D            the signed index, for reference
      Dabs         mean|r(+k)| - mean|r(-k)|: the sign-free analogue of D (the |r| noise floor is equal on both sides and
                   cancels, which the centroid's division by sum|r| does not); > 0 = pair[0] leads, whatever the sign of r
    Each with a trial bootstrap (n_boot resamples of the trials, one resample set for every window). P [T, N, n_pop]
    time x trials x populations (substeps); windows {name: (a, b)} in substeps. Returns {window: {...}, 'lags_ms'}."""
    rng = np.random.default_rng(rng_seed)
    names = [str(x) for x in names]
    ia, ib = names.index(pair[0]), names.index(pair[1])
    N = P.shape[1]
    K = max(1, int(round(max_lag_ms * fs / 1000.0)))
    dt_ms = 1000.0 / fs
    Wb = np.stack([np.bincount(rng.integers(0, N, N), minlength=N) for _ in range(n_boot)]).astype(np.float64)
    g = np.zeros(N, int) if groups is None else np.asarray(groups).ravel()
    out = {}
    for wn, (a, b) in windows.items():
        X = np.asarray(P[a:b][:, :, [ia, ib]], dtype=np.float64).copy()
        for u in np.unique(g):
            m = g == u
            X[:, m] -= X[:, m].mean(axis=1, keepdims=True)
        L = X.shape[0]
        nfft = 1 << int(np.ceil(np.log2(2 * L)))
        F = np.transpose(np.fft.rfft(X, n=nfft, axis=0), (1, 2, 0))                        # [N, 2, nf]
        var = (X ** 2).sum(axis=0).mean(axis=0) / L
        prod = np.conj(F[:, 0]) * F[:, 1]                                                   # [N, nf]
        kk = np.arange(1, min(K, L - 2) + 1)
        norm_k = (L - kk).astype(float)
        s = np.sqrt(var[0] * var[1]) + 1e-30
        lags = np.concatenate([-kk[::-1], [0], kk]) * dt_ms

        def curve(w):
            c = np.fft.irfft(w @ prod, n=nfft, axis=-1)
            pos = c[..., kk] / (N * norm_k) / s
            neg = c[..., nfft - kk] / (N * norm_k) / s
            r0 = c[..., 0:1] / (N * L) / s
            return (np.concatenate([neg[..., ::-1], r0, pos], axis=-1), pos.mean(-1) - neg.mean(-1),
                    np.abs(pos).mean(-1) - np.abs(neg).mean(-1))

        def stats(r):
            ar = np.abs(r)
            return lags[np.argmax(ar, axis=-1)], (ar * lags).sum(-1) / np.maximum(ar.sum(-1), 1e-30)
        r, D, Da = curve(np.ones(N))
        pk, ct = stats(r)
        rb, Db, Dab = curve(Wb)
        pkb, ctb = stats(rb)
        out[wn] = {"peak_ms": float(pk), "centroid_ms": float(ct), "D": float(D), "Dabs": float(Da), "boot_Dabs": [float(x) for x in Dab],
                   "xcorr": [float(x) for x in r],
                   "boot_peak_ms": [float(x) for x in pkb], "boot_centroid_ms": [float(x) for x in ctb],
                   "boot_D": [float(x) for x in Db]}
    out["lags_ms"] = [float(x) for x in lags]
    return out


def md_pfc_ccg_excess(md, pfc, lags, block=5, mode="pair"):
    """M3 (validation chat 2026-10-04): MD -> PFC short-latency spike CCG with a BLOCK-JITTER correction, on a binned grid.
    md [T, N, A] and pfc [T, N, B] spike counts (time bins x trials x units or population sums; the same 2 ms grid on mouse and model).
    For each lag tau (bins; > 0 = the PFC spike follows the MD spike):
      C(a, b) = sum over trials and t of md[t, n, a] * pfc[t + tau, n, b]
      E(a, b) = the expectation of C when each PFC spike is jittered uniformly inside its block of `block` bins (the +-5 ms jitter analogue
                at 2 ms: block = 5 -> 10 ms): E = sum md[t] * blocksum(pfc)[(t + tau) // block] / block. Analytic, so no surrogate loop.
    Sums over the lags given, so lags=(1, 2, 3) is the 2-6 ms window. mode 'pair' returns C, E of shape [A, B]; mode 'trial' returns
    per-trial [N, B] sums over the MD units (for a trial bootstrap of a pooled population). Excess ratio = sum(C) / sum(E) - 1."""
    T, N = md.shape[0], md.shape[1]
    Tm = (T // block) * block
    md = np.asarray(md, dtype=np.float64)
    pfc = np.asarray(pfc, dtype=np.float64)
    bsum = pfc[:Tm].reshape(Tm // block, block, N, -1).sum(axis=1)                          # [nblock, N, B]
    spec = "tna,tnb->ab" if mode == "pair" else "tna,tnb->nb"
    C = E = 0.0
    for tau in lags:
        t0, t1 = max(0, -tau), Tm - max(0, tau)
        m = md[t0:t1]
        C = C + np.einsum(spec, m, pfc[t0 + tau:t1 + tau])
        E = E + np.einsum(spec, m, bsum[(np.arange(t0, t1) + tau) // block]) / block
    return C, E


def directed_lag_strip(P, names, fs, groups=None, win_sub=100, step_sub=50, t0=0, t1=None, max_lag_ms=60.0, n_null=100,
                       rng_seed=0):
    """Pair x time strip for the directed map (user choice 2026-09-30): celltype_directed_lag in sliding windows over
    the trial; returns z [n_pairs, n_windows] (signed: > 0 = first of pair leads), window centres (substeps), pairs."""
    t1 = P.shape[0] if t1 is None else t1
    starts = list(range(t0, t1 - win_sub + 1, step_sub))
    wins = {str(s): (s, s + win_sub) for s in starts}
    r = celltype_directed_lag(P, names, wins, fs, groups=groups, max_lag_ms=max_lag_ms, n_null=n_null, rng_seed=rng_seed)
    pairs = list(r["windows"][str(starts[0])].keys())
    Z = np.array([[r["windows"][str(s)][p]["z"] for s in starts] for p in pairs])
    return {"pairs": pairs, "centers_sub": [s + win_sub / 2.0 for s in starts], "z": Z.tolist(),
            "z_crit": r["z_crit"][str(starts[0])], "win_sub": win_sub, "step_sub": step_sub}


def fig2_route_interaction_timecourse(pfc, labels, ctx, readout_W, late=(62, 72), n_boot=200, rng_seed=0,
                                      arms=("intact", "gain_rest", "drive_off", "gain_rest_drive_off")):
    """Panel E over time (user choice 2026-09-30): per frame, the circuit readout under the four route conditions and
    the interaction I(t) = both - drive_off - gain_rest + intact, with a paired trial-bootstrap 95 % band.
    Readouts as fig2_route_interaction: modality_ev = readout evidence for the cued modality (logits = readout_W @ pfc);
    ctx_proj = projection on the intact late-delay context axis (fitted on half the intact trials, scored on the
    other half, signed toward each trial's context)."""
    rng = np.random.default_rng(rng_seed)
    y = np.asarray(ctx).astype(int).ravel()
    B = y.size
    half = np.zeros(B, bool)
    for c in (0, 1):
        ii = rng.permutation(np.nonzero(y == c)[0])
        half[ii[: ii.size // 2]] = True
    te = np.nonzero(~half)[0]
    Wr = np.asarray(readout_W, dtype=np.float64)
    Xi = np.asarray(pfc["intact"][late[0]:late[1]], dtype=np.float64).mean(axis=0)
    ax = Xi[half & (y == 1)].mean(0) - Xi[half & (y == 0)].mean(0)
    ax /= (np.linalg.norm(ax) + 1e-30)
    cued = np.where(y[:, None] == 0, np.array([[1, 1, 0, 0]]), np.array([[0, 0, 1, 1]])).astype(bool)
    R = {}
    for a in arms:
        X = np.asarray(pfc[a], dtype=np.float64)
        lg = np.einsum("tbn,kn->tbk", X, Wr)
        mev = np.where(cued[None], lg, 0).sum(-1) / 2.0 - np.where(~cued[None], lg, 0).sum(-1) / 2.0
        cp = X @ ax
        cp = np.where(y[None] == 1, cp, -cp)
        R[a] = {"modality_ev": mev, "ctx_proj": cp[:, te]}
    out = {"late": list(late), "readouts": {}}
    for k in ("modality_ev", "ctx_proj"):
        M = {a: R[a][k] for a in arms}
        n = M["intact"].shape[1]
        W = np.stack([np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(n_boot)]).astype(np.float64)
        W /= W.sum(1, keepdims=True)
        I = M["gain_rest_drive_off"] - M["drive_off"] - M["gain_rest"] + M["intact"]
        Ib = I @ W.T
        out["readouts"][k] = {"mean": {a: M[a].mean(1).tolist() for a in arms},
                              "sem": {a: (M[a].std(1) / np.sqrt(n)).tolist() for a in arms},
                              "interaction": I.mean(1).tolist(),
                              "interaction_ci": [np.percentile(Ib, 2.5, axis=1).tolist(),
                                                 np.percentile(Ib, 97.5, axis=1).tolist()]}
    return out


FIG2_CR_WINDOWS = ("sample", "late_delay", "choice")      # condition-rate windows (mats cr_<arm>: 4 labels x these)


def _fig2_windows(z):
    """Fig 2 frame windows from a swl_psycho capture's epochs_json (shared by fig2_stage1 and fig2_route_split).
    Returns (WIN, c0, c1, s0, r1): sample = cue, early_delay = first 10 delay frames, late_delay = last 10, choice."""
    import json as _json
    ep = _json.loads(str(z["epochs_json"]))
    c0, c1 = ep.get("cue_stimulus", [2, 42])
    s0 = ep.get("stimulus", [72, 77])[0]
    r1 = ep.get("response", [77, 82])[1]
    WIN = {"sample": (c0, c1), "early_delay": (c1, min(c1 + 10, s0)), "late_delay": (max(s0 - 10, c1), s0),
           "choice": (s0, r1)}
    return WIN, c0, c1, s0, r1


def _fig2_cond_rates(c, labels, WIN, n_rnn, frame_s):
    """Per-cell condition rates (Hz) of one arm's frame counts c [F, N, n_total]: rows = 4 labels x FIG2_CR_WINDOWS,
    columns = the n_rnn PFC cells (float32). Panel E's scatter input (mats cr_<arm>)."""
    rows_ = []
    for l_ in range(4):
        tr_ = np.nonzero(np.asarray(labels) == l_)[0]
        for w_ in FIG2_CR_WINDOWS:
            f0_, f1_ = WIN[w_]
            rows_.append(c[f0_:f1_][:, tr_][:, :, :n_rnn].astype(np.float32).mean(axis=(0, 1)) / frame_s)
    return np.stack(rows_).astype(np.float32)


def _json_clean(o):
    """JSON-safe copy: numpy scalars and arrays to Python, non-finite floats to None."""
    if isinstance(o, dict):
        return {str(k): _json_clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_json_clean(v) for v in o]
    if isinstance(o, np.ndarray):
        return _json_clean(o.tolist())
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o


def fig2_route_split(route_npz, base_npz, out_json=None, out_npz=None, n_boot=300, rng_seed=0):
    """FIG 2 PANELS E-G PER MD ROUTE (2026-10-04, user decision: 'split in E, F, G').
    route_npz = a swl_psycho FIG2ROUTE capture (validation lane, swl_psycho md5 83e7e79f): arms intact, drive_off_pv
    (MD1->PV synapses zeroed), drive_off_vip (MD2->VIP zeroed), gain_rest_drive_off_pv, gain_rest_drive_off_vip.
    base_npz = the same seed's FIG2 capture, which supplies gain_rest. The two captures must share their trials and
    noise: intact spike counts, labels and ctx are required bit-identical (ValueError otherwise), so every arm is paired.
    Same estimators, windows and rng_seed as fig2_stage1, so each output drops into the stage-1 key the renderer reads:
      route_rates          fig2_route_rate_effects, arms intact gain_rest drive_off_pv drive_off_vip (+ both-off arms)
      ee_coupling          ee_pair_coupling over intact gain_rest drive_off_pv drive_off_vip, every arm rate-matched,
                           one kept-cell set for all three contrasts; per-pair matched r saved to the mats (F distributions)
      interaction[r]       fig2_route_interaction with drive_off := drive_off_<r> (r = pv, vip); same held-out split
      drive_effect_trials  {r: {readout: {on, off}}, ctx}: on = R(drive_off_r) - R(intact), off = R(gain_rest_drive_off_r)
                           - R(gain_rest), held-out trials (panel G)
    mats: cr_<arm> (4 labels x FIG2_CR_WINDOWS, per PFC cell), idx_<pop>, ee pair arrays ee_<win>_<key> (float16)."""
    import json as _json
    import time as _time
    from pathlib import Path as _P
    t0 = _time.time()
    zr = np.load(route_npz, allow_pickle=True)
    zb = np.load(base_npz, allow_pickle=True)
    for k in ("labels", "ctx"):
        if not np.array_equal(zr[k], zb[k]):
            raise ValueError("fig2_route_split: %s differs between %s and %s" % (k, route_npz, base_npz))
    ci = zr["spike_counts_intact"]
    if ci.shape != zb["spike_counts_intact"].shape or not np.array_equal(ci, zb["spike_counts_intact"]):
        raise ValueError("fig2_route_split: intact spike counts differ, the captures are not paired")
    if int(zr["seed"]) != int(zb["seed"]):
        raise ValueError("fig2_route_split: seed %s vs %s" % (zr["seed"], zb["seed"]))
    routes = ("pv", "vip")
    rarms = ["intact", "drive_off_pv", "drive_off_vip", "gain_rest_drive_off_pv", "gain_rest_drive_off_vip"]
    missing = [a for a in rarms if a not in [str(x) for x in zr["arms"]]] + \
              (["gain_rest (base)"] if "gain_rest" not in [str(x) for x in zb["arms"]] else [])
    if missing:
        raise ValueError("fig2_route_split: missing arms %s" % missing)
    WIN, c0, c1, s0, r1 = _fig2_windows(zr)
    if _fig2_windows(zb)[0] != WIN:
        raise ValueError("fig2_route_split: epoch windows differ between captures")
    labels, ctx = zr["labels"].astype(int), zr["ctx"].astype(int)
    n_rnn = int(zr["n_rnn"])
    frame_s = float(zr["dt_ms"]) / 1000.0
    pops = {p: zr["idx_" + p].astype(int) for p in ("E", "PV", "SOM", "VIP") if "idx_" + p in zr.files}
    cnt = {a: zr["spike_counts_" + a] for a in rarms}
    cnt["gain_rest"] = zb["spike_counts_gain_rest"]
    print("[FIG2-ROUTE] route %s | base %s | seed %d | trials %d | arms %s + gain_rest(base) | windows %s | pops %s"
          % (route_npz, base_npz, int(zr["seed"]), labels.size, rarms, WIN, {k: len(v) for k, v in pops.items()}),
          flush=True)
    out = {"route_npz": str(route_npz), "base_npz": str(base_npz), "seed": int(zr["seed"]), "ckpt": str(zr["ckpt"]),
           "windows": WIN, "n_trials": int(labels.size), "paired_check": "intact counts, labels, ctx bit-identical",
           "accuracy": {a: float((zr["pred_" + a].astype(int) == labels).mean()) for a in rarms}}
    out["accuracy"]["gain_rest"] = float((zb["pred_gain_rest"].astype(int) == labels).mean())
    mats = {}
    out["route_rates"] = fig2_route_rate_effects(cnt, labels, ctx, pops, WIN, frame_s=frame_s,
                                                 arms=["intact", "gain_rest"] + rarms[1:])
    for a in ("intact", "gain_rest", "drive_off_pv", "drive_off_vip"):
        mats["cr_" + a] = _fig2_cond_rates(cnt[a], labels, WIN, n_rnn, frame_s)
    for p_, ix_ in pops.items():
        mats["idx_" + p_] = np.asarray(ix_, np.int32)
    out["cond_rates_conditions"] = [[l_, w_] for l_ in range(4) for w_ in FIG2_CR_WINDOWS]
    print("[FIG2-ROUTE] rates + cond rates %.0fs" % (_time.time() - t0), flush=True)
    ee = ee_pair_coupling({a: cnt[a] for a in ("intact", "gain_rest", "drive_off_pv", "drive_off_vip")}, ctx, labels,
                          pops["E"], {"cue": WIN["sample"], "early_delay": WIN["early_delay"],
                                      "late_delay": WIN["late_delay"], "choice": WIN["choice"]},
                          frame_s, ratematch=("gain_rest", "drive_off_pv", "drive_off_vip"), rng_seed=rng_seed,
                          return_pairs=True)
    for w, res in ee["windows"].items():
        for k, v in (res.pop("pairs", None) or {}).items():
            mats["ee_%s_%s" % (w, k.replace("@", "_at_"))] = np.asarray(v, np.float16)
    out["ee_coupling"] = ee
    print("[FIG2-ROUTE] ee coupling %.0fs | %s" % (_time.time() - t0, {
        w: {a: round(d["vs_matched"], 4) for a, d in r_["diff"].items()} for w, r_ in ee["windows"].items()}), flush=True)
    RW = zr["readout_W"]
    out["interaction"], out["drive_effect_trials"] = {}, {}
    for r in routes:
        pfc = {"intact": zr["pfc_state_intact"], "gain_rest": zb["pfc_state_gain_rest"],
               "drive_off": zr["pfc_state_drive_off_" + r], "gain_rest_drive_off": zr["pfc_state_gain_rest_drive_off_" + r]}
        cc = {"intact": cnt["intact"], "gain_rest": cnt["gain_rest"], "drive_off": cnt["drive_off_" + r],
              "gain_rest_drive_off": cnt["gain_rest_drive_off_" + r]}
        it = fig2_route_interaction(pfc, labels, ctx, RW, cnt=cc, e_idx=pops.get("E"), late=WIN["late_delay"],
                                    choice=WIN["choice"], frame_s=frame_s, n_boot=n_boot, rng_seed=rng_seed,
                                    return_trials=True)
        T_, te = it.pop("trials"), np.asarray(it["trials_test_idx"], int)
        out["drive_effect_trials"][r] = {k: {"on": (np.asarray(T_[k]["drive_off"])[te] - np.asarray(T_[k]["intact"])[te]).tolist(),
                                             "off": (np.asarray(T_[k]["gain_rest_drive_off"])[te]
                                                     - np.asarray(T_[k]["gain_rest"])[te]).tolist()}
                                         for k in ("ctx_hold", "modality_ev") if k in T_}
        out["interaction"][r] = it
        del pfc
    out["drive_effect_trials"]["ctx"] = ctx[te].astype(int).tolist()
    print("[FIG2-ROUTE] interaction %.0fs | drive effect (gain on) %s" % (_time.time() - t0, {
        r: {k: round(v["drive_effect_gain_intact"], 3) for k, v in out["interaction"][r]["readouts"].items()}
        for r in routes}), flush=True)
    out["runtime_s"] = round(_time.time() - t0, 1)
    base = _P(route_npz)
    oj = _P(out_json) if out_json else base.with_name(base.stem + "_split.json")
    on = _P(out_npz) if out_npz else base.with_name(base.stem + "_split_mats.npz")
    oj.write_text(_json.dumps(_json_clean(out)))
    np.savez(on, **mats)
    print("[FIG2-ROUTE] wrote %s + %s in %.0fs" % (oj, on, _time.time() - t0), flush=True)
    return out


def fig2_stage1(npz_path, out_json=None, out_npz=None, vc_perm=100, np_split=20, np_rand=50, lock_trials=200,
                n_boot=300, rng_seed=0, arms_np=None, field_tau_ms=100.0, decode_stride=2):
    """FIGURE 2 STAGE 1 (2026-09-29): every panel's numbers from ONE swl_psycho --save_npz capture (one seed).

    Panels (spec section 13): A route rate effects; B gain-versus-offset per cell; C virtual circuits over time
    (intact / md2 / mdinh) + the late-delay circuit difference matrix; D + F readout potent / null / common context
    energies over time per arm; E 2x2 route interaction on circuit readouts; G MD-to-field locking over the trial per
    arm on the MD-free field (E even-half spike sum) with the disjoint E odd-half train as the within-cortex reference;
    S what each route reads from MD spikes (STP replay checked exactly against the model's end state).
    Writes a JSON (numbers, per-cell distributions) and an NPZ (matrices) next to the capture unless paths are given.
    """
    import json as _json
    import time as _time
    import numpy as _np
    from pathlib import Path as _P
    t0 = _time.time()
    z = _np.load(npz_path, allow_pickle=True)
    arms = [str(a) for a in z["arms"]]
    n_e, n_rnn, n_md, n_md1 = (int(z[k]) for k in ("n_e", "n_rnn", "n_md", "n_md1"))
    sub = int(z["substeps"])
    fs = float(z["fs_substep_hz"]) if "fs_substep_hz" in z.files else 1000.0 / (float(z["dt_ms"]) / sub)
    WIN, c0, c1, s0, r1 = _fig2_windows(z)
    labels = z["labels"].astype(int)
    ctx = z["ctx"].astype(int)
    pops = {p: z["idx_" + p].astype(int) for p in ("E", "PV", "SOM", "VIP") if "idx_" + p in z.files}
    B = labels.size
    print("[FIG2-S1] %s arms=%s trials=%d n_e=%d n_rnn=%d n_md=%d windows=%s pops=%s"
          % (npz_path, arms, B, n_e, n_rnn, n_md, WIN, {k: len(v) for k, v in pops.items()}), flush=True)
    out = {"npz": str(npz_path), "ckpt": str(z["ckpt"]), "seed": int(z["seed"]), "arms": arms, "n_trials": B,
           "windows": WIN, "cell": str(z["cell"]), "inhibition": _json.loads(str(z["inhibition_json"])),
           "accuracy": {a: float((z["pred_" + a].astype(int) == labels).mean()) for a in arms}}
    mats = {}
    cnt = {a: z["spike_counts_" + a] for a in arms}
    # A + B
    out["route_rates"] = fig2_route_rate_effects(cnt, labels, ctx, pops, WIN, frame_s=float(z["dt_ms"]) / 1000.0)
    print("[FIG2-S1] A/B done %.0fs" % (_time.time() - t0), flush=True)
    # C
    W = z["W_ee"].astype(_np.float64)
    T = z["g_E_intact"].shape[0]
    vc_wins = [(f, min(f + 5, T)) for f in range(0, T - 4, 5)]
    out["virtual_circuits"] = {}
    for a in [x for x in ("intact", "md2", "mdinh", "md1") if x in arms]:
        G = z["g_E_" + a].astype(_np.float64)
        rows = []
        for (f0, f1) in vc_wins:
            r = virtual_circuit_divergence(W, G, ctx, frames=range(f0, f1), n_perm=vc_perm, rng_seed=rng_seed)
            rows.append({k: r[k] for k in ("d_ctx", "d_null_mean", "d_null_p95", "p_perm", "d_within", "md_share",
                                           "edge_jaccard", "edge_jaccard_null_mean", "d_shape", "d_shape_null_mean",
                                           "d_shape_null_p95", "p_perm_shape", "level_ratio", "d_shape_within",
                                           "cos_F", "d_shape_cellshuf_mean", "d_shape_cellshuf_p95", "cellshuf_percentile", "p_cellshuf")})
        rl = virtual_circuit_divergence(W, G, ctx, frames=range(*WIN["late_delay"]), n_perm=max(vc_perm, 200),
                                        rng_seed=rng_seed, return_M=True)
        out["virtual_circuits"][a] = {"windows": vc_wins, "timecourse": rows,
                                      "late_delay": {k: rl[k] for k in rl if k not in ("C0", "C1")}}
        if a == "intact":
            # per-context spectra of the two effective circuits by the EXISTING estimator (m6_spectral.nonnormality,
            # itself a re-statement of diagnostics.py compute_nonnormality_metrics); tau_intrinsic is NOT used (spec
            # section 12 Panel D do-not-use)
            try:
                import sys as _sys2
                _sp = str(_P(__file__).resolve().parent / "_spectral")
                if _sp not in _sys2.path:
                    _sys2.path.insert(0, _sp)
                from m6_spectral import nonnormality as _nn
                spec_ = {}
                for c_ in ("C0", "C1"):
                    mm_ = _nn(rl[c_], want_kreiss=False)
                    mm_.pop("_eigs", None)
                    spec_[c_] = {k: float(mm_[k]) for k in ("rho", "spectral_abscissa", "numerical_abscissa",
                                                             "henrici_departure") if k in mm_}
                out["virtual_circuits"][a]["late_delay_spectra"] = spec_
            except ImportError as e_:
                out["virtual_circuits"][a]["late_delay_spectra"] = {"error": "m6_spectral not importable: %s" % e_}
            # SHAPE difference (each context circuit at unit norm), so the matrix shows which synapses each context
            # weights more RELATIVE to its own total, not the level change (see virtual_circuit_divergence docstring)
            D = (rl["C0"] / (_np.linalg.norm(rl["C0"]) + 1e-30) - rl["C1"] / (_np.linalg.norm(rl["C1"]) + 1e-30)).astype(_np.float32)
            pref = _np.asarray(G[WIN["late_delay"][0]:WIN["late_delay"][1]].mean(0)[ctx == 0].mean(0)
                               - G[WIN["late_delay"][0]:WIN["late_delay"][1]].mean(0)[ctx == 1].mean(0))
            order = _np.argsort(pref)
            mats["vc_diff_sorted"] = D[_np.ix_(order, order)]
            mats["vc_gain_pref_sorted"] = pref[order].astype(_np.float32)
    print("[FIG2-S1] C done %.0fs" % (_time.time() - t0), flush=True)
    # D + F
    RW = z["readout_W"].astype(_np.float64)
    out["null_potent"] = {}
    for a in (arms_np or arms):
        r = readout_null_potent_timecourse(RW, z["pfc_state_" + a].astype(_np.float64), ctx, n_split=np_split,
                                           n_rand=np_rand, rng_seed=rng_seed)
        out["null_potent"][a] = {k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in r.items()}
    # D: per-frame 5-fold CV context decode per arm on the readout's own input state (the CTXD read, reuse audit
    # 2026-09-29). Noise-normalised, unlike energy_total, so an arm that only rescales rates cannot move it.
    out["ctx_decode"] = {}
    fr_dec = list(range(0, int(z["pfc_state_intact"].shape[0]), int(decode_stride)))
    for a in [x for x in ("intact", "gain_rest", "drive_off", "gain_rest_drive_off", "md1", "md2", "mdinh") if x in arms]:
        P_ = z["pfc_state_" + a]
        out["ctx_decode"][a] = {"frames": fr_dec,
                                "acc": [cv_logreg_acc(P_[f].astype(_np.float64), ctx) for f in fr_dec]}
    print("[FIG2-S1] D/F done %.0fs" % (_time.time() - t0), flush=True)
    # E
    if all(a in arms for a in ("intact", "gain_rest", "drive_off", "gain_rest_drive_off")):
        out["interaction"] = fig2_route_interaction({a: z["pfc_state_" + a] for a in arms}, labels, ctx, RW,
                                                    cnt=cnt, e_idx=pops.get("E"), late=WIN["late_delay"],
                                                    choice=WIN["choice"], n_boot=n_boot, rng_seed=rng_seed, return_trials=True)
        # 2026-10-02: per-trial drive effect for panel G (was a one-off file): on = drive_off - intact (gain live),
        # off = both - gain_rest (gain held at rest); held-out test trials only.
        _T = out["interaction"]["trials"]; _te = _np.asarray(out["interaction"]["trials_test_idx"], int)
        out["drive_effect_trials"] = {k: {"on": (_np.asarray(_T[k]["drive_off"])[_te] - _np.asarray(_T[k]["intact"])[_te]).tolist(),
                                          "off": (_np.asarray(_T[k]["gain_rest_drive_off"])[_te] - _np.asarray(_T[k]["gain_rest"])[_te]).tolist()}
                                      for k in ("ctx_hold", "modality_ev") if k in _T}
        out["drive_effect_trials"]["ctx"] = ctx[_te].astype(int).tolist()     # 2026-10-02: panel G colours trials by context
    print("[FIG2-S1] E done %.0fs" % (_time.time() - t0), flush=True)
    # G
    out["locking"] = {}
    for a in arms:
        eh = z["e_half_sum_sub_" + a]
        zz = {"fs_substep_hz": _np.array([fs]), "spike_e_halfA": eh[:, :, :1], "spike_md": z["spike_md_sub_" + a],
              "spike_e_halfB": eh[:, :, 1:]}
        zz["field_A"] = intracortical_only_field(zz, pop="spike_e_halfA", tau_ms=field_tau_ms)
        res = {}
        for band in ("theta", "beta"):
            # window >= one cycle at the band's low edge: theta 4 Hz needs 250 ms (200 ms = 0.8 cycles, not a phase
            # measure, the estimator's own WARNING); beta 13 Hz is 2.6 cycles at 200 ms
            wms, sms = (400.0, 100.0) if band == "theta" else (200.0, 50.0)   # 400/100 = the 2026-09-16 theta precedent
            res[band] = {src: {k: (v.tolist() if hasattr(v, "tolist") else v)
                               for k, v in md_locking_sliding(zz, band=band, spike_key=src, lfp_key="field_A",
                                                              win_ms=wms, step_ms=sms, n_trials=lock_trials,
                                                              rng_seed=rng_seed).items()
                               if k not in ("excess_trials", "ppc_excess_trials")}
                         for src in ("spike_md", "spike_e_halfB")}
        # WHO LEADS: group delay of pooled MD spikes vs the UNFILTERED field from E half A, beside the disjoint E half-B
        # train vs the same field; a delay common to both (field construction) cancels in their difference.
        zz["field_A_unf"] = intracortical_only_field(zz, pop="spike_e_halfA", filtered=False)
        for k_, v_ in (("epoch_cue_stimulus_on", c0), ("epoch_cue_stimulus_off", c1), ("epoch_stimulus_on", s0),
                       ("epoch_response_off", r1)):
            zz[k_] = _np.array([v_])
        gd = {}
        for w in ("delay", "all"):
            for nm, sk in (("MD_vs_field", "spike_md"), ("EhalfB_vs_field", "spike_e_halfB")):
                gd.setdefault(w, {})[nm] = md_spike_field_group_delay_ms(zz, window=w, spike_key=sk,
                                                                         lfp_key="field_A_unf",
                                                                         n_trials=min(lock_trials * 2, B),
                                                                         rng_seed=rng_seed)
        out["locking"][a] = res
        out.setdefault("group_delay", {})[a] = gd
    print("[FIG2-S1] G done %.0fs" % (_time.time() - t0), flush=True)
    # P: directed cell-type interaction by band and epoch (2026-09-29 night, user request; renderer v3 replaces F and G
    # with it). Six populations MD1, MD2, E, PV, SOM, VIP; intact with its own null; gain_rest and drive_off each with
    # their own null (their graphs) and as a paired contrast against intact (which arrows each route makes).
    # Captures before swl_psycho md5 bf3e7cce lack pop_sub_<arm>: the block is skipped and says so.
    if all(("pop_sub_" + a) in z.files for a in arms):
        pn = [str(x) for x in z["pop_sub_names"]]

        def _pops6(a):
            md = z["spike_md_sub_" + a]
            return _np.concatenate([md[:, :, :n_md1].sum(-1, dtype=_np.float32)[..., None],
                                    md[:, :, n_md1:].sum(-1, dtype=_np.float32)[..., None],
                                    z["pop_sub_" + a].astype(_np.float32)], axis=-1)
        names6 = ["MD1", "MD2"] + pn
        DW = {"cue": (c0 * sub, c1 * sub), "delay": (c1 * sub, s0 * sub), "choice": (s0 * sub, r1 * sub)}
        grp = ctx * 4 + labels                                            # condition = context x target
        Pi = _pops6("intact")
        dr = {"names": names6, "windows_sub": DW, "arms": {}, "contrast_vs_intact": {}}
        dr["arms"]["intact"] = celltype_directed_psi(Pi, names6, DW, fs, groups=grp, rng_seed=rng_seed)
        for a in [x for x in ("gain_rest", "drive_off") if x in arms]:
            Pa = _pops6(a)
            dr["arms"][a] = celltype_directed_psi(Pa, names6, DW, fs, groups=grp, rng_seed=rng_seed)
            dr["contrast_vs_intact"][a] = celltype_directed_psi(Pi, names6, DW, fs, groups=grp, rng_seed=rng_seed,
                                                                n_null=0, P_ref=Pa, n_boot=n_boot)
            del Pa
        out["directed"] = dr
        print("[FIG2-S1] P done %.0fs | intact edges %s" % (_time.time() - t0, {w: len(v) for w, v in
                                                                                 dr["arms"]["intact"]["edges"].items()}),
              flush=True)
    else:
        out["directed"] = {"skipped": "capture has no pop_sub_<arm> (swl_psycho before md5 bf3e7cce)"}
        print("[FIG2-S1] P skipped: no pop_sub in capture", flush=True)
    # v3 blocks (2026-09-30, user decisions spec section 19): first-order strip, the headline switch rule, the per-cell
    # fallback headline, and the same-MD-rate local dynamics
    EPW = {"cue": (c0, c1), "delay": (c1, s0), "choice": (s0, r1)}
    out["first_order"] = {"windows": EPW, "rates": fig2_first_order_rates(cnt["intact"], pops, n_rnn, n_md1, n_md, EPW,
                                                                          float(z["dt_ms"]) / 1000.0)}
    vi = out.get("virtual_circuits", {}).get("intact", {}).get("late_delay", {})
    if vi:
        ds, dw, pp = vi.get("d_shape"), vi.get("d_shape_within"), vi.get("p_perm_shape")
        ok_ = all(v is not None and _np.isfinite(v) for v in (ds, dw, pp))
        out["headline_rule"] = {"window": "late_delay", "d_shape": ds, "d_shape_within": dw, "p_perm_shape": pp,
                                "ratio_to_within": (ds / dw) if ok_ and dw > 0 else None,
                                "pass": bool(ok_ and pp < 0.05 and ds >= 2.0 * dw),
                                "rule": "p_perm_shape < 0.05 AND d_shape >= 2 x d_shape_within; headline needs 2 of 3 seeds"}
    if "gain_rest" in arms:
        out["gain_pick"] = gain_pick_by_cell(z["g_E_intact"], cnt["gain_rest"], ctx, WIN["late_delay"], n_e,
                                             cnt_int=cnt["intact"], rng_seed=rng_seed)
    if all(("pop_sub_" + a) in z.files for a in ("intact", "gain_rest", "drive_off")):
        ie = [str(x) for x in z["pop_sub_names"]].index("E")
        dsub = (c1 * sub, s0 * sub)
        md2r = {a: cnt[a][c1:s0, :, n_rnn + n_md1:n_rnn + n_md].astype(_np.float32).sum(axis=(0, 2))
                   / ((n_md - n_md1) * (s0 - c1) * float(z["dt_ms"]) / 1000.0) for a in ("intact", "gain_rest", "drive_off")}
        out["same_rate"] = fig2_same_rate_dynamics({a: z["pop_sub_" + a][:, :, ie] for a in ("intact", "gain_rest", "drive_off")},
                                                   md2r, dsub, fs, ctx * 4 + labels, n_cells=len(pops["E"]),
                                                   rng_seed=rng_seed)
    print("[FIG2-S1] v3 blocks done %.0fs | headline_rule %s | gain_pick rho %s | same_rate tau %s" % (
        _time.time() - t0, out.get("headline_rule", {}).get("pass"), out.get("gain_pick", {}).get("rho"),
        {a: v.get("tau_fit_ms") for a, v in out.get("same_rate", {}).get("arms", {}).items()}), flush=True)
    # v3b (2026-09-30, user forms: level vs shape headline, time-lag directed map + strip, route readout over time,
    # raw per-cell data for the dense panels)
    frame_s = float(z["dt_ms"]) / 1000.0
    RWm = z["readout_W"]
    Gref = {a: z["g_E_" + a] for a in ("md2", "gain_half") if ("g_E_" + a) in z.files}
    ls, lsm = gain_level_shape(z["g_E_intact"], ctx, labels, RWm, WIN["late_delay"], n_e, G_ref=Gref, rng_seed=rng_seed)
    out["level_shape"] = ls
    mats.update(lsm)
    rl = out["level_shape"]["shape_rule"]
    print("[FIG2-S1] level/shape: d_ctx %.4f within %.4f null_p95 %.4f pass %s | sim within %.3f between %.3f | meaning rho %.3f"
          % (rl["d_ctx"], rl["d_within"], rl["d_null_p95"], rl["pass"], ls["sim_within"], ls["sim_between"],
             ls["meaning"]["rho_shape_vs_readout_pref"]), flush=True)
    rarms = [a for a in ("intact", "gain_rest", "drive_off", "gain_rest_drive_off") if a in arms]
    if len(rarms) == 4:
        out["interaction_t"] = fig2_route_interaction_timecourse({a: z["pfc_state_" + a] for a in rarms}, labels, ctx,
                                                                 RWm, late=WIN["late_delay"], rng_seed=rng_seed)
    for a in [x for x in ("gain_rest", "drive_off", "gain_half", "drive_half", "gain_rest_drive_off") if x in arms]:
        mats["rs_" + a] = ((cnt[a][:, :, :n_rnn].astype(_np.float32) - cnt["intact"][:, :, :n_rnn].astype(_np.float32))
                           .mean(axis=1) / frame_s).astype(_np.float16)
    for a in [x for x in ("intact", "gain_rest", "drive_off", "gain_half", "drive_half") if x in arms]:
        mats["cr_" + a] = _fig2_cond_rates(cnt[a], labels, WIN, n_rnn, frame_s)
    for p_, ix_ in pops.items():
        mats["idx_" + p_] = _np.asarray(ix_, _np.int32)
    out["cond_rates_conditions"] = [[l_, w_] for l_ in range(4) for w_ in FIG2_CR_WINDOWS]
    out["md_context"] = md_context_split(cnt["intact"], ctx, n_rnn, n_md1, n_md, {"cue": WIN["sample"], "delay": (c1, s0)}, frame_s)
    if all(a_ in cnt for a_ in ("intact", "gain_rest", "drive_off")):   # 2026-10-02 panel A: E-E coupling, rate-matched
        out["ee_coupling"] = ee_pair_coupling({a_: cnt[a_] for a_ in ("intact", "gain_rest", "drive_off")}, ctx, labels,
                                              pops["E"], {"cue": WIN["sample"], "early_delay": WIN["early_delay"],
                                                          "late_delay": WIN["late_delay"], "choice": WIN["choice"]},
                                              frame_s, rng_seed=rng_seed)
    g6 = dict(pops)
    g6["MD1"] = _np.arange(n_rnn, n_rnn + n_md1)
    g6["MD2"] = _np.arange(n_rnn + n_md1, n_rnn + n_md)
    out["psth"] = {g_: {str(c_): (cnt["intact"][:, ctx == c_][:, :, _np.asarray(ix_)].astype(_np.float32).mean(axis=(1, 2))
                                  / frame_s).tolist() for c_ in (0, 1)} for g_, ix_ in g6.items()}
    if all(("pop_sub_" + a) in z.files for a in ("intact", "gain_rest", "drive_off")):
        pn_ = [str(x) for x in z["pop_sub_names"]]

        def _p6(a):
            md = z["spike_md_sub_" + a]
            return _np.concatenate([md[:, :, :n_md1].sum(-1, dtype=_np.float32)[..., None],
                                    md[:, :, n_md1:].sum(-1, dtype=_np.float32)[..., None],
                                    z["pop_sub_" + a].astype(_np.float32)], axis=-1)
        nm6 = ["MD1", "MD2"] + pn_
        DW_ = {"cue": (c0 * sub, c1 * sub), "delay": (c1 * sub, s0 * sub), "choice": (s0 * sub, r1 * sub)}
        gp_ = ctx * 4 + labels
        P0 = _p6("intact")
        lag = {"arms": {"intact": celltype_directed_lag(P0, nm6, DW_, fs, groups=gp_, rng_seed=rng_seed, return_xcorr=True)},
               "contrast_vs_intact": {}, "strip": {"intact": directed_lag_strip(P0, nm6, fs, groups=gp_, t1=r1 * sub,
                                                                               rng_seed=rng_seed)}}
        for a in ("gain_rest", "drive_off"):
            Pa_ = _p6(a)
            lag["arms"][a] = celltype_directed_lag(Pa_, nm6, DW_, fs, groups=gp_, rng_seed=rng_seed, return_xcorr=True)
            lag["contrast_vs_intact"][a] = celltype_directed_lag(P0, nm6, DW_, fs, groups=gp_, n_null=0, P_ref=Pa_,
                                                                 rng_seed=rng_seed)
            if a == "gain_rest":
                lag["strip"][a] = directed_lag_strip(Pa_, nm6, fs, groups=gp_, t1=r1 * sub, rng_seed=rng_seed)
            del Pa_
        out.setdefault("directed", {})["lag"] = lag
        print("[FIG2-S1] lag map done %.0fs | intact lag edges %s" % (
            _time.time() - t0, {w: len(v) for w, v in lag["arms"]["intact"]["edges"].items()}), flush=True)
    # S
    stp = _json.loads(str(z["stp_json"]))
    if stp:
        out["spike_readout"] = {}
        for a in [x for x in ("intact", "drive_off") if x in arms]:
            sp = z["spike_md_sub_" + a]
            eff = md_stp_efficacy(sp, n_md1, stp)
            chk = {}
            for k in ("x_md_pv", "u_md_vip", "x_md_vip"):
                kk = "stp_end_%s_%s" % (k, a)
                if kk in z.files:
                    chk[k] = float(_np.abs(eff[k] - z[kk]).max())
            if not chk or max(chk.values()) > 1e-5:
                raise RuntimeError("STP replay does not match the model's end state for arm %s: %s" % (a, chk))
            r = md_route_spike_readout(sp, n_md1, z["g_E_" + a], eff["eff_pv"], eff["eff_vip"], substeps=sub, fs=fs,
                                       n_boot=n_boot, rng_seed=rng_seed)
            r["stp_replay_max_abs_diff"] = chk
            out["spike_readout"][a] = r
            del eff
    print("[FIG2-S1] S done %.0fs" % (_time.time() - t0), flush=True)
    out["runtime_s"] = round(_time.time() - t0, 1)
    base = _P(npz_path)
    oj = _P(out_json) if out_json else base.with_name(base.stem + "_stage1.json")
    on = _P(out_npz) if out_npz else base.with_name(base.stem + "_stage1_mats.npz")
    oj.write_text(_json.dumps(_json_clean(out)))
    if mats:
        _np.savez(on, **mats)
    print("[FIG2-S1] wrote %s (+ %s) in %.0fs" % (oj, on if mats else "no mats", _time.time() - t0), flush=True)
    return out


SIG_BANDS = (("theta", 4.0, 8.0), ("alpha", 8.0, 13.0), ("beta", 13.0, 30.0), ("gamma", 30.0, 80.0))
SIG_ARMS = ("intact", "md2", "md1", "mdinh", "gain_rest", "drive_off", "gain_rest_drive_off", "gain_half", "drive_half")


def _sig_wcorr(X, w):
    """Weighted Pearson correlation matrix of the columns of X [N, C] with trial weights w [N] (bootstrap counts)."""
    sw = w.sum()
    mu = (w @ X) / sw
    Xc = X - mu
    C = (Xc * w[:, None]).T @ Xc / sw
    d = np.sqrt(np.clip(np.diag(C), 1e-30, None))
    return C / d[:, None] / d[None, :]


def tort_mi(H_, C_):
    """Tort modulation index: H_ summed amplitude per phase bin, C_ sample count per phase bin. KL divergence from uniform over log(n bins). Bank estimator, moved to module level unchanged [2026-10-31]."""
    n = len(H_); m_ = H_ / np.maximum(C_, 1e-12); p_ = np.clip(m_ / max(m_.sum(), 1e-30), 1e-30, None)
    return float((np.log(n) + (p_ * np.log(p_)).sum()) / np.log(n))


def pac_tort_field(x, phase_band=(4.0, 8.0), amp_band=(13.0, 30.0), fs=500.0, nbins=18, trim=125):
    """Tort MI of one field, x [n, T] windows. Evoked mean removed, zero-phase band filters, Hilbert phase and envelope, edges trimmed by trim samples (one slow theta cycle), pooled over windows. Use windows of several seconds [2026-10-31]."""
    from scipy.signal import hilbert
    y = x - x.mean(0, keepdims=True); ph = np.angle(hilbert(_v2_band_filter(y, phase_band[0], phase_band[1], fs), axis=1))[:, trim:-trim].ravel(); am = np.abs(hilbert(_v2_band_filter(y, amp_band[0], amp_band[1], fs), axis=1))[:, trim:-trim].ravel()
    b = np.clip(((ph + np.pi) / (2 * np.pi) * nbins).astype(int), 0, nbins - 1)
    return tort_mi(np.bincount(b, am, nbins), np.bincount(b, minlength=nbins).astype(float))


def transfer_entropy_gaussian(src, dst, order=5):
    """Transfer entropy src -> dst in nats, Gaussian estimator, pooled over windows: half the log ratio of the residual variance of dst given its own past to that given its own and the source past.
    Equal to half Granger causality for Gaussian variables (Barnett, Barrett and Seth 2009). src, dst [n, T], evoked mean removed [2026-10-31]."""
    x = src - src.mean(0, keepdims=True); y = dst - dst.mean(0, keepdims=True); T = y.shape[1]; Y = y[:, order:].ravel()
    Py = np.stack([y[:, order - k:T - k].ravel() for k in range(1, order + 1)], 1); Px = np.stack([x[:, order - k:T - k].ravel() for k in range(1, order + 1)], 1); F = np.c_[Py, Px]
    r0 = Y - Py @ np.linalg.lstsq(Py, Y, rcond=None)[0]; r1 = Y - F @ np.linalg.lstsq(F, Y, rcond=None)[0]
    return float(.5 * np.log(r0.var() / r1.var()))


def te_pac_selftest():
    """Known answers. TE: y[t+1] = a y[t] + b x[t] + e, x white, gives .5 log(1 + b^2 var(x) / var(e)) in the driven direction and 0 in the other. PAC: planted theta-beta coupling against none; the bank's MI on the same counts."""
    rng = np.random.default_rng(0); n, T = 200, 400; b = .4; x = rng.normal(size=(n, T)); e = rng.normal(size=(n, T)); y = np.zeros((n, T))
    for t in range(T - 1): y[:, t + 1] = .5 * y[:, t] + b * x[:, t] + e[:, t]
    te, rev, want = transfer_entropy_gaussian(x, y), transfer_entropy_gaussian(y, x), float(.5 * np.log(1 + b ** 2))
    t_ = np.arange(T) / 500.0; ph0 = rng.uniform(0, 2 * np.pi, (n, 1)); th = 2 * np.pi * 6 * t_[None] + ph0; bt = np.sin(2 * np.pi * 20 * t_[None] + rng.uniform(0, 2 * np.pi, (n, 1))); z = rng.normal(0, .2, (n, T))
    mi1 = pac_tort_field(np.sin(th) + (1 + .8 * np.cos(th)) * bt + z); mi0 = pac_tort_field(np.sin(th) + bt + z)
    assert abs(te - want) < .02 and abs(rev) < .01 and mi1 > 20 * mi0, (te, want, rev, mi1, mi0)
    return {'te': te, 'te_expected': want, 'te_reverse': rev, 'mi_planted': mi1, 'mi_none': mi0}


def signature_operator_map(npz_path, out_json=None, arms=None, n_boot=200, n_boot_pairs=100, n_cells=250,
                           max_lag_ms=60.0, tau_field_ms=35.0, n_null=200, rng_seed=0, trials=None, thin_to_hz=None,
                           windows=None, keep_boot=False, n_shuffle=20):
    """REQUIRED ITEM 2 / FIG 2 (2026-10-02): every MD-PFC signature in every route arm of ONE Fig 2 capture
    (swl_psycho --save_npz), so each signature can be scored for WHICH OPERATOR IT REPORTS (signature_reports).
    A row = measure x band x window x pair/population x context. The arms share their trials, so every
    arm-minus-intact contrast is a PAIRED trial bootstrap, one set of resample counts for all arms.
    The shared estimators use the same definitions across sources:
      rate      population rate (Hz) of MD1 MD2 E PV SOM VIP, all trials and per context             first order
      power     PFC-field band power, log10, evoked removed (comparator; the read must not be power)  first order
      lock      MD spikes (MD1, MD2, MD = all) to PFC-field phase: PLV minus a within-condition trial-shuffle PLV
      phasecoh  MD-PFC phase coherence: |mean exp(i(phi_MD - phi_field))| minus the same with a shuffled field
      ampcoh    MD-PFC amplitude coherence (magnitude-squared, evoked removed, trial-averaged Hann segments)
      phasecoh_ff / ampcoh_ff   the same two, MD FIELD against PFC field (2026-10-06): the only coherence a two-contact
                device could record. The MD field is the pooled MD spike sum, low-passed at tau_field_ms exactly like
                the PFC field (different populations, so no shared spike and every MD-multi-unit row keeps its value).
                The spike-based lock / phasecoh / ampcoh rows are now device=False (validation only, rule 2026-10-05).
      lead      directed time-lag D, + = first name leads (celltype_directed_lag): MD1|E, MD2|E, MD|E
      pac       PFC-field theta phase to beta / gamma amplitude, Tort MI, evoked removed
      ncorr     condition-removed E-E pair noise correlation (n_cells most active E cells), all and per context
      relevant  coupling among pairs that both prefer context c (|d'| > 0.3, intact late delay), in c minus in the
                other context: MD amplifying task-relevant intracortical coupling (Wolff and Halassa)   second order
      reliab    trial-to-trial reliability: mean correlation between same-condition single-trial E vectors
    MD signal 'MD' is the pooled MD multi-unit (validation only); MD1 / MD2 rows are model-only.
    PFC field = MD-free proxy, the even-half E spike sum low-passed at tau_field_ms (intracortical_only_field).
    device=True marks rows whose inputs are field proxies only, never spikes. This is an input-access label,
    not proof of realistic field biophysics, online sensing or stimulation-blanking robustness. Every epoch row,
    including 'whole' (cue onset to response end), uses task boundaries and is offline VALIDATION ONLY.
    Each row: values{arm}, delta{arm} = arm - intact, se{arm} (paired bootstrap), z{arm}; lead rows also carry
    z_null (intact against a trial-permutation null). No verdict here: signature_reports() scores the z's.
    ESTIMATOR NOTE (selftest 2026-10-02): lock and phasecoh are PLV EXCESS over a within-condition trial shuffle (the
    halassa pipeline's 'PLV minus trial-shuffle'), not the PLV itself: when each trial carries an independent phase
    offset the shuffle term is ~1/sqrt(n_trials), so the excess sits that far below the raw PLV. Use them as contrasts
    between arms run on the same trials. Validated by signature_map_selftest (planted recovery, inference, cross-code)."""
    import json as _json
    import os as _os
    import time as _time
    from scipy.signal import butter, filtfilt, hilbert, lfilter, csd as _csd, welch as _welch
    t0 = _time.time()
    z = np.load(npz_path, allow_pickle=True)
    arms = [a for a in (arms or SIG_ARMS) if ("spike_md_sub_" + a) in z.files]
    if "intact" not in arms:
        raise ValueError("signature_operator_map: capture has no intact arm with substep MD spikes")
    arms = ["intact"] + [a for a in arms if a != "intact"]   # [2026-10-06 dbs] E cells and preference are taken from the FIRST arm
    n_rnn, n_md, n_md1 = (int(z[k]) for k in ("n_rnn", "n_md", "n_md1"))
    sub, fs = int(z["substeps"]), float(z["fs_substep_hz"])
    frame_s = float(z["dt_ms"]) / 1000.0
    ep = _json.loads(str(z["epochs_json"]))
    c0, c1 = ep.get("cue_stimulus", [2, 42])
    s0 = ep.get("stimulus", [72, 77])[0]
    r1 = ep.get("response", [77, 82])[1]
    WF = {"cue": (c0, c1), "early_delay": (c1, min(c1 + 10, s0)), "late_delay": (max(s0 - 10, c1), s0),
          "choice": (s0, r1), "whole": (c0, r1)}                                             # frames
    if windows is not None:
        # EQUAL-LENGTH windows for model-vs-mouse comparison (2026-10-02): the two tasks have different epoch lengths
        # (mouse cue 100 ms, model 800 ms), and window length changes estimator variance, so comparisons use matched
        # windows defined by task role (e.g. 200 ms from cue onset, the 200 ms before the stimulus, 200 ms after it).
        WF = {str(k): (int(v[0]), int(v[1])) for k, v in windows.items()}
        if "whole" not in WF or "late_delay" not in WF:
            raise ValueError("windows must include 'whole' and 'late_delay' (cell selection and preference use them)")
    WS = {w: (a * sub, b * sub) for w, (a, b) in WF.items()}                                 # substeps
    tr = np.arange(int(z["ctx"].size)) if trials is None else np.asarray(trials, int)
    ctx, labels = z["ctx"].astype(int)[tr], z["labels"].astype(int)[tr]
    N = tr.size
    grp = ctx * 4 + labels
    rng = np.random.default_rng(rng_seed)
    Wb = np.stack([np.bincount(rng.integers(0, N, N), minlength=N) for _ in range(n_boot)]).astype(np.float64)
    perm = np.arange(N)
    for g in np.unique(grp):
        ix = np.nonzero(grp == g)[0]
        if ix.size > 1:
            perm[ix] = np.roll(rng.permutation(ix), 1)
    # [FIX 2026-10-06 dbs, D.2026-10-06i-dbs] lock / phasecoh / phasecoh_ff subtracted ONE fixed within-condition shuffle,
    # whose shuffle-to-shuffle SD is not in the bootstrap SE (independent validator on G3_s21: SD/SE median 0.44, max 0.84,
    # so z was inflated up to ~1.3x). The shuffle magnitude is now averaged over n_shuffle within-condition derangements
    # (the first is the original perm). Extra perms come from their own stream so every other row stays bit-identical.
    rng_sh = np.random.default_rng(rng_seed + 4242)
    PERMS = [perm]
    for _k in range(1, max(1, int(n_shuffle))):
        pk = np.arange(N)
        for g in np.unique(grp):
            ix = np.nonzero(grp == g)[0]
            if ix.size > 1:
                pk[ix] = np.roll(rng_sh.permutation(ix), 1)
        PERMS.append(pk)
    PERMS = np.stack(PERMS)                                          # [K, N]
    pops = {p: z["idx_" + p].astype(int) for p in ("E", "PV", "SOM", "VIP")}
    pops["MD1"] = np.arange(n_rnn, n_rnn + n_md1)
    pops["MD2"] = np.arange(n_rnn + n_md1, n_rnn + n_md)
    pops["MD"] = np.arange(n_rnn, n_rnn + n_md)          # pooled MD per-cell rate (required item 1; mouse has no MD1/MD2)
    # MATCHED SAMPLING (2026-10-02): thin_to_hz = {"md": Hz, "field": Hz, "epop": Hz} binomially thins the pooled MD
    # spikes, the field's spike input and the E population sum so their TOTAL spike rates (intact arm) match a recording
    # (e.g. the mouse tetrode groups). Identical code is not the same measurement if one side pools 400 cells and the other
    # 25 units: the field's noise, and with it every coherence and locking value, depends on how many spikes build it.
    # One p per signal from the intact arm, applied to every arm, so arm contrasts stay paired.
    thin_p = {}
    if thin_to_hz:
        md0 = z["spike_md_sub_intact"][:, tr]
        thin_p["md"] = min(1.0, float(thin_to_hz["md"]) / (float(md0.sum(-1).mean()) * fs))
        del md0
        thin_p["field"] = min(1.0, float(thin_to_hz["field"]) / (float(z["e_half_sum_sub_intact"][:, tr, 0].mean()) * fs))
        if ("pop_sub_intact") in z.files:
            ie0 = [str(x) for x in z["pop_sub_names"]].index("E") if "pop_sub_names" in z.files else 0
            thin_p["epop"] = min(1.0, float(thin_to_hz["epop"]) / (float(z["pop_sub_intact"][:, tr, ie0].mean()) * fs))
    rth = np.random.default_rng(rng_seed + 777)

    def _thin(x, key):
        p_ = thin_p.get(key)
        return x if p_ is None or p_ >= 1.0 else rth.binomial(np.asarray(x, np.int64), p_).astype(np.float32)
    print("[SIGMAP] PREFLIGHT %s arms=%s N=%d windows=%s n_boot=%d n_boot_pairs=%d n_cells=%d thin_p=%s" % (
        npz_path, arms, N, WF, n_boot, n_boot_pairs, n_cells, thin_p), flush=True)

    def _decond(X):
        Y = np.asarray(X, dtype=np.float64).copy()
        for g in np.unique(grp):
            m = grp == g
            Y[:, m] -= Y[:, m].mean(axis=1, keepdims=True)
        return Y

    def _band(X, lo, hi):
        bb, aa = butter(3, [lo / (fs / 2.0), min(hi / (fs / 2.0), 0.99)], btype="band")
        H = hilbert(filtfilt(bb, aa, X, axis=0), axis=0)
        return np.angle(H), np.abs(H)

    def _ratio(s_, n_):
        return s_ / max(n_, 1e-12)

    def _plv_minus_shuffle(S, Ss, n):   # Ss: [K] shuffle sums, one per permutation; the null magnitude is their mean
        return (np.abs(S) - np.mean(np.abs(Ss))) / max(n, 1e-12)

    def _msc(xy, xx, yy):
        # [FIX 2026-10-06 dbs, D.2026-10-06j-dbs] UNDEFINED (NaN), not ~0, where a field is numerically absent: in the mdinh
        # arm the MD field is 1e-28..1e-38 in late_delay/choice (MD spikes stop at substep 17), and the old 1e-30 floor turned
        # rounding residue into a near-zero coherence (independent validators, G3_s21: 7-8 cells).
        den, xy = np.atleast_1d(xx * yy), np.atleast_1d(xy)     # a band can hold a single bin in short windows
        ok = den > 1e-20
        if not np.any(ok):
            return np.nan
        return float(np.mean(np.abs(xy[ok]) ** 2 / den[ok]))

    def _logpow(yy, n_):
        return float(np.log10(max(yy / max(n_, 1e-12), 1e-30)))

    _mi = tort_mi

    al = np.exp(-1000.0 / (fs * tau_field_ms))
    comp, combine, device = {}, {}, {}   # key (measure, band, window, pair, ctx) -> {arm: per-trial arrays}, f, flag
    nc_rows = {}                         # second-order keys -> {arm: (value, bootstrap array)}
    E_sel, E_pref = None, None
    # [FIX 2026-10-06 dbs, D.2026-10-06g-dbs] FIXED DEFINED-CELL SET for ncorr / relevant. A cell silent in a context-window
    # has zero variance, _sig_wcorr gives it r = 0 in every pair, and the number of silent cells differs by arm (G3_s21
    # early-delay vision: 19 intact, 67 drive_off of 250), so arm contrasts tracked the silent fraction (independent
    # validator: 28 rows off, 7 ncorr sign flips, e.g. vision early_delay drive_off delta -0.013 -> +0.015). Pairs are now
    # restricted, per window and context, to E cells that spike on >= NC_MIN_ACTIVE trials of that context in EVERY arm
    # (the ee_pair_coupling rule), so every arm is averaged over the SAME pairs; a cell with zero variance inside a
    # bootstrap resample is NaN and dropped by nanmean. E_sel here is recomputed exactly as in the arm loop and asserted.
    NC_MIN_ACTIVE = 5
    _xw0 = z["spike_counts_intact"][:, tr]
    E_sel0 = np.argsort(-_xw0[WF["whole"][0]:WF["whole"][1]][:, :, pops["E"]].astype(np.float64).sum(0).mean(0))[:n_cells]
    del _xw0
    _nsel = int(E_sel0.size)                      # = min(n_cells, number of E cells)
    NC_KEEP = {w: {"all": np.ones(_nsel, bool), 0: np.ones(_nsel, bool), 1: np.ones(_nsel, bool)} for w in WF}
    for a in arms:
        _ca = z["spike_counts_" + a][:, tr]
        for w, (f0, f1) in WF.items():
            act = _ca[f0:f1][:, :, pops["E"][E_sel0]].astype(np.int64).sum(0) > 0          # [N, n_cells] spiked in window
            NC_KEEP[w]["all"] &= act.sum(0) >= NC_MIN_ACTIVE
            for ci in (0, 1):
                NC_KEEP[w][ci] &= act[ctx == ci].sum(0) >= NC_MIN_ACTIVE
        del _ca
    for w in WF:
        NC_KEEP[w]["both"] = NC_KEEP[w][0] & NC_KEEP[w][1]
    nc_defined = {w: {k: int(v.sum()) for k, v in NC_KEEP[w].items()} for w in WF}
    print("[SIGMAP] ncorr/relevant defined E cells (of %d) per window {all, vision, audition, both}: %s" % (
        _nsel, {w: [d["all"], d[0], d[1], d["both"]] for w, d in nc_defined.items()}), flush=True)

    def _wcorr_nan(X_, w_):
        R_ = _sig_wcorr(X_, w_)
        v_ = (w_ @ (X_ - (w_ @ X_) / w_.sum()) ** 2) / w_.sum()
        bad = v_ <= 1e-12
        if bad.any():
            R_ = R_.copy()
            R_[bad, :] = np.nan
            R_[:, bad] = np.nan
        return R_

    def _pairmean(R_, keep):
        ii = np.nonzero(keep)[0]
        if ii.size < 2:
            return np.nan
        return float(np.nanmean(R_[np.ix_(ii, ii)][np.triu_indices(ii.size, 1)]))
    for a in arms:
        md = z["spike_md_sub_" + a][:, tr]
        mdp = {"MD1": _thin(md[:, :, :n_md1].sum(-1, dtype=np.float32), "md"),
               "MD2": _thin(md[:, :, n_md1:].sum(-1, dtype=np.float32), "md")}
        # [2026-10-06, fig2 lane] MD FIELD: the same construction as the PFC field (low pass at tau_field_ms, condition
        # means removed) applied to MD's own spikes. This is what makes a FIELD-FIELD read possible: before this every
        # "MD-PFC coherence" row paired the PFC field with the raw summed MD SPIKE count, which a DBS electrode cannot
        # record (user rule 2026-10-05: the device reads two fields and stimulates MD only). No half split is needed:
        # the MD field and the PFC field come from DIFFERENT populations, so they share no spike, and every existing
        # MD-multi-unit row keeps its exact value (selftest V3 compares it against scipy on the full multi-unit).
        del md
        mdp["MD"] = mdp["MD1"] + mdp["MD2"]
        mdp_res = {s_: _decond(v_) for s_, v_ in mdp.items()}   # condition-mean-removed counts, for the lock rows only
        eh = z["e_half_sum_sub_" + a][:, tr].astype(np.float64)
        if a == "intact":   # whole-trial totals (Hz) actually analysed, for the model-vs-mouse sameness check
            totals_hz = {"md": float(mdp["MD"].mean()) * fs, "field": float(eh[..., 0].mean()) * fs * thin_p.get("field", 1.0)}
        fld_d = _decond(lfilter([1.0 - al], [1.0, -al], np.asarray(_thin(eh[..., 0], "field"), np.float64), axis=0))
        mdf_d = _decond(lfilter([1.0 - al], [1.0, -al], np.asarray(mdp["MD"], np.float64), axis=0))    # MD field
        cnt = z["spike_counts_" + a][:, tr]
        for p, ix in pops.items():                                                     # first order: rates
            for w, (f0, f1) in WF.items():
                r = cnt[f0:f1][:, :, ix].astype(np.float32).mean(axis=(0, 2)) / frame_s
                for cn, m in (("all", np.ones(N)), ("vision", (ctx == 0).astype(float)),
                              ("audition", (ctx == 1).astype(float))):
                    k = ("rate", "-", w, p, cn)
                    comp.setdefault(k, {})[a] = (r * m, m)
                    combine[k], device[k] = _ratio, False
        PH, AMP = {}, {}
        for bn, lo, hi in SIG_BANDS:                                                    # whole trial, cut later
            PH[bn], AMP[bn] = _band(fld_d, lo, hi)
        mdd = _decond(mdp["MD"])                  # MD multi-unit (unchanged): the spike rows stay comparable
        PHM = {bn: _band(mdd, lo, hi)[0] for bn, lo, hi in SIG_BANDS}
        PHF = {bn: _band(mdf_d, lo, hi)[0] for bn, lo, hi in SIG_BANDS}      # MD FIELD phase
        for w, (u0, u1) in WS.items():
            L = u1 - u0
            for bn, lo, hi in SIG_BANDS:
                ph = PH[bn][u0:u1]
                E1 = np.exp(1j * ph)
                E1P = E1[:, PERMS]                                     # [L, K, N]: field of a shuffled partner trial
                for src in ("MD1", "MD2", "MD"):
                    c = mdp[src][u0:u1]
                    # [FIX 2026-10-06 dbs, D.2026-10-06j-dbs] lock on RESIDUAL counts: a within-condition shuffle keeps the
                    # condition-mean (evoked) count profile, so |S|-|Ss| was a projection of the true coupling onto the evoked
                    # term (validator, G3_s21: gamma intact excess -0.0043 vs evoked-immune +0.0047; intact->drive_off contrast
                    # sign inverted). Weights are the condition-mean-removed counts; normalisation stays the raw spike count.
                    cr = mdp_res[src][u0:u1]
                    k = ("lock", bn, w, src + "|field", "all")
                    comp.setdefault(k, {})[a] = ((cr * E1).sum(0), np.einsum("lt,lkt->tk", cr, E1P), c.sum(0))
                    combine[k], device[k] = _plv_minus_shuffle, False
                k = ("phasecoh", bn, w, "MD|field", "all")                    # MD SPIKES vs PFC field: validation only
                EM = np.exp(1j * PHM[bn][u0:u1])
                comp.setdefault(k, {})[a] = ((EM * np.conj(E1)).sum(0), np.einsum("lt,lkt->tk", EM, np.conj(E1P)),
                                             np.full(N, float(L)))
                combine[k], device[k] = _plv_minus_shuffle, False
                k = ("phasecoh_ff", bn, w, "MDfield|field", "all")            # MD FIELD vs PFC field: the device read
                EF = np.exp(1j * PHF[bn][u0:u1])
                comp.setdefault(k, {})[a] = ((EF * np.conj(E1)).sum(0), np.einsum("lt,lkt->tk", EF, np.conj(E1P)),
                                             np.full(N, float(L)))
                combine[k], device[k] = _plv_minus_shuffle, True
            bins = np.clip(((PH["theta"][u0:u1] + np.pi) / (2 * np.pi) * 18).astype(int), 0, 17)
            Cq = np.stack([(bins == q).sum(0) for q in range(18)], axis=1).astype(float)
            for bn2 in ("beta", "gamma"):
                A2 = AMP[bn2][u0:u1]
                k = ("pac", "theta>" + bn2, w, "field", "all")
                comp.setdefault(k, {})[a] = (np.stack([(A2 * (bins == q)).sum(0) for q in range(18)], axis=1), Cq)
                combine[k], device[k] = _mi, True
            nper = int(min(256, L))
            f_, Pxy = _csd(mdd[u0:u1], fld_d[u0:u1], fs=fs, nperseg=nper, noverlap=nper // 2, axis=0, window="hann")
            _, Pxx = _welch(mdd[u0:u1], fs=fs, nperseg=nper, noverlap=nper // 2, axis=0, window="hann")
            _, Pyy = _welch(fld_d[u0:u1], fs=fs, nperseg=nper, noverlap=nper // 2, axis=0, window="hann")
            _, Pfy = _csd(mdf_d[u0:u1], fld_d[u0:u1], fs=fs, nperseg=nper, noverlap=nper // 2, axis=0, window="hann")
            _, Pff = _welch(mdf_d[u0:u1], fs=fs, nperseg=nper, noverlap=nper // 2, axis=0, window="hann")
            for bn, lo, hi in SIG_BANDS:
                sel = (f_ >= lo) & (f_ < hi)
                if not sel.any():
                    continue
                k = ("ampcoh", bn, w, "MD|field", "all")                      # MD SPIKES vs PFC field: validation only
                comp.setdefault(k, {})[a] = (Pxy[sel].T, Pxx[sel].T, Pyy[sel].T)
                combine[k], device[k] = _msc, False
                k = ("ampcoh_ff", bn, w, "MDfield|field", "all")              # MD FIELD vs PFC field: the device read
                comp.setdefault(k, {})[a] = (Pfy[sel].T, Pff[sel].T, Pyy[sel].T)
                combine[k], device[k] = _msc, True
                k = ("power", bn, w, "mdfield", "all")                        # MD field band power (second contact)
                comp.setdefault(k, {})[a] = (Pff[sel].T.sum(1), np.ones(N))
                combine[k], device[k] = _logpow, True
                k = ("power", bn, w, "field", "all")
                comp.setdefault(k, {})[a] = (Pyy[sel].T.sum(1), np.ones(N))
                combine[k], device[k] = _logpow, True
        # second order: E-E coupling, task-relevant coupling, reliability; E cells fixed from the intact arm
        Xw = {w: cnt[f0:f1][:, :, pops["E"]].astype(np.float64).sum(0) for w, (f0, f1) in WF.items()}
        if E_sel is None:
            E_sel = np.argsort(-Xw["whole"].mean(0))[:n_cells]
            Xl = Xw["late_delay"][:, E_sel]
            v_, u_ = Xl[ctx == 0], Xl[ctx == 1]
            E_pref = (v_.mean(0) - u_.mean(0)) / (np.sqrt(0.5 * (v_.var(0) + u_.var(0))) + 1e-9)
            if thin_to_hz and "ecell" in thin_to_hz:
                # PER-CELL rate match for ncorr / reliab (2026-10-02): count correlations scale with spikes per window, so a
                # model cell at 4x the mouse unit rate inflates the coupling contrast (measured: late-early +0.07..+0.29
                # unthinned vs -0.01..+0.06 thinned). Selection and preference stay on unthinned counts.
                ws0, ws1 = WF["whole"]
                thin_p["ecell"] = min(1.0, float(thin_to_hz["ecell"]) / (float(Xw["whole"][:, E_sel].mean()) / ((ws1 - ws0) * frame_s)))
        if not np.array_equal(E_sel, E_sel0):
            raise RuntimeError("[SIGMAP] E cell selection differs from the pre-pass that built NC_KEEP")
        XS = {w: Xw[w][:, E_sel] for w in WF}
        if thin_p.get("ecell", 1.0) < 1.0:
            ce = _thin(cnt[:, :, pops["E"][E_sel]], "ecell")
            XS = {w: np.asarray(ce[f0:f1], np.float64).sum(0) for w, (f0, f1) in WF.items()}
            del ce
        if a == "intact":
            ws0, ws1 = WF["whole"]
            totals_hz["ecell"] = float(XS["whole"].mean()) / ((ws1 - ws0) * frame_s)
        pv_, pa_ = np.nonzero(E_pref > 0.3)[0], np.nonzero(E_pref < -0.3)[0]

        def _pm(Rm, ii):
            if ii.size < 2:
                return np.nan
            return float(np.nanmean(Rm[np.ix_(ii, ii)][np.triu_indices(ii.size, 1)]))
        for w in WF:
            X = XS[w]
            Xd = _decond(X.T).T
            Z = (X - X.mean(1, keepdims=True)) / (X.std(1, keepdims=True) + 1e-9)
            Rg = {g: Z[grp == g] @ Z[grp == g].T / Z.shape[1] for g in np.unique(grp) if (grp == g).sum() >= 3}
            iu = np.triu_indices(X.shape[1], 1)
            vals = {}
            for b in range(-1, n_boot_pairs):
                wt = np.ones(N) if b < 0 else Wb[b]
                rc = {cn: _wcorr_nan(Xd[ctx == ci], wt[ctx == ci]) for ci, cn in ((0, "vision"), (1, "audition"))}
                kb = NC_KEEP[w]["both"]                       # relevant compares the SAME pairs across the two contexts
                pv_k, pa_k = pv_[kb[pv_]], pa_[kb[pa_]]
                rel = 0.5 * ((_pm(rc["vision"], pv_k) - _pm(rc["audition"], pv_k)) +
                             (_pm(rc["audition"], pa_k) - _pm(rc["vision"], pa_k)))
                rl = []
                for g, R_ in Rg.items():
                    wg = wt[grp == g]
                    den = wg.sum() ** 2 - (wg ** 2).sum()
                    if den > 0:
                        rl.append((wg @ R_ @ wg - (wg ** 2 * np.diag(R_)).sum()) / den)
                for key, val in ((("ncorr", "-", w, "E-E", "all"), _pairmean(_wcorr_nan(Xd, wt), NC_KEEP[w]["all"])),
                                 (("ncorr", "-", w, "E-E", "vision"), _pairmean(rc["vision"], NC_KEEP[w][0])),
                                 (("ncorr", "-", w, "E-E", "audition"), _pairmean(rc["audition"], NC_KEEP[w][1])),
                                 (("relevant", "-", w, "E-E", "all"), rel),
                                 (("reliab", "-", w, "E", "all"), float(np.mean(rl)) if rl else np.nan)):
                    vals.setdefault(key, []).append(val)
            for key, lst in vals.items():
                nc_rows.setdefault(key, {})[a] = (lst[0], np.asarray(lst[1:], dtype=float))
        del cnt, eh, fld_d, mdd, mdp, PH, AMP, PHM, Xw, XS
        print("[SIGMAP] arm %s done %.0fs" % (a, _time.time() - t0), flush=True)

    rows = []

    def _row(k, vals, boots, dev):
        r = {"measure": k[0], "band": k[1], "window": k[2], "pair": k[3], "ctx": k[4], "device": bool(dev),
             "values": {}, "delta": {}, "se": {}, "z": {}}
        vi, bi = vals["intact"], boots["intact"]
        if keep_boot:   # intact trial-bootstrap samples; one resample set for all windows, so window contrasts are paired
            r["boot"] = [float(x) for x in np.asarray(bi, dtype=float)]
        for a in arms:
            if a not in vals:
                continue
            r["values"][a] = float(vals[a])
            if a == "intact":
                r["se"][a] = float(np.nanstd(bi))
                continue
            d = float(vals[a] - vi)
            se = float(np.nanstd(boots[a] - bi)) if boots[a].size else np.nan
            r["delta"][a], r["se"][a] = d, se
            r["z"][a] = float(d / se) if np.isfinite(se) and se > 0 else np.nan
        rows.append(r)

    for k, by_arm in comp.items():
        f = combine[k]
        vals, boots = {}, {}
        for a, cs in by_arm.items():
            vals[a] = float(f(*[c.sum(axis=0) for c in cs]))
            bs = [np.tensordot(Wb, c, axes=(1, 0)) for c in cs]
            boots[a] = np.array([f(*[b_[i] for b_ in bs]) for i in range(n_boot)], dtype=float)
        _row(k, vals, boots, device[k])
    for k, by_arm in nc_rows.items():
        _row(k, {a: v[0] for a, v in by_arm.items()}, {a: v[1] for a, v in by_arm.items()}, False)

    def _P(a):                                                     # directed lead: existing estimator, paired
        md = z["spike_md_sub_" + a][:, tr]
        m1 = _thin(md[:, :, :n_md1].sum(-1, dtype=np.float32), "md")
        m2 = _thin(md[:, :, n_md1:].sum(-1, dtype=np.float32), "md")
        ie = [str(x) for x in z["pop_sub_names"]].index("E") if "pop_sub_names" in z.files else 0
        e_ = z["pop_sub_" + a][:, tr, ie].astype(np.float32) if ("pop_sub_" + a) in z.files else \
            z["e_half_sum_sub_" + a][:, tr].sum(-1).astype(np.float32)
        return np.stack([m1, m2, m1 + m2, _thin(e_, "epop")], axis=-1)
    names4 = ["MD1", "MD2", "MD", "E"]
    Pi = _P("intact")
    totals_hz["epop"] = float(Pi[..., 3].mean()) * fs
    import hashlib as _hl
    code_md5 = _hl.md5(open(__file__, "rb").read()).hexdigest()
    source_stat = _os.stat(npz_path)
    li = celltype_directed_lag(Pi, names4, WS, fs, groups=grp, max_lag_ms=max_lag_ms, n_null=n_null, rng_seed=rng_seed,
                               boot_W=Wb if keep_boot else None)
    lc = {a: celltype_directed_lag(_P(a), names4, WS, fs, groups=grp, max_lag_ms=max_lag_ms, n_null=0, P_ref=Pi,
                                   n_boot=n_boot, rng_seed=rng_seed) for a in arms if a != "intact"}
    for w in WS:
        for pr in ("MD1|E", "MD2|E", "MD|E"):
            e0 = li["windows"][w][pr]
            r = {"measure": "lead", "band": "-", "window": w, "pair": pr, "ctx": "all", "device": False,
                 "values": {"intact": e0["D"]}, "delta": {}, "se": {}, "z": {}, "z_null": e0.get("z"),
                 "z_crit_null": li["z_crit"][w]}
            if "boot" in e0:
                r["boot"] = e0["boot"]
            for a, la in lc.items():
                e = la["windows"][w][pr]
                se = (e["diff_ci"][1] - e["diff_ci"][0]) / 3.92
                r["values"][a], r["delta"][a], r["se"][a] = e["D"], e["diff"], se
                r["z"][a] = e["diff"] / se if se > 0 else np.nan
            rows.append(r)
    out = {"npz": str(npz_path), "seed": int(z["seed"]) if "seed" in z.files else None, "arms": arms, "n_trials": int(N),
           "windows_frames": WF, "bands": SIG_BANDS, "n_boot": n_boot, "n_boot_pairs": n_boot_pairs, "n_cells": n_cells,
           "n_pref_pairs_cells": [int(pv_.size), int(pa_.size)], "n_shuffle_null": int(PERMS.shape[0]),
           "ncorr_defined_cells": {"rule": "E cells spiking on >= %d trials of the context in every arm" % NC_MIN_ACTIVE,
                                   "per_window": {w: {str(k): v for k, v in d.items()} for w, d in nc_defined.items()}},
           "field": "even-half E spike sum low-passed at %.0f ms (MD-free)" % tau_field_ms, "rows": rows,
           "md_field": "pooled MD spike sum low-passed at %.0f ms; population proxy, not a biophysical forward model" % tau_field_ms,
           "field_tau_ms": float(tau_field_ms), "rng_seed": int(rng_seed), "n_null": int(n_null),
           "checkpoint": str(z["ckpt"]) if "ckpt" in z.files else None,
           "source_identity": {"size_bytes": int(source_stat.st_size), "mtime_ns": int(source_stat.st_mtime_ns)},
           "device_scope": "field-proxy input access only; all rows use offline task windows; no blanking validation",
           "thin_p": thin_p, "totals_hz": totals_hz, "code_md5": code_md5, "trials": [int(t_) for t_ in tr],
           "shuffle_scope": "within condition: grp = 4 * ctx + labels (trial roll inside each grp)",
           "runtime_s": round(_time.time() - t0, 1)}
    out_json = out_json or str(npz_path).replace(".npz", "_sigmap.json")
    with open(out_json, "w") as fh:
        _json.dump(out, fh, default=float)
    print("[SIGMAP] wrote %s rows=%d %.0fs" % (out_json, len(rows), _time.time() - t0), flush=True)
    return out


SIG_PARTS = {"gain": ("gain_rest", "gain_half", "drive_off"), "drive": ("drive_off", "drive_half", "gain_rest")}


def signature_reports(rows, z_crit):
    """Which operator part does ONE signature row-window report, across seeds? rows = that row-window's dict from each
    seed's signature_operator_map JSON ('values' {arm: value}, 'z' {arm: z of arm - intact}). Rule LOCKED by the user
    2026-10-05 before any row was scored (paper_workspace/_FIG2_SPEC_20260916.md #42), D = arm minus intact:
    1 sign: |z(off)| > z_crit on every seed, one sign; 2 dose: 0.2 <= D(half) / D(off) <= 0.8 on every seed;
    3 specific: |D(other off)| < 0.5 |D(off)| or opposite sign, on every seed. Missing / NaN fails.
    Returns 'gain', 'drive', 'both' or 'none'."""
    ok = {}
    for part, (off, half, other) in SIG_PARTS.items():
        sg, good = set(), True
        for r in rows:
            v, z = r.get("values", {}), r.get("z", {})
            d = {a: v.get(a, np.nan) - v.get("intact", np.nan) for a in (off, half, other)}
            zo = z.get(off, np.nan)
            ratio = d[half] / d[off] if d[off] else np.nan
            good = (abs(zo) > z_crit and 0.2 <= ratio <= 0.8
                    and (abs(d[other]) < 0.5 * abs(d[off]) or np.sign(d[other]) == -np.sign(d[off])))
            if not good:
                break
            sg.add(np.sign(zo))
        ok[part] = good and len(sg) == 1
    return "both" if all(ok.values()) else next((p for p, o in ok.items() if o), "none")


def signature_map_table(json_paths, alpha=0.05):
    """Apply signature_reports to every row-window (ctx 'all') present in EVERY seed's signature_operator_map JSON.
    z_crit is two-sided Bonferroni over row-windows x parts x seeds. Returns (z_crit, [{key, reports, rows}])."""
    import json as _json
    from statistics import NormalDist
    per = [{(r["measure"], r["band"], r["window"], r["pair"]): r for r in _json.load(open(p))["rows"] if r.get("ctx") == "all"}
           for p in json_paths]
    keys = [k for k in per[0] if all(k in q for q in per[1:])]
    z_crit = NormalDist().inv_cdf(1.0 - alpha / (2.0 * len(keys) * len(SIG_PARTS) * len(per)))
    return z_crit, [{"key": k, "reports": signature_reports([q[k] for q in per], z_crit), "rows": [q[k] for q in per]}
                    for k in keys]


def _sig_synth_capture(path, N=160, seed=0, m_lock=0.8, pac_m=0.8, sigma_shared=0.35, ctx_coupling=0.5, lead_sub=5):
    """Synthetic Fig 2 capture in the swl_psycho --save_npz schema, with PLANTED effects, for signature_map_selftest.
    Arms: intact (every effect on), mod (every effect off; E rate x1.2; theta field amplitude unchanged), copy (byte copy
    of intact), twin (intact's parameters, fresh noise). Planted in intact: MD spikes phase-locked to a 6 Hz field
    rhythm (spike rate x (1 + m_lock cos phi): MRL m_lock / 2), field beta amplitude modulated by theta phase (pac_m),
    MD population leading the E population by lead_sub substeps, a shared trial latent across E cells (sigma_shared),
    an extra latent shared only by same-preference cells in their preferred context (ctx_coupling), and a stable
    cell-rate pattern per condition (reliability)."""
    rng = np.random.default_rng(seed)
    T, F, sub, fs = 820, 82, 10, 500.0
    nE, nPV, nSOM, nVIP, n_md, n_md1 = 30, 4, 3, 3, 8, 4
    n_rnn = nE + nPV + nSOM + nVIP
    ctx = rng.integers(0, 2, N).astype(np.int8)
    labels = rng.integers(0, 4, N).astype(np.int8)
    t = np.arange(T) / fs
    base_E = rng.uniform(8.0, 16.0, nE)
    prefv = np.arange(nE) < nE // 2

    def _arm(on, rate_mult=1.0, noise_seed=0):
        r = np.random.default_rng(noise_seed)
        phi = 2 * np.pi * 6.0 * t[:, None] + r.uniform(0, 2 * np.pi, N)[None, :]
        psi = 2 * np.pi * 20.0 * t[:, None] + r.uniform(0, 2 * np.pi, N)[None, :]
        Ab = 5.0 * (1.0 + (pac_m if on else 0.0) * np.cos(phi))
        fld = 50.0 + 20.0 * np.cos(phi) + Ab * np.cos(psi) + r.normal(0, 3.0, (T, N))
        eh = np.stack([np.round(fld), r.poisson(50.0, (T, N))], axis=-1).astype(np.int16)
        p = 0.04 * (1.0 + (m_lock if on else 0.0) * np.cos(phi))
        md = (r.random((T, N, n_md)) < p[:, :, None]).astype(np.uint8)
        mds = md.sum(-1).astype(float)
        drive = np.roll(mds - mds.mean(0, keepdims=True), lead_sub, axis=0) if on else np.zeros((T, N))
        drive[:lead_sub] = 0.0
        epop = r.poisson(np.clip(3.0 * (1.0 + 0.8 * drive), 0.0, None)).astype(np.int16)
        pop = np.stack([epop, r.poisson(2.0, (T, N)), r.poisson(1.0, (T, N)), r.poisson(1.5, (T, N))],
                       axis=-1).astype(np.int16)
        xi = r.normal(0, 1, N)
        eta = r.normal(0, 1, N)
        lam = np.empty((N, nE))
        for i in range(N):
            pat = base_E * (1.0 + 0.35 * np.where(prefv, 1.0 if ctx[i] == 0 else -1.0, -1.0 if ctx[i] == 0 else 1.0))
            if not on:
                pat = r.permutation(pat)
            g = np.exp((sigma_shared if on else 0.0) * xi[i])
            own = prefv if ctx[i] == 0 else ~prefv
            lam[i] = pat * g * np.where(own, np.exp((ctx_coupling if on else 0.0) * eta[i]), 1.0) * rate_mult
        cnt = np.zeros((F, N, n_rnn + n_md), np.uint8)
        # one independent Poisson draw per FRAME (a [1, N, nE] draw broadcast over frames would repeat one draw 82x
        # and inflate the count variance 10x over a 10-frame window; found by the reliability check 2026-10-02)
        cnt[:, :, :nE] = r.poisson(np.broadcast_to(lam[None] * 0.02, (F, N, nE))).clip(0, 255)
        cnt[:, :, nE:n_rnn] = r.poisson(0.3, (F, N, n_rnn - nE))
        cnt[:, :, n_rnn:] = md.reshape(F, sub, N, n_md).sum(1)
        return md, eh, cnt, pop, lam
    arms = {"intact": _arm(True, noise_seed=seed + 1), "mod": _arm(False, rate_mult=1.2, noise_seed=seed + 2),
            "twin": _arm(True, noise_seed=seed + 3)}
    arms["copy"] = tuple(x.copy() for x in arms["intact"])
    planted = {"planted_lam_E_" + a: v[4] for a, v in arms.items()}          # per trial x E cell rate (Hz)
    arms = {a: v[:4] for a, v in arms.items()}
    D = {"ctx": ctx, "labels": labels, "n_e": np.int64(nE), "n_rnn": np.int64(n_rnn), "n_md": np.int64(n_md),
         "n_md1": np.int64(n_md1), "substeps": np.int64(sub), "dt_ms": np.float64(20.0), "fs_substep_hz": np.float64(fs),
         "epochs_json": np.array('{"fix": [null, 2], "cue_stimulus": [2, 42], "stimulus": [72, 77], "response": [77, 82]}'),
         "arms": np.array(list(arms)), "seed": np.int64(seed), "pop_sub_names": np.array(["E", "PV", "SOM", "VIP"]),
         "idx_E": np.arange(nE, dtype=np.int32), "idx_PV": np.arange(nE, nE + nPV, dtype=np.int32),
         "idx_SOM": np.arange(nE + nPV, nE + nPV + nSOM, dtype=np.int32),
         "idx_VIP": np.arange(nE + nPV + nSOM, n_rnn, dtype=np.int32)}
    for a, (md, eh, cnt, pop) in arms.items():
        D["spike_md_sub_" + a], D["e_half_sum_sub_" + a], D["spike_counts_" + a], D["pop_sub_" + a] = md, eh, cnt, pop
    D.update(planted)
    np.savez(path, **D)
    return path


def signature_map_selftest(workdir=None, verbose=True, N=160, n_boot=60, n_boot_pairs=30):
    """THREE CHECKS PER MEASURE for signature_operator_map (user 2026-10-02: 'validate each measure 3 times at least').
    Bars fixed here before the first run; a bar found physically wrong is changed in place with the reason.
      V1 PLANTED RECOVERY  intact recovers each planted effect (lock MRL ~ m_lock/2 = 0.40; phase / amplitude coherence,
                           PAC, coupling, task-relevant coupling, reliability and the MD->E lead clearly above 'mod');
                           'mod' removes them; E rate ratio mod / intact = 1.2; theta power NOT moved by removing locking.
      V2 INFERENCE         'copy' (byte copy of intact) gives delta 0 on every row; 'twin' (same parameters, fresh noise)
                           exceeds |z| > 2.94 on at most 10 % of rows (the paired bootstrap is not anti-conservative).
      V3 CROSS-ESTIMATOR   the same synthetic data through the repo's already-validated estimators: amplitude coherence
                           against md_pfc_amplitude_coherence_spectrum's method (scipy coherence on identical segments),
                           locking against device_window_reads' PPC excess (ordering intact >> mod), E-E coupling against
                           a direct np.corrcoef on condition-centred counts (|diff| < 0.01).
    Returns (all_passed, rows)."""
    import os as _os
    import json as _json
    import tempfile as _tf
    from scipy.signal import coherence as _coh, lfilter
    wd = workdir or _tf.mkdtemp(prefix="sigmap_selftest_")
    p = _sig_synth_capture(_os.path.join(wd, "synth_capture.npz"), N=N)
    o = signature_operator_map(p, out_json=_os.path.join(wd, "synth_sigmap.json"), arms=["intact", "mod", "copy", "twin"],
                               n_boot=n_boot, n_boot_pairs=n_boot_pairs, n_cells=30, n_null=50)
    R = o["rows"]

    def g(meas, band, win, pair, ctx="all"):
        for r_ in R:
            if (r_["measure"], r_["band"], r_["window"], r_["pair"], r_["ctx"]) == (meas, band, win, pair, ctx):
                return r_
        raise KeyError((meas, band, win, pair, ctx))
    rows = []

    def check(name, ok, detail):
        rows.append({"test": name, "pass": bool(ok), "detail": detail})
        if verbose:
            print("[SIGMAP-ST] %-34s %s  %s" % (name, "PASS" if ok else "FAIL", detail), flush=True)
    W = "whole"
    lk = g("lock", "theta", W, "MD|field")
    check("V1 lock recovery", 0.30 <= lk["values"]["intact"] <= 0.45 and abs(lk["values"]["mod"]) < 0.03,
          "intact %.3f (planted ~0.40) mod %.3f" % (lk["values"]["intact"], lk["values"]["mod"]))
    pc = g("phasecoh", "theta", W, "MD|field")
    check("V1 phase coherence", pc["values"]["intact"] > 0.2 and abs(pc["values"]["mod"]) < 0.05,
          "intact %.3f mod %.3f" % (pc["values"]["intact"], pc["values"]["mod"]))
    ac = g("ampcoh", "theta", W, "MD|field")
    check("V1 amplitude coherence", ac["values"]["intact"] > ac["values"]["mod"] + 0.1,
          "intact %.3f mod %.3f" % (ac["values"]["intact"], ac["values"]["mod"]))
    pcf = g("phasecoh_ff", "theta", W, "MDfield|field")
    acf = g("ampcoh_ff", "theta", W, "MDfield|field")
    check("V1 field phase coherence", pcf["values"]["intact"] > 0.2 and abs(pcf["values"]["mod"]) < 0.05,
          "intact %.3f mod %.3f" % (pcf["values"]["intact"], pcf["values"]["mod"]))
    check("V1 field amplitude coherence", acf["values"]["intact"] > acf["values"]["mod"] + 0.1,
          "intact %.3f mod %.3f" % (acf["values"]["intact"], acf["values"]["mod"]))
    check("V2 field copy and access metadata", all(r_["delta"]["copy"] == 0.0 for r_ in (pcf, acf))
          and all(not r_["device"] for r_ in o["rows"] if r_["measure"] in ("lock", "phasecoh", "ampcoh", "lead", "rate"))
          and pcf["device"] and acf["device"], "copy contrast zero; spike rows validation only; field rows input eligible")
    pa = g("pac", "theta>beta", W, "field")
    check("V1 PAC", pa["values"]["intact"] > 3 * max(pa["values"]["mod"], 1e-6),
          "intact %.5f mod %.5f" % (pa["values"]["intact"], pa["values"]["mod"]))
    pw = g("power", "theta", W, "field")
    check("V1 power unmoved by locking", abs(pw["z"]["mod"]) < 2.94,
          "delta %.3f z %.2f (locking removed, theta amplitude kept)" % (pw["delta"]["mod"], pw["z"]["mod"]))
    # [BAR CHANGED 2026-10-02 after the first run: the old bar 'mod / intact = 1.2' ignored that intact's planted
    # lognormal latents raise its mean rate (E[exp(0.35 xi)] x mean own-context factor ~ 1.13), so the planted ratio
    # was ~1.06, not 1.2. The bar now compares each arm with its own planted rate.]
    rt = g("rate", "-", W, "E")
    zp = np.load(p, allow_pickle=True)
    pl = {a: float(zp["planted_lam_E_" + a].mean()) for a in ("intact", "mod")}
    err = {a: rt["values"][a] / pl[a] - 1.0 for a in pl}
    check("V1 rate recovery", all(abs(e_) < 0.03 for e_ in err.values()),
          "intact %.2f Hz (planted %.2f), mod %.2f (planted %.2f)" % (rt["values"]["intact"], pl["intact"],
                                                                       rt["values"]["mod"], pl["mod"]))
    nc = g("ncorr", "-", "late_delay", "E-E")
    check("V1 coupling", nc["values"]["intact"] > 0.03 and abs(nc["values"]["mod"]) < 0.015,
          "intact %.3f mod %.3f" % (nc["values"]["intact"], nc["values"]["mod"]))
    rv = g("relevant", "-", "late_delay", "E-E")
    check("V1 task-relevant coupling", rv["values"]["intact"] > 0.02 and abs(rv["values"]["mod"]) < 0.02,
          "intact %.3f mod %.3f" % (rv["values"]["intact"], rv["values"]["mod"]))
    # [BAR CHANGED 2026-10-02 after the first run: in the main synthetic the planted per-trial context-coupling latent
    # rescales half the cells on every trial, which itself lowers trial-to-trial reliability (0.045), so 'intact > 0.2'
    # was not the planted value. Reliability is now checked on a second synthetic with only the stable condition
    # pattern plus Poisson noise, against its analytic value var_cells(mu) / (var_cells(mu) + mean_cells(mu)).]
    p2 = _sig_synth_capture(_os.path.join(wd, "synth_capture_reliab.npz"), N=N, seed=7, sigma_shared=0.0, ctx_coupling=0.0)
    o2 = signature_operator_map(p2, out_json=_os.path.join(wd, "synth_sigmap_reliab.json"), arms=["intact", "mod"],
                                n_boot=20, n_boot_pairs=10, n_cells=30, n_null=20)
    rl = [r_ for r_ in o2["rows"] if (r_["measure"], r_["window"]) == ("reliab", "late_delay")][0]
    z2 = np.load(p2, allow_pickle=True)
    g2 = z2["ctx"].astype(int) * 4 + z2["labels"].astype(int)
    mu = z2["planted_lam_E_intact"] * 0.02 * 10.0                                  # expected late-delay counts
    expv = float(np.mean([np.var(mu[g2 == u][0]) / (np.var(mu[g2 == u][0]) + np.mean(mu[g2 == u][0]))
                          for u in np.unique(g2)]))
    check("V1 reliability recovery", abs(rl["values"]["intact"] - expv) < 0.06 and abs(rl["values"]["mod"]) < 0.05,
          "intact %.3f (analytic %.3f) mod %.3f" % (rl["values"]["intact"], expv, rl["values"]["mod"]))
    ld = g("lead", "-", W, "MD|E")
    check("V1 MD->E lead", ld["values"]["intact"] > 0 and (ld.get("z_null") or 0) > 3 and ld["z"]["mod"] < -2.94,
          "D intact %.4f z_null %.1f, mod delta z %.1f" % (ld["values"]["intact"], ld.get("z_null") or np.nan, ld["z"]["mod"]))
    dcopy = [abs(r_["delta"].get("copy", 0.0)) for r_ in R if np.isfinite(r_["delta"].get("copy", 0.0))]
    check("V2 copy arm delta = 0", max(dcopy) < 1e-9, "max |delta| %.2e over %d rows" % (max(dcopy), len(dcopy)))
    zt = np.array([r_["z"].get("twin", np.nan) for r_ in R], float)
    zt = zt[np.isfinite(zt)]
    fp = float(np.mean(np.abs(zt) > 2.94))
    check("V2 twin false-positive rate", fp <= 0.10, "%.3f of %d rows |z| > 2.94" % (fp, zt.size))
    z = np.load(p, allow_pickle=True)
    ctx = z["ctx"].astype(int)
    grp = ctx * 4 + z["labels"].astype(int)
    md = z["spike_md_sub_intact"].sum(-1).astype(float)
    al = np.exp(-1000.0 / (500.0 * 35.0))
    fld = lfilter([1.0 - al], [1.0, -al], z["e_half_sum_sub_intact"][..., 0].astype(float), axis=0)
    for X in (md, fld):
        for u in np.unique(grp):
            X[:, grp == u] -= X[:, grp == u].mean(1, keepdims=True)
    u0, u1 = 20, 820
    f_, C = _coh(md[u0:u1].T.ravel(), fld[u0:u1].T.ravel(), fs=500.0, nperseg=256, noverlap=128, window="hann")
    th = float(C[(f_ >= 4) & (f_ < 8)].mean())
    check("V3 amplitude coherence vs scipy", abs(th - ac["values"]["intact"]) < 0.1,
          "map %.3f scipy (concatenated trials) %.3f" % (ac["values"]["intact"], th))
    md_field = lfilter([1.0 - al], [1.0, -al], md, axis=0)
    f_ff, C_ff = _coh(md_field[u0:u1].T.ravel(), fld[u0:u1].T.ravel(), fs=500.0,
                       nperseg=256, noverlap=128, window="hann")
    th_ff = float(C_ff[(f_ff >= 4) & (f_ff < 8)].mean())
    check("V3 field amplitude vs scipy", abs(th_ff - acf["values"]["intact"]) < 0.1,
          "map %.3f scipy (concatenated trials) %.3f" % (acf["values"]["intact"], th_ff))
    dw = {}
    for a in ("intact", "mod"):
        mua = z["spike_md_sub_" + a][:, :40].sum(-1).T.ravel().astype(float)
        fl = lfilter([1.0 - al], [1.0, -al], z["e_half_sum_sub_" + a][:, :40, 0].astype(float), axis=0).T.ravel()
        rd = device_window_reads(mua, fl, np.zeros(fl.size, bool), win=800, step=820)
        dw[a] = float(np.nanmean(rd["table"].get("ppc_excess_theta", [np.nan])))
    check("V3 locking vs device_window_reads", dw["intact"] > 0.05 > abs(dw["mod"]),
          "PPC excess theta intact %.3f mod %.3f" % (dw["intact"], dw["mod"]))
    E = z["spike_counts_intact"][62:72, :, :30].astype(float).sum(0)
    for u in np.unique(grp):
        E[grp == u] -= E[grp == u].mean(0, keepdims=True)
    Rm = np.corrcoef(E.T)
    direct = float(np.nanmean(Rm[np.triu_indices(30, 1)]))
    check("V3 coupling vs direct corrcoef", abs(direct - nc["values"]["intact"]) < 0.01,
          "map %.4f direct %.4f" % (nc["values"]["intact"], direct))
    # third checks for the measures that had two (added 2026-10-02, bars fixed before running them)
    from scipy.signal import firwin, filtfilt as _ff, hilbert as _hb, welch as _wl
    # [BAR CHANGED 2026-10-02 after the first run: an FIR design gave 0.922 against the map's 0.834. That gap is the
    # FILTER DESIGN (a noisy MD rate's band phase depends on the filter's noise bandwidth), not an implementation error,
    # so an FIR comparison cannot test the code. The check now re-implements the SAME specification by an independent
    # route (second-order sections + sosfiltfilt + scipy hilbert, no shared helper) and requires agreement < 0.01;
    # the FIR value is reported alongside so the filter dependence stays visible. Methods must state the filter.]
    from scipy.signal import butter as _bt, sosfiltfilt as _sff
    sos = _bt(3, [4.0, 8.0], btype="band", fs=500.0, output="sos")
    phm, phf = np.angle(_hb(_sff(sos, md, axis=0), axis=0)), np.angle(_hb(_sff(sos, fld, axis=0), axis=0))
    phmf = np.angle(_hb(_sff(sos, md_field, axis=0), axis=0))
    # [SECOND BAR CHANGE 2026-10-02: the same-spec SOS route gave 0.914 against the map's 0.834 because the map value
    # is PLV MINUS its within-condition trial-shuffle PLV (here ~1/sqrt(n_trials) = 0.077, the chance level when every
    # trial carries one random phase offset), and the first version compared it with the raw PLV. Diagnosed directly:
    # ba and sos filters agree to 3 decimals, |S| = 0.914, |S_shuffle| = 0.077, difference 0.837 = the map. The check
    # now applies the same excess definition independently (mean of 20 independent within-condition shuffles).]
    plv_raw = float(np.abs(np.exp(1j * (phm - phf))[20:820].mean()))
    rng_v = np.random.default_rng(123)
    shf = []
    shf_ff = []
    for _ in range(20):
        pp = np.arange(grp.size)
        for u in np.unique(grp):
            ix = np.nonzero(grp == u)[0]
            pp[ix] = np.roll(rng_v.permutation(ix), 1)
        shf.append(float(np.abs(np.exp(1j * (phm - phf[:, pp]))[20:820].mean())))
        shf_ff.append(float(np.abs(np.exp(1j * (phmf - phf[:, pp]))[20:820].mean())))
    plv_sos = plv_raw - float(np.mean(shf))
    bf = firwin(201, [4.0, 8.0], pass_zero=False, fs=500.0)
    pfm, pff = np.angle(_hb(_ff(bf, [1.0], md, axis=0), axis=0)), np.angle(_hb(_ff(bf, [1.0], fld, axis=0), axis=0))
    plv_fir = float(np.abs(np.exp(1j * (pfm - pff))[20:820].mean()))
    check("V3 phase coherence vs independent code", abs(plv_sos - pc["values"]["intact"]) < 0.03,
          "map %.3f independent excess %.3f (raw %.3f, FIR raw %.3f)" % (pc["values"]["intact"], plv_sos, plv_raw,
                                                                         plv_fir))
    plv_ff = float(np.abs(np.exp(1j * (phmf - phf))[20:820].mean())) - float(np.mean(shf_ff))
    check("V3 field phase vs independent code", abs(plv_ff - pcf["values"]["intact"]) < 0.03,
          "map %.3f independent excess %.3f" % (pcf["values"]["intact"], plv_ff))
    mvl = {}
    for a in ("intact", "mod"):
        f2 = lfilter([1.0 - al], [1.0, -al], z["e_half_sum_sub_" + a][..., 0].astype(float), axis=0)
        f2 = f2 - np.stack([f2[:, grp == u].mean(1) for u in grp], axis=1)
        ph_t = np.angle(_hb(_ff(firwin(201, [4.0, 8.0], pass_zero=False, fs=500.0), [1.0], f2, axis=0), axis=0))
        am_b = np.abs(_hb(_ff(firwin(101, [13.0, 30.0], pass_zero=False, fs=500.0), [1.0], f2, axis=0), axis=0))
        mvl[a] = float(np.abs((am_b * np.exp(1j * ph_t))[20:820].mean()) / am_b[20:820].mean())
    check("V3 PAC vs Canolty MVL", mvl["intact"] > 3 * mvl["mod"],
          "MVL intact %.4f mod %.4f (map MI %.5f / %.5f)" % (mvl["intact"], mvl["mod"], pa["values"]["intact"],
                                                            pa["values"]["mod"]))
    z2c = z2["spike_counts_intact"][62:72, :, :30].astype(float).sum(0)
    rr = []
    for u in np.unique(g2):
        Xg = z2c[g2 == u]
        if Xg.shape[0] >= 3:
            Cg = np.corrcoef(Xg)
            rr.append(Cg[np.triu_indices(Xg.shape[0], 1)].mean())
    check("V3 reliability vs direct trial corrcoef", abs(float(np.mean(rr)) - rl["values"]["intact"]) < 0.005,
          "map %.4f direct %.4f" % (rl["values"]["intact"], float(np.mean(rr))))
    prefd = z["spike_counts_intact"][62:72, :, :30].astype(float).sum(0)
    pv0 = (prefd[ctx == 0].mean(0) - prefd[ctx == 1].mean(0)) / (np.sqrt(0.5 * (prefd[ctx == 0].var(0) +
                                                                             prefd[ctx == 1].var(0))) + 1e-9)
    Ec = E.copy()
    cv = {c_: np.corrcoef(Ec[ctx == c_].T) for c_ in (0, 1)}

    def _pmd(Rm, msk):
        ii = np.nonzero(msk)[0]
        return Rm[np.ix_(ii, ii)][np.triu_indices(ii.size, 1)].mean()
    rel_d = 0.5 * ((_pmd(cv[0], pv0 > 0.3) - _pmd(cv[1], pv0 > 0.3)) + (_pmd(cv[1], pv0 < -0.3) - _pmd(cv[0], pv0 < -0.3)))
    check("V3 task-relevant coupling vs direct", abs(rel_d - rv["values"]["intact"]) < 0.01,
          "map %.4f direct %.4f" % (rv["values"]["intact"], rel_d))
    fo = fig2_first_order_rates(z["spike_counts_intact"], {"E": np.arange(30)}, 40, 4, 8, {"whole": (2, 82)}, 0.02)
    check("V3 rate vs fig2_first_order_rates", abs(float(np.mean(fo["whole"]["E"])) - rt["values"]["intact"]) < 1e-6,
          "map %.4f existing %.4f" % (rt["values"]["intact"], float(np.mean(fo["whole"]["E"]))))
    bp = g("power", "beta", W, "field")
    # matched-sampling option (thin_to_hz), bars fixed before its first run: a target above the model's own rates is a
    # no-op (p = 1, every row identical); thinning the MD spikes to 30 % keeps the lock EXCESS within 0.05 (the excess is
    # count-corrected) but lowers the MD-field amplitude coherence (fewer spikes = noisier MD signal).
    o_id = signature_operator_map(p, out_json=_os.path.join(wd, "synth_sigmap_thin_id.json"), arms=["intact", "mod"],
                                  n_boot=n_boot, n_boot_pairs=n_boot_pairs, n_cells=30, n_null=50,
                                  thin_to_hz={"md": 1e9, "field": 1e9, "epop": 1e9})
    o0 = signature_operator_map(p, out_json=_os.path.join(wd, "synth_sigmap_thin_ref.json"), arms=["intact", "mod"],
                                n_boot=n_boot, n_boot_pairs=n_boot_pairs, n_cells=30, n_null=50)
    same = all(abs(a_["values"]["intact"] - b_["values"]["intact"]) < 1e-12 or
               (np.isnan(a_["values"]["intact"]) and np.isnan(b_["values"]["intact"])) for a_, b_ in zip(o_id["rows"], o0["rows"]))
    check("V thin no-op at p = 1", same, "all %d rows identical" % len(o0["rows"]))
    md_hz = float(z["spike_md_sub_intact"].sum(-1).mean()) * 500.0
    o_t = signature_operator_map(p, out_json=_os.path.join(wd, "synth_sigmap_thin_30.json"), arms=["intact", "mod"],
                                 n_boot=n_boot, n_boot_pairs=n_boot_pairs, n_cells=30, n_null=50,
                                 thin_to_hz={"md": 0.3 * md_hz, "field": 1e9, "epop": 1e9})

    def _gv(o_, meas, band, win, pair):
        return [r_ for r_ in o_["rows"] if (r_["measure"], r_["band"], r_["window"], r_["pair"], r_["ctx"]) ==
                (meas, band, win, pair, "all")][0]["values"]["intact"]
    lk0, lk3 = _gv(o0, "lock", "theta", W, "MD|field"), _gv(o_t, "lock", "theta", W, "MD|field")
    ac0, ac3 = _gv(o0, "ampcoh", "theta", W, "MD|field"), _gv(o_t, "ampcoh", "theta", W, "MD|field")
    check("V thin keeps lock excess, lowers coherence", abs(lk3 - lk0) < 0.05 and ac3 < ac0,
          "lock %.3f -> %.3f, amplitude coherence %.3f -> %.3f at 30 %% of MD spikes" % (lk0, lk3, ac0, ac3))
    check("V3 beta power tracks planted amplitude", abs(bp["delta"]["mod"] - np.log10(1.0 / 1.32)) < 0.05,
          "delta log10 %.3f (planted %.3f: mean A^2 falls by 1 + pac^2 / 2 without PAC)" % (bp["delta"]["mod"],
                                                                                         np.log10(1.0 / 1.32)))
    allp = all(r_["pass"] for r_ in rows)
    with open(_os.path.join(wd, "signature_map_selftest.json"), "w") as fh:
        _json.dump({"all_passed": allp, "rows": rows}, fh, indent=1)
    if verbose:
        print("[SIGMAP-ST] ALL %s (%d checks) -> %s" % ("PASS" if allp else "FAIL", len(rows), wd), flush=True)
    return allp, rows


def fig2_estimator_selftest(verbose=True):
    """Planted-effect tests for the two Figure 2 estimators added 2026-09-29. Tolerances fixed before the first run.

    VC1  context-specific gain planted (two disjoint cell sets boosted +0.3 above rest 0.5 in opposite contexts):
         p_perm <= 0.01 and d_ctx >= 3 x d_null_mean.
    VC2  gain independent of context (same noise model, no planted set): p_perm > 0.05.
    NP1  (FIRST VERSION, FAILED 2026-09-29 on its first run and kept as the record): label planted along a NULL
         direction in frames 10-19 and a POTENT direction in frames 20-29 (N 60, K 4, B 300, mean difference 1.5 noise
         SD); required null d-prime >= 1.0 in 10-19, got min 0.93. Cause: d-prime along a direction estimated in the
         (N-K)-dim null space is biased low by dimension. Estimator fixed (split-half energies), threshold not widened.
    NP2  same planted data, energy form, bars fixed before its first run (planted energy 2.25):
         10-19: frac_potent <= 0.15 and energy_null >= 1.2 in every frame, and |potent d-prime| <= 0.5;
         20-29: frac_potent >= 0.8 and potent d-prime >= 1.0 in every frame;
         0-9:   |energy_potent + energy_null + energy_common| <= 0.5 in every frame.
    NP3  (added after the assess-code review, bars fixed before its first run): frames 0-9 masked (frac_potent NaN) in
         >= 8 of 10; frames 10-29 all flagged signal; partition exact, max |pot + null + common - total| <= 1e-8 x
         max |total|.
    NP4  degenerate common mode (mean readout row planted inside the potent span): runs, has_common_mode False,
         potent_dim 3, common d-prime all NaN, energy_common all 0.
    Returns (all_passed, rows).
    """
    import numpy as _np
    rows, ok = [], [True]

    def _chk(name, cond, got):
        ok[0] = ok[0] and bool(cond)
        rows.append((name, got, "PASS" if cond else "FAIL"))

    rng = _np.random.default_rng(7)
    N, T, B = 120, 10, 200
    W = (rng.random((N, N)) < 0.2) * rng.random((N, N))
    ctx = rng.integers(0, 2, B)
    base = 0.5 + 0.02 * rng.standard_normal((T, B, N))
    setA, setB = _np.zeros(N), _np.zeros(N)
    setA[:30], setB[30:60] = 1.0, 1.0
    Gp = base + 0.3 * ((ctx == 0)[None, :, None] * setA + (ctx == 1)[None, :, None] * setB)
    r1 = virtual_circuit_divergence(W, Gp, ctx, n_perm=100)
    _chk("VC1 planted context circuit", r1["p_perm"] <= 0.01 and r1["d_ctx"] >= 3 * r1["d_null_mean"],
         "d %.4f null %.4f p %.3f" % (r1["d_ctx"], r1["d_null_mean"], r1["p_perm"]))
    r2 = virtual_circuit_divergence(W, base, ctx, n_perm=100)
    _chk("VC2 no context circuit", r2["p_perm"] > 0.05,
         "d %.4f null %.4f p %.3f" % (r2["d_ctx"], r2["d_null_mean"], r2["p_perm"]))
    # VC3 (added after the level confound, bars fixed before its first run): a pure LEVEL change (every gain x1.2 in
    # context 0, same pattern) -> d_ctx p_perm <= 0.01 but d_shape p_perm_shape > 0.05; VC1's planted sets ->
    # p_perm_shape <= 0.01.
    # VC4 (2026-09-29 21:20, FAILED on its first run and kept as the record): expected a gain on W's dense block A to
    # sit ABOVE the cell-shuffle null (p <= 0.01); it sat at the BOTTOM (one-sided p 1.000; homogeneous W p 0.911). Cause:
    # boosting the part of W that already dominates mostly rescales it, so the unit-norm SHAPE moves less than under a
    # relabelled pattern. The null was made two-sided; no bar was widened.
    # VC4b (bars fixed before its first run, corrected expectation): dense-block alignment -> cellshuf_percentile <= 0.05
    # (below the shuffles); homogeneous W (shape invariant to relabelling) -> two-sided p_cellshuf > 0.05.
    Wb = 0.05 * (rng.random((N, N)) < 0.2)
    Wb[:30, :30] = 1.0
    Ga = base + 0.3 * ((ctx == 0)[None, :, None] * setA)
    r6 = virtual_circuit_divergence(Wb, Ga, ctx, n_perm=100)
    r7 = virtual_circuit_divergence(_np.ones((N, N)), Ga, ctx, n_perm=100)
    _chk("VC4b cell-shuffle null", r6["cellshuf_percentile"] <= 0.05 and r7["p_cellshuf"] > 0.05,
         "block W percentile %.3f | homogeneous W two-sided p %.3f" % (r6["cellshuf_percentile"], r7["p_cellshuf"]))
    Gl = base * _np.where(ctx == 0, 1.2, 1.0)[None, :, None]
    r5 = virtual_circuit_divergence(W, Gl, ctx, n_perm=100)
    _chk("VC3 level is not shape",
         r5["p_perm"] <= 0.01 and r5["p_perm_shape"] > 0.05 and r1["p_perm_shape"] <= 0.01,
         "level: d p %.3f shape p %.3f | planted sets: shape p %.3f"
         % (r5["p_perm"], r5["p_perm_shape"], r1["p_perm_shape"]))

    N, K, T, B = 60, 4, 30, 300
    Wr = rng.standard_normal((K, N))
    _, _, Vt = _np.linalg.svd(Wr - Wr.mean(axis=0), full_matrices=False)
    Q = Vt[:K - 1].T
    u_pot = Q[:, 0] / _np.linalg.norm(Q[:, 0])
    cm = Wr.mean(axis=0) - Q @ (Q.T @ Wr.mean(axis=0))
    cm /= _np.linalg.norm(cm)
    v = rng.standard_normal(N)
    v = v - Q @ (Q.T @ v) - cm * (cm @ v)
    u_null = v / _np.linalg.norm(v)
    y = rng.integers(0, 2, B)
    sgn = (2 * y - 1).astype(float)
    X = rng.standard_normal((T, B, N))
    X[10:20] += 0.75 * sgn[None, :, None] * u_null[None, None, :]
    X[20:30] += 0.75 * sgn[None, :, None] * u_pot[None, None, :]
    r3 = readout_null_potent_timecourse(Wr, X, y, n_split=10, n_rand=20)
    dl, ch, pre = slice(10, 20), slice(20, 30), slice(0, 10)
    _chk("NP2 held in null (delay)",
         _np.nanmax(r3["frac_potent"][dl]) <= 0.15 and _np.nanmin(r3["energy_null"][dl]) >= 1.2
         and _np.nanmax(_np.abs(r3["potent"][dl])) <= 0.5,
         "frac_potent max %.3f energy_null min %.2f potent max %.2f"
         % (_np.nanmax(r3["frac_potent"][dl]), _np.nanmin(r3["energy_null"][dl]), _np.nanmax(_np.abs(r3["potent"][dl]))))
    _chk("NP2 released (choice)",
         _np.nanmin(r3["frac_potent"][ch]) >= 0.8 and _np.nanmin(r3["potent"][ch]) >= 1.0,
         "frac_potent min %.3f potent min %.2f" % (_np.nanmin(r3["frac_potent"][ch]), _np.nanmin(r3["potent"][ch])))
    etot = r3["energy_potent"][pre] + r3["energy_null"][pre] + r3["energy_common"][pre]
    _chk("NP2 nothing before", _np.nanmax(_np.abs(etot)) <= 0.5, "max abs energy %.3f" % _np.nanmax(_np.abs(etot)))
    n_mask = int(_np.isnan(r3["frac_potent"][pre]).sum())
    n_sig = int(r3["signal_frames"][10:30].sum())
    part = _np.nanmax(_np.abs(r3["energy_potent"] + r3["energy_null"] + r3["energy_common"] - r3["energy_total"]))
    _chk("NP3 mask + exact partition",
         n_mask >= 8 and n_sig == 20 and part <= 1e-8 * _np.nanmax(_np.abs(r3["energy_total"])),
         "masked pre %d/10, signal 10-29 %d/20, partition err %.1e" % (n_mask, n_sig, part))
    Cc = _np.linalg.qr(rng.standard_normal((N, K)))[0].T         # 4 orthonormal rows
    Cc = Cc - Cc.mean(axis=0)                                   # centred rows, rank 3
    Wd = Cc + Cc[0]                                             # mean row = Cc[0], inside the centred span
    r4 = readout_null_potent_timecourse(Wd, X[:12], y, n_split=4, n_rand=5, n_perm_energy=5)
    _chk("NP4 degenerate common mode",
         (not r4["has_common_mode"]) and r4["potent_dim"] == 3 and bool(_np.all(_np.isnan(r4["common"])))
         and bool(_np.all(r4["energy_common"] == 0)),
         "has_cm %s dim %d" % (r4["has_common_mode"], r4["potent_dim"]))

    # ---- added 2026-09-29 evening; bars fixed before the first run ----
    # ST1 md_stp_efficacy: no spikes -> eff_pv == 1 and eff_vip == U exactly; a 5-spike MD1 burst leaves eff_pv < 1 - U/2.
    stp = {"U_md_pv": 0.5, "decay_d_md_pv": 0.98, "U_md_vip": 0.15, "decay_f_md_vip": 0.99, "decay_d_md_vip": 0.995}
    sp0 = _np.zeros((50, 2, 4), _np.uint8)
    e0 = md_stp_efficacy(sp0, 2, stp)
    sp1 = sp0.copy(); sp1[10:15, 0, 0] = 1
    e1 = md_stp_efficacy(sp1, 2, stp)
    _chk("ST1 STP replay invariants",
         bool(_np.all(e0["eff_pv"] == 1.0)) and bool(_np.allclose(e0["eff_vip"], 0.15, atol=1e-7))
         and float(e1["eff_pv"][14, 0, 0]) < 0.75,
         "eff_pv after burst %.3f" % float(e1["eff_pv"][14, 0, 0]))
    # ST2 md_route_spike_readout: per-trial MD rate and burstiness drawn independently; planted per-spike efficacy
    # VIP +0.2 and PV -0.3 on burst spikes, E gain = f(MD2 rate) only. Bars: gain beta_rate >= 0.5 with CI > 0 and
    # |beta_burst| <= 0.15; VIP beta_burst >= 0.3 with CI > 0; PV beta_burst <= -0.3 with CI < 0.
    # [RE-PLANTED 2026-09-29 21:15, bars unchanged + one added before the run: paired VIP - gain contrast CI > 0.]
    # Doublets now at 10 ms (the first plant used 4 ms, below ZCAN's 8 ms MD ISI floor, so it could never catch the
    # zero-inflated 10 ms regressor); the regressor is the central rate-corrected burst_index at 20 ms.
    rg = _np.random.default_rng(11)
    T2, S2, B2, n1, n2 = 40, 10, 240, 20, 20
    rate = rg.uniform(4, 14, B2); pb = rg.uniform(0, 0.8, B2)
    spk = _np.zeros((T2 * S2, B2, n1 + n2), _np.uint8)
    for b in range(B2):
        for c in range(n1 + n2):
            n = rg.poisson(rate[b] * T2 * S2 / 500.0)
            k = 0
            while k < n:
                t = int(rg.integers(0, T2 * S2 - 3))
                if rg.random() < pb[b] and k + 1 < n:
                    spk[t, b, c] = 1; spk[min(t + 5, T2 * S2 - 1), b, c] = 1; k += 2   # 10 ms doublet, above ZCAN's 8 ms floor
                else:
                    spk[t, b, c] = 1; k += 1
    bsk = (spk > 0) & (_burst_stats_module()._sliding_prior(spk.astype(_np.int32), 10) > 0)   # 20 ms, as the estimator
    ev = (0.2 + 0.2 * bsk[:, :, n1:] + 0.02 * rg.standard_normal((T2 * S2, B2, n2))).astype(_np.float32)
    ep_ = (0.8 - 0.3 * bsk[:, :, :n1] + 0.02 * rg.standard_normal((T2 * S2, B2, n1))).astype(_np.float32)
    gE = (0.5 + 0.02 * rate[None, :, None] + 0.01 * rg.standard_normal((T2, B2, 30))).astype(_np.float32)
    rs = md_route_spike_readout(spk, n1, gE, ep_, ev, substeps=S2, fs=500.0, win_frames=10, step_frames=10, n_boot=100)
    gq, vq, pq = rs["gain_E"], rs["drive_vip"], rs["drive_pv"]
    cvg = rs["contrast_burst_vip_minus_gain"]["ci"]
    _chk("ST2 route spike readout",
         gq["beta_rate"] >= 0.5 and gq["ci_rate"][0] > 0 and abs(gq["beta_burst"]) <= 0.15
         and vq["beta_burst"] >= 0.3 and vq["ci_burst"][0] > 0 and pq["beta_burst"] <= -0.3 and pq["ci_burst"][1] < 0
         and cvg[0] > 0,
         "gain rate %.2f burst %.2f | vip burst %.2f [%.2f,%.2f] | pv burst %.2f"
         % (gq["beta_rate"], gq["beta_burst"], vq["beta_burst"], vq["ci_burst"][0], vq["ci_burst"][1], pq["beta_burst"]))
    # ST3 fig2_route_rate_effects: arm g = 0.6 x intact rates (pure gain), arm d = intact - 3 Hz (pure offset).
    # Bars: g median a in [0.5, 0.7] and median |b| <= 1 Hz; d median a in [0.9, 1.1] and median b in [-3.7, -2.3].
    F3, N3, C3 = 20, 400, 30
    lab3 = _np.repeat(_np.arange(4), N3 // 4); ctx3 = lab3 // 2
    base3 = rg.uniform(6, 30, (4, 2, C3))                            # label x window x cell, Hz
    rate_t = _np.zeros((F3, N3, C3))
    for w in range(2):
        rate_t[w * 10:(w + 1) * 10] = base3[lab3, w][None]
    noise = 1 + 0.02 * rg.standard_normal((F3, N3, C3))
    cnt3 = {"intact": rate_t * 0.02 * noise, "g": 0.6 * rate_t * 0.02 * noise, "d": (rate_t - 3.0) * 0.02 * noise}
    rr = fig2_route_rate_effects(cnt3, lab3, ctx3, {"X": _np.arange(C3)}, {"w0": (0, 10), "w1": (10, 20)}, frame_s=0.02)
    ga, gb = _np.nanmedian(rr["fit"]["g"]["X"]["a"]), _np.nanmedian(_np.abs(rr["fit"]["g"]["X"]["b"]))
    da, db = _np.nanmedian(rr["fit"]["d"]["X"]["a"]), _np.nanmedian(rr["fit"]["d"]["X"]["b"])
    _chk("ST3 gain vs offset fit", 0.5 <= ga <= 0.7 and gb <= 1.0 and 0.9 <= da <= 1.1 and -3.7 <= db <= -2.3,
         "gain a %.2f |b| %.2f | offset a %.2f b %.2f" % (ga, gb, da, db))
    # ST4 fig2_route_interaction: context code amplitude intact 1.0, gain_rest 0.6, drive_off 0.8, both 0.4 (additive)
    # or 0.1 (superlinear). Bars: additive -> ctx_hold interaction 95% CI contains 0; superlinear -> CI entirely < 0.
    T4, B4, N4 = 12, 400, 50
    y4 = _np.repeat([0, 1], B4 // 2); lab4 = 2 * y4 + rg.integers(0, 2, B4)
    v4 = rg.standard_normal(N4); v4 /= _np.linalg.norm(v4)
    Wr4 = rg.standard_normal((4, N4))
    noise4 = rg.standard_normal((T4, B4, N4))

    def _mk(amp):
        return noise4 + amp * (2 * y4 - 1)[None, :, None] * v4[None, None, :]
    for tag, amp_both, want0 in (("additive", 0.4, True), ("superlinear", 0.1, False)):
        pf = {"intact": _mk(1.0), "gain_rest": _mk(0.6), "drive_off": _mk(0.8), "gain_rest_drive_off": _mk(amp_both)}
        ri = fig2_route_interaction(pf, lab4, y4, Wr4, late=(0, 6), choice=(6, 12), n_boot=300)
        ci = ri["readouts"]["ctx_hold"]["ci_interaction"]
        good = (ci[0] <= 0 <= ci[1]) if want0 else (ci[1] < 0)
        _chk("ST4 interaction %s" % tag, good, "interaction %.3f CI [%.3f, %.3f]"
             % (ri["readouts"]["ctx_hold"]["interaction"], ci[0], ci[1]))
    # ST5 (added 2026-09-29 21:30, bars fixed before its first run): the new ppc_excess in md_locking_sliding is
    # count-robust. On synth_broadband_delay_dump(gain 0.3), thinning to 25% of spikes moves mean ppc_excess by
    # <= 35% of its full-count value, and the full-count ppc_excess is > 0. (The MRL excess is printed for comparison.)
    _zw = synth_broadband_delay_dump(delay_ms=0.0, n_units=30, n_trials=100, gain=0.3, seed=7)
    _l1 = md_locking_sliding(_zw, band="beta", n_trials=100)
    _lt = md_locking_sliding(_zw, band="beta", n_trials=100, thin_p=0.25)
    _p1, _pt = float(_np.nanmean(_l1["ppc_excess"])), float(_np.nanmean(_lt["ppc_excess"]))
    _m1, _mt = float(_np.nanmean(_l1["excess"])), float(_np.nanmean(_lt["excess"]))
    _chk("ST5 PPC excess count-robust", _p1 > 0 and abs(_pt - _p1) <= 0.35 * abs(_p1),
         "ppc %.5f -> %.5f at 25%% spikes | MRL %.4f -> %.4f" % (_p1, _pt, _m1, _mt))
    # ST6 (bars fixed before its first run): cv_logreg_acc reads ~chance on pure noise and > 0.8 on a planted context.
    _Xn = rg.standard_normal((200, 40)); _yn = _np.repeat([0, 1], 100)
    _Xs = _Xn.copy(); _Xs[:, 0] += 2.0 * (2 * _yn - 1)
    _an, _as = cv_logreg_acc(_Xn, _yn), cv_logreg_acc(_Xs, _yn)
    _chk("ST6 CV decode port", 0.35 <= _an <= 0.65 and _as >= 0.8, "noise %.3f | planted %.3f" % (_an, _as))
    # ---- DI1-DI3 celltype_directed_psi, added 2026-09-29 night; bars fixed before the first run ----
    # Beta-band (13-30 Hz) source s at fs 500. Populations: x = s(t+10); y = s(t+5) (x leads y by 5 samples = 10 ms);
    # w = s(t+15) (w leads x by 10 ms); z independent beta noise; each + white noise. Two condition groups carry an
    # identical-across-trials evoked bump in x at sample 100/200 and in z 10 samples later: condition-mean removal must
    # erase that lag. DI1 bars: (x,y) beta sig, psi > 0, lead_ms in [5, 15]; (w,x) ... ordered pair (x,w): beta sig,
    # psi < 0, lead_ms in [-15, -5]; (x,z), (y,z), (w,z): no band sig. DI2: theta is None in a 100-sample window
    # (0.2 s < 2 cycles of 4 Hz), beta is measured. DI3: P_ref = same with y replaced by independent noise ->
    # (x,y) beta diff_ci > 0; (x,z) beta diff_ci contains 0.
    rg7 = _np.random.default_rng(7)
    Td, Nd, fsd = 400, 240, 500.0

    def _beta(n, T):
        Wn = _np.fft.rfft(rg7.standard_normal((T + 40, n)), axis=0)
        ff = _np.fft.rfftfreq(T + 40, 1 / fsd)
        Wn[(ff < 13) | (ff >= 30)] = 0
        s = _np.fft.irfft(Wn, n=T + 40, axis=0)
        return s / s.std()
    sd_ = _beta(Nd, Td)
    grp7 = _np.repeat([0, 1], Nd // 2)
    ev = _np.zeros((Td + 40, 2))
    tt = _np.arange(Td + 40)
    for gi, c in enumerate((100, 200)):
        ev[:, gi] = 3.0 * _np.exp(-0.5 * ((tt - c) / 8.0) ** 2)
    evx = ev[:Td][:, grp7]
    evz = _np.roll(ev, 10, axis=0)[:Td][:, grp7]

    def _pop7(coupled=True):
        x = sd_[10:10 + Td] + 0.6 * rg7.standard_normal((Td, Nd)) + evx
        y = (sd_[5:5 + Td] if coupled else _beta(Nd, Td)[:Td]) + 0.6 * rg7.standard_normal((Td, Nd))
        w = sd_[15:15 + Td] + 0.6 * rg7.standard_normal((Td, Nd))
        zz_ = _beta(Nd, Td)[:Td] + 0.6 * rg7.standard_normal((Td, Nd)) + evz
        return _np.stack([x, y, w, zz_], axis=-1)
    P7 = _pop7(True)
    d7 = celltype_directed_psi(P7, ["x", "y", "w", "z"], {"long": (0, Td), "short": (0, 100)}, fsd, groups=grp7,
                               n_null=200, rng_seed=3)
    b7 = d7["windows"]["long"]["beta"]
    anyz = [bool(v["x|z"]["sig"] or v["y|z"]["sig"] or v["w|z"]["sig"])
            for v in d7["windows"]["long"].values() if v is not None]
    _chk("DI1 PSI planted leads + evoked removal",
         b7["x|y"]["sig"] and b7["x|y"]["psi"] > 0 and 5 <= b7["x|y"]["lead_ms"] <= 15
         and b7["x|w"]["sig"] and b7["x|w"]["psi"] < 0 and -15 <= b7["x|w"]["lead_ms"] <= -5 and not any(anyz),
         "x>y z %.1f lead %.1f ms | x|w z %.1f lead %.1f ms | spurious z-pairs %s"
         % (b7["x|y"]["z"], b7["x|y"]["lead_ms"], b7["x|w"]["z"], b7["x|w"]["lead_ms"], anyz))
    s7 = d7["windows"]["short"]
    _chk("DI2 PSI min-cycles gate", s7["theta"] is None and s7["beta"] is not None,
         "short theta %s, beta measured %s" % (s7["theta"], s7["beta"] is not None))
    d7c = celltype_directed_psi(P7, ["x", "y", "w", "z"], {"long": (0, Td)}, fsd, groups=grp7, n_null=0,
                                P_ref=_pop7(False), n_boot=200, rng_seed=3)
    c7 = d7c["windows"]["long"]["beta"]
    _chk("DI3 PSI paired arm contrast", c7["x|y"]["diff_ci"][0] > 0 and c7["x|z"]["diff_ci"][0] <= 0 <= c7["x|z"]["diff_ci"][1],
         "x|y diff %.3f [%.3f, %.3f] | x|z diff CI [%.3f, %.3f]" % (c7["x|y"]["diff"], c7["x|y"]["diff_ci"][0],
                                                                   c7["x|y"]["diff_ci"][1], c7["x|z"]["diff_ci"][0],
                                                                   c7["x|z"]["diff_ci"][1]))
    # ---- SR1 / GP1 added 2026-09-30 (v3 blocks); bars fixed before the first run ----
    # SR1 fig2_same_rate_dynamics: arm A = AR(1) with phi 0.95 (tau 39.0 ms at 2 ms), arm B phi 0.80 (tau 8.96 ms), each
    # + white noise; MD2 rates A ~ U(5, 15), B ~ U(8, 18). Bars: tau_1e within 20 % of the plant in both arms, A's CI
    # above B's; matched MD2 means within 5 % of each other while the raw means differ by > 20 %.
    # [FIRST RUN FAILED 2026-09-30: tau A 30.5 vs plant 39.0 (-22 %), B 8.2 vs 9.0; cause = per-trial demeaning over a
    #  300-sample window biases the ACF down. Estimator fixed (condition mean only); bars unchanged; this is SR1b.]
    rs1 = _np.random.default_rng(5)
    Ts, Ns = 300, 400

    def _ar(phi):
        x = _np.zeros((Ts, Ns))
        e = rs1.standard_normal((Ts, Ns))
        for t in range(1, Ts):
            x[t] = phi * x[t - 1] + e[t]
        return x + 1.0 * rs1.standard_normal((Ts, Ns)) + 20.0
    mdr = {"intact": rs1.uniform(5, 15, Ns), "gain_rest": rs1.uniform(8, 18, Ns)}
    srr = fig2_same_rate_dynamics({"intact": _ar(0.95), "gain_rest": _ar(0.80)}, mdr, (0, Ts), 500.0,
                                  _np.zeros(Ns, int), arms=("intact", "gain_rest"), n_boot=100)
    sa, sb = srr["arms"]["intact"], srr["arms"]["gain_rest"]
    ta_, tb_ = -2.0 / _np.log(0.95), -2.0 / _np.log(0.80)
    _chk("SR1 same-rate timescale",
         abs(sa["tau_1e_ms"] - ta_) <= 0.2 * ta_ and abs(sb["tau_1e_ms"] - tb_) <= 0.2 * tb_
         and sa["tau_fit_ci"][0] > sb["tau_fit_ci"][1]   # CI now bootstraps the exp + floor fit (2026-09-30)
         and abs(sa["md2_rate_matched"] - sb["md2_rate_matched"]) <= 0.05 * sa["md2_rate_matched"]
         and abs(sa["md2_rate_all"] - sb["md2_rate_all"]) > 0.2 * sa["md2_rate_all"],
         "tau A %.1f (plant %.1f) B %.1f (plant %.1f) | MD2 matched %.2f vs %.2f (raw %.2f vs %.2f)"
         % (sa["tau_1e_ms"], ta_, sb["tau_1e_ms"], tb_, sa["md2_rate_matched"], sb["md2_rate_matched"],
            sa["md2_rate_all"], sb["md2_rate_all"]))
    # GP1 gain_pick_by_cell: 200 cells with preference p ~ N(0,1) in the reference arm's counts; planted gain
    # 0.5 + 0.03 p (context 0) vs 0.5 - 0.03 p (context 1) + noise -> rho > 0.3, p_perm < 0.05, aligned_top > 0.8.
    # Null plant (gain independent of p) -> p_perm > 0.05 and aligned_top within its null p95.
    Fg, Ng, Cg = 10, 400, 200
    cg = _np.repeat([0, 1], Ng // 2)
    pc = rs1.standard_normal(Cg)
    lam = _np.clip(3.0 + 1.0 * pc[None, :] * _np.where(cg == 0, 1, -1)[:, None], 0.2, None)
    cref = rs1.poisson(_np.broadcast_to(lam[None] / Fg, (Fg, Ng, Cg))).astype(_np.uint8)
    for tag, amp_, want in (("planted", 0.03, True), ("null", 0.0, False)):
        Gg = (0.5 + amp_ * pc[None, None, :] * _np.where(cg == 0, 1, -1)[None, :, None]
              + 0.02 * rs1.standard_normal((Fg, Ng, Cg))).astype(_np.float32)
        gp = gain_pick_by_cell(Gg, cref, cg, (0, Fg), Cg, n_perm=200, n_boot=200)
        good = ((gp["rho"] > 0.3 and gp["p_perm"] < 0.05 and gp["aligned_top"] > 0.8) if want else
                (gp["p_perm"] > 0.05 and gp["aligned_top"] <= gp["aligned_null_p95"]))
        _chk("GP1 gain pick %s" % tag, good, "rho %.3f p %.3f aligned %.2f (null p95 %.2f)"
             % (gp["rho"], gp["p_perm"], gp["aligned_top"], gp["aligned_null_p95"]))
    # ---- DL1 / LS1 / SR2 added 2026-09-30 (v3b); bars fixed before the first run ----
    # DL1 celltype_directed_lag on BROADBAND signals (AR(1) phi 0.9 source; the model has no rhythm): x = s(t+10),
    # y = s(t+5) (x leads y 10 ms), w = s(t+15) (w leads x 10 ms), z independent; + white noise. Bars: (x,y) sig, D > 0,
    # peak_lag in [6, 14] ms; (x,w) sig, D < 0, peak_lag in [-14, -6] ms; no pair with z sig. DL2: P_ref with y
    # independent -> (x,y) diff_ci > 0 and (x,z) diff_ci contains 0.
    rl1 = _np.random.default_rng(17)
    Tl, Nl = 300, 200

    def _ar9(n, T):
        x = _np.zeros((T + 40, n))
        e = rl1.standard_normal((T + 40, n))
        for t in range(1, T + 40):
            x[t] = 0.9 * x[t - 1] + e[t]
        return x / x.std()
    sl = _ar9(Nl, Tl)

    def _popl(coupled=True):
        x = sl[10:10 + Tl] + 0.5 * rl1.standard_normal((Tl, Nl))
        y = (sl[5:5 + Tl] if coupled else _ar9(Nl, Tl)[:Tl]) + 0.5 * rl1.standard_normal((Tl, Nl))
        w = sl[15:15 + Tl] + 0.5 * rl1.standard_normal((Tl, Nl))
        zz_ = _ar9(Nl, Tl)[:Tl] + 0.5 * rl1.standard_normal((Tl, Nl))
        return _np.stack([x, y, w, zz_], axis=-1)
    Pl = _popl(True)
    dl = celltype_directed_lag(Pl, ["x", "y", "w", "z"], {"all": (0, Tl)}, 500.0, n_null=200, rng_seed=3)["windows"]["all"]
    zs = [dl[k]["sig"] for k in ("x|z", "y|z", "w|z")]
    _chk("DL1 time-lag planted leads",
         dl["x|y"]["sig"] and dl["x|y"]["D"] > 0 and 6 <= dl["x|y"]["peak_lag_ms"] <= 14
         and dl["x|w"]["sig"] and dl["x|w"]["D"] < 0 and -14 <= dl["x|w"]["peak_lag_ms"] <= -6 and not any(zs),
         "x|y z %.1f lag %.1f | x|w z %.1f lag %.1f | z-pairs sig %s" % (dl["x|y"]["z"], dl["x|y"]["peak_lag_ms"],
                                                                        dl["x|w"]["z"], dl["x|w"]["peak_lag_ms"], zs))
    dl2 = celltype_directed_lag(Pl, ["x", "y", "w", "z"], {"all": (0, Tl)}, 500.0, n_null=0, P_ref=_popl(False),
                                rng_seed=3)["windows"]["all"]
    _chk("DL2 time-lag arm contrast", dl2["x|y"]["diff_ci"][0] > 0 and dl2["x|z"]["diff_ci"][0] <= 0 <= dl2["x|z"]["diff_ci"][1],
         "x|y diff CI [%.3f, %.3f] | x|z [%.3f, %.3f]" % (*dl2["x|y"]["diff_ci"], *dl2["x|z"]["diff_ci"]))
    # LS1 gain_level_shape: 200 E cells, context shape patterns p0, p1 (independent), per-trial noise, level +0.02 in
    # context 1; readout W to targets 0,1 larger on cells with p0 > p1. Bars (planted): shape_rule pass, k=2 ARI vs
    # context > 0.9, meaning rho > 0.3 with p < 0.05, level difference (ctx1 - ctx0) in [0.015, 0.025]. Null plant (same
    # pattern in both contexts): shape_rule does NOT pass.
    Fs, Ns_, Cs_ = 20, 400, 200
    cs = _np.repeat([0, 1], Ns_ // 2)
    ls_ = cs.copy()
    ls_[:Ns_ // 4] = 1; ls_[Ns_ // 4:Ns_ // 2] = 0; ls_[Ns_ // 2:3 * Ns_ // 4] = 2; ls_[3 * Ns_ // 4:] = 3
    p0, p1 = 0.05 * rl1.standard_normal(Cs_), 0.05 * rl1.standard_normal(Cs_)
    Wro = _np.abs(rl1.standard_normal((4, Cs_))) * 0.1
    Wro[[0, 1]] += 0.5 * _np.clip(p0 - p1, 0, None)[None] / 0.05
    Wro[[2, 3]] += 0.5 * _np.clip(p1 - p0, 0, None)[None] / 0.05
    for tag, same_ in (("planted", False), ("null", True)):
        pat = _np.where(cs[:, None] == 0, p0[None], (p0 if same_ else p1)[None])
        Gs = (0.5 + 0.02 * cs[None, :, None] + pat[None] + 0.03 * rl1.standard_normal((Fs, Ns_, Cs_))).astype(_np.float32)
        lso, _ = gain_level_shape(Gs, cs, ls_, Wro, (10, 20), Cs_, n_perm=200, n_boot=100)
        sr_ = lso["shape_rule"]
        dlev = lso["level_window_ctx"]["1"] - lso["level_window_ctx"]["0"]
        if not same_:
            good = (sr_["pass"] and lso["kmeans"]["2"]["ari_vs_context"] > 0.9 and lso["meaning"]["rho_shape_vs_readout_pref"] > 0.3
                    and lso["meaning"]["p_perm"] < 0.05 and 0.015 <= dlev <= 0.025)
        else:
            good = not sr_["pass"]
        _chk("LS1 level/shape %s" % tag, good, "rule %s (p %.3f, ratio %.1f) | ARI %.2f | meaning rho %.2f | dlevel %.4f"
             % (sr_["pass"], sr_["p_perm"], sr_["ratio_to_within"] or _np.nan, lso["kmeans"]["2"]["ari_vs_context"],
                lso["meaning"]["rho_shape_vs_readout_pref"], dlev))
    # SR2 fig2_same_rate_dynamics with a trial-level offset (per-trial DC, sd 2 x the process sd): AR(1) phi 0.9 (tau
    # 18.98 ms at 2 ms). Bars: tau_fit within 20 % of the plant and the fitted floor > 0.1.
    xs2 = _ar(0.9)
    xs2 = xs2 + 2.0 * xs2.std() * rs1.standard_normal((1, Ns))
    sr2 = fig2_same_rate_dynamics({"intact": xs2, "gain_rest": _ar(0.9)}, mdr, (0, Ts), 500.0, _np.zeros(Ns, int),
                                  arms=("intact", "gain_rest"), n_boot=50)["arms"]["intact"]
    t2 = -2.0 / _np.log(0.9)
    _chk("SR2 timescale with trial offsets", abs(sr2["tau_fit_ms"] - t2) <= 0.2 * t2 and sr2["fit_floor"] > 0.1,
         "tau_fit %.1f (plant %.1f) floor %.2f | tau_1e %.1f" % (sr2["tau_fit_ms"], t2, sr2["fit_floor"], sr2["tau_1e_ms"]))
    if verbose:
        for row in rows:
            print("  [FIG2-SELFTEST] %-28s %-4s %s" % (row[0], row[2], row[1]))
    return ok[0], rows


# ============================================================================================
# DBS READ MAP (device-legal reads, 2026-10-01)
# ============================================================================================
# WHY THIS EXISTS. The closed-loop DBS study needs a set of READS that a two-contact device could actually
# compute while stimulating, plus the statistics that decide which read is admissible. Hard constraints
# (binding, from CLAUDE.md RULE -1 and the DBS chat):
#   - NO task timing is ever used. Windows are fixed-length and slide over a continuous record.
#   - Two contacts only: MD multi-unit spikes ([T, 32] or summed [T], 2 ms bins) and ONE PFC field ([T], 500 Hz).
#   - After every stimulation pulse the pulse sample and the next one (4 ms) are BLANKED. A read may use only
#     unblanked samples. At 125 Hz pulsing (period 4 samples) that removes 50 % of the samples, which is why
#     the spectral reads need a gap-tolerant estimator.
#   - The biomarker should be COUPLING and RELIABILITY, not power; power and rate are returned so the claim can
#     be tested against them (rate_matched_excess), not assumed.
# This section reuses `_bandpass_phase` (above) for the band phase and `separation_auc` for the AUC; everything
# else is new. Nothing above this banner was edited. Self-test: `dbs_read_map_selftest()`, or
# `python interaction_measures.py --dbs-readmap`.
#
# SPECTRAL METHOD CHOSEN: linear gap interpolation + Hann periodogram/Welch (`interp_welch_psd`), NOT masked
# Lomb-Scargle. Measured on a 10 Hz + 25 Hz sinusoid pair at 125 Hz / 4 ms blanking (selftest T2): both recover
# the alpha and beta relative power within a few percent, but Lomb-Scargle puts a spurious alias at 125 - f
# (115 Hz and 100 Hz, 50 % of the true peak power, skirt 8.5 % at 98.5 Hz) because the 2-of-4 sampling pattern has
# a spectral-window sidelobe of 0.71 x the main lobe at 125 Hz. Interpolation leaves no alias (< 0.1 % of the
# peak). KNOWN LIMIT, reported not hidden: interpolation across the 4 ms gaps attenuates a 45/60/75 Hz sinusoid to
# 73/62/52 % of its power, and biases relative power by up to 20 % at gamma for a 1/f^2 field, so the gamma power
# read is biased LOW under 50 % blanking. Theta/alpha/beta relative power on a 1/f-1/f^2 field is within 10 %.
# Cubic-spline filling was tried and rejected: better on a pure gamma sinusoid, but it over-shoots on noisy
# fields (theta -14 to -28 %, gamma +30 to +44 %).

DBS_BANDS = {"theta": (4.0, 8.0), "alpha": (8.0, 14.0), "beta": (15.0, 30.0), "gamma": (30.0, 80.0)}
DBS_TOTAL_BAND = (2.0, 80.0)          # relative power = band power / power in [2, 80) Hz
DBS_SLOPE_RANGE = (2.0, 40.0)         # aperiodic slope fit range, Hz


def blank_mask_from_pulses(pulse_idx, n, blank=2):
    """Boolean [n] mask, True where the device is blanked: the pulse sample and the next `blank` - 1 samples.
    blank=2 at 2 ms samples is the 4 ms blank (pulse substep plus the next). Indices outside [0, n) are ignored."""
    import numpy as _np
    m = _np.zeros(int(n), dtype=bool)
    p = _np.asarray(pulse_idx).astype(_np.int64).ravel()
    for k in range(int(blank)):
        q = p + k
        q = q[(q >= 0) & (q < n)]
        m[q] = True
    return m


def gapfill_linear(x, blank):
    """x with every blanked sample replaced by linear interpolation between the nearest unblanked samples (constant
    extension at the record edges). Blanked values of x are never read, so they may hold anything, including a huge
    stimulus artefact."""
    import numpy as _np
    x = _np.asarray(x, float).ravel()
    blank = _np.asarray(blank, bool).ravel()
    good = _np.nonzero(~blank)[0]
    if good.size < 2:
        raise ValueError("gapfill_linear needs at least 2 unblanked samples, got %d" % good.size)
    return _np.interp(_np.arange(x.size), good, x[good])


def interp_welch_psd(x, blank, fs=500.0, nperseg=None, noverlap=None):
    """CHOSEN gap-tolerant spectrum: linear gap fill, then Hann-windowed Welch. nperseg=None uses the whole record as
    one Hann periodogram (df = fs / n, the right choice for a single 1 s window); with nperseg given and noverlap
    None the overlap is nperseg // 2. Returns (freqs_hz, one-sided PSD in field_units^2 / Hz)."""
    import numpy as _np
    from scipy.signal import welch
    y = gapfill_linear(x, blank)
    n = y.size
    nps = n if nperseg is None else min(int(nperseg), n)
    nov = 0 if (nperseg is None and noverlap is None) else (nps // 2 if noverlap is None else int(noverlap))
    f, P = welch(y, fs=fs, window="hann", nperseg=nps, noverlap=nov, detrend="constant")
    return f, P


def masked_lombscargle_psd(x, blank, fs=500.0, freqs=None, nperseg=None, step=None):
    """The REJECTED alternative, kept so the comparison in the self-test is reproducible: Lomb-Scargle on the unblanked
    samples only (scipy.signal.lombscargle), Hann-tapered, segment-averaged. Scaled to a one-sided PSD so that white
    noise of variance s^2 reads 2 s^2 / fs. Its spectral window at 125 Hz / 50 % blanking has a 0.71-amplitude
    sidelobe at 125 Hz, so it creates aliases at 125 - f. Do not use it for a read; use interp_welch_psd."""
    import numpy as _np
    from scipy.signal import lombscargle, get_window
    x = _np.asarray(x, float).ravel()
    blank = _np.asarray(blank, bool).ravel()
    n = x.size
    seg = n if nperseg is None else min(int(nperseg), n)
    hop = seg if nperseg is None else (seg // 2 if step is None else int(step))
    if freqs is None:
        freqs = _np.arange(1.0, 100.01, 0.5)
    freqs = _np.asarray(freqs, float)
    hfull = get_window("hann", seg, fftbins=False)
    acc = []
    for a in range(0, n - seg + 1, max(1, hop)):
        gm = ~blank[a:a + seg]
        if gm.sum() < 8:
            continue
        t = _np.arange(seg)[gm] / fs
        h = hfull[gm]
        xs = x[a:a + seg][gm]
        xs = xs - _np.sum(xs * h) / _np.sum(h)
        P = lombscargle(t, xs * h, 2.0 * _np.pi * freqs, precenter=False, normalize=False)
        acc.append(P / _np.mean(h ** 2) * (2.0 / fs))
    if not acc:
        return freqs, _np.full(freqs.shape, _np.nan)
    return freqs, _np.mean(acc, axis=0)


def gap_tolerant_psd(x, blank, fs=500.0, method="interp", **kw):
    """Dispatcher: method 'interp' (chosen) or 'ls' (rejected, diagnostic only). Returns (freqs, psd)."""
    if method == "interp":
        return interp_welch_psd(x, blank, fs=fs, **kw)
    if method == "ls":
        return masked_lombscargle_psd(x, blank, fs=fs, **kw)
    raise ValueError("method must be 'interp' or 'ls', got %r" % (method,))


def band_powers(f, P, bands=None, total=DBS_TOTAL_BAND):
    """Band power from a PSD: sum of P * df over lo <= f < hi. Returns {'abs': {band: power}, 'rel': {band: power /
    total power in [total)}, 'total': float}. Relative power is the quantity that cancels field gain."""
    import numpy as _np
    bands = DBS_BANDS if bands is None else bands
    f = _np.asarray(f, float); P = _np.asarray(P, float)
    df = float(_np.median(_np.diff(f)))
    tot = float(P[(f >= total[0]) & (f < total[1])].sum() * df)
    ab = {k: float(P[(f >= lo) & (f < hi)].sum() * df) for k, (lo, hi) in bands.items()}
    rl = {k: (v / tot if tot > 0 else float("nan")) for k, v in ab.items()}
    return {"abs": ab, "rel": rl, "total": tot}


def aperiodic_slope(f, P, lo=DBS_SLOPE_RANGE[0], hi=DBS_SLOPE_RANGE[1]):
    """Aperiodic slope: regression slope of log10 PSD on log10 f over [lo, hi] Hz (negative for a 1/f^a field, slope =
    -a). Two-pass fit: the second pass drops bins whose first-pass residual is above the 75th percentile, so a
    narrow oscillation peak does not tilt the line. A raw periodogram bin is log-chi2 noisy, so this is a coarse read
    on a single 1 s window."""
    import numpy as _np
    f = _np.asarray(f, float); P = _np.asarray(P, float)
    s = (f >= lo) & (f <= hi) & (P > 0) & _np.isfinite(P)
    if s.sum() < 6:
        return float("nan")
    A = _np.column_stack([_np.log10(f[s]), _np.ones(int(s.sum()))])
    y = _np.log10(P[s])
    coef = _np.linalg.lstsq(A, y, rcond=None)[0]
    res = y - A @ coef
    keep = res <= _np.percentile(res, 75)
    if keep.sum() >= 5:
        coef = _np.linalg.lstsq(A[keep], y[keep], rcond=None)[0]
    return float(coef[0])


def _dbs_ppc_vs_circshift(c, zz, lmin):
    """Weighted cross-bin pairwise phase consistency (Vinck 2010) of spike counts `c` (one entry per UNBLANKED sample)
    against unit phasors `zz` at the same samples, and the expectation of the same statistic under circular shifts of
    the spike train by L unblanked samples, lmin <= L <= m - lmin, averaged over ALL such lags (deterministic, no RNG).

    PPC = (|sum_j c_j z_j|^2 - sum_j c_j^2) / (N^2 - sum_j c_j^2), N = sum c. Pairs inside the same 2 ms bin are
    excluded (they share one phase estimate by construction, which would inflate PPC for a bursty train). Shifting the
    counts leaves N and sum c^2 unchanged, so only |S(L)|^2 changes, S(L) = sum_j c[j - L] z[j], and all lags come from
    one FFT cross-correlation. CAVEAT: for a perfectly periodic field a circular shift only rotates the preferred
    phase, so excess = 0 there; the null removes locking only to the extent the field phase decorrelates over the
    shift (true for a physiological oscillation with a finite coherence time)."""
    import numpy as _np
    c = _np.asarray(c, float); zz = _np.asarray(zz)
    m = c.size
    N = float(c.sum()); s2 = float((c * c).sum())
    lmin = max(1, int(lmin))
    if N * N <= s2 or N < 3 or (m - 2 * lmin + 1) < 8:       # fewer than 8 admissible lags: no usable null
        return float("nan"), float("nan")
    den = N * N - s2
    real = (abs((c * zz).sum()) ** 2 - s2) / den
    r = _np.fft.ifft(_np.fft.fft(zz) * _np.conj(_np.fft.fft(c)))
    lags = _np.arange(lmin, m - lmin + 1)
    nul = (float(_np.mean(_np.abs(r[lags]) ** 2)) - s2) / den
    return float(real), float(nul)


def device_window_reads(mua, field, blank, win=500, step=250, fs=500.0, bands=None, spec_method="interp",
                        nperseg=None, bin_ms=20.0, min_good_frac=0.25, min_spikes=15, null_cycles=1.5,
                        slope_lag_bins=0, md_field=None):
    """Per-window sensor validation over a continuous record, with no task timing.
    The legacy MUA-to-PFC path is validation only under the two-field sensing rule.

    Inputs: `mua` [T, n_units] or [T] spike counts per 2 ms bin (MD multi-unit), `field` [T] float (PFC field, fs Hz),
    `blank` [T] bool (True = blanked; see blank_mask_from_pulses). `win` and `step` are in SAMPLES (500 / 250 =
    1 s windows every 0.5 s at 500 Hz). Spikes and field samples in blanked bins are never used.

    Features per window (all NaN if fewer than `min_good_frac` of the window is unblanked):
      mua_rate         pooled MD spikes / s over unblanked samples (sum across units, NOT per unit)
      fano             spike-count dispersion over `bin_ms` (20 ms) bins, exposure-corrected so unequal numbers of
                       unblanked samples per bin do not inflate it (Pearson dispersion; Poisson = 1)
      relpow_<band>    field power in theta 4-8, alpha 8-14, beta 15-30, gamma 30-80 Hz / power in [2, 80), from the
                       gap-tolerant spectrum (default linear fill + Hann periodogram; see the SPECTRAL METHOD note;
                       gamma is biased low under 50 % blanking)
      aperiodic_slope  log-log slope of the PSD over 2-40 Hz
      ppc_excess_<b>   MD spike to field-phase PPC in band b minus its circular-shift null, unblanked samples only.
                       Phase = band-passed (3rd-order Butterworth, zero-phase) gap-filled field. A causal device
                       would filter forward only; that adds a near-constant phase offset, which PPC does not see.
                       ppc_raw_<b> and the null are returned in the table as diagnostics.
      md_field_slope   cov(field, MUA rate) / var(MUA rate) on the `bin_ms` grid (field per Hz of MD rate), lag 0 unless
                       slope_lag_bins > 0 (then the field LAGS the rate by that many bins, MD leading PFC)
      md_field_r       the correlation coefficient of the same regression (gain-free)
      ratio_<band>     ABSOLUTE field band power (variance in the band, field^2) / mua_rate
    Families (what the biomarker claim is about): coupling = ppc_excess_* + md_field_slope; reliability = fano +
    md_field_r (within-window consistency of the MD signal and of the MD-to-field link; the stimulus-locked
    reliability read is pulse_locked_reliability); power = relpow_* + aperiodic_slope; rate = mua_rate; ratio = ratio_*.

    Optional `md_field` selects TWO-FIELD validation only: pooled MD current proxy and PFC field, without MUA.
    Each completed past-only window is gap-filled and analyzed independently; no samples after its end are read.
    Returned t_end is the earliest decision time. Window-local phase estimates may use acausal filtering within
    the completed window, so these are delayed rolling summaries, not instantaneous causal phase estimates.
    Input accessibility alone does not certify a biologically realistic implant signal or an online controller.

    Returns dict: t_center (sample index of each window centre), t_ms, n_good, table {name: array[n_win]}, names
    (feature names, family order), X [n_win, n_feat] in `names` order, families {family: [names]}, meta."""
    import numpy as _np
    bands = DBS_BANDS if bands is None else bands
    field = _np.asarray(field, float).ravel()
    T = field.size
    if md_field is not None:
        from scipy.signal import coherence
        md_field = _np.asarray(md_field, float).ravel()
        blank = _np.asarray(blank, bool).ravel()
        if md_field.size != T or blank.size != T or not 0 < win <= T or step <= 0:
            raise ValueError("two-field reads need matched arrays and positive valid window/step")
        if spec_method != "interp":
            raise ValueError("two-field reads use the validated window-local interpolation method")
        starts = _np.arange(0, T - win + 1, int(step))
        names = ["field_r"] + [family + "_" + b for family in ("phasecoh_ff", "ampcoh_ff", "md_relpow", "pfc_relpow") for b in bands]
        rows = {name: _np.full(starts.size, _np.nan) for name in names}
        ngood = _np.zeros(starts.size, dtype=int)
        seg = min(win // 2, 250) if nperseg is None else min(int(nperseg), win // 2)
        if seg < 8:
            raise ValueError("two-field coherence needs at least two usable spectral segments")
        for wi, a in enumerate(starts):
            b_ = int(a + win); keep = ~blank[a:b_]; ngood[wi] = int(keep.sum())
            if ngood[wi] < max(8, min_good_frac * win):
                continue
            x, y = md_field[a:b_], field[a:b_]
            if not _np.isfinite(x[keep]).all() or not _np.isfinite(y[keep]).all():
                raise ValueError("nonfinite unblanked field sample")
            xf, yf = gapfill_linear(x, ~keep), gapfill_linear(y, ~keep)
            variable = _np.std(x[keep]) > 0 and _np.std(y[keep]) > 0
            if variable:
                rows["field_r"][wi] = float(_np.corrcoef(x[keep], y[keep])[0, 1])
            f, coh = coherence(xf, yf, fs=fs, nperseg=seg, noverlap=seg // 2)
            for prefix, signal in (("md", xf), ("pfc", yf)):
                fp, psd = interp_welch_psd(signal, _np.zeros(win, bool), fs=fs, nperseg=seg)
                powers = band_powers(fp, psd, bands=bands)["rel"]
                for band, value in powers.items():
                    rows[prefix + "_relpow_" + band][wi] = value
            for band, (lo, hi) in bands.items():
                if not variable:
                    continue  # phase/coherence of a constant signal is undefined
                sel = (f >= lo) & (f < hi)
                rows["ampcoh_ff_" + band][wi] = float(_np.nanmean(coh[sel])) if sel.any() else _np.nan
                px, py = _bandpass_phase(xf, fs, lo, hi), _bandpass_phase(yf, fs, lo, hi)
                rows["phasecoh_ff_" + band][wi] = float(abs(_np.exp(1j * (px[keep] - py[keep])).mean()))
        fam = {"coupling": [n for n in names if n.startswith(("phasecoh_ff_", "ampcoh_ff_"))] + ["field_r"],
               "power": [n for n in names if "relpow_" in n]}
        return {"t_center": starts + win / 2.0, "t_end": starts + win, "t_ms": (starts + win) / fs * 1000.0,
                "n_good": ngood, "table": rows, "names": names, "X": _np.column_stack([rows[n] for n in names]),
                "families": fam, "meta": {"scope": "offline current-proxy validation; completed past-only windows; no device certification",
                "inputs": ["one cell-count-pooled MD field proxy", "one PFC field proxy"], "fs_hz": fs,
                "win": int(win), "step": int(step), "nperseg": seg, "n_windows": starts.size,
                "blank_frac": float(blank.mean()), "bands": bands, "min_good_frac": min_good_frac,
                "phase": "window-local Butterworth/Hilbert; summary available only at t_end",
                "amplitude": "mean Welch magnitude-squared coherence, overlapping segments; finite-window bias retained"}}
    mua = _np.asarray(mua, float)
    sp = mua.sum(axis=1) if mua.ndim == 2 else mua.ravel()
    blank = _np.asarray(blank, bool).ravel()
    if not (sp.size == T == blank.size):
        raise ValueError("mua (%d), field (%d) and blank (%d) must have the same length" % (sp.size, T, blank.size))
    if win > T:
        raise ValueError("win %d is longer than the record %d" % (win, T))
    dt = 1.0 / fs
    sp_u = _np.where(blank, 0.0, sp)                 # a spike inside a blank is never seen by the device
    fv = _np.where(blank, 0.0, field)
    filled = gapfill_linear(field, blank)
    zph = {b: _np.exp(1j * _bandpass_phase(filled, fs, lo, hi)) for b, (lo, hi) in bands.items()}
    bw = max(1, int(round(bin_ms * fs / 1000.0)))
    starts = list(range(0, T - win + 1, int(step)))
    bnames = list(bands)
    fam = {"coupling": ["ppc_excess_" + b for b in bnames] + ["md_field_slope"],
           "reliability": ["fano", "md_field_r"],
           "power": ["relpow_" + b for b in bnames] + ["aperiodic_slope"],
           "rate": ["mua_rate"],
           "ratio": ["ratio_" + b for b in bnames]}
    diag = ["ppc_raw_" + b for b in bnames] + ["ppc_null_" + b for b in bnames] + ["n_spikes"]
    allnames = [n for k in ("coupling", "reliability", "power", "rate", "ratio") for n in fam[k]]
    rows = {n: _np.full(len(starts), _np.nan) for n in allnames + diag}
    n_good_arr = _np.zeros(len(starts), int)
    for wi, a in enumerate(starts):
        b_ = a + win
        g = ~blank[a:b_]
        ng = int(g.sum())
        n_good_arr[wi] = ng
        if ng < max(8, min_good_frac * win):
            continue
        cnt = sp_u[a:b_]
        rate = float(cnt.sum() / (ng * dt))
        rows["mua_rate"][wi] = rate
        rows["n_spikes"][wi] = float(cnt.sum())
        # 20 ms grid: counts, exposures, mean field over unblanked samples
        nb = win // bw
        cb = cnt[:nb * bw].reshape(nb, bw).sum(axis=1)
        eb = g[:nb * bw].reshape(nb, bw).sum(axis=1).astype(float)
        fb = fv[a:b_][:nb * bw].reshape(nb, bw).sum(axis=1)
        use = eb >= 3
        if use.sum() >= 5:
            lam = cb[use].sum() / eb[use].sum()
            if lam > 0:
                rows["fano"][wi] = float(_np.sum((cb[use] - lam * eb[use]) ** 2 / (lam * eb[use])) / (use.sum() - 1))
            rate_b = cb[use] / (eb[use] * dt)
            fld_b = fb[use] / eb[use]
            if slope_lag_bins > 0:
                rate_b, fld_b = rate_b[:-slope_lag_bins], fld_b[slope_lag_bins:]
            if rate_b.size >= 8:
                rc, fc = rate_b - rate_b.mean(), fld_b - fld_b.mean()
                vr = float((rc * rc).sum())
                if vr > 0:
                    rows["md_field_slope"][wi] = float((rc * fc).sum() / vr)
                    vf = float((fc * fc).sum())
                    if vf > 0:
                        rows["md_field_r"][wi] = float((rc * fc).sum() / _np.sqrt(vr * vf))
        # spectrum
        f_, P_ = gap_tolerant_psd(field[a:b_], blank[a:b_], fs=fs, method=spec_method, nperseg=nperseg)
        bp = band_powers(f_, P_, bands)
        for bn in bnames:
            rows["relpow_" + bn][wi] = bp["rel"][bn]
            rows["ratio_" + bn][wi] = bp["abs"][bn] / rate if rate > 0 else float("nan")
        rows["aperiodic_slope"][wi] = aperiodic_slope(f_, P_)
        # spike-field PPC on unblanked samples only
        u = _np.nonzero(g)[0]
        c = cnt[u]
        if c.sum() >= min_spikes:
            duty = ng / float(win)
            for bn, (lo, hi) in bands.items():
                lmin = int(_np.ceil(null_cycles / (0.5 * (lo + hi)) * fs * duty))
                real, nul = _dbs_ppc_vs_circshift(c, zph[bn][a:b_][u], lmin)
                rows["ppc_raw_" + bn][wi] = real
                rows["ppc_null_" + bn][wi] = nul
                rows["ppc_excess_" + bn][wi] = real - nul if _np.isfinite(real) and _np.isfinite(nul) else float("nan")
    centers = _np.array([a + win // 2 for a in starts])
    X = _np.column_stack([rows[n] for n in allnames]) if starts else _np.zeros((0, len(allnames)))
    return {"t_center": centers, "t_ms": centers * 1000.0 / fs, "n_good": n_good_arr, "table": rows,
            "names": allnames, "X": X, "families": fam,
            "meta": {"win": int(win), "step": int(step), "fs": float(fs), "spec_method": spec_method,
                     "blank_frac": float(blank.mean()), "n_windows": len(starts), "bands": dict(bands),
                     "null": "circular shift of spike counts in unblanked-sample space, all lags >= %.1f cycles "
                             "of the band centre" % null_cycles}}


def _dbs_mean_pairwise_corr(R, min_overlap=20):
    """Mean over unordered row pairs of the Pearson correlation computed on the samples valid in BOTH rows (NaN =
    excluded). R is [K, T]. Vectorised through masked products: O(K^2 T). Returns (mean_r, n_pairs_used)."""
    import numpy as _np
    R = _np.asarray(R, float)
    M = _np.isfinite(R)
    Mf = M.astype(float)
    X = _np.where(M, R, 0.0)
    n = Mf @ Mf.T
    sx = X @ Mf.T
    sxy = X @ X.T
    sxx = (X * X) @ Mf.T
    with _np.errstate(divide="ignore", invalid="ignore"):
        cov = sxy - sx * sx.T / n
        vx = sxx - sx ** 2 / n
        r = cov / _np.sqrt(vx * vx.T)
    r[n < min_overlap] = _np.nan
    iu = _np.triu_indices(R.shape[0], 1)
    v = r[iu]
    v = v[_np.isfinite(v)]
    return (float(v.mean()) if v.size else float("nan")), int(v.size)


def pulse_locked_reliability(field, pulse_idx, pre=25, post=100, blank=2, min_isi=None, n_null=100, rng_seed=0,
                             min_overlap=20):
    """Pulse-locked evoked-response reliability (the Qiang et al. 2026 style read): EACH PROBE PULSE IS ITS OWN TRIAL.

    For pulse p the evoked response is field[p : p + post] minus the mean of the unblanked samples of
    field[p - pre : p]; every blanked sample (any pulse's blank mask) is excluded. RELIABILITY = the mean pairwise
    Pearson correlation of those single-pulse responses across pulses, each pair on the samples valid in both.
    SPLIT-HALF IS IN TIME, never over contacts: the mean evoked trace of the first half of the pulses against that of
    the second half (Spearman-Brown corrected too). SHUFFLED-ONSET NULL: n_null draws of the same number of random
    onsets with no pulse (at least `post` samples from every pulse when enough such positions exist), run through the
    identical pipeline, with the first `blank` samples of each null response excluded to match.

    Use isolated probe pulses. If pulses are closer than `post` samples the responses overlap and the correlation
    mostly measures the pulse train, not a response; `overlap_warning` is set and `min_isi` (keep only pulses whose
    neighbours are at least that far away) is the remedy.

    Returns dict: reliability, split_half_r, split_half_sb, null_mean, null_sd, null_p95, p_value (one-sided,
    (1 + #null >= obs) / (n_null + 1)), z, excess (reliability - null_mean), n_pulses, n_pairs, evoked_mean [post],
    median_isi, overlap_warning, null_clean (False if the null had to use onsets near pulses)."""
    import numpy as _np
    import warnings
    field = _np.asarray(field, float).ravel()
    n = field.size
    pidx = _np.unique(_np.asarray(pulse_idx).astype(_np.int64).ravel())
    pidx = pidx[(pidx >= 0) & (pidx < n)]
    bm = blank_mask_from_pulses(pidx, n, blank)
    isi = _np.diff(pidx)
    med_isi = float(_np.median(isi)) if isi.size else float("nan")
    sel = pidx[(pidx - pre >= 0) & (pidx + post <= n)]
    if min_isi is not None and sel.size:
        keep = _np.ones(sel.size, bool)
        for i, p in enumerate(sel):
            k = _np.searchsorted(pidx, p)
            if k > 0 and p - pidx[k - 1] < min_isi:
                keep[i] = False
            if k + 1 < pidx.size and pidx[k + 1] - p < min_isi:
                keep[i] = False
        sel = sel[keep]
    K = int(sel.size)

    def evoked(onsets, null=False):
        R = _np.full((len(onsets), post), _np.nan)
        for i, p in enumerate(onsets):
            seg = field[p - pre:p + post].copy()
            ok = ~bm[p - pre:p + post]
            base_ok = ok[:pre]
            if base_ok.sum() < 3:
                continue
            resp = seg[pre:] - seg[:pre][base_ok].mean()
            resp[~ok[pre:]] = _np.nan
            if null:
                resp[:blank] = _np.nan
            R[i] = resp
        return R

    out = {"n_pulses": K, "median_isi": med_isi, "overlap_warning": bool(isi.size and med_isi < post),
           "reliability": float("nan"), "split_half_r": float("nan"), "split_half_sb": float("nan"),
           "null_mean": float("nan"), "null_sd": float("nan"), "null_p95": float("nan"), "p_value": float("nan"),
           "z": float("nan"), "excess": float("nan"), "n_pairs": 0, "evoked_mean": _np.full(post, _np.nan),
           "null_clean": True}
    if K < 4:
        return out
    R = evoked(sel)
    obs, npairs = _dbs_mean_pairwise_corr(R, min_overlap)
    h = K // 2
    with _np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)       # all-NaN columns (dense pulse trains) are expected
        m1, m2 = _np.nanmean(R[:h], axis=0), _np.nanmean(R[h:], axis=0)
    ok = _np.isfinite(m1) & _np.isfinite(m2)
    if ok.sum() >= min_overlap and m1[ok].std() > 0 and m2[ok].std() > 0:
        rs = float(_np.corrcoef(m1[ok], m2[ok])[0, 1])
        out["split_half_r"] = rs
        out["split_half_sb"] = float(2 * rs / (1 + rs)) if rs > -0.999 else float("nan")
    with _np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        out["evoked_mean"] = _np.nanmean(R, axis=0)
    # shuffled-onset null
    rng = _np.random.default_rng(rng_seed)
    cand = _np.arange(pre, n - post + 1)
    if pidx.size > 1:
        j = _np.clip(_np.searchsorted(pidx, cand), 1, pidx.size - 1)
        dmin = _np.minimum(_np.abs(cand - pidx[j - 1]), _np.abs(cand - pidx[j]))
        clean = cand[dmin >= post]
    elif pidx.size == 1:
        clean = cand[_np.abs(cand - pidx[0]) >= post]
    else:
        clean = cand
    if clean.size >= K:
        pool = clean
    else:
        pool = cand[~_np.isin(cand, pidx)]
        out["null_clean"] = False
    nulls = []
    for _ in range(int(n_null)):
        on = rng.choice(pool, size=min(K, pool.size), replace=False)
        v, _unused = _dbs_mean_pairwise_corr(evoked(on, null=True), min_overlap)
        if _np.isfinite(v):
            nulls.append(v)
    nulls = _np.asarray(nulls)
    out.update({"reliability": obs, "n_pairs": npairs})
    if nulls.size and _np.isfinite(obs):
        sd = float(nulls.std(ddof=1)) if nulls.size > 1 else float("nan")
        out.update({"null_mean": float(nulls.mean()), "null_sd": sd, "null_p95": float(_np.percentile(nulls, 95)),
                    "p_value": float((1 + _np.sum(nulls >= obs)) / (nulls.size + 1)),
                    "z": float((obs - nulls.mean()) / sd) if sd and sd > 0 else float("nan"),
                    "excess": float(obs - nulls.mean())})
    return out


def window_reliability(feature_by_window):
    """Window-to-window reliability of a read. Input: [n_win] (one record) or [n_rows, n_win], rows being independent
    networks, seeds or conditions in which the same read was taken over successive windows. NaN-aware.

    Returns: n_rows, n_windows, mean, sd_window (pooled within-row SD over windows: the noise scale admissibility()
    compares dose steps against), cv (sd_window / |mean|), lag1_autocorr (mean over rows; ~0 for independent window
    noise, high for drift), sd_between (SD of row means), icc1 (one-way ICC(1,1): share of variance that is stable
    between rows, needs >= 2 rows), icc_k (ICC(1,k): reliability of a row's mean over its k windows, Spearman-Brown
    of icc1), split_half_r and split_half_sb (odd vs even windows, correlated across rows; needs >= 3 rows)."""
    import numpy as _np
    import warnings
    X = _np.asarray(feature_by_window, float)
    if X.ndim == 1:
        X = X[None, :]
    nr, nw = X.shape
    fin = _np.isfinite(X)
    ni = fin.sum(axis=1)
    out = {"n_rows": int(nr), "n_windows": int(nw)}
    with _np.errstate(all="ignore"):
        rmean = _np.array([X[i, fin[i]].mean() if ni[i] > 0 else _np.nan for i in range(nr)])
        rvar = _np.array([X[i, fin[i]].var(ddof=1) if ni[i] > 1 else _np.nan for i in range(nr)])
    out["mean"] = float(_np.nanmean(rmean)) if _np.isfinite(rmean).any() else float("nan")
    out["sd_window"] = float(_np.sqrt(_np.nanmean(rvar))) if _np.isfinite(rvar).any() else float("nan")
    out["cv"] = (float(out["sd_window"] / abs(out["mean"]))
                 if (_np.isfinite(out["mean"]) and out["mean"] != 0.0) else float("nan"))
    l1 = []
    for i in range(nr):
        x = X[i]
        a, b = x[:-1], x[1:]
        ok = _np.isfinite(a) & _np.isfinite(b)
        if ok.sum() >= 4 and a[ok].std() > 0 and b[ok].std() > 0:
            l1.append(_np.corrcoef(a[ok], b[ok])[0, 1])
    out["lag1_autocorr"] = float(_np.mean(l1)) if l1 else float("nan")
    out["sd_between"] = float(_np.nanstd(rmean, ddof=1)) if _np.isfinite(rmean).sum() > 1 else float("nan")
    out.update({"icc1": float("nan"), "icc_k": float("nan"), "split_half_r": float("nan"), "split_half_sb": float("nan")})
    good = _np.nonzero(ni >= 2)[0]
    if good.size >= 2:
        r_ = int(good.size)
        N = int(ni[good].sum())
        gm = sum(X[i, fin[i]].sum() for i in good) / N
        ssb = sum(ni[i] * (rmean[i] - gm) ** 2 for i in good)
        ssw = sum(((X[i, fin[i]] - rmean[i]) ** 2).sum() for i in good)
        msb, msw = ssb / (r_ - 1), ssw / (N - r_)
        n0 = (N - float((ni[good] ** 2).sum()) / N) / (r_ - 1)
        if msb + (n0 - 1) * msw > 0:
            out["icc1"] = float((msb - msw) / (msb + (n0 - 1) * msw))
        if msb > 0:
            out["icc_k"] = float((msb - msw) / msb)
    if nr >= 3 and nw >= 4:
        with _np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            od = _np.array([_np.nanmean(X[i, 0::2]) for i in range(nr)])
            ev = _np.array([_np.nanmean(X[i, 1::2]) for i in range(nr)])
        ok = _np.isfinite(od) & _np.isfinite(ev)
        if ok.sum() >= 3 and od[ok].std() > 0 and ev[ok].std() > 0:
            rs = float(_np.corrcoef(od[ok], ev[ok])[0, 1])
            out["split_half_r"] = rs
            out["split_half_sb"] = float(2 * rs / (1 + rs)) if rs > -0.999 else float("nan")
    return out


def _dbs_spearman(x, y):
    """Spearman rho with MIDRANK ties (scipy rankdata), NaN if either side is constant. `_spearman` above uses
    argsort-of-argsort, which ranks ties arbitrarily; do not use it for dose/read series that can tie."""
    import numpy as _np
    from scipy.stats import rankdata
    x = _np.asarray(x, float); y = _np.asarray(y, float)
    if x.size < 3 or _np.ptp(x) == 0 or _np.ptp(y) == 0:
        return float("nan")
    rx, ry = rankdata(x) - (x.size + 1) / 2.0, rankdata(y) - (x.size + 1) / 2.0
    d = _np.sqrt((rx ** 2).sum() * (ry ** 2).sum())
    return float((rx * ry).sum() / d) if d > 0 else float("nan")


def admissibility(dose, read_by_dose, healthy_value, behav_opt_index, n_boot=1000, sd_window=None, rho_bar=-0.8,
                  rng_seed=0):
    """Is a read ADMISSIBLE as the feedback signal of a closed-loop dose controller? It must move monotonically toward
    its healthy value as dose rises up to the behavioural optimum, so a controller that follows it climbs to the optimum
    and not away from it.

    dose: [n_dose] increasing doses (index 0 = no stimulation). read_by_dose: [n_dose] one read per dose, or
    [n_dose, n_rep] (or a list of arrays) replicate reads per dose (windows or seeds). healthy_value: the read in the
    healthy network. behav_opt_index: index into `dose` of the behaviourally best dose.

    distance(d) = |mean read(d) - healthy_value|.
      rho        Spearman (midrank) between dose and distance over doses 0..behav_opt_index inclusive. Bootstrap CI
                 (`rho_ci`, percentile 2.5/97.5, n_boot resamples of the replicates within each dose) when replicates
                 are given, else (nan, nan).
      reversal   True if the distance INCREASES at any dose step before the optimum by more than `sd_window`, the
                 read's window-to-window SD (pooled within-dose SD of the replicates; pass `sd_window=` to supply it,
                 e.g. from window_reliability, when only one read per dose is available; otherwise 0, so any increase
                 is a reversal).
      overshoot  True if, past the optimum, the read crosses the healthy value (to the other side of where it started)
                 AND its distance then increases by more than sd_window. Reported, not part of `pass`: a read that
                 overshoots past the optimum is informative about over-stimulation, one that reverses before it is not
                 usable.
      pass       rho <= rho_bar (-0.8) and not reversal.
    Returns dict with rho, rho_ci, reversal, reversal_steps (dose indices i where distance rose from i to i+1),
    overshoot, crossed_at (first dose index on the far side of healthy, or None), pass, pass_fraction_boot (share of
    bootstrap resamples that also pass), dist, mean_read, sd_window, sd_window_source, opt_index."""
    import numpy as _np
    dose = _np.asarray(dose, float).ravel()
    nd = dose.size
    if isinstance(read_by_dose, (list, tuple)):
        reps = [_np.asarray(r, float).ravel() for r in read_by_dose]
    else:
        A = _np.asarray(read_by_dose, float)
        reps = [_np.array([A[i]]) for i in range(nd)] if A.ndim == 1 else [A[i] for i in range(nd)]
    reps = [r[_np.isfinite(r)] for r in reps]
    if len(reps) != nd or any(r.size == 0 for r in reps):
        raise ValueError("read_by_dose needs at least one finite read for each of the %d doses" % nd)
    opt = int(behav_opt_index)
    if not (0 <= opt < nd):
        raise ValueError("behav_opt_index %d out of range for %d doses" % (opt, nd))
    mean_read = _np.array([r.mean() for r in reps])
    has_rep = all(r.size >= 2 for r in reps)
    if sd_window is not None:
        sd, src = float(sd_window), "supplied"
    elif has_rep:
        sd, src = float(_np.sqrt(_np.mean([r.var(ddof=1) for r in reps]))), "pooled within-dose SD of replicates"
    else:
        sd, src = 0.0, "none (single read per dose): any distance increase counts as a reversal"
    hv = float(healthy_value)

    def core(m):
        dist = _np.abs(m - hv)
        rho = _dbs_spearman(dose[:opt + 1], dist[:opt + 1])
        rev = _np.nonzero(_np.diff(dist[:opt + 1]) > sd)[0]
        return dist, rho, rev

    dist, rho, rev = core(mean_read)
    sig = _np.sign(mean_read[0] - hv) or 1.0
    u = sig * (mean_read - hv)                     # > 0 on the faulted side, < 0 once past healthy
    far = _np.nonzero(u < 0)[0]
    crossed_at = int(far[0]) if far.size else None
    over = False
    for d in range(opt + 1, nd):
        if u[d] < 0 and (dist[d] - dist[d - 1]) > sd:
            over = True
            break
    ci = (float("nan"), float("nan"))
    pf = float("nan")
    if has_rep and n_boot > 0:
        rng = _np.random.default_rng(rng_seed)
        rhos, passes = [], []
        for _ in range(int(n_boot)):
            mb = _np.array([rng.choice(r, r.size, replace=True).mean() for r in reps])
            _d, rb, rvb = core(mb)
            rhos.append(rb)
            passes.append(bool(_np.isfinite(rb) and rb <= rho_bar and rvb.size == 0))
        rhos = _np.asarray(rhos, float)
        if _np.isfinite(rhos).any():
            ci = (float(_np.nanpercentile(rhos, 2.5)), float(_np.nanpercentile(rhos, 97.5)))
        pf = float(_np.mean(passes))
    ok = bool(_np.isfinite(rho) and rho <= rho_bar and rev.size == 0)
    return {"rho": rho, "rho_ci": ci, "reversal": bool(rev.size > 0), "reversal_steps": [int(i) for i in rev],
            "overshoot": bool(over), "crossed_at": crossed_at, "pass": ok, "pass_fraction_boot": pf,
            "dist": dist.tolist(), "mean_read": mean_read.tolist(), "sd_window": sd, "sd_window_source": src,
            "opt_index": opt, "rho_bar": float(rho_bar)}


def _dbs_as_net_dict(x):
    import numpy as _np
    if isinstance(x, dict):
        return {k: _np.asarray(v, float) for k, v in x.items()}
    if isinstance(x, _np.ndarray) and x.ndim >= 2 and x.dtype != object:
        return {i: x[i].astype(float) for i in range(x.shape[0])}
    return {i: _np.asarray(v, float) for i, v in enumerate(x)}


def _dbs_norm_score(x, ref, direction, robust):
    """Deviation of windows x from the normative reference windows ref. 1-D reads: |z| (direction None), or z * direction.
    2-D reads [n_win, n_feat]: sqrt(mean z^2) over features (diagonal-covariance Mahalanobis, direction ignored)."""
    import numpy as _np
    ref = ref[_np.all(_np.isfinite(ref.reshape(ref.shape[0], -1)), axis=1)]
    if ref.shape[0] < 5:
        raise ValueError("normative reference has only %d finite windows" % ref.shape[0])
    if robust:
        mu = _np.median(ref, axis=0)
        sd = 1.4826 * _np.median(_np.abs(ref - mu), axis=0)
    else:
        mu, sd = ref.mean(axis=0), ref.std(axis=0, ddof=1)
    sd = _np.where(sd > 0, sd, _np.nan)
    z = (x - mu) / sd
    if z.ndim == 1:
        return _np.abs(z) if direction is None else direction * z
    return _np.sqrt(_np.nanmean(z * z, axis=1))


def detection_auc_normative(read_patient_windows, read_reference_windows_by_network, n_boot=1000, direction=None,
                            robust=False, alpha=0.05, rng_seed=0):
    """Patient-vs-healthy detection AUC using ONLY OTHER NETWORKS as the healthy reference (leave-one-network-out).

    read_patient_windows and read_reference_windows_by_network are {network_id: windows} (or lists indexed by network).
    Each is [n_win] for a scalar read or [n_win, n_feat] for a read vector. For network n the normative model is the
    mean and SD of the healthy windows of every network EXCEPT n; the patient windows of n AND the healthy windows of n
    are both scored as deviations from it (|z|, or signed z * `direction` = +1/-1 if the fault direction is known; 2-D
    reads use sqrt(mean z^2)). AUC = P(patient score > healthy score), pooled over networks, tie-averaged
    (separation_auc). Because the healthy windows of the held-out network are scored too, between-network offsets of
    the read count against it, which is the point: a read that cannot generalise across networks has no business in a
    device.

    CI: two-stage percentile bootstrap (resample networks, then windows within each) of the pooled AUC; the scores
    are computed once, so the CI conditions on the normative references. With few networks the CI is honestly wide.

    Returns dict: auc, ci (lo, hi), auc_per_network {id: auc} (networks that have both patient and healthy windows),
    auc_self_reference (same pooled AUC but each network scored against its OWN healthy windows: the ceiling if
    between-network heterogeneity were removed), heterogeneity_cost (self - lono), n_networks, n_patient, n_healthy."""
    import numpy as _np
    pat = _dbs_as_net_dict(read_patient_windows)
    ref = _dbs_as_net_dict(read_reference_windows_by_network)
    if len(set(pat) | set(ref)) < 2:
        raise ValueError("need at least 2 networks for a leave-one-network-out reference")

    def clean(a):
        a = _np.asarray(a, float)
        return a[_np.all(_np.isfinite(a.reshape(a.shape[0], -1)), axis=1)]

    pos, neg, pos_s, neg_s = {}, {}, {}, {}
    for n in sorted(set(pat) | set(ref), key=str):
        other = [clean(v) for k, v in ref.items() if k != n]
        other = [o for o in other if o.shape[0] > 0]
        if not other:
            raise ValueError("network %r has no other network with healthy windows" % (n,))
        R = _np.concatenate(other, axis=0)
        if n in pat:
            pos[n] = _dbs_norm_score(clean(pat[n]), R, direction, robust)
        if n in ref:
            neg[n] = _dbs_norm_score(clean(ref[n]), R, direction, robust)
            if n in pat:
                pos_s[n] = _dbs_norm_score(clean(pat[n]), clean(ref[n]), direction, robust)
                neg_s[n] = _dbs_norm_score(clean(ref[n]), clean(ref[n]), direction, robust)
    allp = _np.concatenate(list(pos.values())) if pos else _np.array([])
    alln = _np.concatenate(list(neg.values())) if neg else _np.array([])
    auc = separation_auc(alln, allp)
    per = {n: separation_auc(neg[n], pos[n]) for n in pos if n in neg}
    auc_self = (separation_auc(_np.concatenate(list(neg_s.values())), _np.concatenate(list(pos_s.values())))
                if pos_s else float("nan"))
    ci = (float("nan"), float("nan"))
    if n_boot > 0 and _np.isfinite(auc):
        rng = _np.random.default_rng(rng_seed)
        ids = sorted(set(pos) | set(neg), key=str)
        bs = []
        for _ in range(int(n_boot)):
            pick = [ids[i] for i in rng.integers(0, len(ids), len(ids))]
            pp = [rng.choice(pos[n], pos[n].size, replace=True) for n in pick if n in pos]
            nn = [rng.choice(neg[n], neg[n].size, replace=True) for n in pick if n in neg]
            if pp and nn:
                v = separation_auc(_np.concatenate(nn), _np.concatenate(pp))
                if _np.isfinite(v):
                    bs.append(v)
        if bs:
            ci = (float(_np.percentile(bs, 100 * alpha / 2)), float(_np.percentile(bs, 100 * (1 - alpha / 2))))
    return {"auc": float(auc), "ci": ci, "auc_per_network": {k: float(v) for k, v in per.items()},
            "auc_self_reference": float(auc_self),
            "heterogeneity_cost": float(auc_self - auc) if _np.isfinite(auc_self) and _np.isfinite(auc) else float("nan"),
            "n_networks": len(set(pos) | set(neg)), "n_patient": int(allp.size), "n_healthy": int(alln.size)}


def rate_matched_excess(read, mua_rate, labels, n_bins=5, min_per_group=3, poly_deg=3, n_perm=500, rng_seed=0):
    """Does a read carry anything beyond MD firing rate? Three views of the same question; read them together.

    read, mua_rate: [n] per-window values. labels: [n] two-valued group label, 0/False = healthy and 1/True = faulted
    (for any other two values, the one that sorts last is 'faulted').
      matched_excess  group difference of the read (faulted - healthy) inside quantile bins of the POOLED MUA rate
                      (n_bins bins, a bin counts only if each group has >= min_per_group windows), combined with
                      weights n_h * n_f / (n_h + n_f). `matched_p` is a permutation p (labels permuted within bins).
                      Finite bins leave residual confounding of order (slope of read on rate) x (within-bin rate gap
                      between groups); it is small for a modest slope and shrinks with more bins.
      resid_effect    group difference of the residuals of a degree-`poly_deg` polynomial of rate fitted to the read on
                      ALL windows pooled, ignoring the labels. Conservative: a real group effect also tilts that
                      fit, so it is attenuated. `resid_p` is a label-permutation p.
      ancova_effect   coefficient of the group indicator in read ~ group + poly(rate): the efficient unbiased version
                      for a smooth read-rate relation, with `ancova_se` and a t-based `ancova_p`.
    A read that is a pure function of rate gives matched, resid and ancova effects near 0 while raw_diff is large.
    Also returned: raw_diff, rate_diff (faulted - healthy mean rate), effect sizes in units of the within-bin SD
    (`*_sd`), n_bins_used, n_used, frac_used, bins [list of dicts]. Overlap warning: frac_used is the share of windows
    that fall in a usable bin; if it is small the groups barely share rates and no matched estimate is trustworthy."""
    import numpy as _np
    from scipy.stats import t as _t
    if _np.ndim(labels) == 0:
        raise ValueError("labels must be a per-window array; the signature is (read, mua_rate, labels, n_bins=5)")
    read = _np.asarray(read, float).ravel(); rate = _np.asarray(mua_rate, float).ravel(); lab = _np.asarray(labels).ravel()
    if not (read.size == rate.size == lab.size):
        raise ValueError("read, mua_rate and labels must have the same length")
    ok = _np.isfinite(read) & _np.isfinite(rate)
    read, rate, lab = read[ok], rate[ok], lab[ok]
    u = _np.unique(lab)
    if u.size != 2:
        raise ValueError("labels must have exactly two values (healthy, faulted), got %r" % (u,))
    if lab.dtype.kind in "US":                     # strings sort alphabetically, which would silently flip the sign
        hs = [v for v in u if str(v).lower() in ("healthy", "none", "control", "intact", "baseline", "sham")]
        if len(hs) != 1:
            raise ValueError("string labels must include exactly one of healthy/none/control/intact/baseline/sham; "
                             "otherwise pass 0 = healthy, 1 = faulted")
        fa = (lab != hs[0])
    else:
        fa = (lab == u[1])
    rng = _np.random.default_rng(rng_seed)
    edges = _np.quantile(rate, _np.linspace(0, 1, n_bins + 1))
    bid = _np.clip(_np.searchsorted(edges[1:-1], rate, side="right"), 0, n_bins - 1)
    used, bins = [], []
    for b in range(n_bins):
        mb = bid == b
        nh, nf = int((mb & ~fa).sum()), int((mb & fa).sum())
        if nh >= min_per_group and nf >= min_per_group:
            used.append(b)
            bins.append({"bin": b, "rate_lo": float(rate[mb].min()), "rate_hi": float(rate[mb].max()), "n_h": nh,
                         "n_f": nf, "diff": float(read[mb & fa].mean() - read[mb & ~fa].mean()),
                         "w": nh * nf / float(nh + nf)})
    out = {"raw_diff": float(read[fa].mean() - read[~fa].mean()),
           "rate_diff": float(rate[fa].mean() - rate[~fa].mean()), "n_bins_used": len(used), "bins": bins,
           "n_used": 0, "frac_used": 0.0, "matched_excess": float("nan"), "matched_p": float("nan"),
           "matched_sd": float("nan"), "resid_effect": float("nan"), "resid_p": float("nan"),
           "resid_sd": float("nan"), "ancova_effect": float("nan"), "ancova_se": float("nan"),
           "ancova_p": float("nan"), "ancova_sd": float("nan"), "explained_by_rate": float("nan")}
    if used:
        w = _np.array([bb["w"] for bb in bins])
        d = _np.array([bb["diff"] for bb in bins])
        me = float((w * d).sum() / w.sum())
        in_used = _np.isin(bid, used)
        ssw, dof = 0.0, 0
        for b in used:
            mb = bid == b
            for g in (fa, ~fa):
                x = read[mb & g]
                ssw += float(((x - x.mean()) ** 2).sum()); dof += x.size - 1
        sdw = float(_np.sqrt(ssw / dof)) if dof > 0 else float("nan")
        cnt = 0
        for _ in range(int(n_perm)):
            fp = fa.copy()
            for b in used:
                ix = _np.nonzero(bid == b)[0]
                fp[ix] = rng.permutation(fa[ix])
            dd = _np.array([read[(bid == b) & fp].mean() - read[(bid == b) & ~fp].mean() for b in used])
            cnt += abs(float((w * dd).sum() / w.sum())) >= abs(me) - 1e-15
        out.update({"matched_excess": me, "matched_p": float((1 + cnt) / (n_perm + 1)) if n_perm else float("nan"),
                    "matched_sd": me / sdw if sdw and sdw > 0 else float("nan"), "n_used": int(in_used.sum()),
                    "frac_used": float(in_used.mean())})
        if abs(out["raw_diff"]) > 0:
            out["explained_by_rate"] = float(1.0 - abs(me) / abs(out["raw_diff"]))
    zr = (rate - rate.mean()) / (rate.std() if rate.std() > 0 else 1.0)
    deg = int(min(poly_deg, max(1, len(_np.unique(zr)) - 2)))
    coef = _np.polyfit(zr, read, deg)
    res = read - _np.polyval(coef, zr)
    re = float(res[fa].mean() - res[~fa].mean())
    cnt = 0
    for _ in range(int(n_perm)):
        fp = rng.permutation(fa)
        cnt += abs(float(res[fp].mean() - res[~fp].mean())) >= abs(re) - 1e-15
    out.update({"resid_effect": re, "resid_p": float((1 + cnt) / (n_perm + 1)) if n_perm else float("nan"),
                "resid_sd": re / float(res.std()) if res.std() > 0 else float("nan")})
    D = _np.column_stack([_np.ones(read.size), fa.astype(float)] + [zr ** k for k in range(1, deg + 1)])
    beta, *_r = _np.linalg.lstsq(D, read, rcond=None)
    e = read - D @ beta
    dfree = read.size - D.shape[1]
    if dfree > 0:
        s2 = float((e ** 2).sum() / dfree)
        se = float(_np.sqrt(s2 * _np.linalg.inv(D.T @ D)[1, 1]))
        out.update({"ancova_effect": float(beta[1]), "ancova_se": se,
                    "ancova_p": float(2 * _t.sf(abs(beta[1] / se), dfree)) if se > 0 else float("nan"),
                    "ancova_sd": float(beta[1] / _np.sqrt(s2)) if s2 > 0 else float("nan")})
    return out


def _dbs_softmax_fit(X, y, K, C, sw):
    """Small numpy/scipy multinomial logistic regression, the same objective as sklearn's lbfgs fit:
    0.5 ||W||^2 + C sum_i sw_i CE_i, intercept unpenalised. Returns (W [d, K], b [K])."""
    import numpy as _np
    from scipy.optimize import minimize
    n, d = X.shape
    Y = _np.zeros((n, K)); Y[_np.arange(n), y] = 1.0

    def fg(theta):
        W = theta[:d * K].reshape(d, K); b = theta[d * K:]
        S = X @ W + b
        S = S - S.max(axis=1, keepdims=True)
        E = _np.exp(S)
        Pm = E / E.sum(axis=1, keepdims=True)
        loss = -C * _np.sum(sw * _np.log(Pm[_np.arange(n), y] + 1e-300)) + 0.5 * _np.sum(W * W)
        G = (Pm - Y) * (C * sw)[:, None]
        return loss, _np.concatenate([(X.T @ G + W).ravel(), G.sum(axis=0)])

    res = minimize(fg, _np.zeros(d * K + K), jac=True, method="L-BFGS-B", options={"maxiter": 1000})
    return res.x[:d * K].reshape(d, K), res.x[d * K:]


def _dbs_fit_predict(Xtr, ytr, Xte, K, C, balanced, use_sklearn):
    import numpy as _np
    mu = Xtr.mean(axis=0); sd = Xtr.std(axis=0)
    sd = _np.where(sd > 0, sd, 1.0)
    A, B = (Xtr - mu) / sd, (Xte - mu) / sd
    cnt = _np.bincount(ytr, minlength=K).astype(float)
    sw = (len(ytr) / (K * _np.maximum(cnt, 1)))[ytr] if balanced else _np.ones(len(ytr))
    if use_sklearn:
        try:
            from sklearn.linear_model import LogisticRegression
            clf = LogisticRegression(C=C, max_iter=2000).fit(A, ytr, sample_weight=sw)
            return clf.predict(B), "sklearn"
        except ImportError:
            pass
    W, b = _dbs_softmax_fit(A, ytr, K, C, sw)
    return _np.argmax(B @ W + b, axis=1), "numpy"


def operator_identification(features, labels, groups, classes=None, C=1.0, balanced=True, use_sklearn=True,
                            n_perm=0, rng_seed=0):
    """Can the reads tell WHICH operator is broken? Leave-one-group-out multinomial logistic regression of the label
    (default classes none / level / pattern / drive) on the read features, groups = network or seed, so a held-out
    network is never in its own training set. Features are z-scored on the training groups, class-balanced weights
    by default, L2 with C=1. sklearn LogisticRegression if importable, else the numpy/scipy fit above (same objective).

    features [n, d], labels [n] (strings or ints), groups [n]. Rows with a non-finite feature are dropped
    (`n_dropped`). `classes` fixes the class order (default: none/level/pattern/drive for those present, then any
    others sorted). n_perm > 0 adds a permutation p for the accuracy (labels shuffled within groups).
    Returns dict: accuracy, balanced_accuracy, chance (1/K), majority (largest class share), confusion [K, K] counts
    (rows true, columns predicted, in `classes` order), confusion_norm (row-normalised), per_class_recall,
    per_group_accuracy {group: acc}, classes, n, n_groups, n_dropped, backend, perm_p (nan if n_perm == 0)."""
    import numpy as _np
    X = _np.asarray(features, float)
    if X.ndim == 1:
        X = X[:, None]
    lab = _np.asarray(labels)
    grp = _np.asarray(groups)
    if not (X.shape[0] == lab.size == grp.size):
        raise ValueError("features, labels and groups must have the same length")
    fin = _np.all(_np.isfinite(X), axis=1)
    n_drop = int((~fin).sum())
    X, lab, grp = X[fin], lab[fin], grp[fin]
    if classes is None:
        canon = ["none", "level", "pattern", "drive"]
        present = list(_np.unique(lab))
        classes = [c for c in canon if c in present] + sorted([c for c in present if c not in canon], key=str)
    classes = list(classes)
    K = len(classes)
    idx = {c: i for i, c in enumerate(classes)}
    y = _np.array([idx[c] for c in lab])
    ug = list(_np.unique(grp))

    def logo(yv):
        pred = _np.full(y.size, -1)
        backend = "none"
        for g in ug:
            te = grp == g
            tr = ~te
            if len(_np.unique(yv[tr])) < 2:
                continue
            p, backend = _dbs_fit_predict(X[tr], yv[tr], X[te], K, C, balanced, use_sklearn)
            pred[te] = p
        return pred, backend

    pred, backend = logo(y)
    ok = pred >= 0
    cm = _np.zeros((K, K), int)
    for t, p in zip(y[ok], pred[ok]):
        cm[t, p] += 1
    rs = cm.sum(axis=1)
    recall = _np.where(rs > 0, _np.diag(cm) / _np.maximum(rs, 1), _np.nan)
    acc = float((pred[ok] == y[ok]).mean()) if ok.any() else float("nan")
    pga = {str(g): float((pred[(grp == g) & ok] == y[(grp == g) & ok]).mean()) for g in ug if ((grp == g) & ok).any()}
    pp = float("nan")
    if n_perm and ok.any():
        rng = _np.random.default_rng(rng_seed)
        cnt = 0
        for _ in range(int(n_perm)):
            yp = y.copy()
            for g in ug:
                ix = _np.nonzero(grp == g)[0]
                yp[ix] = rng.permutation(y[ix])
            pr, _b = logo(yp)
            o2 = pr >= 0
            cnt += float((pr[o2] == yp[o2]).mean()) >= acc
        pp = float((1 + cnt) / (n_perm + 1))
    return {"accuracy": acc, "balanced_accuracy": float(_np.nanmean(recall)) if _np.isfinite(recall).any() else float("nan"),
            "chance": 1.0 / K, "majority": float(_np.bincount(y, minlength=K).max() / max(1, y.size)),
            "confusion": cm, "confusion_norm": cm / _np.maximum(rs, 1)[:, None], "per_class_recall": recall.tolist(),
            "per_group_accuracy": pga, "classes": classes, "n": int(y.size), "n_groups": len(ug), "n_dropped": n_drop,
            "backend": backend, "perm_p": pp}


def dbs_read_map_selftest(verbose=True):
    """Planted-effect tests for the DBS READ MAP section. Bars are stated here, before the first run, from the
    physics of each plant; a bar that turned out to be physically wrong is changed in place with the reason noted.

    T1  blank_mask_from_pulses: 125 Hz pulses with blank=2 blank 50 % (+-0.002), pulse and next sample True, neighbours
        False, out-of-range pulses ignored; 25 Hz blanks 10 %.
    T2  gap-tolerant spectra at 125 Hz / 4 ms blanking, 10 Hz (amp 1) + 25 Hz (amp 0.6) + weak white noise, 20 s:
        interpolation + Welch recovers alpha AND beta relative power within 10 % of the unblanked estimate and has
        no peak above 1 % of the main peak below 99 Hz away from 10/25 Hz (PASS bars). Lomb-Scargle is run on the same
        data and reported (INFO): it recovers the powers too but creates aliases at 125 - f.
    T2c pink fields (1/f and 1/f^2, 4 x 40 s) plus the sinusoids: theta/alpha/beta relative power within 10 % of
        unblanked; gamma bias reported (INFO) with the pure 45/60/75 Hz sinusoid recovery (known limit).
    T3  spike-field PPC through device_window_reads at 125 Hz blanking, 60 s: independent Poisson spikes give mean
        |ppc_excess| < 0.02 in every band; spikes locked to the alpha phase (rate x (1 + cos), pooled 160 Hz) give
        ppc_excess_alpha > 0.1 and gamma < 0.04. The FFT circular-shift null equals brute force to 1e-9.
    T4  pulse_locked_reliability, 150 isolated pulses, AR(1) noise, planted damped sinusoid, blank samples overwritten
        with a 1e3 artefact: observed within 0.12 of var_w / (var_w + 1) and > 0.35, null mean within +-0.05, split-half
        (Spearman-Brown) > 0.8; noise only: |reliability| < 0.05 and split-half |r| < 0.4; dense 125 Hz pulses set
        overlap_warning.
    T5  window_reliability: independent windows give |icc1| < 0.1 and sd_window within 0.1 of 1; stable rows (between
        SD 1, window SD 0.3) give icc1 within 0.07 of 0.917; AR(0.8) rows give lag1 within 0.1 of 0.8.
    T6  admissibility: a monotone read passes (rho = -1, no reversal, CI upper < -0.8); a saturating one has no
        overshoot and an overshooting one does; a read that reverses fails with reversal True.
    T7  detection_auc_normative: shift 2 SD with mild between-network spread gives AUC > 0.8 and CI low > 0.75; no
        shift gives AUC within 0.06 of 0.5 with CI covering 0.5; large between-network spread has heterogeneity_cost
        > 0.1.
    T8  rate_matched_excess: read a smooth function of rate with groups at different rates: raw_diff > 1, |matched| <
        0.12, |resid| < 0.08, |ancova| < 0.08. Plus a real group effect 0.8: matched within 0.15 of 0.8, ancova within
        0.1 of 0.8 with p < 0.01.
    T9  operator_identification: four planted classes: LOGO accuracy > 0.75, confusion rows sum to the class counts,
        shuffled labels 0.15 to 0.35, numpy fallback within 0.04 of sklearn, NaN rows dropped.
    T10 device_window_reads: rate within 5 %, Fano of Poisson in [0.8, 1.25], aperiodic slope of a 1/f^2 field within
        0.3 of -2, alpha relative power > 0.5 for an alpha oscillator, md_field_slope ratio for beta 2 vs 1 within 15 %
        of 2 with an uncoupled slope < 15 % of the coupled one, lag-1 read beats lag-0 for a one-bin-lagged field, and
        the table is IDENTICAL when every blanked sample is overwritten with garbage (blank samples are never read).
    Returns (all_passed, rows); rows are (name, got, 'PASS' | 'FAIL' | 'INFO')."""
    import numpy as _np
    from scipy.signal import butter, sosfiltfilt, hilbert, welch
    rows, ok = [], [True]

    def _chk(name, cond, got):
        ok[0] = ok[0] and bool(cond)
        rows.append((name, got, "PASS" if cond else "FAIL"))

    def _info(name, got):
        rows.append((name, got, "INFO"))

    fs = 500.0
    dt = 1.0 / fs
    rng = _np.random.default_rng(20261001)

    def pink(n, expo=1.0):
        fr = _np.fft.rfftfreq(n, 1.0 / fs)
        X = rng.standard_normal(fr.size) + 1j * rng.standard_normal(fr.size)
        amp = _np.zeros_like(fr)
        amp[1:] = fr[1:] ** (-expo / 2.0)
        x = _np.fft.irfft(X * amp, n)
        return x / x.std()

    def osc(n, lo, hi):
        sos = butter(4, [lo, hi], btype="band", fs=fs, output="sos")
        x = sosfiltfilt(sos, rng.standard_normal(n))
        return x / x.std()

    def relp(f, P, lo, hi, tot=(2.0, 80.0)):
        df = _np.median(_np.diff(f))
        return P[(f >= lo) & (f < hi)].sum() * df / (P[(f >= tot[0]) & (f < tot[1])].sum() * df)

    # ---- T1 blank mask
    n1 = 1000
    m = blank_mask_from_pulses(_np.arange(1, n1, 4), n1, 2)
    _chk("T1 125Hz blank fraction", abs(m.mean() - 0.5) < 0.002 and m[1] and m[2] and not m[3] and not m[4],
         "frac %.4f" % m.mean())
    m2 = blank_mask_from_pulses([n1 - 1, n1 + 5, -3], n1, 2)
    _chk("T1 edge pulses", m2.sum() == 1 and m2[n1 - 1], "blanked %d" % m2.sum())
    m3 = blank_mask_from_pulses(_np.arange(0, n1, 20), n1, 2)
    _chk("T1 25Hz blank fraction", abs(m3.mean() - 0.1) < 0.002, "frac %.4f" % m3.mean())

    # ---- T2 spectra: sinusoids + weak noise
    n2 = 10000
    t2 = _np.arange(n2) / fs
    x2 = (_np.sin(2 * _np.pi * 10 * t2 + 0.3) + 0.6 * _np.sin(2 * _np.pi * 25 * t2 + 1.1)
          + 0.02 * rng.standard_normal(n2))
    bl2 = blank_mask_from_pulses(_np.arange(0, n2, 4), n2, 2)
    f0, P0 = welch(x2, fs=fs, nperseg=250, noverlap=125)
    a0, b0 = relp(f0, P0, 8, 14), relp(f0, P0, 15, 30)
    f1, P1 = interp_welch_psd(x2, bl2, fs=fs, nperseg=250)
    a1, b1 = relp(f1, P1, 8, 14), relp(f1, P1, 15, 30)
    far = (f1 < 99) & (_np.abs(f1 - 10) > 4) & (_np.abs(f1 - 25) > 4)
    spur1 = float(P1[far].max() / P1.max())
    _chk("T2 interp+Welch rel power alpha/beta", abs(a1 / a0 - 1) < 0.10 and abs(b1 / b0 - 1) < 0.10,
         "alpha est/true %.3f, beta %.3f" % (a1 / a0, b1 / b0))
    _chk("T2 interp+Welch no spurious peak <99Hz", spur1 < 0.01, "max off-peak %.2e of main peak" % spur1)
    fl, Pl = gap_tolerant_psd(x2, bl2, fs=fs, method="ls", freqs=_np.arange(1.0, 140.01, 0.5), nperseg=250)
    farl = (fl < 99) & (_np.abs(fl - 10) > 4) & (_np.abs(fl - 25) > 4)
    hil = (fl >= 99)
    _info("T2 LS (rejected) rel power", "alpha est/true %.3f, beta %.3f" % (relp(fl, Pl, 8, 14) / a0, relp(fl, Pl, 15, 30) / b0))
    _info("T2 LS (rejected) spurious", "max off-peak <99Hz %.3f of peak, max >=99Hz %.3f at %.1f Hz"
          % (Pl[farl].max() / Pl.max(), Pl[hil].max() / Pl.max(), fl[hil][_np.argmax(Pl[hil])]))

    # ---- T2c pink fields
    for expo in (1.0, 2.0):
        rat = []
        for _ in range(4):
            n3 = 20000
            t3 = _np.arange(n3) / fs
            x3 = 1.5 * pink(n3, expo)
            bl3 = blank_mask_from_pulses(_np.arange(0, n3, 4), n3, 2)
            fa_, Pa = welch(x3, fs=fs, nperseg=250, noverlap=125)
            fb_, Pb = interp_welch_psd(x3, bl3, fs=fs, nperseg=250)
            rat.append([relp(fb_, Pb, *b) / relp(fa_, Pa, *b) for b in ((4, 8), (8, 14), (15, 30), (30, 80))])
        rat = _np.mean(rat, axis=0)
        _chk("T2c pink 1/f^%g rel power theta/alpha/beta" % expo, _np.all(_np.abs(rat[:3] - 1) < 0.10),
             "est/true theta %.3f alpha %.3f beta %.3f" % tuple(rat[:3]))
        _info("T2c pink 1/f^%g gamma bias (known limit)" % expo, "gamma est/true %.3f" % rat[3])
    gl = []
    for g in (45, 60, 75):
        xg = _np.sin(2 * _np.pi * g * t2) + 0.02 * rng.standard_normal(n2)
        fa_, Pa = welch(xg, fs=fs, nperseg=250, noverlap=125)
        fb_, Pb = interp_welch_psd(xg, bl2, fs=fs, nperseg=250)
        gl.append("%d Hz: %.2f" % (g, Pb[(fb_ >= 30) & (fb_ < 80)].sum() / Pa[(fa_ >= 30) & (fa_ < 80)].sum()))
    _info("T2c gamma sinusoid power recovered (known limit)", "; ".join(gl))

    # ---- T3 PPC
    n3 = 30000
    pulses3 = _np.arange(1, n3, 4)
    bl3 = blank_mask_from_pulses(pulses3, n3, 2)
    o3 = osc(n3, 8.5, 13.0)
    fld3 = o3 + 0.5 * pink(n3, 1.0)
    ph3 = _np.angle(hilbert(o3))
    lam0 = 160.0
    cnt_ind = rng.poisson(lam0 * dt, n3).astype(float)
    cnt_lock = rng.poisson(lam0 * dt * (1.0 + _np.cos(ph3))).astype(float)
    r_ind = device_window_reads(cnt_ind, fld3, bl3)
    r_lock = device_window_reads(cnt_lock, fld3, bl3)
    mex_ind = {b: float(_np.nanmean(r_ind["table"]["ppc_excess_" + b])) for b in DBS_BANDS}
    mex_lock = {b: float(_np.nanmean(r_lock["table"]["ppc_excess_" + b])) for b in DBS_BANDS}
    mraw_lock = float(_np.nanmean(r_lock["table"]["ppc_raw_alpha"]))
    _chk("T3 PPC independent spikes ~ 0", all(abs(v) < 0.02 for v in mex_ind.values()),
         "mean excess " + " ".join("%s %.4f" % kv for kv in mex_ind.items()))
    _chk("T3 PPC locked spikes > 0.1 (alpha), gamma < 0.04", mex_lock["alpha"] > 0.1 and abs(mex_lock["gamma"]) < 0.04,
         "excess alpha %.3f (raw %.3f) theta %.3f beta %.3f gamma %.3f" % (mex_lock["alpha"], mraw_lock,
                                                                         mex_lock["theta"], mex_lock["beta"], mex_lock["gamma"]))
    cc = rng.poisson(0.4, 60).astype(float)
    zz = _np.exp(1j * rng.uniform(0, 2 * _np.pi, 60))
    lmin = 7
    real, nul = _dbs_ppc_vs_circshift(cc, zz, lmin)
    N_, s2_ = cc.sum(), (cc * cc).sum()
    bf = _np.mean([(abs((_np.roll(cc, L) * zz).sum()) ** 2 - s2_) / (N_ * N_ - s2_) for L in range(lmin, 60 - lmin + 1)])
    _chk("T3 FFT circular-shift null equals brute force", abs(nul - bf) < 1e-9 and abs(
        real - (abs((cc * zz).sum()) ** 2 - s2_) / (N_ * N_ - s2_)) < 1e-9, "fft %.6f brute %.6f" % (nul, bf))

    # ---- T4 pulse-locked reliability
    n4, K4 = 40000, 150
    p4 = (_np.arange(K4) * 250 + 100 + rng.integers(-20, 21, K4)).astype(int)
    e = rng.standard_normal(n4)
    noise4 = _np.zeros(n4)
    for i in range(1, n4):
        noise4[i] = 0.6 * noise4[i - 1] + _np.sqrt(1 - 0.36) * e[i]
    tw = _np.arange(100)
    w4 = 4.0 * _np.exp(-tw / 25.0) * _np.sin(2 * _np.pi * tw / 40.0)
    f4 = noise4.copy()
    for p in p4:
        f4[p:p + 100] += w4
    bm4 = blank_mask_from_pulses(p4, n4, 2)
    f4a = f4.copy(); f4a[bm4] = 1e3                        # artefact in every blanked sample
    res = pulse_locked_reliability(f4a, p4, rng_seed=1)
    vw = float(w4[2:].var())
    r_exp = vw / (vw + 1.0)
    _chk("T4 evoked reliability recovers plant", abs(res["reliability"] - r_exp) < 0.12 and res["reliability"] > 0.35,
         "obs %.3f expected ~%.3f, blanks excluded" % (res["reliability"], r_exp))
    _chk("T4 shuffled-onset null ~ 0, split-half high", abs(res["null_mean"]) < 0.05 and res["split_half_sb"] > 0.8
         and res["p_value"] < 0.02 and res["null_clean"],
         "null %.3f +- %.3f, z %.1f, p %.3f, split-half r %.3f SB %.3f" % (res["null_mean"], res["null_sd"], res["z"],
                                                                      res["p_value"], res["split_half_r"], res["split_half_sb"]))
    f4n = noise4.copy(); f4n[bm4] = 1e3
    resn = pulse_locked_reliability(f4n, p4, rng_seed=2)
    _chk("T4 noise only ~ 0", abs(resn["reliability"]) < 0.05 and abs(resn["split_half_r"]) < 0.4 and resn["p_value"] > 0.01,
         "reliability %.3f (null %.3f), split-half r %.3f, p %.3f" % (resn["reliability"], resn["null_mean"],
                                                                    resn["split_half_r"], resn["p_value"]))
    dense = pulse_locked_reliability(noise4, _np.arange(200, 4000, 4), n_null=5)
    _chk("T4 dense pulses flag overlap", dense["overlap_warning"] and not _np.isfinite(
        pulse_locked_reliability(noise4, _np.arange(200, 4000, 4), min_isi=50, n_null=5)["reliability"]),
         "overlap_warning %s, median ISI %.0f" % (dense["overlap_warning"], dense["median_isi"]))

    # ---- T5 window reliability
    wr1 = window_reliability(rng.standard_normal((12, 60)))
    _chk("T5 independent windows", abs(wr1["icc1"]) < 0.1 and abs(wr1["sd_window"] - 1) < 0.1,
         "icc1 %.3f sd_window %.3f lag1 %.3f" % (wr1["icc1"], wr1["sd_window"], wr1["lag1_autocorr"]))
    wr2 = window_reliability(rng.standard_normal((12, 1)) * 1.0 + 0.3 * rng.standard_normal((12, 60)))
    _chk("T5 stable rows", abs(wr2["icc1"] - 1.0 / 1.09) < 0.07 and wr2["split_half_sb"] > 0.8,
         "icc1 %.3f (plant 0.917) sd_window %.3f split-half SB %.3f" % (wr2["icc1"], wr2["sd_window"], wr2["split_half_sb"]))
    ar = _np.zeros((10, 400))
    for i in range(10):
        ee = rng.standard_normal(400)
        for j in range(1, 400):
            ar[i, j] = 0.8 * ar[i, j - 1] + ee[j]
    _chk("T5 AR(0.8) lag1", abs(window_reliability(ar)["lag1_autocorr"] - 0.8) < 0.1,
         "lag1 %.3f" % window_reliability(ar)["lag1_autocorr"])
    _chk("T5 1-D input and NaN", _np.isfinite(window_reliability(_np.r_[rng.standard_normal(30), _np.nan])["sd_window"]),
         "ok")

    # ---- T6 admissibility
    dose = _np.arange(9, dtype=float)
    healthy = 1.0
    mono = healthy - 0.8 * _np.clip(1 - dose / 5.0, 0, None)                  # reaches healthy at the optimum, saturates
    over = mono.copy(); over[6:] = healthy + 0.15 * (dose[6:] - 5)             # then passes healthy and moves away
    rev = _np.array([0.2, 0.4, 0.65, 0.45, 0.8, 1.0, 1.0, 1.0, 1.0])           # distance 0.8 .8 .35 .55 .2 0 ...
    rep = lambda v: v[:, None] + 0.03 * rng.standard_normal((v.size, 25))
    a_m = admissibility(dose, rep(mono), healthy, 5, n_boot=300)
    _chk("T6 monotone read passes", a_m["pass"] and a_m["rho"] <= -0.99 and not a_m["reversal"] and a_m["rho_ci"][1] < -0.8
         and not a_m["overshoot"], "rho %.2f CI [%.2f, %.2f] reversal %s overshoot %s boot-pass %.2f"
         % (a_m["rho"], *a_m["rho_ci"], a_m["reversal"], a_m["overshoot"], a_m["pass_fraction_boot"]))
    a_o = admissibility(dose, rep(over), healthy, 5, n_boot=100)
    _chk("T6 overshoot flagged, still passes", a_o["overshoot"] and a_o["pass"] and a_o["crossed_at"] in (5, 6),
         "overshoot %s crossed_at %s pass %s" % (a_o["overshoot"], a_o["crossed_at"], a_o["pass"]))
    a_r = admissibility(dose, rep(rev), healthy, 5, n_boot=100)
    _chk("T6 reversing read fails", (not a_r["pass"]) and a_r["reversal"] and a_r["reversal_steps"] == [2],
         "rho %.2f reversal %s at steps %s pass %s" % (a_r["rho"], a_r["reversal"], a_r["reversal_steps"], a_r["pass"]))
    a_1 = admissibility(dose, mono, healthy, 5, n_boot=0)
    a_1r = admissibility(dose, rev, healthy, 5, n_boot=0, sd_window=0.1)
    _chk("T6 single read per dose, supplied sd", a_1["pass"] and a_1["sd_window_source"].startswith("none")
         and a_1r["reversal"] and not a_1r["pass"], "mono pass %s | reversing with sd 0.1: reversal %s" % (a_1["pass"], a_1r["reversal"]))

    # ---- T7 normative detection
    def nets(shift, sb, nn=6, nw=60):
        pat, ref = {}, {}
        for i in range(nn):
            mu = sb * rng.standard_normal()
            ref[i] = mu + rng.standard_normal(nw)
            pat[i] = mu + shift + rng.standard_normal(nw)
        return pat, ref
    d1 = detection_auc_normative(*nets(2.0, 0.2), n_boot=300)
    _chk("T7 shift 2 SD detected leave-one-network-out", d1["auc"] > 0.8 and d1["ci"][0] > 0.75,
         "AUC %.3f CI [%.3f, %.3f] self-ref %.3f" % (d1["auc"], *d1["ci"], d1["auc_self_reference"]))
    d0 = detection_auc_normative(*nets(0.0, 0.2), n_boot=300)
    _chk("T7 no shift gives chance", abs(d0["auc"] - 0.5) < 0.06 and d0["ci"][0] <= 0.5 <= d0["ci"][1],
         "AUC %.3f CI [%.3f, %.3f]" % (d0["auc"], *d0["ci"]))
    dh = detection_auc_normative(*nets(1.5, 3.0), n_boot=100)
    _chk("T7 between-network spread costs AUC", dh["heterogeneity_cost"] > 0.1,
         "LONO %.3f vs own-network reference %.3f (cost %.3f)" % (dh["auc"], dh["auc_self_reference"], dh["heterogeneity_cost"]))
    pv = {i: rng.standard_normal((40, 3)) + _np.array([2.0, 2.0, 2.0]) for i in range(4)}
    rv = {i: rng.standard_normal((40, 3)) for i in range(4)}
    _chk("T7 vector read", detection_auc_normative(pv, rv, n_boot=50)["auc"] > 0.8, "ok")

    # ---- T8 rate matched
    nr = 400
    lab = _np.r_[_np.zeros(nr), _np.ones(nr)]
    rate = _np.r_[rng.normal(40, 10, nr), rng.normal(60, 10, nr)]
    g = lambda r: 0.03 * r + 0.0003 * r ** 2
    rd = g(rate) + 0.2 * rng.standard_normal(2 * nr)
    q0 = rate_matched_excess(rd, rate, lab, n_perm=200)
    _chk("T8 pure function of rate ~ 0", q0["raw_diff"] > 1.0 and abs(q0["matched_excess"]) < 0.12
         and abs(q0["resid_effect"]) < 0.08 and abs(q0["ancova_effect"]) < 0.08,
         "raw %.2f matched %.3f (p %.2f) resid %.3f ancova %.3f +- %.3f, bins %d, frac_used %.2f"
         % (q0["raw_diff"], q0["matched_excess"], q0["matched_p"], q0["resid_effect"], q0["ancova_effect"],
            q0["ancova_se"], q0["n_bins_used"], q0["frac_used"]))
    ql = rate_matched_excess(rd, rate, _np.where(lab == 0, "healthy", "faulted"), n_perm=0)
    _chk("T8 string labels keep the sign", abs(ql["raw_diff"] - q0["raw_diff"]) < 1e-12 and ql["raw_diff"] > 0,
         "raw_diff %.3f" % ql["raw_diff"])
    q1 = rate_matched_excess(rd + 0.8 * lab, rate, lab, n_perm=200)
    _chk("T8 real group effect 0.8 survives", abs(q1["matched_excess"] - 0.8) < 0.15 and abs(q1["ancova_effect"] - 0.8) < 0.1
         and q1["ancova_p"] < 0.01 and q1["matched_p"] < 0.05,
         "matched %.3f (p %.3f) resid %.3f ancova %.3f (p %.1e)" % (q1["matched_excess"], q1["matched_p"],
                                                                    q1["resid_effect"], q1["ancova_effect"], q1["ancova_p"]))

    # ---- T9 operator identification
    cls = ["none", "level", "pattern", "drive"]
    mu_c = {"none": _np.zeros(6), "level": _np.array([2, 2, 0, 0, 0, 0.]), "pattern": _np.array([0, 0, 2, 2, 0, 0.]),
            "drive": _np.array([0, 0, 0, 0, 2, 2.])}
    Xo, yo, go = [], [], []
    for gi in range(6):
        off = 0.5 * rng.standard_normal(6)
        for c in cls:
            Xo.append(mu_c[c] + off + rng.standard_normal((30, 6)))
            yo += [c] * 30
            go += [gi] * 30
    Xo = _np.vstack(Xo); yo = _np.array(yo); go = _np.array(go)
    oi = operator_identification(Xo, yo, go, n_perm=10)
    _chk("T9 four operators identified, held-out network", oi["accuracy"] > 0.75 and oi["confusion"].sum(axis=1).tolist() == [180] * 4
         and oi["classes"] == cls and oi["perm_p"] <= 0.1,
         "acc %.3f bal %.3f chance %.2f perm p %.3f backend %s recall %s" % (oi["accuracy"], oi["balanced_accuracy"], oi["chance"],
                                                                          oi["perm_p"], oi["backend"],
                                                                          _np.round(oi["per_class_recall"], 2).tolist()))
    ys = yo.copy()
    for gi in range(6):
        ix = _np.nonzero(go == gi)[0]
        ys[ix] = rng.permutation(ys[ix])
    osh = operator_identification(Xo, ys, go)
    _chk("T9 shuffled labels near chance", 0.15 < osh["accuracy"] < 0.35, "acc %.3f" % osh["accuracy"])
    onp = operator_identification(Xo, yo, go, use_sklearn=False)
    _chk("T9 numpy fallback matches sklearn", onp["backend"] == "numpy" and abs(onp["accuracy"] - oi["accuracy"]) < 0.04,
         "numpy %.3f vs sklearn %.3f" % (onp["accuracy"], oi["accuracy"]))
    Xn = Xo.copy(); Xn[3, 2] = _np.nan
    _chk("T9 NaN rows dropped", operator_identification(Xn, yo, go)["n_dropped"] == 1, "ok")

    # ---- T10 device_window_reads
    nT = 30000
    bl = blank_mask_from_pulses(_np.arange(1, nT, 4), nT, 2)
    lam = 200.0
    cnt = rng.poisson(lam * dt, nT).astype(float)
    f2 = 1.0 * pink(nT, 2.0)
    r10 = device_window_reads(cnt, f2, bl)
    tb = r10["table"]
    _chk("T10 table shape and families", r10["X"].shape == (r10["meta"]["n_windows"], len(r10["names"])) and
         set(r10["families"]) == {"coupling", "reliability", "power", "rate", "ratio"} and
         all(n in tb for fam_ in r10["families"].values() for n in fam_),
         "%d windows x %d features, blank frac %.2f" % (r10["X"].shape[0], r10["X"].shape[1], r10["meta"]["blank_frac"]))
    _chk("T10 rate within 5 %", abs(_np.nanmean(tb["mua_rate"]) / lam - 1) < 0.05, "rate %.1f vs %.0f Hz" % (_np.nanmean(tb["mua_rate"]), lam))
    _chk("T10 Poisson Fano", 0.8 < _np.nanmean(tb["fano"]) < 1.25, "fano %.3f" % _np.nanmean(tb["fano"]))
    _chk("T10 aperiodic slope of 1/f^2 field", abs(_np.nanmedian(tb["aperiodic_slope"]) + 2.0) < 0.3,
         "median slope %.2f (plant -2)" % _np.nanmedian(tb["aperiodic_slope"]))
    ra = device_window_reads(cnt_ind, fld3, bl3)
    _chk("T10 alpha oscillator in relative power", _np.nanmedian(ra["table"]["relpow_alpha"]) > 0.5,
         "theta %.2f alpha %.2f beta %.2f gamma %.3f" % tuple(_np.nanmedian(ra["table"]["relpow_" + b]) for b in DBS_BANDS))
    # coupling slope: field bins proportional to the realised MD count of the same (or previous) 20 ms bin
    nb_ = nT // 10
    cb_full = cnt[:nb_ * 10].reshape(nb_, 10).sum(axis=1)

    def coupled(beta, lag=0):
        v = beta * _np.roll(cb_full, lag) / (10 * dt)
        return _np.repeat(v, 10)[:nT] + 0.5 * pink(nT, 1.0) if nT == nb_ * 10 else None
    s1 = device_window_reads(cnt, coupled(1.0), bl)["table"]
    s2 = device_window_reads(cnt, coupled(2.0), bl)["table"]
    s0 = device_window_reads(cnt, 0.5 * pink(nT, 1.0), bl)["table"]
    m1_, m2_, m0_ = (_np.nanmean(s["md_field_slope"]) for s in (s1, s2, s0))
    _chk("T10 md_field_slope scales with coupling", abs(m2_ / m1_ - 2.0) < 0.3 and abs(m0_) < 0.15 * abs(m1_) and
         _np.nanmean(s1["md_field_r"]) > 0.2 and abs(_np.nanmean(s0["md_field_r"])) < 0.1,
         "slope beta=1 %.4f, beta=2 %.4f (ratio %.2f), uncoupled %.4f | r %.2f vs %.2f" % (
             m1_, m2_, m2_ / m1_, m0_, _np.nanmean(s1["md_field_r"]), _np.nanmean(s0["md_field_r"])))
    fl1 = coupled(2.0, lag=1)
    l0 = _np.nanmean(device_window_reads(cnt, fl1, bl, slope_lag_bins=0)["table"]["md_field_r"])
    l1_ = _np.nanmean(device_window_reads(cnt, fl1, bl, slope_lag_bins=1)["table"]["md_field_r"])
    _chk("T10 slope_lag_bins finds a one-bin lag", l1_ > l0 + 0.1, "r lag0 %.3f, lag1 %.3f" % (l0, l1_))
    garbage_f, garbage_c = f2.copy(), cnt.copy()
    garbage_f[bl] = 1e6
    garbage_c[bl] = 50.0
    rg = device_window_reads(garbage_c, garbage_f, bl)
    same = all(_np.allclose(rg["table"][k], tb[k], equal_nan=True, rtol=1e-9, atol=1e-12) for k in tb)
    _chk("T10 blanked samples are never read", same, "table identical with 1e6 / 50-spike garbage in every blank")
    rls = device_window_reads(cnt, f2, bl, spec_method="ls", nperseg=250)
    _chk("T10 spec_method='ls' runs", _np.isfinite(rls["table"]["relpow_alpha"]).any(), "diagnostic path ok")

    # T11: two-field rolling summaries read only completed windows and ignore blanked samples.
    xf11 = rng.standard_normal(1500)
    bm11 = blank_mask_from_pulses(_np.arange(1, 1500, 4), 1500, 2)
    ff11 = device_window_reads(None, xf11, bm11, md_field=xf11)
    _chk("T11 identical two fields", _np.allclose(ff11["table"]["field_r"], 1.0) and
         all(_np.allclose(ff11["table"][fam_ + "_" + band], 1.0) for fam_ in ("phasecoh_ff", "ampcoh_ff") for band in DBS_BANDS),
         "same-channel phase and amplitude coherence = 1")
    future11 = xf11.copy(); future11[1000:] = rng.standard_normal(500) * 1000.0
    rf11 = device_window_reads(None, future11, bm11, md_field=future11)
    past11 = ff11["t_end"] <= 1000
    _chk("T11 no future-window leakage", all(_np.array_equal(ff11["table"][k][past11], rf11["table"][k][past11]) for k in ff11["names"]),
         "changing every sample after t_end leaves all prior reads bit-identical")
    bad11 = xf11.copy(); bad11[bm11] = 1e9
    rb11 = device_window_reads(None, bad11, bm11, md_field=bad11)
    _chk("T11 blanked currents never read", _np.array_equal(ff11["X"], rb11["X"]), "all two-field features unchanged by blanked garbage")
    _chk("T11 no MUA/task inputs", not any("mua" in k or "ppc" in k for k in ff11["names"]) and
         _np.array_equal(ff11["t_end"], _np.arange(500, 1501, 250)), "two contacts only; decision timestamps are window ends")
    const11 = device_window_reads(None, _np.ones(1500), bm11, md_field=_np.ones(1500))
    _chk("T11 constant coupling undefined", all(_np.isnan(const11["table"][k]).all() for k in const11["families"]["coupling"]),
         "constant-field coupling is NaN, not perfect phase locking")

    if verbose:
        for nm, got, st in rows:
            print("  [DBS-READMAP-SELFTEST] %-52s %-4s %s" % (nm, st, got))
        print("  [DBS-READMAP-SELFTEST] OVERALL: %s" % ("PASS" if ok[0] else "FAIL"))
    return ok[0], rows


# PROBED (ACTIVE) READ: features of the field's answer to the probe device's own pulses (2026-10-10, whipper
EVOKED_TIME_FREQ = ("decay_tau_ms", "resonance_hz", "early_peak_ms", "late_peak_ms", "pole_tau_ms", "pole_hz")
EVOKED_RATIOS = ("late_over_early", "slow_over_fast", "paired_pulse_ratio")
EVOKED_FEATURES = EVOKED_TIME_FREQ + EVOKED_RATIOS
# The probe is part of the measurement, not a neutral ruler (whipper 2026-10-10: Wiest et al. 2023, evoked resonant
# activity depends on stimulation frequency, current, pulse history and medication; UNVERIFIED AT SOURCE). Every
# feature set carries the settings it was computed under, and two sets are compared only under one setting.
EVOKED_PROBE_REQUIRED = ("form", "target", "amp", "freq_hz")    # dbs_stimulation.PulsePatternDevice.describe() keys
EVOKED_PROBE_IGNORED = ("seed", "seeds", "B")                   # per-chain bookkeeping, not a probe setting
EVOKED_PROBE_RATE_RTOL = 0.10    # instrument guard: two logs under one declared setting must agree on pulse rate


def evoked_probe_signature(probe):
    """Canonical text of a declared probe setting (describe() dict, seeds dropped). Raises when there is none.
    A per-network calibrated amplitude (dbs_eval --probe_k_sigma x that net's MD1 field sigma) differs between nets
    by design: declare the protocol (e.g. amp "k_sigma=1.0") if nets are to be compared under it."""
    import json as _json
    if not isinstance(probe, dict):
        raise ValueError("refusing: evoked features need the probe settings they are computed under, got %r" % (probe,))
    miss = [k for k in EVOKED_PROBE_REQUIRED if k not in probe]
    if miss:
        raise ValueError("refusing: probe settings lack %s" % miss)
    return _json.dumps({k: v for k, v in probe.items() if k not in EVOKED_PROBE_IGNORED}, sort_keys=True, default=str)


def evoked_same_probe(*items, rate_rtol=EVOKED_PROBE_RATE_RTOL):
    """Refuse to compare evoked features across probe settings. items: evoked_response_features outputs or declared
    probe dicts. Declared settings must be identical; two outputs must also agree on the logged pulse rate (within
    rate_rtol) and on whether the log holds pulse pairs. Returns the shared signature."""
    sig, logs = [], []
    for it in items:
        pr = it.get("probe") if isinstance(it, dict) and isinstance(it.get("probe"), dict) and "signature" in it["probe"] else None
        sig.append(pr["signature"] if pr else evoked_probe_signature(it))
        if pr:
            logs.append(pr["log"])
    if len(set(sig)) > 1:
        raise ValueError("refusing to compare evoked features across probe settings: %s" % sorted(set(sig)))
    if logs:
        r = [lg["rate_hz"] for lg in logs]
        if max(r) > (1 + rate_rtol) * min(r) or len({lg["n_pairs"] > 0 for lg in logs}) > 1:
            raise ValueError("refusing: one declared probe setting but the pulse logs differ (rate %s Hz, pairs %s)"
                             % ([round(x, 3) for x in r], [lg["n_pairs"] for lg in logs]))
    return sig[0]


def evoked_response_features(x, pulse, probe=None, fs=500.0, pre_ms=20.0, post_ms=400.0, early_ms=(4.0, 30.0),
                             late_ms=(60.0, 300.0), relax_ms=(30.0, 400.0), band=(2.0, 80.0), n_modes=2, env_floor=0.1,
                             pair_ipi_ms=(40.0, 300.0), min_epochs=5):
    """Evoked-response features of ONE contact from the PROBE pulse log only (dbs_eval.py:104 probe device,
    1 Hz single pulses +-25 % jitter; log at :349), never from the therapeutic train.
      x      [R, T] field rows, time on axis 1; NaN = blanked sample (P04Channel's default fill)
      pulse  [R, T] bool, True at a probe pulse sample
      probe  the declared probe setting (PulsePatternDevice.describe() dict); REQUIRED. out["probe"] carries it with
             the log's own pulse rate and pair count; compare two outputs only through evoked_same_probe
    A SINGLE epoch is a pulse with no other probe pulse within post_ms before or after it; a PAIR is a pulse
    whose next pulse follows at an IPI inside pair_ipi_ms, both isolated otherwise. Each epoch is
    baseline-subtracted on its own pre_ms window (this also removes the Mazzoni field's DC); the evoked response
    e is the nan-mean over epochs, lag by lag. Features of e (lag 0 = pulse sample):
      early_peak_ms / late_peak_ms  argmax |e| inside early_ms / late_ms (parabolic sub-sample vertex)
      decay_tau_ms     -1 / slope of a line through log |hilbert(e)| over relax_ms, from the envelope's peak to
                       its first fall below env_floor x that peak (a relative floor, so scale-free). An energy-tail
                       definition was tried first and read 44 ms on a 60 ms 10 Hz response (sin^2 ripple); dropped.
      resonance_hz     peak of |FFT(e * hann)| over relax_ms inside band (parabolic vertex on log magnitude)
      pole_tau_ms, pole_hz   slowest stable pole of a rank-n_modes matrix-pencil fit to e over relax_ms (SVD
                       truncation discards the noise subspace; a least-squares AR(4) was tried first and shrank a
                       60 ms pole to 23 ms under averaged red noise, the errors-in-variables bias; dropped)
      late_over_early  integrated |e| over late_ms / over early_ms (rectified: the signed E answer integrates
                       to about zero, fig2_pulse_characterization note)
      slow_over_fast   RMS of e over late_ms / peak |e| over early_ms (the amplitude-ratio candidate)
      paired_pulse_ratio  peak |e2| / peak |e1| over early_ms on pair-averaged responses, e2 with the
                       single-pulse response's tail at lag IPI subtracted (needs >= min_epochs singles too)
      evoked_peak_abs  peak |e| over early_ms: an AMPLITUDE, reported as the positive control of a gain change
    A feature the log cannot support is None with its reason in out["unavailable"]; nothing is improvised
    (paired_pulse_ratio from single pulses in particular)."""
    psig = evoked_probe_signature(probe)
    x = np.asarray(x, float)
    p = np.asarray(pulse) > 0
    if x.ndim == 1:
        x, p = x[None], p[None]
    if x.shape != p.shape:
        raise ValueError("field rows %s and pulse log %s differ in shape" % (x.shape, p.shape))
    if pair_ipi_ms[0] <= early_ms[1]:
        raise ValueError("pair IPI must exceed the early window, or the first response's early peak holds the second pulse")
    R, T = x.shape
    ms = lambda v: int(round(v * fs / 1000.0))
    npre, npost = ms(pre_ms), ms(post_ms)
    singles, pairs, ipis = [], [], []
    for r in range(R):
        tt = np.flatnonzero(p[r])
        for i, t in enumerate(tt):
            prev = tt[i - 1] if i > 0 else -10 ** 9
            nxt = tt[i + 1] if i + 1 < len(tt) else 10 ** 9
            nx2 = tt[i + 2] if i + 2 < len(tt) else 10 ** 9
            if nxt < 10 ** 9:
                ipis.append(int(nxt - t))
            if t < npre or t - prev <= npost:
                continue
            if nxt - t > npost and t + npost <= T:
                singles.append((r, t))
            elif ms(pair_ipi_ms[0]) <= nxt - t <= ms(pair_ipi_ms[1]) and nx2 - nxt > npost and nxt + npost <= T:
                pairs.append((r, t, nxt))

    def ep(r, t0, tb):
        b = np.nanmean(x[r, tb - npre:tb]) if np.isfinite(x[r, tb - npre:tb]).any() else np.nan
        return x[r, t0:t0 + npost] - b

    def avg(E):
        E = np.asarray([e for e in E if np.isfinite(e).any()])
        if not len(E):
            return None, 0
        with np.errstate(all="ignore"):
            m = np.nanmean(E, axis=0) if len(E) else None
        bad = ~np.isfinite(m)
        if bad.all():
            return None, len(E)
        if bad.any():
            k = np.arange(len(m))
            m = m.copy()
            m[bad] = np.interp(k[bad], k[~bad], m[~bad])
        return m, len(E)

    out = {"n_single": len(singles), "n_pairs": len(pairs), "unavailable": {},
           "min_ipi_ms": (min(ipis) * 1000.0 / fs) if ipis else None}
    out["probe"] = {"declared": {k: v for k, v in probe.items() if k not in EVOKED_PROBE_IGNORED}, "signature": psig,
                    "log": {"n_pulses": int(p.sum()), "rate_hz": float(p.sum()) * fs / (R * T), "n_pairs": len(pairs)}}
    for f in EVOKED_FEATURES + ("evoked_peak_abs",):
        out[f] = None
    e, n = avg([ep(r, t, t) for r, t in singles]) if singles else (None, 0)
    ea, eb = ms(early_ms[0]), ms(early_ms[1]) + 1
    la, lb = ms(late_ms[0]), ms(late_ms[1]) + 1
    ra, rb_ = ms(relax_ms[0]), min(ms(relax_ms[1]), npost)

    def vtx(y, i):                                  # parabolic vertex offset in samples, scale-free
        if 0 < i < len(y) - 1:
            d = y[i - 1] - 2 * y[i] + y[i + 1]
            return 0.5 * (y[i - 1] - y[i + 1]) / d if d != 0 else 0.0
        return 0.0

    if e is None or n < min_epochs:
        why = "NOT AVAILABLE: %d isolated single probe pulses (need >= %d; post window %g ms)" % (n, min_epochs, post_ms)
        for f in EVOKED_FEATURES[:-1] + ("evoked_peak_abs",):
            out["unavailable"][f] = why
    else:
        a = np.abs(e)
        i1 = ea + int(np.argmax(a[ea:eb]))
        i2 = la + int(np.argmax(a[la:lb]))
        out["early_peak_ms"] = (i1 + vtx(a, i1)) * 1000.0 / fs
        out["late_peak_ms"] = (i2 + vtx(a, i2)) * 1000.0 / fs
        out["evoked_peak_abs"] = float(a[i1])
        out["late_over_early"] = float(a[la:lb].sum() / a[ea:eb].sum())
        out["slow_over_fast"] = float(np.sqrt(np.mean(e[la:lb] ** 2)) / a[i1])
        from scipy.signal import hilbert
        seg = e[ra:rb_]
        env = np.abs(hilbert(e))[ra:rb_]
        i0 = int(np.argmax(env))
        below = np.flatnonzero(env[i0:] < env_floor * env[i0])
        i1 = i0 + (int(below[0]) if len(below) else len(env) - i0)
        if i1 - i0 >= 4 and env[i0] > 0:
            sl = np.polyfit(np.arange(i0, i1) * 1000.0 / fs, np.log(env[i0:i1]), 1)[0]
            out["decay_tau_ms"] = float(-1.0 / sl) if sl < 0 else None
        if out["decay_tau_ms"] is None:
            out["unavailable"]["decay_tau_ms"] = "NOT AVAILABLE: the relaxation envelope does not decay inside relax_ms"
        nf = 4096
        F = np.abs(np.fft.rfft(seg * np.hanning(len(seg)), n=nf))
        fr = np.fft.rfftfreq(nf, 1.0 / fs)
        ib = np.flatnonzero((fr >= band[0]) & (fr <= band[1]))
        ik = int(ib[np.argmax(F[ib])])
        out["resonance_hz"] = float((ik + vtx(np.log(F + 1e-300), ik)) * fs / nf)
        Lp = len(seg) // 2
        Vh = np.linalg.svd(np.lib.stride_tricks.sliding_window_view(seg, Lp + 1), full_matrices=False)[2]
        V = Vh[:int(n_modes)].T
        z = np.linalg.eigvals(np.linalg.pinv(V[:-1]) @ V[1:])
        z = z[np.abs(z) < 1]
        if len(z):
            zd = z[np.argmax(np.abs(z))]
            out["pole_tau_ms"] = float(-1000.0 / (fs * np.log(np.abs(zd))))
            out["pole_hz"] = float(abs(np.angle(zd)) * fs / (2 * np.pi))
        else:
            out["unavailable"]["pole_tau_ms"] = out["unavailable"]["pole_hz"] = "NOT AVAILABLE: no stable AR pole"
    if len(pairs) < min_epochs:
        out["unavailable"]["paired_pulse_ratio"] = (
            "NOT AVAILABLE: the probe log holds %d pulse pairs with IPI %g-%g ms (need >= %d; min IPI observed %s ms). "
            "Needs a paired-pulse probe pattern; never improvised from single pulses."
            % (len(pairs), pair_ipi_ms[0], pair_ipi_ms[1], min_epochs,
               "%.0f" % out["min_ipi_ms"] if out["min_ipi_ms"] is not None else "none"))
    elif e is None or n < min_epochs:
        out["unavailable"]["paired_pulse_ratio"] = "NOT AVAILABLE: no single-pulse response to subtract the first pulse's tail"
    else:
        r1, _ = avg([ep(r, t1, t1) for r, t1, t2 in pairs])
        r2, _ = avg([ep(r, t2, t1) - e[t2 - t1:t2 - t1 + npost] if t2 - t1 + npost <= len(e) else
                     np.r_[ep(r, t2, t1)[:len(e) - (t2 - t1)] - e[t2 - t1:], np.full(t2 - t1, np.nan)]
                     for r, t1, t2 in pairs])
        out["paired_pulse_ratio"] = float(np.max(np.abs(r2[ea:eb])) / np.max(np.abs(r1[ea:eb])))
    return out


# =====================================================================================================================
# REGION CONNECTIVITY PANEL (2026-10-04). USER: "do more connectivity comparison between the regions to see what the
# connectivity should look like or what would be relevant to the operator as target model validation", after asking
# whether the controls were too stringent. Four like-for-like reads on SPIKES ONLY: the mouse PFC field (tt9-16 LFP)
# fails the common-source field rule in all four sessions, so no read here touches it.
# CONTROLS KEPT, each removing a named false positive: condition-mean removal (task-locked co-modulation is not
# coupling); rank-matched per-unit rate thinning of the model to the mouse units (count correlations and split-half
# variances grow with rate); equal trial and unit counts (pseudo-sessions); the common-source spike mask upstream.
# CONTROLS DROPPED HERE BY DESIGN: the jitter correction (it isolates monosynaptic timing and none of these reads claims
# a synapse) and the per-session resolution rule (replaced by one CI pooled over sessions, per-session values shown).
MM_CONN_READS = {
    "xnc": {"name": "MD-PFC cross-area noise correlation",
            "what": "Pearson r across trials of condition-removed window spike counts, every MD unit x PFC unit pair, "
                    "mean over pairs", "windows": ("delay", "choice"),
            "anchor": "descriptive; no published mouse value for this pairing"},
    "mdnc": {"name": "MD state x PFC-PFC noise correlation at matched PFC rate (MAIN_req M2)",
             "what": "mean PFC pair r on top-tercile minus bottom-tercile MD-rate trials (tercile within condition), each "
                     "PFC cell binomially thinned in the higher tercile to its lower-tercile mean",
             "windows": ("delay", "choice"), "prediction": "positive",
             "anchor": "Schmitt 2017 Fig 3c (SSFO raises RS connectivity ~+27% with no RS rate change); this is the "
                       "natural-fluctuation analogue, not the manipulation"},
    "log2gain": {"name": "MD state x PFC response gain",
                 "what": "0.5 log2(S_top / S_bot), S = cross-half covariance of condition x 100-ms-bin PFC means summed "
                         "over cells (signal variance, noise-free), tercile of task-window MD count within condition; "
                         "read beside log2rate = log2(mean rate top / bottom)", "windows": ("task",),
                 "prediction": "multiplicative gain: log2gain > 0 and close to log2rate; additive offset: log2gain ~ 0 "
                               "while log2rate > 0",
                 "anchor": "the operator claim itself (MD multiplicative gain onto PFC); no published mouse value"},
    "group_delay": {"name": "MD multi-unit vs PFC multi-unit group delay, positive = MD leads",
                    "what": "md_spike_field_group_delay_ms with the pooled PFC spike count as its 'field', trials pooled "
                            "over sessions; delay 8-45 Hz, choice 5-60 Hz (a 200 ms window needs the wider band for the "
                            "cross-resolution guard to form)", "windows": ("delay", "choice"),
                    "readable": "r2 >= 0.5 and unwrap_safe; otherwise UNREADABLE, never a value",
                    "anchor": "Bolkan 2017 Fig 3 (MD leads in the delay, PFC leads at choice) measured with a different "
                              "instrument (PFC spikes vs MD LFP, beta PPC shift), so direction only"},
}
MM_CONN_RULE = ("Fixed 2026-10-04 before any value was read. MOUSE = the 4 clean sessions pooled (pair-weighted means, "
                "summed signal variances), 95% CI from a trial bootstrap stratified by condition within each session; "
                "per-session values reported. MODEL = each v2 seed, mean over 10 pseudo-session sets matched to the "
                "mouse sessions in trials, MD and PFC unit counts and rank-matched per-unit rates. MATCH = at least 2 of "
                "3 seed means inside the mouse 95% CI. Otherwise, if the mouse CI excludes 0: SAME SIGN (at least 2 of 3 "
                "seeds share the mouse sign) or DIFFERENT; if it includes 0: OUTSIDE MOUSE RANGE. MDE = 2.8 x the mouse "
                "bootstrap SD. EXCEPTION, fixed the same day before any value was read: log2gain takes its CI from a bootstrap over "
                "PFC cells (per-cell signal variances on the full trial set), because duplicated trials in a trial "
                "bootstrap land in both halves and leak noise variance into the split-half covariance.")


def _conn_resid(X, cond):
    """Counts [N, n] minus each condition's mean, per column."""
    R = np.asarray(X, np.float64).copy()
    for c in np.unique(cond):
        m = cond == c
        R[m] -= R[m].mean(0)
    return R


def _conn_r(A, B=None):
    """Pearson r across trials (rows). A [N, a] vs B [N, b] -> a*b values; B None -> the a(a-1)/2 within-A pairs.
    A zero-variance (silent) column gives NaN for its pairs, never 0."""
    def _z(M):
        M = M - M.mean(0)
        s = M.std(0)
        return M / np.where(s > 0, s, np.nan)
    ZA = _z(A)
    if B is None:
        return (ZA.T @ ZA / A.shape[0])[np.triu_indices(A.shape[1], 1)]
    return (ZA.T @ _z(B) / A.shape[0]).ravel()


def _conn_boot_idx(cond, rng):
    """Trial bootstrap stratified by condition (every condition keeps its trial count)."""
    return np.concatenate([rng.choice(w, w.size) for w in (np.flatnonzero(cond == c) for c in np.unique(cond))])


def _conn_terciles(x, cond, rng):
    """(bottom, top) thirds of x WITHIN each condition; ties broken at random because MD counts are integers."""
    bot, top = [], []
    for c in np.unique(cond):
        w = np.flatnonzero(cond == c)
        k = w.size // 3
        if k < 2:
            continue
        o = w[np.lexsort((rng.random(w.size), x[w]))]
        bot.append(o[:k])
        top.append(o[-k:])
    if not bot:
        raise ValueError("no condition has the 6 trials a tercile split needs")
    return np.concatenate(bot), np.concatenate(top)


def region_connectivity_reads(cnt_md, cnt_pfc, cond, windows, task_window, bin_frames=5, rng=None):
    """ONE estimate of the panel's three count-based reads (MM_CONN_READS xnc, mdnc, log2gain) on ONE session or
    pseudo-session; call it on a bootstrap-resampled trial set for a CI. cnt_md [F, N, n_md] and cnt_pfc [F, N, n_pfc]
    are 20-ms counts, cond [N] the condition id, windows {name: (f0, f1)} in frames, task_window (f0, f1) for the gain
    read. Returns RAW SUMS so sessions pool exactly: pass a list of these to region_connectivity_pool."""
    rng = np.random.default_rng(0) if rng is None else rng
    cond = np.asarray(cond)
    out = {}
    for w, (f0, f1) in windows.items():
        X = cnt_md[f0:f1].sum(0).astype(np.float64)
        Y = cnt_pfc[f0:f1].sum(0).astype(np.float64)
        r = _conn_r(_conn_resid(X, cond), _conn_resid(Y, cond))
        out["xnc_sum|" + w], out["xnc_n|" + w] = float(np.nansum(r)), int(np.isfinite(r).sum())
        bot, top = _conn_terciles(X.sum(1), cond, rng)
        Yb, Yt = Y[bot], Y[top]
        mb, mt = Yb.mean(0), Yt.mean(0)
        pt = np.where(mt > mb, mb / np.where(mt > 0, mt, 1.0), 1.0)          # thin the higher tercile down
        pb = np.where(mb > mt, mt / np.where(mb > 0, mb, 1.0), 1.0)
        Yt = rng.binomial(Yt.astype(np.int64), pt).astype(np.float64)
        Yb = rng.binomial(Yb.astype(np.int64), pb).astype(np.float64)
        rt, rb = _conn_r(_conn_resid(Yt, cond[top])), _conn_r(_conn_resid(Yb, cond[bot]))
        ok = np.isfinite(rt) & np.isfinite(rb)
        out["mdnc_dsum|" + w], out["mdnc_n|" + w] = float((rt[ok] - rb[ok]).sum()), int(ok.sum())
        out["mdnc_top_sum|" + w], out["mdnc_bot_sum|" + w] = float(rt[ok].sum()), float(rb[ok].sum())
    f0, f1 = task_window
    nb = (f1 - f0) // bin_frames
    C = cnt_pfc[f0:f0 + nb * bin_frames].astype(np.float64)
    C = C.reshape(nb, bin_frames, *C.shape[1:]).sum(1)                           # [nb, N, n_pfc]
    bot, top = _conn_terciles(cnt_md[f0:f1].sum((0, 2)).astype(np.float64), cond, rng)
    for tag, sel in (("top", top), ("bot", bot)):
        A, B = [], []
        for c in np.unique(cond[sel]):
            w_ = rng.permutation(sel[cond[sel] == c])
            h = w_.size // 2
            if h < 1:
                continue
            A.append(C[:, w_[:h]].mean(1))
            B.append(C[:, w_[h:2 * h]].mean(1))
        A, B = np.stack(A), np.stack(B)                                              # [n_cond, nb, n_pfc]
        A, B = A - A.mean((0, 1)), B - B.mean((0, 1))
        out["gain_Scells|" + tag] = (A * B).mean((0, 1))                          # per PFC cell, for a cell bootstrap
        out["gain_ratecells|" + tag] = C[:, sel].mean((0, 1))
        out["gain_S|" + tag] = float(out["gain_Scells|" + tag].sum())
        out["gain_rate|" + tag] = float(out["gain_ratecells|" + tag].sum())
    return out


def region_connectivity_pool(est_list):
    """Pool region_connectivity_reads outputs over sessions: pair-weighted mean r, summed signal variances."""
    S = {k: sum(e[k] for e in est_list) for k in est_list[0] if "cells|" not in k}
    v = {}
    for k in S:
        w = k.split("|")[1]
        if k.startswith("xnc_sum|"):
            v["xnc|" + w] = S[k] / max(S["xnc_n|" + w], 1)
        elif k.startswith("mdnc_dsum|"):
            n = max(S["mdnc_n|" + w], 1)
            v["mdnc|" + w] = S[k] / n
            v["mdnc_top|" + w], v["mdnc_bot|" + w] = S["mdnc_top_sum|" + w] / n, S["mdnc_bot_sum|" + w] / n
    st, sb, rt, rb = S["gain_S|top"], S["gain_S|bot"], S["gain_rate|top"], S["gain_rate|bot"]
    v["log2gain|task"] = float(0.5 * np.log2(st / sb)) if st > 0 and sb > 0 else float("nan")
    v["log2rate|task"] = float(np.log2(rt / rb)) if rt > 0 and rb > 0 else float("nan")
    return v


def region_group_delay(md2_list, pfc2_list, frames, bands=None, n_boot=50, rng_seed=0):
    """MM_CONN_READS group_delay: MD multi-unit vs PFC multi-unit group delay with trials pooled over sessions, through
    md_spike_field_group_delay_ms (the pooled PFC spike count plays its 'field'; POSITIVE = MD LEADS). md2_list items
    [T, N, n_md] 2-ms spikes, pfc2_list items [T, N] pooled 2-ms PFC counts, frames {"cue_off", "stim_on", "resp_off"}
    in 20-ms frames (arrays are cut at resp_off). A bootstrap draw counts only if it is readable (unwrap_safe)."""
    bands = bands or {"delay": (8.0, 45.0), "choice": (5.0, 60.0)}
    T = int(frames["resp_off"]) * 10
    md = np.concatenate([np.asarray(m[:T], np.float64).sum(2, keepdims=True) for m in md2_list], axis=1)
    pf = np.concatenate([np.asarray(p[:T], np.float64) for p in pfc2_list], axis=1)
    base = {"fs_substep_hz": np.array(500.0), "epoch_cue_stimulus_on": np.array(2),
            "epoch_cue_stimulus_off": np.array(int(frames["cue_off"])),
            "epoch_stimulus_on": np.array(int(frames["stim_on"])), "epoch_response_off": np.array(int(frames["resp_off"]))}
    rng, B, out = np.random.default_rng(rng_seed), md.shape[1], {}
    for w, band in bands.items():
        r = md_spike_field_group_delay_ms(dict(base, spk=md, lfp=pf), band=band, window=w, spike_key="spk",
                                          lfp_key="lfp", n_trials=B)
        r.pop("phase_curve", None)
        bt = []
        for b in range(n_boot):
            ix = rng.integers(0, B, B)
            rb = md_spike_field_group_delay_ms(dict(base, spk=md[:, ix], lfp=pf[:, ix]), band=band, window=w,
                                               spike_key="spk", lfp_key="lfp", n_trials=B, rng_seed=b)
            ok_b = "error" not in rb and rb.get("unwrap_safe") and rb.get("r2", 0) >= 0.5   # same rule as the point
            bt.append(rb["group_delay_ms"] if ok_b else float("nan"))
        r["boot_ms"] = bt
        r["readable"] = bool("error" not in r and r.get("unwrap_safe") and r.get("r2", 0) >= 0.5)
        out[w] = r
    return out


def _conn_detrend(R, block, order, half=10):
    """Subtract from each trial, per column, the mean of its +-half neighbouring trials in the same block (time order,
    self excluded). Returns (detrended, inflation): subtracting an independent neighbour mean inflates white-noise
    variance by 1 + 1/n_neighbours, so a Fano divided by `inflation` is comparable across mouse and model."""
    R = np.asarray(R, np.float64)
    out, infl = np.empty_like(R), np.empty(R.shape[0])
    for b in np.unique(block):
        w = np.flatnonzero(block == b)
        w = w[np.argsort(np.asarray(order)[w], kind="stable")]
        X = R[w]
        cs = np.vstack([np.zeros((1, X.shape[1])), np.cumsum(X, 0)])
        i = np.arange(w.size)
        lo, hi = np.maximum(0, i - half), np.minimum(w.size, i + half + 1)
        n_nb = hi - lo - 1                                   # a lone trial has no neighbours: no subtraction, no inflation
        k = np.maximum(n_nb, 1)
        out[w] = X - (cs[hi] - cs[lo] - X) / k[:, None]
        infl[w] = np.where(n_nb > 0, 1.0 + 1.0 / k, 1.0)
    return out, float(infl.mean())


def trial_variability_reads(counts, cond, block=None, order=None, half=10, min_mean=0.5):
    """Trial-to-trial variability of window spike counts [N, n] (2026-10-04, MAIN_req: the device reads rest on it).
    Fano per unit = condition-removed variance / mean count (units with mean >= min_mean); noise correlation = Pearson
    r of every unit pair. Both RAW (condition-removed) and DRIFT-REMOVED (_conn_detrend, +-half trials within block,
    Fano corrected for the neighbour-mean inflation). Model trials carry no session order, so pass block=ctx and the
    trial index as order and the SAME procedure runs on both sides."""
    counts, cond = np.asarray(counts, np.float64), np.asarray(cond)
    block = np.zeros(cond.size, int) if block is None else np.asarray(block)
    order = np.arange(cond.size) if order is None else np.asarray(order)
    R = _conn_resid(counts, cond)
    D, infl = _conn_detrend(R, block, order, half)
    m = counts.mean(0)
    ok = m >= min_mean
    return {"fano_raw": R.var(0)[ok] / m[ok], "fano_detr": D.var(0)[ok] / m[ok] / infl, "nc_raw_pairs": _conn_r(R),
            "nc_detr_pairs": _conn_r(D), "resid_detr": D, "inflation": infl, "units_fano": int(ok.sum())}


def region_connectivity_selftest(verbose=True):
    """Planted effects for xnc, mdnc and log2gain (2026-10-04). Each read must find a planted effect and stay near 0 on
    its matched null, including the rate-confound null that the thinning exists to remove."""
    rng = np.random.default_rng(7)
    N, F, nm, npf = 1200, 40, 30, 14
    cond = np.repeat(np.arange(4), N // 4)
    f = np.arange(F)
    lam = 0.06 * (1 + 0.8 * np.sin(2 * np.pi * f[:, None, None] / F + cond[None, :, None] + np.arange(npf)[None, None, :]))
    W, T = {"win": (0, 20)}, (0, 40)
    rows, ok = [], [True]

    def chk(name, cond_ok, got):
        rows.append((name, got, "PASS" if cond_ok else "FAIL"))
        ok[0] = ok[0] and bool(cond_ok)

    def run(md_rate, pf_rate):
        e = region_connectivity_reads(rng.poisson(md_rate), rng.poisson(pf_rate), cond, W, T, rng=rng)
        return region_connectivity_pool([e])
    g = np.exp(0.4 * rng.standard_normal(N))                                      # trial MD state, continuous
    md_g = np.broadcast_to(0.05 * g[None, :, None], (F, N, nm))
    vm, va, v0 = run(md_g, lam * g[None, :, None]), run(md_g, lam + 0.06 * (g - g.min())[None, :, None]), \
        run(md_g, lam * np.ones((1, N, 1)))
    chk("log2gain multiplicative", vm["log2gain|task"] > 0.3 and abs(vm["log2gain|task"] - vm["log2rate|task"]) < 0.25,
        "gain %.2f rate %.2f" % (vm["log2gain|task"], vm["log2rate|task"]))
    chk("log2gain additive ~0 while rate rises", abs(va["log2gain|task"]) < 0.15 and va["log2rate|task"] > 0.2,
        "gain %.2f rate %.2f" % (va["log2gain|task"], va["log2rate|task"]))
    chk("log2gain null", abs(v0["log2gain|task"]) < 0.15 and abs(v0["log2rate|task"]) < 0.1,
        "gain %.2f rate %.2f" % (v0["log2gain|task"], v0["log2rate|task"]))
    h = (rng.random(N) < 0.5).astype(float)                                         # binary MD state
    s = rng.standard_normal(N)
    md_h = np.broadcast_to((0.03 + 0.03 * h)[None, :, None], (F, N, nm))
    for name, a, want in (("mdnc planted (shared gain larger in high MD)", 0.2 + 0.35 * h, "pos"),
                          ("mdnc rate-confound null (rate x1.5, same sharing)", 0.4 + 0 * h, "zero")):
        pf = lam * (1 + 0.5 * h)[None, :, None] * np.exp(a * s - a ** 2 / 2)[None, :, None]
        v = run(md_h, pf)
        chk(name, v["mdnc|win"] > 0.1 if want == "pos" else abs(v["mdnc|win"]) < 0.05,
            "d %.3f (top %.3f bot %.3f)" % (v["mdnc|win"], v["mdnc_top|win"], v["mdnc_bot|win"]))
    sh = np.exp(0.5 * s - 0.125)[None, :, None]
    v1, v2 = run(0.05 * sh * np.ones((F, N, nm)), lam * sh), run(0.05 * np.ones((F, N, nm)), lam * sh)
    chk("xnc shared trial factor", v1["xnc|win"] > 0.03, "r %.3f" % v1["xnc|win"])
    chk("xnc independent", abs(v2["xnc|win"]) < 0.02, "r %.4f" % v2["xnc|win"])
    nt = 400                                              # trial_variability_reads: drift removed, fast sharing kept
    tr, cnd = np.arange(nt), np.tile(np.arange(4), 100)
    blk, lam2 = (tr >= nt // 2).astype(int), 3.0 * np.ones((nt, 12))
    vd = trial_variability_reads(rng.poisson(lam2 * np.exp(0.7 * np.sin(2 * np.pi * tr / 150.0))[:, None]), cnd, blk, tr)
    vf = trial_variability_reads(rng.poisson(lam2 * np.exp(0.4 * rng.standard_normal(nt) - 0.08)[:, None]), cnd, blk, tr)
    vp = trial_variability_reads(rng.poisson(lam2), cnd, blk, tr)
    chk("variability: slow drift inflates raw, detrend removes it",
        np.median(vd["fano_raw"]) > 1.4 and abs(np.median(vd["fano_detr"]) - 1) < 0.15 and abs(np.nanmean(vd["nc_detr_pairs"])) < 0.03,
        "Fano raw %.2f detr %.2f | nc raw %.3f detr %.3f" % (np.median(vd["fano_raw"]), np.median(vd["fano_detr"]),
                                                            np.nanmean(vd["nc_raw_pairs"]), np.nanmean(vd["nc_detr_pairs"])))
    chk("variability: fast shared noise survives detrend",
        np.nanmean(vf["nc_detr_pairs"]) > 0.1 and np.median(vf["fano_detr"]) > 1.2,
        "Fano detr %.2f nc detr %.3f" % (np.median(vf["fano_detr"]), np.nanmean(vf["nc_detr_pairs"])))
    chk("variability: Poisson reads Fano 1, nc 0",
        abs(np.median(vp["fano_detr"]) - 1) < 0.1 and abs(np.nanmean(vp["nc_detr_pairs"])) < 0.02,
        "Fano detr %.2f nc detr %.4f" % (np.median(vp["fano_detr"]), np.nanmean(vp["nc_detr_pairs"])))
    if verbose:
        for nm_, got, st in rows:
            print("  [CONN-SELFTEST] %-52s %-4s %s" % (nm_, st, got))
        print("  [CONN-SELFTEST] OVERALL: %s" % ("PASS" if ok[0] else "FAIL"))
    return ok[0], rows


# ===================== PART B STATE READ: FIG 3 PANEL E AND THESIS ROWS R1 / R3 (2026-10-15) =====================
# Measures for the BENCH Part B arrays (A17 crux 597e526505c2ca91). Rules: panel E stamp f5018cae566078bc, deployable-reference
# rule 5e6d1aa45fc66405 variant (a) with amendment 4c0e030aa607ae38. Pure array functions: no file I/O and no net list, so no blind
# net can enter here; the driver (_mech_data/_bench_fig4_cache/PARTB_SCORE_20261015.txt) owns loading and the net-list assert.

PARTB_SEED = 20261015


def clopper_pearson(k, n, alpha=0.05):
    """Exact two-sided Clopper-Pearson interval for k successes in n trials (beta quantiles)."""
    from scipy.stats import beta
    k, n = int(k), int(n)
    lo = 0.0 if k == 0 else float(beta.ppf(alpha / 2.0, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(1.0 - alpha / 2.0, k + 1, n - k))
    return lo, hi


def partb_trial_tables(T, n_dose=11):
    """T = DataFrame (net, state_id, dose_idx, trial_id 'k_chain', correct). -> {(net, state): (C [dose, trial] float, chain [trial] int)};
    trial ids are asserted identical across the doses of a state (paired trials)."""
    out = {}
    for (net, sid), g in T.groupby(["net", "state_id"], sort=False):
        ids, rows = None, []
        for di in range(n_dose):
            gi = g[g["dose_idx"] == di].sort_values("trial_id")
            if ids is None:
                ids = gi["trial_id"].values
            assert len(gi) == len(ids) and (gi["trial_id"].values == ids).all(), "unpaired trials %s %s dose %d" % (net, sid, di)
            rows.append(gi["correct"].values.astype(float))
        out[(net, sid)] = (np.vstack(rows), np.array([int(t.split("_")[1]) for t in ids]))
    return out


def partb_chain_table(C, chain, n_chain=32):
    """Per-chain sums of the paired benefit: D [dose, chain] = sum over that chain's trials of C[d] - C[0]; N [chain] = trial count.
    Any dose plan's trial-weighted benefit and its chain bootstrap are sums of rows of this table."""
    D = np.zeros((C.shape[0], n_chain))
    N = np.bincount(chain, minlength=n_chain).astype(float)
    for d in range(C.shape[0]):
        D[d] = np.bincount(chain, weights=C[d] - C[0], minlength=n_chain)
    return D, N


def partb_best_dose(C, n_boot=2000, seed=PARTB_SEED, chain=None):
    """Panel E stamp 'what actually helps most'. B(d) = 100 x paired accuracy difference vs dose 0 (B[0] = 0); d* = argmax (ties to the
    smaller dose); y = d* unless the paired TRIAL bootstrap 95 percent interval of B at d* lies above 0, then y = 0 (withhold).
    chain given -> cluster (chain) bootstrap instead, a sensitivity. -> dict(B, imax, lo, hi, y_idx)."""
    B = 100.0 * (C.mean(1) - C[0].mean())
    imax = int(np.argmax(B))                                  # first maximum = smaller dose on ties; B[0] = 0 competes
    if imax == 0:
        return dict(B=B, imax=0, lo=0.0, hi=0.0, y_idx=0)
    rng = np.random.RandomState(seed)
    diff = C[imax] - C[0]
    if chain is None:
        idx = rng.randint(0, len(diff), size=(n_boot, len(diff)))
        bm = 100.0 * diff[idx].mean(1)
    else:
        ids = np.unique(chain)
        s_c = np.array([diff[chain == c].sum() for c in ids])
        n_c = np.array([(chain == c).sum() for c in ids], float)
        ci = rng.randint(0, len(ids), size=(n_boot, len(ids)))
        bm = 100.0 * s_c[ci].sum(1) / n_c[ci].sum(1)
    lo, hi = np.percentile(bm, [2.5, 97.5])
    return dict(B=B, imax=imax, lo=float(lo), hi=float(hi), y_idx=imax if lo > 0 else 0)


def partb_direction_amplitude(x, y, d_t, ladder):
    """Panel E stamp direction and amplitude rule. x = predicted amount (ladder dose units), y = actual best dose (0 = withhold); both [cells].
    predicted INCREASE iff x >= d_t/2 (ladder has no negative doses: DECREASE merged with WITHHOLD); actual INCREASE iff y > 0.
    amplitude within tolerance: INCREASE/INCREASE cells 1/f <= x/y <= f (f = 1.5 stamped, 2.0 and one-ladder-step as sensitivities);
    WITHHOLD/WITHHOLD cells |x| < d_t/2; a wrong direction is out of tolerance. -> dict of boolean arrays."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    ladder = np.asarray(ladder, float)
    pred, act = x >= d_t / 2.0, y > 0
    dir_ok = pred == act
    inc = pred & act
    wh = (~pred) & (~act)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(inc, x / np.where(y > 0, y, np.nan), np.nan)
    wh_ok = np.abs(x) < d_t / 2.0
    ix = np.abs(ladder[None, :] - x[:, None]).argmin(1)
    iy = np.abs(ladder[None, :] - y[:, None]).argmin(1)
    return dict(pred=pred, act=act, dir_ok=dir_ok,
                amp15=(inc & (ratio >= 1 / 1.5) & (ratio <= 1.5)) | (wh & wh_ok),
                amp20=(inc & (ratio >= 0.5) & (ratio <= 2.0)) | (wh & wh_ok),
                ampstep=(inc & (np.abs(ix - iy) <= 1)) | (wh & wh_ok), ratio=ratio)


def partb_perm_null(x, y, d_t, ladder, n_perm=10000, seed=PARTB_SEED):
    """y permuted across all cells (stamped null). -> (null direction fractions, null amplitude (1.5) fractions)."""
    rng = np.random.RandomState(seed)
    nd, na = np.zeros(n_perm), np.zeros(n_perm)
    for i in range(n_perm):
        r = partb_direction_amplitude(x, rng.permutation(y), d_t, ladder)
        nd[i], na[i] = r["dir_ok"].mean(), r["amp15"].mean()
    return nd, na


def partb_policy_sums(tabs, cls, plan, ladder):
    """One net. tabs {state: (D [dose, chain], N [chain])}, cls {state: class}, plan {state: dose index}. -> per-chain benefit sums and
    trial counts for all trials and for each class, plus the charge (share of scored trials written; dose-weighted share)."""
    keys = ("all", "healthy", "gain_loss", "pv_loss")
    nC = next(iter(tabs.values()))[1].shape[0]
    S = {k: np.zeros(nC) for k in keys}
    N = {k: np.zeros(nC) for k in keys}
    wr = dose_w = 0.0
    for s, (D, Nc) in tabs.items():
        d = plan[s]
        for k in ("all", cls[s]):
            S[k] += D[d]
            N[k] += Nc
        wr += Nc.sum() * (d > 0)
        dose_w += Nc.sum() * float(ladder[d])
    tot = N["all"].sum()
    return dict(S=S, N=N, charge=wr / tot, dose_charge=dose_w / tot)


def partb_pp(sums, n_boot=2000, seed=PARTB_SEED, vs=None, key="all"):
    """Trial-weighted benefit in pp of a policy (sums from partb_policy_sums) vs NEVER, or vs another policy `vs`, with a chain-bootstrap
    95 percent interval (same chain draws for every call: paired). -> (pp, lo, hi); 0 trials in the class -> (nan, nan, nan)."""
    s, n = sums["S"][key], sums["N"][key]
    if vs is not None:
        s = s - vs["S"][key]
    if n.sum() == 0:
        return float("nan"), float("nan"), float("nan")
    ci = np.random.RandomState(seed).randint(0, len(n), size=(n_boot, len(n)))
    bm = 100.0 * s[ci].sum(1) / np.maximum(n[ci].sum(1), 1.0)
    lo, hi = np.percentile(bm, [2.5, 97.5])
    return float(100.0 * s.sum() / n.sum()), float(lo), float(hi)


def partb_random_writes_p(tabs, states, k, dose_idx, obs_pp):
    """Matched-random control, exact: every way of writing k of the net's states at one dose. -> (mean pp, share of subsets >= obs_pp)."""
    import itertools
    tot = sum(tabs[s][1].sum() for s in states)
    v = np.array([tabs[s][0][dose_idx].sum() for s in states])
    pps = np.array([100.0 * v[list(c)].sum() / tot for c in itertools.combinations(range(len(states)), k)]) if 0 < k < len(states) \
        else np.array([100.0 * v.sum() / tot if k else 0.0])
    return float(pps.mean()), float((pps >= obs_pp - 1e-12).mean())


# --- dose-response test of the reference-free read (crux cacbbe008005147f, 2026-10-15): pure array measures, no file I/O ---
def partb_balanced_accuracy(pred, act):
    """Mean of the hit rate (act True) and the correct-rejection rate (act False); both classes must be present."""
    pred, act = np.asarray(pred, bool), np.asarray(act, bool)
    return float(0.5 * (pred[act].mean() + (~pred[~act]).mean()))


def partb_ba_perm_p(pred, act, n_perm=10000, seed=PARTB_SEED):
    """Label-permutation null of the balanced accuracy (labels permuted across all cells, predictions fixed).
    -> (one-sided p = (1 + #null >= observed) / (1 + n_perm), null mean, null 95th percentile)."""
    rng = np.random.RandomState(seed)
    pred, act = np.asarray(pred, bool), np.asarray(act, bool)
    obs = partb_balanced_accuracy(pred, act)
    nd = np.array([partb_balanced_accuracy(pred, rng.permutation(act)) for _ in range(n_perm)])
    return float((1 + (nd >= obs - 1e-12).sum()) / (1 + n_perm)), float(nd.mean()), float(np.percentile(nd, 95))


def partb_midpoint_threshold(m, act):
    """Midpoint of the class means of m (act True vs False), no tuning. -> (tau, mean over act True, mean over act False)."""
    m, act = np.asarray(m, float), np.asarray(act, bool)
    mt, mf = float(m[act].mean()), float(m[~act].mean())
    return 0.5 * (mt + mf), mt, mf


def partb_probe_mix(dec, probe, q):
    """Probe charge. A share q of the scored trials is delivered at the test dose (policy sums `probe`), 1 - q at the decision dose (sums `dec`);
    both from partb_policy_sums on the same trials, so the per-chain benefit sums mix linearly and partb_pp (chain bootstrap) applies unchanged."""
    S = {k: (1.0 - q) * dec["S"][k] + q * probe["S"][k] for k in dec["S"]}
    return dict(S=S, N=dec["N"], charge=(1.0 - q) * dec["charge"] + q * probe["charge"],
                dose_charge=(1.0 - q) * dec["dose_charge"] + q * probe["dose_charge"])


# --- electrode-change replay of the passive supervised decoder (crux 69f57e4e7b1d4a69, 2026-10-15): pure array functions, no file I/O ---
PARTB_EC_BANDS = {"theta": (4.0, 8.0), "alpha": (8.0, 13.0), "beta": (13.0, 30.0), "gamma": (30.0, 62.5001)}   # OV_BANDS of canon_verdict


def partb_ec_band_atten(fc_hz, lo, hi, fs=500.0, n=4001):
    """Band-mean power response |H(f)|^2 (flat weight over [lo, hi]) of the one-pole low-pass of canon_verdict.P04Channel op 'tilt'
    (a = exp(-2 pi fc / fs), b = 1 - a, unity DC gain). fc_hz None = identity (1.0)."""
    if fc_hz is None:
        return 1.0
    a = float(np.exp(-2.0 * np.pi * float(fc_hz) / fs))
    f = np.linspace(lo, hi, n)
    return float(np.mean((1.0 - a) ** 2 / (1.0 - 2.0 * a * np.cos(2.0 * np.pi * f / fs) + a * a)))


def partb_ec_shift(cols, gains, fc_hz=None, bands=None, base=10.0):
    """Analytic feature-level image of the electrode change (flat gain per contact + one-pole low-pass) on Part B columns named
    '<pre|post|delta>__<MD|PFC|PFCMD>__<measure>'. Only pre__ and post__ logpow_<band> columns of the MD and PFC contacts move, by
    (2 log(g_contact) + log(band-mean |H|^2)) / log(base); delta__ (post minus sham), coh, envcorr, plv and rel_logspec are returned
    unchanged (0). gains = {contact: scalar or [units] array}. -> [units (1 if all scalar), len(cols)] additive shift."""
    bands = bands or PARTB_EC_BANDS
    g = {k: np.atleast_1d(np.asarray(v, float)) for k, v in gains.items()}
    U = max(len(v) for v in g.values())
    out = np.zeros((U, len(cols)))
    for i, c in enumerate(cols):
        ph, contact, meas = c.split("__")
        if ph in ("pre", "post") and meas.startswith("logpow_"):
            lo, hi = bands[meas.split("_", 1)[1]]
            out[:, i] = (2.0 * np.log(g[contact]) + np.log(partb_ec_band_atten(fc_hz, lo, hi))) / np.log(base)
    return out


def partb_cell_boot(d, n_boot=10000, seed=PARTB_SEED):
    """Cell bootstrap of the mean of a per-cell difference vector d. -> (mean, 2.5 percent, 97.5 percent)."""
    d = np.asarray(d, float)
    bm = d[np.random.RandomState(seed).randint(0, len(d), size=(n_boot, len(d)))].mean(1)
    lo, hi = np.percentile(bm, [2.5, 97.5])
    return float(d.mean()), float(lo), float(hi)


def paired_history_read(field, onsets, ref=10, early=(3, 9), late=(10, 30), min_snr=4.0):
    """PAIRED-PROBE GATE read (2026-10-20, Fig 3; pre-registered as PPG-20261020 in _P0_CRUX_RESULTS_20261010.md).
    One block, two contacts, nothing outside the block. field [N, T, 2]: per-substep (2 ms) fields of the arm that got the
    paired probe, blanked samples NaN, column 0 = MD contact, 1 = PFC contact. onsets [N, 2]: substeps of the two
    charge-balanced events (100 ms apart). Defaults in substeps: ref = the 20 ms before each event, early = 6-18 ms,
    late = 20-60 ms after it. For contact c, event j, window w: b_cj = mean of event j's reference, E_cjw = mean over w of
    (y - b_cj)^2; s_c^2 = mean of the two reference variances; r_cw = 0.5 log((E_c2w + s_c^2) / (E_c1w + s_c^2));
    d_c = r_c,late - r_c,early. Third feature: Pearson r of the two late PFC segments. The second reference holds the first
    response's tail, so these are response HISTORY DEPENDENCE, not an isolated second response, and the energies carry
    amplitude (power) information. measurable: on both contacts every first-event window energy exceeds min_snr x the
    variance of event 1's own reference, and the correlation is defined; otherwise the gate withholds.
    -> dict of [N] arrays d_md, d_pfc, late_corr_pfc, measurable, and the [N, 2] components."""
    f = np.asarray(field, np.float64)
    on = np.asarray(onsets).astype(int)
    if f.ndim != 3 or f.shape[2] != 2 or on.shape != (f.shape[0], 2):
        raise ValueError('paired_history_read needs field [N, T, 2] and onsets [N, 2]')
    if on.min() - ref < 0 or on.max() + late[1] > f.shape[1] or np.any(on[:, 1] - on[:, 0] < late[1] + ref):
        raise ValueError('paired-probe windows leave the record or overlap the second reference')
    rows = np.arange(f.shape[0])[:, None]
    seg = lambda j, lo, hi: f[rows, on[:, j:j + 1] + np.arange(lo, hi)[None, :]]      # [N, hi - lo, 2]
    refs = [seg(j, -ref, 0) for j in (0, 1)]
    b = [x.mean(1) for x in refs]
    v1 = refs[0].var(1)
    s2 = 0.5 * (v1 + refs[1].var(1))
    E = {}
    for j in (0, 1):
        for w, (lo, hi) in (('early', early), ('late', late)):
            E[j, w] = ((seg(j, lo, hi) - b[j][:, None, :]) ** 2).mean(1)
    if any(np.isnan(x).any() for x in refs + list(E.values())):
        raise ValueError('blanked sample inside a reference or response window')
    r = {w: 0.5 * np.log((E[1, w] + s2) / (E[0, w] + s2)) for w in ('early', 'late')}
    d = r['late'] - r['early']
    a, c = seg(0, *late)[:, :, 1], seg(1, *late)[:, :, 1]
    a = a - a.mean(1, keepdims=True); c = c - c.mean(1, keepdims=True)
    den = np.sqrt((a ** 2).sum(1) * (c ** 2).sum(1))
    corr = np.where(den > 0, (a * c).sum(1) / np.where(den > 0, den, 1.0), np.nan)
    meas = np.isfinite(corr) & np.all(v1 > 0, 1)
    for w in ('early', 'late'):
        meas &= np.all(E[0, w] > min_snr * v1, 1)
    out = dict(d_md=d[:, 0], d_pfc=d[:, 1], late_corr_pfc=corr, measurable=meas, s2=s2, ref1_var=v1)
    for w in ('early', 'late'):
        out['r_' + w], out['E1_' + w], out['E2_' + w] = r[w], E[0, w], E[1, w]
    return out


def block_echo_read(series, onsets, amps, blocks, base=50, win=(100, 200), first_k=None):
    """MULTI-PULSE 4 S ECHO BLOCK read (2026-10-20, rule MPB-20261020 in _P0_CRUX_RESULTS_20261010.md). series [T]: one
    chain's continuous contact field (2 ms substeps); onsets / amps / blocks [n]: global onset substep, amplitude and block id
    of each probe of that chain. Per probe, using only samples inside its own block: E = mean(series[on + win0 : on + win1])
    - mean(series[on - base : on]) (200-400 ms after onset minus the 100 ms before it). Per block: ER = mean E over the
    block's higher-amplitude probes / mean E over its lower-amplitude probes; first_k keeps the first k probes of each block
    (probe-count curve). -> dict block id -> (ER, n_high, n_low); a block lacking either amplitude is left out."""
    x = np.asarray(series, np.float64)
    on = np.asarray(onsets).astype(int); a = np.asarray(amps, np.float64); bl = np.asarray(blocks).astype(int)
    if on.min() - base < 0 or on.max() + win[1] > len(x):
        raise ValueError('a probe window leaves the series')
    cs = np.concatenate([[0.0], np.cumsum(x)])
    E = (cs[on + win[1]] - cs[on + win[0]]) / (win[1] - win[0]) - (cs[on] - cs[on - base]) / base
    hi, lo = a.max(), a.min()
    out = {}
    for b in np.unique(bl):
        i = np.where(bl == b)[0]
        i = i[np.argsort(on[i])][:first_k] if first_k else i
        eh, el = E[i][a[i] == hi], E[i][a[i] == lo]
        if len(eh) and len(el):
            out[int(b)] = (float(eh.mean() / el.mean()), int(len(eh)), int(len(el)))
    return out


# ===================== WHOLE-MD ROUTE SELECTION (required item 3, 2026-10-23; lane log FIG2_STATE_AND_PLAN_20261018.md) =====================
# Open-loop route calculator for a single whole-MD electrode: the three MD->PFC routes as the model computes them, driven by MD spike
# trains of a given rate and temporal structure. No network feedback (PFC->MD) is modelled; it answers which route a PATTERN favours.
MDR_DT, MDR_REFRAC = 0.002, 3                      # 2 ms substep; MD refractory 3 substeps (hp md_refrac_substeps of every G3 net)
MDR_STP = dict(U_pv=0.5, tau_d_pv=0.100, U_vip=0.15, tau_f_vip=0.200, tau_d_vip=0.050)   # norse_lif_rnn.py:935-941 = G3 hp.json
MDR_PSP_ALPHA = 0.2                                # tau_psp 10 ms (norse_lif_rnn.py:2307); gain source = raw-MD2 PSP trace (gain_via_md2_stp off)
MDR_EDGES = (0, 20, 420, 720, 770, 820)            # K=5 epoch boxcars (dbs_eval_mechwire.py V2_EDGES): pre-cue, cue, delay, stim, response


def md_write_trains(kind, bg_hz, n_cells, n_steps, rng, f_volley=10.0, p_rec=0.1, burst_ms=200.0, period_ms=1000.0,
                    in_hz=175.0, refrac=MDR_REFRAC, dt=MDR_DT):
    """ADDITIVE whole-MD write: background Poisson at bg_hz PLUS stimulus-driven spikes, which is what one excitatory electrode can
    actually do (it adds spikes, it cannot redistribute them at fixed rate). kind 'add_volley' = volleys at f_volley recruiting each
    cell with probability p_rec (one electrode -> the same volley times for every cell); 'spix' = the Spix et al. 2021 Science
    protocol, in_hz pulses inside burst_ms windows repeated every period_ms, each pulse recruiting with p_rec (175 Hz / 200 ms / 1 s
    = their population-specific pattern; their lead sat near the entopeduncular nucleus and exploited basal-ganglia afferents, so
    the MD equivalent is untested); 'bg' = background only. Refractoriness trims pulses that arrive inside a cell's dead time."""
    S = np.zeros((n_steps, n_cells), np.float32)
    # [2026-10-23 consolidation, RULE 0b] the drive mask was built inline here AND again in md_write_mask, with the same two
    # defects in both copies: np.round(...).clip(0, n_steps-1) folded an out-of-range index onto the LAST substep (one pulse
    # nobody requested), and duplicate indices above the substep rate 1/dt silently halved the delivered pulse count while every
    # charge figure was still computed from the nominal frequency. md_write_mask is now the single owner and both are fixed.
    # Effect on earlier md_write_trains output: at most one extra pulse per burst window is removed; requests above 500 Hz now
    # raise instead of silently under-delivering. No pinned number in _numbers_canonical.md depends on this function.
    _k = {"add_volley": "tonic", "spix": "burstcycle", "bg": "none"}.get(kind)
    if _k is None:
        raise ValueError(kind)
    drive = md_write_mask(_k, n_steps, f_in=(f_volley if kind == "add_volley" else in_hz),
                          burst_ms=burst_ms, period_ms=period_ms, dt=dt)
    q = bg_hz * dt / max(1e-9, 1 - bg_hz * dt * refrac)
    ref = np.zeros(n_cells, int)
    for t in range(n_steps):
        p = np.full(n_cells, q)
        if drive[t]:
            p = 1 - (1 - p) * (1 - p_rec)
        fire = (ref == 0) & (rng.random(n_cells) < p)
        S[t, fire] = 1
        ref = np.where(fire, refrac, np.maximum(ref - 1, 0))
    return S


# --- C-C gate (2026-10-23): the ONLY down-lever an electrode can reach in this plant is MD spike-frequency adaptation.
# md_write_trains above draws spikes from a probability, so adaptation cannot feed back into it. md_write_lif_sfa replays the
# model's own MD membrane + SFA update instead, so an added spike RAISES the cell's own threshold and can suppress later
# background firing. Parameters read from source, not fitted: v_th 0.025 (norse_lif_rnn.py:647), alpha_mem = dt/tau_mem = 0.1
# (:575, :1435), membrane v <- (1-alpha) v + alpha I (:2999), vkick added to v at a pulse substep (:3137-3142), spike iff
# v > v_th + sfa*beta_sfa*md_sfa_gain under the refractory gate (:3146-3148), reset to v_rest 0 (:3281),
# sfa <- decay*sfa + (1-decay)*spike (:3356) with decay = exp(-dt/sfa_tau_md). beta_sfa 0.2075, md_sfa_gain 0.783,
# sfa_tau_ms 500, md_refrac_substeps 3 are the CANON4 / G3 values (scripts/CODE/canonical_profile.py:78, 96-99).
MDR_VTH, MDR_ALPHA_MEM = 0.025, 0.1
MDR_BETA_SFA_MD = 0.2075 * 0.783           # effective SFA amplitude on MD cells
MDR_TAU_SFA_MD = 0.500                     # s


def md_write_lif_sfa(pulses, amp, bg_mu, bg_sd, n_cells, rng, refrac=MDR_REFRAC, dt=MDR_DT,
                     v_th=MDR_VTH, alpha_mem=MDR_ALPHA_MEM, beta_sfa=MDR_BETA_SFA_MD, tau_sfa=MDR_TAU_SFA_MD,
                     wave=None):
    """binary [n_steps, n_cells] MD spike trains from the model's own single-cell MD update with spike-frequency adaptation
    in the loop. `pulses` is a bool[n_steps] drive mask SHARED by every cell (one electrode cannot address cells separately);
    `amp` is the membrane step in units of v_th (the dose-B 'v_gap' convention); bg_mu / bg_sd set the background current whose
    unstimulated rate should be calibrated to the net's own MD baseline. Returns S; pair it with md_stp_delivery and
    md_gain_mean to read the DELIVERED output rather than the firing rate (McIntyre 2004: a quiet soma is not a quiet axon).
    `wave` (float[n_steps], from md_pulse_waveform) replaces the bool mask with a SIGNED per-substep waveform, so a
    charge-balanced biphasic arm can hyperpolarise on its return phase; the step at substep t is then amp * v_th * wave[t]
    and `pulses` is ignored. With wave=None the update is unchanged."""
    if wave is None:
        pulses = np.asarray(pulses, bool)
        T = len(pulses)
    else:
        wave = np.asarray(wave, np.float64)
        T = len(wave)
    decay = float(np.exp(-dt / tau_sfa))
    v = rng.uniform(0.0, v_th, n_cells)
    sfa = np.zeros(n_cells)
    rho = np.zeros(n_cells, int)
    S = np.zeros((T, n_cells), np.float32)
    kick = amp * v_th
    for t in range(T):
        # [2026-10-23 fix] the model injects private voltage noise ON THE MEMBRANE, AFTER the leak update
        # (`v = v + rand_voltage_std * randn_like(v)`, norse_lif_rnn.py:3010-3011), NOT as a current term. Folding it into
        # the input multiplied it by alpha_mem, so bg_sd 0.004 delivered an effective 0.0004 of voltage noise, a tenth of the
        # model's own default and a thirtieth of the canonical 0.012. That suppresses spontaneous firing near threshold and
        # therefore sets the untreated baseline this gate compares against. bg_sd is now the VOLTAGE-noise std, as in the model.
        v = (1.0 - alpha_mem) * v + alpha_mem * bg_mu
        if bg_sd > 0:
            v = v + bg_sd * rng.standard_normal(n_cells)
        if wave is None:
            if pulses[t]:
                v = v + kick
        elif wave[t] != 0.0:
            v = v + kick * wave[t]
        fire = (rho <= 0) & (v > v_th + sfa * beta_sfa)
        S[t, fire] = 1.0
        v = np.where(fire, 0.0, v)
        rho = np.where(fire, refrac, np.maximum(rho - 1, 0))
        sfa = decay * sfa + (1.0 - decay) * fire
    return S


def md_bg_for_rate(target_hz, n_cells=256, seconds=4.0, bg_sd=0.004, seed=0, tol_hz=0.05, dt=MDR_DT, **kw):
    """Solve md_write_lif_sfa's background drive bg_mu for an UNSTIMULATED MD rate of target_hz, by bisection.

    Why this exists: the C-C down-lever gate asks whether any legal pulse pattern can push delivered MD output BELOW the
    untreated level, so the answer is only meaningful relative to a baseline that matches the network being modelled. A
    hand-picked bg_mu silently sets that baseline, and a baseline chosen too low or too high makes the verdict a property
    of the chosen number rather than of the circuit. Call this with the net's own measured MD rate and pass the result in.
    Returns (bg_mu, achieved_hz). Raises if target_hz is not reachable inside the bracket, rather than returning an edge."""
    def rate(mu):
        return float(md_write_lif_sfa(np.zeros(int(seconds / dt), bool), 0.0, mu, bg_sd, n_cells,
                                      np.random.default_rng(seed), dt=dt, **kw).mean() / dt)
    # [2026-10-23 fix] the first version bracketed on [0, v_th] and widened only HI, so a SUB-THRESHOLD mean drive was
    # unreachable: with the canonical membrane noise 0.012 the bg_mu for ~7 Hz is about -0.016, and the solver returned
    # bg_mu 0.0 at 14.71 Hz without raising, which is exactly the silent-edge return it was written to prevent. Noise
    # alone drives spiking at bg_mu 0, so LO must be free to go negative. Both ends now widen, and failure still raises.
    lo, hi = 0.0, MDR_VTH
    r_lo, r_hi = rate(lo), rate(hi)
    for _ in range(40):                      # widen HI upward; MD can be driven well past v_th
        if r_hi >= target_hz:
            break
        hi = hi * 2.0 if hi > 0 else MDR_VTH
        r_hi = rate(hi)
    else:
        raise ValueError('target %.3f Hz not reachable from above: bg_mu %.4f gives only %.3f Hz' % (target_hz, hi, r_hi))
    step = MDR_VTH
    for _ in range(40):                      # widen LO downward; at bg_mu 0 the noise alone still fires the cell
        if r_lo <= target_hz:
            break
        lo -= step
        step *= 2.0
        r_lo = rate(lo)
    else:
        raise ValueError('target %.3f Hz not reachable from below: bg_mu %.4f still gives %.3f Hz' % (target_hz, lo, r_lo))
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        r = rate(mid)
        if abs(r - target_hz) <= tol_hz:
            return mid, r
        lo, hi = (mid, hi) if r < target_hz else (lo, mid)
    return mid, r


def md_write_mask(kind, n_steps, f_in=175.0, burst_ms=200.0, period_ms=1000.0, dt=MDR_DT):
    """bool[n_steps] whole-MD pulse mask. 'none'; 'tonic' = a regular train at f_in; 'burstcycle' = f_in pulses inside
    burst_ms windows repeated every period_ms (the Spix et al. 2021 Science shape at 175 / 200 / 1000).
    REFUSES f_in above the substep rate 1/dt (500 Hz at dt 2 ms): two pulses cannot share a substep, so the mask would
    silently carry HALF the requested pulses and every charge figure computed from the nominal f_in would be wrong.
    Indices past the end are DROPPED, never clipped onto the last substep, which used to add one spurious final pulse."""
    n_steps = int(n_steps)
    m = np.zeros(n_steps, bool)
    if kind == 'none':
        return m
    if kind not in ('tonic', 'burstcycle'):
        raise ValueError(kind)
    if f_in * dt > 1.0:
        raise ValueError('f_in %g Hz exceeds the substep rate %g Hz (dt %g s); the mask cannot represent it'
                         % (f_in, 1.0 / dt, dt))
    ipi = 1.0 / (f_in * dt)

    def _set(t0, t1):
        idx = np.round(np.arange(t0, t1, ipi)).astype(int)
        m[idx[(idx >= 0) & (idx < n_steps)]] = True

    if kind == 'tonic':
        _set(0, n_steps)
        return m
    per, bur = period_ms / (dt * 1000), burst_ms / (dt * 1000)
    for b0 in np.arange(0, n_steps, per):
        _set(b0, min(b0 + bur, n_steps))
    return m


def md_spike_trains(kind, rate_hz, n_cells, n_steps, rng, f_volley=10.0, sync=1.0, burst_n=1, refrac=MDR_REFRAC, dt=MDR_DT):
    """binary [n_steps, n_cells] MD trains at mean rate rate_hz, RATE HELD FIXED (a redistribution of the same spikes, which bounds
    what temporal structure alone can do; use md_write_trains for what an additive electrode can do). kind 'poisson' (dead-time
    Poisson), 'regular' (per cell periodic, random phase, asynchronous), 'volley' (a fraction `sync` of spikes in volleys shared by
    all cells at f_volley, rest Poisson), 'burst' (asynchronous Poisson bursts of burst_n spikes at the refractory-limited ISI),
    'sync_burst' (the bursts start on shared volleys at f_volley). Realised rate: S.mean()/dt (refractoriness trims volleys)."""
    S = np.zeros((n_steps, n_cells), np.float32)
    isi = refrac + 1
    if kind == "regular":
        P = 1.0 / (rate_hz * dt)
        ph = rng.uniform(0, P, n_cells)
        for c in range(n_cells):
            S[np.floor(np.arange(ph[c], n_steps, P)).astype(int), c] = 1
        return S
    vol = np.zeros(n_steps, bool)
    if kind in ("volley", "sync_burst"):
        vol[np.round(np.arange(rng.uniform(0, 1 / (f_volley * dt)), n_steps, 1 / (f_volley * dt))).astype(int).clip(0, n_steps - 1)] = True
    lam_bg = rate_hz * (1 - sync) if kind == "volley" else (0.0 if kind == "sync_burst" else rate_hz / burst_n)
    q_bg = lam_bg * dt / max(1e-9, 1 - lam_bg * dt * refrac)
    q_vol = min(1.0, rate_hz * sync / f_volley) if kind == "volley" else min(1.0, rate_hz / (burst_n * f_volley))
    ref = np.zeros(n_cells, int)
    left = np.zeros(n_cells, int)                  # spikes still owed by a running burst
    gap = np.zeros(n_cells, int)
    for t in range(n_steps):
        free = ref == 0
        cont = (left > 0) & (gap == 0)
        p = np.full(n_cells, q_bg) if kind in ("poisson", "volley", "burst") else np.zeros(n_cells)
        if vol[t]:
            p = 1 - (1 - p) * (1 - q_vol)
        start = free & (left == 0) & (rng.random(n_cells) < p)
        fire = start | (cont & free)
        S[t, fire] = 1
        if kind in ("burst", "sync_burst"):
            left[start] = burst_n
        left[fire] = np.maximum(left[fire] - 1, 0)
        gap = np.where(fire, isi - 1, np.maximum(gap - 1, 0))
        ref = np.where(fire, refrac, np.maximum(ref - 1, 0))
    return S


def md_stp_delivery(S, prm=MDR_STP, dt=MDR_DT, per_step=False):
    """exact discrete MD STP (norse_lif_rnn.py:3370-3380) on trains S [T, n]; the next substep's recurrent input carries the
    POST-update factor (spikes_for_rec, :2686-2692): MD1->PV delivers s*x, MD2->VIP delivers s*u*x. Returns per cell per second
    deliveries, per-spike efficacies and the realised rate. per_step=True (D8, 2026-10-23; default output unchanged) also returns
    dpv_cells / dvip_cells [T, n], the delivered s*x and s*u*x of every cell at every substep (what spikes_for_rec carries)."""
    dd, df, ddv = np.exp(-dt / prm["tau_d_pv"]), np.exp(-dt / prm["tau_f_vip"]), np.exp(-dt / prm["tau_d_vip"])
    U, Uv = prm["U_pv"], prm["U_vip"]
    n = S.shape[1]
    x, u, xv = np.ones(n), np.full(n, Uv), np.ones(n)
    d_pv = d_vip = 0.0
    if per_step:
        Dp, Dv = np.zeros(S.shape, np.float32), np.zeros(S.shape, np.float32)
    for k, s in enumerate(S):
        x = np.clip(x + (1 - x) * (1 - dd) - U * (x + (1 - x) * (1 - dd)) * s, 0, 1)
        u = u + (Uv - u) * (1 - df)
        u = np.clip(u + Uv * (1 - u) * s, 0, 1)
        xv = xv + (1 - xv) * (1 - ddv)
        xv = np.clip(xv - u * xv * s, 0, 1)
        d_pv += float((s * x).sum())
        d_vip += float((s * u * xv).sum())
        if per_step:
            Dp[k], Dv[k] = s * x, s * u * xv
    T, ns = S.shape[0] * dt * n, max(float(S.sum()), 1.0)
    out = dict(rate=ns / T, D_pv=d_pv / T, D_vip=d_vip / T, eff_pv=d_pv / ns, eff_vip=d_vip / ns)
    if per_step:
        out.update(dpv_cells=Dp, dvip_cells=Dv)
    return out


def md_gain_mean(S2, k_rho, a, alpha=MDR_PSP_ALPHA):
    """mean E->E gain sigmoid(a + k_rho * rho_sum(t)), rho_sum = summed MD2 PSP trace (rho <- (1-alpha) rho + s), the link fitted by
    gain_link_fit on the captures (the 9-substep loop delay only shifts time, so it does not change the mean)."""
    s = S2.sum(1).astype(np.float64)
    r = np.empty_like(s)
    acc = s[:50].mean() / alpha
    for t in range(len(s)):
        acc = (1 - alpha) * acc + s[t]
        r[t] = acc
    return float(np.mean(1.0 / (1.0 + np.exp(-(a + k_rho * r)))))


def gain_link_fit(cnt_md2, g, alpha=MDR_PSP_ALPHA, lags=range(16), t0=40):
    """capture fit of the gain link: within-trial demeaned logit(g_t) on the summed MD2 PSP trace at lag L (cnt_md2, g [trials, T]).
    -> (best lag, r, k_rho per unit of summed trace, mean summed trace)."""
    c = np.asarray(cnt_md2, np.float64)
    rho = np.zeros_like(c)
    r = c[:, :20].mean(1) / alpha
    for t in range(c.shape[1]):
        r = (1 - alpha) * r + c[:, t]
        rho[:, t] = r
    y = np.log(np.clip(g, 1e-4, 1 - 1e-4) / (1 - np.clip(g, 1e-4, 1 - 1e-4)))
    best = None
    for L in lags:
        X = rho[:, t0:c.shape[1] - L]; Y = y[:, t0 + L:]
        X = (X - X.mean(1, keepdims=True)).ravel(); Y = (Y - Y.mean(1, keepdims=True)).ravel()
        cc = float(np.corrcoef(X, Y)[0, 1])
        if best is None or cc > best[1]:
            best = (L, cc, float((X * Y).sum() / (X * X).sum()), float(rho[:, t0:].mean()))
    return best


def md_current_modes(u, edges=MDR_EDGES, n1=128, deadband=0.005):
    """K=5 epoch decomposition of an MD current u [820, 256] (pop or whole rung): per epoch MD1 and MD2 means, the common mode
    (MD1+MD2)/2 a whole-MD electrode can deliver and the differential mode (MD1-MD2)/2 it cannot; epoch class at the dead-band
    (opp = both active, opposite sign; one = one population only; same; none); share of the differential charge by class and
    by epoch; sign constancy of the differential (share of its charge carrying the dominant sign: 1 = one sign all trial, i.e.
    no timing alternation)."""
    u = np.asarray(u, np.float64)
    n = np.diff(edges)
    m1 = np.array([u[a:b, :n1].mean() for a, b in zip(edges[:-1], edges[1:])])
    m2 = np.array([u[a:b, n1:].mean() for a, b in zip(edges[:-1], edges[1:])])
    c, d = (m1 + m2) / 2, (m1 - m2) / 2
    a1, a2 = np.abs(m1) >= deadband, np.abs(m2) >= deadband
    cls = np.where(a1 & a2, np.where(np.sign(m1) != np.sign(m2), "opp", "same"), np.where(a1 | a2, "one", "none"))
    dq = np.abs(d) * n
    tot = max(dq.sum(), 1e-12)
    dom = np.sign((d * n).sum())
    return dict(m1=m1, m2=m2, common=c, diff=d, cls=cls, diff_energy_frac=float((d ** 2 * n).sum() / max(((d ** 2 + c ** 2) * n).sum(), 1e-12)),
                diff_share={k: float(dq[cls == k].sum() / tot) for k in ("opp", "one", "same", "none")},
                diff_share_epoch=dq / tot, diff_sign_const=float(dq[np.sign(d) == dom].sum() / tot), diff_dom_sign=int(dom))


# ===== D8 (2026-10-23, FIG2_STATE_AND_PLAN_20261018.md "2026-10-23 D8 AND D10 FREE CPU CHECKS"): five-pulse check of the model's
# MD1->PV synapse and of the PV spike it drives, against Lee, Choi and Rah 2020 (Mol Brain 13:68, Fig 3b-c, Fig 4h).
# STP = md_stp_delivery itself (the exact norse_lif_rnn.py:3370-3380 update). PV = an OPEN-LOOP population of the model's own
# LIF cells (no PFC feedback, the same limit as the route calculator): membrane, threshold, dead time, synaptic pool, OU baseline
# and the trained E->PV, PV->PV, SOM->PV, MD1->PV weight blocks are the model's; the non-MD1 presynaptic spikes are independent
# Bernoulli trains at the rates and delivered efficacies MEASURED in the net's healthy capture. Nothing is tuned: the baseline PV
# rate this reconstruction produces is compared with the measured one (d8_pv_pop reports it) and the gap is reported.
MDR_PV = dict(a_m=MDR_DT / 0.006,            # pv_tau_mem 0.006 s (hp.json of every G3 net), norse_lif_rnn.py:884-887
              R=0.01, th=0.025,              # :660, :647; membrane v = (1-a_m) v + a_m R i_syn (:2997-2999), spike v >= th, reset to 0 (:3281)
              vstd=0.004, refrac=3,          # rand_voltage_std (hp), :3011; dead time 3 substeps (:3351)
              a_syn=0.070298771342829,       # alpha_syn_pv (capture meta ATT), the PV synaptic pool
              i_base=2.0 * 0.041 * 4.0 * 0.1)  # OU baseline mean 2.0*0.041 x pfc_ou_boost 4.0 (default) x ou_boost_PV 0.1 (:2646-2657)


def md_pulse_steps(freq, n_pulses=5, lead=0, dt=MDR_DT):
    """integer substeps of an n-pulse train at `freq` Hz starting at substep `lead` (12.5 substeps at 40 Hz round to 12/13)."""
    return int(lead) + np.round(np.arange(n_pulses) / (freq * dt)).astype(int)


def md_pulses_on(S_bg, steps, p_rec, rng, refrac=MDR_REFRAC):
    """add stimulus-recruited spikes to a background train S_bg [T, n]: at each pulse step every cell not inside a dead time (and not
    already firing) is recruited with probability p_rec, and a recruited cell's dead time blocks its later background spikes.
    The un-pulsed control is S_bg itself, so the two arms share every background draw."""
    S = np.array(S_bg, np.float32)
    for t in steps:
        t = int(t)
        blocked = S[max(0, t - refrac):t + 1].any(0)
        rec = (~blocked) & (rng.random(S.shape[1]) < p_rec)
        S[t, rec] = 1
        S[t + 1:t + 1 + refrac, rec] = 0
    return S


def d8_pv_inputs(ckpt_path, cap_path):
    """one net's open-loop PV inputs: the trained weight blocks onto the PV rows (weight_hh x hh_mask, the product the capture
    observer reconstructs to rec_rel 1e-7) and, from that net's healthy capture, the rate of every presynaptic population
    (spikes per cell per substep) and the delivered efficacy of E, PV and SOM spikes (measured mean current / the current an
    efficacy-1 spike train would deliver). Also the measured PV rate, MD1 rate and MD1 efficacy for the comparison."""
    import torch
    sd = torch.load(ckpt_path, map_location="cpu", weights_only=False)["model_state_dict"]
    W = (sd["weight_hh"] * sd["hh_mask"]).numpy().astype(np.float32)
    sl = dict(E=slice(0, 819), PV=slice(819, 887), SOM=slice(887, 955), MD1=slice(1024, 1152))
    Wp = {k: W[819:887, s] for k, s in sl.items()}
    z = np.load(cap_path, allow_pickle=True)
    curr, cnt = z["curr"].astype(np.float64), z["cnt"].astype(np.float64)
    npop, ci = dict(E=819, PV=68, SOM=68, MD1=128), dict(E=0, PV=1, SOM=2, MD1=4)
    rate = {k: float(cnt[:, :, ci[k]].mean() / npop[k]) for k in npop}
    eff = {k: float(curr[:, :, 1, ci[k]].mean() / (Wp[k].sum(1).mean() * rate[k] / MDR_PV["a_syn"])) for k in ("E", "PV", "SOM")}
    return dict(W=Wp, rate=rate, eff=eff, pv_hz=rate["PV"] / MDR_DT, md1_hz=rate["MD1"] / MDR_DT,
                md1_eff=float(z["stp"][:, :, 0].mean() / max(cnt[:, :, 4].mean(), 1e-12)),
                i_md1=float(curr[:, :, 1, 4].mean()), i_tot=float(curr[:, :, 1, :].sum(-1).mean() + z["resid"][:, :, 1].mean()))


def d8_pv_pop(deliv, inp, seed=0, quiet=False, prm=MDR_PV):
    """PV spike raster [T, R, 68] of R independent replicas driven by `deliv` [T, R, 128] (the delivered MD1 s*x of md_stp_delivery
    per_step, entering i_syn one substep after the spike like spikes_for_rec). quiet=True removes the non-MD1 presynaptic trains
    (a slice-like state: only the OU baseline and the voltage noise remain). The noise stream does not depend on `deliv`, so a
    pulsed arm and its control share it exactly (common random numbers)."""
    T, R, _ = deliv.shape
    rng = np.random.default_rng(seed)
    W, rate, eff = inp["W"], inp["rate"], inp["eff"]
    WE, WP, WS, WM = W["E"].T, W["PV"].T, W["SOM"].T, W["MD1"].T
    n = WP.shape[1]
    a, am, Rm, th = prm["a_syn"], prm["a_m"], prm["R"], prm["th"]
    i_syn = np.zeros((R, n), np.float32)
    v = (rng.random((R, n)) * th).astype(np.float32)
    rho = np.zeros((R, n), int)
    out = np.zeros((T, R, n), bool)
    prev = np.zeros((R, 128), np.float32)
    for t in range(T):
        i_in = prev @ WM + prm["i_base"]
        sE, sP, sS = rng.random((R, 819)), rng.random((R, n)), rng.random((R, n))
        if not quiet:
            i_in = i_in + (sE < rate["E"]).astype(np.float32) * eff["E"] @ WE + (sP < rate["PV"]).astype(np.float32) * eff["PV"] @ WP \
                + (sS < rate["SOM"]).astype(np.float32) * eff["SOM"] @ WS
        i_syn = (1 - a) * i_syn + i_in
        v = (1 - am) * v + am * Rm * i_syn + prm["vstd"] * rng.standard_normal((R, n)).astype(np.float32)
        spk = (v >= th) & (rho <= 0)
        v = np.where(spk, 0.0, v).astype(np.float32)
        rho = np.where(spk, prm["refrac"], np.maximum(rho - 1, 0))
        out[t] = spk
        prev = deliv[t]
    return out


def d8_pulse_response(inp, freq, p_rec, n_pulses=5, R=48, lead=400, tail=60, win=10, seed=0, md1_hz=None, quiet=False, const_x=False, stp_prm=None):
    """per-pulse PV response of an n-pulse MD train. Returns the delivered MD1 efficacy per recruited spike (the transmitted
    ratio's numerator), the PV spike probability increment P_k = P(>=1 PV spike in the `win` substeps after pulse k) in the pulsed
    arm minus the same quantity in the shared-noise un-pulsed control, and the PV spike-count increment. quiet=True is the
    slice-like state (no MD1 background and no non-MD1 presynaptic spikes); const_x=True holds x = 1 (no depression) to separate
    what depression does from what summation does; stp_prm overrides MDR_STP (the depression-strength counterfactual)."""
    steps = md_pulse_steps(freq, n_pulses, lead)
    T = int(steps[-1]) + tail
    n1 = 128
    rng = np.random.default_rng(seed)
    bg_hz = 0.0 if quiet else (inp["md1_hz"] if md1_hz is None else md1_hz)
    q = bg_hz * MDR_DT / max(1e-9, 1 - bg_hz * MDR_DT * MDR_REFRAC)
    ref = np.zeros(R * n1, int)
    Sb = np.zeros((T, R * n1), np.float32)
    for t in range(T):
        f = (ref == 0) & (rng.random(R * n1) < q)
        Sb[t, f] = 1
        ref = np.where(f, MDR_REFRAC, np.maximum(ref - 1, 0))
    Sp = md_pulses_on(Sb, steps, p_rec, np.random.default_rng(seed + 1))
    sp_ = MDR_STP if stp_prm is None else stp_prm
    dp = md_stp_delivery(Sp, prm=sp_, per_step=True)["dpv_cells"]
    dc = md_stp_delivery(Sb, prm=sp_, per_step=True)["dpv_cells"]
    if const_x:
        dp, dc = Sp, Sb
    rp = d8_pv_pop(dp.reshape(T, R, n1), inp, seed + 2, quiet)
    rc = d8_pv_pop(dc.reshape(T, R, n1), inp, seed + 2, quiet)
    eff = np.array([float(dp[s].sum() / max(Sp[s].sum(), 1.0)) for s in steps])
    nrec = np.array([float(Sp[s].sum() - Sb[s].sum()) / (R * n1) for s in steps])
    P, C = [], []
    for s in steps:
        a, b = int(s) + 1, int(s) + 1 + win
        P.append(float(rp[a:b].any(0).mean() - rc[a:b].any(0).mean()))
        C.append(float(rp[a:b].sum(0).mean() - rc[a:b].sum(0).mean()))
    return dict(freq=freq, p_rec=p_rec, steps=steps, eff=eff, frac_recruited=nrec, P=np.array(P), C=np.array(C),
                pv_hz_ctrl=float(rc[lead // 2:].mean() / MDR_DT))


# ===== D10 (2026-10-23, same FIG2_STATE block): Brocker reachability. Plane of DELIVERED effects of one whole-MD write on one net:
# x = (dD, dg), dD = delivered MD1->PV current per PV cell (curr[:, :, PV, MD1]) and dg = mean E->E gate (gcell over E cells), both the
# delay-window [420, 720) mean of one trial, arm minus the untreated fault on the SAME trials (MECHWIRE captures replay seed0 96000000).
# CONE OF THE DEVICE-LEGAL EXCITATORY CLASS = the closed first quadrant {dD >= 0, dg >= 0}: an electrode adds MD spikes and cannot
# remove them; every MD1 spike delivers s*x >= 0 through non-negative weights, and the MD2 PSP trace raises the mean gate through a
# positive link (checked per net by d10_monotone). Dose limits (Shannon k 1.5) only SHRINK this set, so the quadrant is an outer bound.
D10_PRIMARY = ("s1001", "s1003", "s1004", "s1011", "s1012", "s1013", "s1014", "s1018", "s1023")   # the 15:00 ladder's primary link-scored PV nets


def d10_arm(path):
    """one F2R4 MECHWIRE capture -> per-trial delay-window delivered coordinates (D, g), MD1/MD2 rate in Hz, the bootstrap stratum
    (instructed modality), labels, and the optimiser current's mean and L1 charge from the capture meta."""
    import json
    with np.load(path, allow_pickle=False) as z:
        m = json.loads(str(z["meta"]))
        cnt = z["cnt"].astype(np.float64)
        return dict(D=z["curr"][:, :, 1, 4].astype(np.float64).mean(1), g=z["gcell"].astype(np.float64).mean(1),
                    r1=cnt[:, :, 4].mean(1) / 128 / MDR_DT, r2=cnt[:, :, 5].mean(1) / 128 / MDR_DT,
                    mod=z["instructed_modality"].astype(int), lab=np.asarray(z["lab"]), n=int(m["n_trials"]), seed0=int(m["seed0"]),
                    u_mean=m.get("u_mean"), q_u=m.get("q_u"), label=m.get("label"), net=m.get("net"),
                    d_min=float(z["curr"][:, :, 1, 4].min()),
                    # 2026-10-30 (required-results lane): additive keys only, no existing key changed. cor = per-trial correct (0/1,
                    # so d10_effect(axes=("cor",)) gives accuracy arm minus untreated with its stratified bootstrap), gcell = per-trial
                    # per-E-cell window-mean gain [n, 819] for the context-contrast pattern d10_ctx_contrast, sev/fault from the meta.
                    cor=(z["pred"].astype(int) == z["lab"].astype(int)).astype(np.float64), pred=z["pred"].astype(int),
                    gcell=z["gcell"].astype(np.float32), sev=m.get("sev"), fault=m.get("fault"), acc_meta=m.get("acc"), window=m.get("window"))


def d10_ctx_contrast(gcell, mod, idx=None):
    """POP-MATCHED context contrast K (reconstructed 2026-10-30 and reproduced to <1e-9 on K, Kc, L, dK, dL in all 62 stored cells of
    /tmp/POPM_CELLS_FULL_20261021.json from the F2RP captures): C = mean over trials of context 0 minus mean over trials of context 1 of
    the per-E-cell window-mean gain; K = sqrt(mean over cells of C^2) = L2 norm / sqrt(n_cells). Spearman is scale free, so the L2 norm
    ranks identically. idx selects a trial subset (odd/even halves)."""
    g = np.asarray(gcell, np.float64); m = np.asarray(mod)
    if idx is not None:
        g, m = g[idx], m[idx]
    c = g[m == 0].mean(0) - g[m == 1].mean(0)
    return float(np.sqrt((c ** 2).mean()))


def d10_effect(arm, unt, nboot=10000, seed=20261023, axes=("D", "g", "r1", "r2")):
    """arm minus untreated on the same trials: point value, stratified-trial bootstrap 95 % CI (one resample shared by every axis,
    the D1 / canon_verdict _lad_link_W logic) and sigma = the untreated arm's between-trial SD of that axis (the scale used for margins)."""
    if arm["n"] != unt["n"] or arm["seed0"] != unt["seed0"] or not (arm["lab"] == unt["lab"]).all() or not (arm["mod"] == unt["mod"]).all():
        raise ValueError("arms do not replay the same trials")
    rng = np.random.default_rng(seed)
    idx = {c: np.flatnonzero(unt["mod"] == c) for c in (0, 1)}
    W = {c: rng.multinomial(len(idx[c]), np.full(len(idx[c]), 1.0 / len(idx[c])), size=nboot).astype(np.float64) for c in (0, 1)}
    out = {}
    for ax in axes:
        d = arm[ax] - unt[ax]
        b = (W[0] @ d[idx[0]] + W[1] @ d[idx[1]]) / len(d)
        out[ax] = dict(pt=float(d.mean()), lo=float(np.percentile(b, 2.5)), hi=float(np.percentile(b, 97.5)), sigma=float(unt[ax].std(ddof=1)),
                       base=float(unt[ax].mean()))
    # contract tags (F6, 2026-10-23): d10_cone asks for the TARGET's effect, and this function returns ANY arm minus the untreated
    # fault, so the pair of labels travels with the result and d10_cone checks them instead of trusting the caller.
    out["_kind"], out["_arm"], out["_unt"] = "arm_minus_untreated", arm.get("label"), unt.get("label")
    return out


def d10_cone(eff, target, label=""):
    """position of one TARGET against the excitatory cone. `target` is REQUIRED and names the arm the caller means (the suffix of the
    capture label, e.g. 'free_whole'); it must match the arm `eff` was computed from and `eff` must be an arm-minus-untreated effect, or
    this raises a ValueError naming both, so a candidate arm can never be scored as the ideal. `label` (the net) only names errors.
    OUTSIDE iff the bootstrap CI of dD or dg lies wholly below 0 (the target needs a delivered route LOWERED against the untreated
    fault); INSIDE iff both CIs are wholly >= 0; else AMBIGUOUS (a CI straddles 0). The status uses the intervals only.
    Margins in the sigma-scaled plane (x = (dD / sD, dg / sg)): dist = Euclidean distance from the point to the closed quadrant
    (0 inside), ang = angular distance in degrees from the point's direction to the nearest cone edge ray (cone = polar angle 0..90 deg;
    0 inside), phi = the polar angle itself. An axis with no between-trial variation (sigma 0 or non-finite, e.g. a saturated gate)
    cannot be scaled: x, phi, ang and dist are then NaN, margin_ok is False and bad_axes names the axis, while the status, which
    does not use sigma, stays valid. The caller must count margin_ok False and say so; it is never a silent NaN."""
    if eff.get("_kind") != "arm_minus_untreated":
        raise ValueError("%s: d10_cone needs the output of d10_effect (arm minus untreated), got kind %r" % (label, eff.get("_kind")))
    if not str(eff.get("_arm") or "").endswith(target) or not str(eff.get("_unt") or "").endswith("untreated"):
        raise ValueError("%s: d10_cone(target=%r) was handed an effect of arm %r against %r" % (label, target, eff.get("_arm"), eff.get("_unt")))
    lo_hi = [(eff[a]["lo"], eff[a]["hi"]) for a in ("D", "g")]
    outside = any(h < 0 for _, h in lo_hi)
    inside = all(l >= 0 for l, _ in lo_hi)
    status = "OUTSIDE" if outside else ("INSIDE" if inside else "AMBIGUOUS")
    bad = [a for a in ("D", "g") if not (np.isfinite(eff[a]["sigma"]) and eff[a]["sigma"] > 0)]
    if bad:
        return dict(status=status, x=[float("nan")] * 2, phi=float("nan"), ang=float("nan"), dist=float("nan"), margin_ok=False, bad_axes=bad,
                    note="%s: sigma is 0 or non-finite on axis %s, margin undefined, status taken from the intervals" % (label, bad))
    x = np.array([eff["D"]["pt"] / eff["D"]["sigma"], eff["g"]["pt"] / eff["g"]["sigma"]])
    phi = float(np.degrees(np.arctan2(x[1], x[0])))
    adif = lambda a, b: abs((a - b + 180.0) % 360.0 - 180.0)
    ang = 0.0 if 0.0 <= phi <= 90.0 else min(adif(phi, 0.0), adif(phi, 90.0))
    return dict(status=status, x=x.tolist(), phi=phi, ang=float(ang), dist=float(np.hypot(min(x[0], 0.0), min(x[1], 0.0))),
                margin_ok=True, bad_axes=[])


def d10_monotone(arms):
    """closed-loop check of the cone's premise on one net, over every arm and trial: OLS slope of delivered MD1->PV on MD1 rate and of
    the mean gate on MD2 rate (both must be > 0), their Pearson r, and the smallest delivered MD1->PV sample (must be >= 0)."""
    r1 = np.concatenate([a["r1"] for a in arms]); r2 = np.concatenate([a["r2"] for a in arms])
    D = np.concatenate([a["D"] for a in arms]); g = np.concatenate([a["g"] for a in arms])
    sl = lambda x, y: float(np.cov(x, y)[0, 1] / np.var(x, ddof=1))

    def bins(x, y, k=10):       # decile-bin means of y against x: Spearman of the bin means and the number of DOWN steps between bins
        o = np.argsort(x, kind="stable")
        m = np.array([y[c].mean() for c in np.array_split(o, k)])
        rk = np.argsort(np.argsort(m)).astype(float)
        return float(np.corrcoef(rk, np.arange(k))[0, 1]), int((np.diff(m) < 0).sum())
    sD, dD = bins(r1, D)
    sg, dg = bins(r2, g)
    return dict(slope_D_r1=sl(r1, D), r_D_r1=float(np.corrcoef(r1, D)[0, 1]), slope_g_r2=sl(r2, g), r_g_r2=float(np.corrcoef(r2, g)[0, 1]),
                d_min=float(min(a["d_min"] for a in arms)), bin_rho_D=sD, bin_down_D=dD, bin_rho_g=sg, bin_down_g=dg)


def d8_d10_selftest():
    """planted-effect tests of the D8 / D10 instruments (CPU, seconds). STP: per-pulse delivery of md_stp_delivery equals the discrete
    Tsodyks-Markram recursion written out by hand, at four rates, and the per_step=True aggregates equal the default output. Pulses: md_pulses_on adds exactly p_rec of the free cells and blocks their dead time. Cone: planted arms
    with a known effect classify OUTSIDE / INSIDE / AMBIGUOUS, and the margins of a known point match the geometry."""
    U, dd = MDR_STP["U_pv"], np.exp(-MDR_DT / MDR_STP["tau_d_pv"])
    for f in (5, 10, 20, 40):
        st = md_pulse_steps(f, 5, 20)
        S = np.zeros((int(st[-1]) + 30, 1), np.float32)
        S[st, 0] = 1
        o = md_stp_delivery(S, per_step=True)
        x, want, k = 1.0, [], 0
        for t in range(S.shape[0]):
            x = x + (1 - x) * (1 - dd)
            x = x - U * x * S[t, 0]
            if S[t, 0]:
                want.append(x)
        assert np.allclose(o["dpv_cells"][st, 0], want, atol=1e-6), f
        assert abs(o["dpv_cells"].sum() / (S.shape[0] * MDR_DT) - o["D_pv"]) < 1e-5
        assert md_stp_delivery(S).keys() == {"rate", "D_pv", "D_vip", "eff_pv", "eff_vip"}
    rng = np.random.default_rng(0)
    Sb = np.zeros((200, 4000), np.float32)
    Sp = md_pulses_on(Sb, [100], 0.3, rng)
    assert abs(Sp[100].mean() - 0.3) < 0.03 and Sp[:100].sum() == 0 and Sp[101:].sum() == 0
    # Equal trial L1 can hide very different charge per phase; the old c-only k gave both the same value.
    many, few = md_pulse_waveform(4, 1, 1), md_pulse_waveform(205, 1, 50)
    a, b = md_wave_amp(many), md_wave_amp(few)
    assert abs(many['net_charge']) < 1e-8 and abs(few['net_charge']) < 1e-8
    assert np.isclose(a['l1_cell'], b['l1_cell']) and b['k'] > a['k'] + 3
    arm = lambda dD, dg, n=200: dict(D=np.random.default_rng(1).normal(1.0, 0.05, n) + dD, g=np.random.default_rng(2).normal(0.7, 0.02, n) + dg,
                                     r1=np.zeros(n), r2=np.zeros(n), mod=np.arange(n) % 2, lab=np.zeros(n, int), n=n, seed0=1,
                                     label="pv_output_hypo_free_whole")
    unt = arm(0.0, 0.0)
    unt_ = dict(unt, label="pv_output_hypo_untreated")
    for dD, dg, want in ((-0.3, -0.1, "OUTSIDE"), (0.3, 0.1, "INSIDE"), (0.0, 0.0, "AMBIGUOUS"), (0.3, -0.1, "OUTSIDE"), (-0.3, 0.1, "OUTSIDE")):
        a = arm(dD, dg); a["D"] = unt_["D"] + dD; a["g"] = unt_["g"] + dg
        a["D"] = a["D"] + np.random.default_rng(3).normal(0, 0.001, 200); a["g"] = a["g"] + np.random.default_rng(4).normal(0, 0.001, 200)
        e = d10_effect(a, unt_, nboot=2000)
        assert d10_cone(e, "free_whole")["status"] == want, (dD, dg, d10_cone(e, "free_whole"))
        assert d10_cone(e, "free_whole")["margin_ok"]
    # contract: a candidate arm cannot be scored as the ideal, and a raw dict is not an effect
    for bad_call in (lambda: d10_cone(e, "matched_pop"), lambda: d10_cone(dict(D=e["D"], g=e["g"]), "free_whole")):
        raised = False
        try:
            bad_call()
        except ValueError:
            raised = True
        assert raised, "d10_cone accepted a mismatched or untagged effect"
    # zero between-trial variation on one axis: status stays, margin is flagged NaN, nothing raises
    flat = dict(unt_, D=np.full(200, 1.0))
    a = arm(-0.3, -0.1); a["D"] = flat["D"] - 0.3 + np.random.default_rng(5).normal(0, 0.001, 200); a["g"] = unt_["g"] - 0.1
    z = d10_cone(d10_effect(a, flat, nboot=500), "free_whole", label="planted")
    assert z["status"] == "OUTSIDE" and (not z["margin_ok"]) and z["bad_axes"] == ["D"] and np.isnan(z["dist"]), z
    fake = dict(D=dict(pt=-1.0, lo=-1.1, hi=-0.9, sigma=1.0), g=dict(pt=-1.0, lo=-1.1, hi=-0.9, sigma=1.0),
                _kind="arm_minus_untreated", _arm="pv_output_hypo_free_whole", _unt="pv_output_hypo_untreated")
    c = d10_cone(fake, "free_whole")
    assert abs(c["dist"] - np.sqrt(2)) < 1e-9 and abs(c["ang"] - 135.0) < 1e-9
    return True


# --- BROCKER STEP THREE (2026-10-23): charge-balanced patterns and the surrogate search objective.
# Step one (the ideal cell-by-cell ceiling solution) is done; md_current_modes above says what of it a single
# electrode cannot deliver. Geometry and total trial charge alone do NOT prove per-phase safety or device delivery.
# Pre-registration: FIG2_STATE_AND_PLAN_20261018.md, block "2026-10-23 BROCKER STEP THREE".
MDR_QCELL = 12.3            # lane dose budget: L1 per MD cell per trial (820 substeps x 0.015; Q 3148.8 over 256 cells)
MDR_K1X = -0.87             # Shannon k of a 1x-Q dose on the 1 mA / 90 us contact anchor (lane table,
#                             LIT_PROMPTS_MD_STIM_ROUTE_AND_SUPPRESSION_20261022.md), at 213 pulses per trial.
#                             Shannon k depends on charge PER PHASE, not total L1 charge over the trial.
MDR_REF_PHASE_CHARGE = MDR_QCELL / (2 * 213)


def md_pulse_waveform(period, width=1, R=1, pol="cath", burst=None, n_steps=820, dt=MDR_DT):
    """unit-amplitude SIGNED whole-MD current waveform [n_steps] for one charge-balanced candidate, with its realised parameters.
    `period` = inter-pulse interval in SUBSTEPS (integer; f = 1/(period*dt), so 2 ms quantises the rate grid);
    `width` = leading-phase substeps; `R` = requested return-phase substeps, spread at -width/R_eff per substep so every
    pulse is charge balanced exactly. The harness caps the return at the gap (train_wave d = min(R, gap-1), pinned grid
    stage dbs_pulse_F2P1/F2P1_20261021.txt), so R_eff = min(R, period - width) here too and the realised R is returned;
    arms whose R collapses to the same R_eff are the same arm and must be de-duplicated by `key`.
    `pol` 'cath' = depolarising phase first (lane convention cathodic = positive u), 'anod' = hyperpolarising first.
    `burst` = None for a continuous train, else (burst_ms, period_ms) with `period` the INTRA-burst interval.
    A pulse whose leading phase plus return does not fit inside the burst window or the trial is dropped, never
    truncated, so the waveform is charge balanced to float error (`net_charge`)."""
    period, width = int(period), int(width)
    n_steps = int(n_steps)
    R_eff = int(min(int(R), period - width))
    out = dict(period=period, f_hz=1.0 / (period * dt), width=width, R_req=int(R), R=R_eff, pol=pol,
               burst=burst, n_pulse=0, l1_unit=0.0, net_charge=0.0, duty=1.0, wave=None, feasible=False)
    if R_eff < 1 or width < 1 or period < width + 1:
        return out
    w = np.zeros(n_steps, np.float64)
    if burst is None:
        onsets = list(range(0, n_steps, period))
        win_end = {o: n_steps for o in onsets}
    else:
        burst_ms, period_ms = burst
        bur, per = burst_ms / (dt * 1000.0), period_ms / (dt * 1000.0)
        out["duty"] = float(min(1.0, bur / per))
        onsets, win_end = [], {}
        for b0 in np.arange(0, n_steps, per):
            end = int(min(round(b0 + bur), n_steps))
            for o in range(int(round(b0)), end, period):
                onsets.append(o)
                win_end[o] = end
    s = 1.0 if pol == "cath" else -1.0
    if pol not in ("cath", "anod"):
        raise ValueError(pol)
    n = 0
    for o in onsets:
        if o + width + R_eff > min(win_end[o], n_steps):
            continue
        w[o:o + width] += s * 1.0
        w[o + width:o + width + R_eff] += -s * width / R_eff
        n += 1
    out.update(wave=w, n_pulse=n, l1_unit=float(np.abs(w).sum()), net_charge=float(w.sum()),
               feasible=n > 0)
    out["key"] = (period, width, R_eff, pol, burst)
    return out


def md_wave_amp(wf, c=1.0, q_cell=MDR_QCELL):
    """first-phase amplitude at which a waveform spends exactly c x Q of L1 per MD cell per trial, and the arm's
    Shannon k. `phase_charge` is the leading-phase charge (amplitude x width); k must use that rather than c,
    since a sparse arm inside the total-trial budget can concentrate much more charge in each phase."""
    l1 = float(wf["l1_unit"])
    if not wf["feasible"] or abs(float(wf["net_charge"])) > 1e-8:
        raise ValueError("pulse waveform must be feasible and exactly charge-balanced before dose scoring")
    amp = c * q_cell / max(l1, 1e-12)
    phase_charge = float(amp * wf["width"])
    return dict(c=float(c), amp=float(amp), l1_cell=float(amp * l1),
                k=float(MDR_K1X + 2.0 * np.log10(phase_charge / MDR_REF_PHASE_CHARGE)),
                phase_charge=phase_charge)


def md_gain_cells(S2, W2, a_cells, alpha=MDR_PSP_ALPHA):
    """per-E-cell mean E->E gain under a UNIFORM MD2 write: g_i = mean_t sigmoid(a_i + (W2 @ rho_t)_i), rho the summed
    per-MD2-cell PSP trace (rho <- (1-alpha) rho + s). W2 [n_e, n_md2] is the MD2 block of W_MD_to_pfc and a_cells the
    per-cell offset calibrated so the untreated arm reproduces that net's measured per-cell gain (P3: 47-53 % of E cells
    have a negative MD2 column sum, so a uniform write raises the gain on some cells and lowers it on others; that is
    the whole reason the PATTERN axis exists). Returns the [n_e] mean-gain vector."""
    S2 = np.asarray(S2, np.float64)
    rho = np.empty_like(S2)
    r = S2[:50].mean(0) / alpha
    for t in range(S2.shape[0]):                      # the trace is recursive; the per-cell gate is not
        r = (1 - alpha) * r + S2[t]
        rho[t] = r
    return np.mean(1.0 / (1.0 + np.exp(-(a_cells[None, :] + rho @ np.asarray(W2, np.float64).T))), axis=0)


def md_route_delivered(S, n1=128, k_rho=0.0, a=0.0, W2=None, a_cells=None, dt=MDR_DT):
    """DELIVERED MD->PFC coordinates of one MD spike-train block S [T, n_md]: MD1->PV drive per cell per second,
    MD2->VIP drive per cell per second, the mean E->E gain through the fitted scalar link, the per-cell gain vector
    when (W2, a_cells) are given, and the two MD rates (recruitment check only, never the score)."""
    S = np.asarray(S)
    d1, d2 = md_stp_delivery(S[:, :n1], dt=dt), md_stp_delivery(S[:, n1:], dt=dt)
    out = dict(D_pv=d1["D_pv"], D_vip=d2["D_vip"], eff_pv=d1["eff_pv"], eff_vip=d2["eff_vip"],
               md1_hz=d1["rate"], md2_hz=d2["rate"], g=md_gain_mean(S[:, n1:], k_rho, a))
    out["g_cells"] = md_gain_cells(S[:, n1:], W2, a_cells) if W2 is not None else None
    return out


def route_objective(cand, unt, ideal, w=(0.2, 0.5, 0.3), eps=1e-9, reachable=None):
    """distance of a candidate's DELIVERED effect from the target circuit effect. The level and drive axes
    are scaled by the untreated -> ideal gap; the pattern axis measures direction ONLY:
      e_L gain LEVEL   |dg_cand - dg_ideal| / |dg_ideal|
      e_P gain PATTERN DIRECTION 1 - cos(dg_cells_cand, dg_cells_ideal), 0 = aligned, 1 = orthogonal,
          2 = opposite. Even e_P = 0 does not imply the pattern's magnitude is restored; inspect the
          cell-vector norm ratio and gain-level error separately before claiming restoration.
      e_D delivered MD1->PV drive  |dD_cand - dD_ideal| / |dD_ideal|
    J = w . (e_L, e_P, e_D) with the pre-registered weights (0.2, 0.5, 0.3): the repair fraction tracks the pattern
    deficit (Spearman 0.43, p 0.015, 31 cells) and not the level (0.08, p 0.67), FIG2_STATE_AND_PLAN 17:00 block.
    An axis whose ideal gap is below `eps`, or whose input is missing, returns nan and its weight is renormalised
    over the axes that are present; `axes` names the ones used.
    `reachable` = {axis_key: achievable_sign}, e.g. {"g": +1} when the plant can only RAISE that quantity. If the
    target gap on that axis runs the other way the axis is UNREACHABLE BY CONSTRUCTION: its error is still computed
    and reported (its best achievable value is 1.0, i.e. doing nothing), but it is EXCLUDED from J and its weight is
    renormalised over the rest, and `unreachable` names it. Without this the axis still differentiates candidates and
    so pulls the search toward not moving an axis it cannot move, which here fights the only reachable route (the
    C-C gate measured 1.93x to 11.55x untreated delivered MD output at a calibrated 5 Hz baseline and nothing below,
    so an additive electrode cannot lower the gain LEVEL at any legal pattern; MD1->PV stays open because that
    synapse depresses)."""
    o, used, val, unreach = {}, [], [], []
    reachable = reachable or {}
    for nm, key in (("e_L", "g"), ("e_D", "D_pv")):
        gap = ideal[key] - unt[key]
        o[nm] = float(abs((cand[key] - unt[key]) - gap) / abs(gap)) if abs(gap) > eps else float("nan")
        s = reachable.get(key)
        if s and abs(gap) > eps and np.sign(gap) != np.sign(s):
            unreach.append(nm)
    gi = None if ideal.get("g_cells") is None or cand.get("g_cells") is None else (
        np.asarray(ideal["g_cells"]) - np.asarray(unt["g_cells"]), np.asarray(cand["g_cells"]) - np.asarray(unt["g_cells"]))
    if gi is None or np.linalg.norm(gi[0]) < eps or np.linalg.norm(gi[1]) < eps:
        o["e_P"] = float("nan")
    else:
        o["e_P"] = float(1.0 - np.dot(gi[1], gi[0]) / (np.linalg.norm(gi[1]) * np.linalg.norm(gi[0])))
    for wi, nm in zip(w, ("e_L", "e_P", "e_D")):
        if np.isfinite(o[nm]) and nm not in unreach:
            used.append(wi); val.append(o[nm])
    o["unreachable"] = unreach
    o["axes"] = [nm for nm in ("e_L", "e_P", "e_D") if np.isfinite(o[nm]) and nm not in unreach]
    o["J"] = float(np.dot(used, val) / sum(used)) if used else float("nan")
    return o


def route_reachability(unt, ideal, reachable, eps=1e-9):
    """Which axes of one net's target a given stimulation class can move AT ALL, before any candidate is evaluated.
    `reachable` = {axis_key: achievable_sign}. Returns the per-axis required sign, whether it is reachable, and
    `dead` = True when every DIRECTIONAL axis (gain level, PV drive) requires a direction the class cannot produce.
    This is deterministic arithmetic over two measured inputs (the target's sign and the class's one-sidedness), so
    it costs nothing and must be run BEFORE a search, not discovered by one."""
    # [2026-10-23 review] this function exists to FIRE A KILL, so it must not be able to pass by omission. The first
    # version read `reachable.get(key)` and treated a MISSING axis, and a 0, as reachable, so `reachable={}` would have
    # marked every axis reachable and silently disabled the kill: exactly the silent-default class in CURRENT_STATUS.md
    # section E. A missing axis now raises, and 0 ("the class cannot move this axis in either direction") is UNREACHABLE.
    missing = [k for k in ("g", "D_pv") if k not in reachable]
    if missing:
        raise KeyError('route_reachability needs an achievable sign for every axis; missing %s. Pass 0 to declare an '
                       'axis immovable by this class, never omit it.' % missing)
    out = {}
    for key in ("g", "D_pv"):
        gap = float(ideal[key] - unt[key])
        s = reachable[key]
        can = int(np.sign(s)) if s is not None else None
        if abs(gap) <= eps:
            ok = True                                  # the target asks for no movement on this axis
        elif can is None:
            ok = True                                  # the class's sign on this axis is unknown, not shown unreachable
        elif can == 0:
            ok = False                                 # declared immovable
        else:
            ok = bool(np.sign(gap) == can)
        out[key] = dict(gap=gap, need=int(np.sign(gap)) if abs(gap) > eps else 0, can=can, reachable=ok)
    out["dead"] = not any(out[k]["reachable"] for k in ("g", "D_pv"))
    return out


def constrained_pattern_cells(periods=(3, 4, 6, 8, 12, 16, 25, 50, 100, 205), widths=(1, 2, 3, 5),
                              returns=(1, 2, 4, 10, 25, 50, 100), pols=("cath", "anod"),
                              bursts=(None, (50, 500), (50, 1000), (50, 2000), (100, 500), (100, 1000),
                                      (100, 2000), (200, 500), (200, 1000), (200, 2000)),
                              charges=(0.25, 0.5, 1.0, 2.0, 4.0, 8.0), n_steps=820, dt=MDR_DT):
    """every DE-DUPLICATED feasible cell of the constrained pattern space, as (waveform dict, dose dict). Discrete axes:
    period (rate, quantised by the 2 ms substep), leading-phase width, return duration R, leading polarity, burst
    (width_ms, period_ms) with None = continuous. Continuous axis: charge c as a multiple of Q (amplitude is then
    determined). Cells differing only in a requested R that the gap caps to the same R_eff are one cell."""
    seen, out = set(), []
    for per in periods:
        for wd in widths:
            for R in returns:
                for pol in pols:
                    for bu in bursts:
                        wf = md_pulse_waveform(per, wd, R, pol, bu, n_steps=n_steps, dt=dt)
                        if not wf["feasible"] or wf["key"] in seen:
                            continue
                        seen.add(wf["key"])
                        for c in charges:
                            out.append((wf, md_wave_amp(wf, c)))
    return out


def constrained_pattern_search(plant, unt, ideal, cells=None, seed=0, w=(0.2, 0.5, 0.3), n_steps=820,
                               progress=None, **grid):
    """Brocker step three, tier 1 (CPU surrogate, open loop, no behaviour): evaluate EVERY cell of the constrained
    space on the distance to the target circuit effect and return the WHOLE trajectory, winners and failures alike.
    `plant` = dict(bg_mu, bg_sd, n_cells, n1, k_rho, a, W2=None, a_cells=None) calibrated to one network; `unt` and
    `ideal` are that network's untreated and ideal-solution delivered coordinates (same keys as md_route_delivered).
    Each row carries the full parameterisation, the realised R, the dose, the Shannon k, the delivered coordinates
    and every objective axis, so the report can print the search, not just the winner."""
    cells = constrained_pattern_cells(n_steps=n_steps, **grid) if cells is None else cells
    rows = []
    for i, (wf, dose) in enumerate(cells):
        rng = np.random.default_rng(seed)
        S = md_write_lif_sfa(None, dose["amp"], plant["bg_mu"], plant["bg_sd"], plant["n_cells"], rng,
                             wave=wf["wave"])
        d = md_route_delivered(S, n1=plant["n1"], k_rho=plant["k_rho"], a=plant["a"],
                               W2=plant.get("W2"), a_cells=plant.get("a_cells"))
        r = dict(i=i, f_hz=wf["f_hz"], period=wf["period"], width=wf["width"], R=wf["R"], R_req=wf["R_req"],
                 pol=wf["pol"], burst=wf["burst"], duty=wf["duty"], n_pulse=wf["n_pulse"], **dose)
        r.update({k: v for k, v in d.items() if k != "g_cells"})
        r.update(route_objective(d, unt, ideal, w=w, reachable=plant.get("reachable")))
        rows.append(r)
        if progress and i % progress == 0:
            print("[pattern %d/%d] J %.3f" % (i, len(cells), r["J"]), flush=True)
    return rows


# ======================================================================================================================
# FAULT-INTERACTION MEASURES (2026-10-23, rule FI-20261023 sha16 b2790f48a2af33b0, FIG2_STATE_AND_PLAN_20261018.md;
# REQUIRED ITEM 4). Verdict, loaders and the planted self-test live in canon_verdict.py (--fi, --fi-selftest).
#   block_rank        within-unit rank of the measures (fig_3 block-rank; reported beside RAW, which is primary here)
#   parse_fault_doses installed doses of the two edge faults from a timeline fault string ('a@x+b@y' or 'a' + sev)
#   loewe_rays        isobologram rays of one calibration job: per ray the iso-effective component doses at the job's
#                     target (A19 / FXMIX rule: settled trials, cumulative-min monotone curve, linear interpolation)
#   loewe_ci          dA / DA + dB / DB;  ray_correct: move a state along its ray to another target (capture-corrected)
#   chord_interaction cross-fitted position of a mixture centroid against the chord between its two parents
#   cem_rate_weights  weighted coarsened exact matching on (PFC E rate, MD rate), the FIELDSIG cond=rm logic
# ======================================================================================================================
def block_rank(X):
    """Rank each unit's measures against each other (last axis), scaled to [0, 1]; identical to fig_3's blockrank."""
    X = np.asarray(X, np.float64)
    return np.argsort(np.argsort(X, axis=-1), axis=-1) / float(X.shape[-1] - 1)


def parse_fault_doses(fault, sev, names):
    """Installed severity of each fault in `names` for one timeline entry: 'a@0.12+b@0.30' (sev ignored) or a single
    fault name with its severity in `sev`; '' = healthy. A fault name outside `names` raises."""
    out = dict((n, 0.0) for n in names)
    f = str(fault).strip()
    if not f:
        return tuple(out[n] for n in names)
    for p in f.split('+'):
        if '@' in p:
            nm, v = p.split('@')
            v = float(v)
        else:
            nm, v = p, float(sev)
        if nm not in out:
            raise ValueError('fault %s not in edge %s' % (nm, names))
        out[nm] += v
    return tuple(out[n] for n in names)


def _ray_fit(r, dA, dB, acc, tgt):
    """One calibration ray (grid sorted by r ascending): cumulative-min accuracy, linear interpolation of the target in r
    (np.interp(-tgt, -a, r), the A19 form); clipped at the grid ends. -> (dA*, dB*, r*, flag)."""
    a = np.minimum.accumulate(np.asarray(acc, np.float64))
    if len(r) == 1:
        return dA[0], dB[0], r[0], 'single'
    if tgt >= a[0]:
        return dA[0], dB[0], r[0], 'clip_low'
    if tgt <= a[-1]:
        return dA[-1], dB[-1], r[-1], 'clip_high'
    rs = float(np.interp(-tgt, -a, r))
    return float(np.interp(rs, r, dA)), float(np.interp(rs, r, dB)), rs, 'interp'


def loewe_rays(job, names, min_pos=8, n_boot=0, seed=0, ang_tol=2e-3):
    """Isobologram rays of ONE calibration job.
    job: dict cor [K, C] (0/1 per trial and chain), stretch [K], pos [K], fault [K], sev [K], healthy (stretch name),
         target ('ref', stretch) = that stretch's accuracy, or ('drop', D) = healthy accuracy minus D,
         skip (stretch-name prefixes to ignore, default separators 'SEP').
    Fault stretches are grouped into rays by the angle of (dA, dB) (a gap > ang_tol rad starts a new ray); along a ray
    the parameter is r = |(dA, dB)|, proportional to the scale c while no component is capped. Accuracy of a stretch =
    mean correctness over its trials with pos >= min_pos, all chains. Chain bootstrap = the job's chains resampled
    jointly over all stretches (chains carry state along the timeline).
    -> dict rays [{angle, stretches, r, dA, dB, acc, point (dA*, dB*), r_star, flag, boot [n_boot, 2]}], healthy_acc,
       target, stretch_acc, boot_target, n_chains."""
    cor = np.asarray(job['cor'], np.float64)
    K, C = cor.shape
    st = np.asarray(job['stretch']).astype(str)
    pos = np.asarray(job['pos'])
    skip = tuple(job.get('skip', ('SEP',)))
    keep = pos >= min_pos
    snames = [s for s in dict.fromkeys(st) if not s.startswith(skip)]
    S = np.array([(cor * ((st == s) & keep)[:, None]).sum(0) for s in snames])
    N = np.array([np.full(C, float(((st == s) & keep).sum())) for s in snames])
    if (N[:, 0] == 0).any():
        raise ValueError('stretch without a trial at pos >= %d: %s' % (min_pos, [s for s, n in zip(snames, N[:, 0]) if n == 0]))
    import re as _re
    dose = {}
    foreign = []
    for s in snames:
        i = np.nonzero(st == s)[0][0]
        try:
            dose[s] = parse_fault_doses(job['fault'][i], job['sev'][i], names)
        except ValueError:                               # a fault outside this edge (e.g. the third pure fault of FXCALP)
            foreign.append(s)
    hname = job['healthy']
    tkind, tval = job['target']
    fault_st = [s for s in snames if s not in foreign and s != hname and (dose[s][0] > 0 or dose[s][1] > 0)]
    ang = dict((s, float(np.arctan2(dose[s][1], dose[s][0]))) for s in fault_st)
    named = {}
    for s in fault_st:                                   # 'm075_c150' style: the prefix names the ray (survives capping)
        mm = _re.match(r'^(.+)_c\d+$', s)
        if mm:
            named.setdefault(mm.group(1), []).append(s)
    groups = list(named.values())
    rest = [s for s in fault_st if not any(s in g for g in groups)]
    for s in sorted(rest, key=lambda s_: ang[s_]):
        if groups and len(groups) > len(named) and ang[s] - ang[groups[-1][-1]] <= ang_tol:
            groups[-1].append(s)
        else:
            groups.append([s])
    groups = [sorted(g, key=lambda s_: np.hypot(*dose[s_])) for g in groups]
    groups = sorted(groups, key=lambda g: float(np.mean([ang[s] for s in g])))
    idx = dict((s, i) for i, s in enumerate(snames))

    def accs(W):
        return (W @ S.T) / (W @ N.T)

    def fit_all(arow):
        h = arow[idx[hname]]
        tgt = arow[idx[tval]] if tkind == 'ref' else h - float(tval)
        res = []
        for g in groups:
            rr = np.array([np.hypot(*dose[s]) for s in g])
            dA = np.array([dose[s][0] for s in g])
            dB = np.array([dose[s][1] for s in g])
            if tkind == 'ref' and tval in g:
                j = g.index(tval)
                res.append((dA[j], dB[j], rr[j], 'ref'))
            else:
                res.append(_ray_fit(rr, dA, dB, [arow[idx[s]] for s in g], tgt))
        return h, tgt, res

    a0 = accs(np.ones((1, C)))[0]
    h0, t0, fit0 = fit_all(a0)
    rays = []
    for g, f in zip(groups, fit0):
        capped = bool(np.ptp([ang[s] for s in g]) > ang_tol)          # a component hit its cap: the ray bends
        rays.append(dict(angle=float(np.mean([ang[s] for s in g])), stretches=list(g), r=[float(np.hypot(*dose[s])) for s in g],
                         dA=[dose[s][0] for s in g], dB=[dose[s][1] for s in g], acc=[float(a0[idx[s]]) for s in g],
                         point=(float(f[0]), float(f[1])), r_star=float(f[2]), flag=f[3] + ('_capped' if capped else ''), boot=None))
    out = dict(rays=rays, healthy_acc=float(h0), target=float(t0), stretch_acc=dict((s, float(a0[idx[s]])) for s in snames),
               boot_target=None, n_chains=C)
    if n_boot:
        rng = np.random.default_rng(seed)
        W = np.stack([np.bincount(rng.integers(0, C, C), minlength=C) for _ in range(n_boot)]).astype(np.float64)
        Ab = accs(W)
        bt = np.zeros(n_boot)
        bp = np.zeros((len(groups), n_boot, 3))
        for b in range(n_boot):
            _, tb, fb = fit_all(Ab[b])
            bt[b] = tb
            for j, f in enumerate(fb):
                bp[j, b] = f[0], f[1], f[2]
        out['boot_target'] = bt
        for j, (ry, g) in enumerate(zip(rays, groups)):
            ry['boot'] = bp[j, :, :2]
            ry['rstar_boot'] = bp[j, :, 2]
            ry['acc_boot'] = Ab[:, [idx[s] for s in g]]
    return out


def loewe_ci(dA, dB, DA, DB):
    """Loewe combination index at the common effect level: dA / DA + dB / DB (vectorised). < 1 synergy, > 1 antagonism."""
    return np.asarray(dA, np.float64) / np.asarray(DA, np.float64) + np.asarray(dB, np.float64) / np.asarray(DB, np.float64)


def ray_correct(ray, acc_obs, tgt):
    """Move a state on calibration ray `ray` (installed at the ray's fitted point) along the ray from its observed accuracy
    `acc_obs` to `tgt`, with the local slope d(acc)/dr of the ray's cumulative-min curve at r*; beyond the grid the
    move is linear in r. -> (dA', dB'), or (nan, nan) when the local slope is not negative."""
    r = np.asarray(ray['r'], np.float64)
    if len(r) < 2:
        return tuple(ray['point'])
    a = np.minimum.accumulate(np.asarray(ray['acc'], np.float64))
    rs = ray['r_star']
    j = int(np.clip(np.searchsorted(r, rs) - 1, 0, len(r) - 2))
    sl = (a[j + 1] - a[j]) / (r[j + 1] - r[j])
    if not sl < 0:
        return (np.nan, np.nan)
    r2 = rs + (tgt - acc_obs) / sl
    if r[0] <= r2 <= r[-1]:
        return float(np.interp(r2, r, ray['dA'])), float(np.interp(r2, r, ray['dB']))
    return float(ray['point'][0] * r2 / rs), float(ray['point'][1] * r2 / rs)


def _chord_fold(cH, cA, cB, cM, gH, gA, gB):
    """Geometry (normal n) from centroids g*, scores from centroids c*. -> (I, h, t, off) for one fold."""
    v = gB - gA
    q = (gA + gB) / 2.0 - gH
    vv = float(v @ v)
    nvec = q - (q @ v / vv) * v if vv > 0 else q
    nn = float(np.sqrt(nvec @ nvec))
    if not nn > 0 or not np.isfinite(nn):
        return (np.nan,) * 4
    nvec = nvec / nn
    vc = cB - cA
    vcc = float(vc @ vc)
    m_c = (cA + cB) / 2.0
    h = float((m_c - cH) @ nvec)
    num = float((cM - m_c) @ nvec)
    t = float((cM - cA) @ vc / vcc) if vcc > 0 else np.nan
    d = cM - m_c
    res = d - (d @ v / vv) * v - num * nvec
    off = float(np.sqrt(res @ res) / abs(h)) if h != 0 else np.nan
    return (num / h if h != 0 else np.nan), h, t, off


def rate_residualise(X, R, grp, fit_groups=('H', 'A', 'B'), cal=0.5, score_groups=None):
    """Rate-adjusted twin (rule FI-20261023 amendment 1 sha16 a0584614d3e95244). OLS of every measure on [1, rE, rMD],
    ONE slope per measure pooled across states, FITTED on `fit_groups` only (healthy and the two pure parents; mixtures
    never enter the fit), APPLIED to every unit. R [U, 2] = (PFC E rate, MD rate), z-scored here over the units of
    `score_groups` (default: every labelled unit).
    -> (Xr [U, F] residuals, diag): diag r2 (per measure, on the fit units), r2_median, coef, support {group: bool}
    (its mean covariates lie inside the fit groups' group-mean range extended by `cal` SD), range."""
    X = np.asarray(X, np.float64)
    R = np.asarray(R, np.float64)
    grp = np.asarray(grp).astype(str)
    use = np.isin(grp, list(score_groups)) if score_groups is not None else np.ones(len(X), bool)
    mu = R[use].mean(0)
    sd = R[use].std(0)
    sd[sd == 0] = 1.0
    Z = (R - mu) / sd
    D = np.column_stack([np.ones(len(X)), Z])
    f = np.isin(grp, list(fit_groups))
    coef, *_ = np.linalg.lstsq(D[f], X[f], rcond=None)
    Xr = X - D @ coef
    ss_res = (Xr[f] ** 2).sum(0)
    ss_tot = ((X[f] - X[f].mean(0)) ** 2).sum(0)
    r2 = np.where(ss_tot > 0, 1.0 - ss_res / np.where(ss_tot > 0, ss_tot, 1.0), 0.0)
    gm = np.array([Z[grp == g].mean(0) for g in fit_groups])
    lo, hi = gm.min(0) - cal, gm.max(0) + cal
    sup = {}
    for g in dict.fromkeys(grp[use]):
        m = Z[grp == g].mean(0)
        sup[g] = bool(np.all(m >= lo) and np.all(m <= hi))
    return Xr, dict(r2=r2.tolist(), r2_median=float(np.median(r2)), coef=coef, support=sup,
                    range=[lo.tolist(), hi.tolist()], group_mean=dict((g, Z[grp == g].mean(0).tolist()) for g in dict.fromkeys(grp[use])))


def chord_interaction(X, grp, chain, w=None, mixes=(), n_split=50, n_boot=2000, seed=20261023, resid=None):
    """Position of each mixture centroid against the chord between its parents (rule FI-20261023 section 2).
    X [U, F] scaled features; grp [U] labels 'H', 'A', 'B' or a mixture key; chain [U] chain id; w = None (all 1), an
    array [U], or a dict {mixture key: array [U]} (rate twin: weights differ per share).
    I = ((M - m) . n) / ((m - H) . n), m = (A + B) / 2, n = unit normal to the chord B - A inside plane (H, A, B),
    pointing away from H: 0 on the chord, > 0 beyond it (super-additive), < 0 toward healthy (sub-additive).
    Cross-fitted: n from one chain half, numerator and denominator from the other, swapped and averaged. Point = mean
    over n_split random splits; bootstrap = n_boot replicates, each a fresh split with chains resampled within each half.
    All keys share each split and each resample, so the mean over keys has a joint bootstrap (key '_mean').
    -> {key: dict(I, h, t, off, I_boot [n_boot], h_boot [n_boot])} plus '_mean': dict(I, I_boot)."""
    X = np.asarray(X, np.float64)
    grp = np.asarray(grp).astype(str)
    chain = np.asarray(chain)
    ch_ids = np.unique(chain)
    C = len(ch_ids)
    cix = np.searchsorted(ch_ids, chain)
    rng = np.random.default_rng(seed)
    mixes = list(mixes)
    F = X.shape[1]
    Rd = None
    if resid is not None:                                # rule FI-20261023 amendment 1: refit the rate model per replicate
        Rd = np.asarray(resid['R'], np.float64)
        Rd = np.column_stack([np.ones(len(Rd)), Rd])
        fitg = tuple(resid.get('fit', ('H', 'A', 'B')))
    SS = {}
    for key in mixes:
        wk = w.get(key) if isinstance(w, dict) else w
        wk = np.ones(len(X)) if wk is None else np.asarray(wk, np.float64)
        for g in ('H', 'A', 'B', key):
            m = (grp == g) * wk
            sx = np.stack([np.bincount(cix, weights=m * X[:, f], minlength=C) for f in range(F)], 1)
            sw = np.bincount(cix, weights=m, minlength=C)
            e = {}
            if Rd is not None:
                e['sr'] = np.stack([np.bincount(cix, weights=m * Rd[:, j], minlength=C) for j in range(Rd.shape[1])], 1)
                e['srr'] = np.stack([np.bincount(cix, weights=m * Rd[:, i] * Rd[:, j], minlength=C)
                                     for i in range(Rd.shape[1]) for j in range(Rd.shape[1])], 1)
                e['srx'] = np.stack([np.bincount(cix, weights=m * Rd[:, i] * X[:, f], minlength=C)
                                     for i in range(Rd.shape[1]) for f in range(F)], 1)
            SS[(key, g)] = (sx, sw, e)

    def coefs(key, mult):
        """Weighted OLS of every measure on [1, rE, rMD] over the fit groups under this replicate's chain weights."""
        p = Rd.shape[1]
        A = np.zeros((p, p))
        B = np.zeros((p, F))
        for g in fitg:
            _, _, e = SS[(key, g)]
            A += (mult @ e['srr']).reshape(p, p)
            B += (mult @ e['srx']).reshape(p, F)
        try:
            return np.linalg.solve(A, B)
        except np.linalg.LinAlgError:
            return np.full((p, F), np.nan)

    def cent(key, g, mult, cf=None):
        sx, sw, e = SS[(key, g)]
        den = mult @ sw
        if den <= 0:
            return np.full(F, np.nan)
        xb = (mult @ sx) / den
        if cf is None:
            return xb
        return xb - ((mult @ e['sr']) / den) @ cf

    def stat(key, m1, m2):
        f1c = coefs(key, m1) if Rd is not None else None
        f2c = coefs(key, m2) if Rd is not None else None
        c1 = [cent(key, g, m1, f1c) for g in ('H', 'A', 'B', key)]
        c2 = [cent(key, g, m2, f2c) for g in ('H', 'A', 'B', key)]
        f1 = _chord_fold(*c2, *c1[:3])
        f2 = _chord_fold(*c1, *c2[:3])
        return tuple((a + b) / 2.0 for a, b in zip(f1, f2))

    pts = dict((k, []) for k in mixes)
    for _ in range(n_split):
        p = rng.permutation(C)
        m1 = np.zeros(C)
        m2 = np.zeros(C)
        m1[p[:C // 2]] = 1.0
        m2[p[C // 2:]] = 1.0
        for k in mixes:
            pts[k].append(stat(k, m1, m2))
    Ib = dict((k, np.zeros(n_boot)) for k in mixes)
    hb = dict((k, np.zeros(n_boot)) for k in mixes)
    for b in range(n_boot):
        p = rng.permutation(C)
        h1, h2 = p[:C // 2], p[C // 2:]
        m1 = np.bincount(rng.choice(h1, len(h1)), minlength=C).astype(np.float64)
        m2 = np.bincount(rng.choice(h2, len(h2)), minlength=C).astype(np.float64)
        for k in mixes:
            s_ = stat(k, m1, m2)
            Ib[k][b], hb[k][b] = s_[0], s_[1]
    out = {}
    for k in mixes:
        P = np.array(pts[k])
        out[k] = dict(I=float(np.nanmean(P[:, 0])), h=float(np.nanmean(P[:, 1])), t=float(np.nanmean(P[:, 2])),
                      off=float(np.nanmean(P[:, 3])), I_boot=Ib[k], h_boot=hb[k])
    if mixes:
        out['_mean'] = dict(I=float(np.mean([out[k]['I'] for k in mixes])), I_boot=np.mean([Ib[k] for k in mixes], 0))
    return out


def cem_rate_weights(R, grp, groups, cal=0.5):
    """Weighted coarsened exact matching (rule FI-20261023 section 3; FIELDSIG caliper CAL = 0.5 SD). R [U, 2] per-unit
    (PFC E rate, MD rate); the units of `groups` are z-scored over their pooled units and binned into 2-D cells of
    width `cal`; in each cell every group's units get weight n_min / n_g (0 when a group is missing from the cell).
    -> (w [U] (0 outside `groups`), eff {g: sum w / n_g}, smd {'E', 'MD': largest between-group difference of the
       weighted means, pooled-SD units}, smd_raw {same before matching})."""
    R = np.asarray(R, np.float64)
    grp = np.asarray(grp).astype(str)
    sel = np.isin(grp, list(groups))
    mu = R[sel].mean(0)
    sd = R[sel].std(0)
    sd[sd == 0] = 1.0
    Z = (R - mu) / sd
    cell = np.floor(Z / cal).astype(np.int64)
    key = cell[:, 0] * 1000003 + cell[:, 1]
    w = np.zeros(len(R))
    for k in np.unique(key[sel]):
        m = sel & (key == k)
        n = [int((m & (grp == g)).sum()) for g in groups]
        if min(n) == 0:
            continue
        for g, ng in zip(groups, n):
            w[m & (grp == g)] = min(n) / float(ng)
    eff = dict((g, float(w[grp == g].sum() / max(int((grp == g).sum()), 1))) for g in groups)

    def smd(wt):
        res = {}
        for j, nm in enumerate(('E', 'MD')):
            mm = []
            for g in groups:
                ww = wt[grp == g]
                mm.append(float(np.sum(ww * Z[grp == g, j]) / np.sum(ww)) if np.sum(ww) > 0 else np.nan)
            mm = np.array(mm)
            res[nm] = float(np.nanmax(mm) - np.nanmin(mm)) if np.isfinite(mm).sum() > 1 else np.nan
        return res
    return w, eff, smd(w), smd(sel.astype(np.float64))



# --- D1 DELIVERED vs INJECTED (2026-10-23, FIG2_STATE_AND_PLAN_20261018.md "2026-10-23 D1 DELIVERED-VERSUS-INJECTED
# RE-SCORE"). The push-pull counts ("PV MD2 down 13/15, MD1 up 11/15", "gain MD2 up 17/18") are the sign of the
# INJECTED optimiser current u_md_* (md_current_modes above reads the same array). McIntyre, Grill, Sherman and Thakor
# 2004 (J Neurophysiol 91, pdf p.1 and p.9) say that is not the quantity: a soma can be silent while stimulation still
# drives the axon, so the mechanism reading comes from the output DELIVERED at the cortical target. These helpers read
# the same F2R4 MECHWIRE captures the ladder link columns use and return, per network, the three quantities side by
# side: (a) injected current, (b) MD1 / MD2 firing, (c) delivered Exc->Exc gain and delivered MD1->PV.
DVI_POPS = ("E", "PV", "SOM", "VIP", "MD1", "MD2")      # curr[:, :, target, source]; canon_verdict.LAD_POPS
DVI_ARMS = ("untreated", "matched_whole", "matched_pop")
DVI_MEAS = ("acc", "md1_hz", "md2_hz", "gain", "md1_to_pv", "md2_to_vip")


def dvi_capture_trials(path, dt=MDR_DT):
    """One MECHWIRE capture npz -> per-trial vectors of the three quantities over the capture's own delay window
    [420, 720). FIRING: MD1 / MD2 population rate in Hz from cnt[:, :, 4|5] / ncell / dt. DELIVERED: the mean
    Exc->Exc gate gcell.mean(1) (the multiplicative gain on PFC Exc->Exc) and the delivered MD1->PV and MD2->VIP
    synaptic currents curr[:, :, 1, 4] and curr[:, :, 3, 5], time-averaged. Also returns per-trial correctness,
    labels and seed0 so a caller can check that the arms of a net replay the same held-out trials."""
    import json as _j
    with np.load(path, allow_pickle=False) as z:
        m = _j.loads(str(z["meta"]))
        nc = [float(x) for x in m["ncell"]]
        if list(m.get("window")) != [420, 720]:
            raise ValueError("%s: window %s is not the delay window [420, 720)" % (path, m.get("window")))
        cnt = z["cnt"].astype(np.float64)
        curr = z["curr"]
        out = dict(label=m.get("label"), net=m.get("net"), fault=m.get("fault"), sev=m.get("sev"),
                   seed0=int(m["seed0"]), n_trials=int(m["n_trials"]),
                   lab=np.asarray(z["lab"]).astype(int), mod=np.asarray(z["instructed_modality"]).astype(int),
                   acc=(np.asarray(z["pred"]) == np.asarray(z["lab"])).astype(np.float64),
                   md1_hz=cnt[:, :, 4].mean(1) / nc[4] / dt, md2_hz=cnt[:, :, 5].mean(1) / nc[5] / dt,
                   gain=np.asarray(z["gcell"], np.float64).mean(1),
                   md1_to_pv=curr[:, :, 1, 4].astype(np.float64).mean(1),
                   md2_to_vip=curr[:, :, 3, 5].astype(np.float64).mean(1))
    return out


def delivered_vs_injected(capture_dir, u_dir, fault, nets=None, arms=DVI_ARMS, nboot=10000, seed=20261023,
                          window=(420, 720), n1=128):
    """Score one fault's networks on the three quantities side by side (D1). `capture_dir` holds the F2R4
    MW_<net>_{healthy, <fault>_untreated, <fault>_matched_<rung>}.npz captures; `u_dir` holds the ceiling receipts
    dbs_CEILV2_F2R4_<fault>_<net>.npz carrying u_md_pop / u_md_whole [820, 256] with MD1 = cells 0:n1.
    Pairing: every arm of a net replays the same held-out trials, so ONE stratified multinomial resample per net
    (strata = instructed_modality, the canon_verdict._lad_link_W logic) is shared by all arms; the reported interval
    is the percentile CI of the arm-minus-untreated difference. Returns one dict per network with
      inj_{pop,whole}_{md1,md2}[_full]  injected current means (delay window; _full = whole trial, the published count)
      d[arm][meas] = (point, lo, hi)    arm minus untreated for acc, MD1/MD2 Hz, gain, MD1->PV, MD2->VIP
      x[arm][meas]                      the raw per-arm means, including the healthy arm
    A direction counts for a network only when the point estimate carries that sign AND the CI excludes 0."""
    import glob as _g
    import os as _o
    cd, ud = str(capture_dir), str(u_dir)
    if nets is None:
        nets = []
        for p in sorted(_g.glob(_o.path.join(cd, "MW_*_%s_untreated.npz" % fault))):
            n = _o.path.basename(p).split("_")[1]
            if all(_o.path.isfile(_o.path.join(cd, "MW_%s_%s.npz" % (n, s)))
                   for s in ["healthy"] + ["%s_%s" % (fault, a) for a in arms if a != "untreated"]):
                nets.append(n)
    rows = []
    for net in nets:
        A = {"healthy": dvi_capture_trials(_o.path.join(cd, "MW_%s_healthy.npz" % net))}
        for a in arms:
            A[a] = dvi_capture_trials(_o.path.join(cd, "MW_%s_%s_%s.npz" % (net, fault, a)))
        ref = A["untreated"]
        for a, v in A.items():
            if v["seed0"] != ref["seed0"] or not np.array_equal(v["lab"], ref["lab"]) or not np.array_equal(v["mod"], ref["mod"]):
                raise ValueError("%s %s: arm %s does not replay the untreated arm's trials" % (net, fault, a))
        rng = np.random.default_rng(list(np.frombuffer((str(seed) + net + fault).encode(), np.uint8).astype(np.int64)))
        idx = {int(c): np.flatnonzero(ref["mod"] == c) for c in np.unique(ref["mod"])}
        W = {c: rng.multinomial(len(i), np.full(len(i), 1.0 / len(i)), size=nboot).astype(np.float64) for c, i in idx.items()}
        n = len(ref["lab"])

        def boot(v):
            return sum(W[c] @ v[i] for c, i in idx.items()) / n
        r = {"net": net, "fault": fault, "n_trials": n, "x": {}, "d": {}}
        B = {k: {m: boot(A[k][m]) for m in DVI_MEAS} for k in A}
        for k in A:
            r["x"][k] = {m: float(A[k][m].mean()) for m in DVI_MEAS}
        for a in arms:
            if a == "untreated":
                continue
            r["d"][a] = {}
            for m in DVI_MEAS:
                b = B[a][m] - B["untreated"][m]
                r["d"][a][m] = (float(A[a][m].mean() - A["untreated"][m].mean()),
                                float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5)))
        up = _o.path.join(ud, "dbs_CEILV2_F2R4_%s_%s.npz" % (fault, net))
        r["u_file"] = up if _o.path.isfile(up) else None
        if r["u_file"]:
            with np.load(up, allow_pickle=False) as zu:
                for rung, key in (("pop", "u_md_pop"), ("whole", "u_md_whole")):
                    if key not in zu.files:
                        continue
                    u = np.asarray(zu[key], np.float64)
                    r["inj_%s_md1" % rung] = float(u[window[0]:window[1], :n1].mean())
                    r["inj_%s_md2" % rung] = float(u[window[0]:window[1], n1:].mean())
                    r["inj_%s_md1_full" % rung] = float(u[:, :n1].mean())
                    r["inj_%s_md2_full" % rung] = float(u[:, n1:].mean())
                    r["inj_%s_modes" % rung] = md_current_modes(u, n1=n1)
        rows.append(r)
    return rows


def dvi_counts(rows, arm="matched_pop", rule=(("gain", -1), ("md1_to_pv", +1))):
    """Count, over the networks in `rows`, how many satisfy each signed direction of `rule` on `arm` with the whole CI
    on the REQUIRED side of 0, and how many satisfy ALL of them (the pre-registered conjunction). Returns
    (per-measure counts, conjunction count, n, per-net booleans).
    [2026-10-23 fix, coordinator] the test was `sign(point) == s and (lo > 0 or hi < 0)`, i.e. the point estimate on the
    required side and the interval merely excluding 0. For a percentile bootstrap, which contains its own point estimate,
    the two agree; for a BCa or bias-corrected interval they do not, and an interval lying entirely on the WRONG side of 0
    with a point estimate on the right side would have counted. This function decides whether the headline PV sentence is
    reworded, so it now requires the interval itself: hi < 0 for a negative target sign, lo > 0 for a positive one."""
    per, conj, flags = {m: 0 for m, _ in rule}, 0, {}
    for r in rows:
        ok = {}
        for m, s in rule:
            p, lo, hi = r["d"][arm][m]
            ok[m] = bool(hi < 0) if s < 0 else bool(lo > 0)
            per[m] += int(ok[m])
        flags[r["net"]] = ok
        conj += int(all(ok.values()))
    return per, conj, len(rows), flags


if __name__ == "__main__" and "--conn-selftest" in __import__("sys").argv:
    region_connectivity_selftest(verbose=True)


if __name__ == "__main__" and "--dbs-readmap" in __import__("sys").argv:
    dbs_read_map_selftest(verbose=True)


# ======================================================================================================================
# Device-legal coupling reads v2 (2026-10-28, Fig 3 fault dial map; rule: paper_workspace/FIG3_PACKET_20261017/FIG3_FAULTDIAL_20261028.md
# section "Device-legal rebuild (v2)", written before any v2 number). One window of ONE chain, two pooled contacts (PFC field, MD field),
# no task-epoch knowledge. Debiased where the estimator is biased: MSC and PLV minus a circular-shift surrogate mean, debiased wPLI^2,
# envelope correlation with an edge trim of 2 cycles of the band's lower edge. Run: python interaction_measures.py --v2-extract OUT BENCH NET TAG[,TAG]
V2_FS = 500.0
V2_BANDS = (("theta", 4.0, 8.0), ("alpha", 8.0, 13.0), ("beta", 13.0, 30.0), ("gamma", 30.0, 80.0))
V2_NPERSEG, V2_NOVERLAP, V2_NSURR, V2_TRIM_CYCLES = 256, 192, 4, 2.0
V2_WIN, V2_OFFMAX, V2_SEED = 1000, 640, 20261028
V2_BF_A, V2_BF_B = 60, 760     # v3 boundary-free window: samples 60..760 of ONE trial
V2_TAGS = ("GSEV", "PVSEV", "PYR", "MIX", "FXGP", "FXPC", "TRI")
V2_RATE_NAMES = ("E", "PV", "SOM", "VIP", "MD1", "MD2")
V2_COUPLING = tuple("%s_%s" % (m, b[0]) for m in ("msc", "plv", "wpli", "aec") for b in V2_BANDS)
V2_LEGACY = tuple("legacy_%s_%s" % (m, b[0]) for m in ("coh", "plv", "envcorr") for b in V2_BANDS)
V2_RAW = tuple("%s_raw_%s" % (m, b[0]) for m in ("msc", "plv") for b in V2_BANDS)
V2_POWER = tuple("logpow_%s_%s" % (c, b) for c in ("pfc", "md") for b in [x[0] for x in V2_BANDS] + ["tot"])
V2_FEATNAMES = V2_COUPLING + V2_RAW + V2_LEGACY + V2_POWER


def v2_states(tag):
    """Scored stretch names of one capture (the old statemap cache's `states`; TRI = every non-separator stretch, decided from the timeline)."""
    if tag in ("GSEV", "PVSEV", "PYR"):
        pre = {"GSEV": "gain_s", "PVSEV": "pv_s", "PYR": "pyr_s"}[tag]
        return ["H1"] + ["%s%03d" % (pre, s) for s in (20, 35, 50, 65, 80)] + ["H2"]
    if tag == "MIX":
        return ["H1"] + ["mix_g%03d" % s for s in (100, 75, 50, 25, 0)] + ["H2"]
    if tag == "FXGP":
        return ["H1"] + ["GP_s%04d" % s for s in (1000, 875, 750, 625, 500, 375, 250, 125, 0)] + ["H2"]
    if tag == "FXPC":
        return ["H1"] + ["PC_s%04d" % s for s in (1000, 750, 500, 250, 0)] + ["H2"]
    return None


def _v2_segments(x, nperseg=V2_NPERSEG, noverlap=V2_NOVERLAP):
    """x [n, T] -> Hann-windowed, mean-removed segments [n, S, nperseg] (scipy.signal.coherence conventions)."""
    from scipy.signal import get_window
    step = nperseg - noverlap
    S = (x.shape[1] - nperseg) // step + 1
    idx = np.arange(nperseg)[None, :] + step * np.arange(S)[:, None]
    seg = x[:, idx]
    seg = seg - seg.mean(-1, keepdims=True)
    return seg * get_window("hann", nperseg)[None, None, :]


def _v2_roll(x, shift):
    """circular shift of each row of x [n, T] by its own integer shift [n]."""
    T = x.shape[1]
    return np.take_along_axis(x, (np.arange(T)[None, :] + shift[:, None]) % T, axis=1)


def _v2_band_filter(x, lo, hi, fs=V2_FS):
    from scipy.signal import butter, sosfiltfilt
    sos = butter(3, [lo / (fs / 2.0), hi / (fs / 2.0)], btype="band", output="sos")
    return sosfiltfilt(sos, x, axis=1)


# [2026-10-30] Single-measure kernels of device_coupling_v2, split out with every operation and the random stream unchanged (proved bit-identical on workpc, receipt measure_split_20261030.json). Registered in CANONICAL_KERNELS.
CANONICAL_BANDS = {b[0]: (b[1], b[2]) for b in V2_BANDS}


def msc_from_spectra(F1, F2, P1=None, P2=None):
    """Band-free magnitude-squared coherence from Welch segment spectra [n, seg, f]: |mean cross|^2 / (mean auto1 x mean auto2). Same as scipy.signal.coherence on those segments."""
    P1 = (np.abs(F1) ** 2).mean(1) if P1 is None else P1; P2 = (np.abs(F2) ** 2).mean(1) if P2 is None else P2
    return np.abs((F1 * np.conj(F2)).mean(1)) ** 2 / (P1 * P2 + 1e-30)


def dwpli2_from_spectra(F1, F2):
    """Debiased squared weighted phase-lag index (Vinck et al. 2011, eq. 31) over Welch segments [n, seg, f]. Overlapping segments leave a positive floor; pair it with a shift null."""
    im = np.imag(F1 * np.conj(F2))
    s1, sa, sq = im.sum(1), np.abs(im).sum(1), (im ** 2).sum(1)
    return (s1 ** 2 - sq) / (sa ** 2 - sq + 1e-30)


def plv_from_analytic(h1, h2):
    """Raw phase-locking value |mean exp(i (phase 1 - phase 2))| (Lachaux et al. 1999) from analytic signals [n, t]."""
    return plv_from_phasors(h1 / (np.abs(h1) + 1e-30), h2 / (np.abs(h2) + 1e-30))


def plv_from_phasors(z1, z2):
    """Raw phase-locking value from unit phasors [n, t]."""
    return np.abs((z1 * np.conj(z2)).mean(1))


def envelope_corr_raw(e1, e2):
    """Pearson correlation of raw amplitude envelopes [n, t]. Not the log-power form of Hipp et al. 2012."""
    c1, c2 = e1 - e1.mean(1, keepdims=True), e2 - e2.mean(1, keepdims=True)
    return (c1 * c2).sum(1) / np.sqrt((c1 ** 2).sum(1) * (c2 ** 2).sum(1) + 1e-30)


def envelope_corr_orth(h1, h2):
    """Symmetrised pairwise-orthogonalised raw-amplitude envelope correlation from analytic signals [n, t]: the zero-lag component of each signal is projected out of the other."""
    def pc(u, v):
        u = u - u.mean(1, keepdims=True); v = v - v.mean(1, keepdims=True)
        return (u * v).sum(1) / (np.sqrt((u * u).sum(1) * (v * v).sum(1)) + 1e-30)
    e1, e2 = np.abs(h1), np.abs(h2); o2 = np.abs(np.imag(h2 * np.conj(h1) / (e1 + 1e-30))); o1 = np.abs(np.imag(h1 * np.conj(h2) / (e2 + 1e-30)))
    return 0.5 * (pc(e1, o2) + pc(e2, o1))


def device_coupling_v2(pf, md, rng, fs=V2_FS, n_surr=V2_NSURR, with_legacy=True, nperseg=None, noverlap=None, with_orth=False):
    """pf, md [n, T] (n windows of ONE chain each, T samples at 500 Hz) -> dict name -> [n]. Names: V2_FEATNAMES.
    msc_<b>  band-mean magnitude-squared coherence minus the mean of n_surr circular-shift surrogates (MD shifted by T/4..3T/4 samples; 250..750 at T = 1000).
    plv_<b>  phase-locking value of the band-passed (zero-phase Butterworth 3), Hilbert phase difference after trimming 2 cycles of the band's
             lower edge, minus the mean PLV after circularly shifting the PFC phase by a lag in [L/4, 3L/4].
    wpli_<b> debiased weighted phase-lag index squared (Vinck 2011) over the Welch segments minus the same statistic on the shifted-MD surrogates,
             mean over the band's bins (imaginary part of the cross-spectrum only, so zero-lag common drive cancels).
    aec_<b>  Pearson correlation of the Hilbert envelopes (same filter and trim). *_raw_*: the uncorrected msc / plv. legacy_*: old pb_feats
             definitions (coherence sqrt of band mean at nperseg 256 / noverlap 128, filtfilt, 25-sample trim) on the same window.
    logpow_<contact>_<band|tot>: log10 of the band sum of the Welch PSD (tot = 4-80 Hz); validation covariates, never coupling features.
    Optional (2026-10-30, rows figure on short post-pulse windows; defaults reproduce the Fig 3 bank bit for bit): nperseg / noverlap override
    V2_NPERSEG / V2_NOVERLAP (a 250-sample window needs 125 / 94); with_orth adds aec_orth_<b>, the symmetrised pairwise-orthogonalised envelope
    correlation (zero-lag component of each analytic signal projected out of the other before the envelopes are correlated; same filter and trim as
    aec_<b>). A band whose trimmed analytic segment is shorter than 8 samples returns NaN for plv/aec/aec_orth instead of failing."""
    from scipy.signal import hilbert, butter, filtfilt, coherence
    pf = np.asarray(pf, np.float64)
    md = np.asarray(md, np.float64)
    n, T = pf.shape
    nps = V2_NPERSEG if nperseg is None else int(nperseg)
    nov = V2_NOVERLAP if noverlap is None else int(noverlap)
    f = np.fft.rfftfreq(nps, 1.0 / fs)
    Bm = {b[0]: (f >= b[1]) & (f < b[2]) for b in V2_BANDS}
    Fp = np.fft.rfft(_v2_segments(pf, nps, nov), axis=-1)
    Fm = np.fft.rfft(_v2_segments(md, nps, nov), axis=-1)
    Ppp, Pmm = (np.abs(Fp) ** 2).mean(1), (np.abs(Fm) ** 2).mean(1)
    msc = msc_from_spectra(Fp, Fm, Ppp, Pmm)
    surr, surw = np.zeros((n, len(f))), np.zeros((n, len(f)))
    for _ in range(n_surr):
        Fs = np.fft.rfft(_v2_segments(_v2_roll(md, rng.integers(T // 4, 3 * T // 4 + 1, n)), nps, nov), axis=-1)    # [T/4, 3T/4] = 250..750 at T = 1000 (v2); a fixed 250..750 wraps to near-zero shifts when T < 750
        surr += msc_from_spectra(Fp, Fs, Ppp)
        surw += dwpli2_from_spectra(Fp, Fs)
    surr /= n_surr
    surw /= n_surr
    dw = dwpli2_from_spectra(Fp, Fm) - surw    # 75 percent overlapping segments are not independent, so the plain debiased wPLI^2 keeps a positive floor (.12 on white noise); the shift null removes it
    scale = 2.0 / (fs * (np.hanning(nps + 1)[:-1] ** 2).sum())      # periodic Hann ~ scipy density scaling; a constant offset in log power only
    out = {}
    for nm, m in Bm.items():
        out["msc_raw_" + nm] = msc[:, m].mean(1)
        out["msc_" + nm] = msc[:, m].mean(1) - surr[:, m].mean(1)
        out["wpli_" + nm] = dw[:, m].mean(1)
        out["logpow_pfc_" + nm] = np.log10(scale * Ppp[:, m].sum(1) + 1e-30)
        out["logpow_md_" + nm] = np.log10(scale * Pmm[:, m].sum(1) + 1e-30)
    tot = (f >= 4.0) & (f < 80.0)
    out["logpow_pfc_tot"] = np.log10(scale * Ppp[:, tot].sum(1) + 1e-30)
    out["logpow_md_tot"] = np.log10(scale * Pmm[:, tot].sum(1) + 1e-30)
    for nm, lo, hi in V2_BANDS:
        tr = int(round(V2_TRIM_CYCLES * fs / lo))
        hp = hilbert(_v2_band_filter(pf, lo, hi, fs), axis=1)[:, tr:T - tr]
        hm = hilbert(_v2_band_filter(md, lo, hi, fs), axis=1)[:, tr:T - tr]
        L = hp.shape[1]
        if L < 8:      # band lower edge too slow for this window after the 2-cycle trim: undefined, not zero
            for _k in ("plv_raw_", "plv_", "aec_") + (("aec_orth_",) if with_orth else ()):
                out[_k + nm] = np.full(n, np.nan)
            continue
        zp, zm = hp / (np.abs(hp) + 1e-30), hm / (np.abs(hm) + 1e-30)
        raw = plv_from_phasors(zm, zp)
        nul = np.zeros(n)
        for _ in range(n_surr):
            nul += plv_from_phasors(zm, _v2_roll(zp, rng.integers(L // 4, 3 * L // 4 + 1, n)))
        out["plv_raw_" + nm] = raw
        out["plv_" + nm] = raw - nul / n_surr
        out["aec_" + nm] = envelope_corr_raw(np.abs(hp), np.abs(hm))
        if with_orth:
            out["aec_orth_" + nm] = envelope_corr_orth(hp, hm)
    if with_legacy:
        fl, Cxy = coherence(md, pf, fs=fs, nperseg=256, axis=-1)
        for nm, lo, hi in V2_BANDS:
            out["legacy_coh_" + nm] = np.sqrt(Cxy[:, (fl >= lo) & (fl < hi)].mean(1))
            b_, a_ = butter(3, [lo / (fs / 2), hi / (fs / 2)], btype="band")
            hm = hilbert(filtfilt(b_, a_, md, axis=1), axis=1)
            hp = hilbert(filtfilt(b_, a_, pf, axis=1), axis=1)
            em, ep = np.abs(hm)[:, 25:-25], np.abs(hp)[:, 25:-25]
            emc, epc = em - em.mean(1, keepdims=True), ep - ep.mean(1, keepdims=True)
            out["legacy_envcorr_" + nm] = (emc * epc).sum(1) / np.sqrt((emc ** 2).sum(1) * (epc ** 2).sum(1) + 1e-30)
            out["legacy_plv_" + nm] = np.abs(np.exp(1j * (np.angle(hm) - np.angle(hp)))[:, 25:-25].mean(1))
    return out


def v2_repair_pfc_start(fp, n_bad=10):
    """fp [K, T, C] PFC Mazzoni field saved trial by trial with a COLD filter: the first n_bad samples of every trial ramp from 0 (filter
    start-up, not signal). Replace them by a linear ramp from the previous trial's last sample to the trial's sample n_bad. Trial 0 untouched."""
    fp = np.array(fp, np.float32, copy=True)
    a, b = fp[:-1, -1, :].copy(), fp[1:, n_bad, :].copy()
    w = ((np.arange(n_bad) + 1.0) / (n_bad + 1.0))[None, :, None].astype(np.float32)
    fp[1:, :n_bad, :] = a[:, None, :] + (b - a)[:, None, :] * w
    return fp


def v2_windows(fp, fm, rates, tl, states, net_i, tag_i, seed=V2_SEED, win=V2_WIN, offmax=V2_OFFMAX, mode="straddle", a=V2_BF_A, b=V2_BF_B, md_roll=0):
    """fp, fm [K, 820, C]; rates [K, C, 6]; tl = timeline list.
    mode "straddle" (v2, 2026-10-28; SUPERSEDED, kept to reproduce v2): clean contiguous runs = (trial k with k mod 3 = 2, trial k+1): both in the
    same stretch of `states` (None = any stretch not starting with SEP), both scored, pos(k) >= 3. One window of `win` samples per (chain, run) at an
    integer offset uniform in [0, offmax] (one default_rng per chain). Every such window contains a trial boundary 180-820 samples in, and the MD
    contact is a deterministic task-locked transient there (audit 2026-10-28).
    mode "bf" (v3, boundary-free): one window per (chain, trial k) for k mod 3 in (0, 2), trial in `states`, scored, pos >= 3: samples a..b (60..760)
    of that single trial, so neither trial edge is in the window. The window position uses the trial clock (epoch knowledge: a validation design,
    not a device rule).
    md_roll: MD taken from chain (c + md_roll) mod C at the identical samples (md_roll = 1 is the cross-chain / wrong-patient null).
    -> dict(PF, MD [nwin, win], rates [nwin, 6], chain, run, k, off, stretch)."""
    K, T, C = fp.shape
    ks = []
    for k in range(2, K - 1):
        t0, t1 = tl[k], tl[k + 1]
        if mode == "bf":
            ok = k % 3 in (0, 2) and t0["scored"] and t0["pos"] >= 3
        else:
            ok = k % 3 == 2 and t0["stretch"] == t1["stretch"] and t0["scored"] and t1["scored"] and t0["pos"] >= 3
        ok = ok and ((t0["stretch"] in states) if states is not None else not t0["stretch"].startswith("SEP"))
        if ok:
            ks.append(k)
    ks = np.array(ks)
    nr = len(ks)
    if mode == "bf":
        win = b - a
        R_pf, R_md = fp[ks], fm[ks]
        off = np.full((nr, C), a)
    else:
        R_pf = np.concatenate([fp[ks], fp[ks + 1]], axis=1)                       # [nr, 2T, C]
        R_md = np.concatenate([fm[ks], fm[ks + 1]], axis=1)
        off = np.stack([np.random.default_rng([seed, net_i, tag_i, c]).integers(0, offmax + 1, nr) for c in range(C)], 1)   # [nr, C]
    ri, ci = np.meshgrid(np.arange(nr), np.arange(C), indexing="ij")
    ri, ci, oo = ri.ravel(), ci.ravel(), off.ravel()
    cols = oo[:, None] + np.arange(win)[None, :]
    PF = R_pf[ri[:, None], cols, ci[:, None]].astype(np.float64)
    MD = R_md[ri[:, None], cols, ((ci + md_roll) % C)[:, None]].astype(np.float64)
    if mode == "bf":
        rt = rates[ks[ri], ci].astype(np.float64)
    else:
        w1 = ((T - oo) / float(win))[:, None]
        rt = w1 * rates[ks[ri], ci].astype(np.float64) + (1.0 - w1) * rates[ks[ri] + 1, ci].astype(np.float64)
    return dict(PF=PF, MD=MD, rates=rt, chain=ci.astype(np.int16), run=ri.astype(np.int16), k=ks[ri].astype(np.int16), off=oo.astype(np.int16),
                stretch=np.array([tl[k]["stretch"] for k in ks])[ri])


def v2_extract(bench_dir, out_dir, net, tag, n_chain=32, verbose=True, mode="straddle"):
    """BENCH_<net>_sched_<tag>.npz -> V2_<net>_<tag>.npz (mode "straddle", v2, superseded) or V3_<net>_<tag>.npz (mode "bf", v3: one boundary-free trial
    window per chain and trial, plus Xnull = the same features with MD taken from the neighbouring chain at the identical samples). n0 arm = columns
    0..n_chain-1. Per-window features only. CPU only."""
    import json, os, time
    t0 = time.time()
    z = np.load(os.path.join(bench_dir, "BENCH_%s_sched_%s.npz" % (net, tag)), allow_pickle=True)
    tl = json.loads(str(z["timeline"]))
    meta = json.loads(str(z["meta"]))
    assert meta["groups"][0]["name"] == "n0" and int(meta["cfg"]["B0"]) == n_chain, meta["groups"][0]
    fp = v2_repair_pfc_start(np.asarray(z["fpfc"][:, :, :n_chain], np.float32))
    fm = np.asarray(z["fmd"][:, :, :n_chain], np.float32)
    rates = np.asarray(z["rates"][:, :n_chain, :], np.float32)
    del z
    ni = int("".join(ch for ch in net if ch.isdigit()))
    W = v2_windows(fp, fm, rates, tl, v2_states(tag), ni, V2_TAGS.index(tag), mode=mode)
    Wn = v2_windows(fp, fm, rates, tl, v2_states(tag), ni, V2_TAGS.index(tag), mode=mode, md_roll=1) if mode == "bf" else None
    del fp, fm
    rng = np.random.default_rng([V2_SEED, ni, V2_TAGS.index(tag), 777])
    F = device_coupling_v2(W["PF"], W["MD"], rng)
    X = np.stack([F[nm] for nm in V2_FEATNAMES], 1).astype(np.float32)
    assert np.isfinite(X).all(), "non-finite v2 features %s %s" % (net, tag)
    extra = {}
    if Wn is not None:
        Fn = device_coupling_v2(Wn["PF"], Wn["MD"], np.random.default_rng([V2_SEED, ni, V2_TAGS.index(tag), 778]))
        Xn = np.stack([Fn[nm] for nm in V2_FEATNAMES], 1).astype(np.float32)
        assert np.isfinite(Xn).all(), "non-finite v3 null features %s %s" % (net, tag)
        extra["Xnull"] = Xn
    os.makedirs(out_dir, exist_ok=True)
    p = os.path.join(out_dir, "%s_%s_%s.npz" % ("V3" if mode == "bf" else "V2", net, tag))
    np.savez_compressed(p + ".tmp.npz", featnames=np.array(V2_FEATNAMES), X=X, ratenames=np.array(V2_RATE_NAMES), rates=W["rates"].astype(np.float32),
                        chain=W["chain"], run=W["run"], k=W["k"], off=W["off"], stretch=W["stretch"], net=net, tag=tag, ver=(3 if mode == "bf" else 1),
                        win=W["PF"].shape[1], pos=np.array([tl[int(k)]["pos"] for k in W["k"]], np.int16), **extra)
    os.replace(p + ".tmp.npz", p)
    if verbose:
        print("%s %s %s windows %d runs %d feats %d %.1fs" % (mode, net, tag, len(X), len(np.unique(W["run"])), X.shape[1], time.time() - t0), flush=True)
    return p


def v2_selftest():
    """independent noise: debiased MSC / PLV / wPLI near 0 while the raw ones sit at their bias floor; a shared 20 Hz component is detected."""
    rng = np.random.default_rng(0)
    n, T = 200, V2_WIN
    pf, md = rng.standard_normal((n, T)), rng.standard_normal((n, T))
    a = device_coupling_v2(pf, md, rng)
    sh = _v2_band_filter(rng.standard_normal((n, T)), 17.0, 23.0)       # shared narrow-band NOISE (a stationary sinusoid stays coherent under a circular shift, so it is not a valid test)
    sh = sh / sh.std(1, keepdims=True)
    b = device_coupling_v2(pf + 1.5 * sh, md + 1.5 * sh, rng)
    for k in ("msc_theta", "msc_raw_theta", "plv_theta", "plv_raw_theta", "wpli_theta", "aec_theta", "msc_beta", "plv_beta"):
        print("%-14s indep %7.4f  shared20Hz %7.4f" % (k, a[k].mean(), b[k].mean()))
    assert abs(a["msc_theta"].mean()) < 0.02 and a["msc_raw_theta"].mean() > 0.05 and abs(a["plv_theta"].mean()) < 0.03
    assert b["msc_beta"].mean() > 0.05 and b["plv_beta"].mean() > 0.05 and abs(a["wpli_theta"].mean()) < 0.03
    print("v2 selftest ok")


if __name__ == "__main__" and "--v2-selftest" in __import__("sys").argv:
    v2_selftest()


if __name__ == "__main__" and "--v2-extract" in __import__("sys").argv:
    _a = __import__("sys").argv
    _i = _a.index("--v2-extract")
    _mode = "bf" if "--v3-bf" in _a else "straddle"      # --v3-bf: boundary-free trial windows + cross-chain null (V3_<net>_<tag>.npz)
    for _tag in _a[_i + 4].split(","):
        v2_extract(_a[_i + 2], _a[_i + 1], _a[_i + 3], _tag, mode=_mode)


# =====================================================================================================================
# VAL1 (2026-10-28): Schmitt-like Fig 1 validation addition, scored from HPC/VAL1_20261028.sh captures
# (study_r300_20261027/source_val1, VAL_<name>_healthy.npz). Definitions FROZEN before any capture value was read; the
# freeze is recorded in paper_workspace/SPRINT_20261028/CURRENT_STATUS.md ("VAL1 freeze"). Nothing here is tuned to an effect.
# Labelled "local E-cell coupling (model analogue)": mean pairwise correlation of fixed-E-subset spike counts in 50 ms bins
# after subtracting each context's mean time course (the project's "Mouse comparisons" routine, interaction_measures
# pfc_connectivity_and_rate_by_epoch + _conn_resid/_conn_r). It is NOT conditional Granger causality.
VAL1_RULE = {
    "windows_substeps_2ms": {"cue": (20, 270), "delay": (470, 720)},     # 500 ms each; the modulation covers the whole delay [420, 720)
    "rest": "rest assay (fresh state, zero task input): frames 50-150, four 500 ms windows per chain; first 50 frames are settling",
    "bin_substeps": 25,                                                    # 50 ms
    "scored_trials": "k >= 2 (two warm-up trials dropped), all 32 chains",
    "context": "cue input signature (unique rounded cue-period input mean) x fixed target label",
    "coupling": "per bin: Pearson r across trials of context-mean-removed counts for every pair of the 200 fixed E cells (silent cells NaN, "
                "excluded), mean over pairs, mean over the 10 bins",
    "control": "within-context trial shuffle drawn independently per cell (keeps each cell's rate profile and context mean, breaks "
               "trial-specific inter-cell dependence), 20 shuffles",
    "uncertainty": "bootstrap over chains (1000), arms resampled with the same chains; networks reported separately",
    "equivalence_bound_pct": 10.0,                                         # E-rate change called 'small' only if the 90% CI lies in +-10% of untreated
    "prediction": {"md_supp": "E rate down, PV rate down, coupling down", "md_enh": "PV rate up, coupling up, E rate change small (within bound)"},
    "rate_matched_sensitivity": "per cell and bin, the higher-count arm is binomially thinned to the lower arm's mean count (10 draws); not a claim of rate independence",
    "scope_labels": "local E-cell coupling (model analogue) is spike-count coupling AMONG PFC E cells; it is not MD-PFC field coupling (coherence, PLV, wPLI), which is a different quantity reported elsewhere (Fig 3). Population and cell-class firing rates (Hz) are PRIVILEGED, EXPLANATORY measurements, not device reads; the two-contact device reads only pooled MD and PFC fields.",
    "rest_stationary": "rest rate of the first vs last two windows within 20% (else the normalised change is flagged)",
}


def val1_load(path):
    z = np.load(path, allow_pickle=True)
    return {k: z[k] for k in z.files}


def _val1_win_rate(pop, w0, w1, ncell, ip):
    """pop [K, TSUB, B, 6] spike sums per substep -> Hz per trial and chain [K, B] for window substeps [w0, w1)."""
    return pop[:, w0:w1, :, ip].sum(1, dtype=np.float64) / (ncell * (w1 - w0) * 0.002)


def _val1_context(D, arm):
    """integer context id [K, B] = cue input signature x target label (identical across arms; checked by hard check V6)."""
    cue = np.round(D[arm + "|cue"].astype(np.float64), 3)
    K, B, n_in = cue.shape
    _, cid = np.unique(cue.reshape(K * B, n_in), axis=0, return_inverse=True)
    lab = D[arm + "|lab"].astype(int).reshape(K * B)
    # 2026-10-29 fix: was cid * 2 + lab with 4 target classes, which merged distinct (cue, label) pairs; now injective
    _, ctx = np.unique(np.stack([cid.reshape(-1), lab], 1), axis=0, return_inverse=True)
    return ctx.reshape(K, B)


def _val1_bins(E, w0, binlen=25):
    """E [K, TSUB, B, nE] 2 ms spikes -> counts [K, B, nE, nbin] in consecutive bins starting at w0 (window length a multiple of binlen)."""
    seg = E[:, w0:w0 + 250].astype(np.float32)
    return seg.reshape(seg.shape[0], 250 // binlen, binlen, seg.shape[2], seg.shape[3]).sum(2).transpose(0, 2, 3, 1)


def val1_coupling(X, ctx, shuffle_rng=None):
    """X [N, nE, nb] counts, ctx [N]. Mean over bins of the mean pairwise correlation across trials after removing each context's
    mean (per cell and bin). shuffle_rng: independent within-context trial permutation per cell (control)."""
    X = np.asarray(X, np.float32)
    if shuffle_rng is not None:
        Xs = X.copy()
        for c in np.unique(ctx):
            ix = np.flatnonzero(ctx == c)
            for j in range(X.shape[1]):
                Xs[ix, j] = X[shuffle_rng.permutation(ix), j]
        X = Xs
    R = X.copy()
    for c in np.unique(ctx):
        m = ctx == c
        R[m] -= R[m].mean(0)
    sd = R.std(0)
    Z = R / np.where(sd > 0, sd, np.nan)
    Z = np.nan_to_num(Z, nan=0.0)
    ok = (sd > 0)
    N = X.shape[0]
    iu = np.triu_indices(X.shape[1], 1)
    out = []
    for b in range(X.shape[2]):
        C = (Z[:, :, b].T @ Z[:, :, b]) / N
        v = ok[:, b]
        pair_ok = (v[:, None] & v[None, :])[iu]
        out.append(float(C[iu][pair_ok].mean()))
    return float(np.mean(out))


def val1_coupling_fast(X, ctx):
    """[2026-11-03 contrastval] Same value as val1_coupling (no shuffle control), in algebraic form for bootstrap loops: sum_{i!=j} C_ij = mean_n[(sum_i z_ni)^2 - sum_i z_ni^2], so
    no pair matrix is formed. X [N, nE, nb] counts, ctx [N]. Equality with val1_coupling is asserted in `readers.py contrastval selftest` (random counts, absolute difference < 1e-7; the two differ only by float32 accumulation order)."""
    X = np.asarray(X, np.float32)
    R = X.copy()
    for c in np.unique(ctx):
        m = ctx == c
        R[m] -= R[m].mean(0)
    sd = R.std(0)
    ok = sd > 0
    Z = np.where(ok, R / np.where(ok, sd, 1), 0.0)
    N = X.shape[0]
    s1 = Z.sum(1)
    off = ((s1 ** 2).sum(0) - (Z ** 2).sum((0, 1))) / N
    nv = ok.sum(0).astype(float)
    return float(np.mean(off / (nv * (nv - 1))))


def _val1_thin(Xa, Xb, rng):
    """Binomially thin, per cell and bin, whichever of Xa, Xb has the larger mean to the other's mean."""
    ma, mb = Xa.mean(0), Xb.mean(0)
    pa = np.where(ma > mb, mb / np.maximum(ma, 1e-12), 1.0)
    pb = np.where(mb > ma, ma / np.maximum(mb, 1e-12), 1.0)
    return rng.binomial(Xa.astype(np.int64), pa).astype(np.float32), rng.binomial(Xb.astype(np.int64), pb).astype(np.float32)


def val1_score(path, rest_path=None, n_boot=1000, n_shuf=20, seed=0, verbose=True):
    """One network: rates (Hz, normalised change from rest), local E-cell coupling by arm and epoch, rate-matched sensitivity,
    dissociation verdicts. Arms: nodevice (untreated), md_supp, md_enh."""
    import json
    D = val1_load(path)
    rng = np.random.default_rng(seed)
    arms = [a for a in ("nodevice", "md_supp", "md_enh") if a + "|pop" in D]
    arms += [a for a in (str(x_) for x_ in D["arms"]) if a + "|pop" in D and a not in arms]       # [VAL2] dose arms, in file order
    names = [str(x) for x in D["pop_names"]]
    ncell = D["n_cells_pop"].astype(float)
    # MD = MD1 + MD2 pooled; E, PV separately (SOM and VIP not pooled into FS).
    groups = {"E": [names.index("E")], "PV": [names.index("PV")], "MD": [names.index("MD1"), names.index("MD2")]}

    def rate(pop, w0, w1, g):
        ip = groups[g]
        return sum(_val1_win_rate(pop, w0, w1, ncell[i], i) * ncell[i] for i in ip) / sum(ncell[i] for i in ip)

    K, TS, B, _ = D["nodevice|pop"].shape
    sc = np.arange(K) >= 2
    out = {"path": path, "K": int(K), "B": int(B), "arms": arms, "n_scored": int(sc.sum() * B), "rule": VAL1_RULE, "amps": {a: float(x) for a, x in zip(D["arms"], D["amps"])}}

    def cboot(x):          # x [B] chain values -> mean, 95% CI over chains
        bs = np.array([x[rng.integers(0, len(x), len(x))].mean() for _ in range(n_boot)])
        return [float(x.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]

    # ---- rest assay: four 500 ms windows from frame 50 (rest_pop [frames, B, 6], frame = 20 ms)
    rp = D["rest_pop"].astype(np.float64)
    rest_w = [rp[50 + 25 * i:75 + 25 * i] for i in range(4)] if rp.shape[0] >= 150 else []
    rest = {}
    for g, ip in groups.items():
        if rest_w:
            wr = np.stack([sum(w[:, :, i].sum(0) for i in ip) / (sum(ncell[i] for i in ip) * 0.5) for w in rest_w])   # [4, B] Hz
            rest[g] = {"hz": cboot(wr.mean(0)), "first2_over_last2": float(wr[:2].mean() / max(wr[2:].mean(), 1e-12)), "per_chain": wr.mean(0).tolist()}
            rest[g]["stationary"] = bool(abs(rest[g]["first2_over_last2"] - 1.0) <= 0.20)
    out["rest"] = rest
    # ---- rates per arm and epoch, normalised change from rest and arm contrasts
    rates = {}
    for arm in arms:
        rates[arm] = {}
        pop = D[arm + "|pop"]
        for ep, (w0, w1) in VAL1_RULE["windows_substeps_2ms"].items():
            rates[arm][ep] = {}
            for g in groups:
                rc = rate(pop, w0, w1, g)[sc].mean(0)            # per chain
                d = {"hz": cboot(rc), "per_chain": rc.tolist()}
                if g in rest:
                    rr = np.array(rest[g]["per_chain"])
                    bs = []
                    for _ in range(n_boot):
                        a_ = rc[rng.integers(0, B, B)].mean()
                        r_ = rr[rng.integers(0, B, B)].mean()
                        bs.append(100.0 * (a_ - r_) / r_)
                    d["norm_change_vs_rest_pct"] = [float(100.0 * (rc.mean() - rr.mean()) / rr.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
                rates[arm][ep][g] = d
    out["rates"] = rates
    contrast = {}
    for arm in arms:
        if arm == "nodevice":
            continue
        contrast[arm] = {}
        for ep in ("cue", "delay"):
            contrast[arm][ep] = {}
            for g in groups:
                w0, w1 = VAL1_RULE["windows_substeps_2ms"][ep]
                a_c = rate(D[arm + "|pop"], w0, w1, g)[sc].mean(0)
                u_c = rate(D["nodevice|pop"], w0, w1, g)[sc].mean(0)
                bs = []
                for _ in range(n_boot):
                    ix = rng.integers(0, B, B)
                    bs.append(100.0 * (a_c[ix].mean() - u_c[ix].mean()) / u_c[ix].mean())
                est = 100.0 * (a_c.mean() - u_c.mean()) / u_c.mean()
                contrast[arm][ep][g] = {"untreated_hz": float(u_c.mean()), "delta_hz": float(a_c.mean() - u_c.mean()), "delta_pct": [float(est), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                                        "ci90_pct": [float(np.percentile(bs, 5)), float(np.percentile(bs, 95))]}
    out["rate_contrast"] = contrast
    # MD recruitment receipt (delay window): realised MD change and the fraction of silent MD cells is not saved per cell; pooled rate only
    out["md_recruitment_delay_pct"] = {a: contrast[a]["delay"]["MD"]["delta_pct"][0] for a in contrast}
    # ---- coupling
    ctx_all = {a: _val1_context(D, a) for a in arms}
    cpl = {}
    sets = {}
    for arm in arms:
        E = D[arm + "|E"]
        for ep in ("cue", "delay"):
            Xk = _val1_bins(E, VAL1_RULE["windows_substeps_2ms"][ep][0])            # [K, B, nE, nb]
            sets[(arm, ep)] = Xk
    # rest "trials" = the four rest windows per chain (single context), same formula
    Xrest = None
    if "rest_E" in D:
        r = D["rest_E"].astype(np.float32)                                          # [4, B, nE, nb] precomputed by the capture
        Xrest = r
    for ep in ("cue", "delay"):
        for arm in arms:
            Xk = sets[(arm, ep)][sc]                     # [Ks, B, nE, nb]
            cx = ctx_all[arm][sc]                        # [Ks, B]
            Ks = Xk.shape[0]
            def C_of(chains, Xk=Xk, cx=cx):
                Xs = Xk[:, chains].reshape(-1, Xk.shape[2], Xk.shape[3])
                return val1_coupling(Xs, cx[:, chains].reshape(-1))
            obs = C_of(np.arange(B))
            shuf = [val1_coupling(Xk.reshape(-1, Xk.shape[2], Xk.shape[3]), cx.reshape(-1), np.random.default_rng(100 + s)) for s in range(n_shuf)]
            cpl[(arm, ep)] = {"obs": obs, "shuffle_mean": float(np.mean(shuf)), "shuffle_sd": float(np.std(shuf))}
    # paired chain bootstrap for observed C and arm differences (delay and cue)
    bs_ix, bs_keep = {}, {}
    for ep in ("cue", "delay"):
        bs = {a: [] for a in arms}
        bs_ix[ep], bs_keep[ep] = [], bs
        for _ in range(max(200, n_boot // 2)):
            ix = rng.integers(0, B, B)
            bs_ix[ep].append(ix)
            for arm in arms:
                Xk = sets[(arm, ep)][sc][:, ix]
                bs[arm].append(val1_coupling(Xk.reshape(-1, Xk.shape[2], Xk.shape[3]), ctx_all[arm][sc][:, ix].reshape(-1)))
        for arm in arms:
            cpl[(arm, ep)]["ci95"] = [float(np.percentile(bs[arm], 2.5)), float(np.percentile(bs[arm], 97.5))]
            if arm != "nodevice":
                dd = np.array(bs[arm]) - np.array(bs["nodevice"])
                cpl[(arm, ep)]["delta_vs_untreated"] = [float(cpl[(arm, ep)]["obs"] - cpl[("nodevice", ep)]["obs"]), float(np.percentile(dd, 2.5)), float(np.percentile(dd, 97.5))]
    # rate-matched sensitivity (delay window): thin the higher-count arm to the lower arm's mean count
    for arm in arms:
        if arm == "nodevice":
            continue
        Xu = sets[("nodevice", "delay")][sc].reshape(-1, sets[("nodevice", "delay")].shape[2], sets[("nodevice", "delay")].shape[3])
        Xa = sets[(arm, "delay")][sc].reshape(Xu.shape)
        cu, ca = ctx_all["nodevice"][sc].reshape(-1), ctx_all[arm][sc].reshape(-1)
        d_ = []
        for s in range(10):
            tr_ = np.random.default_rng(500 + s)
            xu_t, xa_t = _val1_thin(Xu, Xa, tr_)
            d_.append(val1_coupling(xa_t, ca) - val1_coupling(xu_t, cu))
        cpl[(arm, "delay")]["rate_matched_delta"] = float(np.mean(d_))
    # rest coupling (same formula, one context)
    if Xrest is not None:
        Xr = Xrest.reshape(-1, Xrest.shape[2], Xrest.shape[3])
        cpl[("rest", "rest")] = {"obs": val1_coupling(Xr, np.zeros(Xr.shape[0], int)),
                                 "shuffle_mean": float(np.mean([val1_coupling(Xr, np.zeros(Xr.shape[0], int), np.random.default_rng(900 + s)) for s in range(n_shuf)]))}
        bsr = []
        for _ in range(max(200, n_boot // 2)):
            ix = rng.integers(0, B, B)
            Xb = Xrest[:, ix].reshape(-1, Xrest.shape[2], Xrest.shape[3])
            bsr.append(val1_coupling(Xb, np.zeros(Xb.shape[0], int)))
        cpl[("rest", "rest")]["ci95"] = [float(np.percentile(bsr, 2.5)), float(np.percentile(bsr, 97.5))]
    out["coupling"] = {"%s|%s" % k: v for k, v in cpl.items()}
    # ---- dissociation verdicts (bound fixed in advance)
    bound = VAL1_RULE["equivalence_bound_pct"]
    ver = {}
    for arm in contrast:
        e = contrast[arm]["delay"]["E"]
        pv = contrast[arm]["delay"]["PV"]
        dc = cpl[(arm, "delay")]["delta_vs_untreated"]
        up = bool(dc[1] > 0)
        down = bool(dc[2] < 0)
        eq = bool(e["ci90_pct"][0] >= -bound and e["ci90_pct"][1] <= bound)
        e_dir = "up" if e["delta_pct"][1] > 0 else ("down" if e["delta_pct"][2] < 0 else "n.s.")
        pv_dir = "up" if pv["delta_pct"][1] > 0 else ("down" if pv["delta_pct"][2] < 0 else "n.s.")
        ver[arm] = {"coupling_delta": dc, "coupling_dir": "up" if up else ("down" if down else "n.s."), "E_rate_delta_pct": e["delta_pct"], "E_equivalent_within_bound": eq,
                    "E_dir": e_dir, "PV_rate_delta_pct": pv["delta_pct"], "PV_dir": pv_dir}
        if out["amps"][arm] > 0:
            ver[arm]["dissociation_coupling_up_E_small"] = bool(up and eq)
            ver[arm]["matches_prediction"] = {"PV_up": pv_dir == "up", "coupling_up": up, "E_small": eq}
        else:
            ver[arm]["matches_prediction"] = {"E_down": e_dir == "down", "PV_down": pv_dir == "down", "coupling_down": down}
    out["verdict"] = ver
    out["accuracy"] = {a: float((D[a + "|pred"][sc] == D[a + "|lab"][sc]).mean()) for a in arms}
    _val2_extras(D, out, arms, groups, ncell, sc, rate, rest, cpl, sets, ctx_all, bs_ix, bs_keep, n_shuf, seed)
    if verbose:
        print(json.dumps({k: out[k] for k in ("rest", "rate_contrast", "coupling", "verdict", "accuracy", "md_recruitment_delay_pct")}, indent=1)[:6000])
    return out

# ---- VAL2 (2026-10-29): outside-task baseline from the carried-state gap, 20 ms coupling at one bin width, MD dose-response.
# Rule written before the capture was read: paper_workspace/SPRINT_20261028/CURRENT_STATUS.md "VAL2 RULE". Additive: val1_score outputs for
# files without gap / dose arms are unchanged (own rng, runs after all VAL1 computations).
def _val2_bins(E, w0, nbin, binlen=10):
    """E [K, TSUB, B, nE] 2 ms spikes -> counts [K, B, nE, nbin] in consecutive 20 ms bins from w0."""
    seg = E[:, w0:w0 + nbin * binlen].astype(np.float32)
    return seg.reshape(seg.shape[0], nbin, binlen, seg.shape[2], seg.shape[3]).sum(2).transpose(0, 2, 3, 1)


def _val2_gap_cpl(Xg, cx, avail, used, shuffle_rng=None):
    """Xg [Ks, B, nE, 5] gap counts per 20 ms bin, cx [Ks, B] previous-trial context, avail [Ks, 5]; mean over used bins of the
    single-bin coupling computed over the trials in which that bin exists."""
    v = []
    for j in used:
        m = avail[:, j]
        v.append(val1_coupling(Xg[m][..., j].reshape(-1, Xg.shape[2])[:, :, None], cx[m].reshape(-1), shuffle_rng))
    return float(np.mean(v))


def _val2_extras(D, out, arms, groups, ncell, sc, rate, rest, cpl, sets, ctx_all, bs_ix, bs_keep, n_shuf, seed, n_boot20=300):
    rng = np.random.default_rng(seed + 7)
    K, B = D["nodevice|pop"].shape[0], D["nodevice|pop"].shape[2]
    W = VAL1_RULE["windows_substeps_2ms"]
    ci = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
    ch = {a: {ep: {g: rate(D[a + "|pop"], W[ep][0], W[ep][1], g)[sc].mean(0) for g in groups} for ep in W} for a in arms}
    has_gap = "nodevice|gpop" in D
    if has_gap:
        gapf = D["gap_frames"].astype(int)[sc]                          # frames per scored trial (identical across chains)
        T_g = gapf.sum() * 10 * 0.002
        gap = {"gapf_scored": gapf.tolist(), "rate": {}}
        gch = {}
        for arm in arms:
            gp = D[arm + "|gpop"][sc].astype(np.float64)               # [Ks, 50, B, 6], zero beyond 10 x GAPF
            gch[arm] = {g: sum(gp[:, :, :, i].sum((0, 1)) for i in ip) / (sum(ncell[i] for i in ip) * T_g) for g, ip in groups.items()}
            gap["rate"][arm] = {}
            for g in groups:
                d = {"hz": [float(gch[arm][g].mean())] + ci([gch[arm][g][rng.integers(0, B, B)].mean() for _ in range(1000)]), "per_chain": gch[arm][g].tolist()}
                for ep in W:
                    bs = []
                    for _ in range(1000):
                        ix = rng.integers(0, B, B)
                        bs.append(100.0 * (ch[arm][ep][g][ix].mean() - gch[arm][g][ix].mean()) / gch[arm][g][ix].mean())
                    d["%s_vs_gap_pct" % ep] = [float(100.0 * (ch[arm][ep][g].mean() - gch[arm][g].mean()) / gch[arm][g].mean())] + ci(bs)
                if g in rest:
                    rr = np.array(rest[g]["per_chain"])
                    bs = [100.0 * (gch[arm][g][ix].mean() - rr[ix].mean()) / rr[ix].mean() for ix in (rng.integers(0, B, B) for _ in range(1000))]
                    d["gap_vs_rest_pct"] = [float(100.0 * (gch[arm][g].mean() - rr.mean()) / rr.mean())] + ci(bs)
                gap["rate"][arm][g] = d
        # frame 0 vs later frames of the gap (untreated; descriptive transient flag, VAL1 rest rule +-20 %)
        gp = D["nodevice|gpop"][sc].astype(np.float64)
        later_T = (gapf - 1).sum() * 10 * 0.002
        gap["frame0_over_later"] = {}
        for g, ip in groups.items():
            f0 = sum(gp[:, :10, :, i].sum() for i in ip) / (len(gapf) * 10 * 0.002)
            lt = sum(gp[:, 10:, :, i].sum() for i in ip) / later_T
            gap["frame0_over_later"][g] = {"ratio": float(f0 / max(lt, 1e-12)), "flag_transient": bool(abs(f0 / max(lt, 1e-12) - 1.0) > 0.20)}
        avail = gapf[:, None] > np.arange(5)[None, :]
        n_tr = (avail.sum(0) * B).tolist()
        used = [j for j in range(5) if n_tr[j] >= 128]
        gap["bins_20ms"] = {"trials_per_bin": n_tr, "used": used}
        out["gap"] = gap
    # ---- coupling at 20 ms bins: gap, cue, delay, rest (same formula)
    c20 = {}
    X20 = {(a, ep): _val2_bins(D[a + "|E"], W[ep][0], 25)[sc] for a in arms for ep in W}
    if has_gap:
        Xg = {a: D[a + "|gE"][sc].reshape(len(gapf), 5, 10, B, -1).sum(2, dtype=np.float32).transpose(0, 2, 3, 1) for a in arms}   # [Ks, B, nE, 5]
        cprev = {a: ctx_all[a][1:K - 1] for a in arms}                  # previous trial's context for scored k >= 2
    cx = {a: ctx_all[a][sc] for a in arms}

    def cval(a, ep, ix, shuf=None):
        if ep == "gap":
            return _val2_gap_cpl(Xg[a][:, ix], cprev[a][:, ix], avail, used, shuf)
        X = X20[(a, ep)][:, ix]
        return val1_coupling(X.reshape(-1, X.shape[2], X.shape[3]), cx[a][:, ix].reshape(-1), shuf)
    eps_ = ["cue", "delay"] + (["gap"] if has_gap else [])
    allc = np.arange(B)
    for a in arms:
        for ep in eps_:
            c20["%s|%s" % (a, ep)] = {"obs": cval(a, ep, allc), "shuffle_mean": float(np.mean([cval(a, ep, allc, np.random.default_rng(300 + s)) for s in range(n_shuf)]))}
    bsd = {k: [] for k in c20}
    for _ in range(n_boot20):
        ix = rng.integers(0, B, B)
        for a in arms:
            for ep in eps_:
                bsd["%s|%s" % (a, ep)].append(cval(a, ep, ix))
    for k, v in c20.items():
        v["ci95"] = ci(bsd[k])
        a, ep = k.split("|")
        if a != "nodevice":
            dd = np.array(bsd[k]) - np.array(bsd["nodevice|" + ep])
            v["delta_vs_untreated"] = [float(v["obs"] - c20["nodevice|" + ep]["obs"])] + ci(dd)
    if "rest_E2ms" in D:
        r = D["rest_E2ms"].astype(np.float32)                           # [1000, B, nE] frames 50-150
        Xr = r.reshape(4, 25, 10, B, -1).sum(2).transpose(0, 2, 3, 1)  # [4, B, nE, 25]
        f = lambda ix, sh=None: val1_coupling(Xr[:, ix].reshape(-1, Xr.shape[2], Xr.shape[3]), np.zeros(4 * len(ix), int), sh)
        c20["rest|rest"] = {"obs": f(allc), "shuffle_mean": float(np.mean([f(allc, np.random.default_rng(900 + s)) for s in range(n_shuf)])), "ci95": ci([f(rng.integers(0, B, B)) for _ in range(n_boot20)])}
    out["coupling20"] = c20
    # ---- dose-response (levels 0.5x, 1x, 2x of each sign), one network
    dose = {}
    bound = VAL1_RULE["equivalence_bound_pct"]
    for sgn, key in (("enh", "md_enh"), ("supp", "md_supp")):
        lv = [(0.5, key + "_h"), (1.0, key), (2.0, key + "_2")]
        if not all(a in arms for _, a in lv):
            continue
        sg = 1.0 if sgn == "enh" else -1.0
        rows = []
        for f_, a in lv:
            rc = out["rate_contrast"][a]["delay"]
            cd = out["coupling"][a + "|delay"]["delta_vs_untreated"]
            md = rc["MD"]["delta_pct"][0]
            row = {"factor": f_, "arm": a, "amp": out["amps"][a], "MD_pct": rc["MD"]["delta_pct"], "E_pct": rc["E"]["delta_pct"], "E_ci90_pct": rc["E"]["ci90_pct"], "PV_pct": rc["PV"]["delta_pct"],
                   "coupling50_delta": cd, "coupling20_delta": c20[a + "|delay"]["delta_vs_untreated"], "rate_matched_delta": out["coupling"][a + "|delay"].get("rate_matched_delta"), "accuracy": out["accuracy"][a],
                   "accept_md_range": bool(15 <= sg * md <= 60),
                   "accept_no_saturation": bool(abs(rc["E"]["delta_pct"][0]) <= 50 and (sgn == "supp" or rc["MD"]["delta_hz"] < rc["MD"]["untreated_hz"]))}   # enhanced MD < 2 x untreated  <=>  delta < untreated
            rows.append(row)
        d50 = [r_["coupling50_delta"][0] for r_ in rows]
        e = [r_["E_pct"][0] for r_ in rows]
        mono_c = bool(0 < d50[0] < d50[1] < d50[2]) if sgn == "enh" else bool(0 > d50[0] > d50[1] > d50[2])
        mono_e = bool(0 > e[0] > e[1] > e[2]) if sgn == "supp" else None
        eq_half = bool(rows[0]["E_ci90_pct"][0] >= -bound and rows[0]["E_ci90_pct"][1] <= bound)
        bsk = bs_keep["delay"]
        sl_e, sl_md, df = [], [], []
        for i, ix in enumerate(bs_ix["delay"]):
            y = np.array([bsk[a][i] - bsk["nodevice"][i] for _, a in lv])
            ue = ch["nodevice"]["delay"]["E"][ix].mean()
            um = ch["nodevice"]["delay"]["MD"][ix].mean()
            xe = np.array([100.0 * (ch[a]["delay"]["E"][ix].mean() - ue) / ue for _, a in lv])
            xm = np.array([100.0 * (ch[a]["delay"]["MD"][ix].mean() - um) / um for _, a in lv])
            sl_e.append(float((xe * y).sum() / max((xe * xe).sum(), 1e-12)))
            sl_md.append(float((xm * y).sum() / max((xm * xm).sum(), 1e-12)))
            df.append(y[2] - y[0])
        xo = np.array(e)
        xm0 = np.array([r_["MD_pct"][0] for r_ in rows])
        yo = np.array(d50)
        dose[sgn] = {"levels": rows, "coupling_monotone": mono_c, "E_monotone": mono_e, "E_ci90_inside_bound_at_half": eq_half,
                     "slope_coupling_per_Epct": [float((xo * yo).sum() / max((xo * xo).sum(), 1e-12))] + ci(sl_e),
                     "slope_coupling_per_MDpct": [float((xm0 * yo).sum() / max((xm0 * xm0).sum(), 1e-12))] + ci(sl_md),
                     "coupling_2x_minus_half": [float(d50[2] - d50[0])] + ci(df),
                     "holds": bool(mono_c and eq_half) if sgn == "enh" else bool(mono_c and mono_e)}
    if dose:
        out["dose"] = dose


if __name__ == "__main__" and "--val1-score" in __import__("sys").argv:
    # python interaction_measures.py --val1-score OUT.json s1001=VAL_..npz s1012=VAL_..npz  (frozen rule above; no options)
    import json as _json, sys as _sys
    _a = _sys.argv
    _i = _a.index("--val1-score")
    _res = {}
    for _kv in _a[_i + 2:]:
        _n, _p = _kv.split("=", 1)
        _res[_n] = val1_score(_p, verbose=False)
    if _res and all("dose" in _r for _r in _res.values()):          # [VAL2] both-network dissociation verdicts
        _res["_dose_both_networks"] = {_s: bool(all(_r["dose"][_s]["holds"] for _r in _res.values() if isinstance(_r, dict) and "dose" in _r)) for _s in ("enh", "supp")}
    _json.dump(_res, open(_a[_i + 1], "w"), indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    print("wrote", _a[_i + 1])


# ======================================================================================================
# CANONICAL KERNELS (2026-10-30 consolidation; USER: "one function per measurement, no copies").
# Appended at the END of the file so every earlier line number cited in the docs stays valid.
# These are the single callable definitions of formulas that study scripts used to re-type. Each is
# bit-identical (or within 1e-9) to the copies it replaced. tests/test_invariants.py pins the CV2 and
# noise-correlation kernels to the gate owner (realism_battery.cv2_and_fano / noise_corr) and fails if
# a live function re-implements a registered measure name without calling one of these kernels.
# NOT yet routed through these kernels: the inline copies of the same formulas inside this file
# (md_spike_to_pfc_field_mrl, _ppc, _mrl, _ppcx, _dbs_ppc_vs_circshift, _conn_r) and in realism_battery.
# They are frozen-config / running-analysis code; see measure_consolidation_20261030.json.
# ======================================================================================================
CANONICAL_KERNELS = {
    "mrl_from_phases": "mean resultant length |mean exp(i phi)| of a phase array (MRL, Rayleigh R)",
    "ppc_from_phases": "pairwise phase consistency (Vinck 2010): (|sum exp(i phi)|^2 - n) / (n (n - 1))",
    "cv2_from_spike_times": "mean local CV2 of ONE spike train, spike times in ms, >= 3 spikes (gate G4 formula)",
    "mean_offdiag_pearson": "mean off-diagonal Pearson r across the columns of a (samples, cells) matrix (gate G1 tail)",
    "msc_from_spectra": "magnitude-squared coherence from Welch segment spectra, equals scipy.signal.coherence on those segments",
    "dwpli2_from_spectra": "debiased squared wPLI (Vinck 2011 eq. 31) over Welch segments",
    "plv_from_analytic": "raw phase-locking value from analytic signals (Lachaux 1999)",
    "plv_from_phasors": "raw phase-locking value from unit phasors",
    "envelope_corr_raw": "Pearson correlation of raw amplitude envelopes, not the log-power form",
    "envelope_corr_orth": "symmetrised pairwise-orthogonalised raw-amplitude envelope correlation",
    "mazzoni_causal_field": "causal Mazzoni-style PFC field from summed recurrent currents onto E: |AMPA * exc, 6 ms delay| + 1.65 |GABA * (-inh)|",
}


def mazzoni_causal_field(exc, inh, fs=500.0):
    """Causal Mazzoni-style PFC field, the task-read device proxy. exc, inh [time, ...] are summed recurrent currents onto E (inh <= 0).
    Same kernels, delay and weight as dbs_eval_mechwire.mazzoni_causal: biexponential 0.5/3.0 ms and 0.5/6.0 ms over 40 ms, unit area, 6 ms AMPA delay, GABA weight 1.65. Not a calibrated voltage."""
    from scipy.signal import lfilter
    def biexp(tr, td, L=40):
        k = np.arange(0, L, 1000.0 / fs); h = np.exp(-k / td) - np.exp(-k / tr); return (h / h.sum()).astype(np.float64)
    d = int(round(6 * fs / 1000)); a = lfilter(biexp(0.5, 3.0), [1.0], np.asarray(exc, np.float64), axis=0); a = np.concatenate([np.zeros((d,) + a.shape[1:]), a[:-d]], axis=0)
    g = lfilter(biexp(0.5, 6.0), [1.0], -np.asarray(inh, np.float64), axis=0)
    return np.abs(a) + 1.65 * np.abs(g)


def mrl_from_phases(phases):
    """Mean resultant length |mean exp(i phi)| of a 1-D phase array (the MRL / Rayleigh R)."""
    return float(np.abs(np.mean(np.exp(1j * np.asarray(phases)))))


def ppc_from_phases(phases):
    """Pairwise phase consistency (Vinck 2010), unbiased in spike count: (R^2 - n) / (n (n - 1)),
    R = |sum exp(i phi)|. NaN for fewer than 2 phases. Minimum-spike rules belong to the caller."""
    p = np.asarray(phases, dtype=float).ravel()
    n = p.size
    if n < 2:
        return float("nan")
    r = np.abs(np.sum(np.exp(1j * p)))
    return float((r * r - n) / (n * (n - 1)))


def cv2_from_spike_times(times_ms, min_spikes=3):
    """Mean local CV2 of ONE spike train: mean_i 2|ISI_{i+1} - ISI_i| / (ISI_{i+1} + ISI_i + 1e-9), spike times
    in ms, ascending. None if the train has fewer than min_spikes spikes (default 3, the gate rule) or fewer
    than 2 ISIs. Same expression as realism_battery.cv2_and_fano; sampling and pooling stay with the caller."""
    ts = np.asarray(times_ms, dtype=float)
    if ts.size < min_spikes:
        return None
    isi = np.diff(ts)
    if isi.size < 2:
        return None
    return float(np.mean(2 * np.abs(isi[1:] - isi[:-1]) / (isi[1:] + isi[:-1] + 1e-9)))


def mean_offdiag_pearson(X):
    """Mean off-diagonal Pearson r across the COLUMNS (cells) of X (samples, cells). The caller removes the
    condition mean and drops zero-variance columns first (realism_battery.noise_corr does both). None if X has
    fewer than 2 columns."""
    X = np.asarray(X)
    if X.ndim != 2 or X.shape[1] < 2:
        return None
    C = np.corrcoef(X.T)
    if C.ndim != 2:
        return None
    off = C[~np.eye(C.shape[0], dtype=bool)]
    return float(np.nanmean(off))


def rule_sdt(pred, lab):
    """[2026-11-01] Discrimination and criterion of the applied rule. pred and lab are choice classes 0 to 3, class // 2 is the rule. d = z(H) - z(FA), c = -(z(H) + z(FA)) / 2, with H = P(apply rule 1 | rule 1), FA = P(apply rule 1 | rule 0), rates from (k + .5) / (n + 1) so they stay finite. c > 0 means the network defaults to rule 0. Percent accuracy overall and on each rule; wrong-rule and within-rule error percent. j = H - FA and b = .5 - (H + FA) / 2 are the same two ideas on raw rates; they do not saturate near 0 and 1, where z scores swing on a few trials, so route contrasts report both."""
    from statistics import NormalDist
    z_ = NormalDist().inv_cdf
    p, l = np.asarray(pred).astype(int).ravel(), np.asarray(lab).astype(int).ravel(); ap, tr = p // 2, l // 2; n1, n0 = int((tr == 1).sum()), int((tr == 0).sum())
    h1, f1 = ((ap == 1) & (tr == 1)).sum(), ((ap == 1) & (tr == 0)).sum(); zh, zf = z_((h1 + .5) / (n1 + 1)), z_((f1 + .5) / (n0 + 1)); cor = p == l
    return {'acc': float(100 * cor.mean()), 'a0': float(100 * cor[tr == 0].mean()), 'a1': float(100 * cor[tr == 1].mean()), 'd': float(zh - zf), 'c': float(-(zh + zf) / 2), 'j': float(h1 / n1 - f1 / n0), 'b': float(.5 - (h1 / n1 + f1 / n0) / 2), 'wrong_rule': float(100 * (ap != tr).mean()), 'within_rule': float(100 * ((ap == tr) & ~cor).mean()), 'n1': n1, 'n0': n0}


def _dbg(*a):
    """[2026-11-03 code steward] Debug line to stderr when READERS_DEBUG is set in the environment (the same switch as readers.py). Silent otherwise; never alters a result."""
    import os, sys
    if os.environ.get("READERS_DEBUG"):
        print("[dbg im]", *a, file=sys.stderr, flush=True)


def rule_sdt_selftest():
    """[2026-11-03] Planted answer for the SIGN CONVENTION of rule_sdt (pred and lab are choice classes 0 to 3, class // 2 is the rule). A network that always applies rule 0 has H = FA = 0,
    so c > 0 (it defaults to rule 0) and d = 0; one that always applies rule 1 has c < 0; a perfect network has d > 0 and c = 0; H = .9 with FA = .3 gives d = z(.9) - z(.3) and
    c = -(z(.9) + z(.3)) / 2 < 0 (leans to rule 1), computed here from the definition with the (k + .5) / (n + 1) correction. Raises AssertionError on any mismatch."""
    from statistics import NormalDist
    z = NormalDist().inv_cdf
    n = 400; lab = np.repeat(np.arange(4), n // 4)                      # rule 0 = classes 0, 1; rule 1 = classes 2, 3
    rule = lab // 2
    r = rule_sdt(lab % 2, lab); assert r["c"] > 1.0 and abs(r["d"]) < 1e-9 and r["acc"] == 50.0, r                 # always rule 0 (classes 0, 1)
    r = rule_sdt(2 + lab % 2, lab); assert r["c"] < -1.0 and abs(r["d"]) < 1e-9 and r["acc"] == 50.0, r           # always rule 1 (classes 2, 3)
    r = rule_sdt(lab, lab); assert r["d"] > 3.0 and abs(r["c"]) < 1e-9 and r["acc"] == 100.0, r
    rng = np.random.RandomState(7); ap = np.where(rule == 1, rng.rand(n) < .9, rng.rand(n) < .3).astype(int)         # applies rule 1 with probability .9 on rule 1 and .3 on rule 0
    pred = ap * 2 + lab % 2; r = rule_sdt(pred, lab)
    n1, n0 = int((rule == 1).sum()), int((rule == 0).sum()); h1, f1 = int(((ap == 1) & (rule == 1)).sum()), int(((ap == 1) & (rule == 0)).sum())
    zh, zf = z((h1 + .5) / (n1 + 1)), z((f1 + .5) / (n0 + 1))
    assert abs(r["d"] - (zh - zf)) < 1e-12 and abs(r["c"] + (zh + zf) / 2) < 1e-12 and r["c"] < 0 < r["d"], (r, zh, zf)
    _dbg("rule_sdt_selftest ok: c > 0 defaults to rule 0, c < 0 leans to rule 1, d = z(H) - z(FA)")
    return True


def spectral_peak_welch_mean(X, fs=500.0, nperseg=512, band=(4.0, 14.0)):
    """[2026-11-03] Frequency in Hz of the largest peak inside `band` (inclusive) of the chain-mean Welch spectrum. X [chains, T], one row per chain. Every row is demeaned, then
    scipy.signal.welch(fs, nperseg; Hann window, 50 percent overlap, constant detrend) along time, the spectra are averaged over chains, and the argmax over the band bins is returned
    (resolution fs / nperseg = .977 Hz). The one function for the inline copies in readers.py (loop-return echo, echo-gain Version 2 ring phase, both X = (field window).T).
    NOT this: the zero-padded 80-sample rectangular periodogram of readers.eg_dl_psi, a different estimator by design."""
    from scipy.signal import welch
    X = np.asarray(X, np.float64); X = X - X.mean(1, keepdims=True)
    f, P = welch(X, fs=fs, nperseg=nperseg); P = P.mean(0)
    bd = (f >= band[0]) & (f <= band[1])
    out = float(f[bd][np.argmax(P[bd])])
    _dbg("spectral_peak_welch_mean: X %s fs %s nperseg %s band %s -> %.3f Hz" % (tuple(X.shape), fs, nperseg, band, out))
    return out


def spectral_peak_selftest():
    """[2026-11-03] Planted answer: 8 chains of a 9.0 Hz sine with random phases and noise, T = 2000 samples at 500 Hz, plus a STRONGER 20 Hz sine outside the band. The peak must land on the bin
    nearest 9.0 Hz (within half a bin, .49 Hz) and not on 20 Hz. Also equals, to the bit, the inline expression it replaces: demean, welch(fs = 500, nperseg = 512), mean over chains, argmax over 4 to 14 Hz."""
    from scipy.signal import welch
    rng = np.random.RandomState(3); t = np.arange(2000) / 500.0
    X = np.stack([np.sin(2 * np.pi * 9.0 * t + rng.uniform(0, 6.28)) + 3.0 * np.sin(2 * np.pi * 20.0 * t + rng.uniform(0, 6.28)) + 0.3 * rng.randn(t.size) for _ in range(8)])
    fr = spectral_peak_welch_mean(X)
    assert abs(fr - 9.0) < 0.49, fr
    Xi = X - X.mean(1, keepdims=True); f, Pw = welch(Xi, fs=500.0, nperseg=512); Pw = Pw.mean(0); bd = (f >= 4) & (f <= 14); inline = float(f[bd][np.argmax(Pw[bd])])
    assert fr == inline, (fr, inline)
    return fr


PSY_Q = (0.55, 0.65, 0.8, 0.9, 1.0)


def _psy_logi(q, thr, s):
    return 0.25 + 0.75 / (1 + np.exp(-(np.asarray(q, float) - thr) / s))


def psychometric_raw_fit(acc, q=PSY_Q):
    """[2026-11-02] PREREG_THREE_MEASURES_20261102. The PBEH logistic of the repair panel of 2026-10-10 (pbeh_assemble_20261005.py logi and fit, copied):
    acc = .25 + .75 / (1 + exp(-(q - thr) / s)), scipy curve_fit p0 [.6, .1], bounds thr [0, 1.5], s [.01, 1], maxfev 4000. Returns (thr, s) or None if the
    fit fails. No range test; the bootstrap noise unit uses this one, as pbeh_assemble boot_thr does."""
    from scipy.optimize import curve_fit
    try:
        p, _ = curve_fit(_psy_logi, list(q), np.asarray(acc, float), p0=[0.6, 0.1], bounds=([0.0, 0.01], [1.5, 1.0]), maxfev=4000)
    except Exception:
        return None
    return float(p[0]), float(p[1])


def psychometric_fit(acc, q=PSY_Q):
    """[2026-11-02] Threshold q75 = thr + s ln 2 and slope 1 / s of the PBEH logistic over the five cue qualities. None (UNFIT, never imputed) if the fit fails
    or q75 lies outside .55 to 1.0, the repair panel rule. Returns {'q75', 'slope', 'thr', 's'}."""
    f = psychometric_raw_fit(acc, q)
    if f is None:
        return None
    q75 = f[0] + f[1] * float(np.log(2.0))
    return None if not (0.55 <= q75 <= 1.0) else {'q75': float(q75), 'slope': float(1.0 / f[1]), 'thr': f[0], 's': f[1]}


def psychometric_noise(acc_h, acc_f, n=256, B=400, seed=1):
    """[2026-11-02] Noise unit of the threshold and the slope: SD over B bootstrap refits of (fault minus healthy), each of the five cell accuracies redrawn
    binomially at n trials and clipped to .26 to .999, numpy default_rng(seed), as pbeh_assemble boot_thr. Returns (sd_q75, sd_slope); NaN-safe."""
    rng = np.random.default_rng(seed)
    dq, ds = [], []
    for _ in range(B):
        t = []
        for acc in (acc_h, acc_f):
            f = psychometric_raw_fit(rng.binomial(n, np.clip(np.asarray(acc, float), 0.26, 0.999)) / float(n))
            t.append((f[0] + f[1] * np.log(2.0), 1.0 / f[1]) if f else (np.nan, np.nan))
        dq.append(t[1][0] - t[0][0]); ds.append(t[1][1] - t[0][1])
    return float(np.nanstd(dq)), float(np.nanstd(ds))


def switch_events(switch, tl, pre=10, post=40):
    """[2026-11-02] Switch events (sequence, trial) of a chained run with a full pre-switch window and a full post-switch window."""
    sw = np.asarray(switch, bool)
    return [(int(b), int(t)) for b, t in zip(*np.where(sw)) if t - pre >= 0 and t + post <= tl]


def switch_curves(correct, switch, pre=10, post=40):
    """[2026-11-02] Per-sequence sums S [B, pre + post] of correctness at trials -pre..post-1 around each switch and the event count per sequence, from the
    chained harness swl_switchlag (correct [B, TL], switch [B, TL]). Mean curve = S.sum(0) / nev.sum(); pre_plateau = mean of its first `pre` entries, the
    harness definition."""
    C = np.asarray(correct, float); B, TL = C.shape
    S = np.zeros((B, pre + post)); nev = np.zeros(B)
    for b, t in switch_events(switch, TL, pre, post):
        S[b] += C[b, t - pre:t + post]; nev[b] += 1
    return S, nev


def lag_to_criterion(post_curve, crit):
    """[2026-11-02] First post-switch trial (1-based) at which the mean post-switch curve is at or above crit; censored at the curve length and flagged."""
    hit = np.where(np.asarray(post_curve) >= crit - 1e-12)[0]
    return (int(hit[0]) + 1, False) if hit.size else (len(post_curve), True)


def switch_measures(S, nev, pre=10, crit=None):
    """[2026-11-02] From switch_curves: pre_plateau, post curve, switch cost in percentage points (pre_plateau minus the curve at post-switch trial 1, labelled
    switch cost, not lag) and, if crit is given, the lag to that criterion with its censoring flag."""
    cur = S.sum(0) / nev.sum(); pp = float(cur[:pre].mean()); post = cur[pre:]
    o = {'pre_plateau': pp, 'post_curve': post.tolist(), 'switch_cost_pp': float(100.0 * (pp - post[0])), 'n_events': int(nev.sum())}
    if crit is not None:
        o['lag'], o['lag_censored'] = lag_to_criterion(post, crit)
    return o


def switch_cost_noise(S_h, nev_h, S_f, nev_f, pre=10, B=400, seed=1):
    """[2026-11-02] Noise unit of the switch cost: SD over B bootstrap resamples of the sequences (the same resample for both arms) of the fault-minus-healthy
    difference of switch_cost_pp, numpy default_rng(seed)."""
    rng = np.random.default_rng(seed); n = S_h.shape[0]; d = []
    for _ in range(B):
        w = np.bincount(rng.integers(0, n, n), minlength=n).astype(float)
        c = []
        for S, nev in ((S_h, nev_h), (S_f, nev_f)):
            cur = (w @ S) / (w @ nev); c.append(100.0 * (cur[:pre].mean() - cur[pre]))
        d.append(c[1] - c[0])
    return float(np.std(d))

# ======================================================================================================================
# Spectral simulation helpers take an explicit parameter set.
def _lfp_noise_spectrum(n, fs, exponent, exponent_hf, f_knee, white_ratio_70hz, f_lo):
    """One-sided PSD (arbitrary units) of lfp_measurement_noise on the rfft grid of an n-sample record; DC removed. The one place the spectrum of the noise is written down."""
    f = np.fft.rfftfreq(n, 1.0 / fs); fl = np.maximum(f, f_lo)
    s_1f = np.where(fl < f_knee, fl ** (-exponent), (f_knee ** (exponent_hf - exponent)) * fl ** (-exponent_hf))
    s_70 = (70.0 ** (-exponent_hf)) * (f_knee ** (exponent_hf - exponent)) if 70.0 >= f_knee else 70.0 ** (-exponent)
    S = s_1f + white_ratio_70hz * s_70
    S[0] = 0.0
    return f, S


def lfp_noise_estimator_factor(n, fs=500.0, *, nb, lat, gap=0, params=None, exponent=None, exponent_hf=None, f_knee=None, white_ratio_70hz=None, f_lo=1.0):
    """[2026-11-04 measurement qualification] Expected ratio sd(x[t0 + lat] - mean(x[t0 - gap - nb : t0 - gap])) / sd(x) of lfp_measurement_noise on an n-sample record (population statistics of the noise model, no data):
    the factor by which subtracting a baseline of nb samples that ends gap samples before the event raises the noise sd at lat samples after the event. This is how the mouse evoked-to-background ratio was measured
    (readers.mlp_ratios: baseline mean of the 20 samples before the cue, sd across trials of the baseline-corrected trace at the peak sample), so a noise whose raw sd is evoked_scale / ratio sits at ratio / factor when the
    same estimator is applied to it. `lat` is an int or a sequence of ints (root mean square of the factor over them). Closed form from the circular autocovariance of the generator (irfft of the PSD); checked against a Monte Carlo in the selftest."""
    if params is None:
        raise ValueError("Supply an authorized spectral parameter set")
    p = params
    exponent = p["exponent"] if exponent is None else exponent; exponent_hf = p["exponent_hf"] if exponent_hf is None else exponent_hf
    f_knee = p["f_knee"] if f_knee is None else f_knee; white_ratio_70hz = p["white_ratio_70hz"] if white_ratio_70hz is None else white_ratio_70hz
    n = int(n); nb = int(nb); gap = int(gap)
    lats = np.atleast_1d(np.asarray(lat, int))
    if nb < 1 or lats.min() < 0 or nb + gap + lats.max() >= n:
        raise ValueError("baseline, gap and latency must fit inside the record")
    _, S = _lfp_noise_spectrum(n, fs, exponent, exponent_hf, f_knee, white_ratio_70hz, f_lo)
    R = np.fft.irfft(S, n); rho = R / R[0]
    offs = -gap - nb + np.arange(nb)
    bb = float(rho[(offs[:, None] - offs[None, :]) % n].mean())
    v = [1.0 + bb - 2.0 * float(rho[(int(l) - offs) % n].mean()) for l in lats]
    return float(np.sqrt(np.mean(v)))


def evoked_peak_ratio(x, t0, nb, lat_win, gap=0, noise=None):
    """[2026-11-04 measurement qualification] The mouse evoked-to-background estimator on epochs, in one place (readers.mlp_ratios calls it). x [n_epochs, L] clean (or recorded) epochs aligned so that sample t0 is the event; per epoch the baseline
    is the mean of x[t0 - gap - nb : t0 - gap]; erp = mean over epochs of the baseline-corrected trace; the peak is the largest |erp| at a sample t0 + lag for lag in range(lat_win[0], lat_win[1]); the background is the sd ACROSS epochs of the
    baseline-corrected trace at that sample. With `noise` (same shape, the noise that was added or will be added) the sd is also given for the noise alone and for x + noise, and the peak is that of x. Returns a dict."""
    x = np.asarray(x, float); lo, hi = int(lat_win[0]), int(lat_win[1])
    def corr(a):
        return a - a[:, t0 - gap - nb:t0 - gap].mean(axis=1, keepdims=True)
    xd = corr(x); erp = xd.mean(axis=0); seg = np.abs(erp[t0 + lo:t0 + hi]); k = int(seg.argmax()) + t0 + lo; pk = float(np.abs(erp[k]))
    out = {"peak": pk, "peak_sample": k, "lag": k - t0, "sd_across_epochs": float(xd[:, k].std()), "ratio": (pk / float(xd[:, k].std()) if xd[:, k].std() > 0 else float("inf")), "n_epochs": int(x.shape[0])}
    if noise is not None:
        noise = np.asarray(noise, float); nd = corr(noise); sdn = float(nd[:, k].std())
        sdt = float(corr(x + noise)[:, k].std()) if noise.shape == x.shape else float(np.sqrt(xd[:, k].std() ** 2 + sdn ** 2))      # different epoch counts: the clean and noise parts are independent, so the variances add
        out.update({"sd_noise": sdn, "sd_total": sdt, "ratio_noise": pk / sdn, "ratio_total": pk / sdt})
    return out


def lfp_measurement_noise(x, fs=500.0, *, evoked_scale, evoked_to_background, exponent=None, exponent_hf=None, f_knee=None, white_ratio_70hz=None, f_lo=1.0, seed=0, axis=0, params=None, estimator=None):
    """x plus independent recording noise, one noise realisation per column (every index except `axis`, the time axis), same shape as x.
    Spectrum of the noise (one-sided PSD): f^-exponent below f_knee, continuous at f_knee and f^-exponent_hf above it, flat below f_lo (no 1/f blow-up), plus a white floor whose PSD equals white_ratio_70hz times the 1/f PSD at 70 Hz.
    Level: each column's noise is standardised to the sample sd evoked_scale / evoked_to_background, so `evoked_to_background` is the ratio of the evoked amplitude (evoked_scale, in the units of x: the peak of the trial-averaged evoked
    deflection of that field, defined by the caller on the model field the way it was measured in the mouse) to the background sd of the recording. Spectral parameters (exponent, exponent_hf, f_knee, white_ratio_70hz) come from `params`, a
    parameter set explicitly supplied by the caller. Deterministic given seed; columns draw from one default_rng(seed) stream in order."""
    if params is None:
        raise ValueError("Supply an authorized spectral parameter set")
    p = params
    exponent = p["exponent"] if exponent is None else exponent; exponent_hf = p["exponent_hf"] if exponent_hf is None else exponent_hf
    f_knee = p["f_knee"] if f_knee is None else f_knee; white_ratio_70hz = p["white_ratio_70hz"] if white_ratio_70hz is None else white_ratio_70hz
    x = np.asarray(x, float); xm = np.moveaxis(x, axis, 0); n = xm.shape[0]; rest = xm.shape[1:]; cols = int(np.prod(rest)) if rest else 1
    if not (evoked_to_background > 0 and evoked_scale > 0):
        raise ValueError("evoked_scale and evoked_to_background must be positive")
    f, S = _lfp_noise_spectrum(n, fs, exponent, exponent_hf, f_knee, white_ratio_70hz, f_lo)
    amp = np.sqrt(S); rng = np.random.default_rng(seed); sd = float(evoked_scale) / float(evoked_to_background); noise = np.empty((n, cols))
    if estimator is not None:       # [2026-11-04] measurement-consistent level: evoked_to_background is the ratio AFTER the estimator's baseline subtraction (keys nb, lat, optional gap), so the raw sd is divided by the expected factor
        sd = sd / lfp_noise_estimator_factor(n, fs, nb=estimator["nb"], lat=estimator["lat"], gap=estimator.get("gap", 0), exponent=exponent, exponent_hf=exponent_hf, f_knee=f_knee, white_ratio_70hz=white_ratio_70hz, f_lo=f_lo)
    for c in range(cols):
        z = (rng.standard_normal(f.size) + 1j * rng.standard_normal(f.size)) * amp
        y = np.fft.irfft(z, n)
        noise[:, c] = y * (sd / y.std())
    out = xm + noise.reshape((n,) + rest)
    return np.moveaxis(out, 0, axis)


# [2026-11-04 slow-reader eligibility check] The 2026-10-27 passive PFC field variability read (_numbers_canonical.md "persistent-condition PFC variability read"), written down as ONE function.
# It had been computed in one-off checks and had no named function. Definition (unchanged): CV = SD(field) / abs(mean(field)) over a 5,740-sample (11.48 s at 500 Hz) window, population SD (ddof 0);
# the single threshold .27989660 was fixed on four design networks (s7, s21, s42, s456; midpoint of the healthy median .32023442 and the pure gain-loss median .23955878); LOWER CV calls gain loss.
# It is checked against the saved K16 numbers by readers.py slowread --mode repro (s7/s21/s42 healthy and gain CV at the endpoints 6,560 and 12,300 to 1e-6). Do not retune the window or the threshold.
PFC_FIELD_CV_WINDOW = 5740
PFC_FIELD_CV_THRESHOLD = 0.27989660


def pfc_field_cv(x, axis=0):
    """Passive PFC field variability, SD / abs(mean) along `axis` (population SD). `x` is one window (or windows stacked along the other axes) of the PFC field; the caller supplies the 5,740-sample trailing window.
    Returns a float for a 1-D window, an array otherwise. Gain loss is called when the value is below PFC_FIELD_CV_THRESHOLD."""
    x = np.asarray(x, float)
    return x.std(axis=axis) / np.abs(x.mean(axis=axis))




def steady_state_itc(field, fs, f0, w0, w1):
    """[2026-11-11, S16 ASSR] Steady-state response to a periodic drive, Toader et al. 2020 style.

    field: (substeps, trials) array, e.g. mazzoni_weighted_field. Window [w0, w1) substeps, mean removed per trial; the
    window should hold a whole number of cycles of f0 so f0 falls on an exact DFT bin (no leakage, no taper).
    Per trial X = sum_t x(t) exp(-2 pi i f0 t / fs).
    Returns dict: itc = |mean_trials X/|X|| (inter-trial phase coherence, 0 random, 1 perfect; chance ~ 1/sqrt(n)),
    evoked = |mean X|^2 (phase-locked power), total = mean |X|^2, n = trials, cycles = window cycles of f0."""
    import numpy as _np
    x = _np.asarray(field, float)[int(w0):int(w1)]
    x = x - x.mean(0, keepdims=True)
    t = _np.arange(x.shape[0]) / float(fs)
    X = (x * _np.exp(-2j * _np.pi * f0 * t)[:, None]).sum(0)
    mag = _np.abs(X)
    ok = mag > 0
    itc = float(_np.abs((X[ok] / mag[ok]).mean())) if ok.any() else float('nan')
    return dict(itc=itc, evoked=float(_np.abs(X.mean()) ** 2), total=float((mag ** 2).mean()), n=int(x.shape[1]),
                cycles=float(x.shape[0] * f0 / fs))


def md_spike_lfp_proxy(z, tau_ms=5.0, pops=("md1", "md2")):
    """[MD trace must be an LFP] Spike-based LFP proxy for the MD contact (kernel method in the spirit of
    Telenczuk et al. 2020): the summed MD population spike train convolved with a causal exponential synaptic-current kernel
    (decay tau_ms, AMPA-like, unit area). Used because the model's MD synaptic-current field (lfp_md1 = mean MD i_syn) is flat:
    MD receives steady cue input, weak PFC input and no inhibition. z: dict with spike_<pop> (substeps, trials, cells) and
    fs_substep_hz. Returns float32 (substeps, trials). Label it 'MD LFP proxy (spikes)', never a plain LFP."""
    import numpy as _np
    from scipy.signal import lfilter as _lf
    fs = float(_np.asarray(z["fs_substep_hz"]).flat[0])
    s = None
    for p in pops:
        a = _np.asarray(z["spike_" + p]).sum(-1, dtype=_np.float32)
        s = a if s is None else s + a
    k = _np.exp(-1.0 / (tau_ms * 1e-3 * fs))
    return _lf([1.0 - k], [1.0, -k], s, axis=0).astype(_np.float32)


def kernel_lfp(z, exc=("md1", "md2"), inh=(), a_exc_uv=0.7, sig_exc_ms=3.15, a_inh_uv=-3.4, sig_inh_ms=2.1,
               delay_ms=10.4, lam_mm=0.34, va_mm_s=166.0, plane_um=200.0, seed=0):
    """[MD and PFC traces must be LFPs from the SAME method, realistic and in agreement with the raster]
    Kernel-method LFP (Telenczuk, Telenczuk and Destexhe 2020, J Neurosci Methods 344:108871, Eqs 4-7, pdf p.7): every
    spike adds a Gaussian unitary LFP A(r) exp(-(t - t_p)^2 / (2 sigma^2)), t_p = t_spike + d + r / v_a,
    A(r) = A0 exp(-r / lambda). Inhibitory kernel A0 = -3.4 uV, sigma = 2.1 ms (their Fig 4 fit to human uLFPs, with
    d = 10.4 ms, lambda = 0.34 mm, v_a = 166 mm/s); excitatory kernel A0 = +0.7 uV, sigma = 3.15 ms (their p.7 estimate,
    one fifth of the inhibitory amplitude and 1.5x slower). Cells sit uniformly in a plane_um square (RandomState(seed)),
    contact at the centre, as in their Fig 6. PFC: exc=('e',), inh=('pv', 'som', 'vip'). MD: exc=('md1', 'md2'), no
    inhibitory population (no TRN in the model). Returns uV, float32 (substeps, trials)."""
    import numpy as _np
    fs = float(_np.asarray(z["fs_substep_hz"]).flat[0])
    rs = _np.random.RandomState(seed)
    sig = None
    for pops, a0, sg in ((exc, a_exc_uv, sig_exc_ms), (inh, a_inh_uv, sig_inh_ms)):
        n_lag = int(_np.ceil((delay_ms + 4.0 * sg + plane_um * 0.7071e-3 / va_mm_s * 1e3) * 1e-3 * fs)) + 1
        tk = _np.arange(n_lag) / fs * 1e3                                # ms after the spike
        for p in pops:
            sp = _np.asarray(z["spike_" + p], dtype=_np.float32)        # (substeps, trials, cells)
            xy = (rs.rand(sp.shape[-1], 2) - 0.5) * plane_um              # um, contact at (0, 0)
            r_mm = _np.hypot(xy[:, 0], xy[:, 1]) * 1e-3
            amp = a0 * _np.exp(-r_mm / lam_mm)                            # (cells,)
            tp = delay_ms + r_mm / va_mm_s * 1e3                           # (cells,) ms
            K = amp[None, :] * _np.exp(-(tk[:, None] - tp[None, :]) ** 2 / (2.0 * sg ** 2))   # (lags, cells)
            T = sp.shape[0]
            out = _np.zeros(sp.shape[:2], _np.float32)
            for c in range(sp.shape[-1]):
                s_c = sp[:, :, c]
                if not s_c.any():
                    continue
                for L in _np.nonzero(_np.abs(K[:, c]) > 1e-6 * abs(a0))[0]:
                    out[L:] += K[L, c] * s_c[:T - L]
            sig = out if sig is None else sig + out
    return sig


def morlet_tf_complex(x, fs, freqs, n_cycles=5.0):
    """[2026-11-12, rest_vs_task.py 'tf' subcommand; no time-frequency function existed in this file] Complex Morlet wavelet
    transform along axis 0 (FFT convolution, zero padded, 'same' length). x (T, trials) -> complex64 (F, T, trials). Wavelet at
    frequency f: exp(2 pi i f t) exp(-t^2 / (2 s^2)), s = n_cycles / (2 pi f), unit-energy normalised so |W|^2 is comparable
    across frequencies in power ratios. Power = |W|^2, phase = angle(W). The same call on rest segments of equal length gives
    identical edge effects, so ratios task / rest at equal time are edge-matched."""
    import numpy as _np
    x = _np.asarray(x, dtype=_np.float32)
    T = x.shape[0]
    nfft = int(2 ** _np.ceil(_np.log2(2 * T)))
    X = _np.fft.fft(x - x.mean(0, keepdims=True), n=nfft, axis=0)
    t = (_np.arange(-int(4 * n_cycles / (2 * _np.pi * min(freqs)) * fs), int(4 * n_cycles / (2 * _np.pi * min(freqs)) * fs) + 1)) / fs
    out = _np.zeros((len(freqs), T, x.shape[1]), _np.complex64)
    for i, f in enumerate(freqs):
        s = n_cycles / (2 * _np.pi * f)
        tt = t[_np.abs(t) <= 4 * s]
        w = _np.exp(2j * _np.pi * f * tt) * _np.exp(-tt ** 2 / (2 * s ** 2))
        w = w / _np.sqrt(_np.sum(_np.abs(w) ** 2))
        W = _np.fft.fft(w, n=nfft)
        y = _np.fft.ifft(X * W[:, None], axis=0)
        k0 = len(tt) // 2
        out[i] = y[k0:k0 + T].astype(_np.complex64)
    return out


def rate_autocorr(x, max_lag):
    """[2026-11-12, PREREG_LONGDELAY_OSC_20261112; no population-rate autocorrelation existed in this file] Trial-pooled
    autocorrelation of x (T, trials), mean removed per trial, normalised to lag 0; returns lags 0..max_lag (substeps) and acf.
    Numerator and denominator are summed over trials (not an average of per-trial ratios)."""
    import numpy as _np
    x = _np.asarray(x, dtype=_np.float64)
    x = x - x.mean(0, keepdims=True)
    T = x.shape[0]
    nfft = int(2 ** _np.ceil(_np.log2(2 * T)))
    X = _np.fft.rfft(x, n=nfft, axis=0)
    ac = _np.fft.irfft(X * _np.conj(X), n=nfft, axis=0)[:max_lag + 1].sum(1)
    ac = ac / (T - _np.arange(max_lag + 1))              # unbiased per lag
    return _np.arange(max_lag + 1), ac / ac[0]


def spike_acg(s, max_lag):
    """[2026-11-12, PREREG_LONGDELAY_OSC_20261112; no spike-train autocorrelogram existed in this file] Autocorrelogram of
    binary spike trains s (T, trials, cells) pooled over trials and cells: ratio of the observed spike-pair rate at lag l to
    the rate expected for independent spikes at the same mean rate (1 = Poisson, <1 refractory dip, >1 clustering, a
    periodic modulation shows as a ripple). Lag 0 excluded (returned as NaN). Returns lags 1..max_lag (substeps) and ratio."""
    import numpy as _np
    s = _np.asarray(s, dtype=_np.float32)
    T = s.shape[0]
    s2 = s.reshape(T, -1)
    nfft = int(2 ** _np.ceil(_np.log2(2 * T)))
    X = _np.fft.rfft(s2, n=nfft, axis=0)
    ac = _np.fft.irfft(X * _np.conj(X), n=nfft, axis=0)[:max_lag + 1].sum(1)     # sum of s[t] s[t+l] over t, trials, cells
    npair = (T - _np.arange(max_lag + 1)) * s2.shape[1]
    rate = s2.mean()
    out = ac / npair / (rate * rate + 1e-30)
    return _np.arange(1, max_lag + 1), out[1:]


# ---------------------------------------------------------------------------------------------------------------------------------
# [2026-11-15] Schmitt 2017 Fig 3b/c/d analogues (numbers only). Granger causal density of spike trains and the spike transfer function.
# ---------------------------------------------------------------------------------------------------------------------------------
def granger_causal_density(X, max_order=10, order=None, ridge=1e-9):
    """Conditional Wiener-Granger causal density of a session of continuous signals, after Schmitt et al. 2017 Methods p.16 (MVGC, Barnett and Seth 2014).
    X [n_vars, T, n_seg]: each variable is one neuron's smoothed spike signal, each of n_seg segments is one 500 ms stretch. Per segment and variable the mean is
    removed and the signal divided by its standard deviation (variables with zero variance in a segment are left at zero; callers pick active neurons).
    One VAR(p) is fitted to the whole session by least squares pooled over segments (no sample crosses a segment boundary). p = `order`, or, when None, the p in
    1..max_order that minimises the Bayesian information criterion ln det(S_p) + n^2 p ln(N) / N on a common sample set.
    Conditional causality j -> i given the rest: F = ln(res_var_reduced_i / res_var_full_i), the reduced model being the VAR of equation i without the lags of j
    (equation-wise least squares is the same model as the reduced VAR for the single-target variance). Causal density = mean of F over all n(n-1) ordered pairs.
    The Gram matrix is built once, so every reduced fit is a small linear solve. Stationarity: returns the spectral radius of the full model companion matrix.
    Returns dict(density, order, F [n, n] (F[i, j] = j -> i), spectral_radius, n_vars, n_samples)."""
    X = np.asarray(X, dtype=np.float64)
    n, T, S = X.shape
    X = X - X.mean(axis=1, keepdims=True)
    sd = X.std(axis=1, keepdims=True)
    X = np.where(sd > 1e-12, X / np.where(sd > 1e-12, sd, 1.0), 0.0)
    P = int(order) if order is not None else int(max_order)

    def _design(p, t0):
        Y = X[:, t0:, :].reshape(n, -1)                                           # [n, S*(T-t0)] targets, same samples for every p
        D = np.concatenate([np.concatenate([X[:, t0 - k:T - k, :].reshape(n, -1) for k in range(1, p + 1)], axis=0)], axis=0)  # [n*p, N], row = lag-major
        return Y, D
    t0 = P
    Y, D = _design(P, t0)
    N = Y.shape[1]
    if order is None:
        best = None
        for p in range(1, P + 1):
            Dp = D[:n * p]
            G = Dp @ Dp.T + ridge * N * np.eye(n * p)
            B = np.linalg.solve(G, Dp @ Y.T)                                        # [n*p, n]
            R = Y - B.T @ Dp
            S_ = (R @ R.T) / N
            sign, ld = np.linalg.slogdet(S_ + 1e-12 * np.eye(n))
            bic = ld + (n * n * p) * np.log(N) / N
            if best is None or bic < best[0]:
                best = (bic, p)
        p = best[1]
    else:
        p = P
    Dp = D[:n * p]
    G = Dp @ Dp.T + ridge * N * np.eye(n * p)
    C = Dp @ Y.T                                                                    # [n*p, n]
    yy = (Y * Y).sum(axis=1)                                                        # [n]
    full_b = np.linalg.solve(G, C)
    rv_full = (yy - (full_b * C).sum(axis=0)) / N
    lagrow = np.arange(n * p) % n                                                    # variable index of each regressor row
    F = np.zeros((n, n))
    for j in range(n):
        keep = np.where(lagrow != j)[0]
        Gs = G[np.ix_(keep, keep)]
        for i in range(n):
            if i == j:
                continue
            Ci = C[keep, i]
            bi = np.linalg.solve(Gs, Ci)
            rv_red = (yy[i] - bi @ Ci) / N
            F[i, j] = np.log(max(rv_red, 1e-30) / max(rv_full[i], 1e-30))
    off = ~np.eye(n, dtype=bool)
    comp = np.zeros((n * p, n * p)); comp[:n, :] = full_b.T
    if p > 1:
        comp[n:, :-n] = np.eye(n * (p - 1))
    rad = float(np.max(np.abs(np.linalg.eigvals(comp))))
    return dict(density=float(F[off].mean()), order=int(p), F=F, spectral_radius=rad, n_vars=int(n), n_samples=int(N))


def smoothed_spike_signal(spk, bin_substeps=1, fwhm_ms=5.0, substep_ms=2.0):
    """Schmitt 2017 Methods p.16 preprocessing: binned spike train convolved with a Gaussian of full width at half maximum `fwhm_ms` (mirrored edges). spk [T, ...] counts per substep (2 ms). Returns float array, same shape."""
    from scipy.ndimage import gaussian_filter1d
    sig = fwhm_ms / 2.3548 / (substep_ms * bin_substeps)
    return gaussian_filter1d(np.asarray(spk, dtype=np.float64), sigma=sig, axis=0, mode="nearest")


def spike_transfer_function(pre, post, lags=(1, 2, 3, 4, 5), block=5):
    """Spike transfer from `pre` to `post` units: excess spikes of the postsynaptic unit per presynaptic spike at short latency (Schmitt 2017 Methods p.15 'spike probability':
    jitter-corrected cross-correlogram peak divided by the number of presynaptic spikes). pre [T, N, A], post [T, N, B] spike counts per 2 ms bin (time x trials x units).
    Uses md_pfc_ccg_excess (block-jitter expectation, block 5 bins = 10 ms) summed over `lags` (bins; > 0 = post follows pre; default 2-10 ms). Returns dict(tf [A, B] =
    (C - E) / n_pre_spikes per pair, tf_mean = mean over pairs with at least 20 presynaptic spikes, C, E, n_pre). The population value is (sum C - sum E) / sum n_pre."""
    C, E = md_pfc_ccg_excess(pre, post, lags, block=block, mode="pair")
    npre = np.asarray(pre, dtype=np.float64).sum(axis=(0, 1))                          # [A]
    tf = (C - E) / np.maximum(npre[:, None], 1.0)
    ok = (npre >= 20)
    return dict(tf=tf, tf_mean=float(tf[ok].mean()) if ok.any() else float("nan"), tf_pooled=float((C[ok] - E[ok]).sum() / max(npre[ok].sum() * post.shape[2], 1.0)) if ok.any() else float("nan"), C=C, E=E, n_pre=npre)


def granger_selftest(seed=0):
    """Planted-effect check: 4 AR(1) variables, x0 drives x1 with coefficient 0.5, no other coupling. Conditional F[1, 0] must be near .5 ln(1 + ...) > 0.1 and every other F near 0."""
    rng = np.random.default_rng(seed); n, T, S = 4, 250, 60
    X = np.zeros((n, T, S)); e = rng.normal(size=(n, T, S))
    for t in range(1, T):
        X[:, t] = 0.4 * X[:, t - 1] + e[:, t]
        X[1, t] += 0.5 * X[0, t - 1]
    r = granger_causal_density(X, max_order=5)
    F = r["F"].copy(); fd = F[1, 0]; np.fill_diagonal(F, 0); F[1, 0] = 0
    assert fd > 0.1 and np.abs(F).max() < 0.02, (fd, np.abs(F).max())
    return dict(driven=float(fd), others_max=float(np.abs(F).max()), order=r["order"], radius=r["spectral_radius"])


# ---- [2026-11-16] MOVING-WINDOW CANDIDATE MEASURE LIBRARY (PREREG_READ_MOVING_WINDOW_BEST_MEASURES_20261116). Two contacts, one window, no use of trial timing. FIRST READ. ----
MW_BANDS = (("delta", 1.0, 4.0), ("theta", 4.0, 8.0), ("alpha", 8.0, 13.0), ("beta", 13.0, 30.0), ("gamma", 30.0, 60.0), ("hgamma", 60.0, 100.0))
MW_TOTAL = (1.0, 100.0)


def spectral_entropy(f, P, lo=1.0, hi=100.0):
    """Normalised Shannon entropy (0 to 1) of the PSD over [lo, hi): 1 = flat, 0 = one bin."""
    s = (f >= lo) & (f < hi); p = np.asarray(P, float)[s]; p = p / max(p.sum(), 1e-300); p = p[p > 0]
    return float(-(p * np.log(p)).sum() / np.log(max(s.sum(), 2)))


def spectral_peak_centroid(f, P, lo=1.0, hi=100.0):
    """(peak frequency Hz, power-weighted centroid Hz) of the PSD over [lo, hi)."""
    s = (f >= lo) & (f < hi); ff = np.asarray(f, float)[s]; p = np.asarray(P, float)[s]
    return float(ff[np.argmax(p)]), float((ff * p).sum() / max(p.sum(), 1e-300))


def envelope_cv_burst(env):
    """Amplitude-envelope CV and burstiness along the last axis: (std/mean, fraction of samples above mean + 1 sd). env [..., T]."""
    m = env.mean(-1); s = env.std(-1)
    return s / (m + 1e-30), (env > (m + s)[..., None]).mean(-1)


def band_plv_envcorr(xa, xb, fs, lo, hi):
    """Two-contact coherence of one band for trial arrays [n, T]: filters both, returns (phase-locking value, envelope correlation) PER WINDOW row is the caller's job; here returns the analytic signals' phase-difference phasors and envelopes [n, T] for slicing."""
    from scipy.signal import hilbert
    A = hilbert(_v2_band_filter(xa - xa.mean(1, keepdims=True), lo, hi, fs), axis=1); B = hilbert(_v2_band_filter(xb - xb.mean(1, keepdims=True), lo, hi, fs), axis=1)
    return np.exp(1j * (np.angle(A) - np.angle(B))), np.abs(A), np.abs(B)


def _v2_band_filter_last(x, lo, hi, fs):
    """Zero-phase 3rd-order band-pass along the LAST axis (same filter as _v2_band_filter, which filters axis 1)."""
    from scipy.signal import butter, sosfiltfilt
    return sosfiltfilt(butter(3, [lo / (fs / 2.0), hi / (fs / 2.0)], btype="band", output="sos"), x, axis=-1)


def mw_window_features(P, M, W, step, fs=500.0, winfilt=False, coupling_only=False, bands_only=False):
    """Candidate measure bank. P, M: [n_trials, T] PFC and MD field contacts (whole trials, no epoch used). Slides windows of W samples every `step` samples inside each trial (windows never cross a trial seam).
    Returns (names, F [n_trials, n_windows, n_feat], starts). Spectral measures reuse interp_welch_psd / band_powers / aperiodic_slope. Absolute amplitude is never a feature (shares, log ratios, correlations, phases only).
    winfilt (18 Nov 2026, PREREG_FIG3_READ_WINDOW_LENGTH_20261118): default False keeps every value unchanged (band filters for PLV, envelope correlation and PAC are applied to the whole trial and then sliced, so a window's value uses samples outside it). True filters each window on its own samples only (zero-phase 3rd-order band-pass inside the window), the strict window measure. coupling_only=True (also 18 Nov) returns only the two-contact columns (PxM_*, PAC_*) and skips the per-site spectral block, for building a coupling-only archive cheaply.
    bands_only=True (19 Nov 2026, Fig 4 windowed loop read, plan 14.39) returns only the single-site band shares and log band-power ratios (<c>_share_*, <c>_lr_*; 26 columns per site) computed by exactly the same code as in the full bank, so they are bit-identical to those columns of the full call, and skips every other column; each value uses only its own window's samples. M may be None (PFC-only read). Default False keeps every value unchanged."""
    if bands_only:
        if coupling_only:
            raise ValueError("mw_window_features: bands_only and coupling_only are exclusive")
        n, T = P.shape; st = list(range(0, T - W + 1, step)); eps = 1e-30; nb = len(MW_BANDS); bnm = [k for k, _, _ in MW_BANDS]
        bands = {**{k: (lo, hi) for k, lo, hi in MW_BANDS}, "slow": (1.0, 8.0)}; blank = np.zeros(W, bool)
        sig = {"P": P.astype(float)}
        if M is not None:
            sig["M"] = M.astype(float)
        names = []; out = []
        for i in range(n):
            for a in st:
                sl = slice(a, a + W); v = {}
                for c in sig:
                    x = sig[c][i, sl]; f, Pw = interp_welch_psd(x, blank, fs=fs)
                    bp = band_powers(f, Pw, bands=bands, total=MW_TOTAL)["rel"]
                    for k in bnm + ["slow"]: v["%s_share_%s" % (c, k)] = bp[k]
                    for u in range(nb):
                        for w_ in range(u + 1, nb): v["%s_lr_%s/%s" % (c, bnm[w_], bnm[u])] = np.log((bp[bnm[w_]] + eps) / (bp[bnm[u]] + eps))
                    for k in ("alpha", "beta", "gamma", "hgamma"): v["%s_lr_slow/%s" % (c, k)] = np.log((bp["slow"] + eps) / (bp[k] + eps))
                if not names: names = list(v)
                out.append([v[k] for k in names])
        F = np.nan_to_num(np.array(out, float).reshape(n, len(st), len(names)), nan=0.0, posinf=0.0, neginf=0.0)
        return names, F, np.array(st)
    from scipy.signal import hilbert
    from scipy.stats import skew, kurtosis
    n, T = P.shape; st = list(range(0, T - W + 1, step)); eps = 1e-30; nb = len(MW_BANDS); bd = {k: (lo, hi) for k, lo, hi in MW_BANDS}; bd["slow"] = (1.0, 8.0); bnm = [k for k, _, _ in MW_BANDS]
    blank = np.zeros(W, bool); names = []; cols = []
    env_b = {}; ph = {}; sig = {"P": P.astype(float), "M": M.astype(float)}
    for c, x in sig.items():
        for b in ("beta", "gamma"):
            env_b[(c, b)] = np.abs(hilbert(_v2_band_filter(x - x.mean(1, keepdims=True), bd[b][0], bd[b][1], fs), axis=1))
        for b in ("theta", "gamma"):
            ph[(c, b)] = _v2_band_filter(x - x.mean(1, keepdims=True), bd[b][0], bd[b][1], fs)
    cross = {b: band_plv_envcorr(sig["P"], sig["M"], fs, bd[b][0], bd[b][1]) for b in ("theta", "alpha", "beta", "gamma")}
    if winfilt:
        WIN = {c: np.stack([x[:, a:a + W] for a in st], 1) for c, x in sig.items()}   # [n, n_windows, W]
        _wbf = lambda x, lo, hi: _v2_band_filter_last(x - x.mean(-1, keepdims=True), lo, hi, fs)
        cross = {}
        for b in ("theta", "alpha", "beta", "gamma"):
            A_ = hilbert(_wbf(WIN["P"], *bd[b]), axis=-1); B_ = hilbert(_wbf(WIN["M"], *bd[b]), axis=-1); cross[b] = (np.exp(1j * (np.angle(A_) - np.angle(B_))), np.abs(A_), np.abs(B_))
        ph = {(c, b): _wbf(WIN[c], *bd[b]) for c in ("P", "M") for b in ("theta", "gamma")}
    gw = (lambda arr, i, j, sl: arr[i, j]) if winfilt else (lambda arr, i, j, sl: arr[i, sl])
    rows = np.zeros((n, len(st), 0)); out = []
    for i in range(n):
        for j, a in enumerate(st):
            sl = slice(a, a + W); v = {}
            sh = {}
            for c in (() if coupling_only else ("P", "M")):
                x = sig[c][i, sl]; xs = x - x.mean(); f, Pw = interp_welch_psd(x, blank, fs=fs)
                bp = band_powers(f, Pw, bands={**{k: (lo, hi) for k, lo, hi in MW_BANDS}, "slow": bd["slow"]}, total=MW_TOTAL)["rel"]; sh[c] = bp
                for k in bnm + ["slow"]: v["%s_share_%s" % (c, k)] = bp[k]
                for u in range(nb):
                    for w_ in range(u + 1, nb): v["%s_lr_%s/%s" % (c, bnm[w_], bnm[u])] = np.log((bp[bnm[w_]] + eps) / (bp[bnm[u]] + eps))
                for k in ("alpha", "beta", "gamma", "hgamma"): v["%s_lr_slow/%s" % (c, k)] = np.log((bp["slow"] + eps) / (bp[k] + eps))
                v["%s_slope" % c] = aperiodic_slope(f, Pw, 2.0, 40.0); v["%s_entropy" % c] = spectral_entropy(f, Pw); v["%s_peakf" % c], v["%s_centroid" % c] = spectral_peak_centroid(f, Pw)
                for b in ("beta", "gamma"): e = env_b[(c, b)][i, sl]; v["%s_env_cv_%s" % (c, b)], v["%s_burst_%s" % (c, b)] = envelope_cv_burst(e)
                v["%s_cv" % c] = xs.std() / (abs(x.mean()) + eps); v["%s_dcfrac" % c] = abs(x.mean()) / (np.sqrt((x ** 2).mean()) + eps); v["%s_skew" % c] = skew(x); v["%s_kurt" % c] = kurtosis(x)
                v["%s_late/early" % c] = np.abs(x[W // 2:]).mean() / (np.abs(x[:W // 2]).mean() + eps)
            for k in ([] if coupling_only else bnm + ["slow"]): v["PxM_lr_share_%s" % k] = np.log((sh["P"][k] + eps) / (sh["M"][k] + eps))
            xp = sig["P"][i, sl] - sig["P"][i, sl].mean(); xm = sig["M"][i, sl] - sig["M"][i, sl].mean(); den = np.sqrt((xp ** 2).sum() * (xm ** 2).sum()) + eps
            v["PxM_lr_rms"] = np.log((np.sqrt((xp ** 2).mean()) + eps) / (np.sqrt((xm ** 2).mean()) + eps)); v["PxM_corr0"] = float((xp * xm).sum() / den)
            cc = np.fft.irfft(np.conj(np.fft.rfft(xp, 2 * W)) * np.fft.rfft(xm, 2 * W))[:2 * W]; lg = np.r_[np.arange(0, 26), np.arange(-25, 0)]; jj = np.argmax(np.abs(cc[lg])); v["PxM_lag_ms"] = 1000.0 * lg[jj] / fs; v["PxM_lag_peak"] = float(cc[lg][jj] / den)
            for b, (ph_, ea, eb) in cross.items():
                v["PxM_plv_%s" % b] = abs(gw(ph_, i, j, sl).mean()); v["PxM_envcorr_%s" % b] = float(np.corrcoef(gw(ea, i, j, sl), gw(eb, i, j, sl))[0, 1])
            for (cp, ca) in (("P", "P"), ("M", "M"), ("P", "M"), ("M", "P")):
                phs = np.angle(hilbert(gw(ph[(cp, "theta")], i, j, sl))); am = np.abs(hilbert(gw(ph[(ca, "gamma")], i, j, sl))); bi = np.clip(((phs + np.pi) / (2 * np.pi) * 6).astype(int), 0, 5)
                v["PAC_%s_theta_to_%s_gamma" % (cp, ca)] = tort_mi(np.bincount(bi, am, 6), np.bincount(bi, minlength=6).astype(float))
            if not names: names = list(v)
            out.append([v[k] for k in names])
    F = np.nan_to_num(np.array(out, float).reshape(n, len(st), len(names)), nan=0.0, posinf=0.0, neginf=0.0)
    return names, F, np.array(st)


# ---- 17 Nov 2026 (PREREG_FIG4_MD1_MD2_NATURAL_TIMING_20261117): causal PFC-field states and the held-out best/worst-bin fold of a ratio -----------------------------
def causal_detrend(x, fs=500.0, tau_ms=250.0):
    """x minus a forward-only exponential moving average (time constant tau_ms), along the last axis; initialised at the first sample."""
    from scipy.signal import lfilter
    x = np.asarray(x, float); a = 1.0 - np.exp(-1000.0 / (fs * tau_ms)); x0 = x[..., :1]
    ema = lfilter([a], [1.0, -(1.0 - a)], x - x0, axis=-1) + x0
    return x - ema


def causal_band_analytic(x, fs, lo, hi, tau_ms=250.0):
    """Forward-only band phase and amplitude of x (last axis) in [lo, hi] Hz: causal detrend, complex demodulation at the band centre, 2nd-order Butterworth low-pass at half the band width (sosfilt, no filtfilt, no Hilbert).
    Returns (phase in radians, amplitude). The low-pass adds a fixed group delay at the band centre, the same for any signal passed through it."""
    from scipy.signal import butter, sosfilt
    x = causal_detrend(x, fs, tau_ms); n = x.shape[-1]; fc = 0.5 * (lo + hi); t = np.arange(n) / fs
    car = np.exp(-2j * np.pi * fc * t); sos = butter(2, (hi - lo) / 2.0 / (fs / 2.0), btype="low", output="sos")
    zr = sosfilt(sos, x * car.real, axis=-1); zi = sosfilt(sos, x * car.imag, axis=-1); z = zr + 1j * zi
    return np.mod(np.angle(z) + 2 * np.pi * fc * t, 2 * np.pi), 2.0 * np.abs(z)


def causal_power(x, n, fs=500.0, tau_ms=250.0):
    """Causal sliding mean power of the causally detrended signal over the last n samples (shorter at the start), along the last axis."""
    xd = causal_detrend(x, fs, tau_ms) ** 2; c = np.cumsum(xd, axis=-1); out = c.copy(); out[..., n:] = c[..., n:] - c[..., :-n]
    cnt = np.minimum(np.arange(1, xd.shape[-1] + 1), n)
    return out / cnt


def heldout_bin_fold(bins, num, den, nbin, half, min_n=300):
    """Held-out best/worst-bin fold of ratio = sum(num)/sum(den) per bin. bins [n] int (negative = ignored), num and den [n] float, half [n] bool (True = second half of the trials).
    In each half the best and worst bin are chosen; the fold ratio(best)/ratio(worst) is evaluated in the other half with those bins. Returns (stat = min of the two held-out folds, per-direction folds, chosen bins).
    Bins with fewer than min_n samples in either half are not eligible. Returns (nan, ...) if fewer than two bins are eligible."""
    bins = np.asarray(bins); ok = bins >= 0; res = []; ch = []
    nn = np.array([[np.sum((bins == b) & (half == h)) for b in range(nbin)] for h in (False, True)])
    elig = [b for b in range(nbin) if nn[0, b] >= min_n and nn[1, b] >= min_n]
    if len(elig) < 2:
        return np.nan, (np.nan, np.nan), None
    S = np.zeros((2, nbin)); D = np.zeros((2, nbin))
    for h in (0, 1):
        m = ok & (half == bool(h)); S[h] = np.bincount(bins[m], num[m], nbin); D[h] = np.bincount(bins[m], den[m], nbin)
    R = S / np.maximum(D, 1e-30)
    for h in (0, 1):
        r = np.array([R[h, b] for b in elig]); best, worst = elig[int(np.argmax(r))], elig[int(np.argmin(r))]; o = 1 - h
        res.append(R[o, best] / max(R[o, worst], 1e-30)); ch.append((best, worst))
    return float(min(res)), (float(res[0]), float(res[1])), ch


def natural_timing_selftest(seed=0):
    """Planted-signal check: (1) a 10 Hz sinusoid in noise gives a stable causal phase (circular SD small after 300 ms) and the matching band has more amplitude than a distant band; (2) a ratio planted to be 2 at one phase bin and 1 elsewhere
    gives a held-out fold near 2 and no fold (near 1) after the phase is taken from another trial."""
    rng = np.random.RandomState(seed); fs = 500.0; n = 820; nt = 256; t = np.arange(n) / fs
    ph0 = rng.uniform(0, 2 * np.pi, (nt, 1)); x = 100 + 5 * np.sin(2 * np.pi * 10 * t + ph0) + rng.randn(nt, n)
    ph, am = causal_band_analytic(x, fs, 8, 13); true = np.mod(2 * np.pi * 10 * t + ph0 - np.pi / 2, 2 * np.pi)   # sin = cos shifted by -pi/2; offset between true and estimate must be a constant
    d = np.angle(np.exp(1j * (ph - true))[:, 300:]); R = abs(np.exp(1j * d).mean()); amo = causal_band_analytic(x, fs, 30, 80)[1][:, 300:].mean()
    ok1 = bool(R > 0.9 and am[:, 300:].mean() > 3 * amo)
    ph2 = causal_band_analytic(x, fs, 8, 13)[0]; b = np.minimum((ph2 / (2 * np.pi) * 8).astype(int), 7)
    den = np.ones_like(x); num = np.where(b == 3, 2.0, 1.0) + 0.05 * rng.randn(*x.shape); half = np.repeat(np.arange(nt) >= nt // 2, n)
    f_true = heldout_bin_fold(b[:, 100:].ravel(), num[:, 100:].ravel(), den[:, 100:].ravel(), 8, half.reshape(nt, n)[:, 100:].ravel())[0]
    perm = rng.permutation(nt); f_null = heldout_bin_fold(b[perm][:, 100:].ravel(), num[:, 100:].ravel(), den[:, 100:].ravel(), 8, half.reshape(nt, n)[:, 100:].ravel())[0]
    ok2 = bool(1.7 < f_true < 2.3 and f_null < 1.2)
    print("natural_timing_selftest: phase locking R=%.3f (need >0.9), band amplitude ratio %.1f (need >3) -> %s; planted fold %.2f (need 1.7-2.3), shuffled fold %.2f (need <1.2) -> %s" % (R, am[:, 300:].mean() / amo, ok1, f_true, f_null, ok2))
    return ok1 and ok2


# ---- [2026-11-17] PFC RHYTHM PHASE STABILITY (PREREG_FIG4_PFC_RHYTHM_PHASE_STABILITY_20261117). One PFC contact, no epoch, causal phase forecast. FIRST READ. ----
def _rps_forecast(x, f0, fs, hs, truth_phase, seed_gate=True):
    """Causal complex demodulation of x [n, T] at f0 (one-pole exponential, tau0 = 1.5/f0 s) and forecast error against
    truth_phase [n, T]. Returns {h_samples: (R_all, R_gated, jitter_ms_gated)}."""
    from scipy.signal import lfilter
    n, T = x.shape; tau0 = 1.5 / f0; a = np.exp(-1.0 / (tau0 * fs)); w = 2 * np.pi * f0 / fs; k = np.arange(T)
    y = (x - x.mean(1, keepdims=True)) * np.exp(-1j * w * k)
    s = lfilter([1 - a], [1, -a], y, axis=1); th = w * k + np.angle(s); amp = np.abs(s)
    t0 = int(2 * tau0 * fs); out = {}
    for h in hs:
        t1 = T - h - int(0.15 * fs)
        if t1 <= t0 + 10:
            out[h] = (float("nan"), float("nan"), float("nan")); continue
        e = np.exp(1j * (th[:, t0:t1] + w * h - truth_phase[:, t0 + h:t1 + h])); am = amp[:, t0:t1]
        g = am >= np.median(am)
        Ra = float(np.abs(e.mean())); Rg = float(np.abs(e[g].mean()))
        jit = float(np.sqrt(-2 * np.log(max(Rg, 1e-9))) / (2 * np.pi * f0) * 1000.0)
        out[h] = (Ra, Rg, jit)
    return out


def pfc_rhythm_phase_stability(P, fs=500.0, blank_modes=((20.0, 4.0), (125.0, 4.0)), n_null=64, seed=0):
    """Does one PFC contact carry a rhythm stable enough to trigger pulses on its phase? P [n_trials, T] (no epoch used).
    Own-recording only: f0 = peak of the aperiodic-corrected mean PSD (2-40 Hz). Returns a flat dict: f0, prominence,
    raw peak, MW band shares, aperiodic slope, and for horizons q (quarter cycle), c (one cycle), m (50 ms) the causal
    forecast R (all times / amplitude-gated), jitter ms, the power-law-null R, and the same under linear-gap blanking
    modes (pulse_hz, blank_ms). Also ITC (trial-locked, uses trial timing: diagnostic only)."""
    from scipy.signal import sosfiltfilt, butter, hilbert
    P = np.asarray(P, float); n, T = P.shape; no_blank = np.zeros(T, bool); res = {}
    # AMENDMENT 1 (17 Nov, after a one-state test on s1001 healthy showed the whole-trial spectrum is dominated by a 1-3 Hz trial transient):
    # PSD from 400 ms Hann windows (nperseg 200, step 20 samples) averaged over windows and trials, as for the P_* window measures;
    # f0 = argmax of the mean PSD in 3-40 Hz with parabolic refinement; aperiodic line fitted in log-log over 2-60 Hz excluding +-30 percent of f0.
    Pm = None
    for i in range(n):
        f, Pw = interp_welch_psd(P[i], no_blank, fs=fs, nperseg=200, noverlap=180)
        Pm = Pw if Pm is None else Pm + Pw
    Pm = Pm / n
    s = (f >= 3.0) & (f <= 40.0); idx = np.nonzero(s)[0]; j = idx[int(np.argmax(Pm[s]))]
    f0 = float(f[j])
    if 0 < j < len(f) - 1 and Pm[j - 1] > 0 and Pm[j + 1] > 0:
        l0, l1, l2 = np.log(Pm[j - 1]), np.log(Pm[j]), np.log(Pm[j + 1]); dd = l0 - 2 * l1 + l2
        if dd < 0: f0 = float(np.clip(f[j] + 0.5 * (l0 - l2) / dd * (f[1] - f[0]), f[j] - (f[1] - f[0]) / 2, f[j] + (f[1] - f[0]) / 2))
    fit = (f >= 2.0) & (f <= 60.0) & ((f < 0.7 * f0) | (f > 1.3 * f0)) & (Pm > 0)
    cf = np.polyfit(np.log10(f[fit]), np.log10(Pm[fit]), 1); slope = float(cf[0])
    pk = np.abs(f - f0) <= max(0.2 * f0, 1.5 * (f[1] - f[0]))
    res.update(f0=f0, prominence_log10=float(np.log10(Pm[pk].max()) - np.polyval(cf, np.log10(f[pk][np.argmax(Pm[pk])]))), aperiodic_slope=slope,
               peak_raw_1_100=float(spectral_peak_centroid(f, Pm)[0]))
    bp = band_powers(f, Pm, bands={k_: (lo, hi) for k_, lo, hi in MW_BANDS}, total=MW_TOTAL)["rel"]
    res.update({"share_" + k_: float(v) for k_, v in bp.items()})
    res["share_f0_pm30"] = float(Pm[(f >= 0.7 * f0) & (f <= 1.3 * f0)].sum() / Pm[(f >= MW_TOTAL[0]) & (f < MW_TOTAL[1])].sum())
    sos = butter(2, [0.7 * f0, min(1.3 * f0, 0.45 * fs)], btype="band", fs=fs, output="sos")
    phi = np.angle(hilbert(sosfiltfilt(sos, P - P.mean(1, keepdims=True), axis=1), axis=1))
    hs = {"q": max(1, int(round(0.25 / f0 * fs))), "c": max(1, int(round(1.0 / f0 * fs))), "m": int(round(0.05 * fs))}
    base = _rps_forecast(P, f0, fs, list(hs.values()), phi)
    for nm, h in hs.items():
        res["R_all_" + nm], res["R_gate_" + nm], res["jit_ms_" + nm] = base[h]
    rng = np.random.RandomState(seed); fr = np.fft.rfftfreq(T, 1.0 / fs); amp = np.zeros_like(fr); amp[1:] = fr[1:] ** (slope / 2.0)
    Z = (rng.randn(n_null, fr.size) + 1j * rng.randn(n_null, fr.size)) * amp; Z[:, 0] = 0
    N = np.fft.irfft(Z, n=T, axis=1); phn = np.angle(hilbert(sosfiltfilt(sos, N, axis=1), axis=1))
    nul = _rps_forecast(N, f0, fs, list(hs.values()), phn)
    for nm, h in hs.items():
        res["Rnull_gate_" + nm] = nul[h][1]
    for hz, bms in blank_modes:
        per = max(2, int(round(fs / hz))); nb = max(1, int(round(bms * fs / 1000.0))); X = P.copy()
        for i in range(n):
            m = np.zeros(T, bool); off = rng.randint(per)
            for a0 in range(off, T, per):
                m[a0:a0 + nb] = True
            X[i] = gapfill_linear(P[i], m)
        bl = _rps_forecast(X, f0, fs, list(hs.values()), phi); tag = "b%d" % int(hz)
        res[tag + "_frac"] = float(nb / per)
        for nm, h in hs.items():
            res["R_gate_%s_%s" % (nm, tag)] = bl[h][1]
    t0 = int(2 * 1.5 / f0 * fs); sl = slice(max(t0, 420), 720)
    res["itc_delay"] = float(np.abs(np.exp(1j * phi[:, sl]).mean(0)).mean()); res["itc_all"] = float(np.abs(np.exp(1j * phi[:, t0:T - 40]).mean(0)).mean())
    return res


# ---- 17 Nov 2026 (PREREG_FIG3_READ_NOISE_AC_COUPLED_20261117): AC coupling of a recorded contact -------------------------------------------------------------
def ac_couple(x, fs=500.0, fc=1.0, order=2, mode="trial", discard=100):
    """Causal AC-coupling (Butterworth high-pass, sosfilt, forward only, no filtfilt) of epochs x [n_trials, T] along the last axis, as a real recording amplifier does: it removes the DC level and very slow drift.
    The filter state starts at the steady state of the first sample (so a constant offset gives no start-up ring); mode 'trial' filters each trial from its own first sample, mode 'concat' filters the trials concatenated in order
    (one continuous record) with the state carried across the trial seams. The first `discard` samples of every trial (100 samples = 200 ms at 500 Hz) are then dropped. Returns [n_trials, T - discard]."""
    from scipy.signal import butter, sosfilt, sosfilt_zi
    x = np.asarray(x, float); sos = butter(int(order), fc / (fs / 2.0), btype="high", output="sos"); zi0 = sosfilt_zi(sos)
    if mode == "trial":
        y, _ = sosfilt(sos, x, axis=-1, zi=zi0[:, None, :] * x[None, :, :1])
    elif mode == "concat":
        v = x.reshape(-1); y = sosfilt(sos, v, zi=zi0 * v[0])[0].reshape(x.shape)
    else:
        raise ValueError("mode must be 'trial' or 'concat'")
    return y[:, int(discard):]
