"""Shared utilities for mechanism-illustration figures.

CCGs are reported as cross-products of population-averaged spike rates, with
trial-shuffled baselines for surrogate testing. Auto-caption produces text
summaries from actual CCG stats so figures never visually claim more than
the data show.

STYLE SYSTEM — ALL FIGURE SCRIPTS MUST CALL apply_pfcmd_style() FIRST:
    from figure_helpers import apply_pfcmd_style
    apply_pfcmd_style()

Then use retro_ax(ax) per axis, panel_label(ax, 'A') for letters,
hatch_region() / shade_epoch() for fills, and CMAPS / PAL for colors.
"""
import os, glob, sys
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from scipy.signal import butter, filtfilt, hilbert

# ============================================================================
# STALE-NUMBER / STALE-SOURCE GUARDS  (added 2026-07-22, silent-failure audit)
# ============================================================================
# Two landmine classes this project has actually been bitten by:
#   (1) a renderer that embeds MEASURED scientific values as python literals, so
#       it keeps drawing the old numbers forever after the models change, and
#       nothing errors;
#   (2) a renderer that reads a data file the COLLECTOR no longer writes, so a
#       re-collect leaves the figure silently frozen at the previous run.
# Both fail silently, which is worse than crashing. These two helpers make them
# LOUD without changing what any panel shows.

def warn_hardcoded(script, values, source, why=''):
    """Print an unmissable stderr banner naming baked-in scientific constants.

    script : __file__ of the caller
    values : dict {name: short description} of the hardcoded tables
    source : provenance string (which run/date the numbers came from)
    why    : optional note on why they are not read from JSON
    """
    name = os.path.basename(str(script))
    bar = '!' * 78
    lines = [bar,
             f'!! HARDCODED SCIENTIFIC NUMBERS IN {name}',
             f'!! provenance: {source}',
             '!! These are python literals, NOT read from any JSON/NPZ. They will NOT',
             '!! update when the canonical models change. Verify before citing.']
    for k, v in values.items():
        lines.append(f'!!   - {k}: {v}')
    if why:
        lines.append(f'!! note: {why}')
    lines.append(bar)
    txt = '\n'.join(lines)
    try:
        print(txt, file=sys.stderr, flush=True)
    except UnicodeEncodeError:
        print(txt.encode('ascii', 'replace').decode('ascii'), file=sys.stderr, flush=True)
    return txt


def warn_if_stale_source(read_path, candidates, label=''):
    """Warn loudly if a NEWER sibling data file exists than the one being read.

    read_path  : the file the renderer actually loads
    candidates : iterable of other paths that a collector may now write instead
    Returns the list of newer paths found (empty = clean).
    """
    read_path = str(read_path)
    newer = []
    if not os.path.isfile(read_path):
        return newer
    t_read = os.path.getmtime(read_path)
    for c in candidates:
        c = str(c)
        if os.path.isfile(c) and os.path.getmtime(c) > t_read:
            newer.append(c)
    if newer:
        import datetime as _dt
        _f = lambda p: _dt.datetime.fromtimestamp(os.path.getmtime(p)).strftime('%Y-%m-%d %H:%M')
        bar = '!' * 78
        lines = [bar, f'!! POSSIBLY STALE DATA SOURCE {label}'.rstrip(),
                 f'!!   reading : {os.path.basename(read_path)}  (mtime {_f(read_path)})']
        for c in newer:
            lines.append(f'!!   NEWER   : {os.path.basename(c)}  (mtime {_f(c)})')
        lines += ['!! The collector may now write the newer file. If so this figure is',
                  '!! rendering the OLD matrix and will not error. Check before citing.', bar]
        print('\n'.join(lines), file=sys.stderr, flush=True)
    return newer


# ============================================================================
# PFCMD STYLE SYSTEM
# ============================================================================

_STYLE_DIR = os.path.dirname(os.path.abspath(__file__))
_MPLSTYLE   = os.path.join(_STYLE_DIR, 'pfcmd.mplstyle')

# Canonical color palette — matches FIG_01_substrate_v3 reference figure
PAL = {
    'bg':         '#ffffff',
    'ink':        '#1a1a1a',
    'mute':       '#888888',
    'rule':       '#cfcfcf',
    'soft':       '#ececec',
    'E':          '#1a1a1a',
    'PV':         '#c8102e',
    'SOM':        '#e0b020',
    'VIP':        '#e07a3a',
    'MD1':        '#2a5d8a',
    'MD2':        '#6b8e23',
    'aggregate':  '#1a1a1a',
    'accent':     '#b73d4a',
    'pass':       '#2e7d32',
    'exc_curr':   '#c0392b',
    'inh_curr':   '#2a5d8a',
    'net_curr':   '#1a1a1a',
    'hybrid':     '#8e44ad',
    'mult':       '#c0392b',
    'additive':   '#2980b9',
    'intact':     '#27ae60',
    'disrupted':  '#d35400',
    'baseline':   '#555555',
}

# Architecture palette for consistent 4-arch coloring across all figures
ARCH_PAL = {
    'baseline':  '#555555',
    'mult':      '#c0392b',
    'additive':  '#2980b9',
    'hybrid':    '#8e44ad',
}

# Cell-type markers for scatter/line plots
ARCH_MARKER = {'baseline': 'o', 'mult': 's', 'additive': '^', 'hybrid': 'D'}

# Canonical colormaps — colorcet when available, matplotlib fallback
try:
    import colorcet as cc
    CMAPS = {
        'heatmap':    cc.cm['fire'],        # dense dark-red for FR/power heatmaps
        'diverging':  cc.cm['CET_D1A'],     # blue-white-red for signed differences
        'sequential': cc.cm['CET_L17'],     # perceptually linear, not viridis
        'cyclic':     cc.cm['CET_C1'],      # phase / circular data
        'density':    cc.cm['CET_L8'],      # dark for spike density / raster density
        'coolwarm':   cc.cm['CET_D3'],      # cooler diverging option
    }
    _COLORCET_AVAILABLE = True
except ImportError:
    CMAPS = {
        'heatmap':    'hot',
        'diverging':  'RdBu_r',
        'sequential': 'viridis',
        'cyclic':     'hsv',
        'density':    'inferno',
        'coolwarm':   'coolwarm',
    }
    _COLORCET_AVAILABLE = False

# rcParam overrides on top of scienceplots base
_PFCMD_RC = {
    'font.family':        'sans-serif',
    'font.sans-serif':    ['Inter', 'Helvetica Neue', 'Helvetica', 'Arial', 'DejaVu Sans'],
    'font.size':          8.5,
    'axes.titlesize':     9.0,
    'axes.labelsize':     8.5,
    'xtick.labelsize':    8.0,
    'ytick.labelsize':    8.0,
    # angular boxed frame
    'axes.linewidth':     1.2,
    'axes.edgecolor':     'black',
    'axes.spines.top':    True,
    'axes.spines.right':  True,
    # ticks into the plot
    'xtick.direction':    'in',
    'ytick.direction':    'in',
    'xtick.major.size':   4.0,
    'ytick.major.size':   4.0,
    'xtick.minor.size':   2.5,
    'ytick.minor.size':   2.5,
    'xtick.major.width':  1.0,
    'ytick.major.width':  1.0,
    'xtick.minor.width':  0.7,
    'ytick.minor.width':  0.7,
    'xtick.top':          True,
    'ytick.right':        True,
    'xtick.color':        'black',
    'ytick.color':        'black',
    # bold lines
    'lines.linewidth':    1.8,
    'lines.markersize':   5.0,
    'patch.linewidth':    1.0,
    # clean white
    'figure.facecolor':   'white',
    'axes.facecolor':     'white',
    'savefig.facecolor':  'white',
    'savefig.edgecolor':  'none',
    # quality
    'savefig.dpi':        300,
    'savefig.bbox':       'tight',
    'savefig.pad_inches': 0.05,
    # vector text in PDF/PS
    'pdf.fonttype':       42,
    'ps.fonttype':        42,
    'text.color':         'black',
    'axes.labelcolor':    'black',
}


def apply_pfcmd_style():
    """Apply canonical PFCMD figure style. Call at top of every figure script.

    Layer order:
      1. scienceplots 'science' + 'no-latex'  (base grid/spacing/font rules)
      2. pfcmd.mplstyle                        (angular/retro overrides)
      3. _PFCMD_RC dict                        (Python-level final overrides)
    """
    # 2026-07-22: the guard used to be `except ImportError`, which only covers
    # scienceplots being ABSENT. If the package imports but its style sheets are not
    # registered (partial install, or a matplotlib that changed style discovery),
    # plt.style.use raises OSError, not ImportError, and EVERY figure script died on
    # its first line -- on a purely cosmetic dependency. Widened to Exception and made
    # the degradation visible instead of fatal; the pfcmd.mplstyle + _PFCMD_RC layers
    # below still apply, so the figure still renders in project style.
    try:
        import scienceplots  # noqa: F401
        plt.style.use(['science', 'no-latex'])
    except Exception as _e:
        print(f'[figure_helpers] scienceplots base style unavailable ({_e.__class__.__name__}: {_e}); '
              f'continuing with pfcmd.mplstyle + rcParams only.', file=sys.stderr)
    if os.path.isfile(_MPLSTYLE):
        try:
            plt.style.use(_MPLSTYLE)
        except Exception as _e:
            print(f'[figure_helpers] pfcmd.mplstyle failed to load ({_e.__class__.__name__}: {_e}); '
                  f'continuing with rcParams only.', file=sys.stderr)
    plt.rcParams.update(_PFCMD_RC)


def retro_ax(ax, minor=True, top=True, right=True):
    """Apply retro angular treatment to a single axis after it is populated.

    Ensures all 4 spines are visible with heavy borders and ticks pointing in.
    Call this after ax.set_* calls — rcParams handle new axes automatically,
    but explicit per-axis calls override any local style_axes() remnants.
    """
    lw = 1.2
    for spine in ax.spines.values():
        spine.set_linewidth(lw)
        spine.set_color('black')
    ax.spines['top'].set_visible(top)
    ax.spines['right'].set_visible(right)
    ax.tick_params(which='major', direction='in', length=4, width=1.0,
                   top=top, right=right, color='black', labelcolor='black')
    if minor:
        ax.minorticks_on()
        ax.tick_params(which='minor', direction='in', length=2.5, width=0.7,
                       top=top, right=right, color='black')


def panel_label(ax, letter, x=-0.14, y=1.03, size=10, weight='bold'):
    """Bold panel letter (A, B, C...) upper-left corner of axis."""
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=size,
            fontweight=weight, va='bottom', ha='right', color='black')


def hatch_region(ax, x, y1, y2, hatch='///', facecolor='none',
                 edgecolor='#999999', lw=0.5, alpha=1.0, zorder=0, **kwargs):
    """Fill region with hatch texture — baroque-style instead of plain fill.

    hatch density: '///' = medium, '////' = dense, 'xxxx' = cross-dense.
    Use for confidence bands, shuffle regions, reference areas.
    """
    ax.fill_between(x, y1, y2, facecolor=facecolor, edgecolor=edgecolor,
                    hatch=hatch, linewidth=lw, alpha=alpha, zorder=zorder,
                    **kwargs)


def shade_epoch(ax, x0, x1, color='#e8f5e9', hatch=None, alpha=0.35, zorder=0):
    """Shade a task epoch (cue, stim, delay) with optional hatch overlay.

    Use hatch='///' for a denser, more textured epoch marker.
    """
    if hatch:
        ax.axvspan(x0, x1, facecolor=color, edgecolor='#aaaaaa',
                   hatch=hatch, linewidth=0.5, alpha=alpha, zorder=zorder)
    else:
        ax.axvspan(x0, x1, color=color, alpha=alpha, zorder=zorder)


def arch_line(ax, x, y, arch, label=None, lw=1.8, marker=None, **kwargs):
    """Plot a line for one architecture using canonical color + marker."""
    c = ARCH_PAL.get(arch, '#333333')
    m = marker or ARCH_MARKER.get(arch, 'o')
    ax.plot(x, y, color=c, lw=lw, marker=m, label=label or arch, **kwargs)


# ============================================================================
# END STYLE SYSTEM
# ============================================================================


# Scripts live in scripts/+++m_l_gating_reference/figures/code/.
# Data lives at scripts/OUTPUT/spectral_audit. Walk up three levels:
# code/ -> figures/ -> +++m_l_gating_reference/ -> scripts/, then OUTPUT/spectral_audit.
# (figures_central layout was archived 2026-06-05; old '../../spiking-model-pfc-md-nov-2025/...'
#  produced a doubled, nonexistent path on the current submodule layout.)
_CODE_DIR = os.path.dirname(os.path.abspath(__file__))
LOCAL_ROOT = os.path.normpath(os.path.join(_CODE_DIR, '..', '..', '..', 'OUTPUT', 'spectral_audit'))
if not os.path.isdir(LOCAL_ROOT):
    # fallback: a couple of plausible alternates (old layout / direct OUTPUT sibling)
    for _alt in [os.path.join(_CODE_DIR, '..', '..', 'OUTPUT', 'spectral_audit'),
                 os.path.join(_CODE_DIR, '..', '..', '..', '..', 'scripts', 'OUTPUT', 'spectral_audit')]:
        if os.path.isdir(os.path.normpath(_alt)):
            LOCAL_ROOT = os.path.normpath(_alt); break

COLORS = {
    'md1': '#e74c3c', 'md2': '#3498db', 'e': '#7f8c8d',
    'pv': '#2c3e50', 'vip': '#9b59b6', 'som': '#16a085',
    'shuffle': '#bdc3c7', 'peak': '#e67e22',
    'hybrid': '#8e44ad', 'mult': '#c0392b', 'additive': '#2980b9',
    'intact': '#27ae60', 'disrupted': '#d35400',
}


def select_dump(arch, seed, cu, root=LOCAL_ROOT):
    """Resolve arch/seed/cu to a v2cal1 HL_task.npz path (legacy late-cue May-22 set).
    NOTE: this is the LEGACY resolver. For NEW-MODEL (mdfloor5) figures use select_canonical/
    load_canonical EXPLICITLY -- do NOT auto-redirect select_dump to canonical, because the
    canonical dumps are EARLY-cue and load_dump's late-cue epoch mapping would silently mislabel
    epochs (cue<->stim) and the cu argument would be ignored. The new-model rewire is per-figure."""
    pat = os.path.join(root, f'v2cal1_{arch}_s{seed}_cu{cu:02d}_*/HL_task.npz')
    matches = sorted(glob.glob(pat))
    if not matches:
        raise FileNotFoundError(f'no NPZ for arch={arch} seed={seed} cu={cu:02d} (pattern {pat})')
    return matches[0]


def load_dump(path):
    """Load a LATE-cue v2cal1 dump. For NEW-MODEL (early-cue) dumps call load_canonical/
    load_early_dump EXPLICITLY -- this function does NOT auto-detect, to avoid silently
    remapping cue<->stim epochs."""
    z = np.load(path, allow_pickle=True)
    substeps = int(z['substeps'])
    dt_ms = float(z['dt_ms'])
    dt_substep_ms = dt_ms / substeps
    on_stim = int(np.median(z['epoch_stimulus_on'].astype(int))) * substeps
    off_stim = int(np.median(z['epoch_stimulus_off'].astype(int))) * substeps
    on_cue = int(np.median(z['epoch_late_cue_on'].astype(int))) * substeps
    off_cue = int(np.median(z['epoch_late_cue_off'].astype(int))) * substeps
    return {
        'spike_md1': z['spike_md1'], 'spike_md2': z['spike_md2'],
        'spike_e': z['spike_e'], 'spike_pv': z['spike_pv'],
        'spike_vip': z['spike_vip'], 'spike_som': z['spike_som'],
        'lfp_md1': z['lfp_md1'], 'lfp_md2': z['lfp_md2'],
        'lfp_e': z['lfp_e'], 'lfp_pv': z['lfp_pv'],
        'lfp_vip': z['lfp_vip'], 'lfp_som': z['lfp_som'],
        'substeps': substeps, 'dt_ms': dt_ms, 'dt_substep_ms': dt_substep_ms,
        'on_stim': on_stim, 'off_stim': off_stim,
        'on_cue': on_cue, 'off_cue': off_cue,
        'T': int(z['spike_md1'].shape[0]), 'B': int(z['spike_md1'].shape[1]),
        'path': path,
    }


def select_early_dump(arch, seed, cu_str, root=None):
    """Resolve arch/seed/cu to an EARLY-cue rule_switch_audit NPZ path.
    cu_str: e.g. 'cu05'. arch in {'hybrid','mult','additive','baseline'}.
    These dumps have spike + LFP arrays under cue_stimulus and stimulus epochs.
    """
    if root is None:
        root = os.path.normpath(os.path.join(LOCAL_ROOT, '..', 'rule_switch_audit'))
    pat = os.path.join(root, f'rs_{arch}_n2048_early_{cu_str}_spk_*/rule_switch.npz')
    matches = sorted(glob.glob(pat))
    if not matches:
        raise FileNotFoundError(f'no EARLY NPZ for {arch} {cu_str} (pattern {pat})')
    return matches[0]


def load_early_dump(path):
    """Load EARLY-cue rule_switch_audit NPZ. Returns the same dict shape as
    load_dump (with on_stim/off_stim = FIRST task-relevant epoch = cue_stimulus).
    """
    z = np.load(path, allow_pickle=True)
    substeps = int(z['substeps'])
    dt_ms_frame = float(z['dt_ms'])
    dt_substep_ms = dt_ms_frame / substeps
    on_cuestim = int(np.median(z['epoch_cue_stimulus_on'].astype(int))) * substeps
    off_cuestim = int(np.median(z['epoch_cue_stimulus_off'].astype(int))) * substeps
    on_stim = int(np.median(z['epoch_stimulus_on'].astype(int))) * substeps
    off_stim = int(np.median(z['epoch_stimulus_off'].astype(int))) * substeps
    return {
        'spike_md1': z['spike_md1'], 'spike_md2': z['spike_md2'],
        'spike_e': z['spike_e'], 'spike_pv': z['spike_pv'],
        'spike_vip': z['spike_vip'], 'spike_som': z['spike_som'],
        'lfp_md1': z['lfp_md1'], 'lfp_md2': z['lfp_md2'],
        'lfp_e': z['lfp_e'], 'lfp_pv': z['lfp_pv'],
        'lfp_vip': z['lfp_vip'], 'lfp_som': z['lfp_som'],
        'substeps': substeps, 'dt_ms': dt_ms_frame, 'dt_substep_ms': dt_substep_ms,
        # FIRST task-relevant epoch in EARLY-cue = cue_stimulus
        'on_stim': on_cuestim, 'off_stim': off_cuestim,
        # LATER task-relevant epoch = stimulus
        'on_cue': on_stim, 'off_cue': off_stim,
        'T': int(z['spike_md1'].shape[0]), 'B': int(z['spike_md1'].shape[1]),
        'path': path, 'task': 'early',
    }


# ============================================================================
# NEW-MODEL canonical loaders (mdfloor5 / frankenstein) -- STEP 0 of the figure
# new-model rewire. Mechanism figures should switch from select_dump/load_dump
# (May-22 v2cal1, STALE) to select_canonical/load_canonical (current models).
# Data lives at _mech_data/_canonical_intact/{arch}_{seed}_n{n}.npz (local) OR
# OUTPUT/rule_switch_audit/{arch}_{seed}_mdfloor5_intact_*/rule_switch.npz (workpc).
# Canonical NPZs are EARLY-cue format, so load_canonical reuses load_early_dump.
# ============================================================================
_CANON_ROOTS = [
    os.path.normpath(os.path.join(_CODE_DIR, '..', '..', '..', '..', '..', '_mech_data', '_canonical_intact')),
    os.path.normpath(os.path.join(_CODE_DIR, '..', '..', '..', 'OUTPUT', 'rule_switch_audit')),
]


def select_canonical(arch, seed, n=1024):
    """Resolve arch/seed to a NEW-MODEL intact NPZ (mdfloor5/frankenstein). Tries the local
    _canonical_intact naming, then the workpc rule_switch_audit naming. seed may be 's21' or 21."""
    s = seed if str(seed).startswith('s') else f's{seed}'
    pats = []
    for root in _CANON_ROOTS:
        pats += [os.path.join(root, f'{arch}_{s}_n{n}.npz'),
                 os.path.join(root, f'{arch}_{s}_*intact*/rule_switch.npz'),
                 os.path.join(root, f'*{arch}*{s}*mdfloor5*intact*/rule_switch.npz')]
    for p in pats:
        m = sorted(glob.glob(p))
        if m:
            return m[0]
    raise FileNotFoundError(f'no NEW-MODEL NPZ for arch={arch} seed={s} n={n} (tried {len(pats)} patterns under {_CANON_ROOTS})')


def load_canonical(path):
    """Load a NEW-MODEL canonical/mdfloor5 intact NPZ into the standard load_dump dict shape.
    Canonical dumps are early-cue (on_stim = cue_stimulus, on_cue = stimulus)."""
    return load_early_dump(path)


# --- BATCH SELECTION (provenance) -------------------------------------------------------------
# run_full_pipeline.py sets FIGBATTERY_NPZ / FIGBATTERY_CONSOLIDATED / FIGBATTERY_ARCH /
# FIGBATTERY_SEED before invoking each make_FIG_*.py, so SINGLE-MODEL figures render from the
# model the batch selected instead of a hardcoded canonical NPZ. Each helper falls back to the
# script's own default, so every figure script still runs standalone with no env set.
def selected_npz(arch=None, default=None):
    """The selected model's intact dump if the batch set FIGBATTERY_NPZ AND (arch is None or matches
    FIGBATTERY_ARCH), else `default`. The arch guard stops a fixed-arch figure (e.g. a mult-only or
    hybrid-only panel) from rendering a different-arch selected model and mislabelling it."""
    p = os.environ.get('FIGBATTERY_NPZ')
    if not (p and os.path.exists(p)):
        return default
    if arch is not None and (os.environ.get('FIGBATTERY_ARCH') or '') != str(arch):
        return default
    return p


def selected_consolidated(default=None):
    """The selected model's consolidated-battery dict (FIGBATTERY_CONSOLIDATED) if set, else `default`."""
    p = os.environ.get('FIGBATTERY_CONSOLIDATED')
    if p and os.path.exists(p):
        import json
        try:
            return json.load(open(p))
        except Exception:
            return default
    return default


def selected_tag(default=('additive', 's21')):
    """(arch, seed) the batch is running, from FIGBATTERY_ARCH/SEED, else `default`."""
    return (os.environ.get('FIGBATTERY_ARCH') or default[0],
            os.environ.get('FIGBATTERY_SEED') or default[1])


def lfp_proxy(spikes_TBN, fs_hz, low_hz=100):
    """Sum spikes over neurons, low-pass to low_hz. Returns [T, B]."""
    pop = spikes_TBN.sum(axis=-1).astype(np.float32)
    nyq = fs_hz / 2
    b, a = butter(4, low_hz / nyq, btype='low')
    out = np.zeros_like(pop)
    for trial in range(pop.shape[1]):
        out[:, trial] = filtfilt(b, a, pop[:, trial])
    return out


def bandpass_envelope(x_t, fs_hz, low, high):
    nyq = fs_hz / 2
    b, a = butter(4, [low/nyq, high/nyq], btype='band')
    filt = filtfilt(b, a, x_t)
    return np.abs(hilbert(filt)), np.angle(hilbert(filt))


def compute_ccg_trace(src_TBN, tgt_TBN, dt_substep_ms, window_ms=100):
    """Cross-correlogram from src to tgt population. src/tgt are [T,B,N] in epoch.
    Returns (lags_ms[2*W+1], ccg[2*W+1]).
    CCG[i] = sum_t src_pop(t) * tgt_pop(t + lag_i), averaged across trials.
    Positive lag = tgt follows src.
    """
    src = src_TBN.mean(axis=-1).astype(np.float32)  # [T,B]
    tgt = tgt_TBN.mean(axis=-1).astype(np.float32)
    T, B = src.shape
    W = int(window_ms / dt_substep_ms)
    lags = np.arange(-W, W+1)
    ccg = np.zeros(len(lags), dtype=np.float32)
    for i, lag in enumerate(lags):
        if lag >= 0:
            x = src[:T-lag, :]; y = tgt[lag:, :]
        else:
            x = src[-lag:, :]; y = tgt[:T+lag, :]
        if x.size:
            ccg[i] = float((x * y).mean())
    return lags * dt_substep_ms, ccg


def shuffle_baseline_ccg(src_TBN, tgt_TBN, dt_substep_ms, window_ms=100,
                          n_shuffles=20, seed=0):
    """Trial-shuffle tgt's B axis and recompute CCG. Returns (lags_ms, mean, std)."""
    rng = np.random.RandomState(seed)
    B = src_TBN.shape[1]
    shuf_ccgs = []
    for s in range(n_shuffles):
        perm = rng.permutation(B)
        while np.any(perm == np.arange(B)):
            perm = rng.permutation(B)
        lags, c = compute_ccg_trace(src_TBN, tgt_TBN[:, perm, :], dt_substep_ms, window_ms)
        shuf_ccgs.append(c)
    shuf = np.stack(shuf_ccgs, axis=0)
    return lags, shuf.mean(axis=0), shuf.std(axis=0)


def ccg_stats(lags_ms, ccg, shuf_mean, shuf_std, interior_only=True, edge_pad_ms=10.0):
    """Return dict of peak_lag, peak_height, peak_z, half_width, exceeds_2sigma.
    Find peak in EXCESS synchrony (ccg - shuf_mean), not raw CCG, so envelope
    drift does not dominate. Exclude window edges if interior_only.
    """
    excess = ccg - shuf_mean
    z = excess / np.where(shuf_std > 1e-12, shuf_std, 1e-12)
    if interior_only:
        edge_bins = int(edge_pad_ms / max(abs(lags_ms[1] - lags_ms[0]), 1e-9))
        mask = np.zeros_like(ccg, dtype=bool)
        mask[edge_bins: len(ccg) - edge_bins] = True
        search = np.where(mask, excess, -np.inf)
    else:
        search = excess
    peak_idx = int(np.argmax(search))
    peak_lag = float(lags_ms[peak_idx])
    peak_height = float(ccg[peak_idx])
    peak_z = float(z[peak_idx])
    if excess[peak_idx] > 0:
        half = excess[peak_idx] / 2.0
        above = excess >= half
        hw_bins = int(above.sum())
        dt = float(lags_ms[1] - lags_ms[0])
        half_width_ms = hw_bins * dt
    else:
        half_width_ms = float('nan')
    exceeds_2sigma = bool(ccg[peak_idx] > shuf_mean[peak_idx] + 2 * shuf_std[peak_idx])
    return dict(peak_lag_ms=peak_lag, peak_height=peak_height,
                peak_z=peak_z, half_width_ms=half_width_ms,
                exceeds_2sigma=exceeds_2sigma, peak_idx=peak_idx)


def draw_raster(ax, spikes_TN, color, offset, substep_ms, ms=2.5):
    """Plot raster ticks onto ax. spikes_TN is [T, N]. Returns N for offset chaining."""
    T_, N = spikes_TN.shape
    for n in range(N):
        spk = np.where(spikes_TN[:, n] > 0)[0]
        if spk.size:
            ax.plot(spk * substep_ms, np.full(spk.size, n + offset),
                    '|', color=color, ms=ms, mew=0.8)
    return N


def jitter_spikes(spikes, on, off, sigma_ms=30.0, substep_ms=2.0, seed=42,
                   max_retries=50):
    """Re-time spikes in [on:off] by gaussian sigma_ms. Exactly preserves
    per-(trial, neuron) spike count by rerolling shifts that fall outside
    the window. Falls back to uniform redraw within the window if rerolls
    repeatedly exit the window."""
    rng = np.random.RandomState(seed)
    out = spikes.copy()
    sigma_sub = sigma_ms / substep_ms
    out[on:off] = 0
    win = spikes[on:off]
    win_len = off - on
    locs = np.argwhere(win > 0)
    for t0, b, n in locs:
        count = int(win[t0, b, n])
        for _ in range(count):
            placed = False
            for _ in range(max_retries):
                shift = int(np.round(rng.normal(0, sigma_sub)))
                t_new = on + t0 + shift
                if on <= t_new < off:
                    out[t_new, b, n] += 1
                    placed = True; break
            if not placed:
                # Fall back: uniform within window
                t_new = on + rng.randint(0, win_len)
                out[t_new, b, n] += 1
    return out


def repack_spikes(spikes, on, off, frac=0.5, packet=3, isi_sub=1, gap_sub=25,
                  substep_ms=2.0, seed=7):
    """BURST-SHAPED REPACKING, count-preserving. Burst test T4.

    Converts a fraction of each cell's spikes in [on:off] into tight packets of `packet` spikes at
    burst frequency (`isi_sub` substeps apart), each packet preceded by a silent `gap_sub` window,
    while holding the per-(trial, neuron) TOTAL SPIKE COUNT EXACTLY FIXED. Same contract as
    jitter_spikes above: only the temporal arrangement changes, never the rate.

    This isolates whether burst-SHAPED OUTPUT matters downstream, separately from how bursts are
    generated. It requires no model change and no retraining.

    Mechanism: pick `n_seed_packets` spike times to act as packet starts, consume `packet-1`
    additional spikes from that cell's own budget to fill the packet, and drop those consumed
    spikes from elsewhere in the window. Count in == count out, verified by the caller.

    frac=0 returns an exact copy (the null control: it must give delta 0 on every measure).
    """
    rng = np.random.RandomState(seed)
    out = spikes.copy()
    win = np.asarray(spikes[on:off])
    T, B, N = win.shape
    new = np.zeros_like(win)
    for b in range(B):
        for n in range(N):
            ts = np.repeat(np.where(win[:, b, n] > 0)[0],
                           win[win[:, b, n] > 0, b, n].astype(int)) \
                 if win[:, b, n].max() > 1 else np.where(win[:, b, n] > 0)[0]
            k = ts.size
            if k == 0:
                continue
            n_pack = int(np.floor(frac * k / packet))
            if n_pack < 1:
                for t in ts:
                    new[t, b, n] += 1
                continue
            ts = ts.copy()
            rng.shuffle(ts)
            starts, leftover = ts[:n_pack], ts[n_pack:]
            need = n_pack * (packet - 1)
            if need > leftover.size:            # not enough budget, back off
                n_pack = max(0, leftover.size // (packet - 1))
                starts, need = starts[:n_pack], n_pack * (packet - 1)
            consumed, leftover = leftover[:need], leftover[need:]
            for s in starts:                     # lay the packet, respecting the gap and the edge
                s = int(min(max(s, gap_sub), T - 1 - isi_sub * (packet - 1)))
                for j in range(packet):
                    new[min(s + j * isi_sub, T - 1), b, n] += 1
            for t in leftover:
                new[t, b, n] += 1
            _ = consumed                          # consumed spikes were re-emitted inside the packets
    out[on:off] = new
    return out


def draw_circuit_icon(ax, kind, loc=(0.78, 0.78), size=0.18):
    """Inline circuit icon: red MD circle, operator node (x or +), gray PFC box.
    kind in {'mult','additive','hybrid'}. Drawn in axes fraction coords.
    """
    x0, y0 = loc
    w, h = size, size * 0.55
    # MD circle (red)
    md = mpatches.Circle((x0, y0 + h/2), h*0.18,
                          facecolor=COLORS['md1'], edgecolor='k',
                          linewidth=0.6, transform=ax.transAxes, zorder=10)
    ax.add_patch(md)
    # PFC box (gray)
    pfc = mpatches.FancyBboxPatch((x0 + w*0.7, y0 + h*0.3), w*0.25, h*0.4,
                                  boxstyle='round,pad=0.005',
                                  facecolor=COLORS['e'], edgecolor='k',
                                  linewidth=0.6, transform=ax.transAxes, zorder=10)
    ax.add_patch(pfc)
    # Operator(s) between
    mid_x = x0 + w*0.5
    mid_y = y0 + h/2
    if kind == 'mult':
        ax.text(mid_x, mid_y, '×', transform=ax.transAxes,
                fontsize=11, fontweight='bold', ha='center', va='center', zorder=11)
    elif kind == 'additive':
        ax.text(mid_x, mid_y, '+', transform=ax.transAxes,
                fontsize=11, fontweight='bold', ha='center', va='center', zorder=11)
    elif kind == 'hybrid':
        ax.text(mid_x, mid_y + h*0.18, '×', transform=ax.transAxes,
                fontsize=10, fontweight='bold', ha='center', va='center', zorder=11)
        ax.text(mid_x, mid_y - h*0.18, '+', transform=ax.transAxes,
                fontsize=10, fontweight='bold', ha='center', va='center', zorder=11)
    # Arrows
    ax.annotate('', xy=(x0 + w*0.4, mid_y), xytext=(x0 + h*0.18, mid_y),
                xycoords='axes fraction',
                arrowprops=dict(arrowstyle='->', lw=0.7, color='k'), zorder=11)
    ax.annotate('', xy=(x0 + w*0.7, mid_y), xytext=(x0 + w*0.6, mid_y),
                xycoords='axes fraction',
                arrowprops=dict(arrowstyle='->', lw=0.7, color='k'), zorder=11)


def plot_ccg_panel(ax, lags_ms, ccg, shuf_mean, shuf_std, color,
                   label=None, mark_peak=True, peak_idx=None, mode='excess'):
    """Standardized CCG panel.
    mode='excess' (default): plot (ccg - shuf_mean) with ±2σ shuffle band centered at 0.
                              This removes the stimulus-envelope drift and shows
                              within-trial coupling as a deviation from zero.
    mode='raw': plot raw ccg with shuf_mean and ±2σ band overlaid.
    If peak_idx provided, use it (from ccg_stats); else argmax of excess.
    """
    if mode == 'excess':
        excess = ccg - shuf_mean
        ax.fill_between(lags_ms, -2*shuf_std, 2*shuf_std,
                        color=COLORS['shuffle'], alpha=0.6, label='shuffle ±2σ')
        ax.axhline(0, color='gray', lw=0.8, ls='--', alpha=0.7)
        ax.plot(lags_ms, excess, color=color, lw=1.6, label=label or 'excess synchrony')
        y_for_peak = excess
        ylab = ('excess co-spiking rate\n'
                '(real CCG − shuffle baseline;\n'
                ' >0 = co-firing above chance,  <0 = anti-coupled)')
    else:
        ax.fill_between(lags_ms, shuf_mean - 2*shuf_std, shuf_mean + 2*shuf_std,
                        color=COLORS['shuffle'], alpha=0.6, label='shuffle ±2σ')
        ax.plot(lags_ms, shuf_mean, color='gray', lw=0.8, ls='--', label='shuffle mean')
        ax.plot(lags_ms, ccg, color=color, lw=1.6, label=label or 'real CCG')
        y_for_peak = ccg
        ylab = 'spike co-rate (MD x PFC)'
    ax.axvline(0, color='k', lw=0.6, alpha=0.5)
    if mark_peak:
        pi = peak_idx if peak_idx is not None else int(np.argmax(y_for_peak))
        ax.plot(lags_ms[pi], y_for_peak[pi], 'v', color=COLORS['peak'], ms=7, zorder=5)
    ax.set_xlabel('lag (ms)')
    ax.set_ylabel(ylab)
    ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)


METHODS_NOTE = (
    "Methods note: CCGs are computed on population-summed spike rates. The shuffle "
    "baseline is trial-shuffle of the target population (preserves marginal rates and "
    "stimulus-locked envelopes, destroys within-trial coupling). Excess synchrony "
    "= raw CCG − shuffle mean. A NEGATIVE z indicates that within-trial population "
    "coupling is *weaker* than the envelope-only prediction; that is, MD and PFC "
    "rates anti-covary trial-by-trial relative to the marginal-rate prediction. This "
    "baseline is liberal: a network with strong gain-modulated trial variability "
    "(plausibly the hybrid case) can have raw < shuffle even when fine spike-timing "
    "coupling is present. Interpret z<0 as evidence of trial-by-trial rate "
    "competition, not as absence of coupling."
)


def auto_caption(figure_name, traces, include_methods_note=True):
    """traces: list of dicts with 'label', 'stats' (from ccg_stats).
    Returns multi-line caption text + prints to stdout."""
    lines = [f'=== {figure_name} auto-caption (data-driven) ===']
    for t in traces:
        s = t['stats']
        sig = 'EXCEEDS' if s['exceeds_2sigma'] else 'does NOT exceed'
        lines.append(
            f"  {t['label']:35s}  peak lag={s['peak_lag_ms']:+6.1f}ms  "
            f"z={s['peak_z']:+.2f}  half-width={s['half_width_ms']:.1f}ms  "
            f"({sig} shuffle +2σ)"
        )
    if include_methods_note:
        lines.append('')
        lines.append(METHODS_NOTE)
    text = '\n'.join(lines)
    try:
        print(text)
    except UnicodeEncodeError:
        print(text.encode('ascii', 'replace').decode('ascii'))
    return text


def write_caption(out_path, figure_name, traces):
    text = auto_caption(figure_name, traces)
    with open(out_path, 'w', encoding='utf-8') as f:
        f.write(text + '\n')
    print(f'  wrote caption -> {out_path}')


def stim_window(d, pad_pre_ms=0, pad_post_ms=0):
    """Return spike slice indices for stim epoch with optional padding."""
    pre = int(pad_pre_ms / d['dt_substep_ms'])
    post = int(pad_post_ms / d['dt_substep_ms'])
    return max(0, d['on_stim'] - pre), min(d['T'], d['off_stim'] + post)


# =====================================================================================
# GENERAL FIGURE STANDARD (USER 2026-10-16). Full rules: docs/rules/R30_figure_rules.md,
# section "GENERAL FIGURE STANDARD, 2026-10-16". Skill: .claude/skills/figure-standard.
# Opt-in layer: call apply_figure_standard() AFTER apply_pfcmd_style(). It switches to the
# open-axes paper look (left+bottom spines, outside ticks, no titles) used by the Fig 3
# canvas. apply_pfcmd_style / retro_ax (4 heavy spines, ticks in) are left untouched so
# existing figures do not change until they are deliberately re-rendered.
# Canvas px -> mm: 1840 px = 180 mm, so 1 px = 0.0978 mm = 0.2773 pt.
# =====================================================================================
STD = dict(
    FIG_W_MM=180.0,                 # Nature double column
    PANEL_W_MM=47.0, PANEL_H_MM=29.0,       # 480 x 300 px plot box
    PITCH_X_MM=58.7, PITCH_Y_MM=51.1,       # grid pitch (600 px, 522 px)
    LEFT_MM=12.8, TOP_MM=10.8,              # plot-box offset inside its cell (110 px; +2 mm for tick labels)
    YLABEL_X_MM=-10.4,                      # y axis title centre, left of the plot box
    LINE_W=1.1, REF_W=1.1,                  # data and reference lines, 4 px
    DOT_S=3.9, DOT_EDGE=0.4,                # plain dot 14 px, 1.5 px white edge
    DOT_S_DENSE=3.3,                        # 12 px, hundreds of dots
    RING_S=7.2, RING_EDGE=1.1,              # emphasis ring 26 px, 4 px black edge
    SPINE_W=0.83, TICK_L=2.5, TICK_W=0.55,  # 3 px spine, 9 x 2 px ticks
    FONT_TICK=7.8, FONT_AXLABEL=7.2, FONT_LETTER=12.8,   # 28, 26, 46 px
    MIN_FONT=6.6,                           # 24 px, nothing smaller
)
STD_COLORS = dict(
    passive='#2b2b2b', pulse='#f06a00', both='#1b8a2e',          # read arms
    helped='#008f7a', harmed='#d0102e', unchanged='#bdbdbd',     # outcome of a block or state
    titration='#1f4fd8',                                         # commissioning dose; best fixed = black ring
    ink='#111111', pill='#dbe7ee',
    tint_pos='#eaf6ec', tint_neg='#fbeceb', safe='#9bd7a6',
)
STD_NET_COLORS = ['#7b1fa2', '#8d4b2f', '#7a9a00', '#e91e8c', '#e0a000']   # individual networks, never reused
_BAD_CMAPS = ('viridis', 'hot', 'rdbu', 'jet', 'rainbow')


def apply_figure_standard():
    """Set rcParams to the 2026-10-16 figure standard (open axes, outside ticks, standard sizes)."""
    S = STD
    plt.rcParams.update({
        'font.size': S['FONT_TICK'], 'axes.labelsize': S['FONT_AXLABEL'],
        'xtick.labelsize': S['FONT_TICK'], 'ytick.labelsize': S['FONT_TICK'],
        'legend.fontsize': S['FONT_TICK'], 'axes.titlesize': S['FONT_TICK'],
        'axes.linewidth': S['SPINE_W'], 'axes.spines.top': False, 'axes.spines.right': False,
        'axes.grid': False, 'axes.facecolor': 'white', 'figure.facecolor': 'white',
        'xtick.direction': 'out', 'ytick.direction': 'out',
        'xtick.major.size': S['TICK_L'], 'ytick.major.size': S['TICK_L'],
        'xtick.major.width': S['TICK_W'], 'ytick.major.width': S['TICK_W'],
        'xtick.minor.visible': False, 'ytick.minor.visible': False,
        'lines.linewidth': S['LINE_W'], 'lines.markersize': S['DOT_S'],
        'lines.markeredgewidth': S['DOT_EDGE'], 'axes.edgecolor': STD_COLORS['ink'],
        'text.color': STD_COLORS['ink'], 'axes.labelcolor': STD_COLORS['ink'],
        'xtick.color': STD_COLORS['ink'], 'ytick.color': STD_COLORS['ink'],
        'savefig.dpi': 300, 'savefig.facecolor': 'white',
    })


def standard_axes(ax):
    """Open axes: left and bottom spines only, outside ticks, no gridlines."""
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    for side in ('left', 'bottom'):
        ax.spines[side].set_linewidth(STD['SPINE_W'])
    ax.tick_params(direction='out', length=STD['TICK_L'], width=STD['TICK_W'], labelsize=STD['FONT_TICK'])
    ax.yaxis.set_label_coords(STD['YLABEL_X_MM'] / STD['PANEL_W_MM'], 0.5)
    ax.grid(False)
    return ax


def standard_figure(nrows, ncols):
    """Figure of 180 mm width with nrows x ncols panels of the standard 47 x 29 mm plot box on the
    canvas grid (same geometry as the Fig 3 canvas). Returns (fig, axes[nrows, ncols]). No titles."""
    S = STD
    mm = 1.0 / 25.4
    fig_h_mm = nrows * S['PITCH_Y_MM'] + 6.0
    fig = plt.figure(figsize=(S['FIG_W_MM'] * mm, fig_h_mm * mm))
    axes = np.empty((nrows, ncols), dtype=object)
    for r in range(nrows):
        for c in range(ncols):
            left = (c * S['PITCH_X_MM'] + S['LEFT_MM']) / S['FIG_W_MM']
            top = (r * S['PITCH_Y_MM'] + S['TOP_MM']) / fig_h_mm
            w, h = S['PANEL_W_MM'] / S['FIG_W_MM'], S['PANEL_H_MM'] / fig_h_mm
            ax = fig.add_axes([left, 1.0 - top - h, w, h])
            standard_axes(ax)
            axes[r, c] = ax
    return fig, axes


def panel_letter_std(ax, letter):
    """Lower-case bold panel letter at the canvas position (top-left of the cell, 46 px)."""
    ax.text(-10.4 / STD['PANEL_W_MM'], 1.0 + 3.8 / STD['PANEL_H_MM'], letter.lower(), transform=ax.transAxes,
            fontsize=STD['FONT_LETTER'], fontweight='bold', ha='left', va='bottom')


def condition_line(ax, text, drop_mm=17.0):
    """WITHDRAWN 2026-10-16 (the author, five times): nothing describes a panel in or around it, not even a plain
    line under the axis. Fault, conditions, n and held-out status go in the paper caption. Kept as a no-op so
    an old renderer does not break; it prints a warning and draws nothing."""
    print('[figure-standard] condition_line is withdrawn: put "%s" in the caption, not the figure.' % text,
          file=sys.stderr)
    return None


def check_figure_standard(fig, expect_width_mm=None):
    """Lint a drawn matplotlib figure against the standard. Returns a list of violation strings
    (empty = pass). Checks: text below the minimum size, text overlapping text, text outside the figure,
    titles, top/right spines, bar charts, banned colormaps, line widths, figure width."""
    from matplotlib.patches import Rectangle
    problems = []
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    exp = expect_width_mm or STD['FIG_W_MM']
    w_mm = fig.get_figwidth() * 25.4
    if abs(w_mm - exp) > 1.0:
        problems.append('WIDTH: figure is %.0f mm wide, standard is %.0f mm' % (w_mm, exp))
    fb = fig.bbox
    for ia, ax in enumerate(fig.axes):
        tag = 'ax%d' % ia
        if ax.get_title():
            problems.append('%s TITLE: descriptive titles are not allowed ("%s"); put the condition in condition_line' % (tag, ax.get_title()))
        for side in ('top', 'right'):
            if ax.spines[side].get_visible():
                problems.append('%s SPINE: %s spine visible (open axes required)' % (tag, side))
        texts = [t for t in ax.texts if t.get_visible() and t.get_text().strip()]
        texts += [t for t in (ax.xaxis.label, ax.yaxis.label) if t.get_text().strip()]
        x0_, x1_ = sorted(ax.get_xlim()); y0_, y1_ = sorted(ax.get_ylim())
        if getattr(ax, 'name', '') != '3d':   # 2026-10-28: mplot3d places tick labels in projected coordinates that
            # get_window_extent cannot reproduce after draw (it returns x ~ -12000 px), a false EDGE hit; 3-D tick
            # labels are therefore checked by eye only (font size of the axis labels is still checked below)
            texts += [t for v, t in zip(ax.get_xticks(), ax.get_xticklabels()) if x0_ - 1e-9 <= v <= x1_ + 1e-9 and t.get_visible() and t.get_text().strip()]
            texts += [t for v, t in zip(ax.get_yticks(), ax.get_yticklabels()) if y0_ - 1e-9 <= v <= y1_ + 1e-9 and t.get_visible() and t.get_text().strip()]
        ylab = ax.yaxis.label
        if ylab.get_text().strip():
            lb = ylab.get_window_extent(rend); ab = ax.get_window_extent(rend)
            if lb.height > 1.05 * ab.height:
                problems.append('%s YLABEL: "%s" is longer than the panel height; shorten it' % (tag, ylab.get_text()[:30]))
        boxes = []
        for t in texts:
            if t.get_fontsize() < STD['MIN_FONT'] - 1e-6:
                problems.append('%s FONT: "%s" is %.1f pt, minimum %.1f pt' % (tag, t.get_text()[:30], t.get_fontsize(), STD['MIN_FONT']))
            bb = t.get_window_extent(rend)
            boxes.append((t, bb))
            if bb.x0 < fb.x0 - 1 or bb.x1 > fb.x1 + 1 or bb.y0 < fb.y0 - 1 or bb.y1 > fb.y1 + 1:
                problems.append('%s EDGE: "%s" runs outside the figure' % (tag, t.get_text()[:30]))
        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                a, b = boxes[i][1], boxes[j][1]
                if a.overlaps(b) and min(a.x1, b.x1) - max(a.x0, b.x0) > 1 and min(a.y1, b.y1) - max(a.y0, b.y0) > 1:
                    problems.append('%s OVERLAP: "%s" and "%s"' % (tag, boxes[i][0].get_text()[:20], boxes[j][0].get_text()[:20]))
        bars = [p for p in ax.patches if isinstance(p, Rectangle) and p.get_width() > 0 and abs(p.get_y()) < 1e-9 and p.get_height() != 0]
        if len(bars) >= 2:
            problems.append('%s BARS: %d bar rectangles found (bar charts are not allowed; plot distributions)' % (tag, len(bars)))
        for col in ax.collections:
            if hasattr(col, 'get_array') and col.get_array() is None:
                continue                    # explicit marker colours do not use the dormant default colormap
            cm = getattr(col, 'cmap', None)
            if cm is not None and getattr(cm, 'name', '').lower().startswith(_BAD_CMAPS):
                problems.append('%s CMAP: banned colormap "%s"' % (tag, cm.name))
        for ln in ax.lines:
            if len(ln.get_xdata()) > 2 and ln.get_linestyle() != 'None' and not (0.9 <= ln.get_linewidth() <= 1.4):
                problems.append('%s LINE: width %.2f pt, standard is %.1f pt' % (tag, ln.get_linewidth(), STD['LINE_W']))
                break
    return [q.encode('ascii', 'replace').decode() for q in problems]   # console-safe (unicode minus in tick labels)


def save_standard(fig, path, strict=False, **kw):
    """Check the figure against the standard, print every violation, then save. strict=True raises instead
    of saving when there is any violation. Always look at the saved image afterwards (R30 F3)."""
    problems = check_figure_standard(fig)
    for p in problems:
        print('[figure-standard] ' + p, file=sys.stderr)
    if problems and strict:
        raise ValueError('%d figure-standard violations (see stderr)' % len(problems))
    kw.setdefault('dpi', 300)
    fig.savefig(path, **kw)
    print('[figure-standard] saved %s with %d violation(s)' % (path, len(problems)))
    return problems
