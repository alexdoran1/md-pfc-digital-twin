"""DBS stimulation library (S1-S4).

All protocols implement the existing _dbs_protocol callable signature used by
norse_lif_rnn.py forward_rnn loop:

    fn(frame_idx, substep_idx) -> Tensor[1, n_md] or None

S1 tonic_hf and S2 burst_patterned reuse the existing DBSWaveformGenerator class
from norse_lif_rnn.py (lines 177-277). S3 phase_locked and S4 closed_loop are new
classes in this module. All four share the same target masking convention
({'all_md','md1','md2'}).

The injection callsite is in norse_lif_rnn.py, search "DBS current injection" (an anchor, not a
line number: the old "norse_lif_rnn.py:1491-1506" reference here was stale and pointed at the dead
`if False:` tau-scaling block -- corrected 2026-09-09). A scalar return is added to the MD slice of
i_total; a tensor whose last dim equals n_total is added to ALL of i_total, otherwise it is added to
the MD slice. The read hooks feed_spikes / feed_lfp / feed_lfp_e are called once per substep from the
same function (search "feed_spikes" and "[FIX 2026-09-09 D01]").

S3 phase_locked: causal IIR bandpass + analytic-signal phase estimator running
inside the forward pass. Primary band is md_pop_burst_band (8-12 Hz alpha) which
maps to the burst-tonic preferred-phase split documented at alpha in Stage 1B.
Supplementary bands are md_pop_slow (0.5-2 Hz) and kuramoto_theta (40 Hz Kuramoto
state). The kuramoto_theta band only works on checkpoints with M-gating active
(paper checkpoints are L-gating only, so kuramoto_theta is a no-op on them).

S4 closed_loop: two-state categorical classifier over the last 100 ms of MD spikes
(50 substeps). State in {under_gating, rigidity}. State-to-stim:
  under_gating -> MD2 boost at +0.2 tonic (MODEL-INTERNAL UNITS, see UNITS note below)
  rigidity     -> burst reset (50 ms zero followed by 2 spikes at 40 Hz)
  intact       -> no stim

UNITS (corrected 2026-08-14; this docstring previously wrote amplitudes as "nA"):
amplitudes here are in MODEL-INTERNAL units, normalised to the arm's own ongoing
field SD; they are NOT convertible to clinical charge. The model has no physical
current unit at all -- norse_lif_rnn.py:848: "All constants are in the model's
normalized voltage units (v_th=0.025, v_rest=0.0)". No capacitance, no resistance,
no mV. And 0.3 nA would not be clinical even if the unit existed: chronic adaptive
DBS patients (Oehrn) ran 1.7-4.5 mA, ~1e7 times larger. Numeric values are
UNCHANGED by this correction; only the unit label was wrong.
See paper_workspace/_stale_claims.md 2026-08-14 block, item 2.

Healthy baseline thresholds are passed in at construction.
"""
from __future__ import annotations

from typing import Optional, Dict
import math
import numpy as np

# R22 biomarker fix (2026-07-24, LOOP-PROXY): the MD burst READ is Shinomoto LV (rate-decorrelated,
# |corr(LV,rate)|=0.29), NOT the old population burst_frac (rate-confounded/saturating). Central defn:
try:
    from .burst_stats import lv_from_spike_matrix
except ImportError:
    from burst_stats import lv_from_spike_matrix
import torch


PROTOCOL_NAMES = ('none', 'sham', 'tonic_hf', 'burst_patterned', 'phase_locked', 'closed_loop', 'push_pull_tonic', 'phase_locked_pushpull',
                  'carrier_preserving', 'rate_equivalent', 'pi_rate_clamp')


def _target_mask(target: str, n_md: int, n_md1: int, device='cpu') -> torch.Tensor:
    mask = torch.zeros(n_md, device=device)
    if target == 'all_md':
        mask[:] = 1.0
    elif target == 'md1':
        mask[:n_md1] = 1.0
    elif target == 'md2':
        mask[n_md1:] = 1.0
    else:
        raise ValueError(f'unknown DBS target {target!r}')
    return mask


# ---------------------------------------------------------------------------
# S1 tonic_hf and S2 burst_patterned: thin wrappers around DBSWaveformGenerator.
# ---------------------------------------------------------------------------

def make_tonic_hf(amplitude=0.3, frequency=130.0, target='all_md',
                  n_md=60, n_md1=30, device='cpu'):
    """S1 tonic high-frequency. Amplitude capped at 0.3 in MODEL-INTERNAL units (see the
    UNITS note in the module docstring) per (c) possible_issues.md -- NOT nanoamps, and not
    convertible to clinical charge. The cap value is unchanged; only the unit label was wrong.

    NOTE ON `frequency`: it is quantised to the 2 ms substep by
    norse_lif_rnn.py:218 `round(1.0 / (frequency * dt))`, so the DELIVERED rate is not the
    requested one. 130 Hz is delivered at 125.00 Hz (4 substeps), and 120 / 130 / 140 Hz all
    collapse to the SAME 4-substep waveform. Frequency is unresolvable above ~100 Hz here.
    """
    # Import locally to avoid circular import; DBSWaveformGenerator lives in norse_lif_rnn.py.
    import sys as _sys
    from pathlib import Path as _Path
    _pfc_md_dir = _Path(__file__).resolve().parent.parent.parent.parent / 'pfc-md' / 'multi_4present_context'
    if str(_pfc_md_dir) not in _sys.path:
        _sys.path.insert(0, str(_pfc_md_dir))
    from norse_lif_rnn import DBSWaveformGenerator  # type: ignore
    return DBSWaveformGenerator(
        protocol='tonic', amplitude=float(amplitude), frequency=float(frequency),
        n_md=n_md, n_md1=n_md1, target=target, device=device,
    )


def make_burst_patterned(amplitude=0.3, burst_theta_hz=10.0, target='md2',
                          n_md=60, n_md1=30, device='cpu'):
    """S2 burst-patterned. Defaults calibrated to natural MD: 5 pulses intra-burst,
    10 Hz envelope (100 ms inter-burst). Intra-burst rate is fixed at 300 Hz in
    DBSWaveformGenerator (matches a 2-substep ipi)."""
    import sys as _sys
    from pathlib import Path as _Path
    _pfc_md_dir = _Path(__file__).resolve().parent.parent.parent.parent / 'pfc-md' / 'multi_4present_context'
    if str(_pfc_md_dir) not in _sys.path:
        _sys.path.insert(0, str(_pfc_md_dir))
    from norse_lif_rnn import DBSWaveformGenerator  # type: ignore
    return DBSWaveformGenerator(
        protocol='burst', amplitude=float(amplitude),
        burst_theta_hz=float(burst_theta_hz),
        n_md=n_md, n_md1=n_md1, target=target, device=device,
    )


def make_sham(n_md=60, n_md1=30, device='cpu'):
    """Sham = zero amplitude tonic. Injects nothing."""
    import sys as _sys
    from pathlib import Path as _Path
    _pfc_md_dir = _Path(__file__).resolve().parent.parent.parent.parent / 'pfc-md' / 'multi_4present_context'
    if str(_pfc_md_dir) not in _sys.path:
        _sys.path.insert(0, str(_pfc_md_dir))
    from norse_lif_rnn import DBSWaveformGenerator  # type: ignore
    return DBSWaveformGenerator(
        protocol='tonic', amplitude=0.0, frequency=130.0,
        n_md=n_md, n_md1=n_md1, target='all_md', device=device,
    )


# ---------------------------------------------------------------------------
# S3 phase_locked.
# ---------------------------------------------------------------------------

class PhaseLockedDBS:
    """S3: phase-locked DBS reading MD-internal phase signals.

    The phase estimator runs a 2nd-order causal Butterworth bandpass on a 1-D
    signal (MD population spike rate), then estimates instantaneous phase from
    the analytic signal via a 90-degree Hilbert FIR approximation. Both run
    inside the forward pass at substep resolution (dt = 2 ms).

    Bands:
        md_pop_burst_band:  8-12 Hz on MD population mean rate (PRIMARY)
        md_pop_slow:        0.5-2 Hz on MD population mean rate (supplementary)
        kuramoto_theta:     Kuramoto theta state from model._phase_theta (M-gating only)

    Pulse fires when phase is within target_deg +/- tolerance_deg, then enforces
    a refractory window. Pulse width controlled by pulse_width_ms (default 5 ms).

    Reads from MD via `model_ref.spikes[:, n_pfc:]` accessed indirectly: the hook
    needs the model object to pull spike history. To keep the standard callable
    signature (frame_idx, substep_idx), we maintain a rolling MD spike buffer
    populated by an attached spike-feeder method. The model side spikes are
    sourced from the `model._dbs_md_spike_feed` queue, which is filled by the
    forward loop just before the DBS injection callsite.

    Simpler alternative used here: the protocol exposes `feed_spikes(md_spikes)`
    which the model calls each substep. The hook callsite needs a tiny addition.
    """
    def __init__(self, band='md_pop_burst_band', target='md2',
                 amplitude=0.3, target_deg=0.0, tolerance_deg=45.0,
                 pulse_width_ms=5.0, refractory_ms=20.0,
                 n_md=60, n_md1=30, device='cpu', model_ref=None,
                 gate_frame_start=None, gate_frame_end=None):
        if band not in ('md_pop_burst_band', 'md_pop_slow', 'kuramoto_theta'):
            raise ValueError(f'unknown band {band!r}')
        self.band = band
        self.target = target
        self.amplitude = float(amplitude)
        self.target_phase = math.radians(float(target_deg))
        self.tolerance = math.radians(float(tolerance_deg))
        self.dt = 0.002
        self.pulse_substeps = max(1, int(round(pulse_width_ms / 1000.0 / self.dt)))
        self.refractory_substeps = max(1, int(round(refractory_ms / 1000.0 / self.dt)))
        self.n_md = n_md
        self.n_md1 = n_md1
        self.device = device
        self.mask = _target_mask(target, n_md, n_md1, device=device)
        self.model_ref = model_ref  # set by orchestrator after model load
        self.gate_frame_start = gate_frame_start
        self.gate_frame_end = gate_frame_end

        # Causal IIR bandpass coefficients
        self._setup_filter()

        # Filter and analytic state
        self._x_hist = [0.0, 0.0, 0.0]  # last 3 inputs
        self._y_hist = [0.0, 0.0, 0.0]  # last 3 outputs
        self._y_quad_hist = [0.0, 0.0, 0.0]  # 90-deg shifted (for analytic signal)

        # Pulse timing state
        self._pulse_remaining = 0
        self._refractory_remaining = 0
        self.total_pulses = 0
        self.total_substeps_checked = 0
        self.phase_log = []  # per-substep instantaneous phase (for PLV verification)
        self.pulse_phase_log = []  # phase at moment of pulse fire
        self._md_spike_buffer = None  # last md spike vector [B, n_md] for population rate

    def _setup_filter(self):
        """Set up a Butterworth bandpass via scipy lfilter with persistent state.

        dt = 2 ms => fs = 500 Hz.
        Bands map to (lo_hz, hi_hz):
            md_pop_burst_band: (8, 12)
            md_pop_slow:       (0.5, 2)
            kuramoto_theta:    no filter (read theta directly)
        """
        fs = 1.0 / self.dt  # 500 Hz
        if self.band == 'md_pop_burst_band':
            lo, hi = 8.0, 12.0
        elif self.band == 'md_pop_slow':
            lo, hi = 0.5, 2.0
        else:
            lo, hi = None, None
        self._lo = lo
        self._hi = hi
        if lo is None:
            self._b, self._a = None, None
            self._zi = None
            return
        from scipy.signal import butter, lfilter_zi
        # 1st-order bandpass -> scipy returns 2nd-order coefficients (order 2N for bandpass).
        # Use order=1 for stability and minimal lag.
        self._b, self._a = butter(1, [lo / (fs / 2), hi / (fs / 2)], btype='band')
        # Persistent filter state; one for the bandpass output, one for the quadrature.
        zi = lfilter_zi(self._b, self._a)
        self._zi = np.array(zi, dtype=np.float64)
        # For quadrature, use a derivative-like operator scaled by 1/omega_c (rad/sample).
        self._omega_c = math.pi * (lo + hi) / fs

    def feed_lfp(self, md1_lfp):
        """Called by the model forward loop each substep with the [B] MD1 synaptic-current LFP proxy
        (i_syn[:, md1_slice].mean(-1), the identical live signal the offline lfp_md1 dump uses). Rolling
        buffer, capped to the spectral read window (reuses window_substeps -- long enough for gamma/theta
        resolution at fs=500Hz, e.g. 50 substeps = 100ms = 5 gamma cycles at 50Hz)."""
        # [FIX 2026-10-01 W1] PhaseLockedDBS (and PhaseLockedPushPullDBS) read the MD spike rate through feed_spikes
        # and keep NO LFP buffers: _lfp_md1_buffer, lv_window and blank_substeps are defined only by ClosedLoopDBS.
        # This copy of ClosedLoopDBS.feed_lfp therefore raised AttributeError on every call, hidden by the
        # try/except around the call in norse_lif_rnn.py. Return early when the buffers do not exist.
        if not hasattr(self, "_lfp_md1_buffer"):
            return
        self._lfp_md1_buffer.append(md1_lfp.detach())
        # Reuse lv_window (820ms default) -- same rolling-buffer convention as the LV read, already long
        # enough for theta (4-8Hz, period 125-250ms -> 3-6 cycles) and gamma (30-80Hz, plenty of cycles).
        if len(self._lfp_md1_buffer) > self.lv_window:
            self._lfp_md1_buffer.pop(0)
        # [READ-CONTAMINATION CHECK 2026-08-06] stim-free parallel buffer, identical gate to feed_spikes'
        # _blank_buffer (_last_emitted_dose<=0 means the PREVIOUS substep delivered no stimulation).
        if self.blank_substeps > 0 and float(getattr(self, '_last_emitted_dose', 0.0)) <= 0.0:
            self._lfp_md1_blank_buffer.append(md1_lfp.detach())
            if len(self._lfp_md1_blank_buffer) > self.lv_window:
                self._lfp_md1_blank_buffer.pop(0)

    def feed_spikes(self, md_spikes):
        """Called from the model forward loop each substep with [B, n_md] spike vector.

        We compress to a scalar via mean across batch and neurons. This yields a
        single time-series that the IIR filter operates on.
        """
        # md_spikes is detached for this purpose.
        self._md_spike_buffer = md_spikes.detach().mean().item()

    def _step_filter(self, x: float):
        """Single-sample IIR step via scipy lfilter with persistent zi state."""
        if self._b is None:
            return 0.0, 0.0
        from scipy.signal import lfilter
        y_arr, self._zi = lfilter(self._b, self._a, np.array([float(x)]), zi=self._zi)
        y = float(y_arr[0])
        # Quadrature via first difference scaled by 1/omega_c (Hilbert-like at the band centre).
        prev_y = self._y_hist[0]
        y_quad = (y - prev_y) / max(self._omega_c, 1e-6)
        self._y_hist[1] = prev_y
        self._y_hist[0] = y
        return y, y_quad

    def _current_phase(self) -> Optional[float]:
        if self.band == 'kuramoto_theta':
            theta = getattr(self.model_ref, '_phase_theta', None) if self.model_ref is not None else None
            if theta is None:
                return None
            try:
                return float(theta.mean().item())
            except Exception:
                return None
        # Band-filtered phase from the IIR + quadrature pair.
        if self._md_spike_buffer is None:
            return None
        y, y_quad = self._step_filter(self._md_spike_buffer)
        phase = math.atan2(y_quad, y)
        return phase

    def __call__(self, frame_idx, substep_idx):
        self.total_substeps_checked += 1
        if self.gate_frame_start is not None and frame_idx < self.gate_frame_start:
            return None
        if self.gate_frame_end is not None and frame_idx >= self.gate_frame_end:
            return None
        phase = self._current_phase()
        if phase is None:
            return None
        self.phase_log.append(phase)

        # If currently delivering a pulse, continue.
        if self._pulse_remaining > 0:
            self._pulse_remaining -= 1
            return (self.amplitude * self.mask).unsqueeze(0)

        # If in refractory, decrement and skip.
        if self._refractory_remaining > 0:
            self._refractory_remaining -= 1
            return None

        # Check phase window.
        # Wrap phase into [-pi, pi], compute angular distance to target.
        diff = (phase - self.target_phase + math.pi) % (2 * math.pi) - math.pi
        if abs(diff) <= self.tolerance:
            self._pulse_remaining = self.pulse_substeps - 1  # this substep is pulse 0
            self._refractory_remaining = self.refractory_substeps
            self.total_pulses += 1
            self.pulse_phase_log.append(phase)
            return (self.amplitude * self.mask).unsqueeze(0)
        return None

    def reset(self):
        self._setup_filter()
        self._x_hist = [0.0, 0.0, 0.0]
        self._y_hist = [0.0, 0.0, 0.0]
        self._y_quad_hist = [0.0, 0.0, 0.0]
        self._pulse_remaining = 0
        self._refractory_remaining = 0
        self.total_pulses = 0
        self.total_substeps_checked = 0
        self.phase_log = []
        self.pulse_phase_log = []
        self._md_spike_buffer = None

    def plv(self) -> float:
        """Phase-locking value of pulse-firing phases against the target phase."""
        if not self.pulse_phase_log:
            return 0.0
        phases = np.array(self.pulse_phase_log)
        # PLV = |mean(exp(i*(phase - target)))|
        z = np.exp(1j * (phases - self.target_phase))
        return float(abs(z.mean()))


# Phase-locked PUSH-PULL DBS (added 2026-06-06).
# Anti-phase: deliver md1_amp to MD1 at md1_target_phase, md2_amp to MD2 at md2_target_phase.
# Both channels gated on the same MD-LFP-derived phase signal.
class PhaseLockedPushPullDBS(PhaseLockedDBS):
    def __init__(self, band='md_pop_burst_band',
                 md1_amplitude=0.0, md2_amplitude=0.0,
                 md1_target_deg=0.0, md2_target_deg=180.0,
                 tolerance_deg=45.0, pulse_width_ms=5.0, refractory_ms=20.0,
                 n_md=60, n_md1=30, device='cpu', model_ref=None,
                 gate_frame_start=None, gate_frame_end=None):
        super().__init__(band=band, target='all_md',
                         amplitude=0.0, target_deg=md1_target_deg,
                         tolerance_deg=tolerance_deg,
                         pulse_width_ms=pulse_width_ms, refractory_ms=refractory_ms,
                         n_md=n_md, n_md1=n_md1, device=device, model_ref=model_ref,
                         gate_frame_start=gate_frame_start, gate_frame_end=gate_frame_end)
        self.md1_amplitude = float(md1_amplitude)
        self.md2_amplitude = float(md2_amplitude)
        self.md1_target_phase = math.radians(float(md1_target_deg))
        self.md2_target_phase = math.radians(float(md2_target_deg))
        self.mask_md1 = _target_mask('md1', n_md, n_md1, device=device)
        self.mask_md2 = _target_mask('md2', n_md, n_md1, device=device)
        self._refr_md1 = 0
        self._refr_md2 = 0
        self.total_md1_pulses = 0
        self.total_md2_pulses = 0

    def __call__(self, frame_idx, substep_idx):
        self.total_substeps_checked += 1
        if self.gate_frame_start is not None and frame_idx < self.gate_frame_start:
            return None
        if self.gate_frame_end is not None and frame_idx >= self.gate_frame_end:
            return None
        phase = self._current_phase()
        if phase is None:
            return None
        self.phase_log.append(phase)

        if self._refr_md1 > 0:
            self._refr_md1 -= 1
        if self._refr_md2 > 0:
            self._refr_md2 -= 1

        vec = None
        if self._refr_md1 == 0:
            d1 = (phase - self.md1_target_phase + math.pi) % (2 * math.pi) - math.pi
            if abs(d1) <= self.tolerance:
                inj = self.md1_amplitude * self.mask_md1
                vec = inj if vec is None else vec + inj
                self._refr_md1 = self.refractory_substeps
                self.total_md1_pulses += 1
        if self._refr_md2 == 0:
            d2 = (phase - self.md2_target_phase + math.pi) % (2 * math.pi) - math.pi
            if abs(d2) <= self.tolerance:
                inj = self.md2_amplitude * self.mask_md2
                vec = inj if vec is None else vec + inj
                self._refr_md2 = self.refractory_substeps
                self.total_md2_pulses += 1
        if vec is not None:
            self.total_pulses += 1
            return vec.unsqueeze(0)
        return None


# ---------------------------------------------------------------------------
# S4 closed_loop.
# ---------------------------------------------------------------------------

class ClosedLoopDBS:
    """S4: 2-state closed-loop adaptive DBS.

    Maintains a rolling 100 ms window of MD spikes (50 substeps at dt=2ms).
    Each substep, computes (md_rate, burst_lv) and classifies state into
    {intact, under_gating, rigidity}. Dispatches to one of two stim modes:
        under_gating -> tonic MD2 boost at +amp
        rigidity     -> burst reset (50 ms silence + 2-spike burst at 40 Hz to MD1+MD2)
        intact       -> no stim

    Thresholds are passed via healthy_baseline dict:
        healthy_rate (Hz, default ~10)
        ref_burst_lv, ref_burst_lv_std (MEASURED; no hardcoded 0.3 default)
    Triggers:
        md_rate < healthy_rate * 0.6 -> under_gating       (RATE axis)
        burst_lv > rigidity_lv_thresh -> rigidity           (rate-decorrelated SHAPE axis, R22 fix)

    Shuffled-label specificity control: pass `shuffle_labels=True` to randomly assign
    state at each decision step instead of using the classifier. This is the rescue
    collapse check in verification step 4(c).
    """
    def __init__(self, healthy_baseline: Dict[str, float],
                 amplitude=0.2, target_md_boost='md2',
                 window_substeps=50, lv_window_substeps=410, operator_lv_k=2.0, decision_every_substeps=25,
                 burst_isi_ms=25.0, burst_size=2, burst_reset_silence_ms=50.0,
                 shuffle_labels=False, n_md=60, n_md1=30, device='cpu', seed=None,
                 undergating_hold_factor=1.0, undergating_factor=0.6, proportional_gain=0.0,
                 baseline_amp=0.0, healthy_gate_factor=1.0, balance_gain=0.0, healthy_balance=-5.0, read_biomarker=None,
                 lv_proportional=False, lv_dose_hi=1.040, lv_dose_lo=0.643, lv_dose_max=0.90, blank_substeps=0, lv_slew_frac=0.0, rate_deviation=False, lv_bstep_override=None,
                 candidate_proportional=False, candidate_gain=1.0, candidate_setpoint=0.0, candidate_dose_max=0.90,
                 lv_epoch_gate=False, lv_epoch_gate_min_samples=2, lv_epoch_gate_window=6,
                 icoh_n_realizations=8, icoh_window=820, icoh_nperseg=64, icoh_agg='mean',
                 fused_markers=None, fused_calibration=None, fused_thresh=None, fused_family=None,
                 candidate_slew_frac=0.0):
        # ============================ MULTIVARIATE LFP-ONLY READ ('FUSED') ============================
        # [DBS-LOOP] A fused scalar S over DEPLOYABLE (LFP-derived) markers only. S = 0 at the measured
        # healthy mean and S = 1 at the measured fault mean, by construction:
        #     z_i = (x_i - mu_H_i) / sd_H_i ;  d_i = (mu_F_i - mu_H_i) / sd_H_i
        #     S   = sum_i(d_i * z_i) / sum_i(d_i^2)
        # This is the diagonal-covariance Fisher discriminant. NOTHING IS FITTED - it is arithmetic on two
        # MEASURED distributions, so the per-marker SIGN falls out of sign(d_i) and is never typed by hand.
        # That is the direct fix for the failure class that produced a hand-typed --dbs_healthy_rate 9.70
        # (~60% above the measured 6.0795) which over-stimulated while still scoring switch_acc 0.9750.
        self.fused_markers = tuple(fused_markers) if fused_markers else ()
        self.fused_thresh = fused_thresh
        self.fused_calibration = None
        self._fused_d = {}          # marker -> signed d' (the weight AND the sign)
        self._fused_D = 0.0         # sum of d_i^2, the normaliser
        self._fused_refused = {}    # marker -> count of decisions it refused
        self._fused_n_decisions = 0
        self._fused_n_refused = 0
        # [SIGN GUARD 2026-08-14] Set unconditionally so they exist on EVERY controller, inert when no
        # fused read is declared. Defining them only inside the `if self.fused_markers:` block below would
        # make `c.fused_family` an AttributeError on an LV/ICOH controller.
        # _fused_family_checked is THREE-STATE-SAFE: False here means NOT EVALUATED, never "passed".
        self.fused_family = fused_family
        self._fused_calibration_family = None
        self._fused_family_checked = False
        self._fused_sign_source = {}   # marker -> where its expected direction came from
        if self.fused_markers:
            _EXCLUDED = {'md_rate', 'md_balance', 'LV', 'LV_EPOCH_GATED', 'SYNC', 'burst_lv', 'sync'}
            _bad = [m for m in self.fused_markers if m in _EXCLUDED]
            if _bad:
                # T14: an excluded marker in the fused set silently destroys the deployability claim.
                raise ValueError(
                    "fused_markers contains SPIKE-DERIVED marker(s) %s. A chronic DBS lead records LFP, "
                    "not sorted units, so these are not acquirable by a real device and must not enter an "
                    "LFP-only fused read. Admissible: 'gamma_pow', 'pac', 'icoh'." % _bad)
            if fused_calibration is None:
                raise ValueError(
                    "fused_markers declared but fused_calibration is None. Every fused scale/threshold must "
                    "be DERIVED from a measured healthy/fault pair with recorded provenance. There is no "
                    "default and there must not be one.")
            _cal = fused_calibration
            if isinstance(_cal, str):
                import json as _json
                with open(_cal, 'r') as _fh:
                    _cal = _json.load(_fh)
            self.fused_calibration = _cal
            for _m in self.fused_markers:
                _e = _cal.get('markers', {}).get(_m)
                if _e is None:
                    raise ValueError("fused_calibration has no entry for marker %r" % _m)
                for _k in ('mu_H', 'sd_H', 'mu_F', 'n_H', 'n_F', 'dump_H', 'dump_F', 'estimator'):
                    if _k not in _e:
                        raise ValueError(
                            "fused_calibration[%r] is missing %r. Provenance is mandatory: a calibration "
                            "without its n, its source dumps and its estimator tuple cannot be audited, and "
                            "an unauditable constant is exactly what this design exists to prevent." % (_m, _k))
                if not (_e['sd_H'] > 0):
                    raise ValueError("fused_calibration[%r] has non-positive sd_H=%r" % (_m, _e['sd_H']))
                _d = (float(_e['mu_F']) - float(_e['mu_H'])) / float(_e['sd_H'])
                self._fused_d[_m] = _d
            self._fused_D = float(sum(v * v for v in self._fused_d.values()))
            if not (self._fused_D > 0):
                raise ValueError("fused calibration gives sum(d^2)=0: every marker has zero measured effect")
            # ---------------------------------------------------------------------------------------
            # B5 / sign check. THREE STATES, NOT TWO: covered-and-agrees (pass), covered-and-disagrees
            # (raise), and NOT COVERED (raise). The third state is the reason this block was rewritten
            # on 2026-08-14: the previous form did `_EXPECT.get(_m)` against a dict holding only
            # gamma_pow/pac/icoh and skipped the check on a miss, so ANY other marker - the whole
            # MD1xMD2 relational family (bal_lr_bb, bip_rel614, bip_logpow, env_r_*, lag_md1md2,
            # plv_md1md2, md1_logpow, md2_logpow, ...) - constructed with NO sign check at all. A guard
            # that passes when it has no information is a silent pass: it converts "I could not look"
            # into "I looked and found nothing".
            #
            # THE EXPECTED DIRECTION IS FAMILY-SPECIFIC AND MUST BE READ FROM THE CALIBRATION, NOT FROM
            # A GLOBAL DICT. MEASURED: md1_logpow / md2_logpow / bip_logpow all REVERSE sign between the
            # CANON family (-1) and BN1024 (+1) - see _mech_data/_dbs_calibration/FUSED_CALIBRATION_FINAL
            # .json per_network. Because all three reverse together the effect is COMMON-MODE on that
            # network, NOT a defect of the bipolar derivation. One global sign per marker cannot express
            # that, so a per-family 'expect_sign' recorded beside the measurement is the only correct
            # source. NOTE the scope of what this catches: a per-entry expect_sign is derived from the
            # same mu_H/mu_F as d', so it detects a HAND-EDITED or MIS-TRANSCRIBED entry, while a whole
            # wrong-family calibration is caught by the FAMILY check below, not by this one.
            #
            # LEGACY registry, retained ONLY so pre-existing gamma_pow/pac/icoh configs keep their
            # established behaviour unchanged. IT IS NOT EXTENDED. A marker outside it must carry its own
            # MEASURED 'expect_sign'; typing a direction here by hand would replace a silent pass with a
            # confident wrong value, which is worse.
            # PROVENANCE CAVEAT (do not read these two as measured facts): the +1 for gamma_pow and the
            # -1 for pac trace via healthy_burst_reference.json to biomarker_sweep.py's MILD-vs-SEVERE
            # contrast, NOT to a healthy-vs-fault contrast, and both are recorded EXCLUDED ("sign flips
            # across phase") in fused_calibration_ADMISSIBLE_net1_c820.json. Left in force here because
            # retiring them is a scientific ruling for the USER, not part of a guard fix.
            _EXPECT_LEGACY = {'gamma_pow': +1, 'pac': -1, 'icoh': +1}

            # FAMILY. Collect the network each marker's calibration was measured in. Markers disagreeing
            # among THEMSELVES is a mixed-family calibration and is detectable without knowing the target.
            _declared = {}
            for _m in self.fused_markers:
                _est = _cal['markers'][_m].get('estimator')
                if isinstance(_est, dict) and _est.get('network'):
                    _declared[_m] = str(_est['network'])
            _nets = set(_declared.values())
            if len(_nets) > 1:
                raise ValueError(
                    "fused_calibration is MIXED-FAMILY: markers were measured in different networks %r. "
                    "d' is family-specific (logpow markers reverse sign between families), so fusing "
                    "across families produces weights that are individually correct and jointly wrong."
                    % (_declared,))
            self._fused_calibration_family = (next(iter(_nets)) if len(_nets) == 1
                                              else (_cal.get('primary_network') or None))
            self.fused_family = fused_family
            if fused_family is None:
                # NOT EVALUATED is a third state and is recorded as such, never as a pass. Enforcing a
                # declaration unconditionally would change behaviour for every existing config, so the
                # check is opt-in and its absence is made visible instead of silent.
                self._fused_family_checked = False
            elif self._fused_calibration_family is None:
                raise ValueError(
                    "fused_family=%r was declared but the calibration names no network (no "
                    "markers[*].estimator.network and no top-level 'primary_network'), so the family "
                    "match CANNOT BE EVALUATED. Refusing rather than assuming it matches."
                    % (fused_family,))
            elif str(fused_family) != self._fused_calibration_family:
                raise ValueError(
                    "fused calibration FAMILY CROSSING: controlling %r with a calibration measured on "
                    "%r. Expected marker directions are family-specific (md1_logpow / md2_logpow / "
                    "bip_logpow reverse between CANON and BN1024), so this calibration's signs are not "
                    "valid for the network being controlled."
                    % (str(fused_family), self._fused_calibration_family))
            else:
                self._fused_family_checked = True

            # SIGN. Per-marker expected direction: the calibration is authoritative because it is
            # family-scoped; the legacy dict is the fallback for the three historical markers only.
            self._fused_sign_source = {}
            for _m, _d in self._fused_d.items():
                _exp = _cal['markers'][_m].get('expect_sign')
                _src = 'calibration.expect_sign'
                if _exp is None:
                    _exp, _src = _EXPECT_LEGACY.get(_m), 'legacy _EXPECT_LEGACY'
                if _exp is None:
                    raise ValueError(
                        "fused calibration sign check CANNOT BE EVALUATED for marker %r: its expected "
                        "direction is UNREGISTERED. The calibration entry carries no 'expect_sign' and "
                        "%r is not in the legacy registry (%s). Refusing to construct: the measured "
                        "d'=%+.4f would otherwise be used with NO sign check, which is how a backwards "
                        "calibration doses the wrong way and still looks plausible. FIX: record a "
                        "MEASURED 'expect_sign' on fused_calibration['markers'][%r] from a "
                        "healthy-vs-fault contrast IN THE FAMILY BEING CONTROLLED. Do not type a "
                        "direction by hand."
                        % (_m, _m, ', '.join(sorted(_EXPECT_LEGACY)), _d, _m))
                self._fused_sign_source[_m] = _src
                if _d != 0 and (_d > 0) != (int(_exp) > 0):
                    raise ValueError(
                        "fused calibration sign check FAILED for %r: measured d'=%+.4f but the record "
                        "(%s) says the fault moves it %s. Refusing to construct - a backwards weight "
                        "would dose the wrong way and still look plausible."
                        % (_m, _d, _src, 'UP' if int(_exp) > 0 else 'DOWN'))
            # ---------------------------------------------------------------------------------------
            if self.fused_thresh is None:
                raise ValueError(
                    "fused_thresh is None. Derive it from the measured ROC of S itself at a pre-registered "
                    "false-positive rate. Do NOT use 0.5 because it is the midpoint - a round number in an "
                    "otherwise-measured field is the hand-typed one.")
        self.candidate_slew_frac = float(candidate_slew_frac)
        self._prev_cand_dose = 0.0
        # =============================================================================================
        self.healthy_rate = float(healthy_baseline.get('healthy_rate', 10.0))
        # R22 fix: MEASURED healthy MD burst-LV reference (replaces the hardcoded burst_frac=0.3/0.34, which
        # was a rate feature in disguise). No fallback: a measured ref_burst_lv is required (one correct path).
        self.healthy_burst_lv = healthy_baseline.get('ref_burst_lv', None)
        self.healthy_burst_lv_std = healthy_baseline.get('ref_burst_lv_std', None)
        if self.healthy_burst_lv is None or self.healthy_burst_lv_std is None:
            raise ValueError(
                "ClosedLoopDBS needs a MEASURED healthy burst-LV reference (ref_burst_lv, ref_burst_lv_std) "
                "from burst_stats.healthy_reference / healthy_burst_reference.json. The hardcoded "
                "healthy_burst_frac=0.3 was removed (R22 FR-confound fix, 2026-07-24).")
        self.healthy_burst_lv = float(self.healthy_burst_lv)
        self.healthy_burst_lv_std = float(self.healthy_burst_lv_std)
        # rigidity = LV excursion above the healthy shape reference (default ref + 3 std, or supplied)
        self.rigidity_lv_thresh = float(healthy_baseline.get(
            'rigidity_threshold_lv', self.healthy_burst_lv + 3.0 * self.healthy_burst_lv_std))
        # OPERATOR-DEGRADED = LV BELOW the healthy reference (2026-07-28, DBS-LOOP): the multiplicative-gain
        # operator fault drives MD toward Poisson so the ISI-shape LV DROPS (LOOP-PROXY d=0.90, rate-twin null).
        # This is the SPIKING read of the OPERATOR (an ISI-shape statistic a rate/mean-field model cannot
        # produce), distinct from the rate axis (under_gating) and the rigidity axis (LV-too-high). It makes
        # the device READ spiking-required by construction. Threshold = healthy_lv - k*std.
        self.operator_lv_k = float(operator_lv_k)
        self.operator_lv_thresh = float(healthy_baseline.get(
            'operator_lv_thresh', self.healthy_burst_lv - self.operator_lv_k * self.healthy_burst_lv_std))
        self.amplitude = float(amplitude)
        self.target_md_boost = target_md_boost
        self.window = int(window_substeps)
        self.lv_window = int(lv_window_substeps)
        self._buf_cap = max(int(window_substeps), int(lv_window_substeps))
        self.decision_every = int(decision_every_substeps)
        # [HYSTERESIS 2026-07-31] once a fault mode fires, latch it for (hold_factor-1)*decision_every
        # extra substeps before re-deciding, to damp the read-action oscillation. 1.0 = off (current).
        self.undergating_hold_factor = float(undergating_hold_factor)
        # [2026-07-31] under_gating threshold factor (md_rate < healthy_rate*factor). Lower = fires only on
        # DEEP MD drops (fault), not healthy transients -> read specificity. 0.6 = prior hardcoded default.
        self.undergating_factor = float(undergating_factor)
        # [2026-07-31] PROPORTIONAL control: under_gating stim = proportional_gain*(healthy_rate-md_rate),
        # capped at amplitude. 0 = fixed-amp (prior behavior). Tracks time-varying fault severity.
        self.proportional_gain = float(proportional_gain)
        # [SUPERSET 2026-07-31] baseline_amp = ALWAYS-ON dose (makes controller a superset of a
        # constant-dose open loop; treats the fault-onset trial). healthy_gate_factor scales the
        # baseline on DETECTED-HEALTHY substeps (<1 spares over-stimmed healthy; 1.0 = modulation off).
        self.baseline_amp = float(baseline_amp)
        self.healthy_gate_factor = float(healthy_gate_factor)
        # [BALANCE 2026-07-31] balance-proportional dose: dose scales with (measured md_balance - healthy_balance),
        # the operator-fault readout. balance_gain<=0 -> off (use rate/fixed). healthy_balance from the healthy twin.
        self.balance_gain = float(balance_gain)
        self.healthy_balance = float(healthy_balance)
        # [READ-BIOMARKER 2026-08-03] single-signal override for the smart-sweep's read-biomarker
        # search axis. None (default) = the original LV/rate/LV cascade, unchanged. One of
        # {'md_rate','LV','md_balance'} = classify fault ONLY from that feature, reusing the EXISTING
        # 'under_gating' dosing path (downstream dosing logic is untouched).
        self.read_biomarker = read_biomarker
        # [BIOMARKER-SWEEP 2026-08-06] SYNC threshold = ref_sync - k*std (same k as the LV operator
        # read, fault direction is DOWN same as LV). No silent fallback for the SYNC arm specifically:
        # if the caller selects read_biomarker='SYNC' without a measured ref_sync, this is a config bug.
        _ref_sync = healthy_baseline.get('ref_sync', None)
        _ref_sync_std = healthy_baseline.get('ref_sync_std', None)
        if read_biomarker == 'SYNC' and (_ref_sync is None or _ref_sync_std is None):
            raise ValueError(
                "read_biomarker='SYNC' needs a MEASURED ref_sync/ref_sync_std in healthy_baseline "
                "(run build_sync_ref.py / regenerate healthy_burst_reference.json). No hardcoded fallback.")
        self.sync_thresh = float(_ref_sync - self.operator_lv_k * _ref_sync_std) if _ref_sync is not None else float('nan')
        # [BIOMARKER-SWEEP 2026-08-06] GAMMA_POW / PAC thresholds, same k-sigma convention, same no-silent-
        # fallback discipline as SYNC/LV above.
        _ref_gp = healthy_baseline.get('ref_gamma_pow', None); _ref_gp_std = healthy_baseline.get('ref_gamma_pow_std', None)
        if read_biomarker == 'GAMMA_POW' and (_ref_gp is None or _ref_gp_std is None):
            raise ValueError("read_biomarker='GAMMA_POW' needs a MEASURED ref_gamma_pow/std in healthy_baseline.")
        self.gamma_pow_thresh = float(_ref_gp + self.operator_lv_k * _ref_gp_std) if _ref_gp is not None else float('nan')
        _ref_pac = healthy_baseline.get('ref_pac', None); _ref_pac_std = healthy_baseline.get('ref_pac_std', None)
        if read_biomarker == 'PAC' and (_ref_pac is None or _ref_pac_std is None):
            raise ValueError("read_biomarker='PAC' needs a MEASURED ref_pac/std in healthy_baseline.")
        self.pac_thresh = float(_ref_pac - self.operator_lv_k * _ref_pac_std) if _ref_pac is not None else float('nan')
        # [DBS-LOOP 2026-08-07] ICOH threshold. NOT k-sigma-derived like the others: icoh's mild and severe
        # distributions were both measured directly in-family, so the threshold is set explicitly from that
        # derivation (supplied by the caller) rather than inferred from a healthy reference plus a spread
        # multiplier. No silent fallback -- selecting this read without a derived threshold is a config bug,
        # and an untraceable threshold is exactly the failure the original hi/lo values caused.
        _ref_icoh_thresh = healthy_baseline.get('icoh_thresh', None)
        if read_biomarker == 'ICOH' and _ref_icoh_thresh is None:
            raise ValueError(
                "read_biomarker='ICOH' needs an explicit icoh_thresh in healthy_baseline, derived from the "
                "measured mild/severe icoh distributions (see the ledger's derivation block). No fallback.")
        self.icoh_thresh = float(_ref_icoh_thresh) if _ref_icoh_thresh is not None else float('nan')
        # [DBS-LOOP 2026-08-07] EPOCH-GATED LV read. Within-run/within-block AUC for raw per-decision LV
        # is at chance in the cue/delay windows (a controller only ever gets a within-run comparison, and
        # cue/delay flatten to ~0.5-0.6 there) but survives at 0.85-0.97 in the fixation and response
        # windows, and a block-level classifier built from ONLY those windows hits AUC=1.000 (measured,
        # permutation p=0.001, no drift with run position). This restricts the LV read to those windows and
        # trailing-averages it, matching the measured design: min_samples=2 because the FIRST qualifying
        # sample after a severity transition is a one-substep carryover from the PREVIOUS block and is
        # measured to be INVERTED (single-sample AUC 0.14-0.17 at position 1 only; correct-direction and
        # strong from position 2 onward) -- trusting it alone would dose backwards right after every
        # transition. Ranges are this project's fixed 820-substep trial (fixation 0-40ms/response
        # 1540-1640ms, CLAUDE.md 2026-07-19 corrected task table), not a general parameter.
        self.lv_epoch_gate = bool(lv_epoch_gate)
        self.lv_epoch_gate_min_samples = int(lv_epoch_gate_min_samples)
        self._epoch_gate_window = max(1, int(lv_epoch_gate_window))
        self._epoch_gate_buffer = []  # trailing list of qualifying burst_lv values, truncated to window
        self._epoch_gate_ranges = [(0, 20), (770, 820)]  # fixation, response (substep units, 2ms/substep)
        self._trial_substeps = 820
        self._epoch_gate_logged_first = False
        self._last_error = 0.0
        self._last_balance_error = 0.0
        self._fault_hold = 0
        self.dt = 0.002
        self.burst_isi_substeps = max(1, int(round(burst_isi_ms / 1000.0 / self.dt)))
        self.burst_size = int(burst_size)
        self.burst_silence_substeps = max(1, int(round(burst_reset_silence_ms / 1000.0 / self.dt)))
        self.shuffle_labels = bool(shuffle_labels)
        # [DBS-LOOP 2026-08-04] open-loop dose playback; assigned post-construction by train_dbs.py
        self.dose_playback = None
        self._pb_idx = 0
        self.n_md = n_md
        self.n_md1 = n_md1
        self.device = device

        self.mask_md2 = _target_mask('md2', n_md, n_md1, device=device)
        self.mask_all = _target_mask('all_md', n_md, n_md1, device=device)
        # May 30 2026: honor target_md_boost so under_gating pulses can target md1 or md2 or all_md.
        self.mask_under_gating = _target_mask(target_md_boost, n_md, n_md1, device=device)

        self._spike_buffer = []  # list of [B, n_md] tensors, length <= window
        self._md_spike_prev_isi = None  # used to detect bursts: a per-neuron prev-spike-substep tracker
        # [BIOMARKER-SWEEP 2026-08-06] MD1 synaptic-current LFP-proxy buffer, same rolling cap as the
        # spike buffer. Fed by feed_lfp() from norse_lif_rnn.py, using the SAME i_syn[:, md1_slice].mean(-1)
        # expression already computed live for the offline lfp_md1 dump array (norse_lif_rnn.py:2207) --
        # this is the identical signal biomarker_sweep.py's PAC/GAMMA_POW were validated on, not a new proxy.
        self._lfp_md1_buffer = []  # list of [B] tensors, length <= window_substeps used for spectral reads
        # [READ-CONTAMINATION CHECK 2026-08-06, checker] stim-free parallel buffer, MIRRORS
        # _blank_buffer's gating exactly (same _last_emitted_dose<=0 check, same lv_window cap) so
        # GAMMA_POW/PAC/SYNC can be computed from substeps where no stimulation current was being
        # injected into the SAME population their i_syn-based LFP proxy reads -- rules out direct
        # current-injection artifact vs genuine physiological correction.
        self._lfp_md1_blank_buffer = []
        # [DBS-LOOP 2026-08-07] PFC-E LFP-proxy buffers, fed by feed_lfp_e (see that method). Only the
        # MD-PFC imaginary-coherence read uses these; every other read ignores them and they stay empty
        # unless the USER-APPROVED norse_lif_rnn.py hook is present AND this controller exposes feed_lfp_e.
        self._lfp_e_buffer = []
        self._lfp_e_blank_buffer = []
        self._icoh_logged_first = False
        # [DBS-LOOP 2026-08-07] see the SINGLE-PATIENT HONESTY note in _compute_features. 1 = the
        # deployable single-patient read (headline); >1 = a batch-averaged sensitivity analysis.
        self.icoh_n_realizations = max(1, int(icoh_n_realizations))
        # [DBS-LOOP 2026-08-10, orchestrator-approved] ESTIMATOR CONFIG for the live icoh read.
        # NULL-CALIBRATED (independent signals, true icoh==0): the old config (window 410, nperseg 100,
        # max-over-band => 7 segments) reads 0.445 on pure noise. This config (window 820, nperseg 64,
        # mean-over-band => ~24 segments) reads 0.167. That is a correctness fix AND a performance fix:
        # the proportional dose term previously had to extract a small signal riding on a large constant
        # offset (mild sat only +0.109 above floor), so lowering the floor widens the usable dynamic range.
        # COST, disclosed: an 820-substep buffer is ~1.6 s, about one trial, so the read is trial-resolution
        # by construction, and warm-up roughly doubles to ~16 decisions (still under one trial).
        self.icoh_window = int(icoh_window)
        self.icoh_nperseg = int(icoh_nperseg)
        self.icoh_agg = str(icoh_agg)
        # [ORCHESTRATOR CHECK 1] segment count must be CONSTANT after warm-up: the null floor is a function
        # of segment count, so a varying count means a MOVING floor, and a fixed threshold on a moving floor
        # is exactly what killed the LV controller. Logged per decision and asserted invariant post-warm-up.
        self._icoh_nseg_log = []
        # [ORCHESTRATOR CHECK 2] effective update rate: consecutive decisions can share a segment count and
        # therefore reuse identical data (this produced the identical-value PAIRS in the passive run), so the
        # read does not necessarily change every decision. Counts actual value changes vs decisions.
        self._icoh_n_reads = 0
        self._icoh_n_changed = 0
        self._icoh_prev_val = None

        # Pulse delivery state
        self._mode = 'intact'  # 'intact', 'under_gating', 'rigidity_silence', 'rigidity_burst'
        self._mode_remaining = 0
        self._burst_pulse_substeps_left = 0  # within rigidity burst
        self._burst_pulses_fired = 0

        # Logging
        self.state_log = []  # (substep, state)
        self.total_pulses = 0
        self.total_under_gating_decisions = 0
        self.total_operator_degraded_decisions = 0
        self.total_rigidity_decisions = 0
        self.total_intact_decisions = 0

        # Spike-time tracker for burst detection
        self._neuron_last_spike_substep = None  # [n_md] long tensor (per-batch averaged-out)
        self._substep_counter = 0

        # [DBS-LOOP 2026-08-04] LV-PROPORTIONAL (severity-titrating) dosing. Default OFF => prior
        # behaviour byte-identical. Mapping is PRE-REGISTERED and anchored to two measurements taken
        # before this path existed: LV>=lv_dose_hi -> 0 dose; LV<=lv_dose_lo -> lv_dose_max.
        # [DBS-LOOP 2026-08-04] BLANKED READ. Breaks the LV<-stim positive-feedback loop (gain +1.077>1)
        # by computing LV only from substeps with NO stim delivered -- what real closed-loop devices do.
        # 0 => disabled, behaviour identical to before.
        # [DBS-LOOP 2026-08-04] SLEW LIMIT (CHECKER option (b), SAGE-mandated as the PRIMARY hard cap).
        # Caps |d(dose)|/decision at lv_slew_frac * lv_dose_max, so the closed-loop gain is bounded by
        # construction and does NOT rely on any assumption about how fast LV relaxes. 0 = disabled.
        # [DBS-LOOP 2026-08-04] FAIR RATE KEYING (SAGE): key the rate arm on the ABSOLUTE DEVIATION
        # |md_rate - healthy_rate| rather than only on rate DROPS. A drop-keyed rate controller is a
        # strawman here because this fault RAISES MD rate (healthy 6.08 -> 13.2 mild / 31.7 severe), so
        # drop-keying can never fire. Deviation-keying is the strongest honest rate-only baseline.
        self.rate_deviation = bool(rate_deviation)
        self.lv_slew_frac = float(lv_slew_frac)
        self._prev_lv_dose = 0.0
        self.blank_substeps = int(blank_substeps)
        self._blank_buffer = []      # rolling buffer of stim-FREE [B, n_md] substeps, cap = lv_window
        self._blank_used = False     # whether the last LV came from the blanked buffer (audit)
        self.lv_proportional = bool(lv_proportional)
        self.lv_dose_hi = float(lv_dose_hi)
        self.lv_dose_lo = float(lv_dose_lo)
        self.lv_dose_max = float(lv_dose_max)
        self.lv_bstep_override = lv_bstep_override
        self._dose_clip_floor_n = 0
        self._dose_clip_ceiling_n = 0
        self._dose_mid_n = 0
        # [BENEFIT-AXIS 2026-08-06] generic candidate-proportional dose, the SAME clip-proportional shape
        # as lv_proportional above, generalized with an explicit `direction` derived MECHANICALLY from the
        # candidate's grading-axis correlation sign (checker's rule: direction=-sign(rho), fixed/known, not
        # fitted). dose = clip(candidate_gain * direction * (reading - candidate_setpoint), 0, dose_max).
        # `direction` itself is folded into candidate_gain's sign by the caller (gain is signed), so this
        # branch stays a single multiply -- no separate direction param needed at this layer.
        self.candidate_proportional = bool(candidate_proportional)
        self.candidate_gain = float(candidate_gain)          # SIGNED: already includes direction
        self.candidate_setpoint = float(candidate_setpoint)
        self.candidate_dose_max = float(candidate_dose_max)
        self._last_candidate_dose = 0.0
        self.candidate_dose_log = []   # (substep, reading, dose) per decision
        self._last_lv = float('nan')
        self._last_lv_dose = 0.0
        # [DBS-LOOP 2026-08-04, CHECKER] Track the REALISED delivered dose so the pre-registered saturation
        # check (mild realised dose < severe realised dose) and the dose-fidelity half of the read-accuracy
        # decomposition are computable. The commanded dose is NOT sufficient: blanking windows and intact
        # gating both zero the emission, and with slew the delivered history is not a pure function of the
        # logged burst_lv. Accumulated between decisions and logged as a mean per decision window.
        self._emit_accum = 0.0
        self._emit_count = 0
        self.lv_dose_log = []   # (substep, lv, dose) per decision -- the tracking read
        self._rng = np.random.default_rng(seed if seed is not None else 0)

    def feed_lfp(self, md1_lfp):
        """Called by the model forward loop each substep with the [B] MD1 synaptic-current LFP proxy
        (i_syn[:, md1_slice].mean(-1), the identical live signal the offline lfp_md1 dump uses). Rolling
        buffer, capped to the spectral read window (reuses window_substeps -- long enough for gamma/theta
        resolution at fs=500Hz, e.g. 50 substeps = 100ms = 5 gamma cycles at 50Hz)."""
        self._lfp_md1_buffer.append(md1_lfp.detach())
        # Reuse lv_window (820ms default) -- same rolling-buffer convention as the LV read, already long
        # enough for theta (4-8Hz, period 125-250ms -> 3-6 cycles) and gamma (30-80Hz, plenty of cycles).
        # [DBS-LOOP 2026-08-10] ICOH needs a LONGER buffer than lv_window to reach a usable segment count
        # (see _icoh_cap). Applied ONLY when ICOH is the selected read, so GAMMA_POW/PAC -- which consume
        # the WHOLE buffer unsliced -- are byte-for-byte unaffected in every non-ICOH run.
        _cap = self._icoh_cap()
        if len(self._lfp_md1_buffer) > _cap:
            self._lfp_md1_buffer.pop(0)
        # [READ-CONTAMINATION CHECK 2026-08-06] stim-free parallel buffer, identical gate to feed_spikes'
        # _blank_buffer (_last_emitted_dose<=0 means the PREVIOUS substep delivered no stimulation).
        if self.blank_substeps > 0 and float(getattr(self, '_last_emitted_dose', 0.0)) <= 0.0:
            self._lfp_md1_blank_buffer.append(md1_lfp.detach())
            if len(self._lfp_md1_blank_buffer) > _cap:
                self._lfp_md1_blank_buffer.pop(0)

    def feed_lfp_e(self, e_lfp):
        """[DBS-LOOP 2026-08-07] Called each substep with the [B] PFC-E synaptic-current LFP proxy
        (i_syn[:, E_idx].mean(-1)), fed by the USER-APPROVED feed_lfp_e hook in norse_lif_rnn.py. Needed
        only for the MD-PFC IMAGINARY-COHERENCE read, which is cross-region and therefore needs a PFC
        signal as well as the MD1 signal feed_lfp already supplies. Same rolling-buffer convention and
        same blanked-parallel-buffer gate as feed_lfp, so the icoh read inherits blanking automatically."""
        _cap = self._icoh_cap()
        self._lfp_e_buffer.append(e_lfp.detach())
        if len(self._lfp_e_buffer) > _cap:
            self._lfp_e_buffer.pop(0)
        if self.blank_substeps > 0 and float(getattr(self, '_last_emitted_dose', 0.0)) <= 0.0:
            self._lfp_e_blank_buffer.append(e_lfp.detach())
            if len(self._lfp_e_blank_buffer) > _cap:
                self._lfp_e_blank_buffer.pop(0)

    def _icoh_cap(self):
        """[DBS-LOOP 2026-08-10] Rolling-buffer cap. ICOH runs need `icoh_window` (820) to reach ~24 Welch
        segments; every other read keeps `lv_window` exactly as before, so this cannot perturb GAMMA_POW/PAC
        (which consume the whole buffer unsliced) or any historical config."""
        # [DBS-LOOP fused] Size the cap from the WINDOW REQUIREMENTS of the declared read, never from a
        # NAME. Keying off the string 'ICOH' meant read_biomarker='FUSED' silently dropped the cap to
        # lv_window, so _n_pair could never reach icoh_window, the warm-up check never passed, and icoh was
        # permanently NaN with no error and no log line.
        _needs_icoh = (self.read_biomarker == 'ICOH'
                       or (self.read_biomarker == 'FUSED' and 'icoh' in self.fused_markers))
        return self.icoh_window if _needs_icoh else self.lv_window

    def feed_spikes(self, md_spikes):
        """Called by the model forward loop each substep with the [B, n_md] MD spike vector."""
        # Maintain rolling window (sized for the LV window, which is longer than the rate window)
        self._spike_buffer.append(md_spikes.detach())
        if len(self._spike_buffer) > self._buf_cap:
            self._spike_buffer.pop(0)
        # [DBS-LOOP 2026-08-04] blanked read: keep a parallel buffer of ONLY stim-free substeps.
        # _last_emitted_dose is set by __call__ for the PREVIOUS substep; 0 => that substep was silent.
        if self.blank_substeps > 0 and float(getattr(self, '_last_emitted_dose', 0.0)) <= 0.0:
            self._blank_buffer.append(md_spikes.detach())
            if len(self._blank_buffer) > self.lv_window:
                self._blank_buffer.pop(0)

        # Update last-spike-substep tracker for burst detection (use batch mean).
        if self._neuron_last_spike_substep is None:
            self._neuron_last_spike_substep = torch.full(
                (md_spikes.shape[-1],), -1, dtype=torch.long, device=md_spikes.device,
            )
        with torch.no_grad():
            fired = md_spikes.mean(dim=0) > 0.5
            self._neuron_last_spike_substep[fired] = self._substep_counter

        self._substep_counter += 1

    def _compute_lfp_features(self) -> Dict[str, float]:
        """[DBS-LOOP fused] The LFP-derived markers, extracted VERBATIM from _compute_features so
        they can be computed WITHOUT the spike buffer. A chronic DBS lead records LFP, not sorted
        units, so gating these behind _spike_buffer made LFP-only operation impossible in code.
        Body unchanged - this is a move, not a rewrite."""
        # [BIOMARKER-SWEEP 2026-08-06] GAMMA_POW (relative gamma-band power, Welch) and PAC (theta-gamma
        # phase-amplitude coupling, Tort modulation index) of the MD1 LFP proxy. Same fs=500Hz (dt=2ms),
        # same band defs and estimator as biomarker_sweep.py (which validated these against the real dump
        # offline: AUC=0.931 / 1.000). Computed causally from self._lfp_md1_buffer (fed by feed_lfp each
        # substep), averaged across a small batch-trial subsample -- same convention as burst_lv's batch
        # subsampling above, NOT a held-out dump.
        gamma_pow = float('nan'); pac_val = float('nan')
        try:
            # [READ-CONTAMINATION CHECK 2026-08-06] prefer the stim-free blanked buffer once it has
            # enough samples, same preference-order pattern as the LV read's blanked buffer.
            _use_blank_lfp = (self.blank_substeps > 0 and len(self._lfp_md1_blank_buffer) >= 64)
            _lfp_src = self._lfp_md1_blank_buffer if _use_blank_lfp else self._lfp_md1_buffer
            self._last_gamma_used_blank = bool(_use_blank_lfp)  # audit flag
            if len(_lfp_src) >= 64:  # need enough samples for filtfilt + a few gamma cycles
                from scipy import signal as _sig
                lfp_stack = torch.stack(_lfp_src, dim=0).detach().cpu().numpy()  # [T', B]
                Bn2 = lfp_stack.shape[1]; bstep2 = max(1, Bn2 // 8)
                gp_vals, pac_vals = [], []
                _FS = 1.0 / self.dt  # 500 Hz
                for b in range(0, Bn2, bstep2):
                    lmd = lfp_stack[:, b].astype(np.float64)
                    if lmd.std() < 1e-12:
                        continue
                    f2, Pxx = _sig.welch(lmd, fs=_FS, nperseg=min(256, len(lmd)))
                    gmask2 = (f2 >= 30) & (f2 <= 80)
                    if gmask2.any() and Pxx.sum() > 0:
                        gp_vals.append(float(Pxx[gmask2].sum() / (Pxx.sum() + 1e-12)))
                    try:
                        ny = _FS / 2
                        bt, at = _sig.butter(4, [4 / ny, 8 / ny], btype='band')
                        th = _sig.filtfilt(bt, at, lmd)
                        bg, ag = _sig.butter(4, [30 / ny, 80 / ny], btype='band')
                        ga = _sig.filtfilt(bg, ag, lmd)
                        phase = np.angle(_sig.hilbert(th)); amp = np.abs(_sig.hilbert(ga))
                        nbins = 18
                        edges = np.linspace(-np.pi, np.pi, nbins + 1)
                        which = np.clip(np.digitize(phase, edges) - 1, 0, nbins - 1)
                        mamp = np.array([amp[which == k].mean() if (which == k).any() else 0.0 for k in range(nbins)])
                        pr = mamp / (mamp.sum() + 1e-12); pr = np.clip(pr, 1e-12, None)
                        H = -np.sum(pr * np.log(pr)); Hmax = np.log(nbins)
                        pac_vals.append(float((Hmax - H) / Hmax))
                    except Exception:
                        pass
                if gp_vals:
                    gamma_pow = float(np.mean(gp_vals))
                if pac_vals:
                    pac_val = float(np.mean(pac_vals))
        except Exception:
            pass

        # [DBS-LOOP 2026-08-07] MD-PFC IMAGINARY COHERENCE, the claim-3 controller read. Uses the SAME
        # estimator as realism_battery.md_pfc_coherence (Welch/csd, icoh = |Pxy.imag|/sqrt(Pxx*Pyy), max
        # over the (6,14) and (15,30) Hz bands), so the live read and every offline number in the
        # provenance table are the same quantity. Computed PER BATCH-TRIAL then averaged, matching the
        # per-trial convention the offline AUCs were measured with (NOT the stock function's
        # average-spectra-then-cohere, which yields one number per dump and cannot be thresholded).
        # Blanked buffers preferred, same gate as the LV/GAMMA reads. Structural note: icoh discards the
        # zero-lag component by construction, which is exactly the component our own shared-input
        # stimulation adds -- measured absolute-level shift under active dosing is -8.4% (cue) / +2.7%
        # (delay), versus LV's shift that crossed below its own passive floor.
        icoh_val = float('nan')
        try:
            _use_blank_icoh = (self.blank_substeps > 0
                               and len(self._lfp_md1_blank_buffer) >= 100
                               and len(self._lfp_e_blank_buffer) >= 100)
            _src_md1 = self._lfp_md1_blank_buffer if _use_blank_icoh else self._lfp_md1_buffer
            _src_e = self._lfp_e_blank_buffer if _use_blank_icoh else self._lfp_e_buffer
            self._last_icoh_used_blank = bool(_use_blank_icoh)
            _n_pair = min(len(_src_md1), len(_src_e))
            # [WARM-UP REFUSAL, DBS-LOOP 2026-08-10] require the FULL buffer before the read is trusted.
            # A partially-filled buffer yields few Welch segments and the estimator is severely biased
            # upward there (measured: 1 segment reads 0.96 on TRUE-ZERO signals). Dosing on that is a real
            # device failure mode, the same shape as the LV over-dosing already diagnosed, not a
            # simulation artifact. Below the bar the read returns NaN => no dose.
            if _n_pair >= self.icoh_window:
                from scipy import signal as _sig2
                _md1_stack = torch.stack(_src_md1[-_n_pair:], dim=0).detach().cpu().numpy()  # [T', B]
                _e_stack = torch.stack(_src_e[-_n_pair:], dim=0).detach().cpu().numpy()      # [T', B]
                _FS2 = 1.0 / self.dt
                _nper2 = min(self.icoh_nperseg, _n_pair)
                # scipy welch/csd default noverlap = nperseg//2
                _nseg = 1 + (_n_pair - _nper2) // max(1, _nper2 - _nper2 // 2)
                self._icoh_nseg_log.append(int(_nseg))
                # [DBS-LOOP 2026-08-07] SINGLE-PATIENT HONESTY KNOB. `icoh_n_realizations` = how many
                # parallel batch elements ("independent brains") the read averages over. A REAL DEVICE HAS
                # ONE PATIENT, so n=1 is the deployable read; the default 8 buys ~sqrt(8)~2.8x SNR no
                # implant can have. n=1 => bstep3=Bn3 => the loop visits b=0 only. Named by realization
                # count rather than by stride because `--dbs_lv_bstep_override`'s own help text describes
                # its stride semantics ambiguously ("1=every batch element individually, i.e. no
                # cross-realization pooling" -- but stride 1 visits ALL elements, i.e. MAXIMUM pooling);
                # this flag states the quantity that actually matters and cannot be read backwards.
                Bn3 = min(_md1_stack.shape[1], _e_stack.shape[1])
                _n_real = max(1, int(getattr(self, 'icoh_n_realizations', 8)))
                bstep3 = max(1, Bn3 // _n_real) if _n_real > 1 else Bn3
                _ic_vals = []
                for b in range(0, Bn3, bstep3):
                    xm = _md1_stack[:, b].astype(np.float64); ye = _e_stack[:, b].astype(np.float64)
                    if xm.std() < 1e-12 or ye.std() < 1e-12:
                        continue
                    xm = xm - xm.mean(); ye = ye - ye.mean()
                    f3, Pxx3 = _sig2.welch(xm, fs=_FS2, nperseg=_nper2)
                    _, Pyy3 = _sig2.welch(ye, fs=_FS2, nperseg=_nper2)
                    _, Pxy3 = _sig2.csd(xm, ye, fs=_FS2, nperseg=_nper2)
                    _ic = np.abs(Pxy3.imag) / (np.sqrt(Pxx3 * Pyy3) + 1e-20)
                    # mean-over-band by default: MAX over ~20 noisy in-band bins is what inflates the null
                    # floor (0.445 vs 0.283 at the same segment count). 'max' retained for back-compat.
                    _agg = (np.max if self.icoh_agg == 'max' else np.mean)
                    _band_peaks = [float(_agg(_ic[(f3 >= lo) & (f3 <= hi)]))
                                   for lo, hi in ((6, 14), (15, 30)) if ((f3 >= lo) & (f3 <= hi)).any()]
                    if _band_peaks:
                        _ic_vals.append(float(max(_band_peaks)))
                if _ic_vals:
                    icoh_val = float(np.mean(_ic_vals))
                    self._icoh_n_reads += 1
                    if self._icoh_prev_val is not None and icoh_val != self._icoh_prev_val:
                        self._icoh_n_changed += 1
                    self._icoh_prev_val = icoh_val
        except Exception:
            icoh_val = float('nan')

        return {'gamma_pow': gamma_pow, 'pac': pac_val, 'icoh': icoh_val}

    def _is_lfp_only(self) -> bool:
        """True when the declared read needs NO spike data. Used to bypass the spike-buffer gates, which
        would otherwise make an 'LFP-only' controller impossible to run without sorted units - i.e. would
        make the deployability claim false in code."""
        if self.read_biomarker == 'FUSED':
            return bool(self.fused_markers) and all(
                m in ('gamma_pow', 'pac', 'icoh') for m in self.fused_markers)
        return self.read_biomarker in ('GAMMA_POW', 'PAC', 'ICOH')

    def _compute_features(self) -> Dict[str, float]:
        if len(self._spike_buffer) < 5:
            # [DBS-LOOP fused] The LFP markers do not depend on the spike buffer, so an LFP-only read must
            # NOT be gated behind it. Previously this early return omitted gamma_pow/pac/icoh entirely and
            # _classify's own gate keyed off the SPIKE buffer length, which together made a unit-free device
            # unable to reach any LFP read at all.
            if self._is_lfp_only():
                _lf = self._compute_lfp_features()
                _lf.update({'md_rate': float('nan'), 'burst_lv': float('nan'), 'burst_lv_nused': 0,
                            'n_samples': max(len(self._lfp_md1_buffer), 5) if self._lfp_md1_buffer else 0,
                            'lfp_only': True})
                return _lf
            return {'md_rate': 0.0, 'burst_lv': float('nan'), 'burst_lv_nused': 0, 'n_samples': len(self._spike_buffer)}
        stacked = torch.stack(self._spike_buffer, dim=0)  # [T, B, n_md]
        n_substeps = stacked.shape[0]
        # RATE axis: mean MD firing over the (last-window) buffer.
        rate_slice = stacked[-self.window:]
        spikes_per_neuron = rate_slice.sum(dim=(0, 1)) / float(rate_slice.shape[1])  # [n_md]
        md_rate = float(spikes_per_neuron.mean().item() / (rate_slice.shape[0] * self.dt))  # Hz
        # [BALANCE 2026-07-31] MD1/MD2 rate balance = the measure-sweep winner for the operator fault
        # (the fault differentially hits MD1->PV vs MD2->VIP; md_balance tracks it, md_rate does not).
        _n1 = int(getattr(self, 'n_md1', spikes_per_neuron.shape[0] // 2))
        _dur = rate_slice.shape[0] * self.dt
        md1_rate = float(spikes_per_neuron[:_n1].mean().item() / _dur)
        md2_rate = float(spikes_per_neuron[_n1:].mean().item() / _dur)
        md_balance = md1_rate - md2_rate  # healthy ~ -5 Hz; the operator fault raises it (less negative)

        # SPIKING OPERATOR READ (2026-07-28, DBS-LOOP): rate-decorrelated per-neuron Shinomoto LV over the LV
        # window. FIXES the batch-pooling artifact (the old code OR-ed spikes across the batch -> a near-
        # continuous population train -> LV~0.3, NOT the per-neuron ISI LV; that made the LV axis non-functional
        # and it triggered on LV-too-HIGH while the OPERATOR fault drives LV DOWN). Compute LV per (batch,neuron)
        # from raw spike times over lv_window, average over units with >=3 spikes = the offline
        # burst_stats.md_burst_biomarker definition, rate-invariant by construction. Batch subsampled (<=16) to
        # bound the per-decision python cost.
        # [DBS-LOOP 2026-08-04] BLANKED READ: prefer stim-free substeps so the LV read does not depend on
        # the controller's own output (loop gain -> ~0). Falls back to the normal buffer until enough
        # stim-free samples have accumulated.
        if self.blank_substeps > 0 and len(self._blank_buffer) >= max(20, self.lv_window // 4):
            sp = torch.stack(self._blank_buffer[-self.lv_window:], dim=0).detach().cpu().numpy()
            self._blank_used = True
        else:
            sp = stacked[-self.lv_window:].detach().cpu().numpy()  # [T', B, n_md]
            self._blank_used = False
        Bn = sp.shape[1]; bstep = max(1, Bn // 16) if self.lv_bstep_override is None else max(1, int(self.lv_bstep_override))
        lvs = []
        for b in range(0, Bn, bstep):
            xb = sp[:, b, :]
            for nrn in range(xb.shape[1]):
                st = np.flatnonzero(xb[:, nrn] > 0.5)
                if st.size < 3:
                    continue
                isi = np.diff(st).astype(np.float64)
                a, c = isi[:-1], isi[1:]
                lvs.append(3.0 * float(np.mean(((a - c) / (a + c + 1e-12)) ** 2)))
        burst_lv = float(np.mean(lvs)) if lvs else float('nan')

        # [BIOMARKER-SWEEP 2026-08-06] SYNC axis: mean pairwise Pearson r of 20ms-binned (10-substep)
        # spike counts, pooled MD1+MD2, ONE trial (matches biomarker_sweep.py's per-trial-sample
        # definition exactly, sampled causally from THIS decision's rolling buffer, not a held-out dump).
        # AUC=0.646 mild-vs-severe (block-level bootstrap, n=24 blocks) and permutation p=0.039 vs an
        # LV-controlled residual -- weaker detector than LV alone but carries information LV does not.
        sync_val = float('nan')
        try:
            pooled_np = sp[:, 0, :] if sp.ndim == 3 else None  # sp = the LV-window slice, [T', B, n_md]
            if pooled_np is not None:
                Ssub = pooled_np.shape[0]
                nbin = Ssub // 10
                if nbin >= 2:
                    binned = pooled_np[:nbin * 10].reshape(nbin, 10, -1).sum(axis=1)
                    ncell = binned.shape[1]
                    csub = self._rng.choice(ncell, size=min(40, ncell), replace=False)
                    Xs = binned[:, csub].astype(np.float64)
                    Xs = Xs[:, Xs.std(axis=0) > 1e-9]
                    if Xs.shape[1] >= 2:
                        Cm = np.corrcoef(Xs.T)
                        iu = np.triu_indices_from(Cm, k=1)
                        sync_val = float(np.nanmean(Cm[iu]))
        except Exception:
            sync_val = float('nan')

        # [DBS-LOOP fused] moved out to _compute_lfp_features() so an LFP-only read can reach these.
        _lfpf = self._compute_lfp_features()
        gamma_pow = _lfpf['gamma_pow']; pac_val = _lfpf['pac']; icoh_val = _lfpf['icoh']
        return {'md_rate': md_rate, 'md1_rate': md1_rate, 'md2_rate': md2_rate, 'md_balance': md_balance,
                'burst_lv': burst_lv, 'burst_lv_nused': len(lvs), 'n_samples': n_substeps, 'sync': sync_val,
                'gamma_pow': gamma_pow, 'pac': pac_val, 'icoh': icoh_val}

    def _fused_score(self, feats: Dict[str, float]) -> float:
        """Fused fault score S over the declared LFP-only markers.

        S = sum_i(d_i * z_i) / sum_i(d_i^2), with z_i the marker's z-score against its MEASURED healthy
        mean/sd and d_i its MEASURED signed effect size. S = 0 at the healthy mean, S = 1 at the fault mean.

        QUORUM-REFUSE: if ANY declared marker is non-finite (buffer not primed, flat trace, estimator raised)
        the score is NaN and the controller does not dose. Renormalising over the finite subset would keep
        S=0/S=1 anchored but CHANGE THE VARIANCE OF S, so a fixed threshold would carry a different
        false-positive rate on a different subset, with nothing on the face of the number to show it. A
        controller that was blind for 40% of decisions must not be reported as one that chose not to dose.
        """
        self._fused_n_decisions += 1
        num = 0.0
        for m in self.fused_markers:
            x = feats.get(m, float('nan'))
            if not (x == x):  # NaN
                self._fused_refused[m] = self._fused_refused.get(m, 0) + 1
                self._fused_n_refused += 1
                self._last_fused_refused_by = m
                return float('nan')
            e = self.fused_calibration['markers'][m]
            z = (float(x) - float(e['mu_H'])) / float(e['sd_H'])
            num += self._fused_d[m] * z
        s = num / self._fused_D
        self._last_fused_score = s
        return s

    def fused_refusal_report(self) -> Dict[str, float]:
        """Per-marker refusal tally. Report this with every fused result: a run where a marker refused
        often is a run that was BLIND, not a run that decided not to act, and the two must never be
        collapsed into one number."""
        n = max(1, self._fused_n_decisions)
        return {'n_decisions': self._fused_n_decisions,
                'n_refused': self._fused_n_refused,
                'refused_frac': self._fused_n_refused / n,
                'by_marker': dict(self._fused_refused),
                'weights_d': dict(self._fused_d)}

    def _classify(self, feats: Dict[str, float]) -> str:
        if self.shuffle_labels:
            return self._rng.choice(['intact', 'operator_degraded', 'under_gating', 'rigidity'])
        if feats.get('n_samples', 0) < 5 and not feats.get('lfp_only', False):
            return 'intact'
        if self.read_biomarker == 'FUSED':
            _s = self._fused_score(feats)
            return 'under_gating' if (_s == _s and _s > self.fused_thresh) else 'intact'
        if self.read_biomarker is not None:
            rb = self.read_biomarker
            if rb == 'md_rate':
                is_fault = feats['md_rate'] < self.healthy_rate * self.undergating_factor
            elif rb == 'LV':
                _lv = feats.get('burst_lv', float('nan'))
                is_fault = np.isfinite(_lv) and _lv < self.operator_lv_thresh
            elif rb == 'md_balance':
                is_fault = feats.get('md_balance', self.healthy_balance) > self.healthy_balance
            elif rb == 'SYNC':
                # [BIOMARKER-SWEEP 2026-08-06] fault DROPS population synchrony (biomarker_sweep.py:
                # mild=0.158, severe=0.116, AUC=0.646, permutation p=0.039 vs LV-controlled residual --
                # weaker single-measure detector than LV but carries information LV does not).
                _sy = feats.get('sync', float('nan'))
                is_fault = np.isfinite(_sy) and _sy < self.sync_thresh
            elif rb == 'GAMMA_POW':
                # fault RAISES relative gamma power (biomarker_sweep.py: mild=0.048, severe=0.061, AUC=0.931)
                _gp = feats.get('gamma_pow', float('nan'))
                is_fault = np.isfinite(_gp) and _gp > self.gamma_pow_thresh
            elif rb == 'PAC':
                # fault DROPS theta-gamma PAC (biomarker_sweep.py: mild=0.00595, severe=0.00338, AUC=1.000)
                _pc = feats.get('pac', float('nan'))
                is_fault = np.isfinite(_pc) and _pc < self.pac_thresh
            elif rb == 'ICOH':
                # [DBS-LOOP 2026-08-07] MD-PFC imaginary coherence. Fault RAISES icoh (measured, this
                # family: passive healthy 0.473 -> passive faulted 0.816 in the cue window; mild-block
                # 0.509 -> severe-block 0.859 within-run), OPPOSITE direction to LV/SYNC/PAC, so the
                # comparison is `>` not `<`. Threshold supplied via healthy_baseline['icoh_thresh']
                # (derived from the measured mild/severe distributions, never guessed -- see the ledger's
                # derivation block). NaN (buffer not yet primed) is NOT fault: no signal means no action.
                _ic = feats.get('icoh', float('nan'))
                is_fault = np.isfinite(_ic) and _ic > self.icoh_thresh
            elif rb == 'LV_EPOCH_GATED':
                # [DBS-LOOP 2026-08-07] same LV-scaled quantity and threshold convention as 'LV' (fault
                # DROPS it), but read from the epoch-gated trailing mean instead of the raw instantaneous
                # value -- see __init__ note. NaN (buffer not yet primed with lv_epoch_gate_min_samples)
                # is NOT fault: no signal yet means no action, matching the candidate_proportional
                # dosing path's own NaN->zero-dose fallback.
                _lveg = feats.get('burst_lv_epoch_gated', float('nan'))
                is_fault = np.isfinite(_lveg) and _lveg < self.operator_lv_thresh
            else:
                raise ValueError(f"unknown read_biomarker {rb!r}")
            return 'under_gating' if is_fault else 'intact'
        md_rate = feats['md_rate']
        burst_lv = feats.get('burst_lv', float('nan'))
        # Decision 1 (SPIKING OPERATOR axis, PRIMARY, rate-decorrelated): the multiplicative-gain operator fault
        # drives MD toward Poisson so the ISI-shape LV drops BELOW the healthy reference -> operator_degraded.
        # LV is an ISI-shape statistic a rate/mean-field model cannot produce -> this read is spiking-required.
        if np.isfinite(burst_lv) and burst_lv < self.operator_lv_thresh:
            return 'operator_degraded'
        # Decision 2 (RATE axis, mean-field-reproducible): MD hypoactivity -> under_gating.
        if md_rate < self.healthy_rate * self.undergating_factor:
            return 'under_gating'
        # Decision 3 (SHAPE axis): excess ISI irregularity/bursting (LV too high) -> rigidity.
        if np.isfinite(burst_lv) and burst_lv > self.rigidity_lv_thresh:
            return 'rigidity'
        return 'intact'

    def __call__(self, frame_idx, substep_idx):
        global_substep = frame_idx * 10 + substep_idx
        if self._fault_hold > 0:
            self._fault_hold -= 1

        # Decision point: re-classify state every `decision_every` substeps,
        # but only when not actively delivering rigidity burst (silence or burst phase).
        in_active_burst = self._mode in ('rigidity_silence', 'rigidity_burst')
        if global_substep % self.decision_every == 0 and not in_active_burst and self._fault_hold <= 0:
            feats = self._compute_features()
            # [DBS-LOOP 2026-08-07] LIVE-PATH DIAGNOSTIC for the USER-APPROVED feed_lfp_e hook. Proves,
            # once per run, that PFC-E current actually reached the controller and that a real icoh value
            # was computed from it -- a silent empty _lfp_e_buffer would otherwise leave icoh permanently
            # NaN and the controller permanently inert, which reads as "no benefit" rather than "not wired".
            if self.read_biomarker == 'ICOH' and not self._icoh_logged_first:
                _ic_dbg = feats.get('icoh', float('nan'))
                if np.isfinite(_ic_dbg):
                    self._icoh_logged_first = True
                    _ns = self._icoh_nseg_log[-1] if self._icoh_nseg_log else -1
                    print(f"[DBS-LOOP ICOH] read is LIVE: first finite icoh={_ic_dbg:.4f} at "
                          f"global_substep={global_substep} | lfp_e_buffer={len(self._lfp_e_buffer)} "
                          f"lfp_md1_buffer={len(self._lfp_md1_buffer)} "
                          f"blanked={getattr(self, '_last_icoh_used_blank', None)} "
                          f"thresh={self.icoh_thresh:.4f} | ESTIMATOR window={self.icoh_window} "
                          f"nperseg={self.icoh_nperseg} agg={self.icoh_agg} n_realizations="
                          f"{self.icoh_n_realizations} segments={_ns}", flush=True)
            # [DBS-LOOP 2026-08-07] EPOCH-GATED LV: update the trailing buffer only on decisions that fall
            # in the fixation/response windows, then expose the trailing mean as a new feature key so the
            # existing generic candidate_proportional dosing path can read it unchanged (see __init__ note).
            if self.lv_epoch_gate:
                _within_trial = global_substep % self._trial_substeps
                _in_gate_epoch = any(lo <= _within_trial < hi for lo, hi in self._epoch_gate_ranges)
                _raw_lv = feats.get('burst_lv', float('nan'))
                if _in_gate_epoch and _raw_lv == _raw_lv:  # not NaN
                    self._epoch_gate_buffer.append(_raw_lv)
                    if len(self._epoch_gate_buffer) > self._epoch_gate_window:
                        self._epoch_gate_buffer = self._epoch_gate_buffer[-self._epoch_gate_window:]
                if len(self._epoch_gate_buffer) >= self.lv_epoch_gate_min_samples:
                    feats['burst_lv_epoch_gated'] = float(np.mean(self._epoch_gate_buffer))
                    if not self._epoch_gate_logged_first:
                        self._epoch_gate_logged_first = True
                        print(f"[DBS-LOOP EPOCH-GATE] LV_EPOCH_GATED path is LIVE: first trusted read at "
                              f"global_substep={global_substep} (within_trial={_within_trial}), "
                              f"n_buffered={len(self._epoch_gate_buffer)}, "
                              f"gated_value={feats['burst_lv_epoch_gated']:.4f}", flush=True)
                else:
                    feats['burst_lv_epoch_gated'] = float('nan')
            state = self._classify(feats)
            _realised = (self._emit_accum / self._emit_count) if self._emit_count else 0.0  # realised_dose
            # [DBS-LOOP 2026-08-04] WIDENED RECORD. Cols 0-4 unchanged for backward compatibility;
            # 5+ are appended. md1/md2/balance were already computed above and were being discarded.
            # [BENEFIT-AXIS DIAGNOSTIC 2026-08-06, SAGE+checker] [11] raw candidate reading (SYNC/
            # GAMMA_POW/PAC, whichever read_biomarker names) -- needed to test the read-contamination
            # hypothesis (does the stimulation's own dose suppress the biomarker it reads?), which the
            # dose column alone cannot answer since dose is a DERIVED, clipped function of the reading.
            _raw_reading = float('nan')
            if self.read_biomarker is not None:
                _feat_key = {'SYNC': 'sync', 'GAMMA_POW': 'gamma_pow', 'PAC': 'pac', 'md_rate': 'md_rate', 'LV': 'burst_lv', 'LV_EPOCH_GATED': 'burst_lv_epoch_gated', 'ICOH': 'icoh', 'FUSED': '__fused__'}.get(self.read_biomarker)  # [PI-HIT6-Q2 FIX + SAGE-2x2 FIX 2026-08-06, DBS-LOOP] md_rate and LV both wired into the generic candidate_proportional controller, isolating TUNING confound from READ confound. [DBS-LOOP 2026-08-07] LV_EPOCH_GATED added: within-run/block-level validated read, see __init__ note.
                if _feat_key:
                    _raw_reading = float(feats.get(_feat_key, float('nan')))
            self.state_log.append([global_substep, state, feats.get('md_rate', 0.0),
                                   feats.get('burst_lv', float('nan')), float(_realised),
                                   feats.get('md1_rate', float('nan')),
                                   feats.get('md2_rate', float('nan')),
                                   feats.get('md_balance', float('nan')),
                                   int(feats.get('burst_lv_nused', 0)),
                                   int(bool(getattr(self, '_blank_used', False))),
                                   float('nan'),  # [10] commanded_dose, filled in below
                                   _raw_reading])  # [11] raw candidate reading
            self._emit_accum = 0.0; self._emit_count = 0
            # [DBS-LOOP 2026-08-04] LV-proportional dose, recomputed at each decision from the CURRENT LV.
            # [DBS-LOOP 2026-08-04] PLAYBACK OVERRIDE (open-loop; read logged but not acted on).
            if self.dose_playback is not None:
                _pd = float(self.dose_playback[self._pb_idx % len(self.dose_playback)])
                self._pb_idx += 1
                self._last_lv = feats.get('burst_lv', float('nan'))
                self._last_lv_dose = _pd
                self._prev_lv_dose = _pd
                try:
                    self.state_log[-1][10] = _pd
                except Exception:
                    pass
                self.lv_dose_log.append((global_substep, float(self._last_lv), _pd))
            elif self.candidate_proportional:
                _feat_key = {'SYNC': 'sync', 'GAMMA_POW': 'gamma_pow', 'PAC': 'pac', 'md_rate': 'md_rate', 'LV': 'burst_lv', 'LV_EPOCH_GATED': 'burst_lv_epoch_gated', 'ICOH': 'icoh', 'FUSED': '__fused__'}.get(self.read_biomarker)  # [PI-HIT6-Q2 FIX + SAGE-2x2 FIX 2026-08-06, DBS-LOOP] md_rate and LV both wired into the generic candidate_proportional controller, isolating TUNING confound from READ confound. [DBS-LOOP 2026-08-07] LV_EPOCH_GATED added: within-run/block-level validated read, see __init__ note.
                if self.read_biomarker == 'FUSED':
                    _reading = self._fused_score(feats)
                else:
                    _reading = feats.get(_feat_key, float('nan')) if _feat_key else float('nan')
                if _reading == _reading:  # not NaN
                    _d_raw = self.candidate_gain * (_reading - self.candidate_setpoint)
                    if _d_raw <= 0.0:
                        self._dose_clip_floor_n += 1
                    elif _d_raw >= self.candidate_dose_max:
                        self._dose_clip_ceiling_n += 1
                    else:
                        self._dose_mid_n += 1
                    _d = _d_raw
                    _d = float(min(max(_d, 0.0), self.candidate_dose_max))
                    # [DBS-LOOP fused] SLEW LIMIT. The lv_proportional branch has had one since 07-31; this
                    # branch had NONE, so a fused controller could traverse full scale in a single 50 ms
                    # decision and the loop gain was unbounded. Mirrors the lv_slew_frac logic exactly.
                    if self.candidate_slew_frac > 0.0:
                        _step = self.candidate_slew_frac * self.candidate_dose_max
                        _d = float(min(max(_d, self._prev_cand_dose - _step), self._prev_cand_dose + _step))
                        _d = float(min(max(_d, 0.0), self.candidate_dose_max))
                    self._prev_cand_dose = _d
                    try:
                        self.state_log[-1][10] = _d
                    except Exception:
                        pass
                    self._last_candidate_dose = _d
                else:
                    self._last_candidate_dose = 0.0
                self.candidate_dose_log.append((global_substep, float(_reading), float(self._last_candidate_dose)))
            elif self.lv_proportional:
                _lv = feats.get('burst_lv', float('nan'))
                self._last_lv = _lv
                if _lv == _lv:   # not NaN
                    _span = max(1e-9, self.lv_dose_hi - self.lv_dose_lo)
                    _d_raw = self.lv_dose_max * (self.lv_dose_hi - _lv) / _span
                    if _d_raw <= 0.0:
                        self._dose_clip_floor_n += 1
                    elif _d_raw >= self.lv_dose_max:
                        self._dose_clip_ceiling_n += 1
                    else:
                        self._dose_mid_n += 1
                    _d = float(min(max(_d_raw, 0.0), self.lv_dose_max))
                    try:
                        self.state_log[-1][10] = _d   # commanded (pre-slew) dose
                    except Exception:
                        pass
                    if self.lv_slew_frac > 0.0:
                        # bound the per-decision change so loop gain < 1 by construction
                        _step = self.lv_slew_frac * self.lv_dose_max
                        _d = float(min(max(_d, self._prev_lv_dose - _step), self._prev_lv_dose + _step))
                        _d = float(min(max(_d, 0.0), self.lv_dose_max))
                    self._prev_lv_dose = _d
                    self._last_lv_dose = _d
                else:
                    self._last_lv_dose = 0.0
                self.lv_dose_log.append((global_substep, float(_lv), float(self._last_lv_dose)))
            _mr = feats.get('md_rate', self.healthy_rate)
            self._last_error = (abs(self.healthy_rate - _mr) if self.rate_deviation
                                else max(0.0, self.healthy_rate - _mr))
            self._last_balance_error = max(0.0, feats.get('md_balance', self.healthy_balance) - self.healthy_balance)  # fault raises md_balance
            if state == 'operator_degraded':
                # SPIKING operator read fired -> deliver the same tonic MD boost as under_gating (drives r_MD
                # up to restore the gain through the residual coupling). Tracked separately for the READ panel.
                self.total_operator_degraded_decisions += 1
                self._mode = 'operator_degraded'
                self._mode_remaining = self.decision_every
                self._fault_hold = int(self.decision_every * max(0.0, self.undergating_hold_factor - 1.0))
            elif state == 'under_gating':
                self.total_under_gating_decisions += 1
                self._mode = 'under_gating'
                self._mode_remaining = self.decision_every  # apply until next decision
                self._fault_hold = int(self.decision_every * max(0.0, self.undergating_hold_factor - 1.0))
            elif state == 'rigidity':
                self.total_rigidity_decisions += 1
                # Burst reset: silence then burst.
                self._mode = 'rigidity_silence'
                self._mode_remaining = self.burst_silence_substeps
                self._burst_pulse_substeps_left = 0
                self._burst_pulses_fired = 0
            else:
                self.total_intact_decisions += 1
                self._mode = 'intact'
                self._mode_remaining = self.decision_every

        # [SUPERSET 2026-07-31] baseline + modulation. baseline_amp is ALWAYS emitted (treats the
        # fault-onset trial => true SUPERSET of a constant-dose open loop). On DETECTED-FAULT the dose is
        # max(baseline, up-modulation); on DETECTED-HEALTHY it is baseline*healthy_gate_factor (<1 spares
        # healthy). baseline_amp=0 & gate=1.0 => EXACT prior gate-from-zero behavior. Known-answer test:
        # baseline_amp=X, gate=1.0, amplitude<=X, prop=0 => constant X => ties push_pull(md1=md2=X,all_md).
        if self._mode not in ('rigidity_silence', 'rigidity_burst'):
            _in_fault = (self._mode in ('under_gating', 'operator_degraded')
                         and (self._mode_remaining > 0 or self._fault_hold > 0))
            if _in_fault and self._mode_remaining > 0:
                self._mode_remaining -= 1
            if _in_fault:
                # [DBS-LOOP 2026-08-05 BUGFIX] playback must ALSO reach the emitted amplitude. Previously
                # this branch keyed ONLY on lv_proportional, so a playback run without that flag fell
                # through to _fault_dose = self.amplitude and silently delivered a FIXED dose. Every one
                # of the 23 playback/null runs was therefore just the fixed-0.80 arm (all 0.7788, sd 0).
                # Caught by the identity gate, which is exactly what it was for.
                if self.candidate_proportional:
                    _fault_dose = self._last_candidate_dose
                elif self.lv_proportional or (self.dose_playback is not None):
                    # PRE-REGISTERED severity titration: dose set by the LV deficit, NOT a fixed amplitude.
                    # Deliberately NOT clipped by self.amplitude -- the mapping's own lv_dose_max is the cap,
                    # so `amplitude` does not silently re-impose a fixed dose.
                    _fault_dose = self._last_lv_dose
                elif self.balance_gain > 0:
                    _fault_dose = min(self.amplitude, self.balance_gain * getattr(self, '_last_balance_error', 0.0))
                elif self.proportional_gain > 0:
                    _fault_dose = min(self.amplitude, self.proportional_gain * self._last_error)
                else:
                    _fault_dose = self.amplitude
                _eff = max(self.baseline_amp, _fault_dose)
            else:
                _eff = self.baseline_amp * self.healthy_gate_factor
            # [DBS-LOOP 2026-08-04] BLANKING WINDOW: force stim OFF for the last `blank_substeps` of each
            # decision cycle so stim-free samples keep accumulating for the LV read.
            _in_blank_window = (self.blank_substeps > 0 and
                                (global_substep % self.decision_every) >= (self.decision_every - self.blank_substeps))
            if _in_blank_window:
                _eff = 0.0
            self._last_emitted_dose = float(_eff)
            self._emit_accum += float(_eff); self._emit_count += 1
            if _eff > 0.0:
                self.total_pulses += 1
                return (_eff * self.mask_under_gating).unsqueeze(0)
            return None

        if self._mode == 'rigidity_silence':
            self._mode_remaining -= 1
            if self._mode_remaining <= 0:
                # Transition to burst delivery.
                self._mode = 'rigidity_burst'
                self._burst_pulse_substeps_left = 0
                self._burst_pulses_fired = 0
            return None

        if self._mode == 'rigidity_burst':
            # Fire 2 pulses spaced burst_isi_substeps apart.
            if self._burst_pulses_fired < self.burst_size and self._burst_pulse_substeps_left == 0:
                self._burst_pulses_fired += 1
                self._burst_pulse_substeps_left = self.burst_isi_substeps
                self.total_pulses += 1
                return (self.amplitude * self.mask_all).unsqueeze(0)
            self._burst_pulse_substeps_left = max(0, self._burst_pulse_substeps_left - 1)
            if self._burst_pulses_fired >= self.burst_size and self._burst_pulse_substeps_left == 0:
                self._mode = 'intact'
            return None

        return None

    def reset(self):
        # [DBS-LOOP fused] T5: the LFP buffers were NOT cleared here, so across a healthy->fault boundary the
        # spectral markers carried up to 820 substeps of stale pre-transition signal while the spike-derived
        # features restarted clean - a silent contamination with no cue in any output.
        self._lfp_md1_buffer = []
        self._lfp_md1_blank_buffer = []
        if hasattr(self, '_lfp_e_buffer'):
            self._lfp_e_buffer = []
        if hasattr(self, '_lfp_e_blank_buffer'):
            self._lfp_e_blank_buffer = []
        self._prev_cand_dose = 0.0
        self._spike_buffer = []
        # [DBS-LOOP 2026-08-14] the stim-free spike buffer was NOT cleared here while _spike_buffer was, so a
        # reset would restart the stimulated read clean and leave the blank read carrying pre-reset samples.
        # Same contamination class as the T5 LFP-buffer fix above. No existing run is affected: blank_substeps
        # defaulted to 0 (unreachable from the CLI until today), so this buffer has always been empty.
        self._blank_buffer = []
        self._neuron_last_spike_substep = None
        self._substep_counter = 0
        self._mode = 'intact'
        self._mode_remaining = 0
        self._burst_pulse_substeps_left = 0
        self._burst_pulses_fired = 0
        self.state_log = []
        self.total_pulses = 0
        self.total_under_gating_decisions = 0
        self.total_operator_degraded_decisions = 0
        self.total_rigidity_decisions = 0
        self.total_intact_decisions = 0


# ---------------------------------------------------------------------------
# Dispatcher
# ---------------------------------------------------------------------------

# [FUSED 2026-08-14] make_protocol absorbs **kwargs and reads them with kwargs.get(), so a caller kwarg
# that no branch consumes is DROPPED WITHOUT ERROR. That is how a run NAMED 'FUSED' could be constructed
# with fused_markers=() : every fused validation guard (calibration provenance, sd_H>0, the sign check,
# the refusal to default the threshold) is nested inside `if self.fused_markers:` and so NONE of them
# fired. The two guards below make that omission LOUD. A discipline note would not.
#
# BOTH admissible sets are DERIVED, never hand-written. A hand-maintained allow-list is a second place to
# forget, and forgetting is exactly what these guards exist to catch.

def _kwargs_consumed_by(func):
    """Every literal name `func` reads out of its own **kwargs, parsed from its source.

    Derived rather than listed so the allow-list cannot drift from the code it describes: a kwarg becomes
    admissible by BEING CONSUMED, not by someone remembering to add it here.
    """
    import ast as _ast, inspect as _inspect, textwrap as _textwrap
    tree = _ast.parse(_textwrap.dedent(_inspect.getsource(func)))
    names = set()
    for node in _ast.walk(tree):
        # kwargs.get('name'[, default])
        if (isinstance(node, _ast.Call) and isinstance(node.func, _ast.Attribute)
                and node.func.attr == 'get' and isinstance(node.func.value, _ast.Name)
                and node.func.value.id == 'kwargs' and node.args
                and isinstance(node.args[0], _ast.Constant) and isinstance(node.args[0].value, str)):
            names.add(node.args[0].value)
        # kwargs['name']
        elif (isinstance(node, _ast.Subscript) and isinstance(node.value, _ast.Name)
                and node.value.id == 'kwargs' and isinstance(node.slice, _ast.Constant)
                and isinstance(node.slice.value, str)):
            names.add(node.slice.value)
    if not names:
        # An empty derived set would reject every call, i.e. a broken parser would look like a broken
        # caller. Fail here, where the cause is legible.
        raise RuntimeError(
            '_kwargs_consumed_by(%r) found no **kwargs reads. The parser is broken, not the caller.'
            % getattr(func, '__name__', func))
    return frozenset(names)


# ClosedLoopDBS parameters make_protocol deliberately does NOT expose (structural geometry, fixed by
# design). Anything ClosedLoopDBS accepts that is neither forwarded below nor listed here is a
# FORWARDING BUG and the closed_loop branch raises on it.
_CL_INTENTIONALLY_DEFAULTED = frozenset({
    'window_substeps', 'lv_window_substeps', 'operator_lv_k', 'decision_every_substeps',
    'burst_isi_ms', 'burst_size', 'burst_reset_silence_ms',
})


class PIRateClampDBS:
    """PER-TRIAL proportional-integral clamp of pooled MD firing rate (2026-09-10, loop lane; matrix 33.334/336).

    Written beside, not instead of, PhaseLockedDBS / ClosedLoopDBS, which collapse the batch to one scalar read and
    broadcast one [1, n_md] pulse to every trial (a batch-oracle). Here EVERY state variable is a [B] vector -- one
    entry per trial / batch column -- and the pulse returned is [B, n_md].
      READ    pooled MD spikes each substep (feed_spikes, [B, n_md]) -> per-trial rate, exponential average with
              time constant tau_read_ms.
      CONTROL every decision_every substeps: e = target_hz - rate; integrate e only when that does not push further
              into saturation (anti-windup); u = clip(kp*e + ki*integral, 0, u_max). u >= 0: it can only RAISE MD,
              which is what a hypofunction fault needs, and it stays near 0 whenever MD is already at target.
      WRITE   the tonic_hf carrier unchanged (a pulse whenever global_substep % period == 0; period 4 = 125 Hz), with
              amplitude u[b] for trial b on the target mask.
    State persists across sequential trials of the same batch column: a device does not know trial boundaries.
    WINDOW MODE (win=(a, b), within-trial substeps): the read is the boxcar mean rate over [a, b) of each trial and ONE
    decision is taken per trial when the window closes; u is held (tonic at u[b]) for the rest of the trial and the next.
    Why (loop lane, measured on s456 dumps): delay-window rate halves are uncorrelated across trials (r = 0.03 / -0.04),
    so there is no slow within-trial deviation to correct, and the pooled MD rate oscillates at ~5 Hz, which a loop with
    ~100 ms delay can only chase. The window uses the task clock (frame_idx), never a rule or fault label.
    KALMAN MODE (win set and kf_gain > 0; Bolus et al. 2021 reduced to a static per-trial plant, rate = mu + K*u):
    per column, mu = the UNTREATED window rate, a random-walk state (variance kf_q per trial) read with noise kf_sigma;
    mu += L*(rate - K*u - mu), L = P/(P + sigma^2); u = clip((target - mu - kf_z*sqrt(P)) / K, 0, u_max). Integral
    action is implicit (the fixed point is exact for any K > 0), there is no windup (mu is estimated from the u actually
    applied), the gain is large while uncertain and small once confident, and kf_z > 0 stimulates only on a deficit
    that is kf_z standard errors deep (healthy safety). Why not a fixed-gain PI: the per-trial read has SD ~0.9 Hz
    against a 0.7 Hz fault, so a fixed gain is either slow at onset or rectifies noise into dose in healthy tissue.
    Log: per decision (trial counter, global substep, rate[B], u[B], state[B] = integ or mu); dump_log(dir).
    """

    def __init__(self, n_md=60, n_md1=30, target='all_md', device='cpu', target_hz=4.76, kp=0.05, ki=0.5,
                 u_max=0.3, period=4, decision_every=25, tau_read_ms=40.0, dt=0.002, win=None,
                 kf_gain=0.0, kf_sigma=0.9, kf_p0=1.0, kf_q=0.0, kf_z=0.0, free_win=0, read_n=0, blank=0,
                 field_couple=0.0, slope_healthy=0.0):
        self.mask = _target_mask(target, n_md, n_md1, device)
        self.target_hz, self.kp, self.ki, self.u_max = float(target_hz), float(kp), float(ki), float(u_max)
        self.period, self.decision_every, self.dt = int(period), int(decision_every), float(dt)
        self.alpha = min(1.0, self.dt / (float(tau_read_ms) / 1000.0))
        self.win = tuple(int(v) for v in win) if win else None
        self.kf = (float(kf_gain), float(kf_sigma) ** 2, float(kf_p0), float(kf_q), float(kf_z)) if kf_gain else None
        # TWO-REGION MODE (field_couple != 0; sage notes required item 2: read MD AND the PFC field, never MD alone).
        # The device reads a second contact, the PFC-E field (feed_lfp_e), over the SAME free window, blanked identically.
        # It measures the MD->field gate slope = cov(field, md_rate)/var(md_rate) over the window (the coupling the fault
        # breaks even when MD rate is normal, e.g. md_drive_reduction). Action: on top of the MD-rate clamp, add drive
        # proportional to relu(gate_slope - slope_healthy), GATED OFF when MD rate is already over target (over-drive
        # guard: pv_output_hypo raises MD rate, so the loop must not push it higher). field_couple = the gain; slope_healthy
        # = the healthy gate slope calibrated from a healthy run (like target_hz). Blanking-legal: the field buffer only
        # fills on non-blanked substeps, the same _in_win gate the MD read uses.
        self.field_couple, self.slope_healthy = float(field_couple), float(slope_healthy)
        self._two_region = self.field_couple != 0.0
        self._last_field = None
        # DEVICE MODE (free_win > 0; sage notes: a device cannot know the task epoch and reads one contact, blanked): the
        # read is the mean rate of read_n evenly spaced MD cells (one MUA contact) over a free-running window of free_win
        # substeps on the controller's OWN clock (never frame_idx), skipping the `blank` substeps at each pulse.
        self.free_win, self.blank, self.clk = int(free_win), int(blank), -1
        self.read_idx = torch.arange(0, n_md, max(1, n_md // int(read_n)))[:int(read_n)] if read_n else None
        if self.kf and not (self.win or self.free_win):
            raise ValueError('pi_rate_clamp: the Kalman mode needs a read window (win=(a, b) or free_win > 0)')
        self.rate = self.integ = self.u = self.pulses = self.charge = None
        self.log = []
        self.trial_counter = -1
        self._last_gs = None
        self._in_win, self.nacc = False, 0
        self.total_pulses = 0          # read by train.py's controller summary (duty)

    def _init(self, B, dev):
        self.rate = torch.full((B,), self.target_hz, device=dev)     # no evidence yet: assume at target
        self.integ = torch.zeros(B, device=dev)
        self.u = torch.zeros(B, device=dev)
        self.pulses = torch.zeros(B, device=dev)
        self.charge = torch.zeros(B, device=dev)
        self.acc = torch.zeros(B, device=dev)
        if self.kf:
            self.mu = torch.full((B,), self.target_hz, device=dev)   # prior: untreated rate at target (healthy)
            self.P = torch.full((B,), self.kf[2], device=dev)
        if self._two_region:                                          # window sums for the MD->field gate slope
            self.s_m = torch.zeros(B, device=dev); self.s_f = torch.zeros(B, device=dev)
            self.s_mf = torch.zeros(B, device=dev); self.s_mm = torch.zeros(B, device=dev)
            self.gate_slope = torch.zeros(B, device=dev); self.field_mean = torch.zeros(B, device=dev)
            self._last_field = torch.zeros(B, device=dev)
        self.mask = self.mask.to(dev)

    def feed_lfp_e(self, e_lfp):
        """Second contact: the PFC-E synaptic-current field [B] (i_syn[:, E].mean), fed each substep by the user-approved
        norse_lif_rnn.py hook. Stored for the current substep so feed_spikes can pair it with the MD rate; only during
        _in_win (device blanking already excludes stimulated substeps)."""
        if self._two_region and self.rate is not None and self._in_win:
            self._last_field = e_lfp.detach().float()

    def feed_spikes(self, md_spikes):
        s = md_spikes.detach().float()
        if self.rate is None or self.rate.shape[0] != s.shape[0]:
            self._init(s.shape[0], s.device)
        if self.read_idx is not None:
            s = s[:, self.read_idx.to(s.device)]
        m = s.mean(dim=1) / self.dt                                   # per-trial Hz this substep
        if self.win is None and not self.free_win:
            self.rate = self.rate + self.alpha * (m - self.rate)
        elif self._in_win:
            self.acc += m
            self.nacc += 1
            if self._two_region and self._last_field is not None:    # pair MD rate with the field at the same substep
                f = self._last_field
                self.s_m += m; self.s_f += f; self.s_mf += m * f; self.s_mm += m * m

    def _decide(self, gs, dt_dec):
        if self.kf:
            K, R, _, Q, z = self.kf
            Pm = self.P + Q
            L = Pm / (Pm + R)
            self.mu = self.mu + L * (self.rate - K * self.u - self.mu)   # self.u = the dose applied in this window
            self.P = (1.0 - L) * Pm
            self.u = torch.clamp((self.target_hz - self.mu - z * self.P.sqrt()) / K, 0.0, self.u_max)
            state = self.mu
        else:
            e = self.target_hz - self.rate
            trial_integ = self.integ + e * dt_dec
            u_try = self.kp * e + self.ki * trial_integ
            saturating = ((u_try >= self.u_max) & (e > 0)) | ((u_try <= 0.0) & (e < 0))
            self.integ = torch.where(saturating, self.integ, trial_integ)
            self.u = torch.clamp(self.kp * e + self.ki * self.integ, 0.0, self.u_max)
            state = self.integ
        if self._two_region and self.nacc > 1:
            n = float(self.nacc)
            den = n * self.s_mm - self.s_m ** 2
            self.gate_slope = torch.where(den.abs() > 1e-9, (n * self.s_mf - self.s_m * self.s_f) / den,
                                          torch.zeros_like(den))
            self.field_mean = self.s_f / n
            rate_now = self.mu if self.kf else self.rate
            guard = (rate_now <= self.target_hz * 1.1).float()        # over-drive guard: MD rate not already high (pvout)
            coupling_drive = self.field_couple * torch.clamp(self.gate_slope - self.slope_healthy, min=0.0) * guard
            self.u = torch.clamp(self.u + coupling_drive, 0.0, self.u_max)
            self.s_m.zero_(); self.s_f.zero_(); self.s_mf.zero_(); self.s_mm.zero_()
        _z = self.u.detach().cpu().numpy() * 0.0
        gsl = self.gate_slope.detach().cpu().numpy().copy() if self._two_region else _z
        fld = self.field_mean.detach().cpu().numpy().copy() if self._two_region else _z
        self.log.append((self.trial_counter, gs, self.rate.detach().cpu().numpy().copy(),
                         self.u.detach().cpu().numpy().copy(), state.detach().cpu().numpy().copy(), gsl, fld))

    def __call__(self, frame_idx, substep_idx):
        gs = int(frame_idx) * 10 + int(substep_idx)
        if self._last_gs is None or gs < self._last_gs:     # global_substep reset = a new trial began
            self.trial_counter += 1
        self._last_gs = gs
        self.clk += 1
        if self.free_win:                                    # device clock drives the window, blanking and pulses
            gs = self.clk
            self._in_win = (gs % self.period) >= self.blank
        elif self.win is not None:
            self._in_win = self.win[0] <= gs < self.win[1]
        if self.rate is None:
            return None
        if self.win is None and not self.free_win:
            if gs % self.decision_every == 0:
                self._decide(gs, self.decision_every * self.dt)
        elif (gs % self.free_win == 0 if self.free_win else gs >= self.win[1]) and self.nacc > 0:   # window closed
            self.rate = self.acc / self.nacc
            self._decide(gs, self.nacc * self.dt)
            self.acc.zero_()
            self.nacc = 0
        if gs % self.period == 0:
            on = (self.u > 0).float()
            self.pulses += on
            self.charge += self.u
            self.total_pulses += int(on.sum().item())
            return self.u[:, None] * self.mask[None, :]
        return None

    def dump_log(self, out_dir):
        import os as _os
        import numpy as _np
        if not self.log:
            return None
        f = _os.path.join(str(out_dir), 'pi_clamp_log.npz')
        _np.savez(f, trial=_np.array([l[0] for l in self.log]), substep=_np.array([l[1] for l in self.log]),
                  rate=_np.stack([l[2] for l in self.log]), u=_np.stack([l[3] for l in self.log]),
                  state=_np.stack([l[4] for l in self.log]), kf=_np.array(self.kf if self.kf else ()),
                  pulses=self.pulses.cpu().numpy(), charge=self.charge.cpu().numpy(),
                  target_hz=self.target_hz, kp=self.kp, ki=self.ki, u_max=self.u_max, period=self.period,
                  decision_every=self.decision_every, win=_np.array(self.win if self.win else (-1, -1)),
                  free_win=self.free_win, blank=self.blank,
                  read_idx=self.read_idx.numpy() if self.read_idx is not None else _np.array([]),
                  gate_slope=_np.stack([l[5] for l in self.log]), field=_np.stack([l[6] for l in self.log]),
                  field_couple=self.field_couple, slope_healthy=self.slope_healthy)
        return f


def make_protocol(name: str, n_md=60, n_md1=30, device='cpu',
                  amplitude=0.3, target='all_md', healthy_baseline=None,
                  model_ref=None, **kwargs):
    """Factory. Returns a callable with signature (frame_idx, substep_idx) -> Tensor or None.

    Phase-locked and closed-loop protocols also need to receive MD spike inputs each substep.
    The orchestrator wires that up by checking `hasattr(protocol, 'feed_spikes')`.
    """
    # GUARD A: a kwarg no branch consumes is a caller bug, and silently dropping it produces a run named
    # for a feature that did not run. Raise instead.
    # [2026-09-15] The rule-switch audit site builds its kwargs once and passes them to whatever protocol
    # was named, so every non-PI protocol received the PI-clamp controller's arguments and this guard
    # refused them: the pattern test (sham / tonic_hf / burst_patterned / carrier_preserving /
    # rate_equivalent) produced five directories containing only hp.json. Those arguments ARE consumed,
    # by the pi_rate_clamp branch, so they are legal kwargs that are simply irrelevant to the others.
    # They are dropped here ONLY for protocols that are not the controller, and the guard still raises on
    # anything else, which is the case it exists for.
    if name != 'pi_rate_clamp':
        kwargs = {k: v for k, v in kwargs.items() if not k.startswith('pi_')}
    _unknown = set(kwargs) - _MAKE_PROTOCOL_KNOWN_KWARGS
    if _unknown:
        raise TypeError(
            "make_protocol() got kwarg(s) no branch consumes: %s. They would be SILENTLY DROPPED. Either "
            "consume them in the branch that needs them (the admissible set is derived from the "
            "kwargs.get() calls in this function, so consuming is what makes a kwarg legal), or fix the "
            "caller. A run named for a feature whose kwargs were swallowed is the failure this prevents."
            % sorted(_unknown))
    if name in ('none', 'sham'):
        return make_sham(n_md=n_md, n_md1=n_md1, device=device)
    if name == 'tonic_hf':
        return make_tonic_hf(amplitude=amplitude, target=target,
                             n_md=n_md, n_md1=n_md1, device=device,
                             frequency=kwargs.get('frequency', 130.0))
    if name == 'burst_patterned':
        return make_burst_patterned(amplitude=amplitude, target=target,
                                    n_md=n_md, n_md1=n_md1, device=device,
                                    burst_theta_hz=kwargs.get('burst_theta_hz', 10.0))
    if name == 'phase_locked':
        return PhaseLockedDBS(
            band=kwargs.get('band', 'md_pop_burst_band'),
            target=target,
            amplitude=amplitude,
            target_deg=kwargs.get('target_deg', 0.0),
            tolerance_deg=kwargs.get('tolerance_deg', 45.0),
            pulse_width_ms=kwargs.get('pulse_width_ms', 5.0),
            refractory_ms=kwargs.get('refractory_ms', 20.0),
            n_md=n_md, n_md1=n_md1, device=device,
            model_ref=model_ref,
        )
    if name == 'closed_loop':
        if healthy_baseline is None:
            raise ValueError('closed_loop requires healthy_baseline dict')
        # Built as a dict so GUARD B below can check the forwarded set against ClosedLoopDBS's real
        # signature. The check is on THIS dict, not on a parallel list, so it cannot go stale.
        _cl_kwargs = dict(
            healthy_baseline=healthy_baseline,
            amplitude=amplitude,
            target_md_boost=target,
            shuffle_labels=kwargs.get('shuffle_labels', False),
            n_md=n_md, n_md1=n_md1, device=device,
            seed=kwargs.get('seed', None),
            undergating_hold_factor=kwargs.get('undergating_hold_factor', 1.0),
            undergating_factor=kwargs.get('undergating_factor', 0.6),
            proportional_gain=kwargs.get('proportional_gain', 0.0),
            baseline_amp=kwargs.get('baseline_amp', 0.0),
            healthy_gate_factor=kwargs.get('healthy_gate_factor', 1.0),
            balance_gain=kwargs.get('balance_gain', 0.0),
            healthy_balance=kwargs.get('healthy_balance', -5.0),
            read_biomarker=kwargs.get('read_biomarker', None),
            lv_proportional=kwargs.get('lv_proportional', False),
            lv_dose_hi=kwargs.get('lv_dose_hi', 1.040),
            lv_dose_lo=kwargs.get('lv_dose_lo', 0.643),
            lv_dose_max=kwargs.get('lv_dose_max', 0.90),
            lv_bstep_override=kwargs.get('lv_bstep_override', None),
            candidate_proportional=kwargs.get('candidate_proportional', False),
            candidate_gain=kwargs.get('candidate_gain', 1.0),
            candidate_setpoint=kwargs.get('candidate_setpoint', 0.0),
            candidate_dose_max=kwargs.get('candidate_dose_max', 0.90),
            blank_substeps=kwargs.get('blank_substeps', 0),
            lv_slew_frac=kwargs.get('lv_slew_frac', 0.0),
            rate_deviation=kwargs.get('rate_deviation', False),
            lv_epoch_gate=kwargs.get('lv_epoch_gate', False),
            lv_epoch_gate_min_samples=kwargs.get('lv_epoch_gate_min_samples', 2),
            lv_epoch_gate_window=kwargs.get('lv_epoch_gate_window', 6),
            icoh_n_realizations=kwargs.get('icoh_n_realizations', 8),
            icoh_window=kwargs.get('icoh_window', 820),
            icoh_nperseg=kwargs.get('icoh_nperseg', 64),
            icoh_agg=kwargs.get('icoh_agg', 'mean'),
            # [FUSED 2026-08-14] multivariate LFP-only read. Reachable only via --dbs_read_biomarker FUSED;
            # all four default to the prior behaviour, so no existing config changes.
            fused_markers=kwargs.get('fused_markers', None),
            fused_calibration=kwargs.get('fused_calibration', None),
            fused_thresh=kwargs.get('fused_thresh', None),
            # [SIGN GUARD 2026-08-14] The family being controlled. Default None preserves prior behaviour
            # (the family match is then recorded NOT CHECKED rather than passed). Forwarded because an
            # unforwarded safety parameter is silently ignored - the same silent-pass class this guard fixes.
            fused_family=kwargs.get('fused_family', None),
            candidate_slew_frac=kwargs.get('candidate_slew_frac', 0.0),
        )
        # GUARD B: any ClosedLoopDBS parameter this branch does not forward would be silently ignored for
        # every caller that passes it (GUARD A cannot see it, because a forwarded-nowhere kwarg that IS
        # named in some other branch still looks consumed). Declare deliberate omissions explicitly.
        import inspect as _inspect_cl
        _VAR = (_inspect_cl.Parameter.VAR_POSITIONAL, _inspect_cl.Parameter.VAR_KEYWORD)
        _accepted = {p.name for p in _inspect_cl.signature(ClosedLoopDBS.__init__).parameters.values()
                     if p.name != 'self' and p.kind not in _VAR}
        _dropped = _accepted - set(_cl_kwargs) - _CL_INTENTIONALLY_DEFAULTED
        if _dropped:
            raise TypeError(
                "make_protocol closed_loop branch does not forward ClosedLoopDBS parameter(s): %s. A "
                "caller passing them would have them silently ignored. Add a forwarding line above, or "
                "list them in _CL_INTENTIONALLY_DEFAULTED to declare the omission deliberate."
                % sorted(_dropped))
        return ClosedLoopDBS(**_cl_kwargs)
    if name == 'push_pull_tonic':
        return PushPullTonicDBS(
            # [DBS-LOOP 2026-08-05] push_pull_tonic reads md1/md2 amplitudes and IGNORES `amplitude`.
            # Both md CLI defaults are 0.0 while --dbs_ext_amplitude defaults to 0.3, so the natural
            # invocation silently delivered ZERO on 18 runs. RAISE rather than fall back to `amplitude`:
            # a fallback would make those 18 broken runs start delivering on re-run, silently converting
            # a known-void set into a differently-wrong one. Raising breaks nothing that was correct.
            **({} if (float(kwargs.get('md1_amplitude', 0.0) or 0.0) != 0.0
                      or float(kwargs.get('md2_amplitude', 0.0) or 0.0) != 0.0)
               else _raise_tonic_misconfig(kwargs)),
            md1_amplitude=kwargs.get('md1_amplitude', 0.0),
            md2_amplitude=kwargs.get('md2_amplitude', 0.0),
            n_md=n_md, n_md1=n_md1, device=device,
            gate_frame_start=kwargs.get('gate_frame_start', None),
            gate_frame_end=kwargs.get('gate_frame_end', None),
        )
    if name == 'carrier_preserving':
        from .dbs_carrier_protocols import CarrierPreservingDBS
        return CarrierPreservingDBS(
            amplitude=amplitude, target=target,
            n_md=n_md, n_md1=n_md1, device=device,
            burst_isi_substeps=kwargs.get('cp_burst_isi_substeps', 8),
            burst_n_pulses=kwargs.get('cp_burst_n_pulses', 3),
            interburst_tonic_substeps=kwargs.get('cp_interburst_substeps', 25),
            interburst_tonic_pulses=kwargs.get('cp_interburst_pulses', 1),
        )
    if name == 'rate_equivalent':
        from .dbs_carrier_protocols import RateEquivalentDBS, expected_pulses_per_trial_carrier
        trial_substeps = int(kwargs.get('trial_substeps', 870))
        expected_pulses = expected_pulses_per_trial_carrier(
            trial_substeps=trial_substeps,
            burst_isi_substeps=kwargs.get('cp_burst_isi_substeps', 8),
            burst_n_pulses=kwargs.get('cp_burst_n_pulses', 3),
            interburst_tonic_substeps=kwargs.get('cp_interburst_substeps', 25),
            interburst_tonic_pulses=kwargs.get('cp_interburst_pulses', 1),
        )
        return RateEquivalentDBS(
            expected_pulses_per_trial=expected_pulses,
            trial_substeps=trial_substeps,
            amplitude=amplitude, target=target,
            n_md=n_md, n_md1=n_md1, device=device,
        )
    if name == 'phase_locked_pushpull':
        return PhaseLockedPushPullDBS(
            band=kwargs.get('phase_band', 'md_pop_burst_band'),
            md1_amplitude=kwargs.get('md1_amplitude', 0.0),
            md2_amplitude=kwargs.get('md2_amplitude', 0.0),
            md1_target_deg=kwargs.get('md1_target_deg', 0.0),
            md2_target_deg=kwargs.get('md2_target_deg', 180.0),
            tolerance_deg=kwargs.get('phase_tolerance_deg', 45.0),
            pulse_width_ms=kwargs.get('pulse_width_ms', 5.0),
            n_md=n_md, n_md1=n_md1, device=device,
            model_ref=kwargs.get('model_ref', None),
            gate_frame_start=kwargs.get('gate_frame_start', None),
            gate_frame_end=kwargs.get('gate_frame_end', None),
        )
    if name == 'pi_rate_clamp':
        return PIRateClampDBS(
            n_md=n_md, n_md1=n_md1, target=target, device=device,
            target_hz=kwargs.get('pi_target_hz', 4.76), kp=kwargs.get('pi_kp', 0.05),
            ki=kwargs.get('pi_ki', 0.5), u_max=kwargs.get('pi_u_max', amplitude),
            decision_every=kwargs.get('pi_decision_every', 25), tau_read_ms=kwargs.get('pi_tau_read_ms', 40.0),
            win=kwargs.get('pi_win', None), kf_gain=kwargs.get('pi_kf_gain', 0.0),
            kf_sigma=kwargs.get('pi_kf_sigma', 0.9), kf_p0=kwargs.get('pi_kf_p0', 1.0), kf_q=kwargs.get('pi_kf_q', 0.0),
            kf_z=kwargs.get('pi_kf_z', 0.0), free_win=kwargs.get('pi_free_win', 0), read_n=kwargs.get('pi_read_n', 0),
            blank=kwargs.get('pi_blank', 0), field_couple=kwargs.get('pi_field_couple', 0.0),
            slope_healthy=kwargs.get('pi_slope_healthy', 0.0))
    raise ValueError(f'unknown protocol {name!r}; expected one of {PROTOCOL_NAMES}')


# Derived at import from make_protocol's own body, so adding a kwargs.get() above is the ONLY way to make
# a kwarg admissible. _raise_tonic_misconfig reads md1_amplitude/md2_amplitude, both of which make_protocol
# already reads itself, so nothing else needs to contribute here.
_MAKE_PROTOCOL_KNOWN_KWARGS = _kwargs_consumed_by(make_protocol)


# ---------------------------------------------------------------------------
# Push-pull MD1/MD2 tonic stim (May 31 2026)
# Independently sets MD1 and MD2 amplitudes. Negative = inhibitory.
# Returns constant (md1_amp * mask_md1 + md2_amp * mask_md2) every substep.
# ---------------------------------------------------------------------------

class PushPullTonicDBS:
    """Constant per-substep injection with independent MD1 and MD2 amplitudes.

    Optional gate_frame_start / gate_frame_end restrict stim to [start, end) frames.
    """
    def __init__(self, md1_amplitude: float, md2_amplitude: float,
                 n_md=60, n_md1=30, device='cpu',
                 gate_frame_start=None, gate_frame_end=None):
        self.md1_amplitude = float(md1_amplitude)
        self.md2_amplitude = float(md2_amplitude)
        self.n_md = n_md
        self.n_md1 = n_md1
        self.device = device
        self.gate_frame_start = gate_frame_start
        self.gate_frame_end = gate_frame_end
        mask_md1 = _target_mask('md1', n_md, n_md1, device=device)
        mask_md2 = _target_mask('md2', n_md, n_md1, device=device)
        self._vec = (self.md1_amplitude * mask_md1 + self.md2_amplitude * mask_md2)
        self.total_pulses = 0
        self.total_substeps_checked = 0

    def __call__(self, frame_idx, substep_idx):
        self.total_substeps_checked += 1
        if self.gate_frame_start is not None and frame_idx < self.gate_frame_start:
            return None
        if self.gate_frame_end is not None and frame_idx >= self.gate_frame_end:
            return None
        self.total_pulses += 1
        return self._vec.unsqueeze(0)

    def reset(self):
        pass

    def stats(self):
        return {
            'protocol': 'push_pull_tonic',
            'md1_amplitude': self.md1_amplitude,
            'md2_amplitude': self.md2_amplitude,
            'total_pulses': self.total_pulses,
        }




def _raise_tonic_misconfig(kwargs):
    """[DBS-LOOP 2026-08-05] push_pull_tonic with both md amplitudes zero delivers NOTHING. Fail loudly
    rather than run a silent sham labelled as tonic (18 such runs exist on disk)."""
    raise ValueError(
        "push_pull_tonic requires --dbs_ext_md1_amp and/or --dbs_ext_md2_amp. "
        f"Got md1={kwargs.get('md1_amplitude', 0.0)} md2={kwargs.get('md2_amplitude', 0.0)}. "
        "NOTE: --dbs_ext_amplitude is IGNORED by push_pull_tonic (it is read only by closed_loop / "
        "carrier_preserving), so passing it alone delivers ZERO charge while the log and summary.json "
        "both report the amplitude that was ignored."
    )

class ChargeMeter:
    """Protocol-agnostic integral|I|dt accumulator (2026-07-31, DBS-LOOP, CHECKER-requested for the sweep).
    Wraps ANY DBS protocol and sums float(current.abs().sum())*dt on every returned current, so injected
    charge is exact for CONTINUOUS and PULSED protocols alike -- the active-substep count is only the charge
    ratio when the per-substep |I| is flat (tonic/closed at matched amp+target); for phase_locked/burst the
    per-substep current is non-flat and the count proxy breaks. Transparently proxies __call__/feed_spikes/
    reset and every other attribute (total_pulses, state_log, ...) to the inner protocol, so the framework
    (which only calls it, None-checks it, and hasattr-guards feed_spikes) and the summary are unaffected."""

    def __init__(self, inner, dt=0.002):
        self._inner = inner
        self.dt = float(dt)
        self.total_charge_abs = 0.0

    def __call__(self, frame_idx, substep_idx):
        cur = self._inner(frame_idx, substep_idx)
        if cur is not None:
            # contract is tensor-or-None; a non-tensor/NaN here is a real bug -> let it raise loudly (CHECKER nit)
            self.total_charge_abs += float(cur.abs().sum()) * self.dt
        return cur

    def reset(self, *a, **k):
        self.total_charge_abs = 0.0
        r = getattr(self._inner, 'reset', None)
        return r(*a, **k) if r is not None else None

    def __getattr__(self, name):
        # only reached for attrs not set on the wrapper itself -> proxy to the inner protocol
        # (feed_spikes, total_pulses, state_log, healthy_rate, mask_*, etc.)
        return getattr(self._inner, name)


# ===========================================================================
# DEVICE PATTERNS (vkick)                                  [W1, 2026-10-01]
# ===========================================================================
# Pulse-pattern stimulation delivered as a direct membrane kick (model._dbs_vkick), not as a current.
# Added by worker W1 of the DBS chat. Everything below is new; nothing above this banner calls it.
import warnings as _warnings


class PulsePatternDevice:
    """Eval-only pulse-pattern stimulator driving model._dbs_vkick (a direct membrane depolarisation).

    WIRING (the harness does this, the device does not touch the model):
        model._dbs_vkick = dev.vkick                 # called once per substep, v += returned [B, n_total]
        model._dbs_protocol = dev                    # only needed for forms that read the field (phase_locked) or 'dc';
                                                     # the model then calls dev.feed_lfp_e(field) every substep BEFORE
                                                     # dev.vkick of the same substep, and dev(t, substep) == dev.current
        dev.reset_trial(i) (optional) before a forward pass ONLY advances the clock offset: the device clock is
        g = i*820 + t*10 + substep. It does NOT touch the phase estimator, filter state, refractory, post-pulse hold,
        pending antidromic kick, rate history, or the burst/probe/train timers (those are functions of the clock): a
        real device does not know trial boundaries, so nothing is task-locked and the warm-up happens once, at the
        first call. A harness that never calls it can pass a continuous clock (t counting on across trials) instead.
        Feed order per substep: feed_field(sample) first, then vkick (same substep).

    FORMS
        'train'          regular pulses, period 500/freq_hz substeps, phase offset set by the seed.
        'burst'          bursts of burst_n pulses burst_isi_substeps apart, one burst every 1000/burst_hz ms.
        'poisson'        independent per batch element, p = freq_hz*dt per substep (matched-rate control for 'train').
        'phase_locked'   one pulse per cycle per batch element when the CAUSAL phase of the fed field, estimated in
                         `band`, crosses phase_deg. Phase convention: field = A*cos(phase), 0 deg = peak, 90 deg =
                         falling zero crossing. Estimator, all causal and per batch element: (1) Butterworth
                         band-pass (edges 0.75*lo and 1.25*hi) that removes the DC offset and slow drift of the real
                         field, state started at the steady state of the first sample; (2) complex demodulation at
                         the band centre; (3) Butterworth low-pass (-3 dB at half the bandwidth) on the complex
                         signal; (4) phase = angle(z) + reference phase, minus the exact phase response of (1) and
                         (3) at the estimated tone frequency (instantaneous frequency from an EMA of
                         z[n]*conj(z[n-1]), also causal), so a tone anywhere in the band is not phase-shifted by the
                         filters. Never Hilbert over the future, never batch-averaged. Refractory = half a band-centre
                         cycle.
                         The first `warmup_substeps` vkick calls of the device's life emit nothing (the filters must
                         lock; 221 substeps = 0.44 s for band (6,14)), and
                         the sample right after a pulse is not used (held), so stimulus artefact does not enter
                         the estimator. A non-finite field sample is replaced by the last finite value of that batch
                         element (counted in n_nonfinite), so a NaN cannot poison the filter state. Raises
                         RuntimeError if the field is not fed every substep (a stale field must not silently become
                         'no stimulation').
        'phase_shuffled' equal-charge control for 'phase_locked': one pulse per band-centre cycle per batch element
                         at a uniformly random substep of the cycle, same warm-up gating. Needs no field.
        'probe'          single pulses at probe_hz (<= 2 Hz), interval jittered uniformly by +-25 % on the device clock.
        'dc'             constant subthreshold current `dc` on the targets via current(); vkick returns None.
                         amp is ignored for 'dc'.

    TARGETS: 'all_md' (MD1+MD2), 'md1', 'md2'. A pulse adds amp*v_gap to the membrane of every target cell of the batch
    elements that fire. v_th - v_rest = v_gap = 0.025, so amp >= 1.2 makes a non-refractory cell spike on that substep.

    MD REFRACTORY: MD cells reset to a 3-substep (6 ms) refractory after a spike. Pulses closer than 3 substeps cannot
    each evoke a spike (the later one lands in the refractory window). The constructor warns when a regular pattern has
    an inter-pulse interval below 3 substeps (burst_isi_substeps < 3, or a train period < 3); 'poisson' and noisy
    phase patterns can still produce short intervals by chance, those pulses are logged and charged but not each evoked.

    FREQUENCY QUANTISATION (dt = 2 ms): a regular frequency must give an integer period in substeps, 500/f, else
    ValueError. 125 Hz = 4, 100 = 5, 50 = 10, 25 = 20, 20 = 25, 10 = 50, 5 = 100, 2 = 250. Clinical 120-140 Hz settings
    ALL realise as 125 Hz (pass freq_hz=125.0); below that, only <= 100 Hz patterns are otherwise resolvable (40 Hz is
    NOT: 12.5 substeps). Applies to freq_hz ('train'), burst_hz ('burst') and probe_hz ('probe'); 'poisson' accepts any
    rate with freq_hz*dt <= 1.

    ANTIDROMIC (backward) ACTIVATION: e_to_md_w[i] = sum over MD rows of |weight_hh[MD row, E col i]| for E cells
    0..len-1 (E columns only; the device takes n_e = len(e_to_md_w)). On the substep AFTER each pulse (one substep = 2 ms
    latency; Li reports ~0.9 ms, below dt) each E cell of a batch element that pulsed gets a kick of 1.5*v_gap with
    probability p_i = clip(antidromic_gain * succ(rate) * w_i / max(w), 0, 1), drawn per batch element from the device
    RNG. antidromic_gain is the recruitment scale; 0 disables it. amp does NOT enter p_i (changed 2026-10-01 per hub).
    Collision with a spontaneous spike is left to the model's refractoriness (a kicked cell that is refractory does not
    spike, but the kick is still counted in charge['antidromic_e']).
    succ(rate) is the per-pulse antidromic success of Li Q et al. 2012 Neuron 76:1030 (rat STN stimulation, layer V motor
    cortex single units; the 'Li 2007 Neuron' of the brief is this paper): 0.80 at <= 10 Hz, 0.468 at 50 Hz, 0.269 at
    125 Hz, 0.161 at 200 Hz, linear in log10(frequency) between those points, clamped at 0.80 below 10 Hz and at 0.161
    above 200 Hz. (Li also reports 0.0933 at 250 Hz; it is not in the table, so intervals of 1-2 substeps use 0.161 and
    are slightly generous.) rate is INSTANTANEOUS, 1000 / (ms since that batch element's previous pulse on the device
    clock, carried across trials), and 0.80 for the first pulse. Values taken from policy card ZW-j (external open-access
    text, not held in the PDF corpus; Li Table 1, fraction of cells, was not recovered). Source: DBS hub 2026-10-01.

    NO PULSE WHEN OFF: if enabled is False or amp == 0 no pulse is emitted: it is not logged, not charged, not blanked,
    gives no kick and no antidromic kick, does not set the refractory/hold and does not enter the rate history. The
    schedule itself (train/burst/probe timers, phase crossings) keeps running, so re-enabling resumes on the same clock.

    LOGS / ACCOUNTING
        pulse_log   list of (g, bool mask [B]) for every substep with a pulse (enabled, amp != 0, form not 'dc').
        blank_mask(g0, g1) -> bool [B, g1-g0]: True on the pulse substep and the next one (4 ms). Use it to blank the
                    read over [g0, g1). The antidromic kick lands on the second blanked substep.
        charge      totals over ALL batch elements (divide by B for per-trial values):
                    'pulses'  = number of (pulse, batch element) events,
                    'md'      = sum over those events of amp_at_pulse * n_target_cells,
                    'antidromic_e' = number of E-cell kicks delivered,
                    'pulse_substeps' = number of pulse_log entries, 'dc' = sum |dc|*n_target over substeps ('dc' form).
        pulse_phase list aligned with pulse_log: estimated field phase [B] in radians at the pulse (NaN where not
                    pulsed or not 'phase_locked').
        n_stale     count of vkick calls where a field-reading form had no fresh sample.
        n_nonfinite count of non-finite field samples replaced by the last finite value.
    """

    MD_REFRACTORY_SUBSTEPS = 3
    ANTIDROMIC_KICK = 1.5
    BLANK_SUBSTEPS = 2
    FORMS = ('train', 'burst', 'poisson', 'phase_locked', 'phase_shuffled', 'probe', 'dc')
    TARGETS = ('all_md', 'md1', 'md2')
    _TAU_F_CYCLES = 1.5          # frequency-offset EMA time constant, in band-centre cycles
    _STALE_LIMIT = 3             # consecutive stale vkick calls before RuntimeError (phase_locked)
    _BP_ORDER, _BP_EDGE_LO, _BP_EDGE_HI = 2, 0.75, 1.25    # pre band-pass (order per edge, edges as multiples of lo/hi)
    _LP_ORDER, _LP_SCALE = 3, 1.0                          # demodulation low-pass: order, cutoff = _LP_SCALE*half-bandwidth
    HOLD_AFTER_PULSE = True      # skip the field sample right after a pulse (stimulus artefact) in the estimator
    _AD_RATE_HZ = (10.0, 50.0, 125.0, 200.0, 250.0)             # Li et al. 2012 Neuron: instantaneous pulse rate ...
    _AD_SUCC = (0.80, 0.468, 0.269, 0.161, 0.0933)               # ... and per-pulse antidromic success probability

    @classmethod
    def antidromic_success(cls, rate_hz):
        """Per-pulse antidromic success probability at an instantaneous pulse rate (scalar or array, Hz): linear in
        log10(rate) between the Li 2012 points, clamped at the end values (0.80 at <= 10 Hz, 0.161 at >= 200 Hz)."""
        r = np.maximum(np.asarray(rate_hz, dtype=np.float64), 1e-9)
        return np.interp(np.log10(r), np.log10(cls._AD_RATE_HZ), cls._AD_SUCC)

    def __init__(self, form, target='all_md', amp=1.0, freq_hz=125.0, B=1, n_rnn=1024, n_md=256, n_md1=128,
                 e_to_md_w=None, antidromic_gain=0.0, band=(6.0, 14.0), phase_deg=0.0, burst_n=4,
                 burst_isi_substeps=3, burst_hz=5.0, probe_hz=1.0, dc=0.0, seed=0, dt_ms=2.0,
                 substeps_per_frame=10, frames_per_trial=82, v_gap=0.025, allow_antidromic=False):
        if form not in self.FORMS:
            raise ValueError(f'unknown form {form!r}; one of {self.FORMS}')
        if target not in self.TARGETS:
            raise ValueError(f'unknown target {target!r}; one of {self.TARGETS}')
        if dt_ms <= 0:
            raise ValueError('dt_ms must be > 0')
        self.form, self.target = form, target
        self.amp = float(amp)
        self.enabled = True
        self.B, self.n_rnn, self.n_md, self.n_md1 = int(B), int(n_rnn), int(n_md), int(n_md1)
        self.n_total = self.n_rnn + self.n_md
        self.v_gap = float(v_gap)
        self.dt_ms = float(dt_ms)
        self._dt = self.dt_ms / 1000.0
        self._fs = 1.0 / self._dt
        self.substeps_per_frame = int(substeps_per_frame)
        self.trial_len = int(frames_per_trial) * self.substeps_per_frame
        self.seed = int(seed)
        self.freq_hz, self.dc = float(freq_hz), float(dc)
        self.phase_deg = float(phase_deg)
        # target columns (absolute indices into n_total)
        lo, hi = {'all_md': (0, self.n_md), 'md1': (0, self.n_md1), 'md2': (self.n_md1, self.n_md)}[target]
        self._tcols = np.arange(self.n_rnn + lo, self.n_rnn + hi)
        self.n_target = int(self._tcols.size)
        # antidromic
        self.antidromic_gain = float(antidromic_gain)
        if self.antidromic_gain > 0 and not allow_antidromic:   # [2026-10-06 user: opt-in only] antidromic kicks write PFC E columns
            raise ValueError("antidromic_gain > 0 recruits PFC E cells: opt in with allow_antidromic=True (never a headline arm)")
        self._ad_w = None
        if e_to_md_w is not None:
            w = e_to_md_w.detach().cpu().numpy() if hasattr(e_to_md_w, 'detach') else np.asarray(e_to_md_w)
            w = np.abs(np.asarray(w, dtype=np.float64).reshape(-1))
            if w.size == 0 or w.size > self.n_rnn:
                raise ValueError(f'e_to_md_w length {w.size} must be in 1..n_rnn ({self.n_rnn}); pass E columns only')
            self._ad_w = w
            self.n_e = int(w.size)
            self._ad_wmax = float(w.max())
        elif self.antidromic_gain > 0:
            raise ValueError('antidromic_gain > 0 needs e_to_md_w')
        self._ad_on = self.antidromic_gain > 0 and self._ad_w is not None and self._ad_wmax > 0
        # state
        self.pulse_log, self.pulse_phase = [], []
        self.charge = {'md': 0.0, 'antidromic_e': 0, 'pulses': 0, 'pulse_substeps': 0, 'dc': 0.0}
        self.n_stale = 0
        self._last_pulse_g = np.full(self.B, -1, np.int64)       # per batch element, device clock; kept across trials
        self._warned_stale = False
        self._last_g, self._last_ret = None, None
        self._trial_origin = 0
        self._ad_pending = {}
        self._n_fed = 0            # field samples fed since the device started (never reset)
        self._n_calls = 0          # vkick calls since the device started (never reset): warm-up and freshness count these
        self._stale_run = 0
        self.n_nonfinite = 0
        self._init_form(band, burst_n, burst_isi_substeps, burst_hz, probe_hz)
        self._init_state()
        self.reset_trial(0)

    # ------------------------------------------------------------------ construction helpers
    def _period(self, hz, what):
        if hz <= 0:
            raise ValueError(f'{what} must be > 0 Hz')
        p = 1000.0 / (hz * self.dt_ms)
        if round(p) < 1 or abs(p - round(p)) > 1e-6:
            lo_p, hi_p = max(int(np.floor(p)), 1), int(np.ceil(p))
            raise ValueError(
                f'{what}={hz} Hz gives a period of {p:.4f} substeps at dt={self.dt_ms} ms; it must be an integer. '
                f'Nearest realisable: {1000.0 / (hi_p * self.dt_ms):.2f} Hz ({hi_p} substeps) or '
                f'{1000.0 / (lo_p * self.dt_ms):.2f} Hz ({lo_p}). 120-140 Hz clinical settings all realise as 125 Hz.')
        return int(round(p))

    def _init_form(self, band, burst_n, burst_isi, burst_hz, probe_hz):
        f, seed = self.form, self.seed
        if f == 'train':
            self._P = self._period(self.freq_hz, 'freq_hz')
            self._phase0 = int(np.random.default_rng([seed, 11]).integers(self._P))
            if self._P < self.MD_REFRACTORY_SUBSTEPS:
                _warnings.warn(f'train period {self._P} substeps < MD refractory ({self.MD_REFRACTORY_SUBSTEPS}): '
                               'successive pulses cannot each evoke an MD spike')
        elif f == 'burst':
            self.burst_n, self.burst_isi = int(burst_n), int(burst_isi)
            self._Pb = self._period(burst_hz, 'burst_hz')
            if self.burst_n < 1 or self.burst_isi < 1:
                raise ValueError('burst_n and burst_isi_substeps must be >= 1')
            if (self.burst_n - 1) * self.burst_isi >= self._Pb:
                raise ValueError(f'burst of {self.burst_n} pulses x {self.burst_isi} substeps does not fit in the '
                                 f'{self._Pb}-substep burst period')
            if self.burst_isi < self.MD_REFRACTORY_SUBSTEPS:
                _warnings.warn(f'burst_isi_substeps={self.burst_isi} < MD refractory ({self.MD_REFRACTORY_SUBSTEPS} '
                               'substeps = 6 ms): pulses within a burst cannot each evoke an MD spike')
            self._phase0 = int(np.random.default_rng([seed, 12]).integers(self._Pb))
        elif f == 'poisson':
            self._p_pois = self.freq_hz * self._dt
            if not 0 < self._p_pois <= 1:
                raise ValueError(f'poisson freq_hz={self.freq_hz} gives p={self._p_pois} per substep, need (0, 1]')
        elif f == 'probe':
            if not 0 < probe_hz <= 2.0:
                raise ValueError(f'probe_hz={probe_hz} must be in (0, 2] Hz')
            self._probe_iv = self._period(probe_hz, 'probe_hz')
            self._probe_rng = np.random.default_rng([seed, 14])
            first = int(self._probe_rng.integers(0, self._probe_iv))
            self._probe_times, self._probe_set = [first], {first}
        elif f in ('phase_locked', 'phase_shuffled'):
            lo, hi = float(band[0]), float(band[1])
            if not 0 < lo < hi < self._fs / 2:
                raise ValueError(f'band {band} must satisfy 0 < lo < hi < Nyquist ({self._fs / 2} Hz)')
            self.band = (lo, hi)
            self._f0 = 0.5 * (lo + hi)
            self._cyc = self._fs / self._f0                       # substeps per band-centre cycle (float)
            half_bw = 0.5 * (hi - lo)
            from scipy.signal import butter, sosfilt_zi
            lo_bp, hi_bp = lo * self._BP_EDGE_LO, min(hi * self._BP_EDGE_HI, 0.9 * self._fs / 2)
            self._sos_bp = butter(self._BP_ORDER, [lo_bp, hi_bp], btype='band', fs=self._fs, output='sos')
            self._sos_lp = butter(self._LP_ORDER, half_bw * self._LP_SCALE, btype='low', fs=self._fs, output='sos')
            self._zi_bp = sosfilt_zi(self._sos_bp)                 # [n_sec, 2]
            tau_f = self._TAU_F_CYCLES * self._cyc                 # samples
            self._b = 1.0 - np.exp(-1.0 / tau_f)
            self._om_max = 2.0 * np.pi * half_bw * self._dt        # clip on the estimated offset, rad/substep
            self._refr_len = max(int(round(0.5 * self._cyc)), 1)
            # warm-up: the slower of the two filters to settle (slowest pole decays to 1 %, 4.6 time constants; the
            # band-pass starts at steady state so its DC transient is already absent) plus half the frequency EMA.
            # Measured lock time (95th percentile |phase error| < 20-35 deg after an abrupt tone onset, noise sd 0.5):
            # ~200 substeps for band (6,14), ~320-400 for (4,8). Override dev.warmup_substeps if a field is known to start clean.
            def _settle(sos):
                from scipy.signal import sos2zpk
                _, p, _ = sos2zpk(sos)
                r = np.abs(p)
                return 4.6 / float(np.min(-np.log(r[r > 1e-9])))     # samples
            self.warmup_substeps = int(np.ceil(max(_settle(self._sos_bp), _settle(self._sos_lp)) + 0.5 * tau_f))
            self._target_ph = np.deg2rad(self.phase_deg)
        # 'dc' needs nothing

    # ------------------------------------------------------------------ trial / clock
    def reset_trial(self, trial_index):
        """Advance the clock offset to trial `trial_index`: g = trial_index*trial_len + t*substeps_per_frame + substep.
        NOTHING else changes (estimator and filter state, refractory, hold, pending antidromic kick, rate history,
        warm-up, burst/probe/train timers, pulse_log and charge all continue): the device does not know trial boundaries."""
        ti = int(trial_index)
        if ti < 0:
            raise ValueError('trial_index must be >= 0')
        self.trial_index = ti
        self._trial_origin = ti * self.trial_len
        self._last_g, self._last_ret = None, None                # only the duplicate-call cache

    def _init_state(self):
        """Estimator and hold state, created once at construction and never reset."""
        B = self.B
        self._hold = np.zeros(B, bool)
        self._x_last = np.zeros(B)                               # last finite field sample (0 before the first)
        if self.form == 'phase_locked':
            self._st_bp = np.zeros((self._sos_bp.shape[0], 2, B))
            self._st_lp = np.zeros((self._sos_lp.shape[0], 2, B), np.complex128)
            self._z = np.zeros(B, np.complex128)
            self._zprev = np.zeros(B, np.complex128)
            self._w = np.zeros(B, np.complex128)
            self._last_n = np.full(B, -1, np.int64)
            self._n_upd = np.zeros(B, np.int64)
            self._psi_prev = np.full(B, np.nan)
            self._cross = np.zeros(B, bool)
            self._refr = np.zeros(B, np.int64)
            self._phi_est = np.full(B, np.nan)

    def clock(self, t, substep):
        return self._trial_origin + int(t) * self.substeps_per_frame + int(substep)

    # ------------------------------------------------------------------ controller handles
    def set_amp(self, a):
        self.amp = float(a)

    # ------------------------------------------------------------------ field feed (causal phase estimator)
    @staticmethod
    def _sos_step(sos, st, x, upd):
        """One sample through cascaded biquads (direct form II transposed), vectorised over the batch.
        st [n_sec, 2, B] is updated in place for elements with upd True (others hold their state)."""
        new = st.copy()
        y = x
        for s in range(sos.shape[0]):
            b0, b1, b2, _, a1, a2 = sos[s]
            yo = b0 * y + new[s, 0]
            new[s, 0] = b1 * y - a1 * yo + new[s, 1]
            new[s, 1] = b2 * y - a2 * yo
            y = yo
        st[:] = np.where(upd[None, None, :], new, st)
        return y

    @staticmethod
    def _sos_phase(sos, omega):
        """Phase response (rad) of cascaded biquads at digital frequency omega (rad/sample, array)."""
        zi = np.exp(-1j * omega)
        H = np.ones_like(zi)
        for s in range(sos.shape[0]):
            b0, b1, b2, a0, a1, a2 = sos[s]
            H = H * (b0 + b1 * zi + b2 * zi ** 2) / (a0 + a1 * zi + a2 * zi ** 2)
        return np.angle(H)

    def feed_field(self, x):
        """One per-batch PFC field sample for the CURRENT substep (before this substep's vkick)."""
        n = self._n_fed
        self._n_fed += 1
        if self.form != 'phase_locked':
            return
        if hasattr(x, 'detach'):
            x = x.detach().cpu().numpy()
        x = np.asarray(x, dtype=np.float64).reshape(-1)
        if x.size == 1 and self.B > 1:
            x = np.full(self.B, float(x[0]))
        if x.size != self.B:
            raise ValueError(f'field sample has {x.size} elements, device B={self.B}')
        fin = np.isfinite(x)
        if not fin.all():                                           # hold the last finite value: a NaN must not enter the IIR state
            self.n_nonfinite += int((~fin).sum())
            x = np.where(fin, x, self._x_last)
        self._x_last = x.copy()
        b = self._b
        upd = ~self._hold                                           # sample after a pulse: filters hold
        first = self._n_upd == 0
        if first.any():                                             # start the band-pass at the steady state of x[0]
            self._st_bp = np.where(first[None, None, :], self._zi_bp[:, :, None] * x[None, None, :], self._st_bp)
        ybp = self._sos_step(self._sos_bp, self._st_bp, x, upd)
        z = self._sos_step(self._sos_lp, self._st_lp, ybp * np.exp(-2j * np.pi * self._f0 * n * self._dt), upd)
        dn = np.maximum(n - self._last_n, 1)
        prod = z * np.conj(self._zprev)
        ok = upd & (self._n_upd >= 1)
        # per-sample phase advance, normalised by the substeps since the last update (1, or 2 after a hold)
        prod_n = np.abs(prod) * np.exp(1j * np.angle(prod) / dn)
        self._w = np.where(ok, (1.0 - b) * self._w + b * prod_n, self._w)
        self._zprev = np.where(upd, z, self._zprev)
        self._z = np.where(upd, z, self._z)
        self._last_n = np.where(upd, n, self._last_n)
        self._n_upd = self._n_upd + upd.astype(np.int64)
        self._hold = np.zeros(self.B, bool)
        # phase estimate at sample n: demod phase + reference, minus the exact phase response of the band-pass (at the
        # estimated tone frequency) and of the low-pass (at the estimated offset from the band centre)
        om = np.clip(np.angle(self._w), -self._om_max, self._om_max)
        om0 = 2.0 * np.pi * self._f0 * self._dt
        corr = -self._sos_phase(self._sos_bp, om0 + om) - self._sos_phase(self._sos_lp, om)
        gap = n - self._last_n                                      # 0 when updated this sample, else substeps held
        phi = np.angle(self._z) + om0 * n + corr + om * gap
        self._phi_est = phi
        step = om0 + om                                             # rad per substep
        psi = (phi + 0.5 * step - self._target_ph + np.pi) % (2.0 * np.pi) - np.pi   # grid-centred phase error
        prev = self._psi_prev
        d = psi - prev
        self._cross = (self._n_upd >= 2) & np.isfinite(prev) & (prev < 0.0) & (psi >= 0.0) & (d > 0.0) & (d < np.pi)
        self._psi_prev = psi

    feed_lfp_e = feed_field        # the model calls this name when model._dbs_protocol is the device

    # ------------------------------------------------------------------ pulse schedule
    def _all(self):
        return np.ones(self.B, bool)

    def _probe_extend(self, g):
        while self._probe_times[-1] <= g:
            jit = 1.0 + self._probe_rng.uniform(-0.25, 0.25)
            nxt = self._probe_times[-1] + max(1, int(round(self._probe_iv * jit)))
            self._probe_times.append(nxt)
            self._probe_set.add(nxt)

    def _shuffled_mask(self, g):
        c = int(g // self._cyc)
        eps = 1e-9
        while int(np.ceil((c + 1) * self._cyc - eps)) <= g:
            c += 1
        while int(np.ceil(c * self._cyc - eps)) > g:
            c -= 1
        s_c = int(np.ceil(c * self._cyc - eps))
        e_c = int(np.ceil((c + 1) * self._cyc - eps))
        off = np.random.default_rng([self.seed, 15, c]).integers(0, e_c - s_c, size=self.B)
        return (g - s_c) == off

    def _pulse_mask(self, g):
        f = self.form
        if f == 'train':
            return self._all() if (g - self._phase0) % self._P == 0 else None
        if f == 'burst':
            r = (g - self._phase0) % self._Pb
            return self._all() if (r % self.burst_isi == 0 and r // self.burst_isi < self.burst_n) else None
        if f == 'poisson':
            m = np.random.default_rng([self.seed, 13, g]).random(self.B) < self._p_pois
            return m if m.any() else None
        if f == 'probe':
            self._probe_extend(g)
            return self._all() if g in self._probe_set else None
        if f == 'phase_shuffled':
            if self._n_calls < self.warmup_substeps:             # warm-up counted from the device's first call
                return None
            m = self._shuffled_mask(g)
            return m if m.any() else None
        if f == 'phase_locked':
            if self._n_fed < self._n_calls + 1:                  # no new field sample since the last decision
                self.n_stale += 1
                self._stale_run += 1
                if not self._warned_stale:
                    self._warned_stale = True
                    _warnings.warn('PulsePatternDevice(phase_locked): no fresh field sample for this substep; the model '
                                   'must call dev.feed_lfp_e every substep before vkick (set model._dbs_protocol = dev)')
                if self._stale_run >= self._STALE_LIMIT:
                    raise RuntimeError('phase_locked device is not being fed the field (fed %d samples, %d decisions)'
                                       % (self._n_fed, self._n_calls))
                return None
            if self._n_fed > self._n_calls + 1:                  # vkick was not called for some substeps: re-sync
                self._n_calls = self._n_fed - 1
            self._stale_run = 0
            self._refr = np.maximum(self._refr - 1, 0)
            if self._n_calls < self.warmup_substeps:
                return None
            m = self._cross & (self._refr == 0)
            return m if m.any() else None
        return None

    # ------------------------------------------------------------------ the two model-facing callables
    def vkick(self, t, substep):
        """-> torch.Tensor [B, n_total] to add to the membrane this substep, or None (byte-identical to no stimulation)."""
        g = self.clock(t, substep)
        if g == self._last_g:
            return self._last_ret
        kick = None
        pend = self._ad_pending.pop(g, None)
        if self._ad_pending:                                      # drop entries the clock has already passed
            self._ad_pending = {k: v for k, v in self._ad_pending.items() if k > g}
        # 1) pulse scheduled for this substep (nothing for 'dc'; nothing when disabled or amp == 0: not logged,
        #    not charged, not blanked, no refractory or hold, no antidromic kick; the schedule itself keeps running)
        fresh = (self.form != 'phase_locked') or (self._n_fed >= self._n_calls + 1)
        mask = self._pulse_mask(g) if self.form != 'dc' else None
        if fresh:
            self._n_calls += 1                                    # one decision per substep (a stale phase_locked call is not one)
        if (not self.enabled) or self.amp == 0.0:
            mask = None
        if mask is not None:
            kick = torch.zeros(self.B, self.n_total)
            rows = torch.as_tensor(np.nonzero(mask)[0])[:, None]
            kick[rows, torch.as_tensor(self._tcols)[None, :]] = self.amp * self.v_gap
            nm = int(mask.sum())
            self.pulse_log.append((g, mask.copy()))
            ph = np.full(self.B, np.nan)
            if self.form == 'phase_locked':
                ph[mask] = np.mod(self._phi_est[mask], 2.0 * np.pi)
                self._refr = np.where(mask, self._refr_len, self._refr)
                if self.HOLD_AFTER_PULSE:
                    self._hold = mask.copy()
            self.pulse_phase.append(ph)
            self.charge['pulses'] += nm
            self.charge['md'] += self.amp * self.n_target * nm
            self.charge['pulse_substeps'] += 1
            if self._ad_on:
                # instantaneous rate per batch element from the interval to ITS previous pulse; 0.80 for the first pulse
                # (and when the device clock ran backwards, e.g. the same trial index replayed)
                prev = self._last_pulse_g
                dtg = g - prev
                valid = (prev >= 0) & (dtg > 0)
                rate = 1000.0 / (self.dt_ms * np.maximum(dtg, 1))
                succ = np.where(valid, self.antidromic_success(rate), self._AD_SUCC[0])
                self._ad_pending[g + 1] = (mask.copy(), succ)
            self._last_pulse_g = np.where(mask, g, self._last_pulse_g)
        # 2) antidromic kick from the pulse one substep ago
        if pend is not None and self._ad_on:
            pmask, psucc = pend
            p = np.clip(self.antidromic_gain * psucc[:, None] * (self._ad_w / self._ad_wmax)[None, :], 0.0, 1.0)   # [B, n_e]
            u = np.random.default_rng([self.seed, 21, g]).random((self.B, self.n_e))
            hits = (u < p) & pmask[:, None]
            nh = int(hits.sum())
            if nh:
                if kick is None:
                    kick = torch.zeros(self.B, self.n_total)
                kick[:, :self.n_e] += torch.from_numpy(hits.astype(np.float32)) * (self.ANTIDROMIC_KICK * self.v_gap)
                self.charge['antidromic_e'] += nh
        if kick is not None and not bool((kick != 0).any()):
            kick = None
        self._last_g, self._last_ret = g, kick
        return kick

    def current(self, t, substep):
        """-> torch.Tensor [1, n_total] constant subthreshold current for form 'dc' (target MD cells), else None."""
        if self.form != 'dc' or not self.enabled or self.dc == 0.0:
            return None
        self.charge['dc'] += abs(self.dc) * self.n_target
        cur = torch.zeros(1, self.n_total)
        cur[0, torch.as_tensor(self._tcols)] = self.dc
        return cur

    __call__ = current             # so model._dbs_protocol = dev works (the model calls fn(t, substep))

    # ------------------------------------------------------------------ blanking, bookkeeping
    def blank_mask(self, g0, g1):
        """bool [B, g1-g0], True = blanked: each pulse's substep and the next one (4 ms)."""
        g0, g1 = int(g0), int(g1)
        m = np.zeros((self.B, max(g1 - g0, 0)), bool)
        for g, pm in self.pulse_log:
            for gg in range(g, g + self.BLANK_SUBSTEPS):
                if g0 <= gg < g1:
                    m[pm, gg - g0] = True
        return m

    def describe(self):
        d = {'form': self.form, 'target': self.target, 'amp': self.amp, 'B': self.B, 'n_target': self.n_target,
             'freq_hz': self.freq_hz, 'dt_ms': self.dt_ms, 'antidromic_gain': self.antidromic_gain,
             'enabled': self.enabled, 'seed': self.seed}
        if self.form in ('phase_locked', 'phase_shuffled'):
            d.update(band=self.band, phase_deg=self.phase_deg, warmup_substeps=self.warmup_substeps)
        return d
