"""
Phase 1: Drop-in Norse LIF RNN - Conservative srnn-2afc style
===============================================================

Spiking replacement for EIRNN that:
- Matches forward_rnn(inputs, init_state) API exactly
- Uses refractory LIF + SuperSpike surrogate gradients
- Includes OU baseline current (CRITICAL: +408% WM improvement)
- PSP-based readout (not raw spikes)
- 2ms internal substeps (10× per 20ms external frame)
- Current injection (continuous, preserves signed evidence)

References:
- srnn-2afc: https://github.com/Jakexxh/srnn-2afc
- Norse docs: https://norse.github.io/norse/learning.html
"""

import math
import numpy as np
import torch
import torch.nn as nn

# Phase 1 (Patch A): Cell-type-specific connectivity and Dale's law
try:
    from .cell_type_utils import (
        split_inhibitory,
        make_type_indices,
        pfc_mask,
        overlap_mask,
        md_masks,
        md_init_scales,
        apply_dale,
        get_synaptic_taus,
        validate_mask,
        validate_dale
    )
except ImportError:
    # Fallback for direct script execution
    from cell_type_utils import (
        split_inhibitory,
        make_type_indices,
        pfc_mask,
        overlap_mask,
        md_masks,
        md_init_scales,
        apply_dale,
        get_synaptic_taus,
        validate_mask,
        validate_dale
    )


class SuperSpike(torch.autograd.Function):
    """
    SuperSpike surrogate gradient for spike function.

    Forward: Hard threshold (Heaviside)
    Backward: 1 / (alpha * |v - v_th| + 1)²

    Matches Norse's implementation: peak=1.0 at threshold, alpha controls width.
    Higher alpha = narrower window around threshold.

    BUG FIX (Mar 2 2026): Previous formula was alpha/(alpha+|u|)² which has
    peak=1/alpha. With alpha=1000, this gave 0.001 peak — 1000x too small.
    The correct Norse/Zenke form is 1/(alpha*|u|+1)² with peak=1.0.

    Reference: Zenke & Ganguli 2018, Norse superspike.py
    """
    @staticmethod
    def forward(ctx, v, v_th, alpha):
        """
        Args:
            v: membrane potential [B, N]
            v_th: threshold [scalar or broadcastable]
            alpha: surrogate width (higher = narrower). Default 100.

        Returns:
            spikes: binary [B, N]
        """
        ctx.save_for_backward(v, torch.as_tensor(v_th), torch.as_tensor(alpha))
        return (v >= v_th).float()

    @staticmethod
    def backward(ctx, grad_output):
        """
        Surrogate gradient: dL/dv = dL/dz * 1 / (alpha * |v - v_th| + 1)²
        Peak = 1.0 at v = v_th. Alpha controls how fast it decays away from threshold.
        """
        v, v_th, alpha = ctx.saved_tensors
        grad_input = grad_output.clone()

        # SuperSpike derivative — matches Norse: 1 / (alpha * |u| + 1)²
        dz_dv = 1.0 / (alpha * (v - v_th).abs() + 1.0) ** 2

        return grad_input * dz_dv, None, None


class OrnsteinUhlenbeckCurrent(nn.Module):
    """
    Stochastic baseline current using Ornstein-Uhlenbeck process.

    From issues_fixes.md:
    - Impact: +408% WM improvement (0.027 → 0.139)
    - scale=0.041, std=0.002, alpha=1.0 (strong temporal correlation)
    - Initial: truncnorm(1.8, 2.4, loc=2.0, scale=0.1)

    Prevents PSP collapse during delay periods.

    IMPORTANT: Noise is detached from computation graph (not trainable),
    but the current itself flows gradients through for debugging/analysis.
    """
    def __init__(self, n_neurons, scale=0.041, std=0.002, alpha=1.0, mu=2.0, device='cpu', substeps_per_frame=10):
        super().__init__()
        self.n_neurons = n_neurons
        # FIX (Dec 19, 2025): Removed /substeps_per_frame - it was a double-scaling bug!
        # ou_current.step() is called INSIDE the substep loop (once per 2ms), so dividing
        # by substeps here applied the "distribute across substeps" correction twice.
        # This crushed baseline amplitude by 10×, starving the network of excitability.
        # With baseline_scale=0.25, this gives mu_scaled ≈ 0.02 instead of 0.002.
        self.scale = scale  # NO division - OU is already per-substep

        # CRITICAL FIX #4: Match SRNN-2AFC noise strength (0.002 per 2ms step)
        # Previous: std / sqrt(substeps) = 0.002 / 3.16 ≈ 0.000632 (3.2× too weak!)
        # SRNN-2AFC: Uses 0.002 per 2ms step directly (main.py:45)
        self.std = std  # Match SRNN-2AFC (was std/sqrt(10) - 3.2× too weak!)

        self.alpha = alpha  # Temporal correlation strength
        self.device = device
        self.dt = 0.002  # 2ms substep

        # CRITICAL FIX (Dec 19, 2025): OU mean-reversion target
        # OLD BUG: mean-reverted to 0 → baseline collapsed during trial → silent neurons at response epoch
        # NEW: mean-revert to positive mu → sustained tonic drive throughout trial
        # mu is in the same units as pre-scaled baseline initializer (~2.0)
        self.mu = mu
        self.mu_scaled = mu * self.scale  # Pre-scale for step() efficiency

        # State (not a buffer - we'll manage it as a regular tensor)
        self.baseline = None

        print(f"  • OU scaled for substepping: scale={self.scale:.5f}, std={self.std:.5f}, mu={mu:.2f}")

    def initialize(self, batch_size):
        """Initialize baseline currents for a new batch."""
        # Truncated normal: sample from [1.8, 2.4]
        baseline = torch.randn(batch_size, self.n_neurons, device=self.device) * 0.1 + 2.0
        baseline = baseline.clamp(1.8, 2.4)
        self.baseline = baseline * self.scale
        # Detach initialization to not backprop through it
        self.baseline = self.baseline.detach()

    def step(self):
        """
        One OU step: dB = alpha * (mu - B) * dt + std * sqrt(dt) * N(0,1)

        CRITICAL FIX (Dec 19, 2025): Mean-revert to positive mu, NOT to zero!
        OLD BUG: dB = -alpha * B * dt + noise → baseline decays by e^(-alpha*T) over trial
                 With alpha=1, dt=0.002, T=1020 substeps: decay factor = e^(-2.04) ≈ 0.13
                 → Neurons went silent during response epoch when loss is computed!
        NEW:     dB = alpha * (mu - B) * dt + noise → baseline fluctuates around mu
                 → Sustained tonic drive throughout trial, neurons stay near threshold

        Fully detached - this is additive noise, not trainable.
        """
        if self.baseline is None:
            raise RuntimeError("Must call initialize() before step()")

        # Generate noise
        noise = torch.randn_like(self.baseline) * self.std * math.sqrt(self.dt)

        # OU update with mean-reversion to mu_scaled (NOT to 0!)
        mu = getattr(self, 'mu_scaled', 0.0)  # Fallback for backward compatibility
        self.baseline = self.baseline + self.alpha * (mu - self.baseline) * self.dt + noise

        # Return detached (no gradients through noise)
        return self.baseline.detach()


class DBSWaveformGenerator:
    """
    Frequency-patterned DBS waveform generator for closed-loop stimulation.

    Generates current injection waveforms at 2ms substep resolution (supports up to 250Hz).
    Called by the model's _dbs_protocol hook at each substep.

    Sign convention:
        POSITIVE amplitude = excitatory (increases MD firing)
        NEGATIVE amplitude = inhibitory (suppresses MD firing)
        Over-gating rescue uses NEGATIVE amplitude to reduce excessive MD drive.

    Protocols:
        tonic:    Sustained pulses at specified frequency (e.g., 130Hz clinical DBS)
        burst:    5 pulses at 300Hz burst, repeated at theta rate (5Hz) for pattern-breaking
        adaptive: Amplitude scaled by controller's distance metric (closed-loop)

    Args:
        protocol: 'tonic', 'burst', or 'adaptive'
        amplitude: Base current amplitude (sign matters: + excitatory, - inhibitory)
        frequency: Pulse frequency in Hz (default 130Hz for tonic)
        burst_theta_hz: Burst repetition rate (default 5Hz)
        n_md: Total MD neurons
        n_md1: MD1 neurons (first half)
        target: 'all_md', 'md1', or 'md2'
        device: torch device
    """
    def __init__(self, protocol='tonic', amplitude=0.01, frequency=130.0,
                 burst_theta_hz=5.0, n_md=60, n_md1=30, target='all_md', device='cpu'):
        self.protocol = protocol
        self.amplitude = amplitude
        self.frequency = frequency
        self.burst_theta_hz = burst_theta_hz
        self.n_md = n_md
        self.n_md1 = n_md1
        self.target = target
        self.device = device
        self.dt = 0.002  # 2ms substep

        # Pre-compute timing constants (in substeps)
        # tonic: pulse period in substeps
        self.tonic_period = max(1, round(1.0 / (frequency * self.dt))) if frequency > 0 else 1
        # burst: inter-pulse interval within burst (300Hz = every ~1.67 substeps → round to 2)
        self.burst_ipi = max(1, round(1.0 / (300.0 * self.dt)))
        self.burst_n_pulses = 5
        # burst theta: period between burst onsets
        self.burst_theta_period = max(1, round(1.0 / (burst_theta_hz * self.dt)))

        # Target mask: [n_md] boolean
        self.mask = torch.zeros(n_md, device=device)
        if target == 'all_md':
            self.mask[:] = 1.0
        elif target == 'md1':
            self.mask[:n_md1] = 1.0
        elif target == 'md2':
            self.mask[n_md1:] = 1.0

        # For adaptive protocol: amplitude multiplier set by controller
        self._adaptive_scale = 1.0

        # Pulse counter for diagnostics
        self.total_pulses = 0

    def set_adaptive_scale(self, scale):
        """Called by ClosedLoopDBSController to modulate amplitude."""
        self._adaptive_scale = float(scale)

    def __call__(self, frame_idx, substep_idx):
        """Generate DBS current for this substep.

        Returns:
            Tensor [1, n_md] or None if no pulse this substep.
        """
        global_substep = frame_idx * 10 + substep_idx

        amp = self.amplitude
        if self.protocol == 'adaptive':
            amp = self.amplitude * self._adaptive_scale

        if self.protocol in ('tonic', 'adaptive'):
            # Pulse at regular intervals
            if global_substep % self.tonic_period == 0:
                self.total_pulses += 1
                return (amp * self.mask).unsqueeze(0)
            return None

        elif self.protocol == 'burst':
            # Burst of 5 pulses at 300Hz, repeated at theta rate
            pos_in_theta = global_substep % self.burst_theta_period
            if pos_in_theta < self.burst_n_pulses * self.burst_ipi:
                if pos_in_theta % self.burst_ipi == 0:
                    self.total_pulses += 1
                    return (amp * self.mask).unsqueeze(0)
            return None

        return None

    def reset(self):
        """Reset pulse counter between trials."""
        self.total_pulses = 0


class HomeostaticController:
    """
    Homeostatic excitability controller for E neurons (Dec 20, 2025).

    Instead of manually tuning OU baseline to find the narrow bifurcation point,
    this controller automatically adjusts an ADDITIVE offset to E neurons to
    chase a target firing rate. This turns the "knife-edge" into a wide basin.

    Biology: Implements synaptic scaling / intrinsic plasticity - neurons that
    fire too little become more excitable, neurons that fire too much become less.

    Key design choices:
    - ADDITIVE control (not multiplicative) - behaves better near bifurcations
    - Slow updates (every N batches) with gentle exponential adjustment
    - Bounded to prevent runaway in either direction
    - Tracks exponential moving average of E firing rate for stability

    Reference: Turrigiano & Nelson 2004, "Homeostatic plasticity in the developing nervous system"
    """

    def __init__(self, target_rate=8.0, eta=0.005, mu_min=0.0, mu_max=0.1,
                 update_interval=10, ema_alpha=0.1, device='cpu'):
        """
        Args:
            target_rate: Target E firing rate in Hz (default 8 Hz, middle of 5-15 Hz range)
            eta: Learning rate for homeostatic adjustment (0.001-0.01 typical)
            mu_min: Minimum additive offset (prevents going negative)
            mu_max: Maximum additive offset (prevents explosion)
            update_interval: Update offset every N training steps
            ema_alpha: Exponential moving average coefficient for rate tracking
            device: torch device
        """
        self.target_rate = target_rate
        self.eta = eta
        self.mu_min = mu_min
        self.mu_max = mu_max
        self.update_interval = update_interval
        self.ema_alpha = ema_alpha
        self.device = device

        # Current additive offset for E neurons (starts at 0, will increase if E is silent)
        self.mu_offset_E = 0.01  # Small initial offset

        # Exponential moving average of E firing rate
        self.rate_ema = target_rate  # Initialize at target

        # Step counter
        self.step_count = 0

        print(f"  ✓ Homeostatic controller: target={target_rate}Hz, η={eta}, "
              f"bounds=[{mu_min}, {mu_max}], update every {update_interval} steps")

    def update(self, e_firing_rate_hz):
        """
        Update the homeostatic offset based on observed E firing rate.

        Called after each training step with the current E firing rate.
        Only actually updates the offset every update_interval steps.

        Args:
            e_firing_rate_hz: Current mean E neuron firing rate in Hz

        Returns:
            mu_offset_E: Current additive offset for E neurons
        """
        self.step_count += 1

        # Update exponential moving average of firing rate
        self.rate_ema = self.ema_alpha * e_firing_rate_hz + (1 - self.ema_alpha) * self.rate_ema

        # Only update offset every N steps for stability
        if self.step_count % self.update_interval == 0:
            # Compute error (positive if we need more activity)
            error = self.target_rate - self.rate_ema

            # Multiplicative update with exponential: mu ← mu * exp(η * error)
            # This is gentler than additive updates and naturally bounded
            scale = math.exp(self.eta * error)
            new_mu = self.mu_offset_E * scale

            # Clip to bounds
            self.mu_offset_E = max(self.mu_min, min(self.mu_max, new_mu))

            # Prevent complete collapse - if mu is near minimum and rate is very low,
            # give it a nudge
            if self.rate_ema < 1.0 and self.mu_offset_E < 0.005:
                self.mu_offset_E = 0.01  # Reset to small positive value

        return self.mu_offset_E

    def get_offset(self):
        """Get current additive offset for E neurons."""
        return self.mu_offset_E

    def get_stats(self):
        """Get current controller state for logging."""
        return {
            'mu_offset_E': self.mu_offset_E,
            'rate_ema': self.rate_ema,
            'target_rate': self.target_rate,
            'step_count': self.step_count
        }


class NorseLIF_RNN(nn.Module):
    """
    Drop-in replacement for EIRNN using Norse LIF neurons.

    Architecture:
    - Input: [T, B, n_input] time-major
    - Recurrent: LIF neurons with refractory period
    - Readout: PSP trace (low-pass filtered spikes) → linear
    - Substeps: 10× 2ms steps per 20ms external frame
    """

    def __init__(self, hp, is_cuda=True, use_li_readout=False, tau_psp_ms=10.0, direct_readout=False,
                 save_spike_trains=False, use_cell_types=False, use_celltype_taus=True, use_celltype_masks=True,
                 pv_tau_scale=1.0, som_tau_scale=1.0, vip_tau_scale=1.0):
        super().__init__()
        self.hp = hp
        self.device = 'cuda' if is_cuda and torch.cuda.is_available() else 'cpu'
        self.tau_psp_ms = tau_psp_ms  # PSP timescale in milliseconds (default 10ms)
        self.save_spike_trains = save_spike_trains  # Enable high-res (2ms) spike recording for visualization
        self.save_neural_data = False  # Enable neural data collection for mechanistic analysis
        self.direct_readout = direct_readout  # If True, use raw membrane voltage for readout

        # PATCH A TOGGLE: Enable/disable cell-type-specific features
        # If False: original model (generic E/I, no Dale's law, uniform tau_syn)
        # If True: cell-type model (PV/SOM/VIP, Dale's law, cell-specific tau_syn)
        self.use_cell_types = use_cell_types

        # TAU TOGGLE: Enable/disable cell-type-specific synaptic time constants
        # If True: PV=5ms, SOM=40ms, VIP=10ms (biologically realistic)
        # If False: All I neurons use uniform 40ms (E/I-like, for debugging)
        # Only relevant when use_cell_types=True
        self.use_celltype_taus = use_celltype_taus

        # MASK TOGGLE: Enable/disable cell-type-specific connectivity masks
        # If True: Apply PFC microcircuit motifs (VIP→SOM only, PV→E/PV only, etc.)
        # If False: All-to-all connectivity like simple E/I model (for debugging)
        # Only relevant when use_cell_types=True
        self.use_celltype_masks = use_celltype_masks

        # Network dimensions (match EIRNN)
        self.n_input = hp['n_input']
        self.n_rnn = hp['n_rnn']
        self.n_md = hp.get('n_md', 0)
        self.n_total = self.n_rnn + self.n_md
        self.n_output = hp['n_output']

        # FIX (Dec 12, 2025): MD input scaling factor (md_input_gain)
        # MD neurons need stronger input than PFC to overcome threshold and actually fire.
        # This is analogous to Zhang/Chen's κ gain parameter for MD excitability.
        # Without this, MD stays silent at ~0.7Hz and cannot gate PFC.
        # Tested: 2.5× still gave MD=0.7Hz. Trying 5.0× to hit target 3-10 Hz.
        # NOTE: Named md_input_gain to avoid confusion with config lambda_md (channel splitting)
        self.md_input_gain = hp.get('md_input_gain', 5.0)
        # md_no_sensory [de-sync, default OFF]: MD is higher-order thalamus -> no direct sensory
        # afferents (Schmitt 2017: PFC->MD is the driver, sensory reaches MD only via cortex). When
        # ON, the input->MD rows of weight_ih are zeroed so MD is driven ONLY by PFC->MD recurrence;
        # this removes the direct sensory->MD->PFC->MD positive loop that drives over-synchronization.
        self.md_no_sensory = hp.get('md_no_sensory', False)
        # pfc_no_cue [spiking-required construction, default OFF]: cut the DIRECT context-cue -> PFC path
        # (weight_ih cue-ring columns -> PFC rows) so context reaches PFC ONLY via MD. Without this, PFC
        # solves the task from the cue directly and any MD-timing mechanism reads as a null (the direct-cue
        # rate leak, identical in the rate twin). Mirrors md_no_sensory (init-zero + grad-hook). Applied in
        # the weight_ih block below. Default OFF -> baseline byte-identical.
        self.pfc_no_cue = hp.get('pfc_no_cue', False)
        # gain_e_only [default OFF]: MD gain on E cells ONLY, so MD does not amplify inhibition onto
        # interneurons (Schmitt 2017 Methods p.17). Consumed in the g_zhang block; needs use_cell_types.
        self.gain_e_only = hp.get('gain_e_only', False)
        if self.gain_e_only and not self.use_cell_types:
            raise ValueError('gain_e_only requires use_cell_types: without cell types there is no '
                             'E/PV/SOM/VIP split to restrict the gain to, and the flag would be a silent no-op')
        # gain_e_pre_only [PROBE 2026-09-23, default OFF]: freeze g_post on the E ROWS at gain_e_post_const so no synapse
        # ONTO E is MD-modulated; E's OUTPUT stays gated via g_pre. Tests the E<-PV-gain sign inversion (CURRENT_STATUS
        # D.2026-09-23g). Consumed in the g_zhang block; needs use_cell_types.
        self.gain_e_pre_only = bool(hp.get('gain_e_pre_only', False))
        # 2026-09-28 --gain_ee_only / --gain_src_md2 (realistic placement: Schmitt 2017 Methods p.17 RS-RS gain only;
        # Mukherjee 2021 D2/MD2 route = amplification). Default OFF = byte-identical.
        self.gain_ee_only = bool(hp.get('gain_ee_only', False))
        self.gain_src_md2 = bool(hp.get('gain_src_md2', False))
        if (self.gain_ee_only or self.gain_src_md2) and not self.use_cell_types:
            raise ValueError('--gain_ee_only / --gain_src_md2 need use_cell_types (E block and MD1/MD2 halves)')
        # [MD-OUTPUT-KAPPA 2026-09-30, eirescue copy; default OFF = byte-identical] Zhang et al. 2025 Nat Commun 16:2640
        # Eq (17) p.21: tau x_PFC' = -x_PFC + W_rec_new r_PFC + W_MD->PFC (r_MD + kappa) + W_in u + sigma xi, "whereas the MD
        # dynamics remained unchanged". kappa (spikes per 2 ms substep) is added to MD OUTPUT ONLY, i.e. to the MD activity
        # as its PFC targets see it: (1) the presynaptic MD signal of the weight_hh MD columns, delivered into PFC ROWS ONLY
        # (MD1->PV, MD2->VIP; MD->E is zero in s456), and (2) the MD trace (psp_trace MD columns, 10 ms) that the MD->PFC
        # gain / additive arms read, BEFORE the 18 ms loop ring. It never enters MD rows (E->MD, MD->MD), the MD membrane,
        # MD spikes, MD SFA/refractoriness or the MD presynaptic STP resources.
        self.md_output_kappa = float(hp.get('md_output_kappa', 0.0) or 0.0)
        if self.md_output_kappa < 0.0:
            raise ValueError('md_output_kappa must be >= 0 (Zhang Eq 17: a positive gain), got %r' % self.md_output_kappa)
        self._mdk_gate = True
        if self.md_output_kappa > 0.0:
            self.md_output_kappa_pops = str(hp.get('md_output_kappa_pops', 'all_md') or 'all_md')
            if self.md_output_kappa_pops not in ('all_md', 'md1', 'md2'):
                raise ValueError('md_output_kappa_pops must be all_md|md1|md2, got %r' % self.md_output_kappa_pops)
            _kw = hp.get('md_output_kappa_win', None)
            self.md_output_kappa_win = (int(_kw[0]), int(_kw[1])) if _kw else (0, 10 ** 9)
            if not (0 <= self.md_output_kappa_win[0] < self.md_output_kappa_win[1]):
                raise ValueError('md_output_kappa_win needs 0 <= on < off substeps, got %r' % (self.md_output_kappa_win,))
            _kb = str(hp.get('md_output_kappa_blocks', 'all') or 'all').strip()
            self.md_output_kappa_blocks = None if _kb == 'all' else tuple(int(_x) for _x in _kb.split(',') if _x.strip() != '')
            self.md_output_kappa_block_trials = int(hp.get('md_output_kappa_block_trials', 0) or 0)
            self.md_output_kappa_stp = str(hp.get('md_output_kappa_stp', 'pre') or 'pre')
            if self.md_output_kappa_stp not in ('pre', 'post'):
                raise ValueError('md_output_kappa_stp must be pre|post, got %r' % self.md_output_kappa_stp)
            self._mdk_gate = self.md_output_kappa_blocks is None   # per-trial gate; the switch audit overrides it
            self._mdk_checked = False
            self._mdk_live_printed = False
            self._mdk_carry_end = 0.0
            print('[MD-OUTPUT-KAPPA LIVE] kappa=%g spikes/substep on MD OUTPUT only | pops=%s | win=[%d,%s) substeps | '
                  'blocks=%s | first %s trial(s) of each block | stp=%s | targets: weight_hh MD cols -> PFC rows + MD trace '
                  'read by the MD->PFC gain/add arms (before the loop ring) | MD rows, MD membrane, MD spikes, MD STP: untouched'
                  % (self.md_output_kappa, self.md_output_kappa_pops, self.md_output_kappa_win[0],
                     'end' if self.md_output_kappa_win[1] >= 10 ** 9 else str(self.md_output_kappa_win[1]),
                     'all' if self.md_output_kappa_blocks is None else ','.join(str(_x) for _x in self.md_output_kappa_blocks),
                     'all' if self.md_output_kappa_block_trials <= 0 else str(self.md_output_kappa_block_trials),
                     self.md_output_kappa_stp))
        self.gain_e_post_const = float(hp.get('gain_e_post_const', 0.5))
        # [V2 2026-10-01, ruling 24] F2 / F2b / F3. Default OFF = byte-identical. Consumed in _compute_gated_recurrence.
        self.gain_es_lambda = float(hp.get('gain_es_lambda', 0.0) or 0.0)
        self.gain_es_momentum = float(hp.get('gain_es_momentum', 0.01) or 0.01)
        self.gain_balanced_map = bool(hp.get('gain_balanced_map', False))
        self.gain_via_md2_stp = bool(hp.get('gain_via_md2_stp', False))
        if (self.gain_es_lambda != 0.0 or self.gain_balanced_map) and not (self.gain_ee_only and self.gain_src_md2):
            raise ValueError('[V2] --gain_es_lambda / --gain_balanced_map need --gain_ee_only and --gain_src_md2 (ZWN placement)')
        if self.gain_via_md2_stp and not (self.gain_src_md2 and bool(hp.get('use_md_stp', False))):
            raise ValueError('[V2] --gain_via_md2_stp needs --gain_src_md2 and use_md_stp')
        self._gbar_update = False; self._gbar_acc = None; self._gbar_cnt = 0; self._gbar_commits = 0
        self._f3_trace = None; self._v2_alpha_psp = None; self._v2_probe = None
        if self.gain_e_pre_only and not self.use_cell_types:
            raise ValueError('gain_e_pre_only requires use_cell_types: there are no E rows to freeze without them')

        # OU baseline boost factors (Dec 12, 2025)
        # pfc_ou_boost: Scale for PFC baseline current. 2.5×=E~1-5Hz (low), 4.0-5.0×=E~8-15Hz (target)
        # md_ou_boost: Scale for MD baseline current. 10×=MD~4-8Hz (target)
        self.pfc_ou_boost = hp.get('pfc_ou_boost', 4.0)
        self.md_ou_boost = hp.get('md_ou_boost', 10.0)

        # CELL-TYPE-SPECIFIC OU BOOSTS (Dec 19, 2025)
        # Critical fix: E neurons are comatose (~1Hz) while PV is overactive (suppressing E)
        # Instead of uniform pfc_ou_boost, apply different boosts to each cell type:
        # - ou_boost_E: Boost for E neurons (need MORE drive to reach threshold)
        # - ou_boost_PV: Boost for PV neurons (need LESS drive to avoid over-suppression of E)
        # - ou_boost_SOM/VIP: Moderate boosts
        # These multiply on top of pfc_ou_boost: final_boost = pfc_ou_boost * ou_boost_{type}
        self.ou_boost_E = hp.get('ou_boost_E', 1.0)      # Default 1.0 = no change
        self.ou_boost_PV = hp.get('ou_boost_PV', 1.0)    # Default 1.0 = no change
        self.ou_boost_SOM = hp.get('ou_boost_SOM', 1.0)  # Default 1.0 = no change
        self.ou_boost_VIP = hp.get('ou_boost_VIP', 1.0)  # Default 1.0 = no change

        self.n_pfc = self.n_rnn  # Alias for clarity

        # E/I split (for backward compatibility and cell types)
        # CRITICAL FIX: Split should ONLY apply to PFC (n_rnn), NOT total (n_rnn+n_md)
        # Original model: E/I only within PFC, MD is separate
        self.e_prop = hp.get('e_prop', 0.8)
        self.n_e = int(self.n_rnn * self.e_prop)  # Was: n_total (caused VIP/MD overlap!)
        self.n_i = self.n_rnn - self.n_e          # Was: n_total - n_e

        if self.use_cell_types:
            # PATCH A: Split inhibitory into three subtypes (PV, SOM, VIP)
            # cont-68: SOM/PV density ratio is an hp knob (CAMINOS beta lever). Defaults 0.4/0.3 = old hardcoded (byte-identical).
            self.n_pv, self.n_som, self.n_vip = split_inhibitory(
                self.n_i, pv_frac=float(hp.get('pv_frac', 0.4)), som_frac=float(hp.get('som_frac', 0.3)))

            # Create cell-type indices for masking and Dale's law
            self.idx = make_type_indices(self.n_e, self.n_pv, self.n_som, self.n_vip)
            if getattr(self, 'gain_es_lambda', 0.0) != 0.0:   # [V2 F2] persistent: saved in every checkpoint; NaN = not yet set
                self.register_buffer('gbar_e', torch.full((self.n_e,), float('nan'), device=self.device))

            # PATCH A: Dual MD channels (MD1→PV pathway, MD2→VIP pathway)
            self.n_md1 = self.n_md // 2
            self.n_md2 = self.n_md - self.n_md1
            self.md1_ids = list(range(self.n_md1))
            self.md2_ids = list(range(self.n_md1, self.n_md))
        else:
            # BASELINE: Generic E/I split (original behavior)
            self.n_pv = 0
            self.n_som = 0
            self.n_vip = 0
            self.idx = None  # No cell-type indices needed

        # Time constants
        self.dt = 0.002  # 2ms substep
        self.substeps_per_frame = 10  # 10 × 2ms = 20ms external frame
        self.tau_mem = 0.020  # 20ms membrane time constant (PFC)

        # TRUNCATED BPTT (Dec 2, 2025): Cap gradient path to prevent vanishing
        # Without truncation: BPTT depth = T_frames × 10 substeps = ~1020 steps
        # With truncation every 25 frames: BPTT depth = 25 × 10 = ~250 steps
        # Set to 0 to disable (full BPTT), or positive int for truncation window
        # NOTE: Window must be larger than decoder window (20 frames) to allow gradient flow
        # tbptt_window: 25=default (truncate every 25 frames), 50=extended, 0=disabled (full BPTT)
        # Full BPTT may need gradient clipping; extended window better for RDM working memory task
        self.tbptt_window = hp.get('tbptt_window', 25)  # Configurable via hp (Dec 12, 2025)

        # Synaptic time constants (baseline or cell-type-specific)
        self.tau_syn_ex = 0.035 * float(self.hp.get('ex_tau_scale', 1.0))  # 35ms * ex_tau_scale (CLI knob; <1 speeds E->PV limb for gamma/PING)
        # Route 2: explicit MD<->PFC conduction-loop delay (units = 2ms substeps; 0 = OFF = current behavior).
        # When >0, the MD->PFC feedback signal (r_MD = psp_trace[:, n_pfc:]) is read from `md_loop_delay`
        # substeps ago via a per-trial ring buffer, so the loop can ring at ~1/(2*delay*dt). DEFAULT-OFF.
        self.md_loop_delay = int(self.hp.get('md_loop_delay', 0))
        # [CT DELAY 2026-09-08] Corticothalamic limb delay, in substeps. md_loop_delay above delays
        # MD->PFC (thalamocortical), where real conduction is only 2-5 ms. The SLOW limb in vivo is
        # cortex->thalamus (10-20 ms), and the model had NO delay on it at all, so the loop was
        # asymmetric in the WRONG direction. MEASURED consequence: the MD-leads-PFC beta lag reads
        # -2 ms across a 4x sweep of md_loop_delay (matrix PART 33.30) against a +20 +- 1.4 ms mouse
        # anchor (Parnaudeau 2013 Fig 5C), i.e. the lag is unreachable by tuning the other limb.
        self.ct_delay = int(self.hp.get('ct_delay', 0))
        self._ct_ring = None; self._ct_ring_pos = 0; self._ct_ring_warm = 0
        # [TC DELAY 2026-09-08] TRUE thalamocortical delay: the MD->PFC SYNAPTIC current.
        # md_loop_delay is NOT this. It delays r_MD, the PSP trace feeding the multiplicative GAIN
        # (see _md_loop_delayed_r_MD, consumed at :3775/:3779), and leaves the weight_hh MD->PFC
        # synaptic drive instantaneous. MEASURED: sweeping md_loop_delay 28->7 moved the MD-leads-PFC
        # beta lag by ZERO (matrix 33.30), while ct_delay 0->10 moved it -2 -> -20 ms (33.34), i.e.
        # the machinery works and the limb was simply the wrong one. This delays the mirror limb, so
        # a positive MD-leads-PFC lag becomes reachable.
        self.tc_delay = int(self.hp.get('tc_delay', 0))
        self._tc_ring = None; self._tc_ring_pos = 0; self._tc_ring_warm = 0
        # Straight-through gradient through the delayed MD->PFC loop (see _md_loop_delayed_r_MD).
        # DEFAULT-OFF -> delayed feedback stays detached (byte-identical). ON -> restores per-substep
        # gradient to the additive coupling weight under md_loop_delay>0 (faster additive convergence).
        self.md_loop_grad_bypass = bool(self.hp.get('md_loop_grad_bypass', False))
        # [FIX 2026-09-08 C01] The ct/tc rings store DETACHED currents, so after the D-substep warm-up the
        # delayed limb's weight_hh block (PFC->MD under ct_delay, synaptic MD->PFC under tc_delay) gets
        # ~1e-6 of its gradient (MEASURED, sweeps/2026-09-08 harness T5). These two flags add the same
        # straight-through estimator the md ring has. Default OFF -> every existing path byte-identical.
        self.ct_delay_grad_bypass = bool(self.hp.get('ct_delay_grad_bypass', False))
        self.tc_delay_grad_bypass = bool(self.hp.get('tc_delay_grad_bypass', False))
        self._md_loop_ring = None      # ring buffer tensor [delay, B, n_md], lazily built per forward_rnn
        self._md_loop_ring_pos = 0     # write/read cursor
        self._md_loop_ring_warm = 0    # number of substeps seen this trial (for warm-fill)
        self.tau_syn_ih = 0.040  # 40ms inhibitory (baseline generic)

        if self.use_cell_types:
            if self.use_celltype_taus:
                # PATCH A: Cell-type-specific synaptic time constants (BIOLOGICALLY REALISTIC)
                # PV: 5ms (fast GABA_A, perisomatic, gamma generator)
                # SOM: 40ms (slow GABA_A+B, dendritic, beta-associated)
                # VIP: 10ms (intermediate GABA_A)
                self.tau_syn_dict = get_synaptic_taus(device=self.device)
                self.tau_syn_pv = self.tau_syn_dict['PV'].item() * pv_tau_scale * float(self.hp.get('pv_syn_tau_scale', 1.0))    # 5ms * scale
                self.tau_syn_som = self.tau_syn_dict['SOM'].item() * som_tau_scale  # 40ms * scale
                self.tau_syn_vip = self.tau_syn_dict['VIP'].item() * vip_tau_scale  # 10ms * scale
            else:
                # UNIFORM TAUS (E/I-LIKE): All inhibitory neurons use generic 40ms
                # This helps isolate whether tau differentiation causes training issues
                self.tau_syn_pv = 0.040 * pv_tau_scale * float(self.hp.get('pv_syn_tau_scale', 1.0))   # 40ms * scale
                self.tau_syn_som = 0.040 * som_tau_scale  # 40ms * scale
                self.tau_syn_vip = 0.040 * vip_tau_scale  # 40ms * scale
            self.tau_syn_ih = self.tau_syn_som  # Override generic with SOM (or uniform)

        # LIF parameters (conservative srnn-2afc style)
        # CRITICAL FIX #6 (SMOKING GUN!): Threshold (SRNN-2AFC: threshold 15mV above v_leak)
        # v_th=0.05 caused COMPLETE SILENCE (0Hz firing) - way too high!
        # SRNN-2AFC: v_leak=-65mV, v_th=-50mV → 15mV difference = 0.015V
        # Using 0.025 as reasonable value (neurons can actually spike!)
        self.v_th = 0.025  # Was 0.05 (2× too high, caused 0Hz firing!)
        self.v_rest = 0.0
        # alpha_surrogate: controls surrogate gradient width around threshold.
        # Formula: 1/(alpha*|v-vth|+1)² — peak is always 1.0, alpha controls narrowness.
        # Higher alpha = narrower window (more selective), lower = wider (more neurons contribute).
        # Norse default: 100.0. srnn-2afc uses 1000 (but with Norse's built-in peak=1.0 formula).
        # BUG FIX (Mar 2 2026): Old formula alpha/(alpha+|u|)² had peak=1/alpha=0.001 → LSM behavior.
        self.alpha_surrogate = hp.get('alpha_surrogate', 100.0)  # Norse default; configurable via hp

        # CRITICAL FIX #1 (SMOKING GUN!): Membrane resistance (SRNN-2AFC has R=0.01)
        # Without this, current has 100× stronger effect on voltage!
        # SRNN-2AFC: dv/dt includes (i * R) term where R = 0.01 (10 milliohms)
        # This scales current contribution to voltage change by 100×
        self.R = 0.01  # Membrane resistance [dimensionless in normalized units]

        # Random voltage noise (from srnn-2afc main.py line 46)
        # Adds exploration during learning - helps escape local minima
        self.rand_voltage_std = (hp.get('rand_voltage_std', 0.004) if isinstance(hp, dict) else 0.004)  # per-neuron INDEPENDENT Gaussian voltage-noise std; CLI --pfc_private_noise overrides (de-sync lever, FIX C). Default 0.004.

        # Spike-frequency adaptation (SFA) parameters - CRITICAL FIX!
        # Provides negative feedback to prevent runaway firing
        self.tau_adaptation = 0.400  # 400ms adaptation timescale (proven from srnn-2afc)
        # FIX (Dec 2, 2025): beta_sfa must scale with threshold!
        # srnn-2afc uses beta=1.6 with v_th=-0.050 (gap=0.015 from v_leak=-0.065)
        # Our model uses v_th=0.025 (gap=0.025 from v_rest=0.0)
        # Scale: beta = 1.6 * (0.015 / 0.025) = 0.96
        # But even 0.96 is strong - use 0.025 (same as threshold gap) for reasonable adaptation
        self.beta_sfa = hp.get('beta_sfa', 0.025)  # [2026-07-17] now a flag (SFA STRENGTH lever). Default 0.025 = unchanged. sfa_ratio=coverage, beta_sfa=strength (Ermentrout 1998 f-I gain).
        # sfa_ratio: Fraction of EXCITATORY neurons with SFA (1.0 = all, 0.25 = 25% random)
        self.sfa_ratio = hp.get('sfa_ratio', 0.25)  # Configurable via hp
        self.decay_sfa = np.exp(-self.dt / self.tau_adaptation)

        # Create SFA mask (which neurons have adaptation)
        # FIX (Dec 19, 2025): SFA applies to EXCITATORY neurons only (E + MD), not random subset!
        # Previous: random 25% of ALL neurons (including PV/SOM/VIP interneurons)
        # Problem: SFA on interneurons reduces their inhibitory output → E runs away
        # New: SFA on excitatory neurons only (E pyramidal + MD glutamatergic)
        # This matches biology: pyramidal cells have slow K+ channels (SFA), interneurons don't
        sfa_mask = np.zeros(self.n_total)  # Start with no adaptation

        if self.use_cell_types:
            # Get excitatory neuron indices (E in PFC + all MD)
            e_idx = self.idx['E'].cpu().numpy() if isinstance(self.idx['E'], torch.Tensor) else self.idx['E']
            n_excitatory = len(e_idx) + self.n_md  # E neurons + MD neurons

            # Apply SFA to fraction of E neurons (based on sfa_ratio)
            n_sfa_e = int(len(e_idx) * self.sfa_ratio)
            sfa_e_neurons = np.random.choice(e_idx, size=n_sfa_e, replace=False)
            sfa_mask[sfa_e_neurons] = 1.0

            # Apply SFA to fraction of MD neurons.
            # [md_sfa_ratio 2026-09-04] MD-SPECIFIC OVERRIDE, following the pv_sfa_ratio pattern
            # immediately below. WHY IT EXISTS: deleting the cortical interneuron->MD limbs (the
            # anatomically correct --no_i_to_md, which Zhang's own mask forbids) removes MD's ONLY
            # rate control and MD runs to 64.6 Hz against a 2-15 Hz band. Zhang does not have this
            # problem because his MD are RATE units with a SATURATING transfer function; ours are
            # spiking LIF bounded only by refractoriness. SFA is the spiking analogue of that
            # saturation -- an intrinsic outward current after spiking, which real thalamic relay
            # cells have -- so it restores a rate bound WITHOUT adding a nucleus (TRN is ruled out
            # by the USER) and WITHOUT weakening the drive or leaning harder on a loss penalty.
            # Unset (None) -> falls back to sfa_ratio -> RNG draw size unchanged -> byte-identical.
            _md_sfa = self.hp.get('md_sfa_ratio', None)
            _md_sfa_ratio = self.sfa_ratio if _md_sfa is None else float(_md_sfa)
            n_sfa_md = int(self.n_md * _md_sfa_ratio)
            md_indices = np.arange(self.n_pfc, self.n_pfc + self.n_md)
            sfa_md_neurons = np.random.choice(md_indices, size=n_sfa_md, replace=False)
            # [md_sfa_gain 2026-09-04] STRENGTH, not coverage. The forward pass computes
            #     v_th_adaptive = v_th + sfa * beta_sfa * sfa_mask        (:2484, :2486)
            # so sfa_mask multiplies the adaptation AMPLITUDE linearly. Writing a value above 1.0
            # into the MD entries scales MD's adaptation ALONE and leaves E (and PV) at 1.0, which
            # is what makes this usable as a clean lever: beta_sfa itself is GLOBAL, so raising it
            # would also strengthen adaptation on the 25% of PFC-E cells that carry SFA and
            # confound the arm -- the same defect class as sfa_ratio setting E and MD together.
            # MEASURED, and this is why strength rather than coverage: md_sfa_ratio 1.0 at the
            # default beta_sfa 0.025 gave FULL coverage (64/64 MD cells) and moved MD only
            # 64.6 -> 61.7 Hz. Coverage was never the binding constraint. At ~62 Hz the adaptation
            # trace saturates near the per-substep spike probability (~0.12), so the threshold
            # shift is ~0.12 * 0.025 = 0.003, i.e. a fraction of a percent of threshold. To subtract
            # tens of Hz the amplitude needs to be one to two orders of magnitude larger.
            # Default 1.0 -> byte-identical to every prior run.
            _md_sfa_gain = float(self.hp.get('md_sfa_gain', 1.0))
            sfa_mask[sfa_md_neurons] = _md_sfa_gain

            # STAGE-0 PING: optional spike-frequency adaptation on a fraction of PV cells.
            # Reuses the existing SFA machinery (this sfa_mask + beta_sfa/tau_adaptation applied in
            # forward: v_th += sfa*beta_sfa*mask, sfa <- decay*sfa + (1-decay)*spikes). An ADAPTING PV
            # fires a synchronized volley then PAUSES (adaptation raises PV threshold -> PV silent ->
            # E released -> rebound), sustaining the E<->PV PING loop instead of a static clamp.
            # pv_sfa_ratio == 0.0 -> OFF -> no np.random draw (RNG stream unchanged) -> byte-identical.
            self.pv_sfa_ratio = float(self.hp.get('pv_sfa_ratio', 0.0))
            _n_sfa_pv = 0
            if self.pv_sfa_ratio > 0.0:
                pv_idx = self.idx['PV'].cpu().numpy() if isinstance(self.idx['PV'], torch.Tensor) else self.idx['PV']
                _n_sfa_pv = int(len(pv_idx) * self.pv_sfa_ratio)
                if _n_sfa_pv > 0:
                    sfa_pv_neurons = np.random.choice(pv_idx, size=_n_sfa_pv, replace=False)
                    sfa_mask[sfa_pv_neurons] = 1.0
                    print(f"  [PING] pv_sfa_ratio={self.pv_sfa_ratio} -> {_n_sfa_pv}/{len(pv_idx)} PV cells adapting (SFA volleys, tau={self.tau_adaptation*1000:.0f}ms)")

            # [VIP SFA 2026-09-04, USER DECISION] An explicit VIP rate bound, built as the exact
            # analogue of the MD bound that worked (md_sfa_ratio coverage + md_sfa_gain strength).
            # WHY A BOUND AND NOT A WIRING FIX: VIP reads 38 Hz against a 2-15 band in every arm of
            # the full Zhang set. I originally attributed that to --zhang_pv_targets removing PV->VIP;
            # THAT DIAGNOSIS IS RETRACTED (see matrix 32.15) because pfc_mask never permitted PV->VIP
            # in the first place, so the flag is a no-op and the CAUSE OF THE VIP EXCURSION IS STILL
            # UNKNOWN. This bounds the symptom on the user's instruction; it does not explain it, and
            # the diagnostic for the cause is still owed.
            # BIOLOGY: VIP interneurons show spike-frequency adaptation (they are adapting,
            # non-fast-spiking, unlike PV), so an intrinsic adaptation bound is the physiologically
            # appropriate lever here rather than a synthetic clamp.
            # 0.0 -> OFF -> no np.random draw -> RNG stream unchanged -> byte-identical.
            self.vip_sfa_ratio = float(self.hp.get('vip_sfa_ratio', 0.0))
            _n_sfa_vip = 0
            if self.vip_sfa_ratio > 0.0 and self.idx is not None and 'VIP' in self.idx:
                _vip_idx = self.idx['VIP']
                _vip_idx = _vip_idx.cpu().numpy() if isinstance(_vip_idx, torch.Tensor) else _vip_idx
                _n_sfa_vip = int(len(_vip_idx) * self.vip_sfa_ratio)
                if _n_sfa_vip > 0:
                    _vip_gain = float(self.hp.get('vip_sfa_gain', 1.0))
                    sfa_vip_neurons = np.random.choice(_vip_idx, size=_n_sfa_vip, replace=False)
                    sfa_mask[sfa_vip_neurons] = _vip_gain
                    print(f'  [VIP-SFA] vip_sfa_ratio={self.vip_sfa_ratio} gain={_vip_gain} -> '
                          f'{_n_sfa_vip}/{len(_vip_idx)} VIP cells adapting '
                          f'(tau={self.tau_adaptation*1000:.0f}ms)')

            # [SOM SFA 2026-09-11, loop lane, checklist M3] SOM/Martinotti cells are strongly adapting
            # (low-threshold spiking) in mouse cortex; exact analogue of the VIP block above.
            # 0.0 -> OFF -> no np.random draw -> RNG stream unchanged -> byte-identical.
            self.som_sfa_ratio = float(self.hp.get('som_sfa_ratio', 0.0) or 0.0)
            _n_sfa_som = 0
            if self.som_sfa_ratio > 0.0 and self.idx is not None and 'SOM' in self.idx:
                _som_idx = self.idx['SOM']
                _som_idx = _som_idx.cpu().numpy() if isinstance(_som_idx, torch.Tensor) else _som_idx
                _n_sfa_som = int(len(_som_idx) * self.som_sfa_ratio)
                if _n_sfa_som > 0:
                    _som_gain = float(self.hp.get('som_sfa_gain', 1.0) or 1.0)
                    sfa_som_neurons = np.random.choice(_som_idx, size=_n_sfa_som, replace=False)
                    sfa_mask[sfa_som_neurons] = _som_gain
                    print(f'  [SOM-SFA] som_sfa_ratio={self.som_sfa_ratio} gain={_som_gain} -> '
                          f'{_n_sfa_som}/{len(_som_idx)} SOM cells adapting')

            self.sfa_size = n_sfa_e + n_sfa_md + _n_sfa_pv + _n_sfa_vip + _n_sfa_som
            print(f"  ✓ Spike-frequency adaptation: EXCITATORY ONLY ({self.sfa_size}/{n_excitatory} = {int(100*self.sfa_ratio)}% of E+MD)")
            print(f"    E neurons with SFA: {n_sfa_e}/{len(e_idx)}, MD neurons with SFA: {n_sfa_md}/{self.n_md}")
            if _md_sfa_gain != 1.0:
                print(f"    [MD-SFA] md_sfa_gain={_md_sfa_gain} -> MD adaptation amplitude is {_md_sfa_gain}x that of E/PV (effective beta_sfa on MD = {self.beta_sfa * _md_sfa_gain:.4f})")
            if _md_sfa is not None:
                print(f"    [MD-SFA] md_sfa_ratio={_md_sfa_ratio} OVERRIDES sfa_ratio={self.sfa_ratio} for MD only ({n_sfa_md}/{self.n_md} MD cells adapting, beta_sfa={self.beta_sfa}, tau={self.tau_adaptation*1000:.0f}ms)")
        else:
            # Baseline mode: random subset of all neurons (original behavior)
            self.sfa_size = int(self.n_total * self.sfa_ratio)
            sfa_mask[:self.sfa_size] = 1.0
            np.random.shuffle(sfa_mask)
            print(f"  ✓ Spike-frequency adaptation: {int(self.sfa_ratio*100)}% neurons (random), tau={self.tau_adaptation*1000:.0f}ms, beta={self.beta_sfa}")

        self.sfa_mask = torch.tensor(sfa_mask, dtype=torch.float32, device=self.device)
        # [SFA-TAU 2026-09-11, loop lane, checklist M3] Per-population adaptation time constant. The legacy model uses one
        # hard-coded 400 ms (self.tau_adaptation, no flag). Literature-matched adaptation (AI 0.05-0.3 for adapting
        # cells) needs tau near 1 s (single-cell calibration, tmp/tcs_lag_20260908/sfa_single_cell_calibration.py).
        # hp keys sfa_tau_ms (all populations) and sfa_tau_{e,md,pv,som,vip}_ms (per population, overrides);
        # all unset -> the scalar decay above is kept -> byte-identical. The forward update
        # sfa = decay*sfa + (1-decay)*spikes broadcasts a [n_total] decay vector over [B, n_total].
        _sfa_tau_all = self.hp.get('sfa_tau_ms', None)
        _sfa_tau_pop = {k: self.hp.get('sfa_tau_%s_ms' % k, None) for k in ('e', 'md', 'pv', 'som', 'vip')}
        if _sfa_tau_all is not None or any(v is not None for v in _sfa_tau_pop.values()):
            _base_tau = float(_sfa_tau_all) / 1000.0 if _sfa_tau_all is not None else self.tau_adaptation
            _tau_vec = np.full(self.n_total, _base_tau, dtype=np.float64)
            _pop_idx = {'md': np.arange(self.n_pfc, self.n_pfc + self.n_md)}
            if self.idx is not None:
                for _k, _key in (('e', 'E'), ('pv', 'PV'), ('som', 'SOM'), ('vip', 'VIP')):
                    if _key in self.idx:
                        _ix = self.idx[_key]
                        _pop_idx[_k] = _ix.cpu().numpy() if isinstance(_ix, torch.Tensor) else np.asarray(_ix)
            for _k, _v in _sfa_tau_pop.items():
                if _v is not None and _k in _pop_idx:
                    _tau_vec[_pop_idx[_k]] = float(_v) / 1000.0
            self.decay_sfa = torch.tensor(np.exp(-self.dt / _tau_vec), dtype=torch.float32, device=self.device)
            print('  [SFA-TAU] per-population adaptation tau (ms): ' + ', '.join(
                '%s %.0f' % (k.upper(), 1000 * float(np.median(_tau_vec[ix]))) for k, ix in _pop_idx.items() if len(ix)))
        print(f"    tau={self.tau_adaptation*1000:.0f}ms, beta={self.beta_sfa}")

        # =====================================================================
        # HOMEOSTATIC CONTROLLER (Dec 20, 2025)
        # =====================================================================
        # Automatically adjusts E neuron excitability to chase target firing rate.
        # Converts the "knife-edge bifurcation" into a wide stable basin.
        self.use_homeostatic = hp.get('use_homeostatic', True)  # Enabled by default
        self.homeostatic_target = hp.get('homeostatic_target', 8.0)  # Target E rate in Hz
        if self.use_homeostatic and self.use_cell_types:
            self.homeostatic_controller = HomeostaticController(
                target_rate=self.homeostatic_target,
                eta=hp.get('homeostatic_eta', 0.005),
                mu_min=0.0,
                mu_max=hp.get('homeostatic_mu_max', 0.1),
                update_interval=hp.get('homeostatic_interval', 10),
                ema_alpha=0.1,
                device=self.device
            )
            # Current additive offset (will be updated by controller)
            self.mu_offset_E = 0.01
        else:
            self.homeostatic_controller = None
            self.mu_offset_E = 0.0

        # =====================================================================
        # E NEURON HETEROGENEITY (Dec 20, 2025)
        # =====================================================================
        # Jitter E neuron thresholds and time constants to break synchrony
        # and widen the stable operating regime. Homogeneous networks are
        # notoriously brittle with knife-edge transitions.
        self.use_heterogeneity = hp.get('use_heterogeneity', True)  # Enabled by default
        if self.use_heterogeneity and self.use_cell_types:
            # Threshold heterogeneity: ±5% jitter around v_th
            threshold_jitter = 0.05  # 5% relative jitter
            v_th_e = self.v_th * (1 + threshold_jitter * (2 * np.random.rand(self.n_e) - 1))
            _v_th_het = torch.zeros(self.n_total, device=self.device)
            _v_th_het[:] = self.v_th  # Default for all neurons
            _v_th_het[self.idx['E']] = torch.tensor(v_th_e, dtype=torch.float32, device=self.device)
            # PV gamma probe: lower PV threshold to increase PV responsiveness
            pv_v_th_scale = hp.get('pv_v_th_scale', 1.0)
            if pv_v_th_scale != 1.0:
                _v_th_het[self.idx['PV']] = self.v_th * pv_v_th_scale
                print(f"  ✓ PV threshold scaled: {pv_v_th_scale:.2f}x → v_th_PV={self.v_th * pv_v_th_scale:.4f} (E={self.v_th:.4f})")
            self.register_buffer('v_th_heterogeneous', _v_th_het)

            # Time constant heterogeneity: ±15% jitter for E membrane tau
            tau_jitter = 0.15  # 15% relative jitter
            tau_mem_e = self.tau_mem * (1 + tau_jitter * (2 * np.random.rand(self.n_e) - 1))
            alpha_mem_base = self.dt / self.tau_mem  # Compute inline (self.alpha_mem not yet defined)
            _alpha_het = torch.zeros(self.n_total, device=self.device)
            _alpha_het[:] = alpha_mem_base  # Default for all neurons
            _alpha_het[self.idx['E']] = torch.tensor(
                self.dt / tau_mem_e, dtype=torch.float32, device=self.device
            )
            # Cell-type-specific membrane time constants (PV gamma probe)
            # PV interneurons have tau_mem=3-5ms biologically (Goldberg 2008, Hu & Jonas 2014)
            # vs pyramidal 15-20ms. Without this, PV natural freq ~8Hz, cannot track gamma.
            pv_tau_mem = hp.get('pv_tau_mem', self.tau_mem)
            if pv_tau_mem != self.tau_mem:
                _alpha_het[self.idx['PV']] = self.dt / pv_tau_mem
                print(f"  ✓ PV tau_mem={pv_tau_mem*1000:.1f}ms (alpha={self.dt/pv_tau_mem:.3f}, "
                      f"natural_freq~{1/(2*np.pi*pv_tau_mem):.0f}Hz) vs E tau_mem={self.tau_mem*1000:.0f}ms")
            # [MD TAU 2026-09-15] MD membrane time constant. Every canonical checkpoint stores
            # alpha_mem_heterogeneous[n_pfc:] == dt/0.020, i.e. MD relay cells run at the CORTICAL
            # PYRAMIDAL time constant. MEASURED consequence (no-train loop test, this date): a 20 ms
            # MD membrane low-passes cortical gamma before MD can lock to it, giving a theta-dominated
            # spike-field spectrum. Sweeping the MD constant 20 -> 10 -> 5 -> 2 ms moved the
            # theta:beta:gamma locking ratio 43:13.8:1 -> 20:8.7:1 -> 11.6:6.8:1 -> 5.6:4.3:1 against a
            # mouse target of 1.04:1.08:1 (Parnaudeau 2013 Fig 5A). Per-cell md_loop_delay HETEROGENEITY
            # was tested first on the same harness and REFUTED: it low-passes the loop gain, moving the
            # ratio the WRONG way (5.6 -> 7.2 as the spread widens). DEFAULT None = 20 ms = unchanged.
            md_tau_mem = hp.get('md_tau_mem', None)
            if md_tau_mem is not None and self.n_md > 0:
                _alpha_het[self.n_pfc:] = self.dt / md_tau_mem
                print(f"  [MD-TAU] MD tau_mem={md_tau_mem*1000:.1f}ms (alpha={self.dt/md_tau_mem:.3f}, "
                      f"natural_freq~{1/(2*np.pi*md_tau_mem):.0f}Hz) vs default {self.tau_mem*1000:.0f}ms")
            self.register_buffer('alpha_mem_heterogeneous', _alpha_het)

            print(f"  ✓ E neuron heterogeneity: v_th ±{threshold_jitter*100:.0f}%, τ_mem ±{tau_jitter*100:.0f}%")
        else:
            self.register_buffer('v_th_heterogeneous', None)
            self.register_buffer('alpha_mem_heterogeneous', None)

        # =====================================================================
        # SHORT-TERM SYNAPTIC DEPRESSION (Dec 20, 2025)
        # =====================================================================
        # Fast local brake on E→E to prevent runaway in first few milliseconds.
        # SFA (400ms tau) is too slow to stop step-1 explosions.
        # STD acts within ~20-50ms and specifically damps recurrent positive feedback.
        self.use_std = hp.get('use_std', True)  # Enabled by default
        if self.use_std:
            # STD parameters (Tsodyks-Markram model simplified)
            self.tau_std = 0.050  # 50ms recovery time constant
            self.U_std = 0.3  # Fraction of resources used per spike (higher = stronger depression)
            self.decay_std = np.exp(-self.dt / self.tau_std)
            print(f"  ✓ Short-term depression (E→E): τ_rec={self.tau_std*1000:.0f}ms, U={self.U_std}")

        # =====================================================================
        # TARGET-SPECIFIC MD STP (Stage 4 of multiplexing study, May 20 2026)
        # =====================================================================
        # MD1 → PV (depressing, Lee et al. 2014: 5th-pulse IPSC ≈ 0.10× first at 5Hz)
        # MD2 → VIP (facilitating, Anastasiades et al. 2021: spike prob 0.33 → 0.81 over 5 pulses)
        # MD → E, MD → SOM: no STP (default off; opt-in via hp flag).
        # Tsodyks-Markram dynamics: x = available resources, u = utilization.
        # Default OFF to preserve existing behaviour (model-separation rule).
        self.use_md_stp = hp.get('use_md_stp', False)
        if self.use_md_stp:
            # Depressing parameters (MD1 → PV)
            self.U_md_pv = hp.get('stp_md_pv_U', 0.5)
            self.tau_d_md_pv = hp.get('stp_md_pv_tau_dep', 0.100)  # 100ms recovery
            self.decay_d_md_pv = float(np.exp(-self.dt / self.tau_d_md_pv))
            # Facilitating parameters (MD2 → VIP)
            self.U_md_vip = hp.get('stp_md_vip_U', 0.15)
            self.tau_f_md_vip = hp.get('stp_md_vip_tau_fac', 0.200)  # 200ms facilitation
            self.tau_d_md_vip = hp.get('stp_md_vip_tau_dep', 0.050)  # 50ms depression coupled with facilitation
            self.decay_f_md_vip = float(np.exp(-self.dt / self.tau_f_md_vip))
            self.decay_d_md_vip = float(np.exp(-self.dt / self.tau_d_md_vip))
            print(f"  ✓ MD STP: MD1→PV depressing (U={self.U_md_pv}, τ_d={self.tau_d_md_pv*1000:.0f}ms), "
                  f"MD2→VIP facilitating (U={self.U_md_vip}, τ_f={self.tau_f_md_vip*1000:.0f}ms, "
                  f"τ_d={self.tau_d_md_vip*1000:.0f}ms)")

        # =====================================================================
        # L×M MULTIPLICATIVE PHASE-GATED ROUTING (Zhang et al. 2025 extension)
        # =====================================================================
        # L-gating: Low-rank MD-controlled neuron-wise gain (diag(g) decomposition)
        #   W_eff(t) = diag(g(t)) · W · diag(g(t))
        #   where g(t) = softplus(tanh(r_MD @ W_MD_to_h) @ U_expand)
        # M-gating: Phase-binned diagonal activity trace (Hebbian, no_grad)
        #   M^(b)(t) tracks which neurons are active at each phase bin
        # Combined: i_rec = (spikes * g * m) @ W^T * g
        #
        # All features are OFF by default. Existing code paths unchanged.
        # Toggle via hp dict flags: use_l_gating, use_m_gating
        self.use_l_gating = hp.get('use_l_gating', False)
        self.use_m_gating = hp.get('use_m_gating', False)

        if self.use_l_gating:
            K = hp.get('l_rank', 4)  # Latent dimension (2-8)
            self.l_rank = K
            self.l_asymmetric = hp.get('l_asymmetric', False)
            self.l_additive = hp.get('l_additive', False)  # Additive control condition (ablation only)
            self.l_hybrid = hp.get('l_hybrid', False)  # Hybrid: multiplicative gain + separate additive offset
            self.l_divnorm = hp.get('l_divnorm', False)  # Non-separable divisive-norm hybrid (mixed partial != 0 by construction)
            self.l_divnorm_k = float(hp.get('l_divnorm_k', 1.0))  # divisive strength k in g_div=1/(1+k*pool)
            # [ZHANG-FAITHFUL 2026-08-19, default OFF -> byte-identical when unset]
            # Makes the three coupling arms match Zhang et al. (bioRxiv 2025.07.11.663676) EXACTLY,
            # from ONE projection W_MD_to_pfc, at IDENTICAL parameter count across all three arms:
            #   additive  Eq (5) p.4   : i_rec = W s + (g-1)
            #   mult      Eq (6) p.4   : i_rec = (W (.) g g^T) s
            #   hybrid    Eq (S15) p.66: i_rec = (W (.) g g^T) s + h   [raw h since 2026-09-17]
            # WHAT IT CHANGES vs the default paths, and why each one is a real conformance defect:
            #  (a) ADDITIVE. The default injects the offset at BOTH sites (pre at :3484 and post at
            #      :3656), giving i_rec = W(s + a) + a = W s + W a + a. Zhang Eq (5) adds h ONCE as a
            #      current, so the W a term has no counterpart. Faithful mode drops the PRE injection.
            #  (b) HYBRID. The default allocates a SECOND independent matrix W_MD_to_PFC_add (raw
            #      linear, no activation, post-only, its own init scale, its own Dale discipline),
            #      doubling the coupling parameter count 327,680 -> 655,360. Zhang Eq (S15) states the
            #      combined form is available "without adding additional model complexity" and reuses
            #      the SAME h in both terms. Faithful mode ties the additive arm to (g-1) and does not
            #      allocate W_MD_to_PFC_add at all.
            # WHAT IT DOES NOT CHANGE: g itself is still clamp(softplus(h_fb + l_gain_bias), min, max).
            # Zhang p.5 prescribes a monotonic LOGISTIC SIGMOID on the feedback term when the RNN-FNN
            # weights are not purely excitatory; softplus is a different monotonic choice and the clamp
            # is ours. Disclose that separately -- this flag does not claim to fix it.
            self.l_zhang_faithful = hp.get('l_zhang_faithful', False)

            # [INERT-FLAG GUARD 2026-07-20] Fail fast when a user-facing flag is a SILENT NO-OP under
            # the active coupling regime. MEASURED COST OF NOT HAVING THIS: the 2026-07-19 Torch
            # `hybwide` sweep swept `--md_drive_norm` as one of 5 factorial axes on a HYBRID base. All
            # three _md_drive_norm_div call sites (:3287, :3331, :3444) sit inside
            # `if getattr(self,'l_additive',False):` branches, and the hybrid additive arm (:3459)
            # applies no divisor, so the flag did nothing. PROOF: cells W_mpv10_mdn00_som10_pvt6_opv16
            # and W_mpv10_mdn035_som10_pvt6_opv16 differ ONLY in md_drive_norm (0.0 vs 0.35) and
            # produced BYTE-IDENTICAL epoch-1 rates (E 18.153 PV 29.375 SOM 10.614 VIP 13.554 MD 9.708).
            # The 2^5 factorial was really 2^4 run twice: 16 of 32 cells, 8 of 16 GPU jobs, wasted.
            # Nothing errored. Add a row here for every flag proven inert under some regime.
            _coupling = 'additive' if self.l_additive else ('hybrid' if self.l_hybrid else 'mult')
            for _flag, _live_in, _why in (
                ('md_drive_norm', ('additive',),
                 'the 1/K^p divisor is applied only inside the l_additive branches; the hybrid '
                 'additive arm (W_MD_to_PFC_add) and the pure-mult path never call it'),
            ):
                _v = hp.get(_flag, None)
                if _v and _coupling not in _live_in:
                    # WARN here, do not raise: this constructor also runs for --eval_only, and 16
                    # already-trained hybwide checkpoints carry md_drive_norm=0.35. Raising here would
                    # make those models unloadable, which is a worse bug than the one being guarded.
                    # The HARD refusal lives in train.py, gated on `not args.eval_only`, where a new
                    # run can still be stopped before it burns GPU.
                    print(f"  [INERT FLAG WARNING] --{_flag}={_v} is a SILENT NO-OP under coupling "
                          f"'{_coupling}' (live only for: {', '.join(_live_in)}). {_why}.")
                    self._inert_flags = getattr(self, '_inert_flags', []) + [(_flag, _v, _coupling)]
            # [DALE-MD-ADD 2026-07-15, default ON via train.py argparse since 2026-07-16; the hp fallback False applies only to pre-flag checkpoints. Corrected 2026-09-08 C21] Include the hybrid additive arm W_MD_to_PFC_add in
            # apply_dale_constraint (relu -> MD->PFC excitatory, as the model already enforces for the
            # weight_hh MD columns). Without it that arm is the only MD->PFC route free to go negative,
            # and it measurably learns a net-inhibitory DC on 99.7% of PFC (-33.9) that silences PFC-E.
            self.dale_md_add = hp.get('dale_md_add', False)
            # [l_raw_md control 2026-06-18, default OFF] When set, the MD->PFC coupling reads RAW
            # instantaneous MD spikes instead of the ~10ms-smoothed MD PSP, so BOTH the multiplicative
            # gain and the additive offset get unfiltered spike timing (single switch at _r_MD_delayed).
            self.l_raw_md = hp.get('l_raw_md', False)
            if self.l_raw_md:
                print("  [L-RAW-MD] coupling reads RAW instantaneous MD spikes (both arms), NOT the smoothed PSP")
            # [COINCIDENCE-GAIN 2026-07-05, default OFF] Make the MULTIPLICATIVE gain read a fast
            # supralinear COINCIDENCE trace of raw MD spikes instead of the rate-like PSP, so the gain
            # depends on MD spike TIMING (the Jacobian operator-divergence test requires this; the
            # rate-driven gain g=softplus(r_MD_psp @ W) structurally cannot). Additive arm keeps the rate
            # signal (clean drive-vs-configuration split). Biologically: real multiplicative gain is a
            # conductance/coincidence phenomenon (Chance-Abbott-Reyes 2003), not a mean-rate readout.
            self.l_coincidence_gain = hp.get('l_coincidence_gain', False)
            self.coinc_tau_ms = float(hp.get('coinc_tau_ms', 6.0))
            self.coinc_power = float(hp.get('coinc_power', 2.0))
            self._coinc_decay = math.exp(-2.0 / max(self.coinc_tau_ms, 1e-3))  # dt_sub = 2ms
            self._md_coinc_fast = None
            if self.l_coincidence_gain:
                print(f"  [COINCIDENCE-GAIN] mult gain reads fast supralinear MD coincidence "
                      f"(tau={self.coinc_tau_ms:.1f}ms decay={self._coinc_decay:.3f} power={self.coinc_power:.1f}); "
                      f"additive arm stays rate-driven")
            # [BAC 2026-07-05, default OFF] Two-compartment backpropagation-activated-Ca AND-gate on E cells.
            # The ADDITIVE arm (MD2/context, add_offset) drives an APICAL compartment; the mult-gained basal
            # recurrent current drives the SOMA. A Ca plateau (burst-driving current) fires ONLY when apical
            # V_a is over threshold AND a somatic spike back-propagated within the coincidence window -> the
            # two arms meet at a genuinely non-separable spiking AND-gate (Larkum BAC). This is the ONLY
            # reformulation that is both spiking-essential and hybrid-specific. Requires l_hybrid (both arms).
            # Reuses the existing add/mult arms + E/PV/SOM/VIP topology; adds an apical compartment, no rewrite.
            self.use_bac = hp.get('use_bac', False)
            if self.use_bac:
                self.bac_ca_th = float(hp.get('bac_ca_th', 0.5))            # apical Ca threshold (norm units)
                self.bac_tau_a = float(hp.get('bac_tau_a', 40.0))           # apical membrane tau (ms), slow
                self._bac_a_apical = math.exp(-2.0 / max(self.bac_tau_a, 1e-3))  # dt_sub=2ms
                self.bac_bap_decay = float(hp.get('bac_bap_decay', 0.6))    # backprop-spike trace decay (coincidence window)
                self.bac_bap_th = float(hp.get('bac_bap_th', 0.3))         # backprop-trace threshold for the AND
                self.bac_plateau_amp = float(hp.get('bac_plateau_amp', 1.2))  # plateau current amplitude (drives burst)
                self._bac_Va = None; self._bac_bap = None; self._bac_apical_input = None
                self._bac_plateau_frac = None  # diagnostic: running mean plateau fraction
                self._bac_Va_mean = None; self._bac_Va_p90 = None  # [VA DIAG] apical drive level (sets whether ca_th is reachable)
                # [F3/T3 2026-07-17] gate_a mean+STD and gate_b mean. plateau_frac alone CANNOT
                # tell a real coincidence gate from one stuck OPEN (see the diag block ~L2111).
                # std_t(gate_a) is the discriminator: <0.05 => constant apical => mixed partial
                # is ZERO => BAC's only unique contribution (arm non-separability) does not exist.
                self._bac_gate_a_mean = None; self._bac_gate_a_std = None; self._bac_gate_b_mean = None
                self._bac_diag = True          # accumulate plateau-fraction diagnostic (cheap; proves the AND-gate fires)
                print(f"  [BAC] 2-compartment AND-gate ON: additive->apical (tau={self.bac_tau_a:.0f}ms), mult-basal->soma, "
                      f"plateau if V_a>{self.bac_ca_th} AND recent somatic spike (bap_decay={self.bac_bap_decay}); amp={self.bac_plateau_amp}")
            # [TRN 2026-07-06, default OFF] Thalamic reticular nucleus rebound-burst loop.
            # A new inhibitory (GABAergic) population TRN is driven by PFC-E (corticothalamic) and
            # tonically inhibits MD relay cells. On RELEASE from that inhibition, an IFB
            # (integrate-and-fire-or-burst; Smith-Cox-Sherman-Rinzel 2000) T-type Ca current in MD
            # fires a rebound BURST. So bursts are CIRCUIT-TIMED by TRN pauses, not a hand-tuned knob.
            # Separate state (own weights + own per-trial LIF state), NOT part of n_total, so the
            # readout / firewall MD-slice are untouched; TRN spikes are a diagnostic only.
            # All constants are in the model's normalized voltage units (v_th=0.025, v_rest=0.0).
            self.use_trn = hp.get('use_trn', False)
            if self.use_trn:
                self.n_trn = int(hp.get('n_trn', max(1, self.n_md // 4)))
                _trn_pfc_gain = float(hp.get('trn_pfc_gain', 1.0))
                _trn_md_inhib = float(hp.get('trn_md_inhib', 1.0))
                # PFC-E -> TRN (excitatory, +relu in Dale). TRN -> MD (inhibitory, -relu in Dale).
                self.W_pfc_to_trn = nn.Parameter(torch.rand(self.n_trn, self.n_e, device=self.device) * (0.1 * _trn_pfc_gain))
                self.W_trn_to_md = nn.Parameter(-torch.rand(self.n_md, self.n_trn, device=self.device) * (0.1 * _trn_md_inhib))
                self.trn_input_gain = float(hp.get('trn_input_gain', 6.0))  # PFC-E -> TRN drive scale
                # trn_ou_boost is a RAW additive tonic current (NOT a multiplier). MD's OU baseline is ~0.33
                # and MD fires biologically at that; a TRN tonic of 1.5 saturates TRN to ~113 Hz TONIC and
                # clamps MD permanently (no release -> no rebound). Eval sweep (2026-07-07): ou~0.06 gives a
                # ~6-12 Hz pulsatile floor (cue>delay) with MD released in the delay. Seed 0.06.
                self.trn_ou_boost = float(hp.get('trn_ou_boost', 0.06))     # LOW tonic bias -> pulsatile floor (item 1)
                self.trn_gaba_tau = float(hp.get('trn_gaba_tau', 0.010))    # fast GABA_A (exclude slow GABA-B, it abolishes rebound)
                self.alpha_trn_gaba = self.dt / self.trn_gaba_tau
                # [CONDUCTANCE GABA_A 2026-07-07] TRN->MD is a CONDUCTANCE g*(E_gaba-v), NOT a raw current.
                # A current has no floor -> the trained loop drove MD to v=-0.2..-1.0 (far below the
                # I_h-escapable window). A conductance FLOORS MD at E_gaba by construction; the g-CAP keeps
                # the restoring force weak enough that I_h can lift MD off the floor. Isolated-validated:
                # g~1 + E_gaba=-0.025 + I_h -> 18 bursts/2s; g>~3 holds MD clamped (I_h cannot escape).
                self.trn_E_gaba = float(hp.get('trn_E_gaba', -0.025))       # GABA_A reversal (floor depth, below V_h)
                self.trn_gaba_gmax = float(hp.get('trn_gaba_gmax', 1.5))    # cap on the TRN->MD conductance
                # IFB T-type in MD relay cells. I_T injected as a DIRECT voltage increment (item 2).
                # Isolated clamp-release probe (2026-07-06): with a DEEP IPSP (MD pulled to ~-0.005..-0.008,
                # below rest) h de-inactivates to ~0.75; g_T=0.30 then yields a 2-spike rebound (ISI ~8ms);
                # no-hold control = 0 (circuit-timed). The old 0.02 seed (9%-of-v_th anchor assumed h=1) is
                # ~15x too weak. Seed 0.30, working range ~0.15-0.5; raise/tune to Gate-A. TRN->MD inhibition
                # depth is an INVERTED-U (Lu 2020): too shallow -> h stays low; too deep -> v cannot climb
                # back before h re-inactivates -> sweep trn_md_inhib, do not maximize.
                self.trn_g_T = float(hp.get('t_type_g', 0.30))
                self.trn_burst_amp = float(hp.get('burst_amp', 1.0))        # extra I_T scale (CLI knob)
                self.trn_E_Ca = float(hp.get('t_type_E_Ca', 0.12))          # Ca reversal (above v_th so I_T depolarizes)
                # V_h = de-inact threshold: BELOW MD's DRIVEN operating point (so h~=0 at rest, MD anti-bursty)
                # but ABOVE the TRN-IPSP floor (so inhibition arms h). Provisional; set from the P2 operating-v measurement.
                self.trn_V_h = float(hp.get('t_type_V_h', 0.008))
                _t_deinact_ms = float(hp.get('t_deinact_ms', 150.0))        # slow de-inactivation (V < V_h): tens-hundreds ms
                self.tau_h_plus = _t_deinact_ms / 1000.0
                self.tau_h_minus = float(hp.get('t_inact_ms', 15.0)) / 1000.0   # fast inactivation (V >= V_h)
                self.alpha_h_plus = self.dt / self.tau_h_plus
                self.alpha_h_minus = self.dt / self.tau_h_minus
                self.trn_h_surro_beta = float(hp.get('trn_h_surro_beta', 400.0))  # sharpness of the soft H(V-V_h) / below gates
                # [TRN BURST 2026-07-07] TRN spike-frequency adaptation -> phasic VOLLEYS with PAUSES.
                # Isolated validation: a tonic TRN clamps MD (no release, no burst); an ADAPTING TRN
                # fires a volley then PAUSES (adaptation w builds up -> silences TRN -> decays -> refires),
                # and the pause RELEASES MD -> rebound. This is the redesign that gives h->0.65-1.0 and
                # nonzero bursts where the tonic route was structurally zero. b=0 recovers the tonic TRN.
                self.trn_adapt_b = float(hp.get('trn_adapt_b', 0.5))         # adaptation increment per TRN spike
                _trn_adapt_tau = float(hp.get('trn_adapt_tau_ms', 150.0)) / 1000.0
                self.alpha_trn_w = self.dt / _trn_adapt_tau                  # adaptation decay per substep
                # [I_h 2026-07-07, deep-research Q2] MD sag current: hyperpolarization-activated (z rises
                # when V < V_half), DEPOLARIZING reversal (E_h above rest). Slowly lifts a TRN-clamped MD
                # back toward threshold -> dissolves the permanent-clamp fixed point that killed the
                # single-compartment rebound -> T+I_h burst-pause oscillation. Isolated-validated: g_h=0
                # stays dead-clamped; g_h>0 escapes AND (with the burst-reset) fires real bursts.
                # Destexhe & Sejnowski 2003 (T+I_h relaxation oscillator). g_h=0 disables I_h.
                self.md_ih_g = float(hp.get('md_ih_g', 0.05))                # I_h conductance (0 = off)
                self.md_ih_Eh = float(hp.get('md_ih_Eh', 0.030))            # depolarizing reversal (above rest 0)
                self.md_ih_Vhalf = float(hp.get('md_ih_Vhalf', -0.005))     # half-activation (below rest)
                self.md_ih_k = float(hp.get('md_ih_k', 0.008))             # activation slope
                _md_ih_tau = float(hp.get('md_ih_tau_ms', 500.0)) / 1000.0  # slow activation tau
                self.alpha_ih_z = self.dt / _md_ih_tau
                self._z_h = None
                # [BURST-RESET] when a spike fires while the T-current is armed, reset MD into the T-window
                # (V_h + eps) instead of v_rest, so I_T re-engages -> fast burst doublets.
                self.md_burst_reset_eps = float(hp.get('md_burst_reset_eps', 0.003))
                # per-trial TRN LIF state (lazy-built on first substep, like BAC _bac_Va)
                self._trn_v = None; self._trn_isyn = None; self._trn_rho = None; self._trn_w = None
                self._trn_diag = True; self._trn_capture = bool(hp.get('trn_capture', False))
                # on-device diagnostic sums (built lazily per forward; single .item() post-loop)
                self._trn_spk_sum = None; self._md_burst_sum = None; self._md1_burst_sum = None
                self._md_spk_sum = None; self._h_gate_sum = None; self._h_gate_n = 0
                self._md_recent_spk = None   # [2026-07-22] burst-window recency counter, per trial
                self._md_burst_win_substeps = int(hp.get('md_burst_win_substeps', 5))
                # ⚠️ DEPRECATED 2026-07-22, SAME DAY, BY THE LITERATURE. DO NOT USE. Kept only so the
                # negative result is reproducible; defaults are equal (3.0/3.0) => path disabled.
                # MODE-DEPENDENT refractory was the WRONG MECHANISM, on four grounds:
                #  1. Parri & Crunelli 1998 J Neurosci 18(3):854-867 measured max BURST frequency
                #     ~450 Hz and max TONIC frequency <=200 Hz IN THE SAME NEURONS, with the same Na
                #     channels. A 2.25x ceiling change cannot come from refractoriness, which is a
                #     fixed channel property. It comes from the DRIVE (the Ca plateau).
                #  2. Domich, Oakson & Steriade 1986 J Physiol 379:429-449: real bursts show a
                #     progressive INCREASE in successive ISIs (decelerando), tracking the decaying
                #     I_T envelope. A refractoriness-limited train sits FLAT at the floor. This
                #     implementation produces the flat-at-floor signature, i.e. the wrong one.
                #  3. It corrupts the paper's actuator and safety legs: a refractory that shortens
                #     when armed raises the spike ceiling for EVERY input, including a DBS pulse, so
                #     the model's answer to "can this protocol drive pathological synchrony" would
                #     change with T-current arming state for a purely modelling reason.
                #  4. MEASURED: armed = sigmoid(20*(h_gate-0.4)) with h_gate mean 0.658 and 96.5% of
                #     substeps > 0.3 puts armed ~= 1 essentially always, so this is a GLOBAL
                #     shortening wearing a mode-dependent label. It left 10.4% of TONIC ISIs below
                #     the 6 ms floor vs 12.8% for the honest global version. It bought ~nothing.
                # CORRECT APPROACH: one short refractory everywhere (ARP 2-2.5 ms = 1 substep;
                # Sincich 2007 J Neurosci 27:2683) and fix the OPERATING POINT so the T-current gates
                # properly. See the E_gaba < V_h < v_tonic ordering requirement in possible_issues
                # 2026-07-22d, which is currently INVERTED in this model.
                self._md_refrac_tonic = float(hp.get('md_refrac_tonic', 3.0))
                self._md_refrac_burst = float(hp.get('md_refrac_burst', 3.0))
                self._md_plateau_substeps = int(hp.get('md_plateau_substeps', 0))
                self._md_burst_latch = None
                if self._md_refrac_tonic != self._md_refrac_burst:
                    print(f"  [REFRAC-MODE] MD refractory is MODE-DEPENDENT: tonic={self._md_refrac_tonic} "
                          f"({self._md_refrac_tonic*2:.0f}ms) -> burst={self._md_refrac_burst} "
                          f"({self._md_refrac_burst*2:.0f}ms), interpolated by armed=sigmoid(20*(h_gate-0.4))")
                print(f"  [TRN] loop config ON: n_trn={self.n_trn}, PFC->TRN gain={_trn_pfc_gain} (input_gain={self.trn_input_gain}), "
                      f"TRN->MD inhib={_trn_md_inhib} (GABA_A {self.trn_gaba_tau*1000:.0f}ms), tonic_floor={self.trn_ou_boost}, "
                      f"adapt_b={self.trn_adapt_b} tau_w={_trn_adapt_tau*1000:.0f}ms; "
                      f"IFB g_T={self.trn_g_T}*amp{self.trn_burst_amp} E_Ca={self.trn_E_Ca} V_h={self.trn_V_h} "
                      f"tau_h+={self.tau_h_plus*1000:.0f}ms tau_h-={self.tau_h_minus*1000:.0f}ms")
            self.l_hadamard = hp.get('l_hadamard', False)  # Hadamard topology mask (replaces diagonal)
            # Zhang bioRxiv 2025.07.11.663676 Eq (6) p.4: direct outer-product mask. NOT the Nat Commun
            # paper, which has no multiplicative coupling (see the citation note at the gain path below).
            self.l_zhang = hp.get('l_zhang', False)
            # Bias so softplus(0 + bias) ≈ 1.0 at init (log(e^1 - 1) ≈ 0.541)
            # Without this, softplus(0) = 0.693, giving 0.693² ≈ 0.48x effective weight scaling
            self.l_gain_bias = hp.get('l_gain_bias', 0.541)
            # Maximum gain value — prevents unbounded g-growth that kills interneurons
            # Without this, diagonal asymmetric g reaches 20.6x by epoch 15, driving PV/VIP to 0 Hz
            self.l_gain_max = hp.get('l_gain_max', 2.0)
            # Fix 25: Minimum gain prevents LM multiplicative collapse.
            # Without this, L-gain→0 * M-gain→0.6 = 0.12x → disfavored context starved of gradient.
            # Default 0.2 allows 5:1 max gain ratio between contexts (max/min = 5.0/0.2 = 25x)
            self.l_gain_min = hp.get('l_gain_min', 0.2)
            # [ARM MASK / ARM SIGN 2026-09-03] both default OFF -> byte-identical legacy.
            self.mask_md_arms = bool(hp.get('mask_md_arms', False))
            self.md_arm_e_nonneg = bool(hp.get('md_arm_e_nonneg', False))
            # md_arm_e_abs [2026-09-23, default OFF]: E columns of the GAIN arm -> |W| at point of use. Zhang Supp Note 6
            # non-negativity (h >= 0 -> g >= 0.5, rising with MD) with a LIVE gradient. The relu of md_arm_e_nonneg gives a
            # negative weight zero gradient, so those columns stay negative and the effective arm is all-zero: h_fb[E] = 0,
            # g_E = 0.5, MD-independent (CURRENT_STATUS D.2026-09-23k). Consumed in _masked_arm, before the relu.
            self.md_arm_e_abs = bool(hp.get('md_arm_e_abs', False))
            if self.md_arm_e_abs:
                print('  [MD-ARM-E-ABS LIVE] gain-arm E columns -> |W| at point of use (h_fb[E] >= 0, g_E >= 0.5, gradient live)')
            # [MD2->PV ARM RESTORE 2026-09-04] single-pathway perturbation, default OFF.
            # Assigned HERE because the md_arm_mask builder below reads it during __init__.
            self.md_arm_restore_md2_pv = bool(hp.get('md_arm_restore_md2_pv', False))
            self.md_arm_restore_md1_vip = bool(hp.get('md_arm_restore_md1_vip', False))
            # [DEAD-FLAG FIX 2026-09-04] THESE THREE WERE READ VIA getattr(self, ...) IN THE FORWARD
            # AND IN utils.project_spectral_radius_hard_cap, BUT WERE NEVER ASSIGNED ANYWHERE, so every
            # getattr fell through to its False default and ALL THREE FLAGS WERE INERT. The CLI flag
            # parsed, hp recorded True, the init-time hh_mask buffer was even built -- and the forward
            # never applied it. Exactly the dead-code class CLAUDE.md documents: the flag fired, the
            # constraint did not. Caught 2026-09-04 by auditing read-sites against assignment-sites.
            # NOTE the other Zhang flags (no_autapse, zhang_pv_targets, md_binary_mask, no_i_to_md,
            # no_som_som) were NEVER affected: they read self.hp.get(...) directly at their use site.
            self.functional_hh_mask = bool(hp.get('functional_hh_mask', False))
            self.ungated_pfc_to_md  = bool(hp.get('ungated_pfc_to_md', False))
            self.zhang_sigmoid_gate = bool(hp.get('zhang_sigmoid_gate', False))
            # 2026-09-28 --e_gain_link (Zhang mult p62/p37): 'relu' -> g_E = clamp(h_E, 0, l_gain_max) on the E columns, where the
            # arm is purely excitatory (md_arm_e_abs); PV/SOM/VIP keep the sigmoid. None/'sigmoid' = byte-identical.
            self.e_gain_link = str(hp.get('e_gain_link', None) or 'sigmoid')
            if self.e_gain_link not in ('sigmoid', 'relu'):
                raise ValueError('--e_gain_link must be sigmoid or relu, got %r' % self.e_gain_link)
            if self.e_gain_link == 'relu' and not (self.zhang_sigmoid_gate and getattr(self, 'md_arm_e_abs', False)
                                                   and self.use_cell_types):
                raise ValueError('--e_gain_link relu needs --zhang_sigmoid_gate, --md_arm_e_abs and a cell-type model '
                                 '(Zhang p62: the ReLU link applies only where the arm is purely excitatory)')
            if self.e_gain_link == 'relu':
                print('  [E-GAIN-LINK LIVE] E columns: g_E = clamp(h_E, 0, l_gain_max) (Zhang mult p37/p62); PV/SOM/VIP: sigmoid')
                if not self.ungated_pfc_to_md:
                    print('  [E-GAIN-LINK WARNING] relu without --ungated_pfc_to_md: g_pre = g_E also gates E->MD, so MD '
                          'silence -> g_E = 0 -> no E drive into MD (absorbing). Zhang Eq 3 reads the raw rate. '
                          'Acceptable for an eval-only probe, not for training.')
            # [ADD-FORM SWITCH 2026-09-17] Cache the additive form ON THE MODEL and print it from
            # here, the consumer. train.py's banner is emitted before hp is fully populated, so it
            # is a promise, not evidence. This line is the ground truth for what actually ran.
            self.faithful_add_form = str(hp.get('faithful_add_form', 'rawh') or 'rawh')
            self.faithful_add_scale = float(hp.get('faithful_add_scale', 1.0) or 1.0)
            if getattr(self, 'l_zhang_faithful', False):
                print('[MODEL] faithful_add_form = %s  scale = %.4g  (Eq 5 and Eq S15 additive current)'
                      % (self.faithful_add_form, self.faithful_add_scale))
            self.pfc_md_norm        = hp.get('pfc_md_norm', None)
            self.add_arm_scale      = float(hp.get('add_arm_scale', 1.0))
            if self.functional_hh_mask or self.ungated_pfc_to_md or self.zhang_sigmoid_gate:
                print('  [ZHANG FLAGS LIVE] functional_hh_mask=%s ungated_pfc_to_md=%s zhang_sigmoid_gate=%s'
                      % (self.functional_hh_mask, self.ungated_pfc_to_md, self.zhang_sigmoid_gate))

            if self.l_zhang:
                # Zhang et al. faithful mode: direct MD→PFC projection, no low-rank bottleneck.
                # h_fb = r_MD @ W_MD_to_pfc  [B, n_total] — full-rank (up to n_md dimensions)
                # g = softplus(h_fb + bias)   [B, n_total] — non-negative, centered at 1.0
                # i_rec = (spikes * g) @ W^T * g   (symmetric pre/post)
                #
                # Mathematically equivalent to (W ⊙ L) @ r where L = g*g^T (rank-1 outer product).
                # Key difference from default diagonal: no K-dim bottleneck between MD and gains.
                # Zhang shows even random frozen projections work — the multiplicative structure
                # itself creates Hebbian gradient amplification (Eq. 8 in the paper).
                self.W_MD_to_pfc = nn.Parameter(
                    torch.randn(self.n_md, self.n_total, device=self.device) * 0.1)
                n_params = self.n_md * self.n_total
                # Hybrid mode: separate additive projection from MD to PFC (independent from multiplicative W_MD_to_pfc)
                if self.l_hybrid and self.l_zhang_faithful:
                    # Eq (S15): the additive term is the SAME h, so NO second matrix is allocated.
                    # Downstream the hybrid block is skipped by its own `hasattr(self,'W_MD_to_PFC_add')`
                    # guard, and the tied offset (raw h, Eq S15) is applied in the post-gain block instead.
                    print(f"  ✓ L-gating enabled (ZHANG-FAITHFUL HYBRID, Eq S15): mult+add from ONE "
                          f"projection, params={n_params} (no second matrix), bias={self.l_gain_bias:.3f}")
                elif self.l_hybrid:
                    self.W_MD_to_PFC_add = nn.Parameter(
                        torch.randn(self.n_md, self.n_total, device=self.device) * 0.01)
                    n_add_params = self.n_md * self.n_total
                    n_params += n_add_params
                    print(f"  ✓ L-gating enabled (ZHANG HYBRID): mult+add projections, params={n_params} ({n_add_params} additive), bias={self.l_gain_bias:.3f}")
                else:
                    _zf = " FAITHFUL Eq(5)" if (self.l_zhang_faithful and self.l_additive) else (
                          " FAITHFUL Eq(6)" if self.l_zhang_faithful else "")
                    print(f"  ✓ L-gating enabled (ZHANG{_zf}): direct MD→PFC, params={n_params}, bias={self.l_gain_bias:.3f}")
            else:
                # All non-Zhang modes use low-rank MD→h projection
                # MD PSP → low-dim control signal h(t)
                self.W_MD_to_h = nn.Parameter(torch.randn(self.n_md, K, device=self.device) * 0.1)

            if not self.l_zhang:
                # Non-Zhang modes need expansion matrices from K-dim h_control to n_total gains
                if self.l_hadamard:
                    # Hadamard topology masking: per-synapse modulation via low-rank outer products
                    # R factor pairs create "virtual circuits" — phase-specific connectivity patterns
                    # i_rec = base_rec + Σ_r [(spikes * H_right_r) @ W^T * H_left_r]
                    # At init, V_left/V_right ≈ 0 → tanh(h@V) ≈ 0 → no perturbation → identical to baseline
                    R = hp.get('l_hadamard_rank', 4)
                    self.l_hadamard_rank = R
                    v_scale = hp.get('l_hadamard_init_scale', 0.01)
                    self.V_left = nn.Parameter(torch.randn(R, K, self.n_total, device=self.device) * v_scale)
                    self.V_right = nn.Parameter(torch.randn(R, K, self.n_total, device=self.device) * v_scale)
                    n_params = self.n_md * K + 2 * R * K * self.n_total
                    print(f"  ✓ L-gating enabled (HADAMARD): l_rank={K}, hadamard_rank={R}, V_init={v_scale}, params={n_params}")
                elif self.l_asymmetric:
                    # Separate pre-synaptic and post-synaptic gain expansions
                    self.U_pre = nn.Parameter(torch.randn(K, self.n_total, device=self.device) * 0.1)
                    self.U_post = nn.Parameter(torch.randn(K, self.n_total, device=self.device) * 0.1)
                    n_params = self.n_md * K + 2 * K * self.n_total
                    mode_str = "ASYMMETRIC+ADDITIVE" if self.l_additive else "ASYMMETRIC"
                    print(f"  ✓ L-gating enabled ({mode_str}): rank={K}, params={n_params}, bias={self.l_gain_bias:.3f}")
                else:
                    # Symmetric: same gain pre and post (original behavior)
                    self.U_expand = nn.Parameter(torch.randn(K, self.n_total, device=self.device) * 0.1)
                    n_params = self.n_md * K + K * self.n_total
                    mode_str = "ADDITIVE" if self.l_additive else "multiplicative"
                    print(f"  ✓ L-gating enabled ({mode_str}): rank={K}, params={n_params}, bias={self.l_gain_bias:.3f}")
            # PFC summary input to control signal (off by default)
            self.l_pfc_summary = hp.get('l_pfc_summary', False)
            if self.l_pfc_summary:
                pfc_dim = hp.get('l_pfc_summary_dim', 4)
                self.l_pfc_summary_dim = pfc_dim
                # Compress E neuron PSPs to low-dim summary
                self.W_PFC_compress = nn.Parameter(torch.randn(self.n_e, pfc_dim, device=self.device) * 0.1)
                # Summary → control signal (additive to MD path)
                self.W_PFC_to_h = nn.Parameter(torch.randn(pfc_dim, K, device=self.device) * 0.1)
                pfc_params = self.n_e * pfc_dim + pfc_dim * K
                print(f"  ✓ PFC summary → h(t): dim={pfc_dim}, params={pfc_params}")

        if self.use_m_gating:
            n_bins = hp.get('m_phase_bins', 4)
            self.m_phase_bins = n_bins
            self.m_decay = hp.get('m_decay', 0.95)
            self.m_lr = hp.get('m_lr', 0.05)
            self.m_gain_alpha = hp.get('m_gain_alpha', 0.3)  # bounded gain amplitude
            self.m_gating_mode = hp.get('m_gating_mode', 'learned')  # 'learned' or 'hebbian'
            # Excitability modulation: shift v BEFORE spike check instead of scaling spikes AFTER
            # This biases spike TIMING toward preferred phase bins (virtual circuits)
            # vs output gating which only scales spike amplitude (washes out over trials)
            self.m_excitability = hp.get('m_excitability', False)
            self.m_excit_scale = hp.get('m_excit_scale', 0.005)  # v_th=0.025, gradient window ±0.01

            if self.m_gating_mode == 'learned':
                # Learnable phase-indexed gain banks: gradient flows through gain values
                # Small random init breaks bin symmetry (each bin starts with different pattern)
                self.M_gain_bank = nn.Parameter(
                    0.05 * torch.randn(n_bins, self.n_total, device=self.device))
                # Post-synaptic M: separate gain bank (CTC excitability windows)
                # CTC is about receiver excitability, not sender output scaling
                self.M_gain_bank_post = nn.Parameter(
                    0.05 * torch.randn(n_bins, self.n_total, device=self.device))
                n_m_params = 2 * n_bins * self.n_total
                mode_str = "EXCITABILITY" if self.m_excitability else "OUTPUT"
                print(f"  ✓ M-gating enabled (LEARNED/{mode_str}): {n_bins} bins, {n_m_params} params (pre+post), "
                      f"alpha={self.m_gain_alpha}, omega={hp.get('phase_omega', 40.0)}Hz"
                      + (f", excit_scale={self.m_excit_scale}" if self.m_excitability else ""))
            else:
                # Hebbian mode: no gradient, separate pre and post traces
                self.register_buffer('M_trace', torch.zeros(n_bins, self.n_total, device=self.device))
                self.register_buffer('M_trace_post', torch.zeros(n_bins, self.n_total, device=self.device))
                print(f"  ✓ M-gating enabled (HEBBIAN): {n_bins} bins (pre+post traces), decay={self.m_decay}, "
                      f"alpha={self.m_gain_alpha}, omega={hp.get('phase_omega', 40.0)}Hz")

            # Phase oscillator parameters (shared by both modes)
            # Default 40Hz = gamma band, aligned with CTC (Fries 2015)
            self.phase_omega = hp.get('phase_omega', 40.0) * 2 * np.pi  # Natural freq (rad/s)
            self.phase_coupling = hp.get('phase_coupling', 5.0)

            # PLV (Phase Locking Value) accumulator for entrainment diagnostic
            self._plv_cos_sum = 0.0
            self._plv_sin_sum = 0.0
            self._plv_count = 0
            self._plv_trial_step = 0  # substep counter within current trial

        # Positive control: sinusoidal drive to PV (forces rhythm for M-gating pipeline testing)
        self.pv_osc_drive = hp.get('pv_osc_drive', False)
        if self.pv_osc_drive:
            self.pv_osc_freq = hp.get('pv_osc_freq', 40.0)  # Hz (gamma)
            self.pv_osc_amp = hp.get('pv_osc_amp', 3.0)     # current amplitude
            print(f"  ✓ PV oscillatory drive: {self.pv_osc_freq}Hz, amp={self.pv_osc_amp}")
            # Entrainment safeguard: warn if oscillator can't lock to PV drive
            phase_freq = hp.get('phase_omega', 40.0)
            if abs(self.pv_osc_freq - phase_freq) > 5.0:
                print(f"  ⚠ WARNING: phase_omega={phase_freq}Hz vs pv_osc_freq={self.pv_osc_freq}Hz"
                      f" — detuning={abs(self.pv_osc_freq - phase_freq):.0f}Hz may prevent entrainment")

        # --- Phase-gated eligibility traces (three-factor learning) ---
        self.use_eligibility = hp.get('use_eligibility', False)
        if self.use_eligibility:
            # Fast-weight overlay: eligibility updates go here, NOT to weight_hh
            # Effective recurrent weights = weight_hh + weight_hh_fast
            # BPTT updates weight_hh via optimizer; eligibility updates weight_hh_fast directly
            self.register_buffer('weight_hh_fast', torch.zeros(self.n_total, self.n_total, device=self.device))

            # Eligibility trace parameters
            self.tau_eligibility = hp.get('tau_eligibility', 0.100)  # seconds (100ms default)
            self.tau_pre_trace = hp.get('tau_pre_trace', 0.020)      # seconds (20ms pre-synaptic trace)
            self.lr_eligibility = hp.get('lr_eligibility', 1e-4)
            self.fast_weight_decay = hp.get('fast_weight_decay', 0.99)  # per-trial decay
            self.elig_warmup_epochs = hp.get('elig_warmup', 5)  # epochs before eligibility activates

            # Decay constants per substep
            self._alpha_elig = self.dt / self.tau_eligibility
            self._alpha_pre = self.dt / self.tau_pre_trace

            n_params_fast = self.n_total * self.n_total
            print(f"  ✓ Eligibility traces enabled: τ_elig={self.tau_eligibility*1000:.0f}ms, "
                  f"τ_pre={self.tau_pre_trace*1000:.0f}ms, lr={self.lr_eligibility:.1e}, "
                  f"fast_weight_decay={self.fast_weight_decay}, warmup={self.elig_warmup_epochs} epochs")
            print(f"    Fast-weight overlay: {n_params_fast} params (separate from BPTT)")

        # Readout type (srnn-2afc uses LI, not PSP)
        self.use_li_readout = use_li_readout

        if self.use_cell_types:
            tau_mode = "DIFFERENTIATED" if self.use_celltype_taus else "UNIFORM 40ms"
            print(f"[Norse LIF RNN] Initialized (PATCH A - Cell Types ENABLED, taus={tau_mode}):")
            print(f"  • Total neurons: {self.n_total} ({self.n_e} E + {self.n_pv} PV + {self.n_som} SOM + {self.n_vip} VIP)")
            print(f"  • MD channels: {self.n_md} total ({self.n_md1} MD1→PV, {self.n_md2} MD2→VIP)")
            print(f"  • Threshold: {self.v_th}")
            print(f"  • Time step: {self.dt*1000:.1f}ms × {self.substeps_per_frame} substeps/frame")
            print(f"  • τ_mem: {self.tau_mem*1000:.1f}ms")
            print(f"  • τ_syn: E={self.tau_syn_ex*1000:.1f}ms, PV={self.tau_syn_pv*1000:.1f}ms, SOM={self.tau_syn_som*1000:.1f}ms, VIP={self.tau_syn_vip*1000:.1f}ms")
        else:
            print(f"[Norse LIF RNN] Initialized (BASELINE MODE - Original model):")
            print(f"  • Total neurons: {self.n_total} ({self.n_e} E + {self.n_i} I)")
            print(f"  • MD neurons: {self.n_md}")
            print(f"  • Threshold: {self.v_th}")
            print(f"  • Time step: {self.dt*1000:.1f}ms × {self.substeps_per_frame} substeps/frame")
            print(f"  • τ_mem: {self.tau_mem*1000:.1f}ms, τ_syn_ex: {self.tau_syn_ex*1000:.1f}ms, τ_syn_ih: {self.tau_syn_ih*1000:.1f}ms")
        # Note: Readout type will be printed after initialization below

        # LIF dynamics constants
        self.alpha_mem = self.dt / self.tau_mem  # Membrane decay per step
        self.alpha_syn_ex = self.dt / self.tau_syn_ex  # Excitatory synaptic decay per step
        self.alpha_syn_ih = self.dt / self.tau_syn_ih  # Inhibitory synaptic decay (baseline)

        if self.use_cell_types:
            # PATCH A: Cell-type-specific synaptic decay constants
            self.alpha_syn_pv = self.dt / self.tau_syn_pv    # PV synaptic decay (fast)
            self.alpha_syn_som = self.dt / self.tau_syn_som  # SOM synaptic decay (slow)
            self.alpha_syn_vip = self.dt / self.tau_syn_vip  # VIP synaptic decay (intermediate)
            self.alpha_syn_ih = self.alpha_syn_som  # Override with SOM (slowest)

            # ===== ROUTE 1: pathway-specific fast E->PV excitation (PING gamma), DEFAULT-OFF =====
            # CRUX: synaptic tau in this model is indexed by POSTSYNAPTIC type (each population's
            # i_syn column-block is filtered by its own alpha). The pooled current into PV
            # (i_total_pv) mixes E->PV, MD->PV, baseline->PV, etc. A global excitatory-tau knob
            # would speed E->E and silence E. Instead we ISOLATE the E-presynaptic -> PV-postsynaptic
            # current as a separate fast-decaying stream, leaving E->E (and everything else) slow.
            # e_to_pv_fast_tau == 0.0  -> OFF -> forward pass byte-identical to baseline.
            self.e_to_pv_fast_tau = float(self.hp.get('e_to_pv_fast_tau', 0.0))
            self.alpha_syn_e_to_pv_fast = (self.dt / self.e_to_pv_fast_tau) if self.e_to_pv_fast_tau > 0 else None
            # PV->E GABA_A: symmetric problem (PV-presynaptic current arrives at E and would decay
            # with E's slow tau). When >0, isolate PV->E as a fast inhibitory stream onto E.
            self.pv_gaba_tau = float(self.hp.get('pv_gaba_tau', 0.0))
            # route1_fix [2026-09-23, default OFF]: (1) de-duplicate the slow E pool against the GATED PV->E term that
            # i_total_e actually carries; (2) never write slow + fast back as the slow state -- the sum is delivered to the
            # membrane and the E field proxy only. CURRENT_STATUS D.2026-09-23m / 23o. Byte-identical when off.
            self.route1_fix = bool(self.hp.get('route1_fix', False))
            if self.route1_fix and self.pv_gaba_tau > 0:
                print('  [ROUTE1-FIX LIVE] gated de-dup + slow-only stored state on the PV->E fast stream')
            self.alpha_syn_pv_to_e_fast = (self.dt / self.pv_gaba_tau) if self.pv_gaba_tau > 0 else None
            # Precompute contiguous-block bounds for the E and PV populations (layout from
            # make_type_indices: [E | PV | SOM | VIP]). Used to slice the weight matrix per pathway.
            if (self.alpha_syn_e_to_pv_fast is not None) or (self.alpha_syn_pv_to_e_fast is not None):
                _e_t = self.idx['E']; _pv_t = self.idx['PV']
                self._r1_e_lo = int(_e_t[0].item()); self._r1_e_hi = int(_e_t[-1].item()) + 1
                self._r1_pv_lo = int(_pv_t[0].item()); self._r1_pv_hi = int(_pv_t[-1].item()) + 1
                if self.alpha_syn_e_to_pv_fast is not None:
                    print(f"  [ROUTE1] E->PV fast AMPA stream ON: tau={self.e_to_pv_fast_tau*1000:.1f}ms "
                          f"(alpha={self.alpha_syn_e_to_pv_fast:.3f}); E->E stays slow at "
                          f"{self.tau_syn_ex*1000:.1f}ms.")
                if self.alpha_syn_pv_to_e_fast is not None:
                    print(f"  [ROUTE1] PV->E fast GABA_A stream ON: tau={self.pv_gaba_tau*1000:.1f}ms "
                          f"(alpha={self.alpha_syn_pv_to_e_fast:.3f}).")
            # ===== END ROUTE 1 init =====

            # ===== STAGE-0 PING: load-bearing conduction delay on the ROUTE1 PV->E fast limb =====
            # The ROUTE1 PV->E current above is read from the CURRENT substep (decay-only, NO lag),
            # so the E<->PV coupling is instantaneous -> the optimizer flattens it into a static
            # feedforward-inhibition clamp (the prior ROUTE1 collapse-by-E5). A conduction delay
            # (read the PV->E current from `delay` substeps ago via a per-trial ring buffer, mirroring
            # md_loop_delay) turns the reciprocal limb into a loop that can RING: decay(pv_gaba_tau)
            # sets amplitude, this DELAY sets the loop period (~1/(2*delay*dt)). 0 = OFF = pass-through.
            self.e_pv_loop_delay = int(self.hp.get('e_pv_loop_delay', 0))
            self._epv_ring = None        # ring buffer [delay, B, n_e], lazily built per forward_rnn
            self._epv_ring_pos = 0       # write/read cursor
            self._epv_ring_warm = 0      # substeps seen this trial (for warm-fill)
            self._epv_delay_printed = False  # one-line "[PING] active" diagnostic on first use
            # ===== END STAGE-0 PING delay init =====

        # Input weights (Xavier initialization for stability)
        self.weight_ih = nn.Parameter(torch.empty(self.n_total, self.n_input, device=self.device))
        # CRITICAL FIX #13: Match SRNN-2AFC input weight initialization (gain=1.0, not 0.1)
        # Previous gain=0.1 created 10× weaker input weights at initialization
        # Combined with input_gain=1.0 (Fix #3), this made sensory signals 10× too weak
        # This is CRITICAL for training from scratch (pretrained weights bypassed this issue)
        nn.init.xavier_uniform_(self.weight_ih, gain=1.0)  # Match SRNN-2AFC (was 0.1)
        # md_no_sensory: zero the input->MD rows (MD = higher-order, no direct sensory). MD stays
        # driven by the PFC->MD recurrent block of weight_hh (non-zero, trainable). Default OFF.
        if getattr(self, 'md_no_sensory', False) and self.n_md > 0:
            with torch.no_grad():
                self.weight_ih.data[self.n_rnn:, :] = 0.0
            # PERSISTENCE FIX (2026-07-03): the init-time zero above is NOT maintained through
            # training. weight_ih has no Dale/mask re-enforcement (apply_dale_constraint only
            # touches weight_hh), so from-scratch training lets the optimizer regrow these rows,
            # silently restoring the direct sensory->MD path this flag is meant to cut and
            # invalidating any "sensory->PFC-only got a fair shot" claim. A gradient hook zeros the
            # grad on the MD rows every backward pass, so Adam/AdamW never move them off 0 (and any
            # weight-decay term is proportional to param==0, so they stay exactly 0). Guarded by the
            # flag -> default code path untouched (model-separation rule).
            _md_row_start = self.n_rnn
            def _zero_md_input_grad(grad, _s=_md_row_start):
                grad = grad.clone()
                grad[_s:, :] = 0.0
                return grad
            self.weight_ih.register_hook(_zero_md_input_grad)
            print(f"  ✓ [md_no_sensory] zeroed input->MD rows ({self.n_md} MD) + grad-hook (stays cut through training); MD driven by PFC->MD recurrence only")

        # pfc_no_cue: zero the cue-ring COLUMNS -> PFC ROWS of weight_ih, so the context cue reaches PFC
        # ONLY via MD (not directly). Cue ring = columns 0:n_ring_RDM (task.py:436-438 adds the cue there;
        # add_angle_noise_vis fills the whole ring). Stimulus (cols -6:-3) and fixation (-2) are LEFT INTACT
        # so the stimulus still reaches PFC. Mirrors md_no_sensory: init-zero + a grad-hook so the optimizer
        # cannot regrow the cut edge (weight_ih has no Dale re-enforcement). Guarded -> default path untouched.
        if getattr(self, 'pfc_no_cue', False):
            _n_cue = int(self.hp.get('n_ring_RDM', 0))
            # [2026-08-21] THE REFUSAL BELOW WAS RIGHT AND ITS STATED REASON WAS WRONG, WHICH MATTERS
            # BECAUSE THE WRONG REASON INVITES SOMEONE TO "FIX" THE GUARD AND SHIP A MISLABELLED LESION.
            # MEASURED on 800 noiseless generated trials per task, canonical layout (n_input=6,
            # n_ring_RDM forced to 2 at train.py:1692-1697):
            #   HL_task : cue is on channels {2,3}; stimulus is on {0,1,2,3}
            #   RDM_task: cue is on channels {0,1}; stimulus is on {0,1,2,3}
            # i.e. THE CUE CHANNELS ARE A SUBSET OF THE STIMULUS CHANNELS IN BOTH TASKS. Cue and
            # stimulus are separated in TIME (frames 2-42 vs 72-77), not in channel. `weight_ih` is a
            # static matrix, so zeroing any column removes the cue AND the stimulus for the whole trial.
            # WORSE, the columns this code zeroes are `0:n_ring_RDM` = {0,1}, which for HL_task -- the
            # task every canonical is trained on (`rule_name: HL_task` in the inherited hp.json) -- are
            # NOT THE CUE AT ALL. It would have deleted two stimulus channels while leaving the HL cue
            # fully intact, and reported itself as a cue lesion. The old guard's accidental refusal
            # (`2 > n_input - 6 = 0`) is the only reason that never shipped.
            # THE CONTROL IS STILL WORTH HAVING; IT IS NOT IMPLEMENTABLE AS A WEIGHT MASK. It needs a
            # TIME-GATED input mask (suppress the cue-epoch contribution to PFC rows only), which does
            # not exist in this model and is a new mechanism + a retrain, i.e. USER go/no-go.
            raise ValueError(
                f"[pfc_no_cue] NOT IMPLEMENTABLE as a weight mask at this layout (n_input={self.n_input}, "
                f"n_ring_RDM={_n_cue}). MEASURED: the cue and the stimulus are time-multiplexed onto the "
                f"SAME input channels (HL cue {{2,3}} and RDM cue {{0,1}} are both subsets of the stimulus "
                f"channels {{0,1,2,3}}), and weight_ih is time-invariant, so zeroing any column cuts the "
                f"stimulus too. This code would zero columns 0:{_n_cue}, which under HL_task are stimulus "
                f"channels and NOT the HL cue -- a stimulus lesion reported as a cue lesion. Refusing. "
                f"The correct control is a TIME-GATED input mask over the cue epoch; it is unbuilt.")
            with torch.no_grad():
                self.weight_ih.data[:self.n_rnn, :_n_cue] = 0.0
            def _zero_pfc_cue_grad(grad, _c=_n_cue, _r=self.n_rnn):
                grad = grad.clone()
                grad[:_r, :_c] = 0.0
                return grad
            self.weight_ih.register_hook(_zero_pfc_cue_grad)
            print(f"  ✓ [pfc_no_cue] zeroed cue-ring cols 0:{_n_cue} -> PFC rows (0:{self.n_rnn}) + grad-hook "
                  f"(stays cut); context reaches PFC ONLY via MD. Stimulus/fixation cols intact.")

        # Recurrent weights (SPECTRAL RADIUS NORMALIZATION - CRITICAL FIX!)
        # This prevents gradient explosion by bounding eigenvalues
        # Reference: srnn-2afc lif_refrac_cell.py lines 57-61
        n = self.n_total
        sd = np.sqrt(6.0 / (n + n))
        recurrent_weights_value = np.random.uniform(-sd, sd, (n, n))

        if self.use_cell_types and self.use_celltype_masks:
            # PATCH A: Apply PFC circuit connectivity mask BEFORE spectral normalization
            # This ensures masked connections stay zero and eigenvalue analysis is accurate
            # TOGGLE: use_celltype_masks=False disables these masks for all-to-all connectivity
            pfc_conn_mask = pfc_mask(self.n_rnn, self.idx, in_degree_K=self.hp.get('pfc_in_degree_K', None),
                                     som_som=bool(self.hp.get('som_som', True)))  # Only PFC, not MD!

            # Constrained E pool overlap
            overlap_pct = hp.get('overlap_pct', 100)
            if overlap_pct < 100:
                M_ee, pool_info = overlap_mask(self.n_e, overlap_pct)
                E = self.idx['E']
                pfc_conn_mask[E[:, None], E] *= M_ee
                self._overlap_pool_info = pool_info
                n_blocked = int((M_ee == 0).sum().item())
                print(f"  [OVERLAP] {overlap_pct}%: shared={pool_info['n_shared']}, "
                      f"vis_excl={pool_info['n_vis_excl']}, aud_excl={pool_info['n_aud_excl']}, "
                      f"blocked={n_blocked} E-E connections")
            else:
                self._overlap_pool_info = None

            # Apply PFC mask to PFC→PFC block
            recurrent_weights_value[:self.n_rnn, :self.n_rnn] *= pfc_conn_mask.cpu().numpy()

            # PATCH A: Apply MD dual channel masks (MD1→PV, MD2→VIP)
            # MD neurons at [n_rnn : n_rnn+n_md], split into MD1 and MD2
            md1_start_in_full = self.n_rnn
            md1_end_in_full = self.n_rnn + self.n_md1
            md2_start_in_full = md1_end_in_full
            md2_end_in_full = self.n_rnn + self.n_md

            # Create MD channel masks
            # 2026-09-02 MASK FIX (see cell_type_utils.md_masks docstring for the measured bug).
            # md_binary_mask defaults False -> byte-identical to every prior run.
            _md_binary = bool(self.hp.get('md_binary_mask', False))
            M_md1, M_md2 = md_masks(
                n_total=self.n_rnn,  # PFC neurons only
                idx=self.idx,
                md1_ids=self.md1_ids,
                md2_ids=self.md2_ids,
                md_e_rel=self.hp.get('md_e_rel', None),
                md_channel_overlap=float(self.hp.get('md_channel_overlap', 0.0)),
                md_binary_mask=_md_binary,
                md_som_frac=float(self.hp.get('md_som_frac', 0.0)),
            )

            # Apply MD1 mask to MD1→PFC connections
            recurrent_weights_value[:self.n_rnn, md1_start_in_full:md1_end_in_full] *= M_md1.cpu().numpy()

            # Apply MD2 mask to MD2→PFC connections
            recurrent_weights_value[:self.n_rnn, md2_start_in_full:md2_end_in_full] *= M_md2.cpu().numpy()

            # 2026-09-02 ONE-TIME INIT SCALE. Under the binary mask the per-cell-type strength is
            # no longer carried by the mask (which is re-applied every step and therefore decays
            # anything below 1.0 to zero). It is applied here, once, and never again.
            if _md_binary:
                _sc = md_init_scales(
                    self.n_rnn, self.idx,
                    md_e_rel=float(self.hp.get('md_e_rel', 0.68)),  # [2026-09-04] was 2.80, the RETRACTED cross-paper ratio; 0.68 is the within-paper Delevich value and matches md_init_scales' own signature
                    md_pv_rel=float(self.hp.get('md_pv_rel', 1.0)),
                    md_vip_rel=float(self.hp.get('md_vip_rel', 1.0)),
                    md_som_rel=float(self.hp.get('md_som_rel', 0.30)),
                ).cpu().numpy()[:, None]
                recurrent_weights_value[:self.n_rnn, md1_start_in_full:md2_end_in_full] *= _sc
                print(f"  [MD-INIT-SCALE] binary mask ON: E x{self.hp.get('md_e_rel', 0.68)}, "
                      f"PV x{self.hp.get('md_pv_rel', 1.0)}, VIP x{self.hp.get('md_vip_rel', 1.0)}, "
                      f"SOM x{self.hp.get('md_som_rel', 0.30)} (Collins 2018 / Delevich 2015)")

            # PATCH C.2: Tau-aware weight initialization
            # TEMPORARILY DISABLED for testing (may cause training instability)
            # Problem: Fast PV neurons (tau=5ms) integrate inputs 7× more effectively than E (tau=35ms)
            #          Same weight magnitude → 7× stronger effective coupling → saturation
            # Solution: Scale outgoing weights FROM each cell type by sqrt(tau_syn / tau_ref)
            #          Fast neurons get smaller weights to compensate for faster integration

            # DISABLED: Tau-aware weight scaling breaks E/I balance (reduces inhibition → high E/SOM firing)
            if False:  # Set to True to enable tau-aware weight scaling
                tau_ref = 35.0  # E neuron tau_syn (reference)
                scale_factors = {
                    'E': np.sqrt(35.0 / tau_ref),   # 1.00 (reference, no change)
                    'PV': np.sqrt(5.0 / tau_ref),   # 0.378 (reduce by 2.65×)
                    'SOM': np.sqrt(40.0 / tau_ref), # 1.069 (slight increase)
                    'VIP': np.sqrt(10.0 / tau_ref)  # 0.535 (reduce by 1.87×)
                }

                # Scale outgoing weights FROM each cell type (columns of weight matrix)
                # weight_hh[i, j] = weight FROM neuron j TO neuron i
                # So we scale COLUMNS (dimension 1)
                for cell_type, indices in self.idx.items():
                    if cell_type in scale_factors:
                        scale = scale_factors[cell_type]
                        # Convert torch indices to numpy
                        idx_np = indices.cpu().numpy() if isinstance(indices, torch.Tensor) else indices
                        recurrent_weights_value[:, idx_np] *= scale

                print(f"  ✓ Tau-aware weight scaling applied:")
                print(f"    E:   {scale_factors['E']:.3f}× (reference)")
                print(f"    PV:  {scale_factors['PV']:.3f}× (reduced for fast integration)")
                print(f"    SOM: {scale_factors['SOM']:.3f}× (reference-like)")
                print(f"    VIP: {scale_factors['VIP']:.3f}× (reduced for fast integration)")
            else:
                print(f"  ⚠️  Tau-aware weight scaling DISABLED (vanilla initialization)")

        # Compute spectral radius (largest eigenvalue magnitude)
        from numpy import linalg as LA
        sr = np.max(np.absolute(LA.eigvals(recurrent_weights_value)))

        # Scale to target spectral radius (configurable for stability experiments)
        # Default 1.5 from srnn-2afc, but can be set lower (0.9-1.0) for stability
        rho = self.hp.get('spectral_radius_target', 1.5)
        recurrent_weights_value = (rho / sr) * recurrent_weights_value
        # 2026-09-26 MD1/MD2 SPLIT of the MD->E init dose (--md1_e_rel; None = byte-identical). Sited AFTER rho/sr so sr
        # and every other block equal the md1_e_rel=None run on the same seed; ONLY weight_hh[E, MD1] moves.
        # Mukherjee 2021 Fig 2j/2n: MD_GRIK4 (= MD1, -> PV) suppresses PL rates; Fig 2m: MD_D2 (= MD2, -> VIP)
        # amplifies connectivity. --freeze_md_to_e then pins the split block.
        _md1_e_rel = self.hp.get('md1_e_rel', None)
        if _md1_e_rel is not None:
            if not (self.use_cell_types and self.use_celltype_masks and bool(self.hp.get('md_binary_mask', False))):
                raise ValueError('--md1_e_rel needs cell types, cell-type masks and --md_binary_mask')
            _e_rows = (self.idx['E'].cpu().numpy() if isinstance(self.idx['E'], torch.Tensor)
                       else np.asarray(self.idx['E']))
            _ratio = float(_md1_e_rel) / float(self.hp.get('md_e_rel', 0.68))
            recurrent_weights_value[_e_rows, self.n_rnn:self.n_rnn + self.n_md1] *= _ratio
            print(f"  [MD1-E-REL LIVE] MD1->E init dose x{float(_md1_e_rel)} vs MD2->E x{self.hp.get('md_e_rel', 0.68)} "
                  f"(MD1 columns x{_ratio:.4f} after rho/sr; every other block = the same-seed md1_e_rel=None init; init-only)")

        # 2026-09-27 ZHANG FIG 6a (--exc_md2_density d; None = byte-identical). Zhang 2025 Nat Commun p.10: "Exc->MD2
        # connectivity was 75% sparser than Exc->MD1" (d = 0.25). PRIVATE fixed-seed draw (no global RNG), sited after rho/sr
        # like --md1_e_rel, so every other block equals the same-seed default init. Re-imposed every optimizer step via the
        # buffer exc_md2_mask (utils.project_spectral_radius_hard_cap).
        self._exc_md2_keep = None
        _em2_d = self.hp.get('exc_md2_density', None)
        if _em2_d is not None:
            _em2_d = float(_em2_d)
            if not (0.0 < _em2_d <= 1.0):
                raise ValueError('--exc_md2_density must be in (0, 1], got %r' % _em2_d)
            if not (self.use_cell_types and getattr(self, 'idx', None) is not None and self.n_md > 0):
                raise ValueError('--exc_md2_density needs a cell-type model with MD units')
            _em2_e = (self.idx['E'].cpu().numpy() if isinstance(self.idx['E'], torch.Tensor)
                      else np.asarray(self.idx['E']))
            _em2_rows = np.arange(self.n_rnn + self.n_md1, self.n_rnn + self.n_md)
            _em2_rng = np.random.default_rng(20260927)
            _em2_keep = (_em2_rng.random((_em2_rows.size, _em2_e.size)) < _em2_d).astype(np.float32)
            recurrent_weights_value[np.ix_(_em2_rows, _em2_e)] *= _em2_keep
            self._exc_md2_keep = _em2_keep
            print(f"  [EXC-MD2-DENSITY LIVE] Exc->MD2 keeps {_em2_keep.mean():.4f} of {_em2_keep.size} synapses "
                  f"(target {_em2_d}); Exc->MD1 and every other block = same-seed default init; re-imposed every step")

        # Zero out MD→MD recurrence (Zhang 2025, Mult. Couplings 2025: MD is feedforward only)
        # x^MD = W^{PFC→MD} r^{PFC} — no W^{MD→MD} term in either paper
        if self.n_md > 0:
            recurrent_weights_value[self.n_rnn:, self.n_rnn:] = 0.0
            print(f"  ✓ MD→MD recurrence zeroed ({self.n_md}x{self.n_md} block)")

        # Create parameter
        self.weight_hh = nn.Parameter(
            torch.tensor(recurrent_weights_value, dtype=torch.float32, device=self.device)
        )
        # 2026-09-27 --exc_md2_density: the kept Exc->MD2 pattern. Registered ONLY when the flag is set, so the default
        # state_dict (and every checkpoint trained without the flag) is unchanged.
        if getattr(self, '_exc_md2_keep', None) is not None:
            self.register_buffer('exc_md2_mask', torch.tensor(self._exc_md2_keep, dtype=torch.float32,
                                                              device=self.device))

        if self.use_cell_types and self.use_celltype_masks:
            # Store connectivity masks for future weight updates (enforce during training)
            self.register_buffer('pfc_mask', pfc_conn_mask)
            self.register_buffer('md1_mask', M_md1)
            self.register_buffer('md2_mask', M_md2)
            # [ZHANG FIX #4 2026-09-04] FUNCTIONAL MASK, built once, applied at point of use.
            # Zhang: effective_weight() = abs(W)*mask, fresh every forward, parameter NEVER written
            # (rnn_ei1.py:96). Our port multiplies the mask INTO the parameter after every optimizer
            # step (utils.py:387-388), so a sub-unit mask decays geometrically. --md_binary_mask only
            # makes that multiply idempotent; it does not remove the mutation. Default OFF.
            _hm = torch.ones(self.n_total, self.n_total, dtype=torch.float32)
            _hm[:self.n_rnn, :self.n_rnn] = pfc_conn_mask.to(torch.float32)
            _n1 = M_md1.shape[1]
            _hm[:self.n_rnn, self.n_rnn:self.n_rnn + _n1] = (M_md1 > 0).to(torch.float32)
            _hm[:self.n_rnn, self.n_rnn + _n1:self.n_total] = (M_md2 > 0).to(torch.float32)
            _hm[self.n_rnn:, self.n_rnn:] = 0.0          # MD->MD zero (Zhang: MD is feedforward)
            # [FIX 2026-09-08 C06] no_i_to_md was enforced ONLY inside apply_dale_constraint (per step iff dale_full),
            # so it was silently inert under --no-dale_full. Zhang tools.py type3: every interneuron->MD entry is 0.
            # [2026-09-16 i_to_md_scale] PARTIAL interneuron->MD cut. no_i_to_md=True is the s=0 limit;
            # i_to_md_scale=s in (0,1) keeps a FRACTION s of the limb. Default (None, no_i_to_md False)
            # leaves the mask at 1.0 = byte-identical. Purpose: recover MD-context-only WITHOUT the full
            # deletion, which over-corrects (kills PFC context, one-sides MD). One lever, verified below.
            _itm_s = 0.0 if bool(self.hp.get('no_i_to_md', False)) else self.hp.get('i_to_md_scale', None)
            if _itm_s is not None and float(_itm_s) < 1.0 and self.idx is not None:
                for _ct in ('PV', 'SOM', 'VIP'):
                    if _ct in self.idx:
                        _hm[self.n_rnn:, self.idx[_ct].to(_hm.device)] = float(_itm_s)
            # [#12] Zhang zeroes the recurrent diagonal unconditionally (rnn_ei1.py:67).
            if bool(self.hp.get('no_autapse', False)):
                _hm.fill_diagonal_(0.0)
                # [D.29w AUTAPSE-LIVE] the buffer alone never reached the weights (hh_mask is read only under
                # --functional_hh_mask), so zero the parameter too; utils.project_spectral_radius_hard_cap re-zeroes it per step.
                with torch.no_grad():
                    self.weight_hh.data.fill_diagonal_(0.0)
                print('  [ZHANG #12] autapses removed (recurrent diagonal zeroed in hh_mask AND weight_hh; re-zeroed every step)')
            # [#PV->SOM] Zhang type3 sets PV_SOM = 0 and PV_VIP = 0: PV inhibits only E and PV.
            # [RETRACTED 2026-09-04] THE LINE HERE READ "Our pfc_mask permits PV->SOM". THAT IS FALSE.
            # pfc_mask() (cell_type_utils.py:117-155) never assigns M[SOM,PV] or M[VIP,PV]; both are
            # zero by omission, and :38 states it explicitly for PV->VIP. The correct statement was in
            # that function's OWN DOCSTRING twenty lines above the code I misread (:105-109), citing
            # Pfeffer 2013 / Pi 2013 / Chen 2017. Confirmed in trained weights (SFAG100 E25:
            # PV->SOM:0 PV->VIP:0). SO THIS BLOCK IS A NO-OP and the flag should not be used.
            if bool(self.hp.get('zhang_pv_targets', False)) and self.idx is not None:
                _pv = self.idx['PV'].to(_hm.device)
                for _t in ('SOM', 'VIP'):
                    _hm[self.idx[_t].to(_hm.device)[:, None], _pv] = 0.0
                print('  [ZHANG] PV->SOM and PV->VIP zeroed (type3: PV_SOM=0, PV_VIP=0)')
            self.register_buffer('hh_mask', _hm)

            # [ARM MASK 2026-09-03, flag-guarded, default OFF -> byte-identical legacy]
            # WHY THIS EXISTS. md1_mask/md2_mask are applied ONLY to the weight_hh MD block
            # (:3083-3084). The two matrices that actually carry the MD->PFC drive --
            # W_MD_to_pfc (the gain projection) and W_MD_to_PFC_add (the offset) -- carry NO
            # cell-type mask and NO channel segregation. This was already documented in this
            # file on 2026-07-17 at the BAC block (~:2312) as a reason not to cite BAC, and was
            # never generalised. MEASURED on CANON_n1024_s42 checkpoint_E60: W_MD_to_pfc
            # frac_nonzero is 1.0000 on E, PV, SOM AND VIP (MD->SOM 17408/17408 dense where
            # weight_hh has 0 of 8704), and the MD1/MD2 sum|w| ratios are PV 0.999, SOM 1.024,
            # VIP 1.221, E 1.298 -- i.e. the two MD populations are INTERCHANGEABLE in the
            # pathway carrying the gain, which contradicts the MD1->PV / MD2->VIP dissociation
            # the project's own thesis rests on. Reproduces 4 of 4 checkpoints, both families.
            #
            # THE MASK IS BINARY BY DESIGN. md1_mask/md2_mask carry {0, 0.3, 1.0}, where 0.3 is
            # a SYNAPTIC-STRENGTH statement about the recurrent pathway. The arm mask answers a
            # STRUCTURAL question -- does MD modulate this population at all -- so mixing a
            # strength prior into it would make the two uninterpretable together and make the
            # E-column sign constraint conditional on a tunable number. Keep 0.3 where it lives.
            #
            # WHY ZEROING THE PROJECTION AND NOT THE GAIN. i_rec = (spikes * g) @ W^T * g, so the
            # gain enters every synapse of a cell type TWICE; zeroing g for type t scales its in-
            # and out-synapses by g_t^2 = 0, which ABLATES the population from the recurrent
            # matrix rather than removing MD's modulation of it. Zeroing the PROJECTION gives
            # h_fb = 0 -> g = softplus(l_gain_bias) = softplus(0.541) = 1.0, multiplicatively
            # neutral on BOTH sides at once. That two-sided neutrality is why 1.0 is the right
            # neutral and 0 is not, and it is the file's own convention already: :3635 pins the
            # MD block to 1.0 and :3641 neutralises an ablated cell type the same way.
            if self.n_md > 0:
                _am = torch.ones(self.n_md, self.n_total, dtype=torch.float32)
                _n1 = M_md1.shape[1]
                _am[:_n1, :self.n_rnn] = (M_md1 > 0).float().t()
                _am[_n1:self.n_md, :self.n_rnn] = (M_md2 > 0).float().t()

                # [MD2->PV ARM RESTORE 2026-09-04] SINGLE-PATHWAY PERTURBATION, default OFF.
                # WHY IT TARGETS THE ARM AND NOT weight_hh: --mask_md_arms is measured to more than
                # double E (8.50 -> 18.11 Hz) and to drop PV 39%, PV being the only population that
                # falls. The obvious mechanism is "PV lost its MD2 afferent", but in weight_hh
                # MD2->PV IS ALREADY EXACTLY ZERO WITH THE MASK OFF (measured 0.0000e+00 on both
                # ISO_none and ISO_armmask at E10) -- md1_mask/md2_mask segregate those channels
                # independently of this flag. Restoring it there would change no number: it would
                # have been a fourth no-op today. The channel PV actually loses is on the ARM
                # tensors, which are dense (gain-arm density 1.0000 in 14/14 checkpoints, PART 27.1)
                # until this mask segregates them. So the perturbation belongs here, one tensor over.
                # READS: PV recovers and E returns toward band -> the lost arm afferent is the driver
                # and the E/I ratio (section 31) is a downstream correlate. E stays high with PV
                # restored -> the ratio story survives independently.
                # GENERALISED 2026-09-04: ONE loop, TWO single-pathway restores, so the assertion
                # logic exists once. md2_pv was tested first and returned a CLEAN NULL at matched epoch
                # (VIP 27.16 -> 27.44, PV 39.98 -> 39.74), which is exactly what the corrected isolation
                # predicted: --mask_md_arms cuts MD1->VIP and leaves MD2->PV alone. md1_vip IS the cut
                # pathway and is the untested one.
                for _fl, _rows, _ct in (('md_arm_restore_md2_pv', slice(_n1, self.n_md), 'PV'),
                                        ('md_arm_restore_md1_vip', slice(0, _n1),        'VIP')):
                    if not (getattr(self, _fl, False) and self.use_cell_types
                            and self.idx is not None and _ct in self.idx):
                        continue
                    if not getattr(self, 'mask_md_arms', False):  # [FIX 2026-09-08 C40]
                        print(f'  *** [ARM RESTORE {_fl}] INERT: --mask_md_arms is OFF, so md_arm_mask is never applied ***')
                    _cols = self.idx[_ct]
                    _before = float(_am[_rows][:, _cols].abs().max())
                    # [DOSE MATCH 2026-09-16] The two restores were matched on COLUMN COUNT, 69 VIP
                    # against 68 PV, a 1.5% difference fixed by the architecture, so it was an identity
                    # rather than a control. MEASURED on the locked s456 checkpoint, the quantity that
                    # actually differs is the restored WEIGHT MASS: W_MD_to_pfc 13937.88 (MD1->VIP) vs
                    # 15477.05 (MD2->PV), ratio 0.901, but W_MD_to_PFC_add 77.00 vs 199.96, ratio 0.385.
                    # The PV arm re-opened 2.6x more additive weight mass, so the four-arm behavioural
                    # contrast was a dose ladder rather than a dissociation.
                    # --md_arm_dose_match makes the restore open the HEAVIEST entries up to a target
                    # mass, so both arms deliver the same |W|. Default OFF: every existing arm is
                    # byte-identical unless the flag is given.
                    _dose = float(self.hp.get('md_arm_dose_match', 0.0) or 0.0)
                    if _dose > 0:
                        # 🔴 [FIX 2026-09-16] THE MATRIX MUST BE THE ONE THAT CARRIES THE IMBALANCE.
                        # The original loop took the FIRST tensor that existed, which is always
                        # W_MD_to_pfc, the GAIN path. But the gain path is ALREADY near-matched
                        # (13937.88 vs 15477.05, ratio 0.901); the 2.6x imbalance is entirely on
                        # W_MD_to_PFC_add (77.00 vs 199.96, ratio 0.385). Dose-matching on the gain
                        # path against a target of 77.00, a mass drawn from the ADDITIVE matrix,
                        # would have opened a handful of entries out of ~14000 and silently turned
                        # the restore into an ablation. Prefer the additive tensor explicitly.
                        _W, _used = None, None
                        for _nm in ('W_MD_to_PFC_add', 'W_MD_to_pfc'):
                            _cand = getattr(self, _nm, None)
                            if _cand is not None and hasattr(_cand, 'detach'):
                                _W, _used = _cand.detach().abs(), _nm
                                break
                        if _W is not None:
                            # _cols lives on md_arm_mask's device (cpu at construction); _W is a model
                            # parameter and may be on cuda. Indexing a cuda tensor with a cpu index
                            # tensor raises, so align it here rather than relying on the caller.
                            _colsW = _cols.to(_W.device) if hasattr(_cols, 'to') else _cols
                            _blk = _W[_rows][:, _colsW].reshape(-1)
                            _srt, _ord = torch.sort(_blk, descending=True)
                            _cum = torch.cumsum(_srt, 0)
                            _k = int((_cum <= _dose).sum().item())
                            _k = max(1, min(_k, _blk.numel()))
                            _sub = torch.zeros_like(_blk)
                            _sub[_ord[:_k]] = 1.0
                            _nr = len(range(*_rows.indices(self.n_md)))
                            # [FIX 2026-09-16b] DEVICE. _sub is derived from a model PARAMETER (cuda)
                            # while md_arm_mask is built at construction on cpu, so the assignment
                            # raised "Expected all tensors to be on the same device". The pre-fix line
                            # assigned the scalar 1.0 and could never hit this. Land it on _am's own
                            # device and dtype.
                            _am[_rows, _cols] = _sub.reshape(_nr, len(_cols)).to(
                                device=_am.device, dtype=_am.dtype)
                            print('  [ARM RESTORE %s] DOSE-MATCHED on %s: opened %d of %d entries for a'
                                  ' mass of %.2f against a target of %.2f'
                                  % (_fl.replace('md_arm_restore_', '').upper(), _used, _k, _blk.numel(),
                                     float(_cum[_k - 1].item()), _dose))
                            # 34.37 requires the ACHIEVED mass reported alongside every 2x2 number, and
                            # one mask gates BOTH arm tensors, so matching one necessarily leaves the
                            # other unmatched. Print both so the residual is never invisible.
                            for _nm2 in ('W_MD_to_PFC_add', 'W_MD_to_pfc'):
                                _c2 = getattr(self, _nm2, None)
                                if _c2 is None or not hasattr(_c2, 'detach'):
                                    continue
                                _a2 = _c2.detach().abs()
                                _c2cols = _cols.to(_a2.device) if hasattr(_cols, 'to') else _cols
                                _m2 = float((_a2[_rows][:, _c2cols].reshape(-1)
                                             * _sub.to(_a2.device)).sum().item())
                                print('  [ARM RESTORE %s] achieved mass on %-16s = %.2f'
                                      % (_fl.replace('md_arm_restore_', '').upper(), _nm2, _m2))
                        else:
                            _am[_rows, _cols] = 1.0
                    else:
                        _am[_rows, _cols] = 1.0
                    _after = float(_am[_rows][:, _cols].abs().max())
                    # POSITIVE DIFFERENCE ASSERTION, deterministic on the mask itself. An idempotence
                    # or GO verdict cannot tell "correct" from "no-op"; this states that a number moved.
                    print('  [ARM RESTORE %s] md_arm_mask block max %.4f -> %.4f  %s'
                          % (_fl.replace('md_arm_restore_', '').upper(), _before, _after,
                             'OK, %d %s columns restored' % (len(_cols), _ct)
                             if _after > _before + 1e-9 else
                             '*** NO-OP: block was ALREADY open, this flag changes nothing ***'))
                self.register_buffer('md_arm_mask', _am)   # [n_md, n_total], binary
                # 🔴 [2026-09-16] THE DOSE MATCH ABOVE RANKED **RANDOM INIT** WEIGHTS.
                # This whole block runs in __init__, which is BEFORE load_state_dict, so on any
                # --resume the "heaviest entries" ordering came from the initialisation, not from the
                # trained model. MEASURED on the s456 lock: the MD1->VIP block reads mass 70.48 on
                # W_MD_to_PFC_add and 701.00 on W_MD_to_pfc at init, against TRAINED masses of 77.00
                # and 13937.88. The additive path looked fine (training barely moves it) while the
                # gain path was off by a factor of 20, which is what exposed the timing.
                # This is the init-only-invariant class again: a mask that merely ZEROES a block
                # survives being built early, but a mask that RANKS weights does not.
                # `apply_arm_dose_match()` below redoes the subsetting from the CURRENT weights and
                # must be called after load_state_dict (train.py does this).
                self._arm_dose_pending = float(self.hp.get('md_arm_dose_match', 0.0) or 0.0) > 0

            # PATCH A: Validate mask structure
            print(f"  ✓ PFC circuit mask applied:")
            validate_mask(pfc_conn_mask, self.idx, verbose=False)

            # Validate MD channel masks
            md1_to_pv_count = (M_md1[self.idx['PV']] > 0).sum().item()
            md2_to_vip_count = (M_md2[self.idx['VIP']] > 0).sum().item()
            print(f"  ✓ MD dual channel masks applied:")
            print(f"    MD1→PV: {md1_to_pv_count} connections (strong)")
            print(f"    MD2→VIP: {md2_to_vip_count} connections (strong)")
        elif self.use_cell_types and not self.use_celltype_masks:
            # No masks - all-to-all connectivity (for debugging)
            print(f"  ⚠️  Cell-type masks DISABLED (all-to-all connectivity)")

        stability_msg = "stable" if rho <= 1.0 else f"amplifying (>{1.0})"
        print(f"  ✓ Spectral radius: {sr:.3f} → {rho:.2f} ({stability_msg})")


        # Readout weights (Xavier initialization)
        self.weight_out = nn.Parameter(torch.empty(self.n_rnn, self.n_output, device=self.device))
        nn.init.xavier_uniform_(self.weight_out)
        self.bias_out = nn.Parameter(torch.zeros(self.n_output, device=self.device))

        # Phase-gated readout: per-bin PSP concatenated as readout input
        # Analogous to --shared_readout for L-gating: architectural prerequisite
        # that enables the network to attend to specific phase bins
        self.phase_gated_readout = (hp.get('phase_gated_readout', False) and
                                     hp.get('m_excitability', False) and
                                     hp.get('use_m_gating', False))
        if self.phase_gated_readout:
            _pgr_bins = hp.get('m_phase_bins', 3)
            print(f"  ✓ Phase-gated readout: {_pgr_bins} bins × {self.n_rnn} PFC = {_pgr_bins * self.n_rnn}-dim readout input")

        # LI readout parameters (if enabled - matches srnn-2afc)
        if self.use_li_readout:
            # Default LI parameters from Norse
            self.tau_li_mem = 0.010  # 10ms for readout (default)
            self.tau_li_syn = 0.005  # 5ms synaptic (default)
            print(f"  • LI readout: τ_mem={self.tau_li_mem*1000:.1f}ms, τ_syn={self.tau_li_syn*1000:.1f}ms")
        else:
            print(f"  • PSP readout: τ_psp={self.tau_psp_ms:.1f}ms")

        # OU baseline current (CRITICAL for WM: +408% improvement)
        # Re-enabled after discovering firing rate explosion without it
        self.use_ou_current = True  # ✓ ENABLED (essential for stability)
        if self.use_ou_current:
            # FIX (Dec 2, 2025): Wire baseline_scale parameter from hp dict
            # baseline_scale allows sweeping over excitability without hard-coding
            # Default 1.0 preserves original 0.041 scale; values <1 reduce drive, >1 increase
            baseline_scale = hp.get('baseline_scale', 1.0) if hp else 1.0
            ou_scale_effective = 0.041 * baseline_scale
            self.ou_current = OrnsteinUhlenbeckCurrent(
                n_neurons=self.n_total,
                scale=ou_scale_effective,  # Now configurable via baseline_scale
                std=0.002,
                alpha=1.0,
                device=self.device,
                substeps_per_frame=self.substeps_per_frame
            )

        # OU anneal factor - CRITICAL FOR GRADIENT HEALTH
        # FIX (Dec 2, 2025): OU baseline must be ON for all models.
        # Without OU, neurons sit in quiet subthreshold regime, making SuperSpike
        # gradients tiny (α/(α+|v-vth|)² ≈ 0 when v << vth).
        # This was the main cause of gradient crushing in cell-type multicontext.
        self.ou_anneal = 1.0  # Enable OU for all models (was 0.0 for cell-types)

        # Input scaling (tuned for healthy firing rates: PFC ~15Hz, MD ~15Hz)
        # CRITICAL FIX #2: Match SRNN-2AFC input scaling (no attenuation!)
        # SRNN-2AFC uses input_gain = 1.0 (implicit, no scaling applied)
        # Previous value of 0.1 created 10× weaker sensory signals
        self.input_gain = 1.0  # Match SRNN-2AFC (was 0.1 - 10× too weak!)

        # Activation function (match EIRNN: softplus for rate-like output from PSP)
        self.act_fcn = torch.nn.Softplus()

        print(f"  • Input gain: {self.input_gain}")
        if not self.use_ou_current:
            print(f"  ⚠ OU baseline current DISABLED (for rate-parity baseline)")

        # CRITICAL FIX (Dec 2, 2025): Apply Dale's law to initial weights
        # Without this, freshly initialized models violate Dale's principle
        # (E neurons have negative outgoing weights, I neurons have positive)
        if self.use_cell_types:
            self.apply_dale_constraint()
            if bool(self.hp.get('zhang_ei_init', False)):
                # [ZHANG-EI-INIT 2026-09-28] rnn_ei1.py:86: E columns / ((n_PC + n_MD) / n_I). PFC rows only; init only.
                _n_i = self.n_rnn - self.n_e
                _div = float(self.n_e + self.n_md) / float(_n_i)
                _Eix = self.idx['E'].to(self.weight_hh.device) if isinstance(self.idx['E'], torch.Tensor) \
                    else torch.as_tensor(self.idx['E'], device=self.weight_hh.device)
                with torch.no_grad():
                    _blk = self.weight_hh.data[:self.n_rnn, :].clone()
                    _blk[:, _Eix] = _blk[:, _Eix] / _div
                    self.weight_hh.data[:self.n_rnn, :] = _blk
                    _P = self.weight_hh.data[:self.n_rnn, :self.n_rnn]
                    _rs = _P[:self.n_e].sum(1).mean().item()
                print('  [ZHANG-EI-INIT LIVE] PFC-row E columns / %.3f ((n_e %d + n_md %d) / n_i %d); mean net input onto E rows %+.3f'
                      ' (init only; a checkpoint load overwrites it)' % (_div, self.n_e, self.n_md, _n_i, _rs))
            # [FREEZE-MD-TO-E 2026-09-24, default OFF] pin weight_hh[E rows, MD cols] at init: zero its gradient every
            # backward (md_no_sensory pattern). Anatomical prior; see CURRENT_STATUS D.2026-09-24d.
            if bool(hp.get('freeze_md_to_e', False)) and self.n_md > 0:
                _fz_e, _fz_md = self.n_e, self.n_pfc
                def _zero_md_to_e_grad(grad, _e=_fz_e, _m=_fz_md):
                    grad = grad.clone()
                    grad[:_e, _m:] = 0.0
                    return grad
                self.weight_hh.register_hook(_zero_md_to_e_grad)
                print('  [FREEZE-MD-TO-E LIVE] weight_hh[E, MD] gradient zeroed every backward: block pinned at its init '
                      '(|w| mean %.3e)' % float(self.weight_hh.data[:_fz_e, _fz_md:].abs().mean()))

            # Verify Dale's law enforcement
            with torch.no_grad():
                E_cols = self.weight_hh.data[:self.n_rnn, self.idx['E']]
                I_idx_cat = torch.cat([self.idx['PV'], self.idx['SOM'], self.idx['VIP']])
                I_cols = self.weight_hh.data[:self.n_rnn, I_idx_cat]
                E_viol = (E_cols < -1e-6).sum().item()
                I_viol = (I_cols > 1e-6).sum().item()
                if E_viol == 0 and I_viol == 0:
                    print(f"  ✓ Dale's law enforced on initial weights (E violations: {E_viol}, I violations: {I_viol})")
                else:
                    print(f"  ⚠️  Dale's law enforcement FAILED (E violations: {E_viol}, I violations: {I_viol})")

        # PV gamma probe: scale E→PV initial weights for stronger PING drive
        e_to_pv_scale = hp.get('e_to_pv_scale', 1.0)
        if e_to_pv_scale != 1.0 and self.use_cell_types:
            with torch.no_grad():
                pv_idx = self.idx['PV']
                e_idx = self.idx['E']
                # weight_hh[i,j] = connection FROM j TO i; E→PV = rows PV, cols E
                self.weight_hh.data[pv_idx[:, None], e_idx[None, :]] *= e_to_pv_scale
                mean_w = self.weight_hh.data[pv_idx[:, None], e_idx[None, :]].mean().item()
                print(f"  ✓ E→PV weights scaled {e_to_pv_scale:.1f}x (mean={mean_w:.4f})")

        # FIX B [md_pv_gain 2026-06-23, default 1.0 = OFF]: fast feedforward MD1->PV gain.
        # Scale the MD1->PV weight block so PV receives stronger common MD drive and cancels it on
        # E (detailed-balance feedforward inhibition; Delevich 2015: MD drives FS-PV FFI in ACC).
        # De-syncs the additive common-mode over-sync. Mirrors the e_to_pv_scale pattern above.
        # Guard ensures baseline byte-identical when md_pv_gain == 1.0. See (c) desync_solution.md Fix 2.
        md_pv_gain = hp.get('md_pv_gain', 1.0)
        if md_pv_gain != 1.0 and self.use_cell_types and self.n_md > 0:
            with torch.no_grad():
                pv_idx = self.idx['PV']
                md1_lo = self.n_rnn
                md1_hi = self.n_rnn + self.n_md1
                # weight_hh[i,j] = connection FROM j TO i; MD1->PV = rows PV, cols MD1
                before = self.weight_hh.data[pv_idx[:, None], md1_lo:md1_hi].abs().mean().item()
                self.weight_hh.data[pv_idx[:, None], md1_lo:md1_hi] *= md_pv_gain
                after = self.weight_hh.data[pv_idx[:, None], md1_lo:md1_hi].abs().mean().item()
                n_conn = int((self.weight_hh.data[pv_idx[:, None], md1_lo:md1_hi].abs() > 1e-9).sum().item())
                print(f"  ✓ [md_pv_gain] FIX B: MD1->PV weights scaled {md_pv_gain:.1f}x "
                      f"(|mean| {before:.4f}->{after:.4f}, n_conn={n_conn})")

        # [e_to_som_scale cont-68, default 1.0 = OFF]: scale E->SOM initial weights so SOM enters an
        # E<->SOM beta loop (Bos/Doiron 2025; SOM as the beta carrier vs PV-gamma). Mirrors e_to_pv_scale.
        # Guard => baseline byte-identical when e_to_som_scale == 1.0.
        e_to_som_scale = hp.get('e_to_som_scale', 1.0)
        if e_to_som_scale != 1.0 and self.use_cell_types:
            with torch.no_grad():
                som_idx = self.idx['SOM']
                e_idx = self.idx['E']
                # weight_hh[i,j] = connection FROM j TO i; E->SOM = rows SOM, cols E
                before = self.weight_hh.data[som_idx[:, None], e_idx[None, :]].abs().mean().item()
                self.weight_hh.data[som_idx[:, None], e_idx[None, :]] *= e_to_som_scale
                after = self.weight_hh.data[som_idx[:, None], e_idx[None, :]].abs().mean().item()
                print(f"  ✓ [e_to_som_scale] E->SOM weights scaled {e_to_som_scale:.1f}x "
                      f"(|mean| {before:.4f}->{after:.4f}) [SOM-beta loop drive]")

        # [md_vip_gain cont-68, default 1.0 = OFF]: scale MD2->VIP initial weights (MD->VIP disinhibition /
        # signal amplification, Mukherjee 2021; independent of MD->PV). Mirrors the md_pv_gain weight-block.
        # Guard => baseline byte-identical when md_vip_gain == 1.0.
        md_vip_gain = hp.get('md_vip_gain', 1.0)
        if md_vip_gain != 1.0 and self.use_cell_types and self.n_md > 0:
            with torch.no_grad():
                vip_idx = self.idx['VIP']
                md2_lo = self.n_rnn + self.n_md1
                md2_hi = self.n_rnn + self.n_md
                # weight_hh[i,j] = connection FROM j TO i; MD2->VIP = rows VIP, cols MD2
                before = self.weight_hh.data[vip_idx[:, None], md2_lo:md2_hi].abs().mean().item()
                self.weight_hh.data[vip_idx[:, None], md2_lo:md2_hi] *= md_vip_gain
                after = self.weight_hh.data[vip_idx[:, None], md2_lo:md2_hi].abs().mean().item()
                n_conn = int((self.weight_hh.data[vip_idx[:, None], md2_lo:md2_hi].abs() > 1e-9).sum().item())
                print(f"  ✓ [md_vip_gain] MD2->VIP weights scaled {md_vip_gain:.1f}x "
                      f"(|mean| {before:.4f}->{after:.4f}, n_conn={n_conn})")

        # [md_pfc_init_scale 2026-07-31, default 1.0 = OFF]: scale the ENTIRE MD<->PFC reciprocal loop at
        # INIT (both limbs) so the two fields start weakly coupled and the network must LEARN to build the
        # loop during training -> tests whether MD-PFC field coherence RISES with training (vs the canonical
        # strong-init where coherence is high from the start = architectural). Scales: PFC->MD (weight_hh MD
        # rows, cols PFC), MD->PFC recurrent (weight_hh PFC rows, cols MD), and the MD->PFC gain/add
        # projections. md_input_gain (external MD drive) is untouched so MD still fires. Guard => baseline
        # byte-identical when == 1.0.
        md_pfc_init_scale = hp.get('md_pfc_init_scale', 1.0)
        if md_pfc_init_scale != 1.0 and self.n_md > 0:
            with torch.no_grad():
                md_lo = self.n_rnn
                md_hi = self.n_rnn + self.n_md
                # weight_hh[i,j] = FROM j TO i. PFC->MD = rows MD, cols PFC; MD->PFC = rows PFC, cols MD.
                self.weight_hh.data[md_lo:md_hi, :self.n_rnn] *= md_pfc_init_scale
                self.weight_hh.data[:self.n_rnn, md_lo:md_hi] *= md_pfc_init_scale
                msg = f"  ✓ [md_pfc_init_scale] MD<->PFC loop init scaled {md_pfc_init_scale:.3f}x (weight_hh both limbs"
                if getattr(self, 'W_MD_to_pfc', None) is not None:
                    self.W_MD_to_pfc.data *= md_pfc_init_scale
                    msg += " + W_MD_to_pfc"
                if getattr(self, 'W_MD_to_PFC_add', None) is not None:
                    self.W_MD_to_PFC_add.data *= md_pfc_init_scale
                    msg += " + W_MD_to_PFC_add"
                print(msg + ")")

        # g_II [g_ii_scale 2026-06-23, default 1.0 = OFF]: recurrent PV->PV inhibition scale.
        # Borgers "calm-PV" / suppression-boundary rescue: >1 strengthens PV self-inhibition so PV
        # fires in E-prompted volleys instead of tonic anti-correlation, supporting a self-sustaining
        # E<->PV PING loop. Mirrors the md_pv_gain weight-block pattern above. Guard => byte-identical
        # baseline when g_ii_scale == 1.0.
        g_ii_scale = hp.get('g_ii_scale', 1.0)
        if g_ii_scale != 1.0 and self.use_cell_types:
            with torch.no_grad():
                pv_idx = self.idx['PV']
                # weight_hh[i,j] = connection FROM j TO i; PV->PV = rows PV, cols PV
                before = self.weight_hh.data[pv_idx[:, None], pv_idx[None, :]].abs().mean().item()
                self.weight_hh.data[pv_idx[:, None], pv_idx[None, :]] *= g_ii_scale
                after = self.weight_hh.data[pv_idx[:, None], pv_idx[None, :]].abs().mean().item()
                print(f"  ✓ [g_ii_scale] PV->PV recurrent inhibition scaled {g_ii_scale:.1f}x "
                      f"(|mean| {before:.4f}->{after:.4f})")

        # Gradient checkpointing: trade ~30% compute for ~10x less activation memory.
        # Required for 10x model (n~810) on a single GPU. Frame-level recomputation.
        self.gradient_checkpointing = hp.get('gradient_checkpointing', False)
        if self.gradient_checkpointing:
            print(f"  ✓ Gradient checkpointing enabled (frame-level recomputation)")

    def _apply_md_inhibition(self, v, drive):
        """Eval-only MD conductance: externally filtered (g/leak, Erev in model voltage).

        No electrode calibration or synaptic kinetics are implied by this input hook.
        """
        if self.training or self.n_md <= 0:
            raise ValueError('MD inhibitory input requires eval mode and MD cells')
        if not isinstance(drive, (tuple, list)) or len(drive) != 2:
            raise ValueError('MD inhibitory input must be (conductance, reversal)')
        g, reversal = drive
        g = torch.as_tensor(g, dtype=v.dtype, device=v.device)
        reversal = float(reversal)
        if g.ndim > 2 or (g.ndim == 1 and g.shape[0] != self.n_md) or (
                g.ndim == 2 and g.shape not in ((1, self.n_md), (v.shape[0], self.n_md))):
            raise ValueError('MD conductance must be scalar, [n_md], [1,n_md] or [batch,n_md]')
        if not math.isfinite(reversal) or reversal > self.v_rest:
            raise ValueError('MD inhibitory reversal must be finite and at or below model rest')
        if not torch.isfinite(g).all() or (g < 0).any():
            raise ValueError('MD conductance must be finite and nonnegative')
        alpha = self.alpha_mem_heterogeneous
        alpha = self.alpha_mem if alpha is None else alpha[self.n_rnn:]
        fraction = alpha * g
        if (fraction > 1).any():
            raise ValueError('MD conductance exceeds the non-overshooting Euler limit alpha*g <= 1')
        observe = getattr(self, '_mw_d4_observe', None)
        if observe is not None:
            observe(g, v[:, self.n_rnn:], reversal)
        if not g.any():
            return v
        md = v[:, self.n_rnn:]
        return torch.cat((v[:, :self.n_rnn], md + fraction * (reversal - md)), dim=1)

    def forward_rnn(self, inputs, init_state, init_dynamics=None):
        """
        Forward pass matching EIRNN API exactly.

        Args:
            inputs: [T, B, n_input] - time-major external inputs (20ms frames)
            init_state: [B, n_total] - initial hidden state
            init_dynamics: optional dict to override LIF init for sequence carryover.
                Keys: v, i_syn, sfa, rho, psp_trace, x_std (each [B, n_total], or None).
                When provided, the corresponding state variable is initialized from this
                dict instead of the default (random v, zeros for the rest). Used by
                rule-switch audit to chain LIF state across consecutive trials.

        Side effects:
            self._final_dynamics: dict snapshot of v, i_syn, sfa, rho, psp_trace, x_std
                at the end of the forward pass. Caller can pass this back as
                init_dynamics on the next call for true sequence carryover.

        Returns:
            state_collector: List of [B, n_total] states (length T+1, includes init)
        """
        T, B, _ = inputs.shape

        # Reset phase oscillator state for new trial (M-gating)
        if self.use_m_gating:
            self.reset_phase_state()

        # Route 2: reset MD<->PFC conduction-loop ring buffer per trial (DEFAULT-OFF when md_loop_delay==0).
        _dbs_ring = (init_dynamics.get('md_loop_ring', None)
                     if (init_dynamics is not None and getattr(self, '_carry_md_state', False)) else None)
        if self.md_loop_delay > 0 and _dbs_ring is not None:
            # [DBS-CARRY 2026-10-01] chained closed loop: carry the MD->PFC delay line across trials (default OFF).
            self._md_loop_ring = _dbs_ring.to(self.device).clone()
            self._md_loop_ring_pos = int(init_dynamics['md_loop_ring_pos'])
            self._md_loop_ring_warm = int(init_dynamics['md_loop_ring_warm'])
        elif self.md_loop_delay > 0:
            self._md_loop_ring = None      # rebuilt lazily on first substep with correct B/device/dtype
            self._md_loop_ring_pos = 0
            self._md_loop_ring_warm = 0
        # STAGE-0 PING: reset the E-PV conduction-loop ring per trial (DEFAULT-OFF when e_pv_loop_delay==0).
        if getattr(self, 'e_pv_loop_delay', 0) > 0:
            self._epv_ring = None          # rebuilt lazily on first substep with correct B/device/dtype
            self._epv_ring_pos = 0
            self._epv_ring_warm = 0
        # [V2] per-trial resets (no-op when off). F3 trace is seeded from the incoming psp_trace on its first substep.
        if getattr(self, 'gain_via_md2_stp', False) or getattr(self, 'gain_es_lambda', 0.0) != 0.0:
            if self.gradient_checkpointing and self.training:
                raise RuntimeError('[V2] F2/F3 keep per-substep self-attribute state: incompatible with gradient_checkpointing')
            self._f3_trace = None; self._gbar_acc = None; self._gbar_cnt = 0
        # [COINCIDENCE-GAIN] reset the fast MD coincidence trace per trial (rebuilt lazily; no-op when off).
        if getattr(self, 'l_coincidence_gain', False):
            self._md_coinc_fast = None
        # [BAC] reset apical compartment + backprop-spike trace per trial (rebuilt lazily; no-op when off).
        if getattr(self, 'use_bac', False):
            self._bac_Va = None; self._bac_bap = None; self._bac_apical_input = None
        # [CT DELAY] reset the corticothalamic ring per trial, like the MD->PFC and E-PV rings.
        if getattr(self, 'ct_delay', 0) > 0:
            self._ct_ring = None; self._ct_ring_pos = 0; self._ct_ring_warm = 0
        if getattr(self, 'tc_delay', 0) > 0:
            self._tc_ring = None; self._tc_ring_pos = 0; self._tc_ring_warm = 0
        # [TRN] reset per-trial TRN LIF state (rebuilt lazily) + diagnostic accumulators; no-op when off.
        # Diagnostics accumulate on-device as tensors (NO per-substep .item() sync -> training stays
        # fast); one .item() batch happens post-loop. Reset to None so they build lazily on the device.
        if getattr(self, 'use_trn', False):
            self._trn_v = None; self._trn_isyn = None; self._trn_rho = None; self._trn_w = None
            self._z_h = None
            self._md_recent_spk = None   # [2026-07-22] burst-window recency counter, per trial
            self._md_burst_latch = None  # [2026-07-22] Ca-plateau latch, per trial
            self._trn_spk_sum = None; self._md_burst_sum = None; self._md1_burst_sum = None
            self._md_spk_sum = None; self._h_gate_sum = None; self._h_gate_n = 0
            if getattr(self, '_trn_capture', False):
                self._trn_cap_trn = None; self._trn_cap_mdspk = None
                self._trn_cap_h = None; self._trn_cap_mdv = None

        # Initialize OU baseline current for this batch (if enabled)
        if self.use_ou_current:
            self.ou_current.initialize(B)

        # Initialize LIF state
        # CRITICAL FIX #5: Random initial voltage between v_rest and v_th (matches srnn-2afc)
        v = torch.rand(B, self.n_total, device=self.device) * (self.v_th - self.v_rest) + self.v_rest
        i_syn = torch.zeros(B, self.n_total, device=self.device)  # Synaptic current
        # ROUTE 1: fast pathway-specific synaptic stream (E->PV and/or PV->E).
        # None unless a Route-1 flag is enabled -> default-off, byte-identical baseline.
        _r1_on = ((getattr(self, 'alpha_syn_e_to_pv_fast', None) is not None) or
                  (getattr(self, 'alpha_syn_pv_to_e_fast', None) is not None))
        i_syn_fast = torch.zeros(B, self.n_total, device=self.device) if _r1_on else None
        sfa = torch.zeros(B, self.n_total, device=self.device)  # Spike-frequency adaptation variable
        rho = torch.zeros(B, self.n_total, device=self.device)  # Refractory state (counts down from 2)
        # [2026-07-22] Per-neuron refractory RESET value. Default 3.0 everywhere = the old hardcoded
        # behaviour, byte-identical. `md_refrac_substeps` shortens it for MD RELAY CELLS ONLY, which
        # is the only way a real T-type burst (ISI 2.5-5 ms) can be emitted: with reset=3 the minimum
        # possible ISI is 3 substeps = 6 ms. Built once and cached. See :2409 and possible_issues
        # 2026-07-22c.
        if getattr(self, '_rho_reset', None) is None:
            _md_rr = float(self.hp.get('md_refrac_substeps', 3.0))
            if _md_rr != 3.0 and self.n_md > 0:
                _rr = torch.full((1, self.n_total), 3.0, device=self.device)
                _rr[0, self.n_total - self.n_md:] = _md_rr
                self._rho_reset = _rr
                print(f"  [REFRAC] MD refractory reset = {_md_rr} substeps "
                      f"({_md_rr*2:.0f} ms min ISI); PFC unchanged at 3.0 (6 ms)")
            else:
                self._rho_reset = None

        # SHORT-TERM DEPRESSION (Dec 20, 2025): Initialize synaptic resources
        # x_std = 1.0 means fully recovered, x_std < 1 means depressed
        if self.use_std:
            x_std = torch.ones(B, self.n_total, device=self.device)  # Synaptic resources
        else:
            x_std = None

        # MD STP state (May 20 2026) — per-presynaptic-MD-neuron Tsodyks-Markram state
        # x_md_pv: depressing resource for MD1 (range [0, 1], init 1.0)
        # u_md_vip: facilitation utilization for MD2 (range [0, 1], init U_md_vip)
        # x_md_vip: depressing resource coupled with facilitation for MD2
        if getattr(self, 'use_md_stp', False) and self.n_md > 0:
            n_md1 = getattr(self, 'n_md1', self.n_md // 2)
            n_md2 = self.n_md - n_md1
            x_md_pv = torch.ones(B, n_md1, device=self.device)
            u_md_vip = torch.full((B, n_md2), self.U_md_vip, device=self.device)
            x_md_vip = torch.ones(B, n_md2, device=self.device)
        else:
            x_md_pv = None
            u_md_vip = None
            x_md_vip = None

        # [TRN] threaded per-substep state: h_gate = T-type de-inactivation gate per MD cell (memory
        # of hyperpolarization; ~0 at rest, ->1 during TRN hold, collapses on the rebound burst);
        # trn_gaba = fast GABA_A IPSC from TRN into MD. Threaded through the closure (not self-attrs)
        # so grad-checkpoint recompute + tbptt see consistent state. None -> all TRN code is skipped.
        if getattr(self, 'use_trn', False) and self.n_md > 0:
            h_gate = torch.zeros(B, self.n_md, device=self.device)
            trn_gaba = torch.zeros(B, self.n_md, device=self.device)
            # [2026-07-22] burst-mode indicator for the MODE-DEPENDENT refractory. Starts un-armed;
            # set each substep from h_gate in the burst-reset block. Zero => tonic refractory.
            _md_armed = torch.zeros(B, self.n_md, device=self.device)
        else:
            h_gate = None
            trn_gaba = None
            _md_armed = None

        # PSP trace (for recurrence in both modes, for readout in PSP mode only)
        tau_psp = self.tau_psp_ms / 1000.0  # Convert ms to seconds
        alpha_psp = self.dt / tau_psp
        self._v2_alpha_psp = alpha_psp   # [V2 F3] same PSP filter for the STP-weighted MD2 trace
        psp_trace = torch.zeros(B, self.n_total, device=self.device)

        # Sequence-carryover override: caller can supply init_dynamics dict to chain
        # LIF state across trials (used by rule-switch audit). Each entry, when present,
        # overrides the corresponding default init above.
        if init_dynamics is not None:
            if init_dynamics.get('v', None) is not None:
                v = init_dynamics['v'].to(self.device)
                if v.shape[0] != B:
                    raise ValueError(f"init_dynamics['v'] batch dim {v.shape[0]} != B={B}")
            if init_dynamics.get('i_syn', None) is not None:
                i_syn = init_dynamics['i_syn'].to(self.device)
            if init_dynamics.get('sfa', None) is not None:
                sfa = init_dynamics['sfa'].to(self.device)
            if init_dynamics.get('rho', None) is not None:
                rho = init_dynamics['rho'].to(self.device)
            if init_dynamics.get('psp_trace', None) is not None:
                psp_trace = init_dynamics['psp_trace'].to(self.device)
            if self.use_std and init_dynamics.get('x_std', None) is not None:
                x_std = init_dynamics['x_std'].to(self.device)
            if getattr(self, '_carry_md_state', False) and x_md_pv is not None:
                # [DBS-CARRY 2026-10-01] MD presynaptic STP state carried across chained trials (default OFF).
                for _k in ('x_md_pv', 'u_md_vip', 'x_md_vip'):
                    if init_dynamics.get(_k, None) is None:
                        raise ValueError('[DBS-CARRY] _carry_md_state set but init_dynamics lacks %s' % _k)
                x_md_pv = init_dynamics['x_md_pv'].to(self.device).clone()
                u_md_vip = init_dynamics['u_md_vip'].to(self.device).clone()
                x_md_vip = init_dynamics['x_md_vip'].to(self.device).clone()
                if x_md_pv.shape[0] != B:
                    raise ValueError('[DBS-CARRY] STP batch %d != B=%d' % (x_md_pv.shape[0], B))

        # Phase-gated readout: per-bin PSP traces for temporal multiplexing
        _phase_gated_readout = getattr(self, 'phase_gated_readout', False)
        if _phase_gated_readout:
            _pgr_n_bins = self.m_phase_bins
            psp_per_bin = torch.zeros(_pgr_n_bins, B, self.n_total, device=self.device)
            _pgr_batch_arange = torch.arange(B, device=self.device)
            self._phase_readout_states = []  # Collect per-frame readout states
        else:
            psp_per_bin = None
            _pgr_n_bins = 0

        # LFP proxy accumulation for DBS closed-loop controller
        # Gated behind _dbs_fn — zero cost when DBS inactive
        _dbs_active = getattr(self, '_dbs_protocol', None) is not None
        _md_inh_fn = getattr(self, '_dbs_md_inhibition', None)
        if _md_inh_fn is not None and (not callable(_md_inh_fn) or self.training or self.n_md <= 0):
            raise ValueError('_dbs_md_inhibition requires a callable, eval mode and MD cells')
        _lfp_md_frame_accum = []  # Collects per-frame mean MD synaptic current

        # Per-substep LFP storage for frequency dissection (Study 2)
        _store_substep_lfp = getattr(self, '_store_substep_lfp', False)
        _lfp_substep_accum = []  # Collects per-substep MD input current for spectral analysis

        # Eligibility trace state (per-trial, reset each forward pass)
        if self.use_eligibility:
            z_pre = torch.zeros(B, self.n_total, device=self.device)  # Pre-synaptic trace
            # Accumulated eligibility over the trial (applied after forward pass)
            # Shape: [n_total, n_total] — same as weight_hh
            self._elig_accumulated = torch.zeros(self.n_total, self.n_total, device=self.device)
        else:
            z_pre = None

        # State collector (match EIRNN: includes initial state)
        # Store PSP trace (or raw spikes for LI) as "state" for compatibility
        state_collector = [init_state]

        # Optional: High-resolution spike collector for visualization
        # Shape: [T*substeps, B, n_total] - 2ms resolution
        spike_collector = [] if self.save_spike_trains else None

        # Per-frame phase-bin logging for M-gating diagnostics (Tasks #13-18)
        # Stores [T, B] bin indices + [T, B] raw theta for segment-phase alignment
        _phase_bin_collector = [] if self.use_m_gating else None
        _phase_theta_collector = [] if self.use_m_gating else None

        # CRITICAL FIX: Frame-level spike counts for FR regularization
        # Sum spikes across substeps for each frame → [T, B, n_total]
        spike_counts_collector = []

        # Cache frequently-accessed attributes as locals (avoids dict/attr lookup 1020× per trial)
        _use_cell_types = self.use_cell_types
        _use_std = self.use_std
        _use_ou_current = self.use_ou_current
        _use_l_gating = self.use_l_gating
        _use_m_gating = self.use_m_gating
        _n_pfc = self.n_pfc
        _n_md = self.n_md
        _n_total = self.n_total
        _substeps = self.substeps_per_frame
        _save_spikes = self.save_spike_trains
        _direct_readout = self.direct_readout
        _use_li_readout = self.use_li_readout
        _dt = self.dt
        _v_th_scalar = self.v_th
        _v_rest = self.v_rest
        # reset_off (eval-only spike-only control, DEFAULT OFF): when True, do NOT reset
        # v to v_rest after a spike (leave v unchanged). Isolates the reset-driven
        # decorrelation contribution. Default False reproduces standard LIF reset exactly.
        _reset_off = bool(self.hp.get('reset_off', False))
        # [RATE-TWIN 2026-06-19] eval-only continuous-rate null (DEFAULT OFF). When True the
        # spike+threshold+reset block is replaced by a smooth rate r = act(alpha*(v - v_th)); no
        # reset, no refractory, no spike-driven SFA/STD. Everything else (membrane leak, L-gain
        # additive/mult coupling, W_rec recurrence, MD pathway, 56 ms loop-delay ring, PSP readout)
        # is byte-identical and uses the SAME trained weights. This is the rate null for the FIG2
        # operator-interaction grid and the theta-gamma PAC analyses. act default 'sigmoid' is the
        # magnitude-matched expected-spike-probability (mean-field reduction of this LIF net, bounded
        # [0,1] like a binary spike); 'softplus' selectable but saturates at this model's v_th scale.
        _rate_twin = bool(self.hp.get('rate_twin', False))
        _rate_twin_act = str(self.hp.get('rate_twin_act', 'sigmoid'))
        # [RATE-TWIN] activation steepness beta in act(beta*(v - v_th)). Small (~5-20) = genuinely
        # graded rate code; large (~200+) = near-binary (effectively a spike). Swept to measure the
        # rate->spike transition; the rate null uses a graded beta.
        _rate_twin_beta = float(self.hp.get('rate_twin_beta', 100.0))
        _alpha_surrogate = self.alpha_surrogate
        _beta_sfa = self.beta_sfa
        _sfa_mask = self.sfa_mask
        _decay_sfa = self.decay_sfa
        _R = self.R
        _alpha_mem = self.alpha_mem
        _alpha_mem_het = self.alpha_mem_heterogeneous
        _v_th_het = self.v_th_heterogeneous
        _rand_voltage_std = self.rand_voltage_std
        _weight_hh = self.weight_hh
        if self.use_eligibility and hasattr(self, 'weight_hh_fast'):
            _weight_hh = self.weight_hh + self.weight_hh_fast
        _weight_ih = self.weight_ih
        _input_gain = self.input_gain
        _tbptt_window = self.tbptt_window
        if _use_cell_types:
            _e_idx = self.idx['E']
            _pv_idx = self.idx['PV']
            _som_idx = self.idx['SOM']
            _vip_idx = self.idx['VIP']
            _alpha_syn_ex = self.alpha_syn_ex
            _alpha_syn_pv = self.alpha_syn_pv
            _alpha_syn_som = self.alpha_syn_som
            _alpha_syn_vip = self.alpha_syn_vip
            # ROUTE 1: fast pathway-specific streams (None unless flag-enabled -> default-off)
            _alpha_e_to_pv_fast = getattr(self, 'alpha_syn_e_to_pv_fast', None)
            _alpha_pv_to_e_fast = getattr(self, 'alpha_syn_pv_to_e_fast', None)
            _r1_active = (_alpha_e_to_pv_fast is not None) or (_alpha_pv_to_e_fast is not None)
            _r1_fix = bool(getattr(self, 'route1_fix', False))   # read-only in the substep closure below
            if _r1_active:
                _r1_e_lo = self._r1_e_lo; _r1_e_hi = self._r1_e_hi
                _r1_pv_lo = self._r1_pv_lo; _r1_pv_hi = self._r1_pv_hi
                # weight_hh is [post, pre]: i_rec = spikes @ weight_hh.t().
                # E->PV block = rows PV, cols E. PV->E block = rows E, cols PV.
                _W_pv_from_e = _weight_hh[_r1_pv_lo:_r1_pv_hi, _r1_e_lo:_r1_e_hi]
                _W_e_from_pv = _weight_hh[_r1_e_lo:_r1_e_hi, _r1_pv_lo:_r1_pv_hi]
            _ou_boost_E = getattr(self, 'ou_boost_E', 1.0)
            _ou_boost_PV = getattr(self, 'ou_boost_PV', 1.0)
            _ou_boost_SOM = getattr(self, 'ou_boost_SOM', 1.0)
            _ou_boost_VIP = getattr(self, 'ou_boost_VIP', 1.0)
            _pfc_ou_boost = getattr(self, 'pfc_ou_boost', 4.0)
            _md_ou_boost = getattr(self, 'md_ou_boost', 10.0) if _n_md > 0 else 0
        else:
            _alpha_syn_ex = self.alpha_syn_ex
            _alpha_syn_ih = self.alpha_syn_ih
            _n_e = self.n_e
            _n_rnn = self.n_rnn
        if _use_std and _use_cell_types:
            _decay_std = self.decay_std
            _U_std = self.U_std
        # MD STP locals
        _use_md_stp = getattr(self, 'use_md_stp', False) and _n_md > 0
        if _use_md_stp:
            _U_md_pv = self.U_md_pv
            _decay_d_md_pv = self.decay_d_md_pv
            _U_md_vip = self.U_md_vip
            _decay_f_md_vip = self.decay_f_md_vip
            _decay_d_md_vip = self.decay_d_md_vip
            _n_md1 = getattr(self, 'n_md1', _n_md // 2)
            _md1_lo_idx = self.n_rnn  # global indices
            _md1_hi_idx = self.n_rnn + _n_md1
            _md2_lo_idx = _md1_hi_idx
            _md2_hi_idx = self.n_rnn + _n_md
        # [MD-OUTPUT-KAPPA] per-forward setup. md_output_kappa == 0 (default) -> _mdk_on False and nothing below runs.
        _mdk_probe = getattr(self, '_mdk_probe', None)            # copy-only test probe (a list), default None
        _mdk_probe_full = int(getattr(self, '_mdk_probe_full', 20))
        _mdk_tr = 0.0
        _mdk_on = getattr(self, 'md_output_kappa', 0.0) > 0.0 and _n_md > 0
        self._mdk_fb = None
        self._mdk_fwd = _mdk_on
        if _mdk_on:
            if not self._mdk_checked:
                self._mdk_validate()
            _mdk_gate = bool(self._mdk_gate)
            _mdk_kap = float(self.md_output_kappa)
            _mdk_w0, _mdk_w1 = self.md_output_kappa_win
            self._mdk_alpha = float(alpha_psp)                     # same filter as psp_trace: rho <- (1 - a) rho + s
            self._mdk_carry0 = float(self._mdk_carry_end) if init_dynamics is not None else 0.0   # chained trial carry
            _mdk_n1 = getattr(self, 'n_md1', _n_md // 2)
            _mdk_mask = torch.zeros(1, _n_md, device=self.device)
            if self.md_output_kappa_pops in ('all_md', 'md1'):
                _mdk_mask[:, :_mdk_n1] = 1.0
            if self.md_output_kappa_pops in ('all_md', 'md2'):
                _mdk_mask[:, _mdk_n1:] = 1.0
            _mdk_pre = (self.md_output_kappa_stp == 'pre') and _use_md_stp
        # [TRN] cached locals (only when the loop is on AND cell types exist -> _e_idx is defined).
        _use_trn = getattr(self, 'use_trn', False) and _n_md > 0 and _use_cell_types
        if _use_trn:
            _trn_input_gain = self.trn_input_gain
            _trn_ou_boost = self.trn_ou_boost
            _alpha_trn_gaba = self.alpha_trn_gaba
            _trn_IT_gain = self.trn_g_T * self.trn_burst_amp   # effective T-type gain (g_T * burst_amp)
            _trn_E_Ca = self.trn_E_Ca
            _trn_V_h = self.trn_V_h
            _alpha_h_plus = self.alpha_h_plus
            _alpha_h_minus = self.alpha_h_minus
            _trn_h_beta = self.trn_h_surro_beta
            _W_pfc_to_trn = self.W_pfc_to_trn
            _W_trn_to_md = self.W_trn_to_md
            _n_trn = self.n_trn
            _n_md1_trn = getattr(self, 'n_md1', _n_md // 2)
            _trn_adapt_b = getattr(self, 'trn_adapt_b', 0.0)     # TRN spike-freq adaptation -> bursty volleys
            _alpha_trn_w = getattr(self, 'alpha_trn_w', 0.0133)
            _md_ih_g = getattr(self, 'md_ih_g', 0.0)             # MD I_h sag current (0 = off)
            _md_ih_Eh = getattr(self, 'md_ih_Eh', 0.030)
            _md_ih_Vhalf = getattr(self, 'md_ih_Vhalf', -0.005)
            _md_ih_k = getattr(self, 'md_ih_k', 0.008)
            _alpha_ih_z = getattr(self, 'alpha_ih_z', 0.004)
            _md_burst_reset = _trn_V_h + getattr(self, 'md_burst_reset_eps', 0.003)
            _trn_E_gaba = getattr(self, 'trn_E_gaba', -0.025)    # conductance GABA_A reversal (floor)
            _trn_gaba_gmax = getattr(self, 'trn_gaba_gmax', 1.5) # cap on TRN->MD conductance
        # Excitability modulation locals
        _m_excitability = getattr(self, 'm_excitability', False)
        _m_excit_scale = getattr(self, 'm_excit_scale', 0.005)
        # Transient ablation: eval-only epoch-specific cell-type weakening (Study 2)
        # Format: (start_frame, end_frame, cell_type_indices, gain)
        _transient_abl = getattr(self, '_transient_ablation', None)

        # Initialize spikes before loop (needed as function arg for frame 0)
        spikes = torch.zeros(B, _n_total, device=self.device)

        # [MD-DECOMP 2026-09-14] EVAL-ONLY, DEFAULT-OFF (train.py --store_md_current_decomp sets self._store_md_decomp).
        # Splits the current INTO the MD cells by SOURCE, per substep: PFC-E, PFC-PV, PFC-SOM, PFC-VIP, MD-internal
        # (recurrent terms, recomputed from the SAME presynaptic vector and weights that produced i_rec, see
        # _compute_gated_recurrence), the external input term (i_input/substeps, already carrying md_input_gain),
        # the baseline OU term, and the total recurrent MD-row current as it was actually used (rec_total).
        # rec_total minus the five recurrent sources = the MD-row overrides (ct_delay / ungated recompute), reported
        # as a residual, never hidden. Answers "how much of MD firing is cortically driven" on any checkpoint
        # (paper_workspace/_PAPER_PLAN_20260914.md section 10.3 row 2). No effect on any other path.
        _store_mdd = bool(getattr(self, '_store_md_decomp', False)) and _n_md > 0
        _mdd = None
        _mdd_cell = None
        _mdd_sub_idx = [0]
        if _store_mdd:
            _mdd_keys = ('E', 'PV', 'SOM', 'VIP', 'MD', 'input', 'baseline', 'rec_total')
            _mdd = {k: torch.zeros(T * _substeps, B, device=self.device) for k in _mdd_keys}
            _mdd_cell = {k: torch.zeros(B, _n_md, device=self.device) for k in _mdd_keys}
            self._mdd_pre = None
            self._mdd_w = None
            if not getattr(self, '_mdd_printed', False):
                self._mdd_printed = True
                print('[MD-DECOMP] active: storing the current into %d MD cells split by source, per substep' % _n_md)

        # PFC+MD LFP proxy collection for scale-frequency analysis (gated: zero cost during training)
        _store_lfp_pfc = getattr(self, '_store_lfp_pfc', False)
        _lfp_pfc_tensor = None
        _lfp_pv_tensor = None
        _lfp_som_tensor = None
        _lfp_vip_tensor = None
        _lfp_md1_tensor = None
        _lfp_md2_tensor = None
        _lfp_sub_idx = [0]
        _n_md1_lfp = 0
        if _store_lfp_pfc and _use_cell_types:
            _lfp_pfc_tensor = torch.zeros(T * _substeps, B, device=self.device)
            _lfp_pv_tensor = torch.zeros(T * _substeps, B, device=self.device)
            _lfp_som_tensor = torch.zeros(T * _substeps, B, device=self.device)
            _lfp_vip_tensor = torch.zeros(T * _substeps, B, device=self.device)
            if _n_md > 0:
                _n_md1_lfp = getattr(self, 'n_md1', _n_md // 2)
                _lfp_md1_tensor = torch.zeros(T * _substeps, B, device=self.device)
                _lfp_md2_tensor = torch.zeros(T * _substeps, B, device=self.device)

        # Gradient checkpointing: trade ~30% more compute for ~10x less activation memory.
        # Wraps each frame's substep computation so intermediates are recomputed during backward.
        _grad_ckpt = self.gradient_checkpointing and self.training
        if _grad_ckpt and _save_spikes:
            print("[WARN] Gradient checkpointing disables per-substep spike recording")
            _save_spikes = False
            spike_collector = None
        # [TRN] the TRN LIF state (_trn_v/_trn_isyn/_trn_rho) is a self-attribute mutated in-place per
        # substep; under checkpoint recompute it would hold the wrong (final) value. h_gate/trn_gaba
        # ARE threaded (ckpt-safe), but the LIF state is not, so disable ckpt when the TRN loop is on.
        # No effect on the canonical config (gradient_checkpointing defaults OFF).
        if _grad_ckpt and _use_trn:
            print("[TRN][WARN] gradient_checkpointing incompatible with self-attr TRN LIF state; disabling for this run")
            _grad_ckpt = False

        # [BETA-OBJ substep, default OFF] gradient-carrying E-population spike rate at SUBSTEP
        # resolution (fs = 1/dt ~ 500 Hz) so the beta training objective in train.py targets the
        # true ~19 Hz PING beta, not the 50 Hz frame-rate proxy (Nyquist 25 Hz). Same list-append
        # collector idiom as spike_collector / _lfp_md_frame_accum; disabled under grad ckpt (would
        # double-append on recompute) -> falls back to the frame-level objective. Zero cost when off.
        _beta_capture = getattr(self, '_beta_capture', False) and _use_cell_types
        if _beta_capture and _grad_ckpt:
            print("[WARN] beta_loss_substep incompatible with gradient checkpointing; "
                  "falling back to frame-level beta objective")
            _beta_capture = False
        _beta_e_accum = []

        # --- Frame computation function (closure captures all cached locals) ---
        # When gradient checkpointing is enabled, this is wrapped in
        # torch.utils.checkpoint.checkpoint to drop substep-level activations.
        def _compute_frame_substeps(v, i_syn, sfa, rho, psp_trace, spikes,
                                    x_std, psp_per_bin, z_pre, i_input,
                                    x_md_pv, u_md_vip, x_md_vip, i_syn_fast,
                                    h_gate, trn_gaba):
            # Clone tensors mutated in-place via index assignment
            # (required for torch.utils.checkpoint use_reentrant=False)
            i_syn = i_syn.clone()
            if i_syn_fast is not None:
                i_syn_fast = i_syn_fast.clone()
            if x_std is not None:
                x_std = x_std.clone()
            if psp_per_bin is not None:
                psp_per_bin = psp_per_bin.clone()
            if x_md_pv is not None:
                x_md_pv = x_md_pv.clone()
            if u_md_vip is not None:
                u_md_vip = u_md_vip.clone()
            if x_md_vip is not None:
                x_md_vip = x_md_vip.clone()

            frame_spike_count = torch.zeros(B, _n_total, device=v.device)

            # Substep loop (10 × 2ms = 20ms)
            for substep in range(_substeps):
                # Stochastic baseline current (OU process - detached) - if enabled
                # PATCH 3: OU baseline with optional annealing for cell-type model
                # FIX (Dec 12, 2025): Enable OU baseline by default for cell-type models!
                # Previous ou_anneal=0.0 default caused PFC activity collapse (10Hz → 1Hz)
                # and 92% silent neurons by step 1000. MD cannot gate without sustained baseline.
                # Zhang/Chen rate model implicitly assumes neurons are near-threshold; OU
                # is the spiking analog of bias+noise that keeps neurons excitable.
                i_baseline = 0.0
                if _use_ou_current:
                    if _use_cell_types:
                        ou_anneal = getattr(self, 'ou_anneal', 1.0)
                        if ou_anneal > 0.0:
                            i_baseline_raw = self.ou_current.step()  # [B, n_total]
                            i_baseline = ou_anneal * i_baseline_raw * _pfc_ou_boost

                            # Cell-type-specific boosts (cached locals)
                            i_baseline[:, _e_idx] = i_baseline[:, _e_idx] * _ou_boost_E
                            i_baseline[:, _pv_idx] = i_baseline[:, _pv_idx] * _ou_boost_PV
                            i_baseline[:, _som_idx] = i_baseline[:, _som_idx] * _ou_boost_SOM
                            i_baseline[:, _vip_idx] = i_baseline[:, _vip_idx] * _ou_boost_VIP

                            # MD boost
                            if _n_md > 0:
                                i_baseline[:, _n_pfc:] = i_baseline[:, _n_pfc:] * _md_ou_boost

                            # Homeostatic offset
                            if self.homeostatic_controller is not None:
                                mu_offset_E = getattr(self, 'mu_offset_E', 0.0)
                                i_baseline[:, _e_idx] = i_baseline[:, _e_idx] + mu_offset_E

                            # DEBUG: Print once with actual values (per cell type)
                            if t == 0 and substep == 0 and not hasattr(self, '_celltype_ou_printed'):
                                print(f"[DEBUG] Cell-type OU boosts applied:")
                                print(f"  Base pfc_ou_boost={_pfc_ou_boost:.1f}")
                                print(f"  E:   {_ou_boost_E:.2f}x → total {_pfc_ou_boost*_ou_boost_E:.2f}x, mean i_baseline={i_baseline[:, _e_idx].mean().item():.5f}")
                                print(f"  PV:  {_ou_boost_PV:.2f}x → total {_pfc_ou_boost*_ou_boost_PV:.2f}x, mean i_baseline={i_baseline[:, _pv_idx].mean().item():.5f}")
                                print(f"  SOM: {_ou_boost_SOM:.2f}x → total {_pfc_ou_boost*_ou_boost_SOM:.2f}x, mean i_baseline={i_baseline[:, _som_idx].mean().item():.5f}")
                                print(f"  VIP: {_ou_boost_VIP:.2f}x → total {_pfc_ou_boost*_ou_boost_VIP:.2f}x, mean i_baseline={i_baseline[:, _vip_idx].mean().item():.5f}")
                                if _n_md > 0:
                                    print(f"  MD:  {_md_ou_boost:.1f}x → total {_pfc_ou_boost*_md_ou_boost:.1f}x, mean i_baseline={i_baseline[:, _n_pfc:].mean().item():.5f}")
                                self._celltype_ou_printed = True
                        # else: i_baseline stays 0.0 (OU disabled)
                    else:
                        # Baseline model: keep OU always enabled (critical for WM!)
                        i_baseline = self.ou_current.step()

                # MD STP: pre-multiply MD spikes by their depression/facilitation factor BEFORE
                # any downstream recurrence path. Default off → spikes_for_rec = spikes unchanged.
                if _use_md_stp:
                    spikes_for_rec = spikes.clone()
                    spikes_for_rec[:, _md1_lo_idx:_md1_hi_idx] = (
                        spikes[:, _md1_lo_idx:_md1_hi_idx] * x_md_pv
                    )
                    spikes_for_rec[:, _md2_lo_idx:_md2_hi_idx] = (
                        spikes[:, _md2_lo_idx:_md2_hi_idx] * u_md_vip * x_md_vip
                    )
                else:
                    spikes_for_rec = spikes

                # [TRN] S1-S4: PFC-E -> TRN -> MD IPSC. Reads spikes[:, _e_idx] (the PREVIOUS substep's
                # E spikes = a natural ~2 ms corticothalamic lag). Integrate the TRN LIF, emit TRN
                # spikes, update the fast GABA_A IPSC (trn_gaba, threaded) that inhibits MD at the
                # i_syn_md step below. No-op when the loop is off.
                if _use_trn:
                    if self._trn_v is None or self._trn_v.shape[0] != B:
                        self._trn_v = torch.rand(B, _n_trn, device=v.device) * _v_th_scalar
                        self._trn_isyn = torch.zeros(B, _n_trn, device=v.device)
                        self._trn_rho = torch.zeros(B, _n_trn, device=v.device)
                        self._trn_w = torch.zeros(B, _n_trn, device=v.device)
                    # S1: PFC-E drive (prev-substep spikes) + LOW tonic bias (sets the quiescent floor)
                    _i_trn = torch.matmul(spikes[:, _e_idx], _W_pfc_to_trn.t()) * _trn_input_gain + _trn_ou_boost
                    # S2: TRN LIF integrate. Adaptation w subtracts from drive -> bursty volleys+pauses.
                    self._trn_isyn = (1 - _alpha_syn_ex) * self._trn_isyn + _i_trn
                    _trn_drive = self._trn_isyn - self._trn_w
                    _trn_v_new = (1 - _alpha_mem) * self._trn_v + _alpha_mem * (_trn_drive * _R)
                    if _rand_voltage_std > 0:
                        _trn_v_new = _trn_v_new + _rand_voltage_std * torch.randn_like(_trn_v_new)
                    # S3: TRN spikes (SuperSpike + refractory) + reset to v_rest
                    _trn_refr = (self._trn_rho <= 0).float()
                    _trn_spk = SuperSpike.apply(_trn_v_new, _v_th_scalar, _alpha_surrogate) * _trn_refr
                    self._trn_v = _trn_v_new * (1 - _trn_spk)
                    self._trn_rho = torch.where(_trn_spk > 0.5, torch.full_like(self._trn_rho, 3.0),
                                                torch.clamp(self._trn_rho - 1.0, min=0.0))
                    # adaptation: increment on spike, decay slowly (-> volley builds w -> pause -> refire)
                    self._trn_w = (1 - _alpha_trn_w) * self._trn_w + _trn_adapt_b * _trn_spk
                    # S4: TRN -> MD fast GABA_A IPSC (inhibitory; W_trn_to_md <= 0 via Dale). Threaded
                    # trn_gaba is added to i_syn_md below (a separate fast ~10 ms stream, like ROUTE-1).
                    # S4: TRN -> MD CONDUCTANCE (GABA_A). trn_gaba is now a >=0 conductance (capped), applied
                    # at the membrane as g*(E_gaba - v) so MD floors at E_gaba (cannot over-clamp). W_trn_to_md
                    # is Dale-negative -> use its magnitude for the (positive) conductance increment.
                    _g_inc = torch.matmul(_trn_spk, (-_W_trn_to_md).t())   # [B, n_md], >= 0
                    trn_gaba = torch.clamp((1 - _alpha_trn_gaba) * trn_gaba + _g_inc, 0.0, _trn_gaba_gmax)
                    if getattr(self, '_trn_diag', False):
                        with torch.no_grad():
                            _ss = _trn_spk.sum()
                            self._trn_spk_sum = _ss if self._trn_spk_sum is None else self._trn_spk_sum + _ss

                # [MD-OUTPUT-KAPPA] k = substep index within this trial (same convention as the DBS/surrogate hooks).
                if _mdk_on:
                    _mdk_k = t * _substeps + substep
                    _mdk_tr = self._mdk_trace(_mdk_k, _mdk_gate)
                    self._mdk_fb = (_mdk_mask * _mdk_tr) if _mdk_tr != 0.0 else None
                    _mdk_live = _mdk_gate and (_mdk_w0 <= _mdk_k < _mdk_w1)
                # Recurrent current (from RAW SPIKES to match SRNN-2AFC!)
                # L×M GATING BRANCH: Use gated recurrence if either L or M gating is enabled
                if _use_l_gating or _use_m_gating:
                    i_rec = self._compute_gated_recurrence(
                        spikes_for_rec, psp_trace, v,
                        x_std=x_std if (_use_std and _use_cell_types) else None
                    )
                # SHORT-TERM DEPRESSION: Modulate E neuron spikes by synaptic resources
                elif _use_std and _use_cell_types:
                    # No clone needed: x_std is 1.0 for non-E neurons, so spikes * x_std works directly
                    effective_spikes = spikes_for_rec * x_std
                    i_rec = torch.matmul(effective_spikes, _weight_hh.t())
                else:
                    i_rec = torch.matmul(spikes_for_rec, _weight_hh.t())
                if _mdk_on and _mdk_live:
                    # [MD-OUTPUT-KAPPA] Eq (17) W_MD->PFC kappa: the SAME weights the matmul above used (w_eff stashed by
                    # _compute_gated_recurrence, else _weight_hh), MD columns, PFC rows. stp='pre': kappa is an extra spike
                    # rate, so it carries the synapse's current STP efficacy exactly as MD's own spikes did this substep
                    # (spikes_for_rec); it does NOT deplete the resources. stp='post': kappa added to the post-STP signal.
                    _mdk_pv = _mdk_mask * _mdk_kap
                    if _mdk_pre:
                        _mdk_pv = _mdk_pv * torch.cat([x_md_pv, u_md_vip * x_md_vip], dim=1)
                    _mdk_W = self._mdk_w_last if (_use_l_gating or _use_m_gating) else _weight_hh
                    _mdk_i = torch.matmul(_mdk_pv, _mdk_W[:_n_pfc, _n_pfc:].t())             # [1 or B, n_pfc]
                    i_rec = torch.cat([i_rec[:, :_n_pfc] + _mdk_i, i_rec[:, _n_pfc:]], dim=1)   # MD rows passed through
                    if not self._mdk_live_printed:
                        self._mdk_live_printed = True
                        with torch.no_grad():
                            _mi = _mdk_i.expand(i_rec.shape[0], -1)
                            print('[MD-OUTPUT-KAPPA LIVE] first live substep k=%d: mean kappa current E %.3e | PV %.3e | '
                                  'SOM %.3e | VIP %.3e | kappa MD-trace %.4f | MD rows +0 (not written)'
                                  % (_mdk_k, float(_mi[:, _e_idx].mean()), float(_mi[:, _pv_idx].mean()),
                                     float(_mi[:, _som_idx].mean()), float(_mi[:, _vip_idx].mean()), _mdk_tr))

                # [MD-DECOMP] non-gated branches: the presynaptic vector and weights that produced i_rec.
                if _store_mdd and not (_use_l_gating or _use_m_gating):
                    self._mdd_pre = effective_spikes if (_use_std and _use_cell_types) else spikes_for_rec
                    self._mdd_w = _weight_hh

                # Total input current
                i_total = (i_input / _substeps + i_rec + i_baseline)
                # [MD-DECOMP] per-source current into the MD rows (no_grad; eval-only; default-off).
                if _store_mdd and getattr(self, '_mdd_pre', None) is not None:
                    with torch.no_grad():
                        _p = self._mdd_pre
                        _wmd = self._mdd_w[_n_pfc:, :]                      # MD post-rows [n_md, n_total]
                        _k = _mdd_sub_idx[0]
                        if _k < _mdd['E'].shape[0]:
                            if _use_cell_types:
                                for _nm, _ix in (('E', _e_idx), ('PV', _pv_idx), ('SOM', _som_idx), ('VIP', _vip_idx)):
                                    _c = torch.matmul(_p[:, _ix], _wmd[:, _ix].t())   # [B, n_md]
                                    _mdd[_nm][_k] = _c.mean(dim=-1)
                                    _mdd_cell[_nm] += _c
                            _c = torch.matmul(_p[:, _n_pfc:], _wmd[:, _n_pfc:].t())
                            _mdd['MD'][_k] = _c.mean(dim=-1)
                            _mdd_cell['MD'] += _c
                            _c = i_input[:, _n_pfc:] / _substeps
                            _mdd['input'][_k] = _c.mean(dim=-1)
                            _mdd_cell['input'] += _c
                            if torch.is_tensor(i_baseline) and i_baseline.dim() == 2:
                                _c = i_baseline[:, _n_pfc:]
                                _mdd['baseline'][_k] = _c.mean(dim=-1)
                                _mdd_cell['baseline'] += _c
                            _c = i_rec[:, _n_pfc:]
                            _mdd['rec_total'][_k] = _c.mean(dim=-1)
                            _mdd_cell['rec_total'] += _c
                        _mdd_sub_idx[0] += 1


                # Positive control: sinusoidal drive to PV neurons (toggleable)
                if self.pv_osc_drive and _use_cell_types:
                    t_abs = (t * _substeps + substep) * _dt
                    pv_drive = self.pv_osc_amp * math.sin(2 * math.pi * self.pv_osc_freq * t_abs)
                    i_total[:, _pv_idx] = i_total[:, _pv_idx] + pv_drive

                # DBS current injection (Stage C: control Jacobian)
                # _dbs_protocol is a callable(frame_idx, substep_idx) -> current tensor or scalar
                # Scalar: legacy MD-only injection. Tensor sized [1,n_total]: targeted injection.
                _dbs_fn = getattr(self, '_dbs_protocol', None)
                if _dbs_fn is not None:
                    dbs_i = _dbs_fn(t, substep)
                    if dbs_i is not None:
                        if isinstance(dbs_i, (int, float)):
                            if _n_md > 0:
                                i_total[:, _n_pfc:] = i_total[:, _n_pfc:] + dbs_i
                        else:
                            dbs_i = dbs_i.to(i_total.device)
                            if dbs_i.shape[-1] == i_total.shape[-1]:
                                i_total = i_total + dbs_i
                            elif _n_md > 0:
                                i_total[:, _n_pfc:] = i_total[:, _n_pfc:] + dbs_i

                # Disease perturbation injection (P3 burst_dampen, P4 md_noise).
                # See scripts/OUTPUT/dbs_extension/disease_perturbations.py.
                # Hook signature: fn(model, frame_idx, substep_idx, md_spikes_prev) -> Tensor[B, n_md] or None.
                _disease_fn = getattr(self, '_disease_perturbation', None)
                if _disease_fn is not None and _n_md > 0:
                    _md_prev = spikes[:, _n_pfc:] if spikes is not None else None
                    disease_i = _disease_fn(self, t, substep, _md_prev)
                    if disease_i is not None:
                        disease_i = disease_i.to(i_total.device)
                        i_total[:, _n_pfc:] = i_total[:, _n_pfc:] + disease_i

                # Per-substep LFP storage for frequency dissection (Study 2)
                if _store_substep_lfp and _n_md > 0:
                    _lfp_substep_accum.append(i_total[:, _n_pfc:].mean(dim=-1).detach())

                _fe_deliver = None   # [ROUTE1-FIX] fast E stream delivered to the membrane, never stored in the slow state
                # Synaptic dynamics: di/dt = -i/τ_syn + I_total
                if _use_cell_types:
                    # Cell-type-specific time constants (cached indices)
                    i_syn_e = i_syn[:, _e_idx]
                    i_syn_pv = i_syn[:, _pv_idx]
                    i_syn_som = i_syn[:, _som_idx]
                    i_syn_vip = i_syn[:, _vip_idx]

                    i_total_e = i_total[:, _e_idx]
                    i_total_pv = i_total[:, _pv_idx]
                    i_total_som = i_total[:, _som_idx]
                    i_total_vip = i_total[:, _vip_idx]

                    # ===== ROUTE 1: split fast pathway-specific streams out of the slow pool =====
                    # Default-off: _r1_active False -> i_e_to_pv / i_pv_to_e terms are zero and
                    # the slow filters below are byte-identical to baseline.
                    _i_e_to_pv = 0.0   # E->PV recurrent current routed to the FAST PV stream
                    _i_pv_to_e = 0.0   # PV->E recurrent current routed to the FAST E stream
                    _dedup_e = 0.0     # [ROUTE1-FIX] term subtracted from the slow E pool (legacy: the delayed raw current)
                    if _r1_active:
                        # Presynaptic E drive exactly as the recurrence saw it (STD on E if active).
                        if _use_std and _use_cell_types and x_std is not None:
                            _e_pre = spikes_for_rec[:, _r1_e_lo:_r1_e_hi] * x_std[:, _r1_e_lo:_r1_e_hi]
                        else:
                            _e_pre = spikes_for_rec[:, _r1_e_lo:_r1_e_hi]
                        if _alpha_e_to_pv_fast is not None:
                            # E -> PV current (raw recurrent block); subtract from slow PV pool below.
                            _i_e_to_pv = torch.matmul(_e_pre, _W_pv_from_e.t())  # [B, n_pv]
                        if _alpha_pv_to_e_fast is not None:
                            # PV -> E current (PV has no STD: x_std==1 for non-E).
                            _pv_pre = spikes_for_rec[:, _r1_pv_lo:_r1_pv_hi]
                            _i_pv_to_e = torch.matmul(_pv_pre, _W_e_from_pv.t())  # [B, n_e]
                            # STAGE-0 PING: load-bearing conduction delay on the PV->E fast limb
                            # (no-op when e_pv_loop_delay==0). Makes the reciprocal E<->PV coupling
                            # non-instantaneous so it can ring instead of collapsing to an FFI clamp.
                            # [ROUTE1-FIX] i_total_e carries the GATED product g_post[E] x raw x g_pre[PV] (from
                            # _compute_gated_recurrence); the legacy code subtracts the raw one. _g_tied is the
                            # non-detached gate of THIS substep (None on non-gated paths -> legacy behaviour).
                            _g_r1 = getattr(self, '_g_tied', None) if _r1_fix else None
                            if _g_r1 is not None and getattr(self, 'gain_ee_only', False):
                                # gain_ee_only: PV->E fast stream ungained, but keep the ROUTE1-FIX same-step de-dup (unit gain, not the
                                # legacy branch, whose de-dup uses the DELAYED current and double-counts when e_pv_loop_delay > 0).
                                _g_r1 = torch.ones_like(_g_r1)
                            if _g_r1 is not None:
                                _i_pv_to_e_gated = _g_r1[:, _r1_e_lo:_r1_e_hi] * torch.matmul(
                                    _pv_pre * _g_r1[:, _r1_pv_lo:_r1_pv_hi], _W_e_from_pv.t())
                                # DESIGN CHOICE (2026-09-24, Claude's recommendation adopted after the user's choice was not
                                # given; flip ONE line to revert): _dedup_e is what the slow pool is de-duplicated against
                                # (must be what i_total_e carries: the GATED term). _fast_src is what the fast GABA_A stream
                                # carries: _i_pv_to_e_gated puts this synapse under Zhang's L = g g^T like every other
                                # recurrent synapse (chosen); _i_pv_to_e would keep it raw / ungated by MD (ROUTE1 as first
                                # designed). CURRENT_STATUS D.2026-09-23m.
                                _dedup_e = _i_pv_to_e_gated
                                _fast_src = _i_pv_to_e_gated
                                _i_pv_to_e = self._epv_loop_delayed(_fast_src)
                            else:
                                _i_pv_to_e = self._epv_loop_delayed(_i_pv_to_e)
                                _dedup_e = _i_pv_to_e   # legacy: the delayed raw term (byte-identical)
                            _i_pv_to_e = self._epv_loop_delayed(_i_pv_to_e)
                    # Slow streams: PV pool minus its fast E->PV part; E pool minus its fast PV->E part.
                    i_syn_e = (1 - _alpha_syn_ex) * i_syn_e + (i_total_e - _dedup_e)   # [ROUTE1-FIX] see _dedup_e
                    i_syn_pv = (1 - _alpha_syn_pv) * i_syn_pv + (i_total_pv - _i_e_to_pv)
                    i_syn_som = (1 - _alpha_syn_som) * i_syn_som + i_total_som
                    i_syn_vip = (1 - _alpha_syn_vip) * i_syn_vip + i_total_vip
                    # Fast streams (separate accumulator; first-order filter at the fast tau).
                    if _r1_active:
                        if _alpha_e_to_pv_fast is not None:
                            _fpv = i_syn_fast[:, _r1_pv_lo:_r1_pv_hi]
                            _fpv = (1 - _alpha_e_to_pv_fast) * _fpv + _i_e_to_pv
                            i_syn_fast[:, _r1_pv_lo:_r1_pv_hi] = _fpv
                            # PV total = slow(non-E) pool + fast E->PV stream.
                            i_syn_pv = i_syn_pv + _fpv
                        if _alpha_pv_to_e_fast is not None:
                            _fe = i_syn_fast[:, _r1_e_lo:_r1_e_hi]
                            _fe = (1 - _alpha_pv_to_e_fast) * _fe + _i_pv_to_e
                            i_syn_fast[:, _r1_e_lo:_r1_e_hi] = _fe
                            # E total = slow(non-PV) pool + fast PV->E stream.
                            if _r1_fix:
                                _fe_deliver = _fe   # [ROUTE1-FIX] delivered below; the stored slow state stays slow
                            else:
                                i_syn_e = i_syn_e + _fe
                    # ===== END ROUTE 1 split =====

                    if _n_md > 0:
                        i_syn_md = i_syn[:, _n_pfc:]
                        i_total_md = i_total[:, _n_pfc:]
                        i_syn_md = (1 - _alpha_syn_ex) * i_syn_md + i_total_md
                        # [TRN] the TRN->MD GABA_A inhibition is now a CONDUCTANCE applied at the membrane
                        # update below (g*(E_gaba - v)), NOT a current added here -> MD floors at E_gaba.

                    # In-place reassembly (no clone needed — new values already captured above)
                    i_syn[:, _e_idx] = i_syn_e
                    i_syn[:, _pv_idx] = i_syn_pv
                    i_syn[:, _som_idx] = i_syn_som
                    i_syn[:, _vip_idx] = i_syn_vip
                    if _n_md > 0:
                        i_syn[:, _n_pfc:] = i_syn_md
                else:
                    # BASELINE: Generic E/I split with uniform time constants
                    i_syn_e = i_syn[:, :_n_e]
                    i_syn_i = i_syn[:, _n_e:_n_rnn]
                    i_syn_md = i_syn[:, _n_rnn:]

                    i_total_e = i_total[:, :_n_e]
                    i_total_i = i_total[:, _n_e:_n_rnn]
                    i_total_md = i_total[:, _n_rnn:]

                    i_syn_e = (1 - _alpha_syn_ex) * i_syn_e + i_total_e
                    i_syn_i = (1 - _alpha_syn_ih) * i_syn_i + i_total_i
                    i_syn_md = (1 - _alpha_syn_ex) * i_syn_md + i_total_md
                    i_syn = torch.cat([i_syn_e, i_syn_i, i_syn_md], dim=1)

                # [ROUTE1-FIX] membrane + E field proxy see slow + fast; the stored i_syn state stays slow-only.
                _i_syn_mem = i_syn
                if _fe_deliver is not None:
                    _i_syn_mem = i_syn.clone()
                    _i_syn_mem[:, _e_idx] = _i_syn_mem[:, _e_idx] + _fe_deliver
                # PFC+MD LFP proxy: per-cell-type i_syn means (E, PV, SOM, VIP) + per-channel MD
                if _lfp_pfc_tensor is not None:
                    _lfp_pfc_tensor[_lfp_sub_idx[0]] = _i_syn_mem[:, _e_idx].mean(dim=-1).detach()
                    _lfp_pv_tensor[_lfp_sub_idx[0]] = i_syn[:, _pv_idx].mean(dim=-1).detach()
                    _lfp_som_tensor[_lfp_sub_idx[0]] = i_syn[:, _som_idx].mean(dim=-1).detach()
                    _lfp_vip_tensor[_lfp_sub_idx[0]] = i_syn[:, _vip_idx].mean(dim=-1).detach()
                    if _lfp_md1_tensor is not None:
                        _lfp_md1_tensor[_lfp_sub_idx[0]] = i_syn[:, _n_pfc:_n_pfc + _n_md1_lfp].mean(dim=-1).detach()
                        _lfp_md2_tensor[_lfp_sub_idx[0]] = i_syn[:, _n_pfc + _n_md1_lfp:].mean(dim=-1).detach()
                    _lfp_sub_idx[0] += 1

                # [FIX 2026-09-09 D01] DBS extension: feed the SAME two i_syn proxies computed just above
                # to the closed-loop controller (ClosedLoopDBS.feed_lfp / feed_lfp_e). These hooks had NO
                # call site anywhere in the tree, so _lfp_md1_buffer / _lfp_e_buffer never filled and every
                # LFP marker (gamma_pow, pac, icoh) returned NaN => "no dose", indistinguishable from a
                # principled refusal. The block above cannot serve them: it is gated on --store_celltype_lfp.
                # Guarded on _dbs_active so a run without a protocol is byte-identical and costs nothing.
                if _dbs_active and _use_cell_types:
                    _dbs_obj = getattr(self, '_dbs_protocol', None)
                    if _dbs_obj is not None:
                        try:
                            if _n_md > 0 and hasattr(_dbs_obj, 'feed_lfp'):
                                _n_md1_dbs = getattr(self, 'n_md1', _n_md // 2)
                                _dbs_obj.feed_lfp(i_syn[:, _n_pfc:_n_pfc + _n_md1_dbs].mean(dim=-1).detach())
                            if hasattr(_dbs_obj, 'feed_lfp_e'):
                                _dbs_obj.feed_lfp_e(_i_syn_mem[:, _e_idx].mean(dim=-1).detach())
                        except Exception:
                            pass

                # Membrane dynamics: dv/dt = (-v + i_syn * R) / τ_mem
                if _alpha_mem_het is not None:
                    v = (1 - _alpha_mem_het) * v + _alpha_mem_het * (_i_syn_mem * _R)
                else:
                    v = (1 - _alpha_mem) * v + _alpha_mem * (_i_syn_mem * _R)
                # [TRN] conductance GABA_A on MD: i = g*(E_gaba - v). Floors MD at E_gaba (moderate depth,
                # in the arming window); the g-cap keeps it I_h-escapable. Applied post-membrane (both alpha
                # branches) so v_md reflects the IPSP when the h-gate/I_T/I_h read it below. No-op when off.
                if _use_trn:
                    _v_md_inh = v[:, _n_pfc:]
                    _inh_full = torch.zeros_like(v)
                    _inh_full[:, _n_pfc:] = _alpha_mem * trn_gaba * (_trn_E_gaba - _v_md_inh)
                    v = v + _inh_full

                # Independent evoked afferent input; no TRN population, weights or baseline changes.
                if _md_inh_fn is not None:
                    _md_inh_drive = _md_inh_fn(t, substep)
                    if _md_inh_drive is not None:
                        v = self._apply_md_inhibition(v, _md_inh_drive)

                # Random voltage noise
                if _rand_voltage_std > 0:
                    v = v + _rand_voltage_std * torch.randn_like(v)

                # [BAC 2026-07-05, default OFF] Two-compartment plateau AND-gate. Apical V_a slowly integrates
                # the additive arm (rerouted in _compute_gated_recurrence); a Ca plateau injects a
                # burst-driving current into the soma ONLY when V_a is over threshold AND a somatic spike
                # [F5 FIX 2026-07-17] This comment used to say the apical carries "MD2/context". FALSE.
                # W_MD_to_PFC_add carries NO channel mask (md1_mask/md2_mask are applied ONLY to the
                # weight_hh block), and _md_fb_src reads the FULL n_md slice, so the apical is driven
                # by ALL MD, MD1+MD2. As written, BAC routes the MD1/PV channel onto pyramidal apical
                # tufts, which no anatomy supports.
                # [KNOWN, UNFIXED 2026-07-17] The apical is a RATE reader, not a timing reader:
                # add_offset = psp_trace(MD) @ W_MD_to_PFC_add is already a ~10ms PSP (f_c 17.8 Hz),
                # and V_a integrates it at tau_a=40ms (f_c 3.98 Hz). MD SPIKE TIMING ENTERS NOWHERE.
                # The only fast term (bac_bap, tau 3.92ms) reads THIS neuron's OWN somatic spikes.
                # Do NOT cite BAC as a why-spiking / MD-timing mechanism. See CLAUDE.md ban.
                # back-propagated within the coincidence window. Soft (sigmoid) AND so gradients flow and the
                # network can learn to use it. The two arms (additive->apical, mult-gained basal->somatic spike)
                # meet HERE at a genuinely non-separable spiking site (Larkum BAC). No-op when use_bac is off.
                if getattr(self, 'use_bac', False) and getattr(self, '_bac_apical_input', None) is not None:
                    _ai = self._bac_apical_input                                  # [B, n_E]
                    if (self._bac_Va is None or self._bac_Va.shape != _ai.shape
                            or self._bac_Va.device != _ai.device):
                        self._bac_Va = torch.zeros_like(_ai); self._bac_bap = torch.zeros_like(_ai)
                    self._bac_Va = self._bac_a_apical * self._bac_Va + _ai        # slow apical integration
                    _gate_a = torch.sigmoid((self._bac_Va - self.bac_ca_th) / 0.1)   # apical over Ca threshold
                    _gate_b = torch.sigmoid((self._bac_bap - self.bac_bap_th) / 0.1)  # recent somatic spike (backprop)
                    _plateau = _gate_a * _gate_b                                  # soft AND (differentiable)
                    _plat_full = torch.zeros_like(v)
                    _plat_full[:, _e_idx] = self.bac_plateau_amp * _plateau
                    v = v + _plat_full                                            # burst-driving plateau current
                    if getattr(self, '_bac_diag', False):
                        # [PERF 2026-07-15] .item() forces a GPU->CPU sync, so sample every 200
                        # substeps rather than every substep. At that rate torch.quantile on a
                        # [B, n_E] tensor (~100k elems) is affordable, so p90 is a REAL p90 again.
                        # [F4 FIX 2026-07-17] _bac_Va_p90 was computed as .max(). A running mean of
                        # the batch MAX cannot distinguish a live population from one outlier cell,
                        # and the field name asserted a quantile it did not compute.
                        # [F3/T3 FIX 2026-07-17] gate_a mean AND STD. std_t(gate_a) is the criterion
                        # that catches the tonic trap: plateau_frac alone CANNOT separate a real
                        # coincidence gate from a gate stuck OPEN, because plateau_frac is capped by
                        # E sparsity (at FR_E=6Hz, mean gate_b=0.0825, so gate_a=0.5 -> 0.0413 and
                        # gate_a=1.0 -> 0.0825 and BOTH land inside train.py's 0.005-0.8 "healthy"
                        # band, while the SATURATED>0.8 branch is UNREACHABLE at any biological rate).
                        # A gate that is open but constant has std_t ~ 0 and a ZERO mixed partial,
                        # i.e. BAC's only unique contribution does not exist. Fixing Dale flips
                        # gate_a from ~1e-40 to ~0.996 and would LOOK like "the AND turned on".
                        self._bac_diag_ctr = getattr(self, '_bac_diag_ctr', 0) + 1
                        if self._bac_diag_ctr % 200 == 0:
                            with torch.no_grad():
                                _pf = float(_plateau.mean().item())
                                self._bac_plateau_frac = _pf if self._bac_plateau_frac is None else 0.9 * self._bac_plateau_frac + 0.1 * _pf
                                _vm = float(self._bac_Va.mean().item())
                                _v9 = float(torch.quantile(self._bac_Va.flatten().float(), 0.9).item())
                                self._bac_Va_mean = _vm if self._bac_Va_mean is None else 0.9 * self._bac_Va_mean + 0.1 * _vm
                                self._bac_Va_p90 = _v9 if self._bac_Va_p90 is None else 0.9 * self._bac_Va_p90 + 0.1 * _v9
                                _ga_m = float(_gate_a.mean().item())
                                _ga_s = float(_gate_a.std().item())
                                self._bac_gate_a_mean = _ga_m if getattr(self, '_bac_gate_a_mean', None) is None else 0.9 * self._bac_gate_a_mean + 0.1 * _ga_m
                                self._bac_gate_a_std = _ga_s if getattr(self, '_bac_gate_a_std', None) is None else 0.9 * self._bac_gate_a_std + 0.1 * _ga_s
                                _gb_m = float(_gate_b.mean().item())
                                self._bac_gate_b_mean = _gb_m if getattr(self, '_bac_gate_b_mean', None) is None else 0.9 * self._bac_gate_b_mean + 0.1 * _gb_m

                # [TRN] S5-S6: IFB T-type de-inactivation gate + rebound current in MD relay cells.
                # v_md already reflects this substep's TRN IPSP (folded into i_syn_md above). h de-
                # inactivates while V<V_h (soft 'below'); on RELEASE (V climbs back above V_h) H turns
                # on with h still high -> I_T injects a DIRECT depolarizing increment -> the MD Na burst
                # fires through the SAME SuperSpike/reset below (so rebound spikes are firewall-count-
                # preserved). Circuit-timed by TRN release, not free-running. No-op when the loop is off.
                if _use_trn:
                    _v_md = v[:, _n_pfc:]
                    _below = torch.sigmoid(_trn_h_beta * (_trn_V_h - _v_md))     # soft (V < V_h)
                    _dh = _below * (1.0 - h_gate) * _alpha_h_plus - (1.0 - _below) * h_gate * _alpha_h_minus
                    h_gate = torch.clamp(h_gate + _dh, 0.0, 1.0)
                    _H = torch.sigmoid(_trn_h_beta * (_v_md - _trn_V_h))         # T-window available above V_h
                    _I_T = _trn_IT_gain * _H * h_gate * (_trn_E_Ca - _v_md)      # >= 0 depolarizing
                    _IT_full = torch.zeros_like(v)
                    _IT_full[:, _n_pfc:] = _I_T
                    v = v + _IT_full
                    # [I_h] MD sag current: slowly lifts a clamped MD back toward threshold (dissolves the
                    # permanent-clamp fixed point). z activates when V<V_half; current depolarizes toward E_h.
                    if _md_ih_g > 0.0:
                        _v_md_ih = v[:, _n_pfc:]
                        if self._z_h is None or self._z_h.shape != _v_md_ih.shape:
                            self._z_h = torch.zeros_like(_v_md_ih)
                        _z_inf = torch.sigmoid((_md_ih_Vhalf - _v_md_ih) / _md_ih_k)
                        self._z_h = self._z_h + _alpha_ih_z * (_z_inf - self._z_h)
                        _Ih_full = torch.zeros_like(v)
                        _Ih_full[:, _n_pfc:] = _md_ih_g * self._z_h * (_md_ih_Eh - _v_md_ih)
                        v = v + _Ih_full
                    if getattr(self, '_trn_diag', False):
                        with torch.no_grad():
                            _hs = h_gate.mean()
                            self._h_gate_sum = _hs if self._h_gate_sum is None else self._h_gate_sum + _hs
                            self._h_gate_n += 1

                # Phase-binned excitability modulation (BEFORE spike check)
                # Shifts membrane potential toward/away from threshold per phase bin,
                # biasing spike TIMING toward preferred phases (virtual circuits via TDMA)
                if _use_m_gating and _m_excitability:
                    _cur_bin_idx = self._get_phase_bin(v)
                    self._last_bin_idx = _cur_bin_idx
                    m_excit_vals = 1.0 + self.m_gain_alpha * torch.tanh(self.M_gain_bank)  # [n_bins, n_total]

                    # GATE A ABLATIONS (eval only):
                    # agnostic: replace per-bin excitability with mean across bins
                    #   → removes phase specificity, keeps mean gain. If acc drops ≥5pp, VCs are functional.
                    # scramble: randomize bin assignment per trial
                    #   → destroys phase-neuron mapping. Similar to agnostic but noisier.
                    # zeroed: no excitability modulation (gain=1.0 for all)
                    #   → removes ALL M-gating. If acc crashes, mean gains are essential.
                    if not self.training and self.hp.get('m_phase_agnostic_eval', False):
                        m_excit_mean = m_excit_vals.mean(dim=0, keepdim=True).expand_as(m_excit_vals)
                        m_excit = m_excit_mean[_cur_bin_idx]
                    elif not self.training and self.hp.get('m_phase_scramble_eval', False):
                        _cur_bin_idx = _cur_bin_idx[torch.randperm(_cur_bin_idx.shape[0], device=_cur_bin_idx.device)]
                        m_excit = m_excit_vals[_cur_bin_idx]
                    elif not self.training and self.hp.get('m_phase_zeroed_eval', False):
                        m_excit = torch.ones_like(m_excit_vals[_cur_bin_idx])
                    else:
                        m_excit = m_excit_vals[_cur_bin_idx]  # [B, n_total] — normal

                    m_excit_shift = _m_excit_scale * (m_excit - 1.0)  # [B, n_total]
                    m_excit_shift[:, _n_pfc:] = 0.0  # MD neurons unaffected by PFC gamma clock
                    v = v + m_excit_shift

                # [DBS-VKICK 2026-10-01] stimulation pulse as a direct membrane depolarisation (orthodromic MD and
                # antidromic corticothalamic E). None = off, byte-identical. Refractoriness applies via rho below.
                _vk_fn = getattr(self, '_dbs_vkick', None)
                if _vk_fn is not None:
                    _vk = _vk_fn(t, substep)
                    if _vk is not None:
                        v = v + _vk.to(device=v.device, dtype=v.dtype)

                # Adaptive threshold (SFA)
                if _v_th_het is not None:
                    v_th_adaptive = _v_th_het + sfa * _beta_sfa * _sfa_mask
                else:
                    v_th_adaptive = _v_th_scalar + sfa * _beta_sfa * _sfa_mask

                # Refractory gating
                refractory_gate = (rho <= 0).float()

                # Spike generation with SuperSpike surrogate
                if _rate_twin:
                    # [RATE-TWIN] continuous rate output replaces threshold+spike+reset; no
                    # refractory gating (rate units do not refract).
                    if _rate_twin_act == 'softplus':
                        spikes = torch.nn.functional.softplus(_rate_twin_beta * (v - v_th_adaptive)) / _rate_twin_beta
                    else:
                        spikes = torch.sigmoid(_rate_twin_beta * (v - v_th_adaptive))
                    # [RATE-TWIN] per-population fair-null gain k (calibrated in train.py so the twin
                    # mean rate matches the spiking model's per cell type). None -> k=1 (uncalibrated).
                    _rtk = getattr(self, '_rate_twin_k', None)
                    if _rtk is not None:
                        spikes = spikes * _rtk.unsqueeze(0)
                else:
                    spikes_raw = SuperSpike.apply(v, v_th_adaptive, _alpha_surrogate)
                    spikes = spikes_raw * refractory_gate

                # Lesion mask
                if hasattr(self, '_lesion_mask') and self._lesion_mask is not None:
                    spikes = spikes * self._lesion_mask.unsqueeze(0)

                # Epoch-windowed model-in-loop population silencing (default OFF). Set via
                # self.perturb_pop ('E'/'PV'/'SOM'/'VIP'/'MD1'/'MD2'/'MD') + self.perturb_epoch_win
                # = (frame_start, frame_end). Zeros the population's spikes only while the current
                # frame is inside the window, so the silencing propagates through recurrence
                # (a true model-in-loop lesion, not a post-hoc spike deletion). No-op when unset.
                _pp = getattr(self, 'perturb_pop', None)
                _pw = getattr(self, 'perturb_epoch_win', None)
                if _pp is not None and _pw is not None and (_pw[0] <= getattr(self, '_current_frame', -1) < _pw[1]):
                    _sm = torch.ones_like(spikes)
                    _idxd = getattr(self, 'idx', {})
                    _nmd1 = getattr(self, 'n_md1', (self.n_md // 2) if self.n_md else 0)
                    if _pp in ('E', 'PV', 'SOM', 'VIP') and _pp in _idxd:
                        _sm[:, _idxd[_pp]] = 0.0
                    elif _pp == 'MD1':
                        _sm[:, self.n_rnn:self.n_rnn + _nmd1] = 0.0
                    elif _pp == 'MD2':
                        _sm[:, self.n_rnn + _nmd1:self.n_rnn + self.n_md] = 0.0
                    elif _pp == 'MD':
                        _sm[:, self.n_rnn:self.n_rnn + self.n_md] = 0.0
                    spikes = spikes * _sm

                # DBS extension: feed MD spikes to phase-locked / closed-loop protocols.
                # See scripts/OUTPUT/dbs_extension/dbs_stimulation.py (PhaseLockedDBS, ClosedLoopDBS).
                if _dbs_active and _n_md > 0:
                    _dbs_obj = getattr(self, '_dbs_protocol', None)
                    if _dbs_obj is not None and hasattr(_dbs_obj, 'feed_spikes'):
                        try:
                            _dbs_obj.feed_spikes(spikes[:, _n_pfc:])
                        except Exception:
                            pass

                # Accumulate spikes per gamma phase bin (for PSI diagnostic)
                # Records WHICH phase bin each spike occurred in — measures real phase selectivity
                if _use_m_gating and _m_excitability and hasattr(self, '_last_bin_idx'):
                    if not hasattr(self, '_phase_spike_counts'):
                        self._phase_spike_counts = torch.zeros(
                            self.m_phase_bins, self.n_total, device=self.device)
                    with torch.no_grad():
                        for b_val in range(self.m_phase_bins):
                            mask = (self._last_bin_idx == b_val)  # [B] bool
                            if mask.any():
                                self._phase_spike_counts[b_val] += spikes[mask].sum(dim=0)

                # [A1 capture 2026-06-19] per-neuron accumulators (v is PRE-reset subthreshold membrane).
                # Guarded by _a1_capture; zero cost when off. sigma_V = std(v) over time*trials.
                if getattr(self, '_a1_capture', False):
                    with torch.no_grad():
                        if getattr(self, '_a1_N', 0) == 0:
                            _z = torch.zeros(v.shape[1], device=v.device, dtype=torch.float32)
                            self._a1_S1v = _z.clone(); self._a1_S2v = _z.clone()
                            self._a1_Sspk = _z.clone(); self._a1_Sg = _z.clone()
                        _vf = v.float()
                        self._a1_S1v += _vf.sum(0)
                        self._a1_S2v += (_vf * _vf).sum(0)
                        self._a1_Sspk += spikes.float().sum(0)
                        _gg = getattr(self, '_last_g_zhang', None)
                        if _gg is not None:
                            self._a1_Sg += _gg.float().sum(0)
                        self._a1_N = getattr(self, '_a1_N', 0) + v.shape[0]

                # [VM-CURRENTS CAPTURE 2026-06-24, default OFF] per-substep E-cell membrane v(t),
                # captured PRE-reset (subthreshold membrane), in lockstep with the source-split
                # recurrent currents recorded inside _compute_gated_recurrence (one append per
                # substep each, recurrence first then v -> same substep index). E neurons only,
                # to match i_exc/i_inh/i_md which are computed into E rows. Zero cost when off.
                if getattr(self, '_capture_vm_currents', False) and _use_cell_types:
                    with torch.no_grad():
                        if not hasattr(self, '_vm_v_substep') or self._vm_v_substep is None:
                            self._vm_v_substep = []
                        self._vm_v_substep.append(v[:, _e_idx].detach().cpu().to(torch.float32))
                if _mdk_probe is not None and _use_cell_types:   # [MD-OUTPUT-KAPPA] test probe (copy only, default off)
                    with torch.no_grad():
                        _pn1 = _n_pfc + getattr(self, 'n_md1', _n_md // 2)
                        _gz = getattr(self, '_last_g_zhang', None)
                        _row = {'k': int(t * _substeps + substep), 'ktrace': float(_mdk_tr) if _mdk_on else 0.0,
                                'irec_pv': float(i_rec[:, _pv_idx].mean()), 'irec_vip': float(i_rec[:, _vip_idx].mean()),
                                'irec_som': float(i_rec[:, _som_idx].mean()), 'irec_e': float(i_rec[:, _e_idx].mean()),
                                'g_e': float(_gz[:, _e_idx].mean()) if _gz is not None else float('nan'),
                                'spk_md1': float(spikes[:, _n_pfc:_pn1].mean()), 'spk_md2': float(spikes[:, _pn1:].mean()),
                                'eff_md1': float(spikes_for_rec[:, _n_pfc:_pn1].mean()),
                                'eff_md2': float(spikes_for_rec[:, _pn1:].mean()),
                                'rho_md1': float(psp_trace[:, _n_pfc:_pn1].mean()), 'rho_md2': float(psp_trace[:, _pn1:].mean()),
                                'stp_md1': float(x_md_pv.mean()) if x_md_pv is not None else 1.0,
                                'stp_md2': float((u_md_vip * x_md_vip).mean()) if x_md_vip is not None else 1.0}
                        if len(_mdk_probe) < _mdk_probe_full:
                            _row['v_md'] = v[:, _n_pfc:].detach().cpu().clone()
                            _row['isyn_md'] = i_syn[:, _n_pfc:].detach().cpu().clone()
                            _row['irec_md'] = i_rec[:, _n_pfc:].detach().cpu().clone()
                            _row['irec_pfc'] = i_rec[:, :_n_pfc].detach().cpu().clone()
                            _row['g_full'] = _gz[:, :_n_pfc].detach().cpu().clone() if _gz is not None else None
                        _mdk_probe.append(_row)

                # [RATE-TWIN CALIB 2026-06-19] per-neuron mean-rate accumulator (guarded, off by
                # default). Works for binary spikes (spiking pass) and continuous r (twin pass) so
                # train.py can set a per-population gain k matching twin rate to spiking rate.
                if getattr(self, '_rate_calib_collect', False):
                    with torch.no_grad():
                        _rcm = spikes.detach().mean(dim=0)  # [n_total] mean over batch
                        if getattr(self, '_rate_calib_accum', None) is None:
                            self._rate_calib_accum = _rcm.clone()
                            self._rate_calib_count = 1
                        else:
                            self._rate_calib_accum = self._rate_calib_accum + _rcm
                            self._rate_calib_count = self._rate_calib_count + 1

                # Reset after spike (skipped when reset_off eval-control set, or in rate-twin mode)
                if not _reset_off and not _rate_twin:
                    v = v * (1 - spikes) + _v_rest * spikes
                    # [BURST-RESET] MD cells that spiked while the T-current is armed (h high) reset INTO the
                    # T-window (V_h + eps) instead of v_rest=0, so I_T re-engages next substep -> fast burst
                    # doublets (LTS Ca-plateau riding Na spikes). Soft-armed for gradient. Only active when
                    # the T-current is on (_trn_IT_gain>0) -> a TONIC gate (t_type_g=0) uses the normal reset.
                    if _use_trn and _trn_IT_gain > 0.0:
                        _armed = torch.sigmoid(20.0 * (h_gate - 0.4))
                        _md_armed = _armed          # [2026-07-22] hoisted for the MODE-DEPENDENT refractory below
                        _br_full = torch.zeros_like(v)
                        _br_full[:, _n_pfc:] = spikes[:, _n_pfc:] * _armed * _md_burst_reset
                        v = v + _br_full

                # [BAC] update the backprop-spike trace (recent somatic E spikes) that gates the apical plateau.
                # Decays over the coincidence window; read on the NEXT substep by the plateau AND above.
                if getattr(self, 'use_bac', False) and getattr(self, '_bac_bap', None) is not None:
                    self._bac_bap = self.bac_bap_decay * self._bac_bap + spikes[:, _e_idx]

                # Refractory / SFA / STD are spike-driven; frozen in rate-twin mode
                if not _rate_twin:
                    # Refractory state update.
                    # [2026-07-22] The reset was a hardcoded 3.0 for EVERY cell. With the gate
                    # `refractory_gate = (rho <= 0)` above, reset=3 means: spike at t -> rho=3;
                    # t+1 rho=2 blocked; t+2 rho=1 blocked; t+3 rho=0 allowed. So the MINIMUM
                    # POSSIBLE ISI is 3 substeps = 6 ms (measured minimum observed: 8 ms).
                    # A real thalamic T-type burst is 2-6 spikes at 200-400 Hz = ISI 2.5-5 ms, so
                    # the hardcoded 3.0 STRUCTURALLY FORBIDS a real burst in MD regardless of
                    # t_type_g / burst_amp / trn_md_inhib / md_ih_g. `_rho_reset` makes the reset a
                    # per-neuron vector so MD relay cells can be given a shorter refractory.
                    # Default is 3.0 everywhere => byte-identical to the old behaviour.
                    # MODE-DEPENDENT variant [2026-07-22]: in a real relay cell the short intra-burst
                    # interval is not a different refractory mechanism, it is the Ca plateau holding the
                    # cell above threshold. So the refractory shortens ONLY while the T-current is armed.
                    # reset_MD = tonic + (burst - tonic) * armed,  armed = sigmoid(20*(h_gate-0.4)).
                    # Tonic firing keeps the long (physiological) refractory; only the burst gets the
                    # short one. This is strictly better than globally shortening MD, which also speeds
                    # up tonic firing and inflates MD rate. Off by default (burst == tonic == 3.0).
                    _rt = getattr(self, '_md_refrac_tonic', None)
                    _rb = getattr(self, '_md_refrac_burst', None)
                    # [2026-07-22 FIX] `_md_armed` is assigned inside this closure (no `nonlocal`),
                    # so it is closure-LOCAL and the forward_rnn init is dead. Its assignment is
                    # guarded by `_trn_IT_gain > 0.0`, so reading it under only `_use_trn` raised
                    # UnboundLocalError on `--use_trn --t_type_g 0` (the documented TONIC control).
                    # Short-circuit on the SAME guard that assigns it.
                    _am = _md_armed if (_use_trn and _trn_IT_gain > 0.0) else None
                    if _rt is not None and _rb is not None and _am is not None and _rt != _rb:
                        # [2026-07-22 PLATEAU LATCH] Using instantaneous `armed` FAILS: the first spike
                        # of a would-be burst collapses h_gate, which raises the refractory back toward
                        # tonic and PREVENTS the second spike. MEASURED: mode-dependent tonic3->burst1
                        # gave min ISI 6 ms, not the 4 ms the reset implies, and bf<=4ms stayed 0.0000.
                        # In a real relay cell the Ca plateau lasts tens of ms and holds the cell
                        # depolarized THROUGH the burst, so burst state must PERSIST, not track h_gate.
                        # Latch: on a spike while armed, hold burst mode for `_md_plateau` substeps.
                        _plat = float(getattr(self, '_md_plateau_substeps', 0))
                        if _plat > 0:
                            _lat = getattr(self, '_md_burst_latch', None)
                            if _lat is None or _lat.shape != _am.shape:
                                _lat = torch.zeros_like(_am)
                            _fire_armed = spikes[:, _n_pfc:] * (_am > 0.5).float()
                            _lat = torch.where(_fire_armed > 0.5, torch.full_like(_lat, _plat),
                                               torch.clamp(_lat - 1.0, min=0.0))
                            self._md_burst_latch = _lat
                            _mode = torch.clamp(_am + (_lat > 0).float(), 0.0, 1.0)
                        else:
                            _mode = _am
                        _reset = torch.full_like(rho, 3.0)
                        _reset[:, _n_pfc:] = _rt + (_rb - _rt) * _mode
                        rho = torch.where(spikes > 0.5, _reset, torch.clamp(rho - 1.0, min=0.0))
                    else:
                        _rr = getattr(self, '_rho_reset', None)
                        if _rr is None:
                            rho = torch.where(spikes > 0.5, torch.full_like(rho, 3.0), torch.clamp(rho - 1.0, min=0.0))
                        else:
                            rho = torch.where(spikes > 0.5, _rr.expand_as(rho), torch.clamp(rho - 1.0, min=0.0))

                    # SFA update
                    sfa = _decay_sfa * sfa + (1 - _decay_sfa) * spikes

                    # SHORT-TERM DEPRESSION update
                    if _use_std and _use_cell_types:
                        x_std = x_std + (1 - x_std) * (1 - _decay_std)
                        x_std[:, _e_idx] = x_std[:, _e_idx] - _U_std * x_std[:, _e_idx] * spikes[:, _e_idx]
                        x_std = torch.clamp(x_std, 0.0, 1.0)

                # MD STP update — Tsodyks-Markram on MD1 (depression) and MD2 (facil + dep).
                # Spike-driven short-term plasticity; frozen in rate-twin mode so the twin's
                # MD synapses are treated identically to E-STD/SFA/refractory (all frozen). Keeps
                # the rate null a clean "spikes->rate, all else equal" comparison. (Alternative,
                # if a mean-field rate-driven STP null is ever wanted: drive BOTH E-STD and MD-STP
                # on the continuous rate instead of freezing both.)
                if _use_md_stp and not _rate_twin:
                    spikes_md1 = spikes[:, _md1_lo_idx:_md1_hi_idx]
                    spikes_md2 = spikes[:, _md2_lo_idx:_md2_hi_idx]
                    # Depression on MD1 → PV synapses
                    x_md_pv = x_md_pv + (1.0 - x_md_pv) * (1.0 - _decay_d_md_pv)
                    x_md_pv = x_md_pv - _U_md_pv * x_md_pv * spikes_md1
                    x_md_pv = torch.clamp(x_md_pv, 0.0, 1.0)
                    # Facilitation + slow depression on MD2 → VIP synapses
                    u_md_vip = u_md_vip + (_U_md_vip - u_md_vip) * (1.0 - _decay_f_md_vip)
                    u_md_vip = u_md_vip + _U_md_vip * (1.0 - u_md_vip) * spikes_md2
                    u_md_vip = torch.clamp(u_md_vip, 0.0, 1.0)
                    x_md_vip = x_md_vip + (1.0 - x_md_vip) * (1.0 - _decay_d_md_vip)
                    x_md_vip = x_md_vip - u_md_vip * x_md_vip * spikes_md2
                    x_md_vip = torch.clamp(x_md_vip, 0.0, 1.0)
                    _v2r = getattr(self, '_v2_stp_reset_substep', None)   # [V2 F3 diagnostic, eval-only] None = off
                    if _v2r is not None and (t * _substeps + substep) == int(_v2r):
                        u_md_vip = torch.full_like(u_md_vip, _U_md_vip)
                        x_md_vip = torch.ones_like(x_md_vip)
                        x_md_pv = torch.ones_like(x_md_pv)
                        self._v2_stp_reset_done = int(getattr(self, '_v2_stp_reset_done', 0)) + 1

                # Transient ablation: weaken target cell type during specific epoch
                # Applied AFTER state updates (reset, refractory, SFA, STD use full spikes)
                # but BEFORE PSP and recurrence carry-over (downstream influence weakened)
                if _transient_abl is not None:
                    _ta_start, _ta_end, _ta_idx, _ta_gain = _transient_abl
                    if _ta_start <= t < _ta_end:
                        spikes = spikes.clone()
                        spikes[:, _ta_idx] = spikes[:, _ta_idx] * _ta_gain

                # Spike-time surrogate substitution (rate-matched destruction test)
                # Replaces target cell-type spike output with pre-computed surrogate within window.
                # Surrogate dict: {t_start, t_end, cell_idx [LongTensor], spikes [T_win, B, len(cell_idx)]}
                # Substep indexing: global_substep = t * _substeps + substep
                if hasattr(self, "_spike_surrogate") and self._spike_surrogate is not None:
                    _surr = self._spike_surrogate
                    _gs = t * _substeps + substep
                    if _surr["t_start"] <= _gs < _surr["t_end"]:
                        spikes = spikes.clone()
                        _rel = _gs - _surr["t_start"]
                        spikes[:, _surr["cell_idx"]] = _surr["spikes"][_rel].to(spikes.dtype)

                # PSP trace update
                # Output M-gating: use effective_spikes so gradient flows to M_gain_bank
                # Excitability M-gating: use raw spikes — gradient flows through
                #   spikes → SuperSpike(v + excit_shift) → M_gain_bank (stronger path)
                if _use_m_gating and not _m_excitability and hasattr(self, '_last_effective_spikes'):
                    psp_trace = (1 - alpha_psp) * psp_trace + self._last_effective_spikes
                else:
                    psp_trace = (1 - alpha_psp) * psp_trace + spikes

                # Phase-gated readout: accumulate per-bin PSP traces
                # Each bin decays independently; spikes added only to the active bin
                if _phase_gated_readout and hasattr(self, '_last_bin_idx'):
                    psp_per_bin = (1 - alpha_psp) * psp_per_bin
                    psp_per_bin[self._last_bin_idx, _pgr_batch_arange] = (
                        psp_per_bin[self._last_bin_idx, _pgr_batch_arange] + spikes
                    )

                # --- Eligibility trace update (no gradient — local learning rule) ---
                if self.use_eligibility:
                    with torch.no_grad():
                        # Pre-synaptic trace: exponential filter of spike history
                        z_pre = (1 - self._alpha_pre) * z_pre + spikes  # [B, N]

                        # Post-synaptic pseudo-derivative (SuperSpike sensitivity)
                        if _v_th_het is not None:
                            v_th_for_psi = _v_th_het + sfa * _beta_sfa * _sfa_mask
                        else:
                            v_th_for_psi = _v_th_scalar + sfa * _beta_sfa * _sfa_mask
                        # Matches Norse: 1 / (alpha * |u| + 1)² — peak=1.0 at threshold
                        psi = 1.0 / (_alpha_surrogate * (v - v_th_for_psi).abs() + 1.0) ** 2  # [B, N]

                        # Phase write-gate: m_post from M-gating (if active)
                        # This gates WHICH phase bin's eligibility gets written
                        _bin_idx = getattr(self, '_last_bin_idx', None)
                        if self.use_m_gating and _bin_idx is not None:
                            if self.m_gating_mode == 'learned' and hasattr(self, 'M_gain_bank_post'):
                                m_post_all = 1.0 + self.m_gain_alpha * torch.tanh(self.M_gain_bank_post)
                                m_write = m_post_all[_bin_idx]  # [B, N]
                            elif hasattr(self, 'M_trace_post'):
                                tc = self.M_trace_post - self.M_trace_post.mean(dim=0, keepdim=True)
                                tc = tc - tc.mean(dim=1, keepdim=True)
                                m_post_all = 1.0 + self.m_gain_alpha * torch.tanh(tc)
                                m_write = m_post_all[_bin_idx]  # [B, N]
                            else:
                                m_write = 1.0
                        else:
                            m_write = 1.0  # No phase gating — all synapses equally eligible

                        # Eligibility increment: ψ_j · m_j · z_i (outer product, batch-averaged)
                        # gated_psi: [B, N] = psi * m_write
                        gated_psi = psi * m_write  # [B, N_post]
                        # Outer product: [N_post, N_pre] = gated_psi^T @ z_pre / B
                        elig_increment = torch.matmul(gated_psi.t(), z_pre) / B  # [N, N]

                        # Accumulate with exponential decay
                        self._elig_accumulated = (1 - self._alpha_elig) * self._elig_accumulated + elig_increment

                # Accumulate spikes for FR regularization
                frame_spike_count = frame_spike_count + spikes

                # [TRN] cheap in-loop MD burst proxy (diagnostic only): an MD spike immediately
                # preceded (within ~2 ms = 1 substep) by a same-cell MD spike. Clean count-matched
                # burst fraction is measured externally by the firewall/burst battery; this in-model
                # proxy just proves bursts are appearing (Step-6 gate) without saving substep spikes.
                if _use_trn and getattr(self, '_trn_diag', False):
                    with torch.no_grad():
                        _md_spk = spikes[:, _n_pfc:]
                        # [2026-07-22 FIX] The old test was `_md_spk * _prev_md`, i.e. a spike on the
                        # IMMEDIATELY PRECEDING substep = ISI 2 ms. The refractory reset (:2409,
                        # rho=3 with gate rho<=0) makes the MINIMUM POSSIBLE ISI 3 substeps = 6 ms,
                        # so that product was IDENTICALLY ZERO on every model at every setting, and
                        # every logged "burst_frac = 0.000" measured the metric, not the network.
                        # Replaced with a WINDOW test: a burst spike is one with another same-cell
                        # spike within the last `_md_burst_win_substeps` (default 5 = 10 ms), which
                        # is achievable and brackets real T-type burst ISIs. Counter mirrors rho.
                        _win = int(getattr(self, '_md_burst_win_substeps', 5))
                        _rec = getattr(self, '_md_recent_spk', None)
                        if _rec is None or _rec.shape != _md_spk.shape:
                            _rec = torch.zeros_like(_md_spk)
                        _burst = _md_spk * (_rec > 0).float()
                        _bs = _burst.sum(); _b1 = _burst[:, :_n_md1_trn].sum()
                        self._md_burst_sum = _bs if self._md_burst_sum is None else self._md_burst_sum + _bs
                        self._md1_burst_sum = _b1 if self._md1_burst_sum is None else self._md1_burst_sum + _b1
                        # advance the recency counter: set to _win on spike, else decay toward 0
                        self._md_recent_spk = torch.where(_md_spk > 0.5,
                                                          torch.full_like(_rec, float(_win)),
                                                          torch.clamp(_rec - 1.0, min=0.0))
                        _msum = _md_spk.sum()
                        self._md_spk_sum = _msum if self._md_spk_sum is None else self._md_spk_sum + _msum

                # [TRN] optional per-substep TIME-SERIES capture (eval-only, --eval; default OFF).
                # Feeds the rigorous smoke-gate probe: TRN pop rate (pulsatility autocorr), MD pop rate
                # (release-gating cross-corr with TRN dips), h_gate cycle, and MD membrane v (operating
                # point -> V_h / P2). One .item() sync per substep -> eval only, never during training.
                if _use_trn and getattr(self, '_trn_capture', False):
                    with torch.no_grad():
                        if getattr(self, '_trn_cap_trn', None) is None:
                            self._trn_cap_trn = []; self._trn_cap_mdspk = []
                            self._trn_cap_h = []; self._trn_cap_mdv = []
                        self._trn_cap_trn.append(float(_trn_spk.mean().item()))
                        self._trn_cap_mdspk.append(float(spikes[:, _n_pfc:].mean().item()))
                        self._trn_cap_h.append(float(h_gate.mean().item()))
                        self._trn_cap_mdv.append(float(v[:, _n_pfc:].mean().item()))

                # [BETA-OBJ substep] gradient-carrying E-pop rate this substep ([B]) for the
                # 500 Hz beta objective. Guarded: empty/no-op unless _beta_capture set.
                if _beta_capture:
                    _beta_e_accum.append(spikes[:, _e_idx].sum(dim=1))

                # LFP proxy: accumulate MD synaptic current per substep (detached)
                # Sum of i_syn across MD neurons = LFP proxy (biophysically: sum of postsynaptic currents)
                if _dbs_active and _n_md > 0:
                    _lfp_md_frame_accum.append(i_syn[:, _n_pfc:].mean(dim=-1).detach())

                # Save high-resolution spikes if requested (for visualization)
                if _save_spikes:
                    spike_collector.append(spikes.clone())

            # Determine output state for this frame
            if _direct_readout:
                out_state = v
            elif _use_li_readout:
                out_state = spikes
            else:
                out_state = psp_trace

            return (v, i_syn, sfa, rho, psp_trace, spikes, x_std, psp_per_bin, z_pre,
                    frame_spike_count, out_state, x_md_pv, u_md_vip, x_md_vip, i_syn_fast,
                    h_gate, trn_gaba)

        # Main time loop over external frames
        for t in range(T):
            self._current_frame = t  # Expose frame index for perturbation hooks

            # TRUNCATED BPTT: Detach state every N frames to cap gradient path
            if _tbptt_window > 0 and t > 0 and t % _tbptt_window == 0:
                v = v.detach()
                i_syn = i_syn.detach()
                if i_syn_fast is not None:
                    i_syn_fast = i_syn_fast.detach()
                sfa = sfa.detach()
                psp_trace = psp_trace.detach()
                rho = rho.detach()
                spikes = spikes.detach()
                # [TRN] detach the threaded burst state + the self-attr TRN LIF state at the tbptt boundary
                if _use_trn:
                    if h_gate is not None:
                        h_gate = h_gate.detach()
                    if trn_gaba is not None:
                        trn_gaba = trn_gaba.detach()
                    if self._trn_v is not None:
                        self._trn_v = self._trn_v.detach()
                        self._trn_isyn = self._trn_isyn.detach()
                        if self._trn_w is not None:
                            self._trn_w = self._trn_w.detach()
                    if getattr(self, '_z_h', None) is not None:
                        self._z_h = self._z_h.detach()

            # Input current for this frame
            x_t = inputs[t] * _input_gain
            i_input = torch.matmul(x_t, _weight_ih.t())
            if _n_md > 0 and self.md_input_gain != 1.0:
                if t == 0 and not hasattr(self, '_md_gain_printed'):
                    print(f"[DEBUG] MD input gain={self.md_input_gain:.1f}x applied to {_n_md} MD neurons")
                    self._md_gain_printed = True
                i_input[:, _n_pfc:] = i_input[:, _n_pfc:] * self.md_input_gain

            # Run substeps (with or without gradient checkpointing)
            _ckpt_args = (v, i_syn, sfa, rho, psp_trace, spikes,
                          x_std, psp_per_bin, z_pre, i_input,
                          x_md_pv, u_md_vip, x_md_vip, i_syn_fast,
                          h_gate, trn_gaba)
            if _grad_ckpt:
                results = torch.utils.checkpoint.checkpoint(
                    _compute_frame_substeps, *_ckpt_args,
                    use_reentrant=False)
            else:
                results = _compute_frame_substeps(*_ckpt_args)

            (v, i_syn, sfa, rho, psp_trace, spikes, x_std,
             psp_per_bin, z_pre, frame_spike_count, out_state,
             x_md_pv, u_md_vip, x_md_vip, i_syn_fast,
             h_gate, trn_gaba) = results

            # Collectors (outside checkpoint — no recomputation overhead)
            state_collector.append(out_state.clone())

            if _phase_gated_readout and psp_per_bin is not None:
                pgr_pfc = psp_per_bin[:, :, :self.n_rnn]
                pgr_flat = pgr_pfc.permute(1, 0, 2).reshape(B, _pgr_n_bins * self.n_rnn)
                self._phase_readout_states.append(pgr_flat)

            if _phase_bin_collector is not None and hasattr(self, '_last_bin_idx'):
                _phase_bin_collector.append(self._last_bin_idx.clone())
                _phase_theta_collector.append(self._phase_theta.clone())

            spike_counts_collector.append(frame_spike_count)

        # Store spike trains
        if _save_spikes:
            self.spike_trains = torch.stack(spike_collector)

        # Store frame-level spike counts for FR regularization
        self.spike_counts = torch.stack(spike_counts_collector)

        # [TRN] finalize per-forward diagnostics with a SINGLE .item() batch (the on-device sums were
        # accumulated sync-free per substep): TRN FR (Hz), MD burst fraction (proxy), h-gate mean
        # (~0 rest -> ->1 during hold -> collapses on burst). Read by train.py mechanism diagnostics
        # and the n256 smoke gate. No-op when the loop is off.
        if getattr(self, 'use_trn', False) and getattr(self, '_trn_diag', False):
            _tot_sub = max(T * _substeps, 1); _bn = max(B, 1)
            _trn_spk_tot = float(self._trn_spk_sum.item()) if self._trn_spk_sum is not None else 0.0
            _md_spk_tot = float(self._md_spk_sum.item()) if self._md_spk_sum is not None else 0.0
            _md_burst_tot = float(self._md_burst_sum.item()) if self._md_burst_sum is not None else 0.0
            _md1_burst_tot = float(self._md1_burst_sum.item()) if self._md1_burst_sum is not None else 0.0
            _h_tot = float(self._h_gate_sum.item()) if self._h_gate_sum is not None else 0.0
            self._trn_fr_hz = _trn_spk_tot / _tot_sub / max(self.n_trn, 1) / _bn / self.dt
            self._md_burst_frac = (_md_burst_tot / _md_spk_tot) if _md_spk_tot > 0 else 0.0
            self._md1_burst_frac = (_md1_burst_tot / _md_spk_tot) if _md_spk_tot > 0 else 0.0
            self._h_gate_mean = _h_tot / max(self._h_gate_n, 1)

        # [BETA-OBJ substep] store substep E-pop rate [T*substeps, B] (grad-carrying) for the loss.
        # Only touch the attribute when the model opted in (_beta_capture set), so default runs are
        # byte-identical. None -> train.py beta objective falls back to the frame-level spike_counts.
        if getattr(self, '_beta_capture', False):
            self._beta_substep_e = (torch.stack(_beta_e_accum, dim=0)
                                    if _beta_capture and _beta_e_accum else None)

        # Store phase-bin history for M-gating diagnostics [T, B]
        if _phase_bin_collector and len(_phase_bin_collector) > 0:
            self.phase_bins_history = torch.stack(_phase_bin_collector)    # [T, B] int
            self.phase_theta_history = torch.stack(_phase_theta_collector)  # [T, B] float
        elif _use_m_gating:
            self.phase_bins_history = None
            self.phase_theta_history = None

        # Store LFP proxy for DBS controller: [T*substeps, B] → reshape to [T, substeps, B] → mean over substeps
        if _dbs_active and len(_lfp_md_frame_accum) > 0:
            lfp_all = torch.stack(_lfp_md_frame_accum)  # [T*substeps, B]
            n_substeps = _substeps
            n_frames_actual = lfp_all.shape[0] // n_substeps
            if n_frames_actual > 0:
                lfp_reshaped = lfp_all[:n_frames_actual * n_substeps].reshape(n_frames_actual, n_substeps, B)
                self._lfp_md_per_frame = lfp_reshaped.mean(dim=1)  # [T, B] mean i_syn across substeps
            else:
                self._lfp_md_per_frame = None
        elif _dbs_active:
            self._lfp_md_per_frame = None

        # Store per-substep LFP tensor for frequency dissection spectral analysis
        if _store_substep_lfp and _lfp_substep_accum:
            self._lfp_substep_tensor = torch.stack(_lfp_substep_accum, dim=0)  # [T*substeps, B]
            _lfp_substep_accum = []
        elif _store_substep_lfp:
            self._lfp_substep_tensor = None

        # [MD-DECOMP] expose the per-substep and per-cell (time-mean) decomposition; None when off.
        if _store_mdd and _mdd is not None:
            _nk = float(max(_mdd_sub_idx[0], 1))
            self._md_decomp = {k: v_.detach() for k, v_ in _mdd.items()}                # [T*substeps, B]
            self._md_decomp_cell = {k: (v_ / _nk).detach() for k, v_ in _mdd_cell.items()}  # [B, n_md] time-mean
            self._mdd_pre = None
            self._mdd_w = None
        elif getattr(self, '_store_md_decomp', False):
            self._md_decomp = None
            self._md_decomp_cell = None

        # Store PFC+MD LFP proxies for scale-frequency analysis
        if _store_lfp_pfc and _lfp_pfc_tensor is not None:
            self._lfp_pfc = _lfp_pfc_tensor   # [T*substeps, B] E-population i_syn mean
            self._lfp_pv = _lfp_pv_tensor     # [T*substeps, B] PV-population i_syn mean
            self._lfp_som = _lfp_som_tensor   # [T*substeps, B] SOM-population i_syn mean
            self._lfp_vip = _lfp_vip_tensor   # [T*substeps, B] VIP-population i_syn mean
            self._lfp_md1 = _lfp_md1_tensor   # [T*substeps, B] MD1 channel, or None
            self._lfp_md2 = _lfp_md2_tensor   # [T*substeps, B] MD2 channel, or None
        elif _store_lfp_pfc:
            self._lfp_pfc = None
            self._lfp_pv = None
            self._lfp_som = None
            self._lfp_vip = None
            self._lfp_md1 = None
            self._lfp_md2 = None

        # Save z_pre stats for eligibility diagnostics
        if self.use_eligibility:
            with torch.no_grad():
                self._z_pre_stats = {
                    'z_pre_mean': z_pre.mean().item(),
                    'z_pre_max': z_pre.max().item(),
                    'z_pre_sparsity': (z_pre.abs() < 1e-6).float().mean().item(),
                }

        if _mdk_on:   # [MD-OUTPUT-KAPPA]
            self._mdk_carry_end = self._mdk_trace(T * _substeps - 1, _mdk_gate)
            self._mdk_fb = None; self._mdk_fwd = False; self._mdk_w_last = None

        # Expose final LIF state for sequence carryover (rule-switch audit).
        # Caller can pass this back as init_dynamics on the next forward_rnn call.
        with torch.no_grad():
            self._final_dynamics = {
                'v': v.detach().clone(),
                'i_syn': i_syn.detach().clone(),
                'sfa': sfa.detach().clone(),
                'rho': rho.detach().clone(),
                'psp_trace': psp_trace.detach().clone(),
                'x_std': x_std.detach().clone() if x_std is not None else None,
                'x_md_pv': x_md_pv.detach().clone() if x_md_pv is not None else None,
                'u_md_vip': u_md_vip.detach().clone() if u_md_vip is not None else None,
                'x_md_vip': x_md_vip.detach().clone() if x_md_vip is not None else None,
            }
            if (getattr(self, '_carry_md_state', False) and self.md_loop_delay > 0
                    and getattr(self, '_md_loop_ring', None) is not None):   # [DBS-CARRY 2026-10-01]
                self._final_dynamics['md_loop_ring'] = self._md_loop_ring.detach().clone()
                self._final_dynamics['md_loop_ring_pos'] = int(self._md_loop_ring_pos)
                self._final_dynamics['md_loop_ring_warm'] = int(self._md_loop_ring_warm)

        return state_collector

    def update_homeostatic(self, e_firing_rate_hz):
        """
        Update the homeostatic controller based on observed E firing rate.

        Called by training script after each step to adjust E neuron excitability.
        This slowly chases the target firing rate, converting the "knife-edge"
        bifurcation into a wide stable basin.

        Args:
            e_firing_rate_hz: Mean E neuron firing rate in Hz for the current step

        Returns:
            dict: Controller state (mu_offset_E, rate_ema, target_rate)
        """
        if self.homeostatic_controller is None:
            return None

        # Update controller and get new offset
        self.mu_offset_E = self.homeostatic_controller.update(e_firing_rate_hz)

        return self.homeostatic_controller.get_stats()

    def apply_arm_dose_match(self, verbose=True):
        """Recompute the MD arm restore as a DOSE-MATCHED subset, using the CURRENT weights.

        WHY THIS IS A SEPARATE METHOD AND NOT PART OF __init__ (2026-09-16). The md_arm_mask block in
        __init__ runs BEFORE load_state_dict, so on any --resume it ranked the RANDOM INITIALISATION
        rather than the trained weights. MEASURED on CANON2_N28_s456/checkpoint_E50: the MD1->VIP
        block reads 70.48 / 701.00 (additive / gain) at init against 77.00 / 13937.88 trained. The
        additive number was close enough to look correct; the gain number was off 20x, which is the
        only reason the timing bug was caught. Same class as the Dale init-only defect.

        WHAT IT DOES. For each requested arm restore, open the HEAVIEST |W| entries of that arm's
        block on W_MD_to_PFC_add (the tensor carrying the 2.6x imbalance: 77.00 MD1->VIP vs 199.96
        MD2->PV, ratio 0.385; the gain path is already near-matched at 0.901) until the cumulative
        mass reaches `md_arm_dose_match`, and close the rest. Reports the achieved mass on BOTH arm
        tensors, because one mask gates both and matching one necessarily leaves the other unmatched.

        Call AFTER load_state_dict. Returns a list of per-arm dicts, empty if the flag is off.
        """
        dose = float(self.hp.get('md_arm_dose_match', 0.0) or 0.0)
        if dose <= 0 or not hasattr(self, 'md_arm_mask') or self.idx is None:
            return []
        _am = self.md_arm_mask
        n1 = int(getattr(self, 'n_md1', self.n_md // 2))
        out = []
        for fl, rows, ct in (('md_arm_restore_md2_pv', slice(n1, self.n_md), 'PV'),
                             ('md_arm_restore_md1_vip', slice(0, n1), 'VIP')):
            if not (getattr(self, fl, False) and ct in self.idx):
                continue
            cols = self.idx[ct]
            # WHICH tensor to equalise. One mask gates both, so this is a real choice and it is the
            # caller's: --md_arm_dose_match_on. Default is the additive path, which is where the
            # 2.6x imbalance lives. See that flag's help for why both matchings must be run.
            _pref = str(self.hp.get('md_arm_dose_match_on', 'W_MD_to_PFC_add') or 'W_MD_to_PFC_add')
            _order = [_pref] + [n for n in ('W_MD_to_PFC_add', 'W_MD_to_pfc') if n != _pref]
            W = None
            for nm in _order:
                cand = getattr(self, nm, None)
                if cand is not None and hasattr(cand, 'detach'):
                    W, used = cand.detach().abs(), nm
                    break
            if W is None:
                continue
            cW = cols.to(W.device) if hasattr(cols, 'to') else cols
            blk = W[rows][:, cW].reshape(-1)
            srt, order = torch.sort(blk, descending=True)
            cum = torch.cumsum(srt, 0)
            k = max(1, min(int((cum <= dose).sum().item()), blk.numel()))
            sub = torch.zeros_like(blk)
            sub[order[:k]] = 1.0
            nr = len(range(*rows.indices(self.n_md)))
            _am[rows, cols] = sub.reshape(nr, len(cols)).to(device=_am.device, dtype=_am.dtype)
            rec = {'arm': ct, 'tensor_matched': used, 'opened': k, 'of': int(blk.numel()),
                   'achieved': float(cum[k - 1].item()), 'target': dose, 'saturated': k == blk.numel()}
            for nm2 in ('W_MD_to_PFC_add', 'W_MD_to_pfc'):
                c2 = getattr(self, nm2, None)
                if c2 is None or not hasattr(c2, 'detach'):
                    continue
                a2 = c2.detach().abs()
                rec['mass_' + nm2] = float((a2[rows][:, cols.to(a2.device)].reshape(-1)
                                            * sub.to(a2.device)).sum().item())
            out.append(rec)
            if verbose:
                print('  [ARM DOSE MATCH, POST-LOAD] %s on %s: opened %d of %d for mass %.2f '
                      '(target %.2f)%s' % (ct, used, k, blk.numel(), rec['achieved'], dose,
                                           '  *** SATURATED: this arm is smaller than the target, '
                                           'so it is fully open and NOT constrained ***'
                                           if rec['saturated'] else ''))
                for nm2 in ('W_MD_to_PFC_add', 'W_MD_to_pfc'):
                    if 'mass_' + nm2 in rec:
                        print('  [ARM DOSE MATCH, POST-LOAD] %s achieved mass on %-16s = %.2f'
                              % (ct, nm2, rec['mass_' + nm2]))
        self._arm_dose_pending = False
        return out

    def apply_dale_constraint(self, preserve_pfc_rec=None):
        """
        PATCH A: Enforce Dale's law on recurrent weights.

        E neurons: all outgoing weights ≥ 0 (excitatory)
        I neurons: all outgoing weights ≤ 0 (inhibitory)

        Works in TWO modes:
        1. Cell-type mode (use_cell_types=True): E/PV/SOM/VIP with connectivity masks
        2. Baseline E/I mode (use_cell_types=False): Simple E/I split

        Also re-applies connectivity masks. Optional preserve_pfc_rec restores an exact frozen
        PFC-PFC snapshot after constraining the adaptable blocks; no spectral projection is applied.

        CALL SITES, MEASURED 2026-09-03. The previous line here read "Called after each weight update
        during training." THAT WAS FALSE and is the founding case in this project's dead-code catalog:
        a constraint that looks applied, prints nothing wrong, and does not run where it matters.
        The truth:
          1. norse_lif_rnn.py:1518  -- ONCE, from __init__.
          2. train.py:4159          -- after each optimizer step, but ONLY inside `train_step_shared`
                                       AND ONLY when hp['dale_full'] is set.
        `train_step_weighted` (train.py:8412-8635) and `train_step_bind` (:11244-11503) NEVER call it.
        Those two paths get only `project_spectral_radius_hard_cap` (utils.py:343), which constrains
        the PFC ROWS (utils.py:372-373, `W[:n_rnn, E_idx]` / `[:n_rnn, I_idx]`) and does NOT touch the
        PFC->MD row block. So on those paths the PFC->MD Dale enforced below never happens, and
        --dale_full is silently inert.
        BEFORE RELYING ON ANY GUARANTEE IN THIS FUNCTION, CHECK WHICH train_step THE MODE USES.
        """
        with torch.no_grad():
            if self.use_cell_types:
                # CELL-TYPE MODE: Apply Dale's law using cell-type indices
                # Apply Dale's law (sign constraints) to PFC neurons
                self.weight_hh.data[:self.n_rnn, :] = apply_dale(self.weight_hh.data[:self.n_rnn, :], self.idx)

                # Enforce MD→PFC as excitatory (MD is glutamatergic)
                # MD columns start at self.n_rnn and extend to self.n_total
                self.weight_hh.data[:self.n_rnn, self.n_rnn:] = torch.relu(self.weight_hh.data[:self.n_rnn, self.n_rnn:])

                # [DALE PFC->MD 2026-07-15] The line above fixes MD->PFC. The REVERSE direction
                # (rows n_rnn:, = PFC->MD cortico-thalamic) was never constrained. Dale applies there too:
                # E->MD excitatory (>=0), I->MD inhibitory (<=0). NOTE: use a single advanced-index write
                # per block -- chained indexing (W[rows,:][:,cols] = x) writes to a COPY and is a no-op.
                if self.idx is not None and self.n_total > self.n_rnn:
                    _blk = self.weight_hh.data[self.n_rnn:self.n_total, :].clone()
                    _E = self.idx['E'].to(_blk.device)
                    _blk[:, _E] = torch.relu(_blk[:, _E])
                    # [ZHANG-CORTICOTHALAMIC 2026-09-03, flag-guarded, default OFF ->
                    # byte-identical to every prior run] --no_i_to_md ZEROES the interneuron
                    # columns instead of sign-constraining them.
                    # WHY. Zhang et al. 2025 Nat Commun Methods: "we modeled the MD as a
                    # feedforward structure devoid of lateral connectivity, where all MD neurons
                    # received EXCITATORY corticothalamic inputs from the PFC", and "MD neurons
                    # received reciprocal projections from PFC EXCITATORY neurons". Decisively,
                    # their Fig 7g enumerates the model's SIX connection classes by count --
                    # n = 3690, 3690, 306, 306, 3690, 3690 = MD1->Exc, MD2->Exc, MD1->PV,
                    # MD2->VIP, Exc->MD1, Exc->MD2 (18 MD units x 205 Exc = 3690;
                    # 18 x 17 interneurons = 306). THERE IS NO INTERNEURON->MD CLASS.
                    # Anatomically the same: corticothalamic projections are L5/L6 glutamatergic
                    # pyramidal; cortical GABAergic interneurons are local and do not project to
                    # thalamus. Inhibition onto relay cells comes from TRN.
                    # MEASURED BEFORE THE FIX (ANATSMOKE_hyb_n1024_s21, 2026-09-03): E->MD
                    # mean|w| 0.013457 against I->MD_all 0.030643, i.e. E/I into MD = 0.439 --
                    # the non-anatomical limb DOMINATED the real one.
                    _zero_i_to_md = bool(self.hp.get('no_i_to_md', False))
                    _itm_s2 = 0.0 if _zero_i_to_md else self.hp.get('i_to_md_scale', None)
                    for _ct in ('PV', 'SOM', 'VIP'):
                        if _ct in self.idx:
                            _I = self.idx[_ct].to(_blk.device)
                            if _itm_s2 is not None and float(_itm_s2) < 1.0:
                                # keep inhibitory-only, then scale to fraction s (s=0 == no_i_to_md)
                                _blk[:, _I] = float(_itm_s2) * (-torch.relu(-_blk[:, _I]))
                            else:
                                _blk[:, _I] = -torch.relu(-_blk[:, _I])
                    self.weight_hh.data[self.n_rnn:self.n_total, :] = _blk

                # 2026-07-15 DALE-MD-ADD (flag-guarded, default OFF -> byte-identical baseline).
                # The hybrid additive arm W_MD_to_PFC_add is ALSO a direct MD->PFC pathway
                # (add_offset = r_MD @ W_MD_to_PFC_add, injected into i_rec at ~L3355/L3374), but it was
                # never included in this function -> it is the ONLY MD->PFC route free to go NEGATIVE,
                # i.e. free to violate the exact rule the line above exists to enforce.
                # MEASURED CONSEQUENCE (canonical hybrid s21, (c) PHYSIO_MATRIX 2026-07-15 §10/§16/§17):
                # it learns a net-INHIBITORY DC on 99.7% of PFC (mean -33.9, monotonic E1 -16.9 ->
                # E25 -33.9), i.e. MD directly INHIBITING PFC. That single Dale violation explains
                # hybrid's E-FR collapse (1.89 Hz, 84% silent -> G2), its unmeasurable CV2 (median cell
                # fires 0-2 spikes/trial -> G4), and its icoh 0.87 (G6; arm-off: add_off -> 0.157 PASS).
                # r_MD >= 0 (a rate), so relu(W) >= 0 => add_offset >= 0 => the arm can only EXCITE.
                # Suppression remains available to the MULT arm (g<1), which is the biologically correct
                # division of labour: additive = glutamatergic drive, multiplicative = gain.
                if getattr(self, 'dale_md_add', False) and getattr(self, 'l_hybrid', False) \
                        and hasattr(self, 'W_MD_to_PFC_add') and self.W_MD_to_PFC_add is not None:
                    self.W_MD_to_PFC_add.data = torch.relu(self.W_MD_to_PFC_add.data)

                # Re-apply connectivity masks only if they exist (use_celltype_masks=True)
                # [FIX 2026-09-08 C04] skipped under functional_hh_mask (the mask is applied at point of use; this
                # in-place multiply was the x0.3/step decay site when md_binary_mask is off). Mirrors utils.py.
                if hasattr(self, 'pfc_mask') and self.pfc_mask is not None and not getattr(self, 'functional_hh_mask', False):
                    # Ensure masks are on the same device as weights
                    device = self.weight_hh.device

                    # Re-apply PFC circuit mask (PFC→PFC block only)
                    self.weight_hh.data[:self.n_rnn, :self.n_rnn] *= self.pfc_mask.to(device)

                    # Re-apply MD dual channel masks (MD→PFC blocks)
                    md1_start = self.n_rnn
                    md1_end = self.n_rnn + self.n_md1
                    md2_start = md1_end
                    md2_end = self.n_rnn + self.n_md

                    self.weight_hh.data[:self.n_rnn, md1_start:md1_end] *= self.md1_mask.to(device)
                    self.weight_hh.data[:self.n_rnn, md2_start:md2_end] *= self.md2_mask.to(device)
            else:
                # BASELINE E/I MODE: Simple Dale's law without cell-type masks
                # E neurons (first n_e): outgoing weights ≥ 0 (positive)
                # I neurons (n_e to n_rnn): outgoing weights ≤ 0 (negative)
                # MD neurons (n_rnn to n_total): excitatory (MD is glutamatergic)

                # E neurons: columns 0 to n_e → all positive
                self.weight_hh.data[:, :self.n_e] = torch.relu(self.weight_hh.data[:, :self.n_e])

                # I neurons: columns n_e to n_rnn → all negative
                self.weight_hh.data[:, self.n_e:self.n_rnn] = -torch.relu(-self.weight_hh.data[:, self.n_e:self.n_rnn])

                # MD neurons: columns n_rnn to n_total → all positive (glutamatergic)
                self.weight_hh.data[:, self.n_rnn:] = torch.relu(self.weight_hh.data[:, self.n_rnn:])

            # Zero MD→MD recurrence (both branches) — MD is feedforward only
            # Zhang 2025: x^MD = W^{PFC→MD} r^{PFC}, no MD self-connections
            if self.n_md > 0:
                self.weight_hh.data[self.n_rnn:, self.n_rnn:] = 0.0

            # Approved reversal-audit amendment: keep the original cortical recurrent block exact.
            if preserve_pfc_rec is not None:
                if preserve_pfc_rec.shape != (self.n_rnn, self.n_rnn):
                    raise ValueError('preserve_pfc_rec must match the PFC recurrent block')
                self.weight_hh.data[:self.n_rnn, :self.n_rnn].copy_(preserve_pfc_rec)

            # [TRN] Dale on the separate TRN weights (not in weight_hh): PFC-E -> TRN excitatory (>=0),
            # TRN -> MD inhibitory (<=0). Same -relu(-w) idiom as the interneuron columns above.
            if getattr(self, 'use_trn', False):
                self.W_pfc_to_trn.data = torch.relu(self.W_pfc_to_trn.data)
                self.W_trn_to_md.data = -torch.relu(-self.W_trn_to_md.data)

    def apply_eligibility_update(self, outcome, l_gain=None):
        """
        Apply eligibility-based update to fast weights after a trial.

        Three-factor rule: ΔW_fast = lr · L_gain · outcome · E_accumulated
        - E_accumulated: phase-gated eligibility trace (accumulated during forward pass)
        - outcome: trial-level reward signal (+1 correct, -1 incorrect, or graded)
        - L_gain: per-neuron consolidation factor from L-gating (optional)

        Also applies slow decay to fast weights to prevent unbounded drift.

        Args:
            outcome: float scalar — positive = reinforce, negative = suppress
            l_gain: optional [n_total] tensor — L-gating consolidation factor.
                    If None, uniform consolidation (no spatial selectivity).

        Returns:
            dict with diagnostic info (fast_weight_norm, elig_magnitude, etc.)
        """
        if not self.use_eligibility or not hasattr(self, '_elig_accumulated'):
            return {}

        with torch.no_grad():
            # Consolidation: L_gain modulates WHERE plasticity happens (per post-synaptic neuron)
            if l_gain is not None:
                # l_gain: [n_total] → broadcast to [n_total, 1] for row-wise scaling
                # (each row j of the weight matrix = synapses onto neuron j)
                consolidation = l_gain.unsqueeze(1)  # [N, 1]
                delta_w = self.lr_eligibility * outcome * consolidation * self._elig_accumulated
            else:
                delta_w = self.lr_eligibility * outcome * self._elig_accumulated

            # Apply Dale's law to delta: E columns stay positive, I columns stay negative
            # This ensures fast-weight updates don't violate excitation/inhibition constraints
            if self.use_cell_types:
                # After adding delta, re-enforce sign constraints
                self.weight_hh_fast += delta_w
                # E columns (pre-synaptic E neurons): fast weight should be ≥ 0
                e_idx = self.idx['E']
                self.weight_hh_fast.data[:, e_idx] = torch.relu(self.weight_hh_fast.data[:, e_idx])
                # I columns (PV, SOM, VIP): fast weight should be ≤ 0
                for i_type in ['PV', 'SOM', 'VIP']:
                    if i_type in self.idx:
                        i_idx = self.idx[i_type]
                        self.weight_hh_fast.data[:, i_idx] = -torch.relu(-self.weight_hh_fast.data[:, i_idx])
                # MD columns: ≥ 0 (glutamatergic)
                self.weight_hh_fast.data[:self.n_rnn, self.n_rnn:] = torch.relu(
                    self.weight_hh_fast.data[:self.n_rnn, self.n_rnn:])
            else:
                self.weight_hh_fast += delta_w

            # Slow decay: prevents unbounded drift over many trials
            self.weight_hh_fast *= self.fast_weight_decay

            # Connectivity mask: zero out blocked connections
            if hasattr(self, 'pfc_mask') and self.pfc_mask is not None:
                device = self.weight_hh_fast.device
                self.weight_hh_fast.data[:self.n_rnn, :self.n_rnn] *= self.pfc_mask.to(device)

                # [ZHANG-WIRING 2026-09-03] The three lines above used to be the ONLY connectivity
                # constraint on the fast matrix, and `weight_hh_fast` is ADDED to `weight_hh` in the
                # forward pass (:1917, :3794), so it is part of the effective recurrent operator, not a
                # diagnostic. It received the PFC mask and the E/I/MD sign constraints above but NOT the
                # MD CHANNEL masks and NOT the MD->MD zeroing that `weight_hh` gets at :3120-3121 and
                # :3140. So the fast matrix was free to grow MD1->VIP, MD2->PV and MD->SOM edges that the
                # slow matrix forbids, and MD->MD recurrence that Zhang's architecture excludes outright
                # ("MD as a feedforward structure devoid of lateral connectivity"; his mask sets
                # md1_md1 = md1_md2 = md2_md1 = md2_md2 = 0 and np.fill_diagonal(mask, 0),
                # tools.py:356-364, :433). The channel segregation the MD1/MD2 thesis rests on would have
                # held in one half of the effective matrix and not the other.
                # INERT ON EVERY EXISTING CHECKPOINT: `weight_hh_fast` is a registered buffer and is
                # absent from the canonical state_dicts (use_eligibility off), so no stored result
                # changes. This closes it before the first eligibility run rather than after.
                # APPLY THE MASK'S SUPPORT, NOT ITS VALUES, AND HERE IS WHY -- the first version of
                # this block used `*= self.md1_mask` and that was WRONG in exactly the way this whole
                # audit is about. `pfc_mask` is binary {0,1} (MEASURED), so the line above is
                # idempotent and safe. `md1_mask`/`md2_mask` are NOT: their unique values are
                # {0.0, 0.3, 1.0} (MEASURED on CANON_n1024_s42/checkpoint_E60), where 0.3 is the
                # md_e_rel INIT scale sitting on every excitatory row. This function runs once per
                # eligibility update, so a value-multiply would drive the fast MD->E block down by
                # 0.3 EVERY update -- reproducing the compounding decay that destroyed MD->pyramidal
                # in `weight_hh` (0.3 per site, 0.09 per optimizer step on train_step_shared).
                # The intent here is the one the original comment states, "zero out blocked
                # connections": a STRUCTURAL zeroing, not a rescaling. The fast weights are a plastic
                # delta on top of the slow matrix, which already carries the MD->E relative scale, so
                # re-applying an init scale to them would be wrong even if it did not compound.
                # `(mask != 0)` is idempotent, so this line is safe to run unboundedly often.
                md1_s = self.n_rnn
                md1_e = self.n_rnn + self.n_md1
                md2_e = self.n_rnn + self.n_md
                if getattr(self, 'md1_mask', None) is not None:
                    _s1 = (self.md1_mask.to(device) != 0).to(self.weight_hh_fast.dtype)
                    self.weight_hh_fast.data[:self.n_rnn, md1_s:md1_e] *= _s1
                if getattr(self, 'md2_mask', None) is not None:
                    _s2 = (self.md2_mask.to(device) != 0).to(self.weight_hh_fast.dtype)
                    self.weight_hh_fast.data[:self.n_rnn, md1_e:md2_e] *= _s2
            # MD->MD zeroing is NOT inside the pfc_mask guard: `weight_hh` zeroes it in BOTH the
            # cell-type and the baseline branch (:3137-3140), so the fast matrix must too, mask or not.
            if self.n_md > 0:
                self.weight_hh_fast.data[self.n_rnn:, self.n_rnn:] = 0.0

            # Diagnostics
            elig_mag = self._elig_accumulated.abs().mean().item()
            fast_norm = self.weight_hh_fast.norm().item()
            base_norm = self.weight_hh.data.norm().item()
            fast_ratio = fast_norm / (base_norm + 1e-8)
            delta_w_norm = delta_w.norm().item()

            # Sparsity of eligibility (fraction of near-zero entries)
            elig_sparsity = (self._elig_accumulated.abs() < 1e-6).float().mean().item()

            # Save for get_eligibility_diagnostics() to pick up
            self._last_outcome = float(outcome)
            self._last_delta_w_norm = delta_w_norm

            return {
                'elig_magnitude': elig_mag,
                'fast_weight_norm': fast_norm,
                'base_weight_norm': base_norm,
                'fast_to_base_ratio': fast_ratio,
                'elig_sparsity': elig_sparsity,
                'outcome': outcome,
                'delta_w_norm': delta_w_norm,
            }

    def get_eligibility_diagnostics(self):
        """Return current eligibility trace and fast-weight statistics."""
        if not self.use_eligibility:
            return {}
        diag = {}
        if hasattr(self, '_elig_accumulated'):
            e = self._elig_accumulated
            diag['elig_mean'] = e.mean().item()
            diag['elig_std'] = e.std().item()
            diag['elig_max'] = e.abs().max().item()
            diag['elig_sparsity'] = (e.abs() < 1e-6).float().mean().item()
        if hasattr(self, 'weight_hh_fast'):
            f = self.weight_hh_fast
            diag['fast_norm'] = f.norm().item()
            diag['fast_mean'] = f.mean().item()
            diag['fast_max'] = f.abs().max().item()
            diag['fast_nonzero'] = (f.abs() > 1e-8).sum().item()
            # Fast-to-slow weight ratio: how much is eligibility contributing?
            slow_norm = self.weight_hh.norm().item()
            diag['fast_to_slow_ratio'] = f.norm().item() / (slow_norm + 1e-8)
        # Outcome signal from last consolidation (saved in apply_eligibility_update)
        if hasattr(self, '_last_outcome'):
            diag['outcome_value'] = self._last_outcome
        if hasattr(self, '_last_delta_w_norm'):
            diag['delta_w_norm'] = self._last_delta_w_norm
        # Pre-synaptic trace z_pre stats (saved at end of forward_rnn)
        if hasattr(self, '_z_pre_stats'):
            diag.update(self._z_pre_stats)
        return diag

    def apply_lesion(self, lesion_type='none'):
        """
        Apply reversible lesion to specified neural population.

        Args:
            lesion_type: One of:
                'none'      - No lesion (restore full activity)
                'MD_full'   - Silence all MD neurons
                'MD1_only'  - Silence MD1 (→PV pathway, noise suppression)
                'MD2_only'  - Silence MD2 (→VIP pathway, signal amplification)
                'PV'        - Silence PV interneurons (requires use_cell_types=True)
                'SOM'       - Silence SOM interneurons
                'VIP'       - Silence VIP interneurons
                'PFC_I'     - Silence all PFC inhibitory neurons

        The mask is stored and applied during forward_rnn() after spike generation.
        Call apply_lesion('none') to restore normal activity.
        """
        # Always start with fresh mask of ones (on same device as weights)
        device = self.weight_hh.device
        mask = torch.ones(self.n_total, device=device)

        if lesion_type == 'none':
            self._lesion_mask = None
            self._lesion_type = 'none'
            print("Lesion cleared (no neurons silenced)")
            return

        if lesion_type == 'MD_full':
            # Zero out all MD neurons (indices n_rnn to n_total)
            mask[self.n_rnn:] = 0.0

        elif lesion_type == 'MD1_only':
            # Zero out MD1 only (first half of MD, →PV pathway)
            if self.use_cell_types:
                md1_start = self.n_rnn
                md1_end = self.n_rnn + self.n_md1
                mask[md1_start:md1_end] = 0.0
            else:
                # Even without cell types, we can split MD in half
                md1_end = self.n_rnn + self.n_md // 2
                mask[self.n_rnn:md1_end] = 0.0

        elif lesion_type == 'MD2_only':
            # Zero out MD2 only (second half of MD, →VIP pathway)
            if self.use_cell_types:
                md2_start = self.n_rnn + self.n_md1
                md2_end = self.n_rnn + self.n_md
                mask[md2_start:md2_end] = 0.0
            else:
                md2_start = self.n_rnn + self.n_md // 2
                mask[md2_start:] = 0.0

        elif lesion_type in ['PV', 'SOM', 'VIP']:
            if not self.use_cell_types:
                raise ValueError(f"Lesion '{lesion_type}' requires use_cell_types=True")
            mask[self.idx[lesion_type]] = 0.0

        elif lesion_type == 'PFC_I':
            # All inhibitory PFC neurons
            mask[self.n_e:self.n_rnn] = 0.0

        else:
            raise ValueError(f"Unknown lesion_type: {lesion_type}")

        self._lesion_mask = mask
        self._lesion_type = lesion_type
        n_silenced = (mask == 0).sum().item()
        print(f"Lesion applied: {lesion_type} ({n_silenced} neurons silenced)")

    def get_lesion_status(self):
        """Return current lesion configuration."""
        if hasattr(self, '_lesion_type'):
            return self._lesion_type
        return 'none'

    # ---------------- [MD-OUTPUT-KAPPA 2026-09-30] helpers (eirescue copy) ----------------
    def md_output_kappa_gate(self, block_id, trial_in_block):
        """Per-trial on/off in the switching protocol (block 0 = Context 1, 1 = Context 2, 2 = Context 1')."""
        if getattr(self, 'md_output_kappa', 0.0) <= 0.0:
            return False
        if self.md_output_kappa_blocks is not None and int(block_id) not in self.md_output_kappa_blocks:
            return False
        return self.md_output_kappa_block_trials <= 0 or int(trial_in_block) < self.md_output_kappa_block_trials

    def _mdk_trace(self, k, gate):
        """kappa's contribution to the MD trace used at substep k, exact for the psp filter rho <- (1-a) rho + s with
        s -> s + kappa on the window substeps [on, off) (inclusive of k), plus the decayed carry of a chained trial."""
        d = 1.0 - self._mdk_alpha
        val = self._mdk_carry0 * d ** (k + 1)
        if gate:
            a, b = self.md_output_kappa_win
            bb = min(k, b - 1)
            if bb >= a:
                val += self.md_output_kappa * d ** (k - bb) * (1.0 - d ** (bb - a + 1)) / (1.0 - d)
        return val

    def _mdk_validate(self):
        """Refuse configurations where adding the kappa current after the matmul would not equal W (r_MD + kappa)."""
        bad = []
        if not self.use_cell_types:
            bad.append('needs use_cell_types')
        if self.use_m_gating:
            bad.append('use_m_gating (m_gain would scale the MD presynaptic columns / PFC rows)')
        if getattr(self, 'tc_delay', 0) > 0:
            bad.append('tc_delay > 0 (the MD->PFC synaptic current is delayed)')
        if getattr(self, 'l_hadamard', False) or getattr(self, 'l_divnorm', False):
            bad.append('l_hadamard / l_divnorm')
        if getattr(self, 'l_coincidence_gain', False) or getattr(self, 'l_raw_md', False):
            bad.append('l_coincidence_gain / l_raw_md (gain source is not the psp trace)')
        if self.use_l_gating and not getattr(self, 'l_additive', False) and not getattr(self, 'gain_ee_only', False):
            bad.append('multiplicative gain without gain_ee_only (g_post would scale the MD->PV/VIP current after the matmul)')
        # [REVIEW D.2026-09-30s] three configurations the guard let through although kappa is not exact / MD not isolated there.
        if self.use_l_gating and not getattr(self, 'l_zhang', False):
            bad.append('L-gating without l_zhang (the low-rank gain path is not validated)')
        if (self.use_l_gating and getattr(self, 'l_additive', False) and not getattr(self, 'l_zhang_faithful', False)
                and not getattr(self, 'ungated_pfc_to_md', False)):
            bad.append('non-faithful l_additive without ungated_pfc_to_md (the pre-matmul offset carries kappa into the MD rows)')
        if getattr(self, 'gradient_checkpointing', False):
            bad.append('gradient_checkpointing (the frame closure is recomputed in backward after the per-forward kappa '
                       'state _mdk_w_last / _mdk_fb has been cleared, and with the final frame index t)')
        if bad:
            raise NotImplementedError('[MD-OUTPUT-KAPPA] not validated for this configuration: ' + '; '.join(bad))
        self._mdk_checked = True

    def _md_loop_delayed_r_MD(self, r_MD_now):
        """Route 2: return the MD->PFC feedback signal delayed by md_loop_delay substeps.

        Called ONCE per substep (at the top of _compute_gated_recurrence). When
        md_loop_delay == 0 this is a pure pass-through (byte-identical canonical path).
        When >0, maintains a per-trial ring buffer of past r_MD values; early substeps
        (before the buffer fills) warm-fill with the current value so they see the
        current r_MD (no NaNs). Buffer is (re)allocated to match current B/device/dtype
        and is reset at the start of each forward_rnn call.

        NOTE: only the MD->PFC limb is delayed (sufficient to set the loop period per
        the handoff spec). The PFC->MD limb (weight_hh rows for MD) is left instantaneous.
        This adds NO oscillatory drive; ringing must emerge from loop gain at scale.
        """
        if self.md_loop_delay <= 0:
            return r_MD_now
        D = self.md_loop_delay
        # (Re)build the ring if missing or shape/device/dtype changed (e.g. new batch size).
        if (self._md_loop_ring is None
                or self._md_loop_ring.shape[0] != D
                or self._md_loop_ring.shape[1] != r_MD_now.shape[0]
                or self._md_loop_ring.shape[2] != r_MD_now.shape[1]
                or self._md_loop_ring.device != r_MD_now.device
                or self._md_loop_ring.dtype != r_MD_now.dtype):
            # Warm-fill with the current value so early substeps see current r_MD.
            self._md_loop_ring = r_MD_now.detach().unsqueeze(0).repeat(D, 1, 1)
            self._md_loop_ring_pos = 0
            self._md_loop_ring_warm = 0
        # Read the oldest slot (the value from D substeps ago), then overwrite it with now.
        # With a length-D ring read-then-write at the same cursor, the read returns the
        # value written D writes earlier == D substeps ago.
        pos = self._md_loop_ring_pos
        if self._md_loop_ring_warm < D:
            # Buffer not yet full: still warming, return current value (slot holds warm-fill).
            delayed = r_MD_now
        else:
            delayed = self._md_loop_ring[pos].clone()
            # [md_loop_grad_bypass, default OFF] Straight-through estimator: keep the DELAYED value in
            # the forward pass (loop dynamics unchanged) but route the GRADIENT through the current,
            # non-detached r_MD. Without this, the ring stores .detach()ed values, so under
            # md_loop_delay>0 the gradient INTO r_MD (MD spikes, the PFC->MD block, MD input weights) is
            # cut after the D-substep warmup. [CORRECTED 2026-09-08 C02, MEASURED] W_MD_to_pfc itself is
            # NOT affected: h_fb = r_MD_delayed @ W keeps W on the graph every substep (grad 1289 vs 1294). The
            # bypass restores a per-substep gradient (an instantaneous-loop approximation of the true
            # delayed gradient; exact for slowly-varying r_MD). Opt-in so the default is byte-identical.
            if getattr(self, 'md_loop_grad_bypass', False):
                delayed = delayed.detach() + (r_MD_now - r_MD_now.detach())
        self._md_loop_ring[pos] = r_MD_now.detach()
        self._md_loop_ring_pos = (pos + 1) % D
        self._md_loop_ring_warm = min(self._md_loop_ring_warm + 1, D)
        return delayed

    def _tc_loop_delayed(self, i_pfc_from_md_now):
        """Delay the MD->PFC SYNAPTIC current by `tc_delay` substeps. Same ring as _ct_loop_delayed."""
        D = getattr(self, 'tc_delay', 0)
        if D <= 0:
            return i_pfc_from_md_now
        x = i_pfc_from_md_now
        if (self._tc_ring is None or self._tc_ring.shape[0] != D
                or self._tc_ring.shape[1] != x.shape[0] or self._tc_ring.shape[2] != x.shape[1]
                or self._tc_ring.device != x.device or self._tc_ring.dtype != x.dtype):
            self._tc_ring = x.detach().unsqueeze(0).repeat(D, 1, 1)
            self._tc_ring_pos = 0; self._tc_ring_warm = 0
        pos = self._tc_ring_pos
        delayed = x if self._tc_ring_warm < D else self._tc_ring[pos].clone()
        if self._tc_ring_warm >= D and getattr(self, 'tc_delay_grad_bypass', False):
            delayed = delayed.detach() + (x - x.detach())   # [FIX 2026-09-08 C01] straight-through, forward unchanged
        self._tc_ring[pos] = x.detach()
        self._tc_ring_pos = (pos + 1) % D
        self._tc_ring_warm = min(self._tc_ring_warm + 1, D)
        return delayed

    def _ct_loop_delayed(self, i_md_now):
        """Delay the CORTICOTHALAMIC drive (the MD rows of i_rec) by `ct_delay` substeps.

        Mirrors _md_loop_delayed_r_MD / _epv_loop_delayed exactly: per-trial ring buffer, warm-fill
        with the current value so early substeps see current drive, read-then-write at one cursor so
        the read returns the value from D writes (== D substeps) earlier. ct_delay == 0 is a pure
        pass-through and is byte-identical to every run made before this existed.

        WHY: md_loop_delay delays MD->PFC. This delays PFC->MD. Together they set the loop ASYMMETRY,
        which is what a directed lag measures. Values are detached, so after warm-up the PFC->MD
        weight block receives NO task gradient unless ct_delay_grad_bypass is set ([FIX 2026-09-08 C01]).
        """
        D = getattr(self, 'ct_delay', 0)
        if D <= 0:
            return i_md_now
        if (self._ct_ring is None
                or self._ct_ring.shape[0] != D
                or self._ct_ring.shape[1] != i_md_now.shape[0]
                or self._ct_ring.shape[2] != i_md_now.shape[1]
                or self._ct_ring.device != i_md_now.device
                or self._ct_ring.dtype != i_md_now.dtype):
            self._ct_ring = i_md_now.detach().unsqueeze(0).repeat(D, 1, 1)
            self._ct_ring_pos = 0
            self._ct_ring_warm = 0
        pos = self._ct_ring_pos
        delayed = i_md_now if self._ct_ring_warm < D else self._ct_ring[pos].clone()
        if self._ct_ring_warm >= D and getattr(self, 'ct_delay_grad_bypass', False):
            delayed = delayed.detach() + (i_md_now - i_md_now.detach())   # [FIX 2026-09-08 C01] straight-through, forward unchanged
        self._ct_ring[pos] = i_md_now.detach()
        self._ct_ring_pos = (pos + 1) % D
        self._ct_ring_warm = min(self._ct_ring_warm + 1, D)
        return delayed

    def _epv_loop_delayed(self, i_now):
        """STAGE-0 PING: return the ROUTE1 PV->E fast current delayed by e_pv_loop_delay
        substeps via a per-trial ring buffer. Mirrors _md_loop_delayed_r_MD.

        Called once per substep from the ROUTE1 fast-stream block, only when the PV->E
        fast limb is active. e_pv_loop_delay == 0 -> pure pass-through (byte-identical
        baseline). When >0, maintains a length-D ring of past PV->E currents; early
        substeps warm-fill with the current value (no NaNs). The DELAY sets the E-PV loop
        period; the decay (pv_gaba_tau) sets amplitude. Stored values are detached (the
        fast limb contributes no gradient after warmup: this protects the loop structure
        from being flattened into a static clamp, and with --freeze_epv_loop the E-PV
        weight blocks are frozen anyway). Buffer is reset at the start of each forward_rnn.
        """
        D = getattr(self, 'e_pv_loop_delay', 0)
        if D <= 0:
            return i_now
        if not self._epv_delay_printed:
            print(f"  [PING] e_pv_loop_delay={D} active (PV->E fast limb read {D} substeps ago "
                  f"-> E<->PV loop period ~{2*D*self.dt*1000:.0f}ms)")
            self._epv_delay_printed = True
        # (Re)build the ring if missing or shape/device/dtype changed (e.g. new batch size).
        if (self._epv_ring is None
                or self._epv_ring.shape[0] != D
                or self._epv_ring.shape[1] != i_now.shape[0]
                or self._epv_ring.shape[2] != i_now.shape[1]
                or self._epv_ring.device != i_now.device
                or self._epv_ring.dtype != i_now.dtype):
            self._epv_ring = i_now.detach().unsqueeze(0).repeat(D, 1, 1)
            self._epv_ring_pos = 0
            self._epv_ring_warm = 0
        pos = self._epv_ring_pos
        if self._epv_ring_warm < D:
            delayed = i_now                      # buffer not yet full -> current value
        else:
            delayed = self._epv_ring[pos].clone()  # value from D substeps ago
        self._epv_ring[pos] = i_now.detach()
        self._epv_ring_pos = (pos + 1) % D
        self._epv_ring_warm = min(self._epv_ring_warm + 1, D)
        return delayed

    def _faithful_add_current(self, h_fb, g_post):
        """[ADD-FORM SWITCH 2026-09-17] The Eq (5)/(S15) additive current, one place, one definition.

        Selected by hp['faithful_add_form']; see scratchpad/add_form_switch.py for why each exists.
          'rawh' -> h_fb          pre-activation, signed, unbounded   (empirically dead: E 0.3 Hz)
          'g'    -> g_post        post-sigmoid, (0,1), rests 0.5      (Zhang Supp Note 4 reading)
          'gm1'  -> g_post - 1    (-1,0) under the sigmoid gate       (pre-2026-09-17 behaviour)
          'gc'   -> g_post - 0.5  zero-mean about the resting gain

        Both the pure-additive arm (Eq 5) and the hybrid arm (Eq S15) call THIS, so they can never
        disagree about what "the additive current" is again -- they did, and it was a real bug
        (ledger D.2026-09-17g).

        The MD block is zeroed for every form. (g_post-1) happened to be zero there already because
        g_post is pinned to 1.0 on MD units; raw h and plain g are not, and an un-zeroed offset leaks
        current into MD.
        """
        _form = getattr(self, 'faithful_add_form', None)
        if not _form:
            try:
                _form = str(self.hp.get('faithful_add_form', 'rawh') or 'rawh')
            except Exception:
                _form = 'rawh'
        if _form == 'hc':
            # [EQ 5 CENTRED 2026-09-17] Supp Note 4's ADDITIVE subsection (p.61) derives E[h_i] = 0 from
            # a RAW feedback vector. Our W_MD_to_pfc is 74.66% negative, so E[h] < 0 and that premise
            # fails -- which is why raw h silences cortex. Restore the premise rather than change the
            # nonlinearity: subtract the DC and keep magnitude and variance untouched. Measured
            # healthiest of every form (32.63 Hz vs 16.03 for g, 0.23 for rawh).
            # Centre over the PFC block ONLY: the MD block is zeroed below, and averaging it in would
            # bias the mean exactly as it biased the [GATING] statistic (ledger D.2026-09-17k).
            if h_fb is None:
                _out = None
            else:
                _hp = h_fb[:, :self.n_pfc]
                _out = h_fb - _hp.mean(dim=1, keepdim=True)
        elif _form == 'relu':
            # [NOTE 6 2026-09-17] Supp Note 6 p.64 makes h non-negative by ASSUMING purely excitatory
            # MD->PFC weights. Ours are 74.66% negative, so the assumption fails and raw h injects a
            # net-inhibitory current. Rectifying keeps the paper's "+h" form while restoring the
            # precondition it depends on. Proxy for Dale-constraining W_MD_to_pfc; NOT identical to it,
            # because the structural fix would also change g and therefore the multiplicative arm.
            _out = torch.nn.functional.relu(h_fb) if h_fb is not None else None
        elif _form == 'g' and g_post is not None:
            _out = g_post
        elif _form == 'gm1' and g_post is not None:
            _out = g_post - 1.0
        elif _form == 'gc' and g_post is not None:
            _out = g_post - 0.5
        else:
            _out = h_fb
        if _out is None:
            # [REVIEW FIX 2026-09-17] Do NOT return None and do NOT silently skip the arm.
            # The Eq(S15) caller does `i_rec = i_rec + _tied_off` with no None guard, so returning
            # None raises a bare TypeError hours into a run; and adding a guard there would silently
            # turn a hybrid run into a pure-multiplicative one, which is the far worse failure (a
            # null instead of an error -- the class that cost this project twice today).
            # A faithful arm with no source signal is a CONFIGURATION error: say so, loudly, at step 1.
            raise RuntimeError(
                "faithful_add_form=%r has no source tensor: h_fb is %s and g_post is %s. "
                "The faithful arms require --l_zhang (h_fb is only built on that branch). "
                "Refusing to silently skip the additive arm." %
                (_form, 'None' if h_fb is None else 'set', 'None' if g_post is None else 'set'))
        _out = _out.clone()
        _out[:, self.n_pfc:] = 0.0
        # [FAITHFUL ADD SCALE 2026-09-17] Unit calibration, not a change to the equation's form.
        # The paper prescribes no coefficient on h -- correct for ITS h, a current from an
        # excitatory FNN. Ours is r_MD @ W_MD_to_pfc, a gain PRE-ACTIVATION matrix deliberately
        # not Dale-constrained (74.66% negative, PFC column sums about -23), whose magnitude was
        # never calibrated against the recurrent current. Without this, P0 measured 0.004-0.215
        # and could not be moved at all: the gain channel was structurally absent from every
        # faithful hybrid. Default 1.0 = byte-identical. Both arms still come from ONE projection.
        _sc = float(getattr(self, 'faithful_add_scale', 1.0) or 1.0)
        if _sc != 1.0:
            _out = _out * _sc
        try:
            self._last_add_abs = float(_out[:, :self.n_pfc].abs().mean().detach())
            # [P0 SAMPLING FIX 2026-09-18] Accumulate across substeps. The _last_* value is ONE
            # substep out of 820 and the final substep of a batch is the response epoch, which is
            # precisely not a typical one. P0 certifies the canonical model, so it must be a mean.
            self._p0_add_sum = getattr(self, '_p0_add_sum', 0.0) + self._last_add_abs
            self._p0_add_n = getattr(self, '_p0_add_n', 0) + 1
            self._last_add_mean = float(_out[:, :self.n_pfc].mean().detach())
        except Exception:
            pass
        return _out

    def _md_drive_norm_div(self, spikes):
        """FIX A [md_drive_norm, default OFF]: 1/K_active^p divisor for the additive MD->PFC drive.
        The additive offset (g-1.0) is a COMMON-MODE current shared across PFC cells; its amplitude
        grows with the number of ACTIVE MD inputs (= MD rate x count), which is what over-synchronizes
        the cortex at biological MD (see (c) desync_solution.md, Fix 3). Dividing by K_active^p
        (p=0.5 = balanced-network 1/sqrt(K)) makes the common-mode amplitude rate/count-invariant,
        cancelling the over-sync at the source. Renart 2010; van Vreeswijk & Sompolinsky 1996.
        Returns None when OFF so the additive path is byte-identical to before.
        """
        _p = self.hp.get('md_drive_norm', 0.0)
        if not _p or _p <= 0.0:
            return None
        # W_MD_to_pfc is dense (every MD -> every PFC) so K_active is the same for all PFC cells
        # in a batch element = total active MD count this substep. [B, 1], broadcast over neurons.
        # DETACH: the divisor is a STRUCTURAL normalization constant (matches the fixed 1/sqrt(K)
        # weight scaling of balanced networks), NOT a differentiable quantity. Detaching keeps the
        # full gradient on the additive offset (g-1.0) while preventing a spurious gradient path
        # through the MD spike count (which would let the network game the normalization).
        k_active = spikes[:, self.n_pfc:].detach().sum(dim=1, keepdim=True).clamp(min=1.0)  # [B, 1]
        div = k_active ** _p
        # One-shot diagnostic: accumulate K_active over the first ~80 substeps so the reported
        # value reflects ACTIVE epochs (MD firing), not just the quiet first substep (K=1). This
        # proves the normalization does real work (divisor > 1 when MD drives the common mode).
        if not getattr(self, '_mdn_logged', False):
            self._mdn_k_sum = getattr(self, '_mdn_k_sum', 0.0) + float(k_active.mean().item())
            self._mdn_k_n = getattr(self, '_mdn_k_n', 0) + 1
            if self._mdn_k_n >= 80:
                mk = self._mdn_k_sum / self._mdn_k_n
                print(f"  [md_drive_norm] FIX A ACTIVE: additive MD drive / K_active^{_p:.2f} "
                      f"(mean K_active over first {self._mdn_k_n} substeps={mk:.2f}, "
                      f"mean divisor={mk**_p:.2f}x)")
                self._mdn_logged = True
        return div


    def _v2_balanced_map(self, W):
        """[V2 F2b] Rescale the E columns of the (masked) gain arm so every E cell has the same total MD2 weight
        (the population mean). Weight normalisation: differentiable, functional, never in place."""
        _n1 = getattr(self, 'n_md1', self.n_md // 2); _ne = self.n_e
        _s = W[_n1:, :_ne].abs().sum(dim=0)
        _k = _s.mean() / _s.clamp_min(1e-12)
        return torch.cat([W[:, :_ne] * _k.unsqueeze(0), W[:, _ne:]], dim=1)

    @torch.no_grad()
    def v2_commit_gbar(self):
        """[V2 F2] fold this forward's mean E gain into gbar_e (first commit sets it). Called by train_step_shared only."""
        if getattr(self, 'gain_es_lambda', 0.0) == 0.0:
            return None
        if not self._gbar_cnt:
            raise RuntimeError('[V2 F2] a training forward ran but the F2 block never executed (gain_ee_only block skipped: '
                               'l_additive / hadamard path?): --gain_es_lambda would be dead code')
        _m = self._gbar_acc / self._gbar_cnt
        if bool(torch.isnan(self.gbar_e).any()):
            self.gbar_e.copy_(_m)
        else:
            self.gbar_e.mul_(1.0 - self.gain_es_momentum).add_(self.gain_es_momentum * _m)
        self._gbar_acc = None; self._gbar_cnt = 0; self._gbar_commits += 1
        if self._gbar_commits <= 2:
            print('[V2 F2 LIVE] gbar_e commit %d: mean %.4f min %.4f max %.4f' % (self._gbar_commits, float(self.gbar_e.mean()),
                  float(self.gbar_e.min()), float(self.gbar_e.max())), flush=True)
        return float(self.gbar_e.mean())

    def _masked_arm(self, W, sign=True):
        """Apply the structural arm mask and (optionally) the E-column sign constraint to an
        MD->PFC arm, FUNCTIONALLY. Returns W unchanged unless the flags are on.

        W is [n_md, n_total] with rows = PRESYNAPTIC MD and cols = POSTSYNAPTIC PFC. NOTE THIS IS
        TRANSPOSED relative to weight_hh, where weight_hh[i, j] is from j to i. An implementation
        that assumes one convention for both reads the wrong axis and returns confident garbage.

        mask_md_arms   binary cell-type + channel mask, so MD1 modulates only what md1_mask says
                       it contacts and MD2 likewise. Masked columns get h_fb = 0, hence
                       g = softplus(l_gain_bias) = 1.0, i.e. NOT MODULATED rather than ablated.
        md_arm_e_nonneg  non-negativity on the EXCITATORY columns of the GAIN arm only.
                       WHY ONLY E, AND WHY NOT A GLOBAL abs(). Zhang enforces sign with
                       `effective_weights = torch.abs(self.weight) * self.mask` (rnn_ei1.py:96),
                       but there the matrix is a Dale-constrained RECURRENT weight matrix where
                       the sign IS the biological claim (excitatory vs inhibitory identity). Here
                       W_MD_to_pfc is a projection producing a MODULATORY SCALAR, where sign means
                       DIRECTION OF MODULATION, not cell identity. Porting that line literally
                       transfers the syntax and drops the semantics, and it would force g >= 1
                       everywhere, i.e. MD could only ever amplify -- contradicted by our own
                       measured l_g_mean 0.8307 at E1 / 0.9483 at E5 with l_g_min 0.0151.
                       The additive arm does NOT rescue that: an added negative current cannot
                       reproduce a multiplicative gain below 1, and the two diverge exactly where
                       the recurrent input is large.
                       Constraining E only removes the one measured contradiction with our own
                       thesis -- frac_negative E 0.5615 vs PV 0.0000, i.e. MD LOWERS pyramidal
                       gain while saturating interneuron gain, a net-inhibitory MD against
                       "MD amplifies PFC" -- while leaving sub-1 gains reachable on the
                       interneuron columns. Adjudicated with the second-opinion lane 2026-09-03.
        """
        if getattr(self, 'mask_md_arms', False) and hasattr(self, 'md_arm_mask'):
            W = W * self.md_arm_mask.to(W.device)
        if sign and getattr(self, 'md_arm_e_abs', False) and self.idx is not None and 'E' in self.idx:
            # [MD-ARM-E-ABS] |W| on the E columns: sign forced positive, magnitude learnable, gradient never cut.
            _e_abs = self.idx['E'].to(W.device)
            _keep_abs = torch.ones(W.shape[1], dtype=torch.bool, device=W.device)
            _keep_abs[_e_abs] = False
            W = torch.where(_keep_abs.unsqueeze(0), W, torch.abs(W))
        if sign and getattr(self, 'md_arm_e_nonneg', False) and self.idx is not None and 'E' in self.idx:
            _e = self.idx['E'].to(W.device)
            _keep = torch.ones(W.shape[1], dtype=torch.bool, device=W.device)
            _keep[_e] = False
            W = torch.where(_keep.unsqueeze(0), W, torch.relu(W))
        return W

    def _compute_gated_recurrence(self, spikes, psp_trace, v, x_std=None):
        """
        L×M gated recurrent current. Only called when use_l_gating or use_m_gating is True.

        L-gating (symmetric):  i_rec = (spikes * g) @ W^T * g
        L-gating (asymmetric): i_rec = (spikes * g_pre) @ W^T * g_post
        M-gating: phase-binned diagonal gain from Hebbian activity traces (no gradient)
        Combined: i_rec = (spikes * g_pre * m_gain) @ W^T * g_post

        Optional PFC summary: h(t) = tanh(r_MD @ W_MD_to_h + r_PFC_compressed @ W_PFC_to_h)

        Returns:
            i_rec: [B, n_total] recurrent current
        """
        effective_spikes = spikes

        # Route 2: advance the MD-loop ring buffer ONCE per substep and obtain the
        # (possibly delayed) MD->PFC feedback. md_loop_delay==0 -> identity pass-through.
        # [l_raw_md 2026-06-18, default OFF] raw spikes vs ~10ms MD PSP. Single switch -> both arms
        # (r_MD for the mult gain at L2360 AND r_MD_add for the additive offset at L2596 read this).
        _md_fb_src = spikes[:, self.n_pfc:] if getattr(self, 'l_raw_md', False) else psp_trace[:, self.n_pfc:]
        if getattr(self, 'gain_via_md2_stp', False):
            # [V2 F3] MD2 half of the gain source: PSP-filtered (MD2 spikes * u * x / U). `spikes` here IS spikes_for_rec
            # (forward_rnn passes it), whose MD2 columns are already raw * u_md_vip * x_md_vip. /U makes an isolated spike
            # from rest weigh 1, the raw trace's unit, so warm starts keep their scale. Seeded from psp_trace (which already
            # holds the latest spikes) on the first substep, when STP is at rest (u=U, x=1) and the two traces are equal.
            _n1f = getattr(self, 'n_md1', self.n_md // 2)
            _lo2 = self.n_pfc + _n1f
            _a = self._v2_alpha_psp
            if torch.is_tensor(_a) and _a.numel() > 1:
                _a = _a.reshape(-1)[_lo2:self.n_pfc + self.n_md]
            _eff = spikes[:, _lo2:self.n_pfc + self.n_md] / float(self.U_md_vip)
            if self._f3_trace is None or self._f3_trace.shape != _eff.shape or self._f3_trace.device != _eff.device:
                self._f3_trace = psp_trace[:, _lo2:self.n_pfc + self.n_md]
            else:
                self._f3_trace = (1 - _a) * self._f3_trace + _eff
            if self._v2_probe is not None:
                self._v2_probe.append(('f3', spikes[:, _lo2:self.n_pfc + self.n_md].detach().cpu(),
                                       psp_trace[:, _lo2:self.n_pfc + self.n_md].detach().cpu(), self._f3_trace.detach().cpu()))
            _md_fb_src = torch.cat([_md_fb_src[:, :_n1f], self._f3_trace], dim=1)
        _mdk_fb = getattr(self, '_mdk_fb', None)   # [MD-OUTPUT-KAPPA] None unless kappa > 0 (forward_rnn sets it per substep)
        if _mdk_fb is not None:
            _md_fb_src = _md_fb_src + _mdk_fb       # MD OUTPUT as the MD->PFC gain/add arms read it; MD rows never see this
        if getattr(self, 'l_coincidence_gain', False):
            # Fast supralinear COINCIDENCE trace of RAW MD spikes -> drives the MULT gain only; the
            # rate-like _md_fb_src still drives the additive offset (clean drive-vs-configuration split).
            # Both are delayed together by md_loop_delay through the SAME ring (concat/split) so their
            # timing is matched. Coincidence is timing-sensitive: at fixed spike COUNT a fast trace that
            # is then raised to coinc_power integrates HIGHER when spikes cluster than when they spread
            # (L2 > L1 concentration), so scrambling MD timing at fixed rate moves the gain -- the exact
            # dependence the rate-driven gain lacks. When the flag is OFF this branch is skipped entirely
            # and the path is byte-identical to canonical.
            _md_raw = spikes[:, self.n_pfc:]
            if (self._md_coinc_fast is None or self._md_coinc_fast.shape != _md_raw.shape
                    or self._md_coinc_fast.device != _md_raw.device):
                self._md_coinc_fast = torch.zeros_like(_md_raw)
            self._md_coinc_fast = self._coinc_decay * self._md_coinc_fast + _md_raw
            _coinc = self._md_coinc_fast ** self.coinc_power
            _combined = self._md_loop_delayed_r_MD(torch.cat([_md_fb_src, _coinc], dim=1))
            _r_MD_delayed = _combined[:, :self.n_md]   # rate -> additive offset
            _r_MD_gain = _combined[:, self.n_md:]      # coincidence -> multiplicative gain
        else:
            _r_MD_delayed = self._md_loop_delayed_r_MD(_md_fb_src)
            _r_MD_gain = _r_MD_delayed

        # --- STD on E neurons (same as default path) ---
        if self.use_std and self.use_cell_types and x_std is not None:
            effective_spikes = effective_spikes.clone()
            e_idx = self.idx['E']
            effective_spikes[:, e_idx] = effective_spikes[:, e_idx] * x_std[:, e_idx]

        # [UNGATED-PFC->MD 2026-09-04 v2, MATMUL SPLIT] Snapshot the PRE-GAIN spikes.
        # Captured HERE, i.e. AFTER the STD normalisation but BEFORE any gain (g_pre, the additive
        # offset, or m_gain) touches effective_spikes. STD is input normalisation, not the MD-derived
        # gain, so "ungated" means "without the gain", not "without normalisation".
        # THE v1 IMPLEMENTATION WAS A NO-OP TWICE OVER AND THIS IS WHY: it pinned g_pre's MD COLUMNS,
        # but g_zhang[:, n_pfc:] = 1.0 already pins them unconditionally, so the clone was bit-identical.
        # More fundamentally it pinned the WRONG AXIS -- the loop runs through the PFC COLUMNS (gated
        # PFC spikes driving MD through a full-width matmul), which no column mask on MD can reach.
        # The only place the two drives are separable is the MATMUL, by POST ROW, which is where this
        # version acts. Acting there also covers ALL FOUR gain sites at once (l_zhang mult :3852,
        # additive offset :3840 and :3907, diagonal :3909) because every one of them funnels into
        # effective_spikes, and both the standard and Hadamard matmul branches, because both write i_rec.
        _raw_pre_gain = effective_spikes.clone() if (getattr(self, 'ungated_pfc_to_md', False)
                                                     or getattr(self, 'gain_ee_only', False)) else None

        # --- L-gating: MD-controlled gain ---
        # Compute control signal h(t) first (shared by both diagonal and Hadamard)
        g_pre = None
        g_post = None
        l_hadamard_active = False  # Track whether Hadamard computed i_rec
        # [EQ5 GUARD 2026-09-17] h_fb is assigned only on the l_zhang branch below.
        # The faithful ADDITIVE post-injection must test for it without assuming it is bound.
        h_fb = None
        h_control = None  # Control signal, used by Hadamard branch below
        if self.use_l_gating:
            r_MD = _r_MD_gain  # [B, n_md] — mult gain input: coincidence trace when l_coincidence_gain else delayed rate

            if getattr(self, 'l_zhang', False):
                # ZHANG MODE: direct MD→PFC projection, no low-rank bottleneck
                # h_fb = r_MD @ W_MD_to_pfc [B, n_total] — full-rank (up to min(n_md, n_total))
                # Symmetric gain: g_pre = g_post = softplus(h_fb + bias)
                # Equivalent to (W ⊙ g*g^T) @ r — the rank-1 outer-product mask of
                # ZHANG et al., bioRxiv 2025.07.11.663676, **Eq (6) p.4** (L = h h^T).
                # [CITATION FIX 2026-08-21b] Name the PREPRINT, not the Nat Commun paper. Zhang et al.
                # 2025 Nat Commun (the PFC-MD paper whose config and task we vendor) contains NO
                # multiplicative coupling anywhere: MD enters ADDITIVELY at its Eq (4) p.18, and its only
                # use of 'multiplicative' is a gain on MD's own rate (p.6). Two different Zhang papers,
                # two different couplings; cite NC Eq (4) p.18 for the additive arm and the architecture.
                # [ARM MASK 2026-09-03] applied FUNCTIONALLY, never in place, so it cannot
                # compound the way the weight_hh mask re-application did (x0.09/step, A1).
                if getattr(self, 'gain_src_md2', False):   # 2026-09-28: the gain is sourced from MD2 only (D2 route)
                    _h1 = self.n_md // 2
                    _Wg = self._masked_arm(self.W_MD_to_pfc)
                    if getattr(self, 'gain_balanced_map', False):
                        _Wg = self._v2_balanced_map(_Wg)   # [V2 F2b]
                    h_fb = torch.cat([torch.zeros_like(r_MD[:, :_h1]), r_MD[:, _h1:]], dim=1) @ _Wg
                else:
                    h_fb = r_MD @ self._masked_arm(self.W_MD_to_pfc)  # [B, n_total] — direct, no intermediate K-dim
                # Perturbation hook: state noise (add noise BEFORE softplus)
                _sn = getattr(self, '_state_noise_std', 0.0)
                if _sn > 0.0:
                    h_fb = h_fb + torch.randn_like(h_fb) * _sn
                # Controller drift: fixed per-trial noise (set externally per batch)
                # Unlike _state_noise_std (redrawn each substep), drift is constant within a trial
                _drift_noise = getattr(self, '_controller_drift_noise', None)
                if _drift_noise is not None:
                    h_fb = h_fb + _drift_noise
                # Perturbation hook: forced L-gain (bypass normal computation)
                _forced = getattr(self, '_forced_l_gain', None)
                if _forced is not None:
                    g_zhang = _forced.unsqueeze(0).expand(h_fb.shape[0], -1)
                else:
                    # [ZHANG #9 2026-09-04] MONOTONIC LOGISTIC SIGMOID ON THE FEEDBACK TERM.
                    # Preprint, verbatim: "if the RNN-FNN weights are not purely excitatory, we can also impose a
                    # monotonic logistic sigmoid function to the feedback term to assure the gating coefficients are
                    # non-negative." OUR GAIN ARM IS NOT PURELY EXCITATORY (29-64% negative on E), so his condition
                    # applies. softplus already assures non-negativity, so this is NOT a fidelity gap -- but our
                    # clamp(softplus, 0, l_gain_max) is a HARD ceiling and ~70% of PV/SOM/VIP cell-substeps sit
                    # EXACTLY at l_gain_max carrying ZERO gradient, i.e. interneuron gain is a hyperparameter rather
                    # than an MD-driven signal. A smoothly bounded link removes that saturation.
                    # Form: g = gmin + (gmax-gmin)*sigmoid(h_fb + bias), monotonic, bounded, never saturating hard.
                    if getattr(self, 'zhang_sigmoid_gate', False):
                        _lo = float(getattr(self, 'l_gain_min', 0.0))
                        _hi = float(getattr(self, 'l_gain_max', 5.0))
                        # [FIX 2026-09-08 C12] link-specific bias so g(h=0) = 1. Reusing the softplus bias 0.541 gave
                        # g(0) = 3.16 on [0, 5], i.e. masked / ablated / MD-silent cells were scaled x10, not unmodulated.
                        _p = (0.5 - _lo) / max(_hi - _lo, 1e-9)  # [ZHANG REST 2026-09-17] g(0)=0.5 so L = g g^T rests at 0.25 (Supp Note 4 p.62: E[h]=0.5, E[h_i h_j]=0.25). Was 1.0, which is incompatible with the paper's own 1/16 = (E[h^2])^2 speedup derivation.
                        if not (0.0 < _p < 1.0):
                            raise ValueError(f'zhang_sigmoid_gate needs l_gain_min < 0.5 < l_gain_max, got [{_lo}, {_hi}]')
                        g_zhang = _lo + (_hi - _lo) * torch.sigmoid(h_fb + math.log(_p / (1.0 - _p)))
                        if getattr(self, 'e_gain_link', 'sigmoid') == 'relu':
                            # 2026-09-28 Zhang mult p62: no sigmoid where W^{FNN->RNN} is purely excitatory (E arm under
                            # md_arm_e_abs) -> p37 ReLU link on E, zero at MD silence. torch.cat, not in-place (autograd).
                            _ne_l = self.n_e
                            g_zhang = torch.cat([torch.clamp(h_fb[:, :_ne_l], min=0.0, max=_hi), g_zhang[:, _ne_l:]], dim=1)
                    else:
                        g_zhang = torch.nn.functional.softplus(h_fb + self.l_gain_bias)
                # Fix 25: Min clamp prevents LM multiplicative collapse.
                # Without floor, L-gain→0 * M-gain→0.6 = 0.12x → HL context starved of gradient.
                g_zhang = torch.clamp(g_zhang, min=self.l_gain_min, max=self.l_gain_max)
                # Perturbation hook: L-gain scale (scale deviation from 1.0)
                _gs = getattr(self, '_l_gain_scale', 1.0)
                if _gs != 1.0:
                    g_zhang = 1.0 + (g_zhang - 1.0) * _gs
                # Transient probe: temporary gain scaling for resilience assay
                _probe = getattr(self, '_transient_probe', None)
                if _probe is not None:
                    _p_start, _p_end, _p_gain = _probe
                    _t = getattr(self, '_current_frame', -1)
                    if _p_start <= _t < _p_end:
                        g_zhang = 1.0 + (g_zhang - 1.0) * _p_gain
                # MD neurons get gain = 1.0, so MD's OWN spikes are not directly scaled.
                # [CORRECTED 2026-09-04] THE PARENTHETICAL HERE USED TO READ "no self-gating
                # feedback" AND THAT IS FALSE. Pinning the MD COLUMNS stops MD scaling ITSELF
                # directly; it does NOT close the loop. VERIFIED BY READING THE PATH: :3772 does
                # effective_spikes = effective_spikes * g_pre, which scales the PFC columns, and
                # :3885/:3898 then do i_rec = matmul(effective_spikes, w_eff.t()) at FULL WIDTH,
                # producing currents into the MD ROWS as well as the PFC rows. So the gain MD
                # computes scales the PFC spikes that then drive MD through the PFC->MD block of
                # weight_hh. MD -> g -> gated PFC spikes -> PFC->MD rows -> MD IS A CLOSED LOOP.
                # IT IS ALSO A DIVERGENCE FROM ZHANG, whose FNN reads the RAW cortical rate
                # (Eq 3) with the corticothalamic drive UNGATED. Splitting the matmul so only the
                # PFC-post rows see g_pre would remove it, but that changes the forward pass and
                # needs a retrain, so it is a flag decision and not a silent fix.
                # The old comment is why nobody had looked: it asserted the opposite of the code.
                g_zhang[:, self.n_pfc:] = 1.0
                # [GAIN-E-ONLY 2026-09-17] Schmitt 2017 Methods p.17: MD drives FS directly and AMPLIFIES RS-RS,
                # it does NOT amplify the inhibition arriving at FS. Our default gains every PFC cell, so
                # silencing MD drops that amplification and PV disinhibits to its ~125 Hz ceiling (+300 to
                # +392% MEASURED) where the mouse shows -45%. Default OFF -> byte-identical.
                if getattr(self, 'gain_e_only', False) and self.use_cell_types:
                    g_zhang[:, self.n_e:self.n_pfc] = 1.0
                # Cell-type gain ablation: neutralize gains for specific cell type (set to 1.0)
                _ct_ablation = getattr(self, '_celltype_gain_ablation', None)
                if _ct_ablation is not None and self.use_cell_types and _ct_ablation in self.idx:
                    g_zhang[:, self.idx[_ct_ablation]] = 1.0
                g_pre = g_zhang
                g_post = g_zhang  # Symmetric (Zhang's L = h*h^T is symmetric)
                if getattr(self, 'gain_e_pre_only', False) and self.use_cell_types:
                    # [GAIN-E-PRE-ONLY] L_ij = g_post[i] g_pre[j]; constant E rows of g_post = nothing onto E is gated.
                    g_post = g_zhang.clone()
                    g_post[:, :self.n_e] = self.gain_e_post_const
                    if not getattr(self, '_gepo_printed', False):
                        self._gepo_printed = True
                        print('[GAIN-E-PRE-ONLY LIVE] g_post E rows frozen at %.3f (std %.1e); g_pre E cols live (std %.3f)'
                              % (self.gain_e_post_const, float(g_post[:, :self.n_e].std()), float(g_pre[:, :self.n_e].std())))
                # [ZHANG-FAITHFUL] Keep a NON-detached handle on g before the arm-ablation hooks
                # neuter it. In the tied Eq-(S15) hybrid both arms are functions of the same h, so
                # `_hybrid_mult_off` (which sets g -> 1) would otherwise silently kill the additive
                # arm as well and an "additive-only" ablation would in fact be a no-coupling control.
                self._g_tied = g_zhang
                h_control = h_fb  # For diagnostics (store the control signal)
                self._last_g_zhang = g_zhang.detach()  # Cache for gain_rigid perturbation
                # [GAIN RECORDER 2026-07-22, default OFF] eval-only capture of the multiplicative
                # gain g = softplus(h_fb + l_gain_bias) that scales BOTH effective_spikes (pre) and
                # i_rec (post). Guarded by self._g_record being a list; when the attribute is absent
                # or None this block never runs and the forward path is byte-identical. Recorded
                # AFTER the clamp/ablation hooks and after MD is forced to 1.0, i.e. exactly the
                # tensor that multiplies the recurrence. One row appended per SUBSTEP.
                _grec = getattr(self, '_g_record', None)
                # [T3 2026-07-23] Cell-level per-substep g capture for Cov(g,s). Guarded by
                # _g_record_full being a list; absent -> byte-identical. Stores the FULL [B, n_pfc]
                # gain (not batch-averaged) so the cell-level covariance with the emitted spikes can
                # be computed. eval-only (memory: [B, n_pfc] per substep).
                _grecf = getattr(self, '_g_record_full', None)
                if _grecf is not None:
                    with torch.no_grad():
                        _grecf.append(g_zhang[:, :self.n_pfc].detach().cpu())   # [B, n_pfc]
                if _grec is not None:
                    with torch.no_grad():
                        _gp = g_zhang[:, :self.n_pfc].detach()          # [B, n_pfc]
                        _grec.append(_gp.mean(dim=0))                    # [n_pfc] batch-mean per neuron
                        _gaux = getattr(self, '_g_record_aux', None)
                        if _gaux is not None:
                            _gaux.append(torch.stack([
                                _gp.std(dim=0).mean(),                   # 0: trial-to-trial spread of g
                                _r_MD_gain.detach().mean(),              # 1: MD drive into the gain
                                h_fb.detach().mean(),                    # 2: pre-softplus control signal
                                (_gp >= (self.l_gain_max - 1e-6)).float().mean(),  # 3: frac at max clamp
                                (_gp <= (self.l_gain_min + 1e-6)).float().mean(),  # 4: frac at min clamp
                            ]))
                # [FREEZE_MULT_GAIN_DC 2026-06-17] Eval-only DC collection: accumulate the per-neuron
                # gain across substeps so train.py can freeze g at its trained per-neuron time-mean
                # (removes the ~9 Hz oscillation, keeps the mean level). Guarded; off by default.
                if getattr(self, '_dc_collect', False):
                    _gm = g_zhang.detach().mean(dim=0)  # [n_total] mean over batch
                    if getattr(self, '_dc_accum', None) is None:
                        self._dc_accum = _gm.clone()
                        self._dc_count = 1
                    else:
                        self._dc_accum = self._dc_accum + _gm
                        self._dc_count = self._dc_count + 1
                # Hybrid ablation: disable multiplicative path (keeps additive if hybrid)
                if getattr(self, '_hybrid_mult_off', False):
                    g_pre = torch.ones_like(g_pre)
                    g_post = torch.ones_like(g_post)
                # Addition A (2026-05-27): parametric alpha mixing of hybrid arms.
                # alpha in [0,1] scales mult arm by (1-alpha) and add arm by alpha.
                # alpha=0 -> pure mult (no add), alpha=1 -> pure additive (no mult), 0.5 -> balanced.
                # Only active in hybrid mode (both arms must exist).
                _alpha = self.hp.get('coupling_alpha', None)
                if _alpha is not None and getattr(self, 'l_hybrid', False) and not getattr(self, 'l_additive', False):
                    _mult_w = 1.0 - float(_alpha)
                    g_pre = 1.0 + _mult_w * (g_pre - 1.0)
                    if g_post is g_pre or g_post is None:
                        g_post = g_pre  # keep symmetric (g_post was set equal above)
                    else:
                        g_post = 1.0 + _mult_w * (g_post - 1.0)
                if getattr(self, 'l_additive', False):
                    if getattr(self, 'l_zhang_faithful', False):
                        # Eq (5) adds h ONCE, as a current. The default path also injects the offset
                        # here, PRE-matmul, which produces an extra W(g-1) term with no counterpart in
                        # the paper. Faithful mode injects only at the POST site (see the post block).
                        pass
                    else:
                        _add_off = g_pre - 1.0
                        _div = self._md_drive_norm_div(spikes)  # FIX A: None unless md_drive_norm>0
                        if _div is not None:
                            _add_off = _add_off / _div
                        effective_spikes = effective_spikes + _add_off
                else:
                    # [ZHANG FIX #8 2026-09-04] Zhang's feedforward net reads the RAW cortical rate
                    # (Eq 3): the corticothalamic drive is UNGATED. Ours scales ALL spikes by g_pre,
                    # and the matmul is full-width, so gated PFC spikes also drive MD -- putting MD's
                    # own gain in a closed positive-feedback loop through cortex. This restores the
                    # gain to the PFC-post rows only. Default OFF (changes the forward pass).
                    # [RETRACTED 2026-09-04] The v1 fix branched here and pinned g_pre's MD COLUMNS.
                    # It was a NO-OP for two independent reasons: (a) g_zhang[:, n_pfc:] = 1.0 above
                    # already pins those columns unconditionally, so the clone was bit-identical, and
                    # (b) it pinned the WRONG AXIS -- the corticothalamic loop runs through the PFC
                    # COLUMNS via a full-width matmul, which no MD-column mask can reach. Superseded
                    # by the MATMUL SPLIT after the matmul below, which acts by POST ROW and therefore
                    # covers this path and the three other gain sites at once. Left as the plain
                    # multiply so there is exactly ONE implementation of the fix in this file.
                    effective_spikes = effective_spikes * g_pre
            else:
                # Standard L-gating: low-rank MD→h→gains path
                h_control = torch.tanh(r_MD @ self.W_MD_to_h)  # [B, K]
                # Add PFC summary to control signal if enabled
                if getattr(self, 'l_pfc_summary', False):
                    E_idx = self.idx['E'] if self.use_cell_types else slice(0, self.n_e)
                    r_PFC_compressed = psp_trace[:, E_idx] @ self.W_PFC_compress  # [B, pfc_dim]
                    h_control = h_control + torch.tanh(r_PFC_compressed @ self.W_PFC_to_h)  # Additive
                    h_control = torch.tanh(h_control)  # Re-apply tanh to bound combined signal

            if not getattr(self, 'l_zhang', False) and not getattr(self, 'l_hadamard', False):
                # DIAGONAL mode (original): per-neuron gain g_pre, g_post
                if getattr(self, 'l_asymmetric', False):
                    g_pre = torch.nn.functional.softplus(h_control @ self.U_pre + self.l_gain_bias)   # [B, n_total]
                    g_post = torch.nn.functional.softplus(h_control @ self.U_post + self.l_gain_bias)  # [B, n_total]
                else:
                    g_pre = torch.nn.functional.softplus(h_control @ self.U_expand + self.l_gain_bias)  # [B, n_total]
                    g_post = g_pre  # Same gain pre and post (symmetric, original behavior)
                # Clamp gain to prevent unbounded growth (Feb 26: diagonal asym reached 20.6x, killing PV/VIP)
                # Fix 25: Also apply min clamp to prevent LM multiplicative collapse
                g_max = self.l_gain_max
                g_min = self.l_gain_min
                g_pre = torch.clamp(g_pre, min=g_min, max=g_max)
                if g_post is not g_pre:
                    g_post = torch.clamp(g_post, min=g_min, max=g_max)
                # MD neurons get gain = 1.0, so MD's OWN spikes are not directly scaled.
                # [CORRECTED 2026-09-04] THE PARENTHETICAL HERE USED TO READ "no self-gating
                # feedback" AND THAT IS FALSE. Pinning the MD COLUMNS stops MD scaling ITSELF
                # directly; it does NOT close the loop. VERIFIED BY READING THE PATH: :3772 does
                # effective_spikes = effective_spikes * g_pre, which scales the PFC columns, and
                # :3885/:3898 then do i_rec = matmul(effective_spikes, w_eff.t()) at FULL WIDTH,
                # producing currents into the MD ROWS as well as the PFC rows. So the gain MD
                # computes scales the PFC spikes that then drive MD through the PFC->MD block of
                # weight_hh. MD -> g -> gated PFC spikes -> PFC->MD rows -> MD IS A CLOSED LOOP.
                # IT IS ALSO A DIVERGENCE FROM ZHANG, whose FNN reads the RAW cortical rate
                # (Eq 3) with the corticothalamic drive UNGATED. Splitting the matmul so only the
                # PFC-post rows see g_pre would remove it, but that changes the forward pass and
                # needs a retrain, so it is a flag decision and not a silent fix.
                # The old comment is why nobody had looked: it asserted the opposite of the code.
                g_pre[:, self.n_pfc:] = 1.0
                if g_post is not g_pre:
                    g_post[:, self.n_pfc:] = 1.0
                # Cell-type gain ablation: neutralize gains for specific cell type
                _ct_ablation = getattr(self, '_celltype_gain_ablation', None)
                if _ct_ablation is not None and self.use_cell_types and _ct_ablation in self.idx:
                    g_pre[:, self.idx[_ct_ablation]] = 1.0
                    if g_post is not g_pre:
                        g_post[:, self.idx[_ct_ablation]] = 1.0
                # Multiplicative: reshapes W_eff = diag(g) W diag(g). Additive: shifts input, W unchanged.
                if getattr(self, 'l_additive', False):
                    _add_off = g_pre - 1.0  # Additive offset (centered at 0 when g=1)
                    _div = self._md_drive_norm_div(spikes)  # FIX A: None unless md_drive_norm>0
                    if _div is not None:
                        _add_off = _add_off / _div
                    effective_spikes = effective_spikes + _add_off
                else:
                    effective_spikes = effective_spikes * g_pre  # Multiplicative gain (standard)

        # --- M-gating: phase-binned neuron-wise gain (pre-synaptic) ---
        bin_idx = None
        if self.use_m_gating and not getattr(self, 'm_excitability', False):
            # LEGACY output gating path — scales spikes AFTER emission
            # (Excitability mode computes phase bin in substep loop BEFORE spike check)
            bin_idx = self._get_phase_bin(v)  # [B] integer indices, detached
            self._last_bin_idx = bin_idx  # Expose for eligibility trace in substep loop

            # Eval ablation: phase-scramble (randomize bin mapping per trial)
            if not self.training and self.hp.get('m_phase_scramble_eval', False):
                bin_idx = bin_idx[torch.randperm(bin_idx.shape[0], device=bin_idx.device)]

            if self.m_gating_mode == 'learned':
                # LEARNED: gradient flows through the gain bank parameters
                # m_gain = 1 + alpha * tanh(M_gain_bank[bin_idx])
                m_gain_all = 1.0 + self.m_gain_alpha * torch.tanh(self.M_gain_bank)  # [n_bins, n_total]

                # Eval ablation: phase-agnostic (replace per-bin gain with across-bin mean)
                if not self.training and self.hp.get('m_phase_agnostic_eval', False):
                    m_gain_mean = m_gain_all.mean(dim=0, keepdim=True).expand_as(m_gain_all)
                    m_gain = m_gain_mean[bin_idx]  # All bins get same gain
                else:
                    m_gain = m_gain_all[bin_idx]  # [B, n_total] — differentiable indexing
                effective_spikes = effective_spikes * m_gain
            else:
                # HEBBIAN: pre-synaptic gain from M_trace
                # Two-stage centering: (1) per-neuron across bins, (2) per-bin across neurons
                # Stage 1 prevents DC offset per neuron; Stage 2 prevents all neurons
                # preferring the same bin (degenerate "all-in-one-phase" failure mode)
                trace_centered = self.M_trace - self.M_trace.mean(dim=0, keepdim=True)   # per-neuron
                trace_centered = trace_centered - trace_centered.mean(dim=1, keepdim=True)  # per-bin
                m_gain_all = 1.0 + self.m_gain_alpha * torch.tanh(trace_centered)  # [n_bins, n_total]
                m_gain = m_gain_all[bin_idx]  # [B, n_total]
                effective_spikes = effective_spikes * m_gain

                # Hebbian write: update BOTH pre and post traces (NO GRADIENT)
                with torch.no_grad():
                    for b_val in range(self.m_phase_bins):
                        mask = (bin_idx == b_val)  # [B] boolean
                        if mask.any():
                            batch_activity = spikes[mask].mean(dim=0)  # [n_total]
                            self.M_trace[b_val] = self.m_decay * self.M_trace[b_val] + self.m_lr * batch_activity
                            # Post-synaptic trace: driven by PSP (post-synaptic potential), not spikes
                            # Captures "what this neuron received" in this phase bin
                            batch_psp = psp_trace[mask].mean(dim=0)  # [n_total]
                            self.M_trace_post[b_val] = self.m_decay * self.M_trace_post[b_val] + self.m_lr * batch_psp

        # Excitability mode: retrieve bin_idx from substep loop (already computed before spike check)
        if self.use_m_gating and getattr(self, 'm_excitability', False):
            bin_idx = getattr(self, '_last_bin_idx', None)

        # --- Store effective_spikes for PSP update (M-gating gradient path) ---
        # When M-gating is active (OUTPUT mode), PSP must use gated spikes so gradients flow:
        # loss → readout → psp_trace → effective_spikes → m_gain → M_gain_bank
        # (Excitability mode gradient flows through spikes directly: loss → PSP → spikes → SuperSpike(v+excit) → M_gain_bank)
        if self.use_m_gating and not getattr(self, 'm_excitability', False):
            self._last_effective_spikes = effective_spikes

        # --- Effective recurrent weight (base + fast-weight overlay if eligibility active) ---
        w_eff = self.weight_hh
        # [ZHANG FIX #4] functional mask: applied here, parameter never mutated.
        if getattr(self, 'functional_hh_mask', False) and hasattr(self, 'hh_mask'):
            w_eff = w_eff * self.hh_mask.to(w_eff.device)
        if self.use_eligibility and hasattr(self, 'weight_hh_fast'):
            w_eff = w_eff + self.weight_hh_fast  # [FIX 2026-09-08 C05] was self.weight_hh + fast, which dropped the functional hh_mask
        if getattr(self, '_mdk_fwd', False):   # [MD-OUTPUT-KAPPA] reference only (no copy)
            self._mdk_w_last = w_eff

        # [MD-DECOMP 2026-09-14] references only (no copy, no grad): the exact presynaptic vector and weights
        # the MD rows of i_rec are computed from. Consumed once per substep in forward_rnn when the store is on.
        if getattr(self, '_store_md_decomp', False):
            self._mdd_pre = effective_spikes
            self._mdd_w = w_eff

        # --- Hadamard L-gating OR standard matmul ---
        if self.use_l_gating and getattr(self, 'l_hadamard', False):
            # HADAMARD mode: per-synapse modulation via low-rank outer products
            # Base path: standard recurrence (always present)
            i_rec = torch.matmul(effective_spikes, w_eff.t())  # [B, n_total]
            # R virtual circuit perturbations (vectorized, no for-loop)
            # H_left/H_right: [R, B, N] — E/I-safe non-negative masks from control signal
            # sigmoid(x - 3.0): starts near 0 at init (preserves gradual onset), bounded [0,1]
            # (tanh allowed [-1,1] which inverted inhibitory pathways, killing PV — fixed Mar 1)
            H_left = torch.sigmoid(torch.einsum('bk,rkn->rbn', h_control, self.V_left) - 3.0)    # [R, B, N] ∈ [~0, 1]
            H_right = torch.sigmoid(torch.einsum('bk,rkn->rbn', h_control, self.V_right) - 3.0)  # [R, B, N] ∈ [~0, 1]
            modulated = effective_spikes.unsqueeze(0) * H_right          # [R, B, N]
            projected = torch.matmul(modulated, w_eff.t())      # [R, B, N]
            i_rec = i_rec + (projected * H_left).sum(dim=0)             # [B, N]
            l_hadamard_active = True
        else:
            # Standard matmul (diagonal L-gating already applied to effective_spikes above)
            i_rec = torch.matmul(effective_spikes, w_eff.t())  # [B, n_total]

        # [UNGATED-PFC->MD 2026-09-04 v2] RECOMPUTE THE MD POST-ROWS FROM RAW SPIKES.
        # w_eff is [post, pre], so w_eff[n_rnn:, :] is the MD post-row block and
        # matmul(raw, that.t()) is the corticothalamic drive computed on UNGATED cortical activity,
        # which is what Zhang's feedforward MD net reads (Eq 3). PFC rows keep the gated drive.
        # torch.cat rather than an index assignment: i_rec carries grad and in-place writes on a
        # graph tensor are a silent-corruption hazard.
        # POST-SYNAPTIC gains are deliberately NOT excluded -- g_post's MD columns are already pinned
        # to 1.0 by g_zhang[:, n_pfc:] = 1.0, so post-gain on MD rows is neutral and needs no change.
        _ee_gain_applied = False
        if getattr(self, 'gain_ee_only', False) and g_post is not None and _raw_pre_gain is not None and not l_hadamard_active \
                and not getattr(self, 'l_additive', False):   # multiplicative/hybrid path only
            # 2026-09-28 --gain_ee_only: gain on the E->E block ONLY; every other block uses the RAW spikes. torch.cat, not in-place.
            _ne = self.n_e
            _i_raw = torch.matmul(_raw_pre_gain, w_eff.t())
            _W_ee = w_eff[:_ne, :_ne]
            _ee_raw = torch.matmul(_raw_pre_gain[:, :_ne], _W_ee.t())
            _ee_gain = g_post[:, :_ne] * torch.matmul(_raw_pre_gain[:, :_ne] * g_pre[:, :_ne], _W_ee.t())
            if getattr(self, '_ee_op_capture', None) is not None:
                self._ee_op_capture(_ee_raw.detach(), _ee_gain.detach())
            i_rec = torch.cat([_i_raw[:, :_ne] - _ee_raw + _ee_gain, _i_raw[:, _ne:]], dim=1)
            self._ee_mult_delta = (_ee_gain - _ee_raw).detach().abs().mean()   # diagnostic only: no graph kept
            if getattr(self, 'gain_es_lambda', 0.0) != 0.0:
                # [V2 F2] the presynaptic E gain also scales E->SOM: i_SOM += lam * W[SOM,E] (s_E * (g_E/gbar_E - 1)),
                # ported from m3b 'es' (scratchpad/opt/dissoc/m3b/make_m3b_es.py) but on every substep (no task timing),
                # with gradient through g, and gbar_E a per-cell EMA updated ONLY in train_step_shared (frozen at eval / DBS).
                _gE = g_pre[:, :_ne]
                if self._gbar_update:
                    _m = _gE.detach().mean(dim=0)
                    self._gbar_acc = _m if self._gbar_acc is None else self._gbar_acc + _m
                    self._gbar_cnt += 1
                if bool(torch.isnan(self.gbar_e).any()):
                    if not self._gbar_update:
                        raise RuntimeError('[V2 F2] gbar_e is unset (checkpoint lacks it) and this is not a training forward')
                else:
                    _som = self.idx['SOM'].to(i_rec.device)
                    _d = self.gain_es_lambda * (_gE / self.gbar_e.clamp_min(1e-6) - 1.0)
                    _dse = torch.matmul(_raw_pre_gain[:, :_ne] * _d, w_eff.index_select(0, _som)[:, :_ne].t())
                    i_rec = i_rec.index_add(1, _som, _dse)
                    if self._v2_probe is not None:
                        self._v2_probe.append(('es', _dse.detach().cpu(), _d.detach().cpu()))
            _ee_gain_applied = True
        if getattr(self, 'ungated_pfc_to_md', False) and self.n_md > 0 and _raw_pre_gain is not None:
            _n = self.n_rnn
            _md_ungated = torch.matmul(_raw_pre_gain, w_eff[_n:, :].t())   # [B, n_md]
            # POSITIVE LIVENESS ASSERTION, one-shot. An idempotence or preflight-GO check CANNOT
            # distinguish "correct" from "no-op", and that is exactly the hole both earlier versions
            # of this flag went through. So assert the flag CHANGES SOMETHING, and say so out loud.
            # FIRE ON THE FIRST CALL THAT ACTUALLY HAS SPIKES, NOT THE FIRST CALL.
            # v1 of this assertion fired on call 0, where the membranes are still at rest and
            # sum|raw_spikes| == 0, so it reported a 0.000e+00 delta and declared its own flag a
            # no-op. A one-shot liveness check evaluated at t=0 measures the INITIAL CONDITION, not
            # the mechanism -- the same shape as reading a point where the quantity has a trajectory.
            if not getattr(self, '_ungated_checked', False) and float(_raw_pre_gain.abs().sum()) > 0:
                self._ungated_checked = True
                with torch.no_grad():
                    _d = float((i_rec[:, _n:] - _md_ungated).abs().max())
                    # SELF-DIAGNOSING: a zero delta has THREE possible causes and they need
                    # different responses, so report all three rather than just the verdict.
                    _dg = float((effective_spikes - _raw_pre_gain).abs().max())
                    _wb = float(w_eff[_n:, :_n].abs().max())
                    _gp = (float((g_pre - 1.0).abs().max()) if torch.is_tensor(g_pre) else -1.0)
                    _sp = float(_raw_pre_gain.abs().sum())
                    print('  [UNGATED-DIAG] max|g_pre-1|=%.3e  sum|raw_spikes|=%.3e  '
                          'max|w_eff[MD,PFC]|=%.3e  max|eff-raw|=%.3e'
                          % (_gp, _sp, _wb, _dg))
                self._ungated_delta = _d
                if _d > 1e-9:
                    _why = 'OK, flag is changing the forward pass'
                elif _dg <= 1e-9:
                    _why = ('inert ON THIS INPUT: gain is identity (max|eff-raw|=%.2e), so there is '
                            'no gating to remove. NOT a code defect -- needs an input that drives '
                            'MD gain.' % _dg)
                elif _wb <= 1e-9:
                    _why = ('*** PFC->MD BLOCK OF w_eff IS EMPTY (max|w|=%.2e): there is no '
                            'corticothalamic drive to ungate ***' % _wb)
                else:
                    _why = ('*** NO-OP DESPITE gain deviation %.2e AND PFC->MD weights %.2e -- '
                            'REAL DEFECT, DO NOT LABEL A RUN UNGATED ***' % (_dg, _wb))
                print('  [UNGATED-PFC->MD ACTIVE] MD-row i_rec max|gated - ungated| = %.6e  %s'
                      % (_d, _why))
            i_rec = torch.cat([i_rec[:, :_n], _md_ungated], dim=1)

        # [CT DELAY 2026-09-08] Delay the corticothalamic limb. Placed AFTER the ungating splice so
        # it applies whichever way the MD rows were computed (gated matmul or ungated recompute), and
        # BEFORE i_rec is consumed downstream. ct_delay == 0 -> pure pass-through, byte-identical.
        # torch.cat, not an index write: i_rec carries grad (same hazard the splice above avoids).
        # [TC DELAY 2026-09-08] Delay the MD->PFC SYNAPTIC current, the true thalamocortical limb.
        # Isolate it with its own matmul over the MD presynaptic columns, subtract it out of the PFC
        # rows, and add back the delayed copy. Exact: the full i_rec matmul is linear in the
        # presynaptic block, so (all - md) + delayed(md) is the same current with only MD lagged.
        if getattr(self, 'tc_delay', 0) > 0 and self.n_md > 0:
            _nr = self.n_rnn
            _md_to_pfc = torch.matmul(effective_spikes[:, _nr:], w_eff[:_nr, _nr:].t())  # [B, n_rnn]
            if not getattr(self, '_tc_delay_printed', False):
                self._tc_delay_printed = True
                print('  [TC-DELAY ACTIVE] tc_delay=%d substeps (%.0f ms) on the MD->PFC SYNAPTIC '
                      'current. ct_delay=%d on PFC->MD. Net MD-lead = %+d substeps.'
                      % (self.tc_delay, self.tc_delay * 2.0, getattr(self, 'ct_delay', 0),
                         self.tc_delay - getattr(self, 'ct_delay', 0)))
            i_rec = torch.cat([i_rec[:, :_nr] - _md_to_pfc + self._tc_loop_delayed(_md_to_pfc),
                               i_rec[:, _nr:]], dim=1)

        if getattr(self, 'ct_delay', 0) > 0 and self.n_md > 0:
            _nr = self.n_rnn
            _md_delayed = self._ct_loop_delayed(i_rec[:, _nr:])
            if not getattr(self, '_ct_delay_printed', False):
                self._ct_delay_printed = True
                print('  [CT-DELAY ACTIVE] ct_delay=%d substeps (%.0f ms) on PFC->MD; '
                      'md_loop_delay=%d on MD->PFC. Loop asymmetry = %+d substeps.'
                      % (self.ct_delay, self.ct_delay * 2.0, getattr(self, 'md_loop_delay', 0),
                         self.ct_delay - getattr(self, 'md_loop_delay', 0)))
            i_rec = torch.cat([i_rec[:, :_nr], _md_delayed], dim=1)

        # --- Post-synaptic M gain (CTC: receiver excitability windows) ---
        # Skip in excitability mode — excitability modulation already handles phase-specific gating
        if self.use_m_gating and bin_idx is not None and not getattr(self, 'm_excitability', False):
            if self.m_gating_mode == 'learned' and hasattr(self, 'M_gain_bank_post'):
                m_gain_post_all = 1.0 + self.m_gain_alpha * torch.tanh(self.M_gain_bank_post)
                # Eval ablation: phase-agnostic post-synaptic
                if not self.training and self.hp.get('m_phase_agnostic_eval', False):
                    m_gain_post_mean = m_gain_post_all.mean(dim=0, keepdim=True).expand_as(m_gain_post_all)
                    m_gain_post = m_gain_post_mean[bin_idx]
                else:
                    m_gain_post = m_gain_post_all[bin_idx]  # [B, n_total]
                i_rec = i_rec * m_gain_post
            elif self.m_gating_mode == 'hebbian' and hasattr(self, 'M_trace_post'):
                # Same two-stage centering as pre-synaptic trace
                trace_post_centered = self.M_trace_post - self.M_trace_post.mean(dim=0, keepdim=True)
                trace_post_centered = trace_post_centered - trace_post_centered.mean(dim=1, keepdim=True)
                m_gain_post_all = 1.0 + self.m_gain_alpha * torch.tanh(trace_post_centered)
                m_gain_post = m_gain_post_all[bin_idx]  # [B, n_total]
                i_rec = i_rec * m_gain_post

        # [Cov(g,s) 2026-07-23] Capture the EXACT tensors of the multiplicative output i_rec_i = g_post_i * r_i
        # BEFORE either arm modifies i_rec: r = i_rec (the recurrent current the gain scales) = s, and
        # g = g_post. In the HYBRID/mult path i_rec becomes g_post*r (Cov(g,r) enters the output); in the
        # ADDITIVE path i_rec becomes r + (g_post-1) (Cov(g,r) does NOT enter the output). Same tensors
        # captured in both arms so the operator contrast is on identical quantities. Guarded by
        # _cov_gs_record being a list; absent -> byte-identical. eval-only. One [B, n_pfc] pair per substep.
        if g_post is not None:
            if getattr(self, '_cov_gs_record', False):
                with torch.no_grad():
                    if getattr(self, '_cov_g_list', None) is None:
                        self._cov_g_list = []; self._cov_r_list = []
                    self._cov_g_list.append(g_post[:, :self.n_pfc].detach().cpu())     # g_i = g_post [B, n_pfc]
                    self._cov_r_list.append(i_rec[:, :self.n_pfc].detach().cpu())      # s_i = r (pre-gain) [B, n_pfc]

        # --- Post-synaptic L gain (diagonal only — Hadamard absorbs this into H_left) ---
        # [DIVISIVE-NORM] l_divnorm SKIPS the plain mult/add here; it applies (i_rec+add_offset)*g_div in the hybrid block below.
        if g_post is not None and not l_hadamard_active and not getattr(self, 'l_divnorm', False):
            if getattr(self, 'l_additive', False):
                if getattr(self, 'l_zhang_faithful', False) and h_fb is not None:
                    # [ADD-FORM SWITCH 2026-09-17] Eq (5) additive current, form chosen by
                    # hp['faithful_add_form']. Shared with the hybrid arm so they cannot diverge.
                    _add_off_post = self._faithful_add_current(h_fb, g_post)
                else:
                    _add_off_post = g_post - 1.0  # Additive offset
                _div_post = self._md_drive_norm_div(spikes)  # FIX A: None unless md_drive_norm>0
                if _div_post is not None:
                    _add_off_post = _add_off_post / _div_post
                i_rec = i_rec + _add_off_post
            else:
                # [P0 INSTRUMENT 2026-09-17] Capture the multiplicative arm's contribution BEFORE the
                # gain is applied, so it can be compared to the additive arm's contribution on the
                # SAME tensor at the SAME substep. P0 = mean|i_rec*(g_post-1)| / mean|add|, PFC only.
                # This is the project's own first canonical question and nothing measured it; every
                # earlier comparison used a DIFFERENT model's gate, which is a cross-model contrast.
                # PFC only: g_post is pinned to 1.0 on the MD block, so d_mult is identically 0 there
                # and including MD would drag the ratio toward 0 for a purely structural reason.
                try:
                    _dm = (i_rec[:, :self.n_pfc] * (g_post[:, :self.n_pfc] - 1.0)).abs().mean() if not _ee_gain_applied \
                        else self._ee_mult_delta   # gain_ee_only: d_mult = |gained - raw| on the E->E block (the only gained block)
                    self._last_mult_abs = float(_dm.detach())
                    # [P0 SAMPLING FIX 2026-09-18] see the additive side: accumulate, do not snapshot.
                    self._p0_mult_sum = getattr(self, '_p0_mult_sum', 0.0) + self._last_mult_abs
                    self._p0_mult_n = getattr(self, '_p0_mult_n', 0) + 1
                except Exception:
                    pass
                if not _ee_gain_applied:   # gain_ee_only already applied the gain to the E->E block
                    i_rec = i_rec * g_post  # Multiplicative gain
                # [ZHANG-FAITHFUL Eq (S15)] Tied hybrid: the additive term is raw h (Eq S15), the SAME h-derived
                # quantity (g-1) that the additive control uses, added ONCE as a current, with no
                # second matrix. g_post is already forced to 1.0 on the MD block above, so (g_post-1)
                # is exactly 0 for MD units and the offset is PFC-only by construction. Honours the
                # existing arm-ablation hooks so every arm-off figure keeps working.
                if getattr(self, 'l_hybrid', False) and getattr(self, 'l_zhang_faithful', False) \
                        and not getattr(self, '_hybrid_add_off', False):
                    # [EQ S15 RAW-h 2026-09-17] The paper's additive current is h ITSELF
                    # (supplement line 2034: "... + (W (.) L) r + h + W_in u"), not (g-1).
                    # (g-1) is a squashed h -- ~0.63*h near h=0 under softplus, and BOUNDED under
                    # the sigmoid gate -- so it caps MD's push in a way Eq (S15) does not.
                    # Still ONE projection: h_fb is the same signal that builds g, which is the
                    # property Eq (S15) is about ("without adding additional model complexity").
                    # [ADD-FORM SWITCH 2026-09-17] Eq (S15) additive current, same helper and
                    # therefore the same definition as the pure-additive Eq (5) arm.
                    _tied_off = self._faithful_add_current(h_fb, g_post)
                    _alpha_tied = self.hp.get('coupling_alpha', None)
                    if _alpha_tied is not None:
                        _tied_off = _tied_off * float(_alpha_tied)
                    i_rec = i_rec + _tied_off

        # --- Hybrid additive offset (separate projection, independent from multiplicative gain) ---
        if self.use_l_gating and getattr(self, 'l_hybrid', False) and hasattr(self, 'W_MD_to_PFC_add'):
            if not getattr(self, '_hybrid_add_off', False):
                # [FREEZE_OFFSET_DC 2026-06-17] eval-only: forced additive offset frozen at trained per-neuron DC.
                _forced_off = getattr(self, '_forced_add_offset', None)
                if _forced_off is not None:
                    add_offset = _forced_off.unsqueeze(0).expand(i_rec.shape[0], -1)
                else:
                    r_MD_add = _r_MD_delayed  # [B, n_md] — Route 2: delayed MD->PFC feedback (== current slice when md_loop_delay==0)
                    add_offset = r_MD_add @ self._masked_arm(self.W_MD_to_PFC_add, sign=False)  # [B, n_total] — raw linear, no activation
                    add_offset[:, self.n_pfc:] = 0.0  # Only offset PFC neurons, not MD
                    # Addition A (2026-05-27): scale additive arm by alpha (alpha=1 = full add, 0 = no add)
                    _alpha_add = self.hp.get('coupling_alpha', None)
                    if _alpha_add is not None:
                        add_offset = add_offset * float(_alpha_add)
                    # [ADD-ARM SCALE 2026-09-04, default 1.0 = byte-identical] STRENGTH of the additive
                    # arm, independent of coupling_alpha. WHY IT EXISTS: W_MD_to_PFC_add is initialised
                    # at randn*0.01 (a hardcoded constant, :1097) and there was NO way to change it.
                    # MEASURED PROBLEM: noise_corr 0.0026 vs a G1 floor of 0.01, i.e. the network is TOO
                    # DECORRELATED. The additive arm is the SHARED-INPUT pathway and therefore the
                    # synchroniser; the multiplicative arm sets per-cell gain and does not couple cells.
                    # coupling_alpha CANNOT fix this: it TRADES one arm against the other (mult scaled by
                    # 1-alpha) and conserves total drive, measured 0.0026 -> 0.0039, ~25x short.
                    # This scales the additive arm ALONE and may exceed 1.0.
                    # ⚠️ OVER-SYNC IS A REAL RISK IN THE OTHER DIRECTION: G1 is a BAND (0.01-0.10), and
                    # the historical failure mode of this project is nc 0.17-0.28, not 0.003. Sweep the
                    # curve before training; do not assume monotone-good.
                    _add_scale = float(getattr(self, 'add_arm_scale', 1.0))
                    if _add_scale != 1.0:
                        # FIRE ONLY ON A CALL THAT ACTUALLY HAS DRIVE. v1 of this check fired on the
                        # first forward call, where no MD spikes exist yet, so add_offset is
                        # identically 0 and it declared its own flag a NO-OP. That is the same t=0
                        # trap the ungating assertion hit, which I had already documented and warned
                        # another lane about, and then reproduced here within the hour.
                        if (not getattr(self, '_add_scale_checked', False)
                                and float(add_offset.abs().sum()) > 0):
                            self._add_scale_checked = True
                            import torch as _t
                            with _t.no_grad():
                                _b = float(add_offset.abs().mean())
                                _aft = _b * _add_scale
                            print('  [ADD-ARM SCALE ACTIVE] x%.3f  mean|add_offset| %.4e -> %.4e  %s'
                                  % (_add_scale, _b, _aft,
                                     'OK, changing the forward pass' if _b > 0 else
                                     '*** add_offset is IDENTICALLY ZERO -- scaling it is a NO-OP ***'))
                        add_offset = add_offset * _add_scale
                # [MM DRIVE CAPTURE 2026-07-29, default OFF] companion to the cov g/r capture at ~L3620:
                # save the additive-arm offset per cell per batch on the SAME trials as cov_g_post, so the
                # within-cell gain-vs-drive R^2 (Murphy-Miller) is measured on ALIGNED tensors (no fragile
                # trial reconstruction). Guarded by the same _cov_gs_record flag; absent -> byte-identical.
                if getattr(self, '_cov_gs_record', False):
                    with torch.no_grad():
                        if getattr(self, '_cov_add_list', None) is None:
                            self._cov_add_list = []
                        self._cov_add_list.append(add_offset[:, :self.n_pfc].detach().cpu())
                # [GAIN RECORDER 2026-07-22, default OFF] companion to the g recorder above:
                # capture the HYBRID ADDITIVE arm offset (r_MD_delayed @ W_MD_to_PFC_add) so the same
                # stimulation can be scored on the DRIVE arm and the GAIN arm side by side. Guarded by
                # self._g_record_add being a list; absent/None -> block never runs.
                _arec = getattr(self, '_g_record_add', None)
                if _arec is not None:
                    with torch.no_grad():
                        _arec.append(add_offset[:, :self.n_pfc].detach().mean(dim=0))
                # [FREEZE_OFFSET_DC] guarded DC collection of the additive offset (off by default)
                if getattr(self, '_dc_collect', False):
                    _om = add_offset.detach().mean(dim=0)  # [n_total] mean over batch
                    if getattr(self, '_dc_add_accum', None) is None:
                        self._dc_add_accum = _om.clone()
                        self._dc_add_count = 1
                    else:
                        self._dc_add_accum = self._dc_add_accum + _om
                        self._dc_add_count = self._dc_add_count + 1
                if getattr(self, 'use_bac', False) and self.use_cell_types and 'E' in self.idx:
                    # [BAC] the additive arm drives the APICAL compartment, NOT the soma current. Store the
                    # per-E-cell apical input for the membrane block; the soma sees only the mult-gained basal
                    # drive. The plateau (membrane block) ANDs apical(add) with a coincident somatic spike.
                    # ⚠️ [DEFECT, DOCUMENTED NOT FIXED 2026-07-17] This if/else is MUTUALLY EXCLUSIVE, so
                    # turning BAC on does NOT merely reroute the additive arm soma->apical: it SILENTLY
                    # DELETES that arm's drive to PV/SOM/VIP (only the E slice is captured; the else-branch
                    # that would have added the full add_offset never runs). So `--use_bac` is a compartment
                    # change CONFOUNDED WITH AN INTERNEURON LESION, and a BAC-vs-noBAC comparison is
                    # uninterpretable as written. BAC-hybrid is also NOT a superset of hybrid, so it
                    # inherits NO existing result, gate, or figure. Fixing this changes model behaviour
                    # and needs USER go/no-go; BAC is currently BANNED (see CLAUDE.md), so it is
                    # documented rather than silently altered.
                    self._bac_apical_input = add_offset[:, self.idx['E']]
                elif getattr(self, 'l_divnorm', False):
                    # [DIVISIVE-NORM 2026-07-24] Non-separable combine: the additive drive sits INSIDE the
                    # divisive gain, so d2 i_rec/d(add)d(g) != 0 BY CONSTRUCTION (plain hybrid i_rec*g + add
                    # is separable, mixed partial 0). g_div = 1/(1 + k*softplus(h_fb)) in (0,1], PFC only.
                    _hc = h_control if h_control is not None else (g_post - 1.0)
                    _pool = torch.nn.functional.softplus(_hc)
                    g_div = 1.0 / (1.0 + self.l_divnorm_k * _pool)
                    g_div[:, self.n_pfc:] = 1.0  # MD is not gained (matches the mult/hybrid convention)
                    # [DIVNORM MIXED-PARTIAL CAPTURE 2026-07-24, default OFF] eval-only. Reuses the SAME
                    # arming flag as the Cov(g,s) capture (_cov_gs_record, set by --audit_cov_gs_trials), so
                    # a cov-gs audit on a divnorm model ALSO dumps the three tensors the mixed partial needs:
                    # r = i_rec PRE-combine, a = add_offset, g = g_div (PFC block). d2 out/da dg = a*(g-1),
                    # and the four toggle conditions (both_on/add_off/mult_off/both_off) are computed OFFLINE
                    # with NO forward-pass toggle re-runs. Zero effect on the computation.
                    if getattr(self, '_cov_gs_record', False):
                        with torch.no_grad():
                            if getattr(self, '_divnorm_r_list', None) is None:
                                self._divnorm_r_list = []; self._divnorm_a_list = []; self._divnorm_g_list = []
                            self._divnorm_r_list.append(i_rec[:, :self.n_pfc].detach().cpu())
                            self._divnorm_a_list.append(add_offset[:, :self.n_pfc].detach().cpu())
                            self._divnorm_g_list.append(g_div[:, :self.n_pfc].detach().cpu())
                    i_rec = (i_rec + add_offset) * g_div
                    self._last_g_div = g_div.detach()
                else:
                    i_rec = i_rec + add_offset

        # --- [EI-BALANCE CAPTURE 2026-06-18, default OFF] sign-split E-cell SYNAPTIC input ---
        # Flag-guarded (self._capture_ei_to_e). When OFF this block does NOT run and i_rec is
        # byte-identical to before. Reconstructs the excitatory vs inhibitory SPIKE-DRIVEN synaptic
        # current ARRIVING at E cells, sign-separated by Dale-coded weight columns (E + MD columns
        # >= 0 = excitatory; PV/SOM/VIP columns <= 0 = inhibitory). Uses RAW presynaptic spikes
        # (STD applied to E spikes if active), NOT effective_spikes, so the additive MD control
        # offset (g_pre-1, a tonic current bias, not a tracked synaptic input) is EXCLUDED from the
        # E/I balance. i_exc_to_e captures E-recurrent + MD synaptic excitation; i_inh_to_e captures
        # PV/SOM/VIP synaptic inhibition (<=0). Per-substep [B, n_e] tensors appended to lists on
        # self; train.py reads and clears them per trial.
        if getattr(self, '_capture_ei_to_e', False) and self.use_cell_types and self.idx is not None:
            with torch.no_grad():
                _dev = w_eff.device
                _e_rows = self.idx['E'].to(_dev)              # E postsynaptic rows
                _exc_cols = torch.cat([self.idx['E'].to(_dev),
                                       torch.arange(self.n_rnn, self.n_total, device=_dev)])
                _inh_cols = torch.cat([self.idx['PV'].to(_dev),
                                       self.idx['SOM'].to(_dev),
                                       self.idx['VIP'].to(_dev)])
                # Raw spikes, with STD on E if active (matches the synaptic drive the model used),
                # WITHOUT the additive offset. spikes is the unmodulated argument to this function.
                _sp = spikes
                if self.use_std and self.use_cell_types and x_std is not None:
                    _sp = spikes.clone()
                    _e_idx_local = self.idx['E'].to(spikes.device)
                    _sp[:, _e_idx_local] = _sp[:, _e_idx_local] * x_std[:, _e_idx_local]
                # i_exc_to_e[b,e] = sum_pre(exc) spike[b,pre] * w_eff[e,pre]  (>= 0)
                _i_exc = _sp[:, _exc_cols] @ w_eff[_e_rows][:, _exc_cols].t()
                # i_inh_to_e[b,e] = sum_pre(inh) spike[b,pre] * w_eff[e,pre]  (<= 0)
                _i_inh = _sp[:, _inh_cols] @ w_eff[_e_rows][:, _inh_cols].t()
                if not hasattr(self, '_ei_exc_substep') or self._ei_exc_substep is None:
                    self._ei_exc_substep = []
                    self._ei_inh_substep = []
                self._ei_exc_substep.append(_i_exc.detach().cpu().to(torch.float32))
                self._ei_inh_substep.append(_i_inh.detach().cpu().to(torch.float32))

        # --- [VM-CURRENTS CAPTURE 2026-06-24, default OFF] Fig-2 balance/decorrelation dump ---
        # Flag-guarded (self._capture_vm_currents). When OFF this block does NOT run and i_rec is
        # byte-identical to before. Decomposes the recurrent synaptic current ARRIVING at E cells
        # into three source-split components per substep:
        #   i_exc = (E-presynaptic source) raw-spike current into E   (>= 0, Dale E columns)
        #   i_inh = (PV/SOM/VIP-presynaptic source) raw-spike current  (<= 0, Dale I columns)
        #   i_md  = the MD ADDITIVE injection into E = (g_pre - 1) @ weight_hh   (additive model)
        # By construction i_exc + i_inh + i_md == effective_spikes @ w_eff[E].t() == i_rec[E_rows]
        # (before any post-synaptic M / Hadamard / hybrid-add re-modulation, all of which are OFF
        # for the additive paper model). MD RECURRENT spike columns are folded into i_exc here
        # (Dale MD columns >= 0); the separately-reported i_md is the additive control current only.
        # Raw presynaptic spikes are used (STD applied to E spikes if active) so i_exc/i_inh match
        # the spike-driven synaptic drive, and the additive offset is isolated in i_md.
        if getattr(self, '_capture_vm_currents', False) and self.use_cell_types and self.idx is not None:
            with torch.no_grad():
                _dev = w_eff.device
                _e_rows = self.idx['E'].to(_dev)              # E postsynaptic rows
                _exc_cols = torch.cat([self.idx['E'].to(_dev),
                                       torch.arange(self.n_rnn, self.n_total, device=_dev)])
                _inh_cols = torch.cat([self.idx['PV'].to(_dev),
                                       self.idx['SOM'].to(_dev),
                                       self.idx['VIP'].to(_dev)])
                _w_e = w_eff[_e_rows]                          # [n_e, n_total]
                # Raw spikes, STD on E if active (the same synaptic drive the model used),
                # WITHOUT the additive offset (that lives in i_md below).
                _sp = spikes
                if self.use_std and self.use_cell_types and x_std is not None:
                    _sp = spikes.clone()
                    _e_idx_local = self.idx['E'].to(spikes.device)
                    _sp[:, _e_idx_local] = _sp[:, _e_idx_local] * x_std[:, _e_idx_local]
                # [MD-SPK SPLIT 2026-09-10] _exc_cols is E columns PLUS the whole MD block, so the
                # old single product folded MD's spike-driven drive into i_exc and left no MD-free field.
                # Computing the halves separately: i_exc_ctx + i_md_spk == the old i_exc exactly, so the
                # residual i_md and the reconstruction identity below are unchanged.
                _e_only_cols = self.idx['E'].to(_dev)
                _md_only_cols = torch.arange(self.n_rnn, self.n_total, device=_dev)
                _i_exc_ctx_v = _sp[:, _e_only_cols] @ _w_e[:, _e_only_cols].t()   # cortical recurrent exc.
                _i_md_spk_v = _sp[:, _md_only_cols] @ _w_e[:, _md_only_cols].t()  # MD spike-driven drive
                _i_exc_v = _i_exc_ctx_v + _i_md_spk_v                  # [B, n_e] >= 0, identical to before
                _i_inh_v = _sp[:, _inh_cols] @ _w_e[:, _inh_cols].t()   # [B, n_e] <= 0
                # i_md = the MD additive injected current into E. For the additive model this has
                # TWO parts: (1) presynaptic, (g_pre-1) folded into effective_spikes then @ w_eff,
                # and (2) post-synaptic, (g_post-1) added DIRECTLY to i_rec (NOT through weights;
                # see the post-synaptic L-gain block above). Defining i_md as the RESIDUAL of the
                # final i_rec[E] against the raw-spike source split captures BOTH parts and makes
                # the reconstruction i_exc + i_inh + i_md == i_rec[E_rows] EXACT regardless of path
                # (additive presyn + additive postsyn + hybrid add-offset all land in i_md).
                _i_rec_e = i_rec[:, _e_rows]                            # [B, n_e] final recurrent current into E
                _i_md_v = _i_rec_e - _i_exc_v - _i_inh_v                # [B, n_e] additive/control residual
                if not hasattr(self, '_vm_iexc_substep') or self._vm_iexc_substep is None:
                    self._vm_iexc_substep = []
                    self._vm_iinh_substep = []
                    self._vm_imd_substep = []
                    self._vm_irec_substep = []
                    self._vm_iexcctx_substep = []
                    self._vm_imdspk_substep = []
                self._vm_iexc_substep.append(_i_exc_v.detach().cpu().to(torch.float32))
                self._vm_iexcctx_substep.append(_i_exc_ctx_v.detach().cpu().to(torch.float32))
                self._vm_imdspk_substep.append(_i_md_spk_v.detach().cpu().to(torch.float32))
                self._vm_iinh_substep.append(_i_inh_v.detach().cpu().to(torch.float32))
                self._vm_imd_substep.append(_i_md_v.detach().cpu().to(torch.float32))
                # Ground-truth net recurrent current into E (for an independent reconstruction check
                # in the dump; i_exc + i_inh + i_md must equal this to float tolerance).
                self._vm_irec_substep.append(_i_rec_e.detach().cpu().to(torch.float32))

        return i_rec

    def _get_phase_bin(self, v):
        """
        Causal phase estimation from PV population membrane voltage.

        Uses a Kuramoto-style phase oscillator driven by the PV population mean voltage.
        If PV oscillates: theta locks to the rhythm (meaningful phase bins).
        If PV doesn't oscillate: theta free-runs at omega_0 (M averages out → uniform).

        Returns:
            bin_idx: [B] integer tensor of phase bin indices, detached from graph
        """
        B = v.shape[0]

        # Initialize phase oscillator state on first call
        if not hasattr(self, '_phase_theta'):
            self._phase_theta = torch.zeros(B, device=v.device)
            self._phase_v_running_mean = torch.zeros(B, device=v.device)
            # FIX 14: Per-batch phase OFFSET survives Kuramoto convergence.
            # Kuramoto pulls all thetas to same attractor (PLV~0.99), destroying
            # random initial phase diversity within ~25 substeps. Phase offset is
            # ADDED at bin assignment (not part of Kuramoto state), so each batch
            # element maps to a different bin even when theta has converged.
            # → different batch elements contribute gradient to different bins
            # → bins can differentiate (breaks bin_sim=1.000)
            #
            # EXCITABILITY MODE (Fix 40): No offset. All batch elements see same
            # phase→substep mapping so BPTT gets coherent gradient for phase-specific
            # excitability. Output gating needs offset for gradient diversity (sparse
            # spike-gated gradient); excitability doesn't (continuous v-based gradient).
            if self.training and not getattr(self, 'm_excitability', False):
                self._batch_phase_offset = torch.rand(B, device=v.device) * 2 * np.pi
            else:
                self._batch_phase_offset = torch.zeros(B, device=v.device)

        # Handle batch size changes (new trial)
        if self._phase_theta.shape[0] != B:
            self._phase_theta = torch.zeros(B, device=v.device)
            self._phase_v_running_mean = torch.zeros(B, device=v.device)
            if self.training and not getattr(self, 'm_excitability', False):
                self._batch_phase_offset = torch.rand(B, device=v.device) * 2 * np.pi
            else:
                self._batch_phase_offset = torch.zeros(B, device=v.device)

        if self.use_cell_types and self.idx is not None and 'PV' in self.idx:
            # PV population signal (gamma clock)
            x_pv = v[:, self.idx['PV']].mean(dim=1)  # [B]
        else:
            # Fallback: use inhibitory population
            x_pv = v[:, self.n_e:self.n_rnn].mean(dim=1)  # [B]

        # Update running mean (EMA with alpha=0.01 for slow tracking)
        self._phase_v_running_mean = 0.99 * self._phase_v_running_mean + 0.01 * x_pv.detach()

        # Phase oscillator update (Kuramoto-style)
        x_centered = (x_pv - self._phase_v_running_mean).detach()
        dtheta = self.phase_omega * self.dt + self.phase_coupling * x_centered * torch.sin(self._phase_theta)
        self._phase_theta = (self._phase_theta + dtheta) % (2 * np.pi)

        # PLV accumulation: track phase locking between Kuramoto and PV drive
        # Uses trial-local substep counter (reset in reset_phase_state at each forward pass)
        self._plv_trial_step += 1
        if self.pv_osc_drive:
            t_abs = self._plv_trial_step * self.dt  # seconds since trial start
            pv_ref_phase = 2 * np.pi * self.pv_osc_freq * t_abs
            diff = self._phase_theta.float() - pv_ref_phase
            self._plv_cos_sum += torch.cos(diff).mean().item()
            self._plv_sin_sum += torch.sin(diff).mean().item()
            self._plv_count += 1

        # Convert phase to bin index (detached from graph)
        # FIX 14: Add per-batch offset so different batch elements map to different
        # bins even after Kuramoto convergence. Oscillator theta tracks PV (PLV intact),
        # offset ensures gradient diversity across bins.
        effective_phase = (self._phase_theta.detach() + self._batch_phase_offset) % (2 * np.pi)
        bin_idx = (effective_phase / (2 * np.pi) * self.m_phase_bins).long()
        bin_idx = bin_idx.clamp(0, self.m_phase_bins - 1)

        return bin_idx

    def reset_phase_state(self):
        """Reset phase oscillator state (call at start of new trial/batch)."""
        if hasattr(self, '_phase_theta'):
            del self._phase_theta
        if hasattr(self, '_phase_v_running_mean'):
            del self._phase_v_running_mean
        if hasattr(self, '_batch_phase_offset'):
            del self._batch_phase_offset
        if hasattr(self, '_last_bin_idx'):
            del self._last_bin_idx
        if hasattr(self, '_last_effective_spikes'):
            del self._last_effective_spikes
        if hasattr(self, '_phase_spike_counts'):
            del self._phase_spike_counts
        self._plv_trial_step = 0  # substep counter within current trial

    # =========================================================================
    # PHASE ABLATION METHODS (Pillar 3: Gating-Causality Tests)
    # =========================================================================

    def apply_phase_scramble(self):
        """
        Enable phase-scramble ablation mode for M-gating.

        Phase-scramble destroys temporal structure while keeping rates intact.
        At each substep, phase bins are randomly permuted across the batch.
        If performance drops specifically in high-overlap regime, M-gating mechanism
        is proven (not just "extra parameters").

        Call this before running evaluation trials. Use restore_phase_function()
        to revert.
        """
        if not self.use_m_gating:
            print("[apply_phase_scramble] Model has no M-gating, skipping")
            return

        if not hasattr(self, '_original_get_phase_bin'):
            self._original_get_phase_bin = self._get_phase_bin

        def scrambled_phase_bin(v):
            B = v.shape[0]
            return torch.randint(0, self.m_phase_bins, (B,), device=v.device)

        self._get_phase_bin = scrambled_phase_bin
        self._phase_ablation_mode = 'scramble'
        print("[apply_phase_scramble] Phase-scramble ablation ENABLED")

    def apply_phase_agnostic(self):
        """
        Enable phase-agnostic ablation mode for M-gating.

        Phase-agnostic removes phase information entirely by always using bin 0.
        This collapses all phase-specific modulation to a single uniform gain.
        Stronger ablation than scramble (removes all temporal structure).

        Call this before running evaluation trials. Use restore_phase_function()
        to revert.
        """
        if not self.use_m_gating:
            print("[apply_phase_agnostic] Model has no M-gating, skipping")
            return

        if not hasattr(self, '_original_get_phase_bin'):
            self._original_get_phase_bin = self._get_phase_bin

        def agnostic_phase_bin(v):
            B = v.shape[0]
            return torch.zeros(B, dtype=torch.long, device=v.device)

        self._get_phase_bin = agnostic_phase_bin
        self._phase_ablation_mode = 'agnostic'
        print("[apply_phase_agnostic] Phase-agnostic ablation ENABLED")

    def restore_phase_function(self):
        """
        Restore original phase function after ablation testing.
        """
        if hasattr(self, '_original_get_phase_bin'):
            self._get_phase_bin = self._original_get_phase_bin
            del self._original_get_phase_bin
            self._phase_ablation_mode = None
            print("[restore_phase_function] Original phase function RESTORED")

    def get_phase_ablation_mode(self):
        """Return current phase ablation mode: None, 'scramble', or 'agnostic'."""
        return getattr(self, '_phase_ablation_mode', None)

    def get_gating_diagnostics(self, psp_per_context, state_collector=None):
        """
        Compute structured gating diagnostics from real trial data.

        Args:
            psp_per_context: dict mapping context_name -> psp_trace [B, n_total]
                             (response-epoch PSP from forward pass)
            state_collector: optional list of [B, n_total] states from forward_rnn
                             (used for PV oscillation health check)

        Returns:
            dict with L-gating and M-gating diagnostic statistics
        """
        diag = {}

        # --- L-gating diagnostics ---
        if self.use_l_gating:
            g_per_ctx = {}
            all_g_vals = []
            for ctx_name, psp in psp_per_context.items():
                r_MD = psp[:, self.n_pfc:]
                if getattr(self, 'l_zhang', False):
                    # Zhang mode: direct projection, no bottleneck
                    _Wg = self._masked_arm(self.W_MD_to_pfc) if hasattr(self, '_masked_arm') \
                          else self.W_MD_to_pfc
                    h = r_MD @ _Wg  # [B, n_total] — used for diagnostics
                    # [GATE DIAG FIX 2026-09-17] MIRROR THE FORWARD GATE. The forward path at ~:4267
                    # switched to the Zhang sigmoid today; this diagnostic did not, so it kept
                    # reporting softplus(h + 0.541) -- a gain the network does not compute. With
                    # bounds [0,1] that is not a small difference: at h=0 softplus(0.541)=1.0 clamps
                    # to 1.0 while the real gate is exactly 0.5. Same failure class as the MD-pinning
                    # bug recorded in the comment below, in this very function.
                    if getattr(self, 'zhang_sigmoid_gate', False):
                        _lo_d = float(getattr(self, 'l_gain_min', 0.0))
                        _hi_d = float(getattr(self, 'l_gain_max', 5.0))
                        _p_d = (0.5 - _lo_d) / max(_hi_d - _lo_d, 1e-9)
                        g = _lo_d + (_hi_d - _lo_d) * torch.sigmoid(h + math.log(_p_d / (1.0 - _p_d)))
                        if getattr(self, 'e_gain_link', 'sigmoid') == 'relu':   # mirror the forward link (2026-09-28)
                            g = torch.cat([torch.clamp(h[:, :self.n_e], min=max(0.0, _lo_d), max=_hi_d), g[:, self.n_e:]], dim=1)  # forward's later clamp applies l_gain_min too
                    else:
                        g = torch.nn.functional.softplus(h + self.l_gain_bias)
                        g = torch.clamp(g, min=self.l_gain_min, max=self.l_gain_max)
                    # [2026-09-04] MATCH THE FORWARD PATH. :3690 pins the MD block to 1.0 and this
                    # diagnostic did not, so every logged l_g_mean / l_g_min / l_g_per_celltype['MD']
                    # averaged over MD gains THE MODEL NEVER APPLIES. Those statistics have been cited
                    # in arguments about whether the gain suppresses (l_g_mean 0.8307, l_g_min 0.0151),
                    # so an unpinned diagnostic describes a quantity the network does not compute.
                    g = g.clone()
                    g[:, self.n_pfc:] = 1.0
                    g_per_ctx[ctx_name] = {'g': g}
                    all_g_vals.append(g)
                    diag['l_zhang'] = True
                    continue  # Skip Hadamard/asymmetric/symmetric branches
                h = torch.tanh(r_MD @ self.W_MD_to_h)
                if getattr(self, 'l_pfc_summary', False):
                    E_idx = self.idx['E'] if self.use_cell_types else slice(0, self.n_e)
                    r_PFC_c = psp[:, E_idx] @ self.W_PFC_compress
                    h = torch.tanh(h + torch.tanh(r_PFC_c @ self.W_PFC_to_h))

                if getattr(self, 'l_hadamard', False):
                    # Hadamard mode: compute virtual circuit modulation diagnostics
                    # Must match forward pass: sigmoid(x - 3.0) for E/I safety
                    H_left = torch.sigmoid(torch.einsum('bk,rkn->rbn', h, self.V_left) - 3.0)    # [R, B, N]
                    H_right = torch.sigmoid(torch.einsum('bk,rkn->rbn', h, self.V_right) - 3.0)  # [R, B, N]
                    eff_mod = (H_left.abs() * H_right.abs()).mean(dim=1).mean(dim=0)  # [N]
                    pseudo_g = 1.0 + eff_mod
                    g_per_ctx[ctx_name] = {'g': pseudo_g.unsqueeze(0)}
                    all_g_vals.append(pseudo_g.unsqueeze(0))

                    # Hadamard-specific diagnostics
                    diag['l_hadamard_h_mean'] = h.abs().mean().item()
                    diag['l_hadamard_h_std'] = h.std().item()
                    diag['l_hadamard_h_max'] = h.abs().max().item()
                    diag['l_hadamard_H_left_mean'] = H_left.abs().mean().item()
                    diag['l_hadamard_H_right_mean'] = H_right.abs().mean().item()
                    diag['l_hadamard_eff_mod_mean'] = eff_mod.mean().item()
                    diag['l_hadamard_eff_mod_std'] = eff_mod.std().item()
                    diag['l_hadamard_eff_mod_max'] = eff_mod.max().item()
                    # Per-factor usage: are all R factors active or are some dormant?
                    R = self.l_hadamard_rank
                    factor_strengths = []
                    for r in range(R):
                        f_str = (H_left[r].abs() * H_right[r].abs()).mean().item()
                        factor_strengths.append(f_str)
                        diag[f'l_hadamard_factor_{r}_strength'] = f_str
                    diag['l_hadamard_n_active_factors'] = sum(1 for s in factor_strengths if s > 0.01)
                    diag['l_hadamard_factor_imbalance'] = max(factor_strengths) / (min(factor_strengths) + 1e-8)
                elif getattr(self, 'l_asymmetric', False):
                    gp = torch.nn.functional.softplus(h @ self.U_pre + self.l_gain_bias)
                    go = torch.nn.functional.softplus(h @ self.U_post + self.l_gain_bias)
                    gp = torch.clamp(gp, min=self.l_gain_min, max=self.l_gain_max)
                    go = torch.clamp(go, min=self.l_gain_min, max=self.l_gain_max)
                    g_per_ctx[ctx_name] = {'g_pre': gp, 'g_post': go}
                    all_g_vals.extend([gp, go])
                else:
                    g = torch.nn.functional.softplus(h @ self.U_expand + self.l_gain_bias)
                    g = torch.clamp(g, min=self.l_gain_min, max=self.l_gain_max)
                    g_per_ctx[ctx_name] = {'g': g}
                    all_g_vals.append(g)

            all_g = torch.cat(all_g_vals)
            # [GATE DIAG FIX 2026-09-17] The MD block is pinned to 1.0 (correctly, matching the
            # forward pass), but averaging those 256 ones in with 1024 PFC units puts a FLOOR of
            # n_md/n_total = 0.2 under l_g_mean: l_g_mean = 0.8*g_PFC + 0.2. A true cortical gate of
            # 0.021 therefore logs as 0.217, and 0.194 logs as 0.355 -- a 9x difference compressed to
            # 1.6x. P0 ("ratio of the multiplicative arm's contribution to the additive arm's") is
            # defined on the CORTICAL gate, so report it separately. Existing keys keep their meaning.
            try:
                _g_pfc = torch.cat([_v[:, :self.n_pfc] for _v in all_g_vals])
                diag['l_g_mean_pfc'] = _g_pfc.mean().item()
                diag['l_g_std_pfc'] = _g_pfc.std().item()
                diag['l_g_min_pfc'] = _g_pfc.min().item()
                diag['l_g_max_pfc'] = _g_pfc.max().item()
            except Exception:
                pass
            # [P0 INSTRUMENT 2026-09-17] The canonical question, computed from the two arms' own
            # recorded contributions. Both are mean|delta i_rec| on PFC units at the same substep, so
            # the ratio is dimensionless and needs no external band. NOTE it captures only the
            # POST-gain half of the multiplicative effect (g_pre is already inside i_rec), so it is a
            # LOWER BOUND on the gain channel -- do not report it as the total.
            # [P0 SAMPLING FIX 2026-09-18] Prefer the accumulated MEAN over the last-substep
            # snapshot, and report the sample count so the sampling is visible in the log rather
            # than having to be re-derived. Falls back to the snapshot if nothing accumulated.
            _mn = int(getattr(self, '_p0_mult_n', 0) or 0)
            _an = int(getattr(self, '_p0_add_n', 0) or 0)
            _ma = (float(getattr(self, '_p0_mult_sum', 0.0)) / _mn) if _mn > 0 \
                else getattr(self, '_last_mult_abs', None)
            _aa = (float(getattr(self, '_p0_add_sum', 0.0)) / _an) if _an > 0 \
                else getattr(self, '_last_add_abs', None)
            diag['p0_n_substeps'] = max(_mn, _an)
            # reset the window so the next report is independent of this one
            self._p0_mult_sum = 0.0; self._p0_mult_n = 0
            self._p0_add_sum = 0.0; self._p0_add_n = 0
            if _ma is not None:
                diag['p0_mult_abs'] = float(_ma)
            if _aa is not None:
                diag['p0_add_abs'] = float(_aa)
            if _ma is not None and _aa is not None and _aa > 1e-12:
                diag['p0_mult_over_add'] = float(_ma) / float(_aa)
            diag['l_g_mean'] = all_g.mean().item()
            diag['l_g_std'] = all_g.std().item()
            diag['l_g_min'] = all_g.min().item()
            diag['l_g_max'] = all_g.max().item()
            diag['l_hadamard'] = getattr(self, 'l_hadamard', False)

            # Per-context means
            diag['l_g_per_context'] = {}
            for ctx_name, gd in g_per_ctx.items():
                if 'g' in gd:
                    diag['l_g_per_context'][ctx_name] = gd['g'].mean().item()
                else:
                    diag['l_g_per_context'][ctx_name] = {
                        'pre': gd['g_pre'].mean().item(),
                        'post': gd['g_post'].mean().item(),
                    }

            # Per-cell-type mean g (batch-averaged, neuron-averaged per type)
            if self.use_cell_types:
                # Use symmetric g or g_pre for cell-type breakdown
                ctx0 = list(g_per_ctx.keys())[0]
                g_sample = g_per_ctx[ctx0].get('g', g_per_ctx[ctx0].get('g_pre'))
                g_mean_per_neuron = g_sample.mean(dim=0)  # [n_total]
                diag['l_g_per_celltype'] = {}
                for ct_name, ct_idx in self.idx.items():
                    diag['l_g_per_celltype'][ct_name] = g_mean_per_neuron[ct_idx].mean().item()
                # MD neurons
                diag['l_g_per_celltype']['MD'] = g_mean_per_neuron[self.n_pfc:].mean().item()

            # Asymmetric correlation
            if getattr(self, 'l_asymmetric', False):
                all_pre = torch.cat([g_per_ctx[c]['g_pre'] for c in g_per_ctx])
                all_post = torch.cat([g_per_ctx[c]['g_post'] for c in g_per_ctx])
                pre_avg = all_pre.mean(dim=0)
                post_avg = all_post.mean(dim=0)
                corr = torch.corrcoef(torch.stack([pre_avg, post_avg]))[0, 1].item()
                diag['l_pre_post_corr'] = corr

            # Hadamard-specific diagnostics: factor norms and rank usage
            if getattr(self, 'l_hadamard', False):
                diag['l_V_left_norm'] = self.V_left.norm().item()
                diag['l_V_right_norm'] = self.V_right.norm().item()
                # Per-factor norms to check if all R factors are being used
                diag['l_V_left_per_factor'] = [self.V_left[r].norm().item() for r in range(self.l_hadamard_rank)]
                diag['l_V_right_per_factor'] = [self.V_right[r].norm().item() for r in range(self.l_hadamard_rank)]

            # Effective spectral radius estimate
            # Uses target ρ(W) from init (hp spec_rad) scaled by g²
            # ρ_eff ≈ ρ_target * <g>² (for symmetric pre*post case)
            # For Hadamard: approximate via pseudo-gain
            target_rho = self.hp.get('spectral_radius_target', 1.5)
            g_mean_sq = diag['l_g_mean'] ** 2
            diag['l_eff_spectral_radius'] = target_rho * g_mean_sq

        # --- M-gating diagnostics ---
        if self.use_m_gating:
            # Get the M source tensor (learned or Hebbian)
            if hasattr(self, 'M_gain_bank'):
                mt = self.M_gain_bank.detach()  # [n_bins, n_total]
            elif hasattr(self, 'M_trace'):
                mt = self.M_trace  # [n_bins, n_total]
            else:
                mt = None

        if self.use_m_gating and mt is not None:
            n_bins = mt.shape[0]
            trace_centered = mt - mt.mean(dim=0, keepdim=True)   # per-neuron
            trace_centered = trace_centered - trace_centered.mean(dim=1, keepdim=True)  # per-bin
            m_gains = 1.0 + self.m_gain_alpha * torch.tanh(trace_centered)

            gain_means = m_gains.mean(dim=1).tolist()  # [n_bins]
            gain_mod = m_gains.max(dim=0).values - m_gains.min(dim=0).values
            mean_mod = gain_mod.mean().item()
            n_modulated = (gain_mod > 0.05).sum().item()

            # Preferred-bin diversity
            pref_bins = m_gains.argmax(dim=0)
            bin_counts = torch.zeros(n_bins, device=mt.device)
            for b in range(n_bins):
                bin_counts[b] = (pref_bins == b).sum().float()
            bin_fracs = bin_counts / bin_counts.sum()
            entropy = -(bin_fracs * torch.log(bin_fracs + 1e-12)).sum().item()
            max_entropy = float(np.log(n_bins))
            diversity = entropy / max_entropy if max_entropy > 0 else 0.0

            diag['m_bin_means'] = gain_means
            diag['m_modulation_depth'] = mean_mod
            diag['m_n_modulated'] = n_modulated
            diag['m_n_total'] = mt.shape[1]
            diag['m_neuron_diversity'] = diversity
            diag['m_pref_bin_counts'] = [int(c.item()) for c in bin_counts]

            # Centering validation: verify both centering stages work
            pre_neuron_center = mt - mt.mean(dim=0, keepdim=True)  # step 1
            diag['m_centering_per_neuron_err'] = pre_neuron_center.mean(dim=0).abs().max().item()
            diag['m_centering_per_bin_err'] = trace_centered.mean(dim=1).abs().max().item()

            # Bin occupancy stats
            diag['m_bin_occ_min'] = int(bin_counts.min().item())
            diag['m_bin_occ_max'] = int(bin_counts.max().item())
            diag['m_bin_occ_std'] = bin_counts.std().item()

            # Raw trace magnitude per bin (pre-centering)
            diag['m_trace_norm'] = mt.norm().item()
            diag['m_trace_abs_mean'] = mt.abs().mean().item()
            diag['m_trace_abs_max'] = mt.abs().max().item()

            # Per-bin trace statistics
            for b in range(n_bins):
                diag[f'm_bin_{b}_trace_mean'] = mt[b].mean().item()
                diag[f'm_bin_{b}_trace_std'] = mt[b].std().item()

            # Post-synaptic M diagnostics (CTC excitability windows)
            mt_post = None
            if hasattr(self, 'M_gain_bank_post'):
                mt_post = self.M_gain_bank_post.detach()
            elif hasattr(self, 'M_trace_post'):
                mt_post = self.M_trace_post
            if mt_post is not None:
                tc_post = mt_post - mt_post.mean(dim=0, keepdim=True)
                tc_post = tc_post - tc_post.mean(dim=1, keepdim=True)  # per-bin centering
                m_gains_post = 1.0 + self.m_gain_alpha * torch.tanh(tc_post)
                gain_mod_post = m_gains_post.max(dim=0).values - m_gains_post.min(dim=0).values
                diag['m_post_modulation_depth'] = gain_mod_post.mean().item()
                diag['m_post_bin_means'] = m_gains_post.mean(dim=1).tolist()
                # Post-synaptic centering validation
                diag['m_post_centering_per_neuron_err'] = (mt_post - mt_post.mean(dim=0, keepdim=True)).mean(dim=0).abs().max().item()
                diag['m_post_centering_per_bin_err'] = tc_post.mean(dim=1).abs().max().item()
                diag['m_post_trace_norm'] = mt_post.norm().item()

            # PLV (Phase Locking Value) diagnostic
            if self._plv_count > 0:
                mean_cos = self._plv_cos_sum / self._plv_count
                mean_sin = self._plv_sin_sum / self._plv_count
                plv = np.sqrt(mean_cos**2 + mean_sin**2)
                diag['m_phase_locking_value'] = plv
                if plv < 0.3:
                    diag['m_plv_warning'] = (
                        f"PLV={plv:.3f}<0.3: phase not locked, M-gating meaningless")
                # Reset accumulator for next diagnostic window
                self._plv_cos_sum = 0.0
                self._plv_sin_sum = 0.0
                self._plv_count = 0

            # Oscillator health: PV autocorrelation from state_collector
            if state_collector is not None and len(state_collector) > 2:
                states = torch.stack(state_collector[1:])  # [T, B, n_total]
                pv_idx = self.idx['PV'] if self.use_cell_types else slice(self.n_e, self.n_rnn)
                pv_trace = states[:, :, pv_idx].mean(dim=-1).mean(dim=1)  # [T]
                pv_detrended = pv_trace - pv_trace.mean()
                T_len = len(pv_detrended)
                pv_np = pv_detrended.cpu().numpy()
                ac = np.correlate(pv_np, pv_np, mode='full')[T_len-1:]
                ac = ac / (ac[0] + 1e-12)
                peak_lag, peak_val = 0, 0.0
                for lag in range(3, min(T_len // 2, 30)):
                    if ac[lag] > ac[lag - 1] and ac[lag] > ac[lag + 1]:
                        peak_lag, peak_val = lag, ac[lag]
                        break
                # Frame-rate sampling = 50Hz (20ms/frame), Nyquist = 25Hz
                # Gamma oscillations (40Hz) alias to |40-50|=10Hz at this rate
                frame_rate = 1.0 / (self.dt * 10)  # substeps=10 → 50Hz frame rate
                osc_freq = frame_rate / peak_lag if peak_lag > 0 else 0.0
                diag['m_osc_autocorr'] = peak_val
                diag['m_osc_lag'] = peak_lag
                diag['m_osc_freq'] = osc_freq
                # Flag aliasing: if detected freq matches expected alias of gamma
                pv_freq = getattr(self, 'pv_osc_freq', 0)
                if pv_freq > frame_rate / 2 and peak_val > 0.3:
                    alias_freq = abs(pv_freq - frame_rate)
                    if abs(osc_freq - alias_freq) < 3.0:
                        diag['m_osc_freq_note'] = (
                            f"detected {osc_freq:.0f}Hz is alias of {pv_freq:.0f}Hz "
                            f"(frame rate={frame_rate:.0f}Hz, Nyquist={frame_rate/2:.0f}Hz)")
                diag['m_pv_temporal_std'] = pv_trace.std().item()

                # Graceful degradation check: oscillation dead but M still active
                if peak_val < 0.3 and mean_mod > 0.05:
                    diag['m_degradation_warning'] = (
                        f"PV autocorr={peak_val:.3f}<0.3 but M_mod={mean_mod:.3f}>0.05: "
                        f"phase is noise, M gains are meaningless"
                    )

        # --- Combined L×M diagnostics ---
        if self.use_l_gating and self.use_m_gating and 'l_g_mean' in diag and 'm_bin_means' in diag:
            # g_times_m_product: effective combined gain stats
            # Use first context's g and current M_trace gains
            ctx0 = list(psp_per_context.keys())[0]
            psp0 = psp_per_context[ctx0]
            r_MD = psp0[:, self.n_pfc:]
            if getattr(self, 'l_zhang', False):
                _Wg2 = self._masked_arm(self.W_MD_to_pfc) if hasattr(self, '_masked_arm') \
                       else self.W_MD_to_pfc
                h_fb = r_MD @ _Wg2
                g_sample = torch.nn.functional.softplus(h_fb + self.l_gain_bias)
                g_sample = torch.clamp(g_sample, min=self.l_gain_min, max=self.l_gain_max)
                g_sample = g_sample.clone()
                g_sample[:, self.n_pfc:] = 1.0   # match the forward pin at :3690 (see above)
            elif hasattr(self, 'W_MD_to_h'):
                h = torch.tanh(r_MD @ self.W_MD_to_h)
                if getattr(self, 'l_pfc_summary', False):
                    E_idx = self.idx['E'] if self.use_cell_types else slice(0, self.n_e)
                    r_PFC_c = psp0[:, E_idx] @ self.W_PFC_compress
                    h = torch.tanh(h + torch.tanh(r_PFC_c @ self.W_PFC_to_h))
                if self.l_hadamard:
                    g_sample = torch.ones(psp0.shape[0], self.n_total, device=psp0.device)
                elif hasattr(self, 'U_pre') and self.l_asymmetric:
                    g_sample = torch.nn.functional.softplus(h @ self.U_pre + self.l_gain_bias)
                elif hasattr(self, 'U_expand'):
                    g_sample = torch.nn.functional.softplus(h @ self.U_expand + self.l_gain_bias)
                else:
                    g_sample = torch.ones(psp0.shape[0], self.n_total, device=psp0.device)
            else:
                g_sample = torch.ones(psp0.shape[0], self.n_total, device=psp0.device)
            # Average M-gain across bins (what a typical spike sees)
            if hasattr(self, 'M_gain_bank'):
                mt = self.M_gain_bank
            elif hasattr(self, 'M_trace'):
                mt = self.M_trace
            else:
                mt = None
            if mt is not None:
                tc = mt - mt.mean(dim=0, keepdim=True)
                m_avg = (1.0 + self.m_gain_alpha * torch.tanh(tc)).mean(dim=0)  # [n_total]
                combined = g_sample.mean(dim=0) * m_avg  # [n_total]
            else:
                combined = g_sample.mean(dim=0)
            diag['lm_combined_mean'] = combined.mean().item()
            diag['lm_combined_std'] = combined.std().item()
            diag['lm_combined_min'] = combined.min().item()
            diag['lm_combined_max'] = combined.max().item()

            # --- L×M interaction metrics (Feb 26, 2026) ---
            # 1. Effective gain per phase bin: g_L × g_M[bin] for each bin
            if mt is not None:
                tc = mt - mt.mean(dim=0, keepdim=True)
                tc = tc - tc.mean(dim=1, keepdim=True)
                m_gains_per_bin = 1.0 + self.m_gain_alpha * torch.tanh(tc)  # [n_bins, n_total]
                g_l_mean = g_sample.mean(dim=0)  # [n_total]
                eff_gain_per_bin = g_l_mean.unsqueeze(0) * m_gains_per_bin  # [n_bins, n_total]
                diag['lm_effective_gain_per_bin_mean'] = eff_gain_per_bin.mean(dim=1).tolist()

                # 2. L-gain phase variance: does L-gain differ across M-phase bins?
                # Recompute g_L for each context, check if h varies with phase
                h_norms = []
                for ctx_name, psp in psp_per_context.items():
                    r_MD = psp[:, self.n_pfc:]
                    if getattr(self, 'l_zhang', False):
                        h_ctx = r_MD @ self.W_MD_to_pfc
                    elif hasattr(self, 'W_MD_to_h'):
                        h_ctx = torch.tanh(r_MD @ self.W_MD_to_h)
                    else:
                        continue
                    h_norms.append(h_ctx.norm(dim=-1).mean().item())
                diag['lm_l_gain_phase_variance'] = float(np.std(h_norms)) if len(h_norms) > 1 else 0.0

                # 3. MD control signal norm per phase bin (if state_collector available)
                diag['lm_h_norm_per_bin'] = [h.norm(dim=-1).mean().item()]  # current h only

                # 4. Routing diversity: SVD participation ratio of effective gain matrix
                # High = L×M creates multiple distinct gain patterns. Low = redundant.
                try:
                    eff_centered = eff_gain_per_bin - eff_gain_per_bin.mean(dim=0, keepdim=True)
                    U, S, Vh = torch.linalg.svd(eff_centered, full_matrices=False)
                    S_norm = S / (S.sum() + 1e-12)
                    participation_ratio = 1.0 / (S_norm ** 2).sum().item()
                    diag['lm_routing_diversity'] = participation_ratio
                except Exception:
                    diag['lm_routing_diversity'] = 0.0

        return diag

    def format_gating_diagnostics(self, diag):
        """Format gating diagnostics dict into compact terminal string."""
        lines = []
        if 'l_g_mean' in diag:
            eff_rho = diag.get('l_eff_spectral_radius', float('nan'))
            if diag.get('l_hadamard', False) and 'l_hadamard_eff_mod_mean' in diag:
                # Hadamard mode: show virtual circuit factor diagnostics
                n_active = diag.get('l_hadamard_n_active_factors', 0)
                n_total_f = getattr(self, 'l_hadamard_rank', 0)
                lines.append(
                    f"[GATING] L=HADAMARD: h={diag['l_hadamard_h_mean']:.3f}±{diag['l_hadamard_h_std']:.3f} "
                    f"(max={diag['l_hadamard_h_max']:.3f}) | "
                    f"H_L={diag['l_hadamard_H_left_mean']:.3f} H_R={diag['l_hadamard_H_right_mean']:.3f} | "
                    f"eff_mod={diag['l_hadamard_eff_mod_mean']:.4f}±{diag['l_hadamard_eff_mod_std']:.4f} | "
                    f"factors={n_active}/{n_total_f} | eff_rho≈{eff_rho:.2f}"
                )
            else:
                # Diagonal/asymmetric mode
                ctx_str = ""
                ctx_data = diag.get('l_g_per_context', {})
                for ctx_name, val in ctx_data.items():
                    short = ctx_name[:2]
                    if isinstance(val, dict):
                        ctx_str += f" {short}:pre={val['pre']:.3f},post={val['post']:.3f}"
                    else:
                        ctx_str += f" {short}={val:.3f}"
                lines.append(
                    f"[GATING] g: {diag['l_g_mean']:.3f}±{diag['l_g_std']:.3f} "
                    f"[{diag['l_g_min']:.3f},{diag['l_g_max']:.3f}] | "
                    f"gPFC={diag.get('l_g_mean_pfc', float('nan')):.3f} | "
                    f"P0={diag.get('p0_mult_over_add', float('nan')):.3f}[n={diag.get('p0_n_substeps', 0)}] "
                    f"(|dmult|={diag.get('p0_mult_abs', float('nan')):.3e} "
                    f"|dadd|={diag.get('p0_add_abs', float('nan')):.3e}) |{ctx_str} | eff_rho≈{eff_rho:.2f}"
                )
                if 'l_pre_post_corr' in diag:
                    lines[-1] += f" | pre/post_corr={diag['l_pre_post_corr']:.3f}"

        if 'm_bin_means' in diag:
            bins_str = ','.join(f'{v:.3f}' for v in diag['m_bin_means'])
            osc_str = ""
            if 'm_osc_autocorr' in diag:
                freq_note = ""
                if 'm_osc_freq_note' in diag:
                    freq_note = f" (ALIAS of gamma)"
                osc_str = (f" | osc={diag['m_osc_autocorr']:.3f}"
                          f"@{diag['m_osc_freq']:.1f}Hz{freq_note}")
            plv_str = ""
            if 'm_phase_locking_value' in diag:
                plv_str = f" | PLV={diag['m_phase_locking_value']:.3f}"
            post_str = ""
            if 'm_post_modulation_depth' in diag:
                post_bins = ','.join(f'{v:.3f}' for v in diag['m_post_bin_means'])
                post_str = f" | post_mod={diag['m_post_modulation_depth']:.3f} [{post_bins}]"
            lines.append(
                f"[PHASE]  M_mod={diag['m_modulation_depth']:.3f} "
                f"div={diag['m_neuron_diversity']:.2f} "
                f"n_mod={diag['m_n_modulated']}/{diag['m_n_total']}{plv_str} | "
                f"bins=[{bins_str}]{post_str}{osc_str}"
            )
            if 'm_centering_per_neuron_err' in diag:
                n_err = diag['m_centering_per_neuron_err']
                b_err = diag['m_centering_per_bin_err']
                if n_err > 0.01 or b_err > 0.01:
                    lines.append(f"[WARN]   M centering error: per_neuron={n_err:.4f} per_bin={b_err:.4f}")
            if 'm_bin_occ_min' in diag:
                occ_min = diag['m_bin_occ_min']
                occ_max = diag['m_bin_occ_max']
                n_total = diag.get('m_n_total', 1)
                expected_per_bin = n_total / len(diag.get('m_bin_means', [1]))
                if occ_min < expected_per_bin * 0.3:
                    lines.append(f"[WARN]   M bin imbalance: min={occ_min} max={occ_max} (expect ~{expected_per_bin:.0f})")
            if 'm_plv_warning' in diag:
                lines.append(f"[WARN]   {diag['m_plv_warning']}")
            if 'm_degradation_warning' in diag:
                lines.append(f"[WARN]   {diag['m_degradation_warning']}")

        if 'lm_combined_mean' in diag:
            lines.append(
                f"[L*M]    combined: {diag['lm_combined_mean']:.3f}±{diag['lm_combined_std']:.3f} "
                f"[{diag['lm_combined_min']:.3f},{diag['lm_combined_max']:.3f}]"
            )
            # L×M interaction metrics
            if 'lm_effective_gain_per_bin_mean' in diag:
                bins_str = ','.join(f'{v:.3f}' for v in diag['lm_effective_gain_per_bin_mean'])
                div = diag.get('lm_routing_diversity', 0.0)
                lvar = diag.get('lm_l_gain_phase_variance', 0.0)
                lines.append(
                    f"[L*M]    eff_gain/bin=[{bins_str}] | "
                    f"L_phase_var={lvar:.4f} | route_div={div:.2f}"
                )
        return '\n    '.join(lines)

    def compute_output(self, state_collector):
        """
        Compute output from state collector (for testing/validation).

        Args:
            state_collector: List of [B, n_total] states (PSP or raw spikes)

        Returns:
            output: [T, B, n_output] output logits
        """
        # Remove initial state
        states = torch.stack(state_collector[1:])  # [T, B, n_total]
        T, B, _ = states.shape

        # Extract PFC neurons only (no MD in readout)
        pfc_states = states[:, :, :self.n_rnn]  # [T, B, n_rnn]

        if self.use_li_readout:
            # LI readout mode (matches srnn-2afc)
            # STEP 2: Use exponentially stable discretization (not Euler)
            # Prevents numerical explosion when dt/tau is large

            # Stable exponential decay factors
            alpha_syn = torch.exp(torch.tensor(-self.dt / self.tau_li_syn, device=self.device))
            alpha_mem = torch.exp(torch.tensor(-self.dt / self.tau_li_mem, device=self.device))

            # Initialize LI state
            v_li = torch.zeros(B, self.n_output, device=self.device)
            i_li = torch.zeros(B, self.n_output, device=self.device)

            outputs = []
            for t in range(T):
                spikes_t = pfc_states[t]  # [B, n_rnn] raw spikes

                # Linear transformation (spikes → currents)
                i_input = torch.matmul(spikes_t, self.weight_out) + self.bias_out  # [B, n_output]

                # LI synaptic dynamics (exponentially stable)
                i_li = alpha_syn * i_li + (1 - alpha_syn) * i_input

                # LI membrane dynamics (exponentially stable)
                v_li = alpha_mem * v_li + (1 - alpha_mem) * i_li

                outputs.append(v_li.clone())

            output = torch.stack(outputs)  # [T, B, n_output]

        else:
            # Direct linear readout (PSP mode or direct membrane voltage mode)
            # NOTE: Softplus was destroying linear separability - removed
            # pfc_states contains either:
            #   - PSP traces (if direct_readout=False, default)
            #   - Raw membrane voltages (if direct_readout=True, 53% baseline)

            # Reshape for matmul
            pfc_flat = pfc_states.reshape(T * B, self.n_rnn)

            # Linear readout (NO activation)
            output_flat = torch.matmul(pfc_flat, self.weight_out) + self.bias_out
            output = output_flat.reshape(T, B, self.n_output)

        return output

    def get_celltype_firing_rates(self, spike_collector):
        """
        Compute per-cell-type firing rates from spike trains.

        Args:
            spike_collector: List of [B, n_total] binary spikes (NOT PSP)

        Returns:
            dict with keys 'E', 'PV', 'SOM', 'VIP', 'MD' and firing rates in Hz
        """
        if not self.use_cell_types:
            # Simple E/I model
            spikes = torch.stack(spike_collector[1:])  # [T, B, n_total]
            E_spikes = spikes[:, :, :self.n_e].sum()
            I_spikes = spikes[:, :, self.n_e:self.n_rnn].sum()
            MD_spikes = spikes[:, :, self.n_rnn:].sum()

            T, B = spikes.shape[:2]
            duration = T * self.dt * self.substeps_per_frame  # Total time in seconds

            return {
                'E': (E_spikes / (self.n_e * B * duration)).item(),
                'I': (I_spikes / (self.n_i * B * duration)).item(),
                'MD': (MD_spikes / (self.n_md * B * duration)).item() if self.n_md > 0 else 0.0
            }

        # Cell-type model: compute separately for each type
        spikes = torch.stack(spike_collector[1:])  # [T, B, n_total]
        T, B = spikes.shape[:2]
        duration = T * self.dt * self.substeps_per_frame  # Total time in seconds

        # Extract spikes for each cell type using idx
        E_spikes = spikes[:, :, self.idx['E']].sum()
        PV_spikes = spikes[:, :, self.idx['PV']].sum()
        SOM_spikes = spikes[:, :, self.idx['SOM']].sum()
        VIP_spikes = spikes[:, :, self.idx['VIP']].sum()
        MD_spikes = spikes[:, :, self.n_rnn:].sum()

        return {
            'E': (E_spikes / (self.n_e * B * duration)).item(),
            'PV': (PV_spikes / (self.n_pv * B * duration)).item() if self.n_pv > 0 else 0.0,
            'SOM': (SOM_spikes / (self.n_som * B * duration)).item() if self.n_som > 0 else 0.0,
            'VIP': (VIP_spikes / (self.n_vip * B * duration)).item() if self.n_vip > 0 else 0.0,
            'MD': (MD_spikes / (self.n_md * B * duration)).item() if self.n_md > 0 else 0.0
        }


# Compatibility: Make this importable as EIRNN replacement
NorseLIF_EIRNN = NorseLIF_RNN


if __name__ == "__main__":
    """Quick smoke test"""
    print("="*80)
    print("Norse LIF RNN - Smoke Test")
    print("="*80)

    # Minimal hp dict (match model_A_1)
    hp = {
        'n_input': 6,
        'n_rnn': 256,
        'n_md': 30,
        'n_output': 4,
        'e_prop': 0.8,
    }

    # Create model
    model = NorseLIF_RNN(hp, is_cuda=False)
    print(f"\n✓ Model created")

    # Test forward pass
    B, T = 16, 10
    inputs = torch.randn(T, B, 6)  # [T, B, n_input]
    init_state = torch.zeros(B, 286)  # [B, n_rnn+n_md]

    print(f"\nRunning forward pass...")
    print(f"  Input: {inputs.shape}")
    print(f"  Init state: {init_state.shape}")

    state_collector = model.forward_rnn(inputs, init_state)

    print(f"\n✓ Forward pass complete")
    print(f"  States collected: {len(state_collector)} (expected {T+1})")
    print(f"  State shape: {state_collector[0].shape} (expected [B, n_total])")

    # Test output computation
    output = model.compute_output(state_collector)
    print(f"\n✓ Output computed")
    print(f"  Output: {output.shape} (expected [T, B, n_output])")
    print(f"  Output range: [{output.min():.3f}, {output.max():.3f}]")

    # Check PSP statistics
    final_psp = state_collector[-1]
    print(f"\n✓ PSP statistics (final timestep):")
    print(f"  Mean: {final_psp.mean():.4f}")
    print(f"  Std: {final_psp.std():.4f}")
    print(f"  Range: [{final_psp.min():.4f}, {final_psp.max():.4f}]")

    print(f"\n" + "="*80)
    print(f"SMOKE TEST PASSED ✓")
    print(f"="*80)
