"""
MASTER UTILITIES - Central Import Hub
======================================

This module provides a central import point for all utilities needed
across train.py and diagnostics.py scripts.

Organization:
    - Configuration: Norse hyperparameters, training settings
    - Logging: Automatic log routing and organization
    - Diagnostics: Model introspection and validation
    - Helpers: Common utility functions

Usage:
    from utils import get_hp, get_log_path, ModelDiagnostics
"""

import os
import sys
from pathlib import Path
import json
import numpy as np
import torch

# ==============================================================================
# IMPORTS FROM CONSOLIDATED MODULES
# ==============================================================================

# Log routing
from log_helper import get_log_path, LOGS_BASE, LOG_ROUTES

# Model diagnostics
from model_diagnostics import ModelDiagnostics

# Config (we'll import key parameters here)
from config_norse import (
    # Training
    LEARNING_RATE_STAGE1,
    LEARNING_RATE_STAGE2,
    BATCH_SIZE,
    EPOCHS,
    GRAD_CLIP,
    CLIP_GRADIENTS,
    OPTIMIZER,
    WEIGHT_DECAY,

    # Architecture
    N_PFC,
    N_MD,
    N_INPUT,
    N_OUTPUT,
    DALE,
    EI_RATIO,

    # Norse LIF
    DT,
    TAU_MEM,
    TAU_SYN_EX,
    TAU_SYN_IH,
    TAU_ADAPTATION,
    V_TH,
    V_RESET,
    V_LEAK,
    ALPHA_SG,
    BETA_SFA,
    SFA_RATIO,
    RHO,
)

# ==============================================================================
# HYPERPARAMETER LOADING
# ==============================================================================

def load_hp_from_checkpoint(checkpoint_path):
    """Load hyperparameters from pretrained model checkpoint."""
    hp_path = os.path.join(checkpoint_path, 'hp.json')
    with open(hp_path, 'r') as f:
        hp = json.load(f)
    return hp

def get_default_hp(context='HL_task'):
    """Get default hyperparameters for given context."""
    # Load from pretrained model_A_1 (single context HL)
    model_path = '/home/alexdoran/Desktop/PFC_MD_NORSE/SPIKING_MODEL/pfc-md/pretrained_models/model_A_1/type8_256_30_0.999_600_model_1'
    hp = load_hp_from_checkpoint(model_path)

    # Add RNG
    hp['rng'] = np.random.RandomState(42)

    return hp

# ==============================================================================
# COMMON HELPER FUNCTIONS
# ==============================================================================

def set_seed(seed=42, benchmark=False):
    """Set all random seeds for reproducibility.

    Args:
        seed: Random seed
        benchmark: If True, enable cudnn.benchmark for faster convolutions
                   (slight non-determinism but ~5-10% speedup)
    """
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = not benchmark
        torch.backends.cudnn.benchmark = benchmark
        # Use TF32 on Ampere+ GPUs for faster matmuls (~10% speedup)
        torch.set_float32_matmul_precision('high')

def get_device(device_str='cuda'):
    """Get torch device, falling back to CPU if CUDA unavailable."""
    if device_str == 'cuda' and torch.cuda.is_available():
        return torch.device('cuda')
    return torch.device('cpu')

def count_parameters(model):
    """Count trainable and total parameters in model."""
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return trainable, total

def format_time(seconds):
    """Format seconds into human-readable time string."""
    if seconds < 60:
        return f"{seconds:.1f}s"
    elif seconds < 3600:
        mins = seconds / 60
        return f"{mins:.1f}m"
    else:
        hours = seconds / 3600
        return f"{hours:.2f}h"

def save_checkpoint(model, optimizer, epoch, metrics, save_path):
    """Save training checkpoint."""
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'metrics': metrics,
    }
    torch.save(checkpoint, save_path)
    print(f"Checkpoint saved: {save_path}")

def load_checkpoint(checkpoint_path, model, optimizer=None):
    """Load training checkpoint."""
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    model.load_state_dict(checkpoint['model_state_dict'])

    if optimizer is not None and 'optimizer_state_dict' in checkpoint:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

    epoch = checkpoint.get('epoch', 0)
    metrics = checkpoint.get('metrics', {})

    return epoch, metrics

# ==============================================================================
# LABEL EXTRACTION (CRITICAL FIX #2)
# ==============================================================================

def extract_labels_FIXED(trial, y_tensor):
    """
    Extract labels from LAST response frame.

    CRITICAL FIX #2: Use resp_off-1, NOT argmax!
    argmax returns FIRST active frame (77), not LAST (101).

    Args:
        trial: Trial object with epochs attribute
        y_tensor: torch.Tensor of shape [T, B, n_output]

    Returns:
        labels: torch.Tensor of shape [B] with class labels
    """
    resp_off = trial.epochs['response'][1][0]  # Response end frame (102)
    last_frame_idx = resp_off - 1  # Last frame index (101)

    y_classes = y_tensor.argmax(dim=-1)  # [T, B]
    labels = y_classes[last_frame_idx, :]  # [B]

    return labels

def get_context_labels(context_name, batch_size=64):
    """
    Extract context labels (0 for HL, 1 for RDM).

    Args:
        context_name: 'HL_task' or 'RDM_task'
        batch_size: Number of samples in batch

    Returns:
        context_labels: np.ndarray of shape [batch_size] with context IDs
    """
    context_id = 0 if context_name == 'HL_task' else 1
    return np.full(batch_size, context_id, dtype=np.int64)

# ==============================================================================
# PRINTING UTILITIES
# ==============================================================================

def print_training_header(mode, args):
    """Print training header with configuration."""
    print("=" * 80)
    print(f"TRAINING MODE: {mode}")
    print("=" * 80)
    print(f"Epochs: {args.epochs}")
    print(f"Batch size: {args.batch_size}")
    print(f"Learning rate: {args.lr}")
    print(f"Device: {args.device}")
    print(f"Seed: {args.seed}")
    print("=" * 80)
    print()

def print_diagnostic_header(mode, context=None):
    """Print diagnostic header."""
    print("=" * 80)
    print(f"DIAGNOSTIC MODE: {mode}")
    if context:
        print(f"Context: {context}")
    print("=" * 80)
    print()

# ==============================================================================
# TASK UTILITIES
# ==============================================================================

def load_task_module():
    """Load task module from PFC-MD framework."""
    task_path = '/home/alexdoran/Desktop/PFC_MD_NORSE/SPIKING_MODEL/pfc-md/multi_4present_context'
    if task_path not in sys.path:
        sys.path.insert(0, task_path)
    import task as task_module
    return task_module

# ==============================================================================
# SPECTRAL CONTROL UTILITIES
# ==============================================================================

# [2026-07-16] RENAMED from compute_spectral_radius_power_iteration. The old name was a MISNOMER: this
# returns the spectral NORM (sigma_max), not the spectral radius (rho). Math deliberately UNCHANGED
# (sigma >= rho, so the cap stays conservative). MEASURED: the penalty is INERT on 0/9 canonicals
# (sigma 1.56-1.70 vs cap rho_max=2.0), so the rename has zero effect on the paper. It DOES bind on
# some non-canonical runs (hier_lgating_s456 pinned sigma=2.000 while true rho=0.636).
def compute_spectral_norm_power_iteration(W, n_iterations=3):
    """
    ⚠️ MISNOMER (documented 2026-07-16). THIS RETURNS THE SPECTRAL **NORM** (σ_max, the largest SINGULAR
    value), **NOT** the spectral radius ρ (the largest |eigenvalue|). The name and the old docstring were
    FALSE. The behaviour is UNCHANGED on purpose; only the description is now true. See the note below
    before you "fix" the math.

    WHY IT IS σ AND NOT ρ: line ~265 iterates `v <- Wᵀ(W v)`, i.e. power iteration on WᵀW, which converges
    to the top RIGHT-SINGULAR vector; the return `‖Wv‖/‖v‖` is then σ_max by definition. Power iteration for
    ρ would iterate `v <- W v` and return the Rayleigh quotient.

    WHY IT WENT UNNOTICED FOR MONTHS: the old doctest was `W = torch.eye(256) * 0.75`, a SYMMETRIC matrix.
    For symmetric (more generally normal) W, ρ == σ exactly, so the example printed 0.75 and "passed" while
    the bug is only visible on a NON-NORMAL matrix, which every trained W_rec is.

    MEASURED on the live `20260716_103730_DALE_LEARN_a_s21/checkpoint_E1.pt` PFC block:
        true ρ(P) = 0.7106      σ_max(P) = 1.7430   (2.45×)      this function returns 1.7430

    IS IT HARMFUL? NO, and this is why the math is deliberately NOT changed here:
      * σ ≥ ρ for every matrix, so penalising/capping σ is CONSERVATIVE: it bounds ρ too. The hard cap at
        rho_max=2.0 therefore never permits ρ > 2.0. It is MISLABELLED, not unstable.
      * Penalising σ is itself a coherent, standard regulariser (Miyato et al. spectral normalisation).
      * REAL but subtle cost: σ_max clamps NON-NORMAL TRANSIENT AMPLIFICATION, which is the exact thing the
        comment at ~line 281 says it wants to PRESERVE ("effective rho can reach 1.5-3.0 briefly").
      * Switching to true ρ would make the penalty ~10,000× weaker (measured: 0.1*relu(1.743-0.70)² =
        0.10879 → 0.1*relu(0.711-0.70)² = 0.00001), i.e. it would effectively REMOVE the regulariser.

    DO NOT SILENTLY SWITCH THIS TO ρ. Every model in the repo (all 9 canonicals, DALE_LEARN_h_s21 which
    carries the anchor result, and the additive/mult arms training now) was trained under the σ penalty.
    Changing it mid-programme would (a) alter the loss under running experiments and (b) destroy
    comparability with every existing checkpoint. That is a MODEL change requiring a clean retrain boundary
    and a USER decision, not a drive-by bug fix. Every logged `rho=` value in this repo is a σ.

    For the TRUE spectral radius use `compute_spectral_radius_exact(model)` (below), or `np.linalg.eigvals`.

    Args:
        W: Weight matrix [N, N] (torch.Tensor)
        n_iterations: Power iteration steps (3 is sufficient, default: 3)
                      Reduced from 5 for performance (2× faster, <1% accuracy loss)

    Returns:
        spectral_norm: float (largest SINGULAR value σ_max; NOT the spectral radius)

    Example (non-normal, so σ != ρ; this is the case that exposes the misnomer):
        >>> W = torch.tensor([[0.5, 4.0], [0.0, 0.5]])   # ρ = 0.5 (both eigenvalues), σ_max ≈ 4.06
        >>> compute_spectral_norm_power_iteration(W)   # returns ≈ 4.06, NOT 0.5
    """
    with torch.no_grad():
        v = torch.randn(W.shape[1], device=W.device)
        for _ in range(n_iterations):
            v = torch.mv(W.t(), torch.mv(W, v))
            v = v / (v.norm() + 1e-8)
        spec = torch.sqrt(torch.mv(W, v).dot(torch.mv(W, v)) / (v.dot(v) + 1e-12))
        return spec.item()


def compute_spectral_penalty_differentiable(model, threshold=0.70):
    """
    Compute differentiable soft spectral penalty: max(0, ρ - threshold)²
    Uses power iteration with autograd enabled.

    CRITICAL: This is the SOFT penalty that goes in the LOSS function.
    Creates gradient signal to prevent ρ from growing beyond threshold.

    Bio-realistic justification for threshold:
        - Cortical E/I balanced networks: ρ ≈ 1.0 (edge of chaos)
        - Transient amplification (non-normal dynamics): effective ρ can reach 1.5-3.0 briefly
        - Default threshold 0.70 targets the PFC-PFC block only; the full network
          effective ρ will be higher due to MD→PFC feedback

    Args:
        model: NorseLIF_RNN model with weight_hh attribute
        threshold: Soft penalty threshold (default: 0.70)

    Returns:
        penalty: torch.Tensor (scalar, differentiable)
    """
    W = model.weight_hh  # Keep gradients!
    n_rnn = getattr(model, 'n_rnn', W.shape[0])
    P = W[:n_rnn, :n_rnn]

    # Power iteration (differentiable) - 3 iterations for speed
    v = torch.randn(P.shape[1], device=P.device, requires_grad=False)
    for _ in range(3):
        v = torch.mv(P.t(), torch.mv(P, v))
        v = v / (v.norm() + 1e-8)

    # Spectral radius estimate (differentiable via autograd)
    spec = torch.sqrt(torch.mv(P, v).dot(torch.mv(P, v)) / (v.dot(v) + 1e-12))

    # Soft hinge penalty
    penalty = torch.relu(spec - threshold) ** 2

    return penalty


def project_spectral_radius_hard_cap(model, rho_max=0.80):
    """
    Hard spectral radius cap (safety backup, should trigger <10% if soft works).
    Rescales PFC recurrent weights to keep ρ ≤ rho_max.

    CRITICAL: This is the HARD cap applied AFTER optimizer step.
    No gradients - direct weight modification as a safety backup.

    Bio-realistic justification:
        rho_max=2.0 preserves transient amplification (non-normal dynamics)
        while preventing chaos. Cortical networks operate near edge of chaos
        (ρ≈1.0) with brief transient amplification up to 2-3x. Phase structure
        (communication-through-coherence) requires stable, not chaotic, dynamics.

    Args:
        model: NorseLIF_RNN model with weight_hh
        rho_max: Hard cap threshold (default: 0.80)

    Returns:
        spectral_radius: float (measured ρ before capping)
        projection_triggered: bool (True if rescaling was needed)
    """
    W = model.weight_hh.data
    n_rnn = getattr(model, 'n_rnn', W.shape[0])

    # Enforce Dale's law (E+/I- signs) for cell-type models
    if hasattr(model, 'idx'):
        E_idx = model.idx['E']
        I_idx = torch.cat([model.idx['PV'], model.idx['SOM'], model.idx['VIP']])
        W[:n_rnn, E_idx] = torch.relu(W[:n_rnn, E_idx])
        W[:n_rnn, I_idx] = -torch.relu(-W[:n_rnn, I_idx])

    # Re-apply connectivity masks (PFC motifs, MD channels)
    # [ZHANG #4] When the model owns a FUNCTIONAL mask the in-place re-application below is both
    # redundant and harmful -- it IS the geometric-decay site. Skip the whole block.
    _fn_mask = bool(getattr(model, 'functional_hh_mask', False))
    if hasattr(model, 'pfc_mask') and not _fn_mask:
        W[:n_rnn, :n_rnn] *= model.pfc_mask

    if hasattr(model, 'md1_mask') and hasattr(model, 'md2_mask') and not _fn_mask:
        n_md1 = getattr(model, 'n_md1', model.n_md // 2)
        n_md2 = getattr(model, 'n_md2', model.n_md - n_md1)
        md1_start = n_rnn
        md1_end = n_rnn + n_md1
        md2_start = md1_end
        md2_end = md2_start + n_md2

        W[:n_rnn, md1_start:md1_end] *= model.md1_mask
        W[:n_rnn, md2_start:md2_end] *= model.md2_mask

    # Zero MD→MD recurrence every step (Zhang 2025: MD is feedforward only)
    n_md = getattr(model, 'n_md', 0)
    if n_md > 0:
        W[n_rnn:, n_rnn:] = 0.0

    # [D.29w AUTAPSE-LIVE] --no_autapse re-imposed after EVERY optimizer step, before the spectral measurement. pfc_mask and the
    # md masks carry no zero diagonal, and hh_mask is read only under --functional_hh_mask (which OOMs n1024), so without this
    # the flag never reached the weights (ZCAN3_s404 E1 raw diagonal nonzero 930/1024). Idempotent; no-op without the flag.
    if bool(getattr(model, 'hp', {}).get('no_autapse', False)):
        W.fill_diagonal_(0.0)

    # [2026-09-27 ZHANG FIG 6a, --exc_md2_density] sparser Exc->MD2 re-imposed after EVERY optimizer step (binary mask,
    # idempotent). The buffer exists only when the flag was set at build, so the default path does nothing here.
    _em2 = getattr(model, 'exc_md2_mask', None)
    if _em2 is not None and n_md > 0:
        _em2_n1 = getattr(model, 'n_md1', n_md // 2)
        _em2_e = model.idx['E'].to(W.device) if isinstance(model.idx['E'], torch.Tensor) else torch.as_tensor(model.idx['E'], device=W.device)
        W[n_rnn + _em2_n1:n_rnn + n_md, _em2_e] *= _em2.to(W.device)

    # Measure spectral radius (3 power iterations for speed)
    P = W[:n_rnn, :n_rnn]
    spec = compute_spectral_norm_power_iteration(P, n_iterations=3)

    # Hard cap if needed
    projection_triggered = False
    if spec > rho_max:
        projection_triggered = True
        P.mul_(rho_max / spec)
        W[:n_rnn, :n_rnn] = P

    # [ORDERING FIX 2026-09-04] THIS BLOCK MUST RUN **AFTER** THE SPECTRAL RESCALE, NOT BEFORE.
    # MEASURED: sited before the rescale it read NON-IDEMPOTENT at 1.706e-02 and correctly failed
    # --preflight. The cause is NOT float error (a deadband did not fix it, and a small stand-in read
    # 5.96e-08 which sent me chasing rounding). It is ORDER: the cap normalises PFC->MD against the
    # PFC->PFC mean, and the rescale that follows MULTIPLIES PFC->PFC by rho_max/spec, shrinking the
    # DENOMINATOR after the cap has already used it. The ratio is therefore back above cap by the end
    # of the same call, and the next call re-fires forever. Sited after the rescale it sees the final
    # PFC->PFC and the second pass is a provable no-op.
    # [ZHANG #9 / PFC->MD NORM CONTROL 2026-09-04, default OFF -> byte-identical]
    # PFC->MD is the ONLY weight_hh block with NEITHER a connectivity mask NOR any norm control.
    # MEASURED per-synapse mean|w| ratio PFC->MD : PFC->PFC = 6.20x / 15.66x / 10.89x on three
    # checkpoints, and since ALL blocks share one uniform draw at init, that ratio is PRODUCED
    # DURING TRAINING rather than initialised. Zhang's 1:1:0.5 is a MASK MULTIPLIER, not an enforced
    # magnitude, and his realised trained ratio is UNMEASURED -- so this is a magnitude control we
    # choose, NOT a Zhang-fidelity fix, and it must not be described as one.
    # CAP-ONLY (never scales up), so applying it twice is a no-op: after one application the ratio
    # equals the cap, so the second pass computes scale = cap/cap = 1. Idempotent by construction,
    # which the --preflight [D]/[F] checks require.
    _pmn = getattr(model, 'pfc_md_norm', None)
    if _pmn is not None and n_md > 0:
        _cap = float(_pmn)
        _pm = W[n_rnn:, :n_rnn]              # rows MD, cols PFC = the corticothalamic block
        _pp = W[:n_rnn, :n_rnn]              # rows PFC, cols PFC = the reference block
        # DENOMINATOR MUST BE FIXED, NOT THE NONZERO COUNT. MEASURED 2026-09-04 with the [pfcmd]
        # probe: normalising by the NONZERO count is not idempotent because that count DRIFTS.
        # n_pp climbed 692277 -> 693202 -> 693708 -> 694518 -> 695423 across five optimizer steps as
        # weights crossed zero, and n_pm fell 262144 -> 165486 once a mask was applied, which alone
        # moved the measured ratio from 2.00 to 2.92 and made the cap re-fire on a block it had
        # already capped. A moving denominator means the SAME weights score a DIFFERENT ratio.
        # Normalising by numel gives a denominator that cannot drift, so the second pass is a
        # provable no-op. NOTE this changes what the cap number MEANS relative to the 6.20x/15.66x/
        # 10.89x finding, which was measured per-NONZERO: a numel-normalised cap of C corresponds to
        # a per-nonzero cap of roughly C * (density_pp / density_pm). Choose the value accordingly
        # and never quote one as if it were the other.
        _m_pm = float(_pm.abs().sum()) / _pm.numel()
        _m_pp = float(_pp.abs().sum()) / _pp.numel()
        if _m_pp > 0 and _m_pm > _cap * _m_pp * (1.0 + 1e-6):
            _pm.mul_(_cap * _m_pp / _m_pm)

    return spec, projection_triggered


def compute_spectral_radius_exact(model):
    """
    Compute exact spectral radius using full eigenvalue decomposition.
    Non-differentiable — for diagnostic logging only (not in loss).

    Uses torch.linalg.eigvals for accuracy (power iteration can underestimate
    by 10-20% when eigenvalues are complex or closely spaced).

    Args:
        model: NorseLIF_RNN model with weight_hh

    Returns:
        float: exact spectral radius (max |eigenvalue|)
    """
    with torch.no_grad():
        W = model.weight_hh.data
        n_rnn = model.n_rnn if hasattr(model, 'n_rnn') else W.shape[0]
        P = W[:n_rnn, :n_rnn]
        eigvals = torch.linalg.eigvals(P)
        return float(eigvals.abs().max().item())


def compute_ei_balance(model):
    """
    Compute E/I balance metrics.

    E/I balance quantifies the ratio of excitatory to inhibitory drive onto
    excitatory neurons. Healthy dynamics typically have E/I ≈ 0.5-1.5.
    When E/I >> 1, excitation dominates → risk of runaway activity.

    Args:
        model: NorseLIF_RNN model with weight_hh and cell-type structure

    Returns:
        dict with:
            - exc_input_to_E: Total excitatory drive to E neurons (scalar)
            - inh_input_to_E: Total inhibitory drive to E neurons (scalar)
            - ei_ratio: |exc| / |inh| (should be ~1 for balance)

    Example:
        >>> ei_metrics = compute_ei_balance(model)
        >>> print(f"E/I ratio: {ei_metrics['ei_ratio']:.3f}")
        >>> # Healthy: 0.5-1.5, Danger: >3.0 (explosion warning)

    Interpretation:
        - ei_ratio ≈ 0.5-1.5: Balanced (good)
        - ei_ratio > 2.0: Excitation dominates (warning)
        - ei_ratio > 4.0: Pre-explosion state (critical)
    """
    W = model.weight_hh.data
    n_e = model.n_e
    n_pfc = model.n_pfc

    # Weights TO excitatory neurons (rows 0:n_e)
    W_to_E = W[:n_e, :n_pfc]

    # Excitatory input (from E cells, columns 0:n_e)
    exc_input = W_to_E[:, :n_e].sum().item()

    # Inhibitory input (from I cells: PV, SOM, VIP, columns n_e:n_pfc)
    inh_input = W_to_E[:, n_e:n_pfc].sum().item()

    # E/I ratio (should be ~1 for balance)
    ei_ratio = abs(exc_input) / (abs(inh_input) + 1e-8)

    return {
        'exc_input_to_E': exc_input,
        'inh_input_to_E': inh_input,
        'ei_ratio': ei_ratio
    }

# ==============================================================================
# ADAPTIVE TASK WEIGHTING (Multi-Task Learning Balance)
# ==============================================================================

class AdaptiveLossWeighter:
    """
    Adaptive loss weighting for multi-task learning to prevent task imbalance.

    Problem: In dual-context training (HL + RDM), HL learns faster and dominates,
    causing RDM to plateau at ~67% while HL reaches 100%.

    Solution: Dynamically weight losses so both tasks contribute equally to gradients.

    Strategies:
        1. 'static': Fixed weights (e.g., RDM_weight=2.0, HL_weight=1.0)
        2. 'inverse_accuracy': Weight inversely proportional to current accuracy
        3. 'gradnorm': Normalize by gradient magnitudes (GradNorm algorithm)
        4. 'uncertainty': Weight by task uncertainty (Kendall et al. 2018)

    Usage:
        weighter = AdaptiveLossWeighter(strategy='inverse_accuracy')

        # During training:
        weights = weighter.get_weights({'HL_task': 0.95, 'RDM_task': 0.65})
        # weights = {'HL_task': 0.52, 'RDM_task': 1.48} (normalized to sum=2)

        loss = weights['HL_task'] * hl_loss + weights['RDM_task'] * rdm_loss
    """

    def __init__(self, strategy='inverse_accuracy', static_weights=None,
                 temperature=1.0, min_weight=0.2, max_weight=3.0):
        """
        Initialize adaptive loss weighter.

        Args:
            strategy: 'static', 'inverse_accuracy', 'gradnorm', 'uncertainty'
            static_weights: Dict of fixed weights (for 'static' strategy)
            temperature: Softmax temperature for weight computation
            min_weight: Minimum weight to prevent task starvation
            max_weight: Maximum weight to prevent domination
        """
        self.strategy = strategy
        self.static_weights = static_weights or {'HL_task': 1.0, 'RDM_task': 2.0}
        self.temperature = temperature
        self.min_weight = min_weight
        self.max_weight = max_weight

        # For GradNorm: track gradient norms
        self.grad_norms = {'HL_task': 1.0, 'RDM_task': 1.0}
        self.grad_norm_ema = 0.9  # Exponential moving average factor

        # For uncertainty weighting: learnable log-variance
        self.log_vars = {'HL_task': 0.0, 'RDM_task': 0.0}

        # History tracking
        self.weight_history = {'HL_task': [], 'RDM_task': []}

    def get_weights(self, accuracies, grad_norms=None):
        """
        Compute task weights based on current accuracies/gradients.

        Args:
            accuracies: Dict of current task accuracies {'HL_task': 0.95, 'RDM_task': 0.65}
            grad_norms: Optional dict of gradient norms (for 'gradnorm' strategy)

        Returns:
            Dict of task weights normalized to sum to len(tasks)
        """
        tasks = list(accuracies.keys())
        n_tasks = len(tasks)

        if self.strategy == 'static':
            weights = {t: self.static_weights.get(t, 1.0) for t in tasks}

        elif self.strategy == 'inverse_accuracy':
            # Weight inversely proportional to accuracy
            # Higher accuracy → lower weight (task already learned)
            # Lower accuracy → higher weight (needs more attention)
            weights = {}
            for t in tasks:
                acc = max(accuracies[t], 0.25)  # Clip at chance to avoid huge weights
                # Use (1 - acc) as difficulty score
                difficulty = 1.0 - acc
                weights[t] = max(difficulty, 0.01) ** self.temperature

        elif self.strategy == 'gradnorm':
            # Weight to balance gradient magnitudes
            if grad_norms is not None:
                for t in tasks:
                    self.grad_norms[t] = (self.grad_norm_ema * self.grad_norms[t] +
                                         (1 - self.grad_norm_ema) * grad_norms.get(t, 1.0))

            # Inverse gradient norm weighting
            avg_norm = sum(self.grad_norms.values()) / n_tasks
            weights = {t: avg_norm / (self.grad_norms[t] + 1e-8) for t in tasks}

        elif self.strategy == 'uncertainty':
            # Homoscedastic uncertainty weighting (Kendall et al. 2018)
            # loss_t / exp(log_var_t) + log_var_t
            # Here we just return weights; actual loss modification happens elsewhere
            weights = {t: 1.0 / (np.exp(self.log_vars[t]) + 1e-8) for t in tasks}

        else:
            raise ValueError(f"Unknown strategy: {self.strategy}")

        # Normalize weights to sum to n_tasks (preserve average weight of 1.0)
        total = sum(weights.values())
        weights = {t: (w / total) * n_tasks for t, w in weights.items()}

        # Clip to min/max
        weights = {t: np.clip(w, self.min_weight, self.max_weight) for t, w in weights.items()}

        # Re-normalize after clipping
        total = sum(weights.values())
        weights = {t: (w / total) * n_tasks for t, w in weights.items()}

        # Track history
        for t in tasks:
            self.weight_history[t].append(weights[t])

        return weights

    def update_uncertainty(self, task, loss_value):
        """Update learnable log-variance for uncertainty weighting."""
        if self.strategy == 'uncertainty':
            # Simple gradient-free update: increase variance if loss is high
            self.log_vars[task] = 0.9 * self.log_vars[task] + 0.1 * np.log(loss_value + 1e-8)


def compute_task_gradient_norms(model, losses, tasks):
    """
    Compute gradient norms for each task loss.

    Used by GradNorm strategy to balance task contributions.

    Args:
        model: PyTorch model
        losses: Dict of task losses {'HL_task': loss_hl, 'RDM_task': loss_rdm}
        tasks: List of task names

    Returns:
        Dict of gradient L2 norms per task
    """
    grad_norms = {}

    for task in tasks:
        if task not in losses:
            grad_norms[task] = 1.0
            continue

        # Compute gradient for this task only
        model.zero_grad()
        losses[task].backward(retain_graph=True)

        # Compute L2 norm of gradients
        total_norm = 0.0
        for p in model.parameters():
            if p.grad is not None:
                total_norm += p.grad.data.norm(2).item() ** 2
        total_norm = total_norm ** 0.5

        grad_norms[task] = total_norm

    return grad_norms


# ==============================================================================
# L×M ABLATION UTILITIES
# ==============================================================================

def phase_scramble_test(model, task_module, hp, contexts, device, n_batches=20, batch_size=64):
    """
    Phase-scramble ablation: destroy temporal structure, keep rates.

    At test time, randomly permute phase bin assignments each substep.
    If performance drops significantly, phase-timing is necessary (not decorative).
    If performance holds, M is just acting as extra gain.

    Args:
        model: Trained model with use_m_gating=True
        task_module: Task generator module
        hp: Hyperparameters dict
        contexts: List of context names ['HL_task', 'RDM_task']
        device: torch device string
        n_batches: Number of eval batches per context
        batch_size: Batch size

    Returns:
        dict with 'normal' and 'scrambled' accuracy per context
    """
    from norse_lif_rnn import NorseLIF_RNN

    if not getattr(model, 'use_m_gating', False):
        print("[phase_scramble_test] Model has no M-gating, skipping")
        return {}

    results = {'normal': {}, 'scrambled': {}}

    # --- Normal evaluation ---
    model.eval()
    for context in contexts:
        accs = []
        for _ in range(n_batches):
            trial = task_module.generate_trials(context, hp, 'random',
                                               batch_size=batch_size, noise_on=False)
            x = torch.from_numpy(trial.x).float().to(device)
            init_state = torch.zeros(batch_size, hp['n_rnn'] + hp['n_md']).to(device)
            with torch.no_grad():
                state_collector = model.forward_rnn(x, init_state)
                output = model.compute_output(state_collector)
                # Get labels from last response frame
                y = torch.from_numpy(trial.y).float().to(device)
                resp_off = trial.epochs['response'][1][0]
                labels = y[resp_off - 1].argmax(dim=-1)
                preds = output[resp_off - 1].argmax(dim=-1)
                accs.append((preds == labels).float().mean().item())
        results['normal'][context] = np.mean(accs)

    # --- Scrambled evaluation: Override _get_phase_bin to return random bins ---
    original_get_phase_bin = model._get_phase_bin

    def scrambled_phase_bin(v):
        B = v.shape[0]
        return torch.randint(0, model.m_phase_bins, (B,), device=v.device)

    model._get_phase_bin = scrambled_phase_bin

    for context in contexts:
        accs = []
        for _ in range(n_batches):
            trial = task_module.generate_trials(context, hp, 'random',
                                               batch_size=batch_size, noise_on=False)
            x = torch.from_numpy(trial.x).float().to(device)
            init_state = torch.zeros(batch_size, hp['n_rnn'] + hp['n_md']).to(device)
            with torch.no_grad():
                state_collector = model.forward_rnn(x, init_state)
                output = model.compute_output(state_collector)
                y = torch.from_numpy(trial.y).float().to(device)
                resp_off = trial.epochs['response'][1][0]
                labels = y[resp_off - 1].argmax(dim=-1)
                preds = output[resp_off - 1].argmax(dim=-1)
                accs.append((preds == labels).float().mean().item())
        results['scrambled'][context] = np.mean(accs)

    # Restore original method
    model._get_phase_bin = original_get_phase_bin

    # Print comparison
    print("\n" + "="*60)
    print("PHASE-SCRAMBLE ABLATION RESULTS")
    print("="*60)
    for context in contexts:
        normal = results['normal'][context] * 100
        scrambled = results['scrambled'][context] * 100
        drop = normal - scrambled
        print(f"  {context}: Normal={normal:.1f}%, Scrambled={scrambled:.1f}%, Drop={drop:.1f}%")
    print()

    return results


def l_gating_identity_test(model, task_module, hp, contexts, device, n_batches=20, batch_size=64):
    """
    Test whether L-gating has converged to identity (g ≈ 1 everywhere).

    If g(t) ≈ 1 for all t and all neurons, L-gating is not doing useful work
    and the task doesn't need dynamic routing.

    Args:
        model: Trained model with use_l_gating=True

    Returns:
        dict with g statistics and per-context g variance
    """
    if not getattr(model, 'use_l_gating', False):
        print("[l_gating_identity_test] Model has no L-gating, skipping")
        return {}
    if getattr(model, 'l_hadamard', False):
        print("[l_gating_identity_test] Hadamard mode — no diagonal gain to test, skipping")
        return {}

    model.eval()
    g_stats = {'per_context': {}, 'overall': {}}

    for context in contexts:
        all_g_values = []
        for _ in range(min(n_batches, 5)):
            trial = task_module.generate_trials(context, hp, 'random',
                                               batch_size=batch_size, noise_on=False)
            x = torch.from_numpy(trial.x).float().to(device)
            init_state = torch.zeros(batch_size, hp['n_rnn'] + hp['n_md']).to(device)
            with torch.no_grad():
                state_collector = model.forward_rnn(x, init_state)
                # Compute g from last-frame PSP trace
                psp = state_collector[-1]  # [B, n_total]
                r_MD = psp[:, model.n_pfc:]
                h = torch.tanh(r_MD @ model.W_MD_to_h)
                bias = getattr(model, 'l_gain_bias', 0.0)
                if getattr(model, 'l_asymmetric', False):
                    g = torch.nn.functional.softplus(h @ model.U_pre + bias)
                else:
                    g = torch.nn.functional.softplus(h @ model.U_expand + bias)
                all_g_values.append(g.cpu())

        all_g = torch.cat(all_g_values, dim=0)
        g_stats['per_context'][context] = {
            'mean': all_g.mean().item(),
            'std': all_g.std().item(),
            'min': all_g.min().item(),
            'max': all_g.max().item(),
            'near_identity': (all_g - 1.0).abs().mean().item(),
        }

    # Check if g is near identity
    for context, stats in g_stats['per_context'].items():
        is_identity = stats['near_identity'] < 0.1  # Within 10% of 1.0
        status = "IDENTITY (not routing)" if is_identity else "ACTIVE (routing)"
        print(f"  {context} g: mean={stats['mean']:.3f}, std={stats['std']:.3f}, "
              f"|g-1|={stats['near_identity']:.3f} -> {status}")

    return g_stats


# ==============================================================================
# CONJUNCTION / BINDING ERROR ANALYSIS
# ==============================================================================

def compute_conjunction_accuracy(predictions, labels, n_streams=2):
    """
    Compute conjunction accuracy breakdown and binding error analysis for BIND_task.

    Generalised for N streams.  Labels use binary positional encoding:
        label = sum_k( stream_k_stronger * 2^(N-1-k) )
    so stream k's marginal decision is  (label >> (N-1-k)) & 1.

    For N=2 the classic mapping is:
        bit 1 (k=0) = visual,  bit 0 (k=1) = auditory
        0: V+A+   1: V+A-   2: V-A+   3: V-A-

    Args:
        predictions: array-like [n_trials] predicted classes {0 .. 2^N - 1}
        labels:      array-like [n_trials] true classes
        n_streams:   number of BIND streams (default 2)

    Returns:
        dict with overall_acc, per-stream marginal accuracies, error breakdown,
        independence_ratio, and confusion matrix.
    """
    if hasattr(predictions, 'cpu'):
        predictions = predictions.cpu().numpy()
    if hasattr(labels, 'cpu'):
        labels = labels.cpu().numpy()

    predictions = np.asarray(predictions, dtype=int)
    labels = np.asarray(labels, dtype=int)

    N_trials = len(predictions)
    n_classes = 2 ** n_streams

    overall_acc = float(np.mean(predictions == labels))

    # --- Per-stream marginal analysis ---
    stream_correct = {}      # k -> bool array
    stream_marginal_acc = {} # k -> float
    for k in range(n_streams):
        shift = n_streams - 1 - k
        s_pred = (predictions >> shift) & 1
        s_true = (labels >> shift) & 1
        correct = (s_pred == s_true)
        stream_correct[k] = correct
        stream_marginal_acc[k] = float(np.mean(correct))

    # Independence ratio: joint_acc vs product of marginals
    marginal_product = 1.0
    for k in range(n_streams):
        marginal_product *= stream_marginal_acc[k]
    independence_ratio = overall_acc / marginal_product if marginal_product > 0 else 0.0

    # --- Error taxonomy (generalised) ---
    all_correct = np.ones(N_trials, dtype=bool)
    for k in range(n_streams):
        all_correct &= stream_correct[k]

    n_streams_wrong = np.zeros(N_trials, dtype=int)
    for k in range(n_streams):
        n_streams_wrong += (~stream_correct[k]).astype(int)

    # Confusion matrix [true_label, pred_label]
    confusion = np.zeros((n_classes, n_classes), dtype=int)
    for t, p in zip(labels, predictions):
        if 0 <= t < n_classes and 0 <= p < n_classes:
            confusion[t, p] += 1

    # Build result dict
    result = {
        'overall_acc': overall_acc,
        'independence_ratio': float(independence_ratio),
        'n_total': int(N_trials),
        'n_streams': n_streams,
        'confusion_matrix': confusion,
    }

    # Per-stream marginal accuracies with generic keys
    for k in range(n_streams):
        result[f'stream{k}_marginal_acc'] = stream_marginal_acc[k]

    # Error counts by number of streams wrong
    for w in range(n_streams + 1):
        result[f'frac_{w}_streams_wrong'] = float(np.mean(n_streams_wrong == w))

    # --- Backward-compatible keys for N=2 ---
    if n_streams == 2:
        vis_correct = stream_correct[0]
        aud_correct = stream_correct[1]
        result['vis_marginal_acc'] = stream_marginal_acc[0]
        result['aud_marginal_acc'] = stream_marginal_acc[1]
        result['vis_error_rate'] = float(np.mean(~vis_correct & aud_correct))
        result['aud_error_rate'] = float(np.mean(vis_correct & ~aud_correct))
        result['both_wrong_rate'] = float(np.mean(~vis_correct & ~aud_correct))

        # Binding (swap) errors for discordant trials
        vis_true = (labels >> 1) & 1
        aud_true = labels & 1
        vis_pred = (predictions >> 1) & 1
        aud_pred = predictions & 1
        both_wrong = ~vis_correct & ~aud_correct
        discordant = (vis_true != aud_true)
        swap = both_wrong & (vis_pred == aud_true) & (aud_pred == vis_true)
        n_discordant = int(discordant.sum())
        if n_discordant > 0:
            binding_error_rate = float(swap[discordant].sum()) / n_discordant
        else:
            binding_error_rate = 0.0
        result['binding_error_rate'] = binding_error_rate
        result['n_discordant'] = n_discordant
        result['n_swaps'] = int(swap.sum())

    # --- Generalised swap error detection for N>=3 ---
    if n_streams >= 3:
        # A swap error: >=2 streams wrong, AND the wrong predictions match
        # another trial type's correct answer (features correctly perceived,
        # bound to wrong output channels).
        # For each trial with >=2 streams wrong, check if the per-stream
        # predictions are a permutation of the per-stream true labels.
        from itertools import permutations

        pred_bits = np.zeros((N_trials, n_streams), dtype=int)
        true_bits = np.zeros((N_trials, n_streams), dtype=int)
        for k in range(n_streams):
            shift = n_streams - 1 - k
            pred_bits[:, k] = (predictions >> shift) & 1
            true_bits[:, k] = (labels >> shift) & 1

        multi_wrong = (n_streams_wrong >= 2)
        n_multi_wrong = int(multi_wrong.sum())
        n_swap_errors = 0

        if n_multi_wrong > 0:
            mw_idx = np.where(multi_wrong)[0]
            for i in mw_idx:
                pb = tuple(pred_bits[i])
                tb = tuple(true_bits[i])
                if pb == tb:
                    continue  # not actually wrong (shouldn't happen)
                # Check if predicted bits are any non-identity permutation
                # of true bits (i.e., correct features, wrong assignment)
                for perm in permutations(range(n_streams)):
                    if perm == tuple(range(n_streams)):
                        continue  # skip identity
                    permuted = tuple(tb[p] for p in perm)
                    if pb == permuted:
                        n_swap_errors += 1
                        break

        result['binding_error_rate'] = (float(n_swap_errors) / n_multi_wrong
                                        if n_multi_wrong > 0 else 0.0)
        result['n_swap_errors'] = n_swap_errors
        result['n_multi_wrong'] = n_multi_wrong

    return result


def phase_scramble_bind_test(model, readout_head, task_module, hp, device,
                             n_batches=50, batch_size=64, coherence=None):
    """
    Phase-scramble ablation for BIND task with conjunction decomposition.

    Evaluates trained model on BIND_task in two conditions:
    1. Normal: intact phase bins from Kuramoto oscillator
    2. Scrambled: random phase bin each substep (destroys temporal structure)

    Reports conjunction decomposition for both conditions, highlighting
    binding-specific degradation (the key M-gating signature).

    Args:
        model: Trained model (may or may not have M-gating)
        readout_head: Trained LILinearCell readout
        task_module: Task generator module
        hp: Hyperparameters dict
        device: torch device string
        n_batches: Number of eval batches
        batch_size: Batch size
        coherence: Optional coherence override for difficulty-specific causal tests

    Returns:
        dict with 'normal' and 'scrambled' conjunction analyses, plus deltas
    """
    from norse.torch import LILinearCell
    import torch.nn.functional as F

    has_m = getattr(model, 'use_m_gating', False)

    # Temporarily override coherence if specified
    original_coh = hp.get('bind_coherence', 0.2)
    if coherence is not None:
        hp['bind_coherence'] = coherence

    def _compute_pr(states_list, n_pfc, bind_window):
        """Compute participation ratio on PFC PSP traces during binding window.

        Args:
            states_list: list of state_collector outputs (one per batch)
            n_pfc: number of PFC neurons
            bind_window: (start_frame, end_frame) for the binding epoch

        Returns:
            float: participation ratio, or 0.0 if computation fails
        """
        try:
            from sklearn.decomposition import PCA
            # Collect PFC states during binding window across all batches
            all_acts = []
            start, end = bind_window
            for sc in states_list:
                # sc is list of [B, n_total] states, length T+1 (includes init)
                for t in range(start + 1, min(end + 1, len(sc))):
                    all_acts.append(sc[t][:, :n_pfc].cpu().numpy())
            if not all_acts:
                return 0.0
            acts = np.concatenate(all_acts, axis=0)  # [N_samples, n_pfc]
            if acts.shape[0] < 10:
                return 0.0
            pca = PCA()
            pca.fit(acts)
            ev = pca.explained_variance_
            pr = float((ev.sum() ** 2) / (ev ** 2).sum())
            return pr
        except Exception:
            return 0.0

    def _eval_bind(scramble=False, collect_states=False):
        """Run BIND evaluation, optionally with phase scramble.

        Args:
            scramble: if True, randomize phase bins (destroy temporal structure)
            collect_states: if True, also return state_collectors for PR computation

        Returns:
            conjunction_results dict, and optionally (conjunction, states_list, total_var)
        """
        original_fn = None
        if scramble and has_m:
            original_fn = model._get_phase_bin
            def scrambled_phase_bin(v):
                B = v.shape[0]
                return torch.randint(0, model.m_phase_bins, (B,), device=v.device)
            model._get_phase_bin = scrambled_phase_bin

        model.eval()
        readout_head.eval()
        all_preds = []
        all_labels = []
        states_list = [] if collect_states else None
        variance_accum = 0.0
        variance_count = 0

        for _ in range(n_batches):
            trial = task_module.generate_trials('BIND_task', hp, 'random',
                                                batch_size=batch_size, noise_on=False)
            x = torch.from_numpy(trial.x).float().to(device)
            y = torch.from_numpy(trial.y).float().to(device)
            init_state = torch.zeros(batch_size, hp['n_rnn'] + hp['n_md']).to(device)

            with torch.no_grad():
                state_collector = model.forward_rnn(x, init_state)
                # LI readout integration over last K frames
                n_frames = x.shape[0]
                K = 5
                li_state = None
                for t in range(n_frames - K, n_frames):
                    psp_t = state_collector[t][:, :hp['n_rnn']]
                    out_t, li_state = readout_head(psp_t, li_state)
                logits = out_t  # last frame
                preds = logits.argmax(dim=-1)
                labels = y[n_frames - 1].argmax(dim=-1)
                all_preds.append(preds.cpu())
                all_labels.append(labels.cpu())

                if collect_states:
                    # Detach states to save memory
                    states_list.append([s.detach() for s in state_collector])
                    # Accumulate variance for variance-matching check
                    bind_states = torch.stack(state_collector[1:])[:, :, :hp['n_rnn']]
                    variance_accum += bind_states.var().item()
                    variance_count += 1

        if scramble and has_m and original_fn is not None:
            model._get_phase_bin = original_fn

        preds_cat = torch.cat(all_preds).numpy()
        labels_cat = torch.cat(all_labels).numpy()
        _ns = hp.get('bind_n_streams', 2)
        conj = compute_conjunction_accuracy(preds_cat, labels_cat, n_streams=_ns)

        if collect_states:
            total_var = variance_accum / max(variance_count, 1)
            return conj, states_list, total_var
        return conj

    # Run both conditions with state collection for PR
    normal, normal_states, normal_var = _eval_bind(scramble=False, collect_states=True)
    if has_m:
        scrambled, scrambled_states, scrambled_var = _eval_bind(scramble=True, collect_states=True)
    else:
        scrambled = normal.copy()
        scrambled_states = normal_states
        scrambled_var = normal_var

    # Compute PR during binding epoch (stimulus + response frames)
    n_pfc = hp['n_rnn']
    # Binding window: stimulus period (frames 82-102 typically)
    bind_start = 82
    bind_end = 102
    pr_normal = _compute_pr(normal_states, n_pfc, (bind_start, bind_end))
    pr_scrambled = _compute_pr(scrambled_states, n_pfc, (bind_start, bind_end))

    # Variance-matching check
    var_ratio = scrambled_var / (normal_var + 1e-10) if normal_var > 0 else 1.0
    var_matched = 0.8 < var_ratio < 1.2  # Within 20% is acceptable

    # Compute deltas
    deltas = {}
    for key in ['overall_acc', 'vis_marginal_acc', 'aud_marginal_acc',
                'binding_error_rate', 'independence_ratio']:
        deltas[key] = scrambled[key] - normal[key]

    results = {
        'normal': {k: v.tolist() if hasattr(v, 'tolist') else v for k, v in normal.items()},
        'scrambled': {k: v.tolist() if hasattr(v, 'tolist') else v for k, v in scrambled.items()},
        'deltas': deltas,
        'has_m_gating': has_m,
        'pr_normal': float(pr_normal),
        'pr_scrambled': float(pr_scrambled),
        'pr_delta': float(pr_scrambled - pr_normal),
        'variance_normal': float(normal_var),
        'variance_scrambled': float(scrambled_var),
        'variance_ratio': float(var_ratio),
        'variance_matched': bool(var_matched),
    }

    # Print report
    print("\n" + "="*70)
    print("PHASE-SCRAMBLE BIND TEST (with Geometry)")
    print("="*70)
    if not has_m:
        print("  (No M-gating — scramble is no-op, showing normal results only)")
    print(f"  {'Metric':<25} {'Normal':>10} {'Scrambled':>10} {'Delta':>10}")
    print(f"  {'-'*25} {'-'*10} {'-'*10} {'-'*10}")
    for key, label in [('overall_acc', 'Overall acc'),
                       ('vis_marginal_acc', 'Visual marginal'),
                       ('aud_marginal_acc', 'Auditory marginal'),
                       ('binding_error_rate', 'Binding error rate'),
                       ('independence_ratio', 'Independence ratio')]:
        n_val = normal[key]
        s_val = scrambled[key]
        d_val = deltas[key]
        if 'acc' in key or 'rate' in key:
            print(f"  {label:<25} {n_val*100:>9.1f}% {s_val*100:>9.1f}% {d_val*100:>+9.1f}%")
        else:
            print(f"  {label:<25} {n_val:>10.3f} {s_val:>10.3f} {d_val:>+10.3f}")

    print(f"\n  --- Dimensional Geometry ---")
    print(f"  {'PR (binding epoch)':<25} {pr_normal:>10.1f} {pr_scrambled:>10.1f} {pr_scrambled - pr_normal:>+10.1f}")
    print(f"  {'Total variance':<25} {normal_var:>10.4f} {scrambled_var:>10.4f} {var_ratio:>10.2f}x")
    print(f"  Variance matched: {'YES' if var_matched else 'NO (>20% difference)'}")
    if pr_normal > 0 and pr_scrambled < pr_normal:
        print(f"  GEOMETRY RESULT: Scrambling REDUCED dimensionality "
              f"({pr_normal:.1f} -> {pr_scrambled:.1f})")
    elif pr_normal > 0:
        print(f"  GEOMETRY RESULT: Scrambling did not reduce dimensionality")
    print()

    # Restore original coherence
    hp['bind_coherence'] = original_coh

    return results


# ==============================================================================
# MARGINAL ACCURACY & PSYCHOMETRIC HELPERS
# ==============================================================================

def compute_marginal_accuracy(predictions, labels, modality):
    """
    Compute marginal accuracy for a single modality from 4AFC BIND predictions.

    Args:
        predictions: array-like of shape [N] with predicted classes {0,1,2,3}
        labels: array-like of shape [N] with true classes {0,1,2,3}
        modality: 'visual' or 'auditory'

    Returns:
        float: marginal accuracy for the specified modality
    """
    if hasattr(predictions, 'cpu'):
        predictions = predictions.cpu().numpy()
    if hasattr(labels, 'cpu'):
        labels = labels.cpu().numpy()
    predictions = np.asarray(predictions, dtype=int)
    labels = np.asarray(labels, dtype=int)

    if modality == 'visual':
        return float(np.mean((predictions // 2) == (labels // 2)))
    elif modality == 'auditory':
        return float(np.mean((predictions % 2) == (labels % 2)))
    else:
        raise ValueError(f"Unknown modality: {modality}")


def compute_psychometric_curve(results_by_coherence, metric='binding_error_rate'):
    """
    Extract psychometric curve from per-coherence conjunction results.

    Args:
        results_by_coherence: dict mapping coherence_level -> conjunction_analysis dict
        metric: key to extract (default: 'binding_error_rate')

    Returns:
        dict with 'coherences' (sorted list) and 'values' (corresponding metric values)
    """
    coherences = sorted(results_by_coherence.keys())
    values = [results_by_coherence[c].get(metric, 0.0) for c in coherences]
    return {'coherences': coherences, 'values': values}


# ==============================================================================
# EXPORTS
# ==============================================================================

__all__ = [
    # Logging
    'get_log_path',
    'LOGS_BASE',
    'LOG_ROUTES',

    # Diagnostics
    'ModelDiagnostics',

    # Config
    'LEARNING_RATE_STAGE1',
    'LEARNING_RATE_STAGE2',
    'BATCH_SIZE',
    'EPOCHS',
    'GRAD_CLIP',
    'N_PFC',
    'N_MD',
    'N_INPUT',
    'N_OUTPUT',
    'DALE',
    'EI_RATIO',
    'V_TH',
    'ALPHA_SG',

    # Helpers
    'load_hp_from_checkpoint',
    'get_default_hp',
    'set_seed',
    'get_device',
    'count_parameters',
    'format_time',
    'save_checkpoint',
    'load_checkpoint',
    'extract_labels_FIXED',
    'get_context_labels',
    'print_training_header',
    'print_diagnostic_header',
    'load_task_module',

    # Spectral Control
    'compute_spectral_norm_power_iteration',
    'compute_spectral_radius_exact',
    'compute_spectral_penalty_differentiable',
    'project_spectral_radius_hard_cap',
    'compute_ei_balance',

    # Adaptive Task Weighting
    'AdaptiveLossWeighter',
    'compute_task_gradient_norms',

    # L×M Ablation Utilities
    'phase_scramble_test',
    'l_gating_identity_test',

    # Conjunction / Binding Error Analysis
    'compute_conjunction_accuracy',
    'phase_scramble_bind_test',

    # Marginal Accuracy & Psychometric Helpers
    'compute_marginal_accuracy',
    'compute_psychometric_curve',

    # Geometry Measurement (Phase A2)
    'compute_participation_ratio',
    'compute_context_subspace_angles',
    'compute_phase_conditioned_coupling',

    # Phase-specific decodability (COB diagnostic)
    'compute_phase_decodability',

    # Post-training inspection (COB analysis)
    'analyze_input_weight_templates',
    'compute_stream_subspace_angles',
    'compute_stream_selectivity',

    # Zhang-compatible error decomposition (Pillar 2)
    'compute_error_types_zhang_dual',

    # Phase-bin decoding per stream (Pillar 4)
    'compute_phase_bin_decoding_per_stream',
]


# ============================================================================
# Geometry Measurement Functions (Phase A2)
# ============================================================================

def compute_participation_ratio(state_collector, n_pfc, time_window=None):
    """Compute participation ratio from PFC states during a time window.

    PR = (sum lambda_i)^2 / sum(lambda_i^2)
    High PR = distributed coding, Low PR = concentrated in few dimensions.
    Treat as a within-experiment comparative metric (gating vs baseline),
    not as an absolute threshold.

    Args:
        state_collector: list of [B, n_total] states from forward_rnn (length T+1)
        n_pfc: number of PFC neurons
        time_window: (start_frame, end_frame) tuple, or None for full trial

    Returns:
        float: participation ratio, or 0.0 if computation fails
    """
    try:
        from sklearn.decomposition import PCA
        import numpy as np

        all_acts = []
        if time_window is not None:
            start, end = time_window
        else:
            start, end = 1, len(state_collector)

        for t in range(max(1, start), min(end, len(state_collector))):
            state_t = state_collector[t]
            if hasattr(state_t, 'cpu'):
                all_acts.append(state_t[:, :n_pfc].detach().cpu().numpy())
            else:
                all_acts.append(state_t[:, :n_pfc])

        if not all_acts:
            return 0.0
        acts = np.concatenate(all_acts, axis=0)  # [N_samples, n_pfc]
        if acts.shape[0] < 10:
            return 0.0

        pca = PCA()
        pca.fit(acts)
        ev = pca.explained_variance_
        ev = ev[ev > 0]  # Remove zero components
        if len(ev) == 0:
            return 0.0
        pr = float((ev.sum() ** 2) / (ev ** 2).sum())
        return pr
    except Exception:
        return 0.0


def compute_context_subspace_angles(states_ctx1, states_ctx2, n_pfc,
                                     n_components=10, time_window=None):
    """Compute principal angles between PFC subspaces for two contexts.

    Uses scipy.linalg.subspace_angles on PCA subspaces.

    Args:
        states_ctx1: list of [B, n_total] from forward_rnn for context 1
        states_ctx2: list of [B, n_total] from forward_rnn for context 2
        n_pfc: number of PFC neurons
        n_components: number of PCA components to use for subspace
        time_window: (start_frame, end_frame), or None for full trial

    Returns:
        dict with 'angles_deg' (array), 'mean_angle' (float), 'n_components' (int)
        Returns None if computation fails
    """
    try:
        from sklearn.decomposition import PCA
        from scipy.linalg import subspace_angles
        import numpy as np

        def _extract_acts(sc, n_pfc, tw):
            acts = []
            start = tw[0] if tw else 1
            end = tw[1] if tw else len(sc)
            for t in range(max(1, start), min(end, len(sc))):
                s = sc[t]
                if hasattr(s, 'cpu'):
                    acts.append(s[:, :n_pfc].detach().cpu().numpy())
                else:
                    acts.append(s[:, :n_pfc])
            return np.concatenate(acts, axis=0) if acts else np.array([])

        acts1 = _extract_acts(states_ctx1, n_pfc, time_window)
        acts2 = _extract_acts(states_ctx2, n_pfc, time_window)

        if acts1.shape[0] < n_components or acts2.shape[0] < n_components:
            return None

        # Fit PCA on each context
        n_comp = min(n_components, n_pfc, acts1.shape[0], acts2.shape[0])
        pca1 = PCA(n_components=n_comp).fit(acts1)
        pca2 = PCA(n_components=n_comp).fit(acts2)

        # Compute principal angles between the two subspaces
        angles_rad = subspace_angles(pca1.components_.T, pca2.components_.T)
        angles_deg = np.degrees(angles_rad)

        return {
            'angles_deg': angles_deg,
            'mean_angle': float(angles_deg.mean()),
            'min_angle': float(angles_deg.min()),
            'max_angle': float(angles_deg.max()),
            'n_components': n_comp,
        }
    except Exception:
        return None


def compute_phase_conditioned_coupling(model, state_collector, n_pfc):
    """Compute effective connectivity at each M-gating phase bin.

    Measures how W_eff differs across phase bins by computing the
    effective gain pattern at each bin and the cross-bin Frobenius distance.

    Args:
        model: NorseLIF_RNN model
        state_collector: list of [B, n_total] from forward_rnn
        n_pfc: number of PFC neurons

    Returns:
        dict with 'per_bin_gain_norms', 'cross_bin_distances', 'mean_distance'
        Returns None if M-gating is not active
    """
    import torch
    import numpy as np

    if not getattr(model, 'use_m_gating', False):
        return None

    try:
        with torch.no_grad():
            n_bins = model.m_phase_bins

            # Get the gain pattern at each phase bin
            if hasattr(model, 'M_gain_bank'):
                # Learned mode
                gains = 1.0 + model.m_gain_alpha * torch.tanh(model.M_gain_bank)
            elif hasattr(model, 'M_trace'):
                # Hebbian mode
                trace_centered = model.M_trace - model.M_trace.mean(dim=0, keepdim=True)
                gains = 1.0 + model.m_gain_alpha * torch.tanh(trace_centered)
            else:
                return None

            gains_np = gains.cpu().numpy()  # [n_bins, n_total]

            # Per-bin gain statistics (PFC only)
            per_bin_norms = []
            per_bin_std = []
            for b in range(n_bins):
                g_pfc = gains_np[b, :n_pfc]
                per_bin_norms.append(float(np.linalg.norm(g_pfc - 1.0)))
                per_bin_std.append(float(g_pfc.std()))

            # Cross-bin Frobenius distances (measure differentiation)
            cross_distances = []
            for i in range(n_bins):
                for j in range(i + 1, n_bins):
                    dist = float(np.linalg.norm(
                        gains_np[i, :n_pfc] - gains_np[j, :n_pfc]))
                    cross_distances.append(dist)

            return {
                'per_bin_gain_norms': per_bin_norms,
                'per_bin_gain_std': per_bin_std,
                'cross_bin_distances': cross_distances,
                'mean_distance': float(np.mean(cross_distances)) if cross_distances else 0.0,
                'n_bins': n_bins,
            }
    except Exception:
        return None


def compute_h_decodability(model, state_collector, spike_counts, time_window=None,
                           spike_window=5):
    """Test whether h(t) can be recovered from MD spike statistics.

    For the DBS/digital twin claim, h(t) must be decodable from MD
    observables (spike rates) rather than requiring access to continuous
    PSP traces. This trains a ridge regression from windowed MD spike
    counts to h(t) and reports R² per dimension.

    Args:
        model: NorseLIF_RNN with W_MD_to_h attribute
        state_collector: list of [B, n_total] PSP states (length T+1)
        spike_counts: tensor [T, B, n_total] from model.spike_counts
        time_window: (start_frame, end_frame) or None for full trial
        spike_window: number of frames to average spikes over (default 5 = 100ms)

    Returns:
        dict with 'r2_per_dim' (list), 'r2_mean' (float), 'K' (int),
        'n_samples' (int), or None if computation fails
    """
    try:
        import numpy as np
        from sklearn.linear_model import Ridge
        from sklearn.model_selection import cross_val_score

        if not hasattr(model, 'W_MD_to_h'):
            return None

        n_rnn = model.n_pfc if hasattr(model, 'n_pfc') else model.hp['n_rnn']
        n_md = model.n_md if hasattr(model, 'n_md') else model.hp['n_md']
        W = model.W_MD_to_h.detach().cpu().numpy()  # [n_md, K]
        K = W.shape[1]

        start = time_window[0] if time_window else 1
        end = time_window[1] if time_window else len(state_collector)
        start = max(1, start)
        end = min(end, len(state_collector))

        if end - start < 10:
            return None

        # Compute h(t) from PSP traces (ground truth)
        h_list = []
        for t in range(start, end):
            psp = state_collector[t]
            if hasattr(psp, 'cpu'):
                r_md = psp[:, n_rnn:n_rnn + n_md].detach().cpu().numpy()  # [B, n_md]
            else:
                r_md = psp[:, n_rnn:n_rnn + n_md]
            h_t = np.tanh(r_md @ W)  # [B, K]
            h_list.append(h_t)
        h_all = np.concatenate(h_list, axis=0)  # [T*B, K]

        # Compute windowed MD spike rates as decoder features
        if hasattr(spike_counts, 'cpu'):
            sc_np = spike_counts.detach().cpu().numpy()  # [T_frames, B, n_total]
        else:
            sc_np = np.array(spike_counts)
        md_spikes = sc_np[:, :, n_rnn:n_rnn + n_md]  # [T_frames, B, n_md]

        feature_list = []
        for t in range(start, end):
            t0 = max(0, t - spike_window)
            t1 = min(md_spikes.shape[0], t)
            if t1 <= t0:
                window_rate = np.zeros((md_spikes.shape[1], n_md))
            else:
                window_rate = md_spikes[t0:t1].mean(axis=0)  # [B, n_md]
            feature_list.append(window_rate)
        features = np.concatenate(feature_list, axis=0)  # [T*B, n_md]

        if features.shape[0] != h_all.shape[0]:
            return None
        if features.shape[0] < 20:
            return None

        # Ridge regression with cross-validation
        reg = Ridge(alpha=1.0)
        r2_per_dim = []
        n_cv = min(5, features.shape[0] // 10)
        if n_cv < 2:
            n_cv = 2
        for k in range(K):
            scores = cross_val_score(reg, features, h_all[:, k],
                                     cv=n_cv, scoring='r2')
            r2_per_dim.append(float(np.mean(scores)))

        return {
            'r2_per_dim': r2_per_dim,
            'r2_mean': float(np.mean(r2_per_dim)),
            'K': K,
            'n_samples': features.shape[0],
            'n_md_features': n_md,
        }
    except Exception:
        return None


# ============================================================================
# Phase-Specific Decodability (COB Task Diagnostic)
# ============================================================================

def compute_phase_decodability(model, readout_head, task_module, hp, device,
                               n_trials=500, batch_size=64, n_phase_bins=4):
    """
    Smoking-gun diagnostic for M-gating on the COB quadrature task.

    Groups stimulus-epoch PFC states by carrier phase bin, then trains a
    logistic classifier per bin per stream.  If M-gating works, bins aligned
    with sin peaks should decode stream A better, and cos-peak bins should
    decode stream B better.

    Also reports model phase-bin selectivity if M-gating is active: for each
    model bin, which carrier phase dominates.

    Args:
        model: NorseLIF_RNN (eval mode)
        readout_head: nn.Linear readout (n_rnn -> n_output)
        task_module: task module with generate_trials()
        hp: hyperparameter dict (must have cob_encoding='quadrature', cob_freq)
        device: torch device
        n_trials: total trials to generate (across batches)
        batch_size: per-batch trial count
        n_phase_bins: number of carrier-phase bins (default 4: 0, pi/2, pi, 3pi/2)

    Returns:
        dict with per-bin per-stream accuracy, selectivity index, or None on failure
    """
    try:
        from sklearn.linear_model import LogisticRegression
    except ImportError:
        print("[WARN] sklearn not available — skipping phase decodability")
        return None

    if hp.get('cob_encoding') != 'quadrature':
        return None  # Only meaningful for quadrature encoding

    cob_freq = hp.get('cob_freq', 40.0)
    dt_sec = hp.get('dt', 20) / 1000.0  # frame duration in seconds
    n_pfc = hp.get('n_rnn', 256)

    # Trial timing (from task.py COB implementation)
    dt_ms = hp.get('dt', 20)
    cue_on = hp.get('cue_duration', 800) // dt_ms  # frames
    delay_dur = hp.get('cue_delay', 800) // dt_ms
    stim_dur = hp.get('stim', 200) // dt_ms
    stim_start = 2 + cue_on + delay_dur  # fixation(2 frames) + cue + delay
    stim_end = stim_start + stim_dur

    # Compute carrier phase for each stimulus frame
    frame_phases = []  # carrier phase at each stimulus frame
    for f_idx in range(stim_dur):
        t_sec = f_idx * dt_sec
        phase = (2 * np.pi * cob_freq * t_sec) % (2 * np.pi)
        frame_phases.append(phase)
    frame_phases = np.array(frame_phases)

    # Assign each frame to a carrier-phase bin
    bin_edges = np.linspace(0, 2 * np.pi, n_phase_bins + 1)
    frame_bin_ids = np.digitize(frame_phases, bin_edges) - 1
    frame_bin_ids = np.clip(frame_bin_ids, 0, n_phase_bins - 1)

    # Collect PFC states and labels across batches
    # For each carrier-phase bin: list of (pfc_state, stream_A_label, stream_B_label)
    bin_states = {b: [] for b in range(n_phase_bins)}
    bin_labels_A = {b: [] for b in range(n_phase_bins)}
    bin_labels_B = {b: [] for b in range(n_phase_bins)}

    model.eval()
    n_collected = 0
    max_batches = (n_trials + batch_size - 1) // batch_size

    with torch.no_grad():
        for _ in range(max_batches):
            B = min(batch_size, n_trials - n_collected)
            if B <= 0:
                break

            trial = task_module.generate_trials('COB_task', hp, 'random',
                                                batch_size=B, noise_on=True)
            x = torch.tensor(trial.x, dtype=torch.float32, device=device)

            # Per-stream binary labels from stream_stronger (0=weaker, 1=stronger)
            label_A = trial.stream_stronger[0].astype(int)  # stream 0
            label_B = trial.stream_stronger[1].astype(int)  # stream 1

            # Forward pass
            init_state = torch.zeros(B, model.n_total, device=device)
            state_collector = model.forward_rnn(x, init_state)

            # Extract PFC states during stimulus epoch, grouped by carrier-phase bin
            for f_idx in range(stim_dur):
                t_global = stim_start + f_idx
                if t_global + 1 >= len(state_collector):
                    continue
                # state_collector[0] is init; state_collector[t+1] is after frame t
                pfc = state_collector[t_global + 1][:, :n_pfc].cpu().numpy()  # [B, n_pfc]
                b_id = frame_bin_ids[f_idx]
                bin_states[b_id].append(pfc)
                bin_labels_A[b_id].append(label_A)
                bin_labels_B[b_id].append(label_B)

            n_collected += B

    # Train logistic classifier per bin per stream
    results = {
        'n_phase_bins': n_phase_bins,
        'cob_freq': cob_freq,
        'carrier_phases_deg': [float(np.degrees(frame_phases[frame_bin_ids == b].mean()))
                               for b in range(n_phase_bins)],
        'per_bin': [],
    }

    for b in range(n_phase_bins):
        if len(bin_states[b]) == 0:
            results['per_bin'].append({'bin': b, 'n_samples': 0,
                                       'acc_A': 0.5, 'acc_B': 0.5})
            continue

        X = np.concatenate(bin_states[b], axis=0)     # [N_samples, n_pfc]
        yA = np.concatenate(bin_labels_A[b], axis=0)   # [N_samples]
        yB = np.concatenate(bin_labels_B[b], axis=0)   # [N_samples]

        # Skip if only one class present
        acc_A = 0.5
        acc_B = 0.5
        if len(np.unique(yA)) > 1:
            clf_A = LogisticRegression(max_iter=500, C=1.0, solver='lbfgs')
            clf_A.fit(X, yA)
            acc_A = float(clf_A.score(X, yA))
        if len(np.unique(yB)) > 1:
            clf_B = LogisticRegression(max_iter=500, C=1.0, solver='lbfgs')
            clf_B.fit(X, yB)
            acc_B = float(clf_B.score(X, yB))

        results['per_bin'].append({
            'bin': b,
            'carrier_phase_deg': float(np.degrees(frame_phases[frame_bin_ids == b].mean())),
            'n_samples': X.shape[0],
            'acc_A': acc_A,
            'acc_B': acc_B,
        })

    # Compute selectivity index: how much does decodability differ across bins?
    acc_A_all = [r['acc_A'] for r in results['per_bin']]
    acc_B_all = [r['acc_B'] for r in results['per_bin']]
    results['selectivity_A'] = float(max(acc_A_all) - min(acc_A_all))
    results['selectivity_B'] = float(max(acc_B_all) - min(acc_B_all))
    results['mean_selectivity'] = float((results['selectivity_A'] + results['selectivity_B']) / 2)

    # Cross-stream dissociation: are the best bins for A different from best bins for B?
    best_bin_A = int(np.argmax(acc_A_all))
    best_bin_B = int(np.argmax(acc_B_all))
    results['best_bin_A'] = best_bin_A
    results['best_bin_B'] = best_bin_B
    results['bins_dissociated'] = best_bin_A != best_bin_B

    return results


# ============================================================================
# Post-Training Inspection (COB Analysis — "what did the network learn?")
# ============================================================================

def analyze_input_weight_templates(model, hp, cob_freq=None):
    """
    Check whether the network learned sin/cos-like input filters on stimulus
    channels.  Computes correlation and spectral peak of each PFC neuron's
    input weights on the shared stimulus channels.

    Args:
        model: NorseLIF_RNN (eval mode)
        hp: hyperparameter dict
        cob_freq: carrier frequency in Hz (defaults to hp['cob_freq'])

    Returns:
        dict with per-neuron template scores, or None on failure
    """
    try:
        cob_freq = cob_freq or hp.get('cob_freq', 40.0)
        dt_sec = hp.get('dt', 20) / 1000.0
        n_pfc = hp.get('n_rnn', 256)
        stim_dur = hp.get('stim', 200) // hp.get('dt', 20)

        # weight_ih: [n_total, n_input]
        W = model.weight_ih.detach().cpu().numpy()
        n_input = W.shape[1]

        # Stimulus channels: -4 and -3
        ch_stim = [n_input - 4, n_input - 3]
        W_stim = W[:n_pfc, ch_stim]  # [n_pfc, 2]

        # Reference sin/cos templates at carrier frequency
        # These are what a "perfect Fourier demodulator" would learn
        t_vec = np.arange(stim_dur) * dt_sec
        sin_ref = np.sin(2 * np.pi * cob_freq * t_vec)
        cos_ref = np.cos(2 * np.pi * cob_freq * t_vec)

        # For each PFC neuron, measure how oscillatory its 2 stimulus weights are.
        # With only 2 channels we can't do FFT; instead we check the RATIO of
        # weights on ch_stim[0] vs ch_stim[1].
        #
        # A sin-demodulator neuron would have large |w_ch0| and small |w_ch1|
        # (or vice versa). A mixed neuron has similar magnitudes on both.
        # Report the weight vector angle in the 2D (ch0, ch1) space.
        w_angles = np.arctan2(W_stim[:, 1], W_stim[:, 0])  # [-pi, pi]
        w_magnitudes = np.linalg.norm(W_stim, axis=1)       # L2 norm

        # Cluster neurons by preferred "demodulation axis"
        # 0° → pure ch0; 90° → pure ch1; 45° → equal mix
        # For quadrature demod: ideal is two clusters at ~0° and ~90°
        quadrant_counts = np.zeros(4)
        for a in w_angles:
            q = int(((a % (2 * np.pi)) / (np.pi / 2))) % 4
            quadrant_counts[q] += 1

        # Channel preference index: |w_ch0| - |w_ch1| / (|w_ch0| + |w_ch1| + eps)
        # +1 = pure ch0 (sin-like if ch0=sin); -1 = pure ch1 (cos-like)
        ch_pref = (np.abs(W_stim[:, 0]) - np.abs(W_stim[:, 1])) / \
                  (np.abs(W_stim[:, 0]) + np.abs(W_stim[:, 1]) + 1e-8)

        # Weight magnitude stats (how much does the network "listen" to stim channels?)
        W_all_norm = np.linalg.norm(W[:n_pfc], axis=1)  # total per-neuron input weight norm
        stim_frac = w_magnitudes / (W_all_norm + 1e-8)   # fraction devoted to stim channels

        return {
            'w_stim': W_stim,                   # [n_pfc, 2] raw weights
            'w_angles_rad': w_angles,            # [n_pfc] angle in (ch0, ch1) space
            'w_magnitudes': w_magnitudes,        # [n_pfc] L2 norm of stim weights
            'ch_preference': ch_pref,            # [n_pfc] -1 (ch1) to +1 (ch0)
            'stim_weight_fraction': stim_frac,   # [n_pfc] fraction of total input weight on stim
            'quadrant_counts': quadrant_counts,  # [4] neuron counts in each angular quadrant
            'mean_stim_fraction': float(stim_frac.mean()),
            'n_ch0_preferring': int((ch_pref > 0.3).sum()),
            'n_ch1_preferring': int((ch_pref < -0.3).sum()),
            'n_mixed': int((np.abs(ch_pref) <= 0.3).sum()),
        }
    except Exception:
        return None


def compute_stream_subspace_angles(model, task_module, hp, device,
                                    n_trials=500, batch_size=64,
                                    n_components=10, time_window=None):
    """
    Compute principal angles between PFC subspaces for stream-A-stronger vs
    stream-B-stronger trials.  Measures representational overlap of the two
    evidence accumulators.

    Low angles = streams collide (gating should help).
    High angles = streams well-separated (gating may be redundant).

    Args:
        model: NorseLIF_RNN (eval mode)
        task_module: task module with generate_trials()
        hp: hyperparameter dict
        device: torch device
        n_trials: total trials to generate
        batch_size: per-batch trial count
        n_components: PCA dimensionality for subspace comparison
        time_window: (start_frame, end_frame) or None for stimulus epoch

    Returns:
        dict with angles_deg, mean_angle, and stream separation metrics
    """
    try:
        from sklearn.decomposition import PCA
        from scipy.linalg import subspace_angles
    except ImportError:
        return None

    n_pfc = hp.get('n_rnn', 256)
    task_name = 'COB_task' if hp.get('cob_encoding') else 'BIND_task'

    # Default time window: stimulus epoch
    if time_window is None:
        dt = hp.get('dt', 20)
        cue_dur = int(hp.get('cue_duration', 800) / dt)
        delay_dur = int(hp.get('cue_delay', 800) / dt)
        stim_dur = int(hp.get('stim', 200) / dt)
        stim_start = 2 + cue_dur + delay_dur
        time_window = (stim_start, stim_start + stim_dur)

    states_A_stronger = []  # PFC states from trials where stream A is "stronger"
    states_B_stronger = []  # PFC states from trials where stream B is "stronger"

    model.eval()
    n_collected = 0
    max_batches = (n_trials + batch_size - 1) // batch_size

    with torch.no_grad():
        for _ in range(max_batches):
            B = min(batch_size, n_trials - n_collected)
            if B <= 0:
                break

            trial = task_module.generate_trials(task_name, hp, 'random',
                                                batch_size=B, noise_on=True)
            x = torch.tensor(trial.x, dtype=torch.float32, device=device)
            init_state = torch.zeros(B, model.n_total, device=device)
            state_collector = model.forward_rnn(x, init_state)

            # Per-stream labels
            sA = trial.stream_stronger[0].astype(bool)  # stream 0 stronger
            sB = trial.stream_stronger[1].astype(bool)  # stream 1 stronger

            # Collect PFC states in time window, separated by which stream is stronger
            for t in range(max(1, time_window[0]), min(time_window[1], len(state_collector))):
                pfc = state_collector[t][:, :n_pfc].detach().cpu().numpy()  # [B, n_pfc]
                # "A-stronger" trials: stream 0 is the dominant evidence
                states_A_stronger.append(pfc[sA])
                # "B-stronger" trials: stream 1 is the dominant evidence
                states_B_stronger.append(pfc[sB])

            n_collected += B

    acts_A = np.concatenate(states_A_stronger, axis=0) if states_A_stronger else np.array([])
    acts_B = np.concatenate(states_B_stronger, axis=0) if states_B_stronger else np.array([])

    if acts_A.shape[0] < n_components or acts_B.shape[0] < n_components:
        return None

    n_comp = min(n_components, n_pfc, acts_A.shape[0], acts_B.shape[0])
    pca_A = PCA(n_components=n_comp).fit(acts_A)
    pca_B = PCA(n_components=n_comp).fit(acts_B)

    angles_rad = subspace_angles(pca_A.components_.T, pca_B.components_.T)
    angles_deg = np.degrees(angles_rad)

    return {
        'angles_deg': angles_deg.tolist(),
        'mean_angle': float(angles_deg.mean()),
        'min_angle': float(angles_deg.min()),
        'max_angle': float(angles_deg.max()),
        'n_components': n_comp,
        'n_A_trials': acts_A.shape[0],
        'n_B_trials': acts_B.shape[0],
        'var_explained_A': pca_A.explained_variance_ratio_[:3].tolist(),
        'var_explained_B': pca_B.explained_variance_ratio_[:3].tolist(),
    }


# ============================================================================
# ZHANG-COMPATIBLE ERROR DECOMPOSITION FOR DUAL-DIMENSION STIMULI
# ============================================================================

def compute_error_types_zhang_dual(predictions, labels, context_labels=None,
                                    dim1_signs=None, dim2_signs=None):
    """
    Compute Zhang-compatible error taxonomy for dual-dimension stimulus tasks.

    Extends Zhang et al. (2025) error decomposition to dual-dimension tasks:
    - Rule/context errors: Wrong regime selection (cue/delay failures)
    - Sensory errors (dim1): Wrong sign on dimension 1 only
    - Sensory errors (dim2): Wrong sign on dimension 2 only
    - Sensory errors (both): Wrong on both dimensions

    This stays Zhang-compatible: rule errors vs sensory errors, with sensory
    errors decomposed by dimension. Reviewers can compare to Zhang Fig 4.

    Args:
        predictions: array [N_trials] predicted classes {0,1,2,3} for 4AFC
                     Encoding: class = 2*dim1_sign + dim2_sign where signs in {0,1}
        labels: array [N_trials] true classes {0,1,2,3}
        context_labels: Optional array [N_trials] context IDs (for rule error detection)
        dim1_signs: Optional array [N_trials] true dim1 signs (if not encoded in labels)
        dim2_signs: Optional array [N_trials] true dim2 signs (if not encoded in labels)

    Returns:
        dict with:
            - overall_acc: float
            - correct_rate: float (trials where pred == label)
            - rule_error_rate: float (wrong context regime, if context_labels provided)
            - dim1_only_error_rate: float (dim1 wrong, dim2 correct)
            - dim2_only_error_rate: float (dim1 correct, dim2 wrong)
            - both_dims_error_rate: float (both dimensions wrong)
            - sensory_error_total: float (any sensory error)
            - confusion_matrix: array [4,4]
            - per_class_accuracy: array [4]
    """
    if hasattr(predictions, 'cpu'):
        predictions = predictions.cpu().numpy()
    if hasattr(labels, 'cpu'):
        labels = labels.cpu().numpy()
    predictions = np.asarray(predictions, dtype=int)
    labels = np.asarray(labels, dtype=int)
    N = len(predictions)

    # Extract per-dimension predictions and labels
    # Encoding: class = 2*dim1 + dim2 where dim1,dim2 in {0,1}
    pred_dim1 = (predictions >> 1) & 1  # bit 1
    pred_dim2 = predictions & 1          # bit 0
    true_dim1 = (labels >> 1) & 1
    true_dim2 = labels & 1

    # Override with explicit signs if provided
    if dim1_signs is not None:
        true_dim1 = np.asarray(dim1_signs, dtype=int)
    if dim2_signs is not None:
        true_dim2 = np.asarray(dim2_signs, dtype=int)

    # Correctness per dimension
    dim1_correct = (pred_dim1 == true_dim1)
    dim2_correct = (pred_dim2 == true_dim2)
    overall_correct = (predictions == labels)

    # Error taxonomy (Zhang-compatible)
    correct_rate = float(np.mean(overall_correct))
    dim1_only_wrong = (~dim1_correct) & dim2_correct
    dim2_only_wrong = dim1_correct & (~dim2_correct)
    both_wrong = (~dim1_correct) & (~dim2_correct)

    # Confusion matrix
    n_classes = 4
    confusion = np.zeros((n_classes, n_classes), dtype=int)
    for t, p in zip(labels, predictions):
        if 0 <= t < n_classes and 0 <= p < n_classes:
            confusion[t, p] += 1

    # Per-class accuracy
    per_class_acc = np.zeros(n_classes)
    for c in range(n_classes):
        mask = (labels == c)
        if mask.sum() > 0:
            per_class_acc[c] = float(np.mean(predictions[mask] == c))

    result = {
        'overall_acc': correct_rate,
        'correct_rate': correct_rate,
        'dim1_only_error_rate': float(np.mean(dim1_only_wrong)),
        'dim2_only_error_rate': float(np.mean(dim2_only_wrong)),
        'both_dims_error_rate': float(np.mean(both_wrong)),
        'sensory_error_total': float(np.mean(~overall_correct)),
        'dim1_marginal_acc': float(np.mean(dim1_correct)),
        'dim2_marginal_acc': float(np.mean(dim2_correct)),
        'confusion_matrix': confusion,
        'per_class_accuracy': per_class_acc,
        'n_trials': N,
    }

    # Rule errors (if context_labels provided)
    if context_labels is not None:
        context_labels = np.asarray(context_labels, dtype=int)
        # A rule error is when the response doesn't match the attended dimension
        # For Zhang-style tasks: context 0 = attend dim1, context 1 = attend dim2
        # Rule error = wrong on the attended dimension
        attend_dim1 = (context_labels == 0)
        attend_dim2 = (context_labels == 1)

        rule_errors_dim1 = attend_dim1 & (~dim1_correct)  # Should attend dim1, got it wrong
        rule_errors_dim2 = attend_dim2 & (~dim2_correct)  # Should attend dim2, got it wrong

        result['rule_error_rate'] = float(np.mean(rule_errors_dim1 | rule_errors_dim2))
        result['rule_error_dim1'] = float(np.mean(rule_errors_dim1))
        result['rule_error_dim2'] = float(np.mean(rule_errors_dim2))

    return result


# ============================================================================
# PHASE-BIN DECODABILITY PER STREAM (Pillar 4: Neural Signature)
# ============================================================================

def compute_phase_bin_decoding_per_stream(model, task_module, hp, device,
                                           n_trials=500, batch_size=64, n_phase_bins=4,
                                           ablation_mode=None):
    """
    Per-stream phase-bin decodability diagnostic for M-gating validation.

    Operationalizes "phase-addressed routing":
    - Stream A should decode better in its assigned phase bins
    - Stream B should decode better in different phase bins
    - Structure should collapse under phase-scramble ablation

    Args:
        model: NorseLIF_RNN (eval mode, with M-gating)
        task_module: task module with generate_trials()
        hp: hyperparameter dict
        device: torch device
        n_trials: total trials to generate
        batch_size: per-batch trial count
        n_phase_bins: number of phase bins (default 4)
        ablation_mode: None (normal), 'scramble', or 'agnostic'

    Returns:
        dict with per-bin per-stream accuracy, dissociation metrics, and entropy
    """
    try:
        from sklearn.linear_model import LogisticRegression
    except ImportError:
        print("[WARN] sklearn not available — skipping phase-bin decoding")
        return None

    has_m = getattr(model, 'use_m_gating', False)
    n_pfc = hp.get('n_rnn', 256)

    # Timing parameters
    dt_ms = hp.get('dt', 20)
    cue_dur = hp.get('cue_duration', 800) // dt_ms
    delay_dur = hp.get('cue_delay', 800) // dt_ms
    stim_dur = hp.get('stim', 200) // dt_ms
    stim_start = 2 + cue_dur + delay_dur
    stim_end = stim_start + stim_dur

    # Apply ablation if requested
    original_get_phase_bin = None
    if ablation_mode == 'scramble' and has_m:
        original_get_phase_bin = model._get_phase_bin
        def scrambled_phase_bin(v):
            B = v.shape[0]
            return torch.randint(0, model.m_phase_bins, (B,), device=v.device)
        model._get_phase_bin = scrambled_phase_bin
    elif ablation_mode == 'agnostic' and has_m:
        original_get_phase_bin = model._get_phase_bin
        def agnostic_phase_bin(v):
            B = v.shape[0]
            return torch.zeros(B, dtype=torch.long, device=v.device)  # Always bin 0
        model._get_phase_bin = agnostic_phase_bin

    # Collect states and labels grouped by phase bin
    bin_states = {b: [] for b in range(n_phase_bins)}
    bin_labels_stream0 = {b: [] for b in range(n_phase_bins)}
    bin_labels_stream1 = {b: [] for b in range(n_phase_bins)}

    model.eval()
    n_collected = 0
    max_batches = (n_trials + batch_size - 1) // batch_size

    with torch.no_grad():
        for _ in range(max_batches):
            B = min(batch_size, n_trials - n_collected)
            if B <= 0:
                break

            # Generate trials - use PST_task if available, else COB_task or BIND_task
            task_name = 'PST_task' if 'PST_task' in dir(task_module) else \
                        ('COB_task' if hp.get('cob_encoding') else 'BIND_task')
            trial = task_module.generate_trials(task_name, hp, 'random',
                                                batch_size=B, noise_on=True)
            x = torch.tensor(trial.x, dtype=torch.float32, device=device)
            init_state = torch.zeros(B, model.n_total, device=device)
            state_collector = model.forward_rnn(x, init_state)

            # Get per-stream labels
            if hasattr(trial, 'stream_stronger'):
                label_s0 = trial.stream_stronger[0].astype(int)
                label_s1 = trial.stream_stronger[1].astype(int)
            else:
                # Fallback: extract from 4AFC labels
                y = torch.from_numpy(trial.y).float()
                resp_off = trial.epochs['response'][1][0]
                labels = y[resp_off - 1].argmax(dim=-1).numpy()
                label_s0 = (labels >> 1) & 1
                label_s1 = labels & 1

            # Get phase bins during stimulus epoch
            for t in range(stim_start, min(stim_end, len(state_collector) - 1)):
                pfc_state = state_collector[t + 1][:, :n_pfc]  # [B, n_pfc]

                # Get phase bin at this timestep
                if has_m and hasattr(model, '_last_phase_bins'):
                    phase_bins = model._last_phase_bins  # [B]
                else:
                    # No M-gating: uniform distribution across bins
                    phase_bins = torch.randint(0, n_phase_bins, (B,), device=device)

                # Group by phase bin
                for b_idx in range(B):
                    bin_id = int(phase_bins[b_idx].item()) if torch.is_tensor(phase_bins) else int(phase_bins[b_idx])
                    bin_id = bin_id % n_phase_bins
                    bin_states[bin_id].append(pfc_state[b_idx].cpu().numpy())
                    bin_labels_stream0[bin_id].append(label_s0[b_idx])
                    bin_labels_stream1[bin_id].append(label_s1[b_idx])

            n_collected += B

    # Restore original phase function if we modified it
    if original_get_phase_bin is not None:
        model._get_phase_bin = original_get_phase_bin

    # Train decoders per bin per stream
    results = {
        'n_phase_bins': n_phase_bins,
        'ablation_mode': ablation_mode,
        'per_bin': [],
    }

    acc_s0_all = []
    acc_s1_all = []

    for b in range(n_phase_bins):
        if len(bin_states[b]) < 20:
            results['per_bin'].append({
                'bin': b, 'n_samples': len(bin_states[b]),
                'acc_stream0': 0.5, 'acc_stream1': 0.5
            })
            acc_s0_all.append(0.5)
            acc_s1_all.append(0.5)
            continue

        X = np.stack(bin_states[b])
        y_s0 = np.array(bin_labels_stream0[b])
        y_s1 = np.array(bin_labels_stream1[b])

        # Stream 0 decoder
        acc_s0 = 0.5
        if len(np.unique(y_s0)) > 1:
            try:
                clf_s0 = LogisticRegression(max_iter=500, C=1.0, solver='lbfgs')
                clf_s0.fit(X, y_s0)
                acc_s0 = float(clf_s0.score(X, y_s0))
            except:
                pass

        # Stream 1 decoder
        acc_s1 = 0.5
        if len(np.unique(y_s1)) > 1:
            try:
                clf_s1 = LogisticRegression(max_iter=500, C=1.0, solver='lbfgs')
                clf_s1.fit(X, y_s1)
                acc_s1 = float(clf_s1.score(X, y_s1))
            except:
                pass

        results['per_bin'].append({
            'bin': b,
            'n_samples': len(bin_states[b]),
            'acc_stream0': acc_s0,
            'acc_stream1': acc_s1,
        })
        acc_s0_all.append(acc_s0)
        acc_s1_all.append(acc_s1)

    # Compute dissociation metrics
    results['stream0_selectivity'] = float(max(acc_s0_all) - min(acc_s0_all))
    results['stream1_selectivity'] = float(max(acc_s1_all) - min(acc_s1_all))
    results['mean_selectivity'] = (results['stream0_selectivity'] + results['stream1_selectivity']) / 2

    # Best bins dissociation
    best_bin_s0 = int(np.argmax(acc_s0_all))
    best_bin_s1 = int(np.argmax(acc_s1_all))
    results['best_bin_stream0'] = best_bin_s0
    results['best_bin_stream1'] = best_bin_s1
    results['bins_dissociated'] = best_bin_s0 != best_bin_s1

    # Mean accuracies
    results['mean_acc_stream0'] = float(np.mean(acc_s0_all))
    results['mean_acc_stream1'] = float(np.mean(acc_s1_all))

    return results


def compute_stream_selectivity(model, task_module, hp, device,
                                n_trials=500, batch_size=64):
    """
    Per-neuron stream selectivity index during the stimulus epoch.

    For each PFC neuron, computes:
        SI = (mean_fr_when_A_stronger - mean_fr_when_B_stronger) /
             (mean_fr_when_A_stronger + mean_fr_when_B_stronger + eps)

    SI > 0: neuron prefers stream A;  SI < 0: prefers stream B;  SI ~ 0: unselective.

    Args:
        model: NorseLIF_RNN (eval mode)
        task_module: task module
        hp: hyperparameter dict
        device: torch device

    Returns:
        dict with per-neuron SI, population statistics, or None on failure
    """
    n_pfc = hp.get('n_rnn', 256)
    task_name = 'COB_task' if hp.get('cob_encoding') else 'BIND_task'

    dt = hp.get('dt', 20)
    cue_dur = int(hp.get('cue_duration', 800) / dt)
    delay_dur = int(hp.get('cue_delay', 800) / dt)
    stim_dur = int(hp.get('stim', 200) / dt)
    stim_start = 2 + cue_dur + delay_dur
    stim_end = stim_start + stim_dur

    # Accumulate mean PSP per neuron for A-stronger vs B-stronger trials
    sum_A = np.zeros(n_pfc)
    sum_B = np.zeros(n_pfc)
    count_A = 0
    count_B = 0

    model.eval()
    n_collected = 0
    max_batches = (n_trials + batch_size - 1) // batch_size

    with torch.no_grad():
        for _ in range(max_batches):
            B = min(batch_size, n_trials - n_collected)
            if B <= 0:
                break

            trial = task_module.generate_trials(task_name, hp, 'random',
                                                batch_size=B, noise_on=True)
            x = torch.tensor(trial.x, dtype=torch.float32, device=device)
            init_state = torch.zeros(B, model.n_total, device=device)
            state_collector = model.forward_rnn(x, init_state)

            sA = trial.stream_stronger[0].astype(bool)
            sB = trial.stream_stronger[1].astype(bool)

            # Average PFC states over stimulus epoch
            for t in range(max(1, stim_start), min(stim_end, len(state_collector))):
                pfc = state_collector[t][:, :n_pfc].detach().cpu().numpy()
                sum_A += pfc[sA].sum(axis=0)
                sum_B += pfc[sB].sum(axis=0)
                count_A += sA.sum()
                count_B += sB.sum()

            n_collected += B

    if count_A == 0 or count_B == 0:
        return None

    mean_A = sum_A / count_A  # [n_pfc]
    mean_B = sum_B / count_B  # [n_pfc]

    # Selectivity index
    SI = (mean_A - mean_B) / (np.abs(mean_A) + np.abs(mean_B) + 1e-8)

    return {
        'SI': SI,                                        # [n_pfc] per-neuron
        'mean_abs_SI': float(np.abs(SI).mean()),         # population average
        'n_A_preferring': int((SI > 0.1).sum()),         # count A-selective
        'n_B_preferring': int((SI < -0.1).sum()),        # count B-selective
        'n_unselective': int((np.abs(SI) <= 0.1).sum()), # count non-selective
        'mean_fr_A': mean_A,                             # [n_pfc] mean PSP when A stronger
        'mean_fr_B': mean_B,                             # [n_pfc] mean PSP when B stronger
        'n_trials_A': int(count_A),
        'n_trials_B': int(count_B),
    }


# ==============================================================================
# LATE-SELECTION (LSEL) DIAGNOSTICS
# ==============================================================================

def compute_lsel_diagnostics(predictions, labels, trial, task_name):
    """
    Compute late-selection diagnostics with error taxonomy.

    For LSEL_PROANTI: early/late split, pro/anti accuracy.
    For LSEL_TEMPORAL: swap error classification, source confusion matrix.

    Args:
        predictions: np.array [n_trials] predicted classes
        labels: np.array [n_trials] true classes
        trial: Trial object with LSEL metadata (is_late_cue, seg_dirs, etc.)
        task_name: str, 'LSEL_PROANTI_task' or 'LSEL_TEMPORAL_task'

    Returns:
        dict with diagnostic metrics
    """
    predictions = np.asarray(predictions, dtype=int)
    labels = np.asarray(labels, dtype=int)
    n = len(predictions)
    overall_acc = float(np.mean(predictions == labels))
    diag = {'overall_acc': overall_acc, 'n_trials': n}

    is_late = np.asarray(trial.is_late_cue, dtype=bool)
    is_early = ~is_late

    def _safe_acc(mask):
        return float(np.mean(predictions[mask] == labels[mask])) if mask.any() else 0.0

    diag['early_cue_acc'] = _safe_acc(is_early)
    diag['late_cue_acc'] = _safe_acc(is_late)
    diag['n_early'] = int(is_early.sum())
    diag['n_late'] = int(is_late.sum())

    if task_name == 'LSEL_PROANTI_task':
        attend_A = np.asarray(trial.attend_A, dtype=bool)
        is_conflict = np.asarray(trial.is_conflict, dtype=bool)
        diag['attend_A_acc'] = _safe_acc(attend_A)
        diag['attend_B_acc'] = _safe_acc(~attend_A)
        diag['late_A_acc'] = _safe_acc(is_late & attend_A)
        diag['late_B_acc'] = _safe_acc(is_late & ~attend_A)
        diag['conflict_acc'] = _safe_acc(is_conflict)
        diag['conflict_late_acc'] = _safe_acc(is_late & is_conflict)

        # Stream confusion: on errors, did the model report the WRONG stream's direction?
        stream_A_dir = np.asarray(trial.stream_A_dir)
        stream_B_dir = np.asarray(trial.stream_B_dir)
        wrong = (predictions != labels)
        n_wrong = int(wrong.sum())
        stream_confusions = 0
        for i in range(n):
            if not wrong[i]:
                continue
            reported_dir = -1 if predictions[i] == 0 else 1
            # Which stream was NOT attended?
            unattended_dir = stream_B_dir[i] if attend_A[i] else stream_A_dir[i]
            if reported_dir == unattended_dir:
                stream_confusions += 1
        diag['n_errors'] = n_wrong
        diag['stream_confusions'] = stream_confusions
        diag['stream_confusion_rate'] = stream_confusions / n if n > 0 else 0.0
        diag['stream_confusion_frac'] = stream_confusions / n_wrong if n_wrong > 0 else 0.0
        diag['cue_noise_std'] = float(getattr(trial, 'cue_noise_std', 0.0))

    elif task_name == 'LSEL_TEMPORAL_task':
        seg_dirs = np.asarray(trial.seg_dirs)   # [n_trials, n_seg]
        queried_seg = np.asarray(trial.queried_seg)
        is_conflict = np.asarray(trial.is_conflict, dtype=bool)
        n_seg = trial.n_seg

        diag['conflict_late_cue_acc'] = _safe_acc(is_late & is_conflict)
        diag['congruent_late_cue_acc'] = _safe_acc(is_late & ~is_conflict)

        # Per-segment accuracy
        for s in range(n_seg):
            seg_mask = (queried_seg == s)
            diag[f'seg{s}_acc'] = _safe_acc(seg_mask)

        # --- Error taxonomy ---
        wrong = (predictions != labels)
        n_wrong = int(wrong.sum())
        swap_count = 0
        random_count = 0

        # Source confusion matrix: rows=queried, cols=segment whose dir was reported
        source_confusion = np.zeros((n_seg, n_seg), dtype=int)

        for i in range(n):
            if not wrong[i]:
                # Correct trial: add to diagonal of confusion matrix
                source_confusion[queried_seg[i], queried_seg[i]] += 1
                continue

            # Error trial: what did the model report?
            reported_dir = -1 if predictions[i] == 0 else 1
            q = queried_seg[i]
            found_swap = False
            for s in range(n_seg):
                if s == q:
                    continue
                if seg_dirs[i, s] == reported_dir:
                    swap_count += 1
                    source_confusion[q, s] += 1
                    found_swap = True
                    break  # attribute to first matching non-queried segment
            if not found_swap:
                random_count += 1

        diag['n_errors'] = n_wrong
        diag['swap_errors'] = swap_count
        diag['random_errors'] = random_count
        diag['swap_error_rate'] = swap_count / n if n > 0 else 0.0
        diag['swap_frac_of_errors'] = swap_count / n_wrong if n_wrong > 0 else 0.0

        # Source confusion matrix
        diag['source_confusion'] = source_confusion

        # Recency/adjacency bias (only meaningful for n_seg >= 3)
        if n_seg >= 3 and swap_count > 0:
            # Among swap errors, how many come from the most-recent segment?
            recency_swaps = 0
            adjacency_swaps = 0
            for i in range(n):
                if not wrong[i]:
                    continue
                reported_dir = -1 if predictions[i] == 0 else 1
                q = queried_seg[i]
                for s in range(n_seg):
                    if s == q:
                        continue
                    if seg_dirs[i, s] == reported_dir:
                        if s == n_seg - 1:  # most recent segment
                            recency_swaps += 1
                        if abs(s - q) == 1:  # adjacent segment
                            adjacency_swaps += 1
                        break

            uniform_recency = swap_count / (n_seg - 1)  # expected if uniform
            diag['recency_bias'] = recency_swaps / swap_count
            diag['recency_expected'] = 1.0 / (n_seg - 1)
            diag['adjacency_bias'] = adjacency_swaps / swap_count

    return diag


def format_lsel_diagnostics(diag, task_name):
    """Format LSEL diagnostics as a concise string for logging."""
    parts = [f"overall={diag['overall_acc']*100:.1f}%",
             f"early={diag['early_cue_acc']*100:.1f}%",
             f"late={diag['late_cue_acc']*100:.1f}%"]

    if task_name == 'LSEL_PROANTI_task':
        parts.append(f"A={diag['attend_A_acc']*100:.1f}%")
        parts.append(f"B={diag['attend_B_acc']*100:.1f}%")
        parts.append(f"conflict_late={diag.get('conflict_late_acc', 0)*100:.1f}%")
        n_err = diag.get('n_errors', 0)
        sc = diag.get('stream_confusions', 0)
        parts.append(f"stream_conf={sc}/{n_err}")
        if diag.get('cue_noise_std', 0) > 0:
            parts.append(f"noise={diag['cue_noise_std']:.2f}")

    elif task_name == 'LSEL_TEMPORAL_task':
        parts.append(f"conflict_late={diag.get('conflict_late_cue_acc', 0)*100:.1f}%")
        n_err = diag.get('n_errors', 0)
        swap = diag.get('swap_errors', 0)
        rand = diag.get('random_errors', 0)
        parts.append(f"swap={swap}/{n_err}")
        if n_err > 0:
            parts.append(f"swap_frac={diag['swap_frac_of_errors']*100:.1f}%")
        if 'recency_bias' in diag:
            parts.append(f"recency={diag['recency_bias']:.2f}(exp={diag['recency_expected']:.2f})")

    return " ".join(parts)


def compute_gradient_amplification(hh_grad_with_gating, hh_grad_baseline):
    """
    Quantify Hebbian gradient amplifier effect per multiplicative couplings paper.
    Compares W_rec gradient magnitude with vs without gating.

    Returns dict with ratio and whether amplification is occurring.
    """
    ratio = hh_grad_with_gating / max(hh_grad_baseline, 1e-10)
    return {
        'hh_grad_gating': float(hh_grad_with_gating),
        'hh_grad_baseline': float(hh_grad_baseline),
        'hh_grad_ratio': float(ratio),
        'amplification': bool(ratio > 1.0),
    }


# ==============================================================================
# M-GATING DIAGNOSTICS — Phase-bin alignment, swap-by-bin, phase-conditioned DV
# ==============================================================================

def compute_phase_segment_alignment(phase_bins_history, stim_start_frame, stim_end_frame,
                                     n_segments, n_phase_bins):
    """
    Compute segment-to-phase-bin alignment matrix from per-trial phase bin history.

    For M-gating to work as temporal multiplexing, each stimulus segment should map
    preferentially to one phase bin. This function measures that alignment.

    Args:
        phase_bins_history: [T, B] tensor of phase bin indices (from model.phase_bins_history)
        stim_start_frame: int, first frame of stimulus epoch
        stim_end_frame: int, last frame of stimulus epoch (exclusive)
        n_segments: int, number of stimulus segments
        n_phase_bins: int, number of phase bins

    Returns:
        dict with:
            alignment_matrix: [n_segments, n_phase_bins] — fraction of frames in each seg-bin pair
            segment_entropy: [n_segments] — entropy of bin distribution per segment (lower=more aligned)
            mean_entropy: float — average entropy across segments
            max_alignment: float — max value in alignment matrix (1/n_bins if uniform)
            alignment_score: float — 1 - (mean_entropy / max_entropy), 0=uniform, 1=perfect
    """
    import numpy as np

    if phase_bins_history is None:
        return {'alignment_score': 0.0, 'mean_entropy': 999.0,
                'note': 'no phase_bins_history available'}

    # Convert to numpy
    if hasattr(phase_bins_history, 'cpu'):
        bins = phase_bins_history.cpu().numpy()  # [T, B]
    else:
        bins = np.asarray(phase_bins_history)

    T, B = bins.shape
    stim_frames = stim_end_frame - stim_start_frame
    frames_per_seg = stim_frames / n_segments

    alignment = np.zeros((n_segments, n_phase_bins))

    for seg in range(n_segments):
        seg_start = stim_start_frame + int(seg * frames_per_seg)
        seg_end = stim_start_frame + int((seg + 1) * frames_per_seg)
        seg_end = min(seg_end, stim_end_frame, T)
        if seg_start >= T or seg_start >= seg_end:
            continue
        seg_bins = bins[seg_start:seg_end, :]  # [seg_frames, B]
        for b in range(n_phase_bins):
            alignment[seg, b] = float(np.mean(seg_bins == b))

    # Per-segment entropy (skip segments with no data)
    seg_entropy = np.full(n_segments, np.nan)
    for seg in range(n_segments):
        row_sum = alignment[seg].sum()
        if row_sum < 1e-10:
            # Segment had zero frames — flag as NaN, don't fake uniform
            continue
        p = alignment[seg] + 1e-12
        p = p / p.sum()
        seg_entropy[seg] = -np.sum(p * np.log(p))

    max_entropy = np.log(n_phase_bins) if n_phase_bins > 1 else 1.0
    # Only average over segments that had data
    valid_mask = ~np.isnan(seg_entropy)
    n_valid = int(valid_mask.sum())
    mean_entropy = float(seg_entropy[valid_mask].mean()) if n_valid > 0 else float(max_entropy)
    alignment_score = 1.0 - (mean_entropy / max_entropy) if max_entropy > 0 else 0.0

    return {
        'alignment_matrix': alignment.tolist(),
        'segment_entropy': [float(x) if not np.isnan(x) else None for x in seg_entropy],
        'mean_entropy': mean_entropy,
        'max_entropy': float(max_entropy),
        'alignment_score': float(max(0, alignment_score)),
        'max_alignment': float(alignment.max()),
        'n_valid_segments': n_valid,
    }


def compute_swap_errors_by_phase_bin(predictions, labels, trial, phase_bins_history,
                                      stim_start_frame, stim_end_frame, n_phase_bins):
    """
    Stratify swap errors by the dominant phase bin during the queried segment.

    If M-gating is working, swap errors should concentrate when the queried segment's
    phase bin overlaps with another segment's phase bin (binding failure).

    Args:
        predictions: [n_trials] predicted classes
        labels: [n_trials] true labels
        trial: Trial object with seg_dirs, queried_seg, n_seg
        phase_bins_history: [T, B] phase bin indices
        stim_start_frame: int
        stim_end_frame: int
        n_phase_bins: int

    Returns:
        dict with per-bin error rates and swap rates
    """
    import numpy as np

    predictions = np.asarray(predictions, dtype=int)
    labels = np.asarray(labels, dtype=int)

    if phase_bins_history is None:
        return {'note': 'no phase_bins_history available'}

    if hasattr(phase_bins_history, 'cpu'):
        bins = phase_bins_history.cpu().numpy()
    else:
        bins = np.asarray(phase_bins_history)

    T, B = bins.shape
    n_seg = trial.n_seg
    seg_dirs = np.asarray(trial.seg_dirs)
    queried_seg = np.asarray(trial.queried_seg)
    stim_frames = stim_end_frame - stim_start_frame
    frames_per_seg = stim_frames / n_seg
    n_trials = len(predictions)

    # For each trial, find dominant phase bin during queried segment
    per_bin_correct = np.zeros(n_phase_bins)
    per_bin_swap = np.zeros(n_phase_bins)
    per_bin_total = np.zeros(n_phase_bins)

    for i in range(min(n_trials, B)):
        q = queried_seg[i]
        seg_start = stim_start_frame + int(q * frames_per_seg)
        seg_end = stim_start_frame + int((q + 1) * frames_per_seg)
        seg_end = min(seg_end, stim_end_frame, T)
        if seg_start >= T or seg_start >= seg_end:
            continue

        # Dominant bin for this trial's queried segment
        trial_bins = bins[seg_start:seg_end, i]
        bin_counts = np.bincount(trial_bins, minlength=n_phase_bins)
        dom_bin = int(bin_counts.argmax())

        per_bin_total[dom_bin] += 1
        if predictions[i] == labels[i]:
            per_bin_correct[dom_bin] += 1
        else:
            # Check if swap error
            reported_dir = -1 if predictions[i] == 0 else 1
            for s in range(n_seg):
                if s == q and seg_dirs[i, s] == reported_dir:
                    break
                if s != q and seg_dirs[i, s] == reported_dir:
                    per_bin_swap[dom_bin] += 1
                    break

    result = {
        'per_bin_total': per_bin_total.tolist(),
        'per_bin_correct': per_bin_correct.tolist(),
        'per_bin_swap': per_bin_swap.tolist(),
    }
    for b in range(n_phase_bins):
        if per_bin_total[b] > 0:
            result[f'bin{b}_acc'] = float(per_bin_correct[b] / per_bin_total[b])
            result[f'bin{b}_swap_rate'] = float(per_bin_swap[b] / per_bin_total[b])

    return result


def compute_phase_conditioned_decoding(states, phase_bins_history, labels,
                                        stim_start_frame, stim_end_frame,
                                        n_phase_bins, n_classes=2):
    """
    Decode segment identity from PFC activity conditioned on phase bin.

    If M-gating creates phase-specific representations, decoding accuracy should be
    higher within the correct phase bin than across bins.

    Args:
        states: [T+1, B, n_neurons] state collector (PSP traces)
        phase_bins_history: [T, B] phase bin indices
        labels: [B] trial labels (target class)
        stim_start_frame: int
        stim_end_frame: int
        n_phase_bins: int
        n_classes: int

    Returns:
        dict with per-bin decoding metrics
    """
    import numpy as np

    if phase_bins_history is None or states is None:
        return {'note': 'missing data for phase-conditioned decoding'}

    if hasattr(phase_bins_history, 'cpu'):
        bins = phase_bins_history.cpu().numpy()
    else:
        bins = np.asarray(phase_bins_history)

    # states[0] is init_state, so states[t+1] corresponds to frame t
    if hasattr(states[0], 'cpu'):
        all_states = np.stack([s.cpu().detach().numpy() for s in states[1:]])  # [T, B, N]
    else:
        all_states = np.stack(states[1:])

    if hasattr(labels, 'cpu'):
        labels_np = labels.cpu().numpy()
    else:
        labels_np = np.asarray(labels)

    T, B, N = all_states.shape

    # Validate that bins and states have matching dimensions
    if bins.shape[0] != T:
        return {'within_bin_sim': 0.0, 'across_bin_sim': 0.0, 'bin_separation': 0.0,
                'error': f'bins T={bins.shape[0]} != states T={T}'}
    if bins.shape[1] != B:
        return {'within_bin_sim': 0.0, 'across_bin_sim': 0.0, 'bin_separation': 0.0,
                'error': f'bins B={bins.shape[1]} != states B={B}'}

    # Compute mean PFC activity per phase bin during stimulus
    per_bin_means = []  # [n_bins, B, N] — mean state when in this bin
    per_bin_counts = np.zeros((n_phase_bins, B))

    for b_val in range(n_phase_bins):
        bin_accum = np.zeros((B, N))
        for t in range(stim_start_frame, min(stim_end_frame, T)):
            mask = (bins[t, :] == b_val)  # [B] bool
            bin_accum[mask] += all_states[t, mask]
            per_bin_counts[b_val, mask] += 1
        # Avoid divide by zero
        counts = per_bin_counts[b_val, :, np.newaxis]  # [B, 1]
        counts = np.maximum(counts, 1)
        per_bin_means.append(bin_accum / counts)

    # Cosine similarity between same-label trials within vs across bins
    # (Simple proxy for decodability — avoids needing a classifier)
    within_bin_sim = []
    across_bin_sim = []

    for b_val in range(n_phase_bins):
        bm = per_bin_means[b_val]  # [B, N]
        for c in range(n_classes):
            c_mask = (labels_np == c)
            if c_mask.sum() < 2:
                continue
            c_states = bm[c_mask]  # [n_c, N]
            norms = np.linalg.norm(c_states, axis=1, keepdims=True) + 1e-10
            c_normed = c_states / norms
            sim = (c_normed @ c_normed.T)
            # Within-bin similarity (upper triangle)
            n_c = c_normed.shape[0]
            for ii in range(n_c):
                for jj in range(ii + 1, n_c):
                    within_bin_sim.append(sim[ii, jj])

    # Across-bin: compare same label in different bins
    for b1 in range(n_phase_bins):
        for b2 in range(b1 + 1, n_phase_bins):
            for c in range(n_classes):
                c_mask = (labels_np == c)
                if c_mask.sum() < 1:
                    continue
                s1 = per_bin_means[b1][c_mask]
                s2 = per_bin_means[b2][c_mask]
                n1 = np.linalg.norm(s1, axis=1, keepdims=True) + 1e-10
                n2 = np.linalg.norm(s2, axis=1, keepdims=True) + 1e-10
                cos = np.sum((s1 / n1) * (s2 / n2), axis=1)
                across_bin_sim.extend(cos.tolist())

    result = {
        'within_bin_sim': float(np.mean(within_bin_sim)) if within_bin_sim else 0.0,
        'across_bin_sim': float(np.mean(across_bin_sim)) if across_bin_sim else 0.0,
        'n_within_pairs': len(within_bin_sim),
        'n_across_pairs': len(across_bin_sim),
    }
    # Separation index: within > across means bins carry different info
    if within_bin_sim and across_bin_sim:
        result['bin_separation'] = result['within_bin_sim'] - result['across_bin_sim']
    else:
        result['bin_separation'] = 0.0

    return result


# ==============================================================================
# PHASE 2 SWEEP ANALYSIS — Cross-run comparison for LSEL experiments
# ==============================================================================

def analyze_lsel_sweep(run_dirs, threshold_acc=0.65):
    """
    Analyze results across multiple LSEL training runs.
    Reads bind_diagnostics.json from each run directory.

    Args:
        run_dirs: list of paths to run output directories
        threshold_acc: accuracy threshold for learning speed comparison

    Returns:
        dict with per-run summaries and cross-run comparisons
    """
    import json, os
    results = []

    for d in run_dirs:
        diag_path = os.path.join(d, 'bind_diagnostics.json')
        summary_path = os.path.join(d, 'run_summary.json')
        if not os.path.exists(diag_path):
            continue

        with open(diag_path) as f:
            diag_log = json.load(f)
        summary = {}
        if os.path.exists(summary_path):
            with open(summary_path) as f:
                summary = json.load(f)

        # Extract per-epoch trajectories
        epochs = [e for e in diag_log if isinstance(e.get('epoch'), int)]
        if not epochs:
            continue

        run_name = os.path.basename(d)
        gating_cfg = summary.get('gating_config', {})
        cli_args = summary.get('cli_args', {})

        # Identify condition from gating config or run name
        has_l = gating_cfg.get('use_l_gating', False)
        has_m = gating_cfg.get('use_m_gating', False)
        cue_noise = cli_args.get('cue_noise_std', 0.0)
        seed = cli_args.get('seed', '?')
        task = cli_args.get('mode', '?')
        stim_ms = cli_args.get('lsel_stim_ms', 200)
        phase_match = cli_args.get('lsel_phase_match', False)

        if has_l and has_m:
            condition = 'L+M'
        elif has_l:
            condition = 'L'
        elif has_m:
            condition = 'M'
        else:
            condition = 'baseline'

        # Key trajectories
        val_accs = [e['val_acc'] for e in epochs]
        best_acc = max(val_accs)
        best_epoch = val_accs.index(best_acc) + 1

        # hh_grad trajectory
        hh_grads = []
        for e in epochs:
            gnpg = e.get('grad_norms_per_group', {})
            hh = gnpg.get('weight_hh', None)
            if hh is not None:
                hh_grads.append(float(hh))

        # bin_sim trajectory (M-gating only)
        bin_sims = []
        for e in epochs:
            bs = e.get('m_bin_pattern_similarity', None)
            if bs is not None:
                bin_sims.append(float(bs))

        # LSEL-specific metrics from final diagnostic epoch
        last_diag = epochs[-1]
        # LSEL metrics live in nested 'lsel_diag' dict (after Mar 9 fix)
        lsel = last_diag.get('lsel_diag', {})

        # Learning speed: epochs to reach threshold
        epochs_to_thresh = None
        for i, acc in enumerate(val_accs):
            if acc >= threshold_acc:
                epochs_to_thresh = i + 1
                break

        # Stream confusion (proanti) or swap errors (temporal)
        stream_conf_rate = lsel.get('stream_confusion_rate', None)
        swap_frac = lsel.get('swap_frac', None)
        early_acc = lsel.get('early_cue_acc', None)
        late_acc = lsel.get('late_cue_acc', None)
        conflict_late = lsel.get('conflict_late_cue_acc',
                        lsel.get('conflict_late_acc', None))

        # Phase scramble results
        ps = last_diag.get('_phase_scramble', None)
        # Also check for post-training entry
        for e in diag_log:
            if e.get('epoch') == 'post_training' and '_phase_scramble' in e:
                ps = e['_phase_scramble']

        r = {
            'run_name': run_name, 'task': task, 'condition': condition,
            'seed': seed, 'cue_noise': cue_noise, 'stim_ms': stim_ms,
            'phase_match': phase_match,
            'best_acc': best_acc, 'best_epoch': best_epoch,
            'final_acc': val_accs[-1], 'n_epochs': len(val_accs),
            'epochs_to_thresh': epochs_to_thresh,
            'hh_grad_ep1': hh_grads[0] if hh_grads else None,
            'hh_grad_final': hh_grads[-1] if hh_grads else None,
            'hh_grad_trajectory': hh_grads,
            'val_acc_trajectory': val_accs,
            'bin_sim_final': bin_sims[-1] if bin_sims else None,
            'bin_sim_trajectory': bin_sims,
            'early_acc': early_acc, 'late_acc': late_acc,
            'conflict_late_acc': conflict_late,
            'stream_conf_rate': stream_conf_rate,
            'swap_frac': swap_frac,
            'phase_scramble': ps,
            'fr_E': last_diag.get('fr_E'), 'fr_MD': last_diag.get('fr_MD'),
        }
        results.append(r)

    return results


def print_lsel_sweep_summary(results):
    """Print a formatted summary table from analyze_lsel_sweep() output."""
    if not results:
        print("No results to display.")
        return

    # Group by task
    tasks = sorted(set(r['task'] for r in results))
    for task in tasks:
        task_runs = [r for r in results if r['task'] == task]
        print(f"\n{'='*90}")
        print(f"  {task.upper()}")
        print(f"{'='*90}")

        # Sort by condition, then cue_noise, then seed
        task_runs.sort(key=lambda r: (r['condition'], r['cue_noise'], r['seed']))

        # Header
        if 'proanti' in task:
            print(f"{'Condition':<12} {'noise':>5} {'seed':>4} {'best':>6} {'final':>6} "
                  f"{'ep2thr':>6} {'early':>6} {'late':>6} {'cflate':>6} {'strconf':>7} "
                  f"{'hh_g1':>7} {'hh_gF':>7}")
            print("-"*90)
            for r in task_runs:
                e2t = str(r['epochs_to_thresh']) if r['epochs_to_thresh'] else '-'
                sc = f"{r['stream_conf_rate']:.3f}" if r['stream_conf_rate'] is not None else '-'
                ea = f"{r['early_acc']*100:.1f}%" if r['early_acc'] is not None else '  -  '
                la = f"{r['late_acc']*100:.1f}%" if r['late_acc'] is not None else '  -  '
                cla = f"{r['conflict_late_acc']*100:.1f}%" if r['conflict_late_acc'] is not None else '  -  '
                print(f"{r['condition']:<12} {r['cue_noise']:>5.1f} {r['seed']:>4} "
                      f"{r['best_acc']*100:>5.1f}% {r['final_acc']*100:>5.1f}% "
                      f"{e2t:>6} {ea:>6} {la:>6} {cla:>6} {sc:>7} "
                      f"{r['hh_grad_ep1'] or 0:>7.4f} {r['hh_grad_final'] or 0:>7.4f}")
        else:
            print(f"{'Condition':<12} {'noise':>5} {'stim':>5} {'PM':>3} {'seed':>4} "
                  f"{'best':>6} {'final':>6} {'ep2thr':>6} {'early':>6} {'late':>6} "
                  f"{'cflate':>6} {'swap%':>6} {'bsim':>5} {'hh_g1':>7} "
                  f"{'PS_d':>5}")
            print("-"*90)
            for r in task_runs:
                e2t = str(r['epochs_to_thresh']) if r['epochs_to_thresh'] else '-'
                bs = f"{r['bin_sim_final']:.3f}" if r['bin_sim_final'] is not None else '-'
                sf = f"{r['swap_frac']*100:.0f}" if r['swap_frac'] is not None else '-'
                pm = 'Y' if r['phase_match'] else 'N'
                ps_d = '-'
                if r['phase_scramble']:
                    ps_d = f"{r['phase_scramble'].get('delta', 0)*100:+.1f}"
                ea = f"{r['early_acc']*100:.1f}%" if r['early_acc'] is not None else '  -  '
                la = f"{r['late_acc']*100:.1f}%" if r['late_acc'] is not None else '  -  '
                cla = f"{r['conflict_late_acc']*100:.1f}%" if r['conflict_late_acc'] is not None else '  -  '
                print(f"{r['condition']:<12} {r['cue_noise']:>5.1f} {r['stim_ms']:>5} {pm:>3} "
                      f"{r['seed']:>4} {r['best_acc']*100:>5.1f}% {r['final_acc']*100:>5.1f}% "
                      f"{e2t:>6} {ea:>6} {la:>6} {cla:>6} "
                      f"{sf:>6} {bs:>5} {r['hh_grad_ep1'] or 0:>7.4f} "
                      f"{ps_d:>5}")

    # Decision gate summary
    print(f"\n{'='*90}")
    print("  DECISION GATE CHECKS")
    print(f"{'='*90}")

    # L-gating: does cue noise create a gap?
    proanti = [r for r in results if 'proanti' in r['task']]
    for noise in sorted(set(r['cue_noise'] for r in proanti)):
        base = [r['best_acc'] for r in proanti if r['condition'] == 'baseline' and r['cue_noise'] == noise]
        lgat = [r['best_acc'] for r in proanti if r['condition'] == 'L' and r['cue_noise'] == noise]
        if base and lgat:
            b_mean = np.mean(base) * 100
            l_mean = np.mean(lgat) * 100
            gap = l_mean - b_mean
            status = "PASS" if gap > 5 else "MARGINAL" if gap > 2 else "FAIL"
            print(f"  L-gating @ noise={noise:.1f}: baseline={b_mean:.1f}% L={l_mean:.1f}% gap={gap:+.1f}% [{status}]")

    # M-gating: bin_sim check
    temporal = [r for r in results if 'temporal' in r['task']]
    m_runs = [r for r in temporal if r['condition'] in ('M', 'L+M') and r['bin_sim_final'] is not None]
    if m_runs:
        for r in m_runs:
            status = "PASS" if r['bin_sim_final'] < 0.95 else "FAIL"
            print(f"  M bin_sim: {r['condition']} noise={r['cue_noise']:.1f} s{r['seed']}: "
                  f"bin_sim={r['bin_sim_final']:.4f} [{status}]")


def parse_lsel_from_logs(log_dir):
    """
    Extract LSEL diagnostics from sweep log files (fallback for runs before Mar 9 fix).
    Parses the formatted diagnostic strings from epoch logs.

    Args:
        log_dir: path to sweep directory containing .log files

    Returns:
        list of dicts with per-run last-epoch diagnostics
    """
    import re, os

    results = []
    for fname in sorted(os.listdir(log_dir)):
        if not fname.endswith('.log'):
            continue
        name = fname[:-4]  # strip .log

        filepath = os.path.join(log_dir, fname)
        with open(filepath) as f:
            lines = f.readlines()

        # Find all diagnostic epoch lines with LSEL metrics
        diag_lines = [l for l in lines if 'overall=' in l and 'Epoch' in l]
        if not diag_lines:
            continue

        last = diag_lines[-1].strip()

        # Parse epoch number and accuracy
        ep_match = re.search(r'Epoch\s+(\d+)/(\d+)', last)
        val_match = re.search(r'val=\s*([\d.]+)%', last)
        overall_match = re.search(r'overall=([\d.]+)%', last)
        early_match = re.search(r'early=([\d.]+)%', last)
        late_match = re.search(r'late=([\d.]+)%', last)
        conflict_late_match = re.search(r'conflict_late=([\d.]+)%', last)
        stream_conf_match = re.search(r'stream_conf=(\d+)/(\d+)', last)
        swap_match = re.search(r'swap=(\d+)/(\d+)', last)
        swap_frac_match = re.search(r'swap_frac=([\d.]+)%', last)
        recency_match = re.search(r'recency=([\d.]+)', last)
        noise_match = re.search(r'noise=([\d.]+)', last)
        a_match = re.search(r'A=([\d.]+)%', last)
        b_match = re.search(r'B=([\d.]+)%', last)

        r = {
            'log_name': name,
            'epoch': int(ep_match.group(1)) if ep_match else None,
            'max_epoch': int(ep_match.group(2)) if ep_match else None,
            'val_acc': float(val_match.group(1)) / 100 if val_match else None,
            'overall': float(overall_match.group(1)) / 100 if overall_match else None,
            'early_acc': float(early_match.group(1)) / 100 if early_match else None,
            'late_acc': float(late_match.group(1)) / 100 if late_match else None,
            'conflict_late': float(conflict_late_match.group(1)) / 100 if conflict_late_match else None,
            'stream_conf': f"{stream_conf_match.group(1)}/{stream_conf_match.group(2)}" if stream_conf_match else None,
            'swap_count': int(swap_match.group(1)) if swap_match else None,
            'swap_frac': float(swap_frac_match.group(1)) / 100 if swap_frac_match else None,
            'recency': float(recency_match.group(1)) if recency_match else None,
            'cue_noise': float(noise_match.group(1)) if noise_match else None,
            'acc_A': float(a_match.group(1)) / 100 if a_match else None,
            'acc_B': float(b_match.group(1)) / 100 if b_match else None,
            'done': ep_match and ep_match.group(1) == ep_match.group(2) if ep_match else False,
        }
        results.append(r)

    return results


def print_log_summary(results):
    """Print formatted summary from parse_lsel_from_logs output."""
    if not results:
        print("No results found.")
        return

    # Separate proanti and temporal
    pa = [r for r in results if r['log_name'].startswith('pa_')]
    t = [r for r in results if r['log_name'].startswith('t_')]

    if pa:
        print("\n=== PROANTI (Dual-Stream Selective Attention) ===")
        print(f"{'Name':<20} {'ep':>5} {'val%':>6} {'early':>6} {'late':>6} {'cflate':>6} "
              f"{'A%':>6} {'B%':>6} {'strconf':>10} {'noise':>5} {'done':>4}")
        print("-" * 95)
        for r in pa:
            n = r.get('cue_noise')
            print(f"{r['log_name']:<20} "
                  f"{r['epoch'] or '-':>5} "
                  f"{r['overall']*100 if r['overall'] else 0:>5.1f}% "
                  f"{r['early_acc']*100 if r['early_acc'] else 0:>5.1f}% "
                  f"{r['late_acc']*100 if r['late_acc'] else 0:>5.1f}% "
                  f"{r['conflict_late']*100 if r['conflict_late'] else 0:>5.1f}% "
                  f"{r['acc_A']*100 if r['acc_A'] else 0:>5.1f}% "
                  f"{r['acc_B']*100 if r['acc_B'] else 0:>5.1f}% "
                  f"{r['stream_conf'] or '-':>10} "
                  f"{n if n is not None else '-':>5} "
                  f"{'Y' if r['done'] else 'N':>4}")

    if t:
        print("\n=== TEMPORAL (Late-Selection Evidence Filter) ===")
        print(f"{'Name':<20} {'ep':>5} {'val%':>6} {'early':>6} {'late':>6} {'cflate':>6} "
              f"{'swap%':>6} {'recency':>7} {'done':>4}")
        print("-" * 80)
        for r in t:
            print(f"{r['log_name']:<20} "
                  f"{r['epoch'] or '-':>5} "
                  f"{r['overall']*100 if r['overall'] else 0:>5.1f}% "
                  f"{r['early_acc']*100 if r['early_acc'] else 0:>5.1f}% "
                  f"{r['late_acc']*100 if r['late_acc'] else 0:>5.1f}% "
                  f"{r['conflict_late']*100 if r['conflict_late'] else 0:>5.1f}% "
                  f"{r['swap_frac']*100 if r['swap_frac'] is not None else 0:>5.1f}% "
                  f"{r['recency'] if r['recency'] is not None else '-':>7} "
                  f"{'Y' if r['done'] else 'N':>4}")


# ============================================================================
# CONVERGENCE CURVE ANALYSIS — For L-gating speedup figures
# ============================================================================

def parse_sweep_logs(sweep_dir):
    """Parse all .log files in a sweep directory, extract per-epoch accuracy.

    Args:
        sweep_dir: Path to sweep output directory containing .log files

    Returns:
        list of dicts with keys: name, n_epochs, epochs (list of per-epoch dicts),
        best_combined, best_hl, best_rdm
    """
    import re
    sweep_dir = Path(sweep_dir)
    runs = []
    for logf in sorted(sweep_dir.glob('*.log')):
        epochs = []
        for line in open(logf):
            m = re.search(
                r'Epoch\s+(\d+)/(\d+)\s+\|\s+HL:\s+([\d.]+)%\s+\|\s+RDM:\s+([\d.]+)%',
                line
            )
            if m:
                ep, total = int(m.group(1)), int(m.group(2))
                hl, rdm = float(m.group(3)), float(m.group(4))
                epochs.append({
                    'epoch': ep, 'total_epochs': total,
                    'HL_acc': hl, 'RDM_acc': rdm,
                    'combined': (hl + rdm) / 2
                })
        if epochs:
            runs.append({
                'name': logf.stem,
                'sweep_dir': sweep_dir.name,
                'n_epochs': len(epochs),
                'epochs': epochs,
                'best_combined': max(e['combined'] for e in epochs),
                'best_hl': max(e['HL_acc'] for e in epochs),
                'best_rdm': max(e['RDM_acc'] for e in epochs),
            })
    return runs


def epoch_to_threshold(epochs_data, threshold):
    """Return first epoch where combined accuracy >= threshold, or None."""
    for e in epochs_data:
        if e['combined'] >= threshold:
            return e['epoch']
    return None


def print_convergence_table(all_runs, thresholds=None):
    """Print formatted table of convergence speed across runs.

    Args:
        all_runs: list of dicts from parse_sweep_logs
        thresholds: list of accuracy thresholds to check (default: [60,70,80,90,95])
    """
    if thresholds is None:
        thresholds = [60, 70, 80, 90, 95]

    print("\n" + "=" * 100)
    print("CONVERGENCE SPEED: First epoch reaching each combined accuracy threshold")
    print("=" * 100)
    header = f"{'Run':<35s} {'Best%':>6s}"
    for t in thresholds:
        header += f"  {'->'+str(t)+'%':>7s}"
    print(header)
    print("-" * 100)

    by_sweep = {}
    for r in all_runs:
        by_sweep.setdefault(r.get('sweep_dir', ''), []).append(r)

    for sweep_name in sorted(by_sweep):
        if sweep_name:
            print(f"\n  [{sweep_name}]")
        for run in sorted(by_sweep[sweep_name], key=lambda x: x['name']):
            best = run['best_combined']
            row = f"  {run['name']:<33s} {best:>5.1f}%"
            for t in thresholds:
                ep = epoch_to_threshold(run['epochs'], t)
                row += f"  {str(ep) if ep else '-':>7s}"
            print(row)


def compute_speedup(all_runs, threshold=90):
    """Compute L-gating convergence speedup over baseline at given threshold.

    Returns:
        dict with baseline_epochs, zhang_epochs, avg_speedup, best_speedup
    """
    baselines = [r for r in all_runs if 'base' in r['name'].lower()]
    zhangs = [r for r in all_runs if 'zhang' in r['name'].lower()]

    base_epochs = []
    for r in baselines:
        ep = epoch_to_threshold(r['epochs'], threshold)
        if ep:
            base_epochs.append({'name': r['name'], 'epoch': ep})

    zhang_epochs = []
    for r in zhangs:
        ep = epoch_to_threshold(r['epochs'], threshold)
        if ep:
            zhang_epochs.append({'name': r['name'], 'epoch': ep})

    result = {
        'threshold': threshold,
        'baseline_runs': base_epochs,
        'zhang_runs': zhang_epochs,
        'baseline_avg': None, 'zhang_avg': None,
        'avg_speedup': None, 'best_speedup': None,
    }
    if base_epochs and zhang_epochs:
        b_avg = sum(e['epoch'] for e in base_epochs) / len(base_epochs)
        z_avg = sum(e['epoch'] for e in zhang_epochs) / len(zhang_epochs)
        result['baseline_avg'] = b_avg
        result['zhang_avg'] = z_avg
        result['avg_speedup'] = b_avg / z_avg if z_avg > 0 else None
        result['best_speedup'] = (
            max(e['epoch'] for e in base_epochs) /
            min(e['epoch'] for e in zhang_epochs)
        )
    return result


def save_convergence_figure_data(all_runs, output_path):
    """Save structured JSON for matplotlib convergence curve figures."""
    import re, json
    figure_data = {'runs': [], 'summary': {
        'n_baseline': sum(1 for r in all_runs if 'base' in r['name'].lower()),
        'n_zhang': sum(1 for r in all_runs if 'zhang' in r['name'].lower()),
        'total_runs': len(all_runs),
    }}
    for r in all_runs:
        is_baseline = 'base' in r['name'].lower()
        config = {'raw_name': r['name']}
        m = re.search(r'gmax(\d+)', r['name'])
        if m:
            config['l_gain_max'] = int(m.group(1))
        m = re.search(r'glr(\d+)', r['name'])
        if m:
            config['gating_lr_multiplier'] = int(m.group(1))
        if 'n128' in r['name']:
            config['n_rnn'] = 128
        m = re.search(r'u(\d+)', r['name'])
        if m:
            config['cue_uncertainty'] = int(m.group(1)) / 10.0
        figure_data['runs'].append({
            'name': r['name'],
            'condition': 'baseline' if is_baseline else 'zhang_l_gating',
            'config': config,
            'sweep': r.get('sweep_dir', ''),
            'best_combined': r['best_combined'],
            'convergence_curve': [
                {'epoch': e['epoch'], 'HL': e['HL_acc'], 'RDM': e['RDM_acc'],
                 'combined': e['combined']}
                for e in r['epochs']
            ]
        })
    with open(output_path, 'w') as f:
        json.dump(figure_data, f, indent=2)
    print(f"[SAVED] Figure data: {output_path} ({len(figure_data['runs'])} runs)")
