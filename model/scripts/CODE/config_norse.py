"""
Norse Spiking Neural Network Configuration
Combines paper specifications + srnn-2afc proven Norse optimizations

Based on:
1. Mante et al. (2013) paper specifications
2. srnn-2afc working Norse hyperparameters
3. Bug fixes #4-7 from two_agent_findings.md
"""

import torch

# ==============================================================================
# TRAINING HYPERPARAMETERS
# ==============================================================================

# From srnn-2afc (proven to work for Norse)
LEARNING_RATE_STAGE1 = 3e-4  # Higher than paper's 5e-4, but proven for spiking
LEARNING_RATE_STAGE2 = 1e-4  # For context switching with frozen recurrent

# From paper
BATCH_SIZE = 64
TARGET_ACCURACY_STAGE1 = 0.98  # Base training convergence criterion
TARGET_ACCURACY_STAGE2 = 1.00  # Context switching target

# From srnn-2afc (critical for gradient stability)
GRAD_CLIP = 1.5  # Higher than previous 1.0, allows more signal through
CLIP_GRADIENTS = True  # Set to False to disable clipping

# Optimizer (using Adam, not AdamW for Norse) - IMPLEMENTED in train.py
OPTIMIZER = 'adam'  # ✅ Fixed: train.py now uses Adam (was AdamW)

# From paper: Regularization
WEIGHT_DECAY = 0.0  # Not used (Adam has no weight_decay parameter)
L2_WEIGHT_REG = 0.0  # Not used (would conflict with srnn-2afc approach)
L2_FIRING_RATE_REG = 1e-9  # ✅ IMPLEMENTED: Matches srnn-2afc exactly (was 0.1)

# Training schedule
EPOCHS = 100
BATCHES_PER_EPOCH = 100  # Match SRNN-2AFC (was 200 - 2× more batches)
LOG_INTERVAL = 50

# ==============================================================================
# NETWORK ARCHITECTURE
# ==============================================================================

# From paper: 256 total units
N_PFC = 256  # Total units (PFC portion)
N_MD = 30  # MD thalamus units (for single context, use 30; dual context may need more)
N_INPUT = 72  # Input dimensions (6 for HL_task, 72 for RDM_task)
N_OUTPUT = 4  # 4-alternative forced choice

# E/I ratio (from srnn-2afc)
DALE = True
EI_RATIO = 0.8  # 80% excitatory, 20% inhibitory

# ==============================================================================
# NORSE LIF PARAMETERS
# ==============================================================================

# Time constants (from srnn-2afc, optimized for Norse)
DT = 0.002  # 2ms timestep (matches srnn-2afc)
TAU_MEM = 20 * 1e-3  # 20ms membrane time constant
TAU_SYN_EX = 35 * 1e-3  # 35ms excitatory synaptic time constant (srnn-2afc uses 20-35ms)
TAU_SYN_IH = 40 * 1e-3  # 40ms inhibitory synaptic time constant (srnn-2afc uses 40-50ms)
TAU_ADAPTATION = 400 * 1e-3  # 400ms adaptation time constant (for ALIF neurons)

# Neuron parameters (from srnn-2afc)
V_LEAK = -65.0 * 1e-3  # -65mV leak potential
V_TH = -50.0 * 1e-3  # -50mV spike threshold
V_RESET = -65.0 * 1e-3  # -65mV reset potential
R = 10 * 1e-3  # 10mOhm membrane resistance

# Refractory period (from srnn-2afc)
RHO_RESET = 3.0  # 3 timesteps refractory period (6ms at 2ms/step)

# Spike-frequency adaptation (from srnn-2afc)
BETA_SFA = 1.6  # Adaptation strength
SFA_RATIO = 0.25  # 25% of excitatory neurons have adaptation (srnn-2afc default)

# Weight initialization scaling (from srnn-2afc)
RHO = 1.5  # Recurrent weight scaling constant

# Baseline current (CRITICAL for Norse stability - from srnn-2afc)
CURRENT_BASE_SCALE = 0.041  # Scale for baseline current initialization
CURRENT_BASE_LOWER = 1.8  # Lower threshold for baseline current
CURRENT_BASE_UPPER = 2.4  # Upper threshold for baseline current
CURRENT_BASE_MU = 2.0  # Mean for baseline current (normal distribution)
CURRENT_BASE_SIGMA = 0.1  # Std for baseline current (normal distribution)

# Noise parameters (from srnn-2afc)
RAND_CURRENT_STD = 0.002  # Std for white noise in current
RAND_VOLTAGE_STD = 0.004  # Std for white noise in voltage
RAND_WALK_ALPHA = 1.0  # Updating constant for random walk noise

# Surrogate gradient (from srnn-2afc)
SG_METHOD = "super"  # SuperSpike surrogate gradient
# Formula: 1/(alpha*|u|+1)². Peak=1.0, alpha controls width. Norse default=100.
# BUG FIX (Mar 2 2026): Old formula alpha/(alpha+|u|)² had peak=1/alpha → LSM behavior.
ALPHA_SG = 100.0  # Norse default. srnn-2afc uses 1000 (fine with correct formula).

# ==============================================================================
# TASK PARAMETERS
# ==============================================================================

# Trial timing (from paper + srnn-2afc)
FIXATION = 0.2  # 200ms fixation
CUEING = 0.1  # 100ms cueing (srnn-2afc uses shorter cue than paper)
CUEING_DELAY = 0.4  # 400ms delay after cue (working memory period)
STIMULUS = 0.1  # 100ms stimulus
DECISION = 0.0  # No extra decision time (srnn-2afc default)

# Total trial duration: 200 + 100 + 400 + 100 = 800ms (400 timesteps at 2ms)

# Context alternation
ALTERNATE_CONTEXTS = True  # Interleave HL_task ↔ RDM_task
CONTEXT_BALANCE = 0.5  # 50/50 split between contexts

# Bug fixes from two_agent_findings.md
RESPONSE_START = 92  # Bug #4: Correct response frame index
DELAY_START = 42  # For context detection (cue period)
DELAY_END = 82  # Bug #7: Correct delay period end

# ==============================================================================
# TWO-STAGE TRAINING PROTOCOL (from paper)
# ==============================================================================

# Stage 1: Base training (all weights trainable)
STAGE1_MAX_STEPS = 10000  # Train until convergence or max steps
STAGE1_PATIENCE = 20  # Early stopping patience (epochs)

# Stage 2: Context switching (freeze PFC recurrent, train thalamocortical only)
STAGE2_FREEZE_RECURRENT = True  # Freeze h2h weights (paper protocol)
STAGE2_MAX_STEPS = 5000  # Fine-tuning steps
STAGE2_LR_ANNEAL = True  # Reduce learning rate from stage 1

# ==============================================================================
# LOGGING AND CHECKPOINTING
# ==============================================================================

LOG_DIR = 'logs/norse_paper_protocol'
SAVE_INTERVAL = 5  # Save checkpoint every N epochs
SAVE_BEST_ONLY = True  # Only save if accuracy improves
PLOT_INTERVAL = 10  # Generate diagnostic plots every N epochs

# ==============================================================================
# DEVICE CONFIGURATION
# ==============================================================================

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
SEED = 42  # For reproducibility

# ==============================================================================
# DECODER ARCHITECTURE
# ==============================================================================

# Gated decoder (from Phase 2 success)
USE_GATED_DECODER = True  # If False, uses simple linear decoder
RULE_CLASSIFIER_HIDDEN = 64  # Hidden units in rule classifier
N_CONTEXTS = 2  # Number of contexts (HL_task, RDM_task)

# Loss function - IMPLEMENTED in train.py
LOSS_FUNCTION = 'MSE'  # ✅ Fixed: Uses MSE on K-frame aggregation (matches srnn-2afc)
LOSS_FRAMES = 5  # ✅ IMPLEMENTED: K=5 frames aggregated before MSE loss

# ==============================================================================
# VALIDATION
# ==============================================================================

VAL_EVERY = 100  # Validate every N training steps
VAL_BATCHES = 10  # Number of validation batches
TEST_BATCHES = 20  # Number of test batches for final evaluation

# ==============================================================================
# DEBUG AND DIAGNOSTICS
# ==============================================================================

DEBUG = False  # Enable verbose logging
TRACK_GRADIENTS = True  # Log gradient norms per layer
TRACK_FIRING_RATES = True  # Log firing rates (E/I/MD)
TRACK_WEIGHT_NORMS = True  # Monitor weight matrix norms

# Gradient explosion detection
GRAD_EXPLOSION_THRESHOLD = 100.0  # If grad norm > this, flag warning
WEIGHT_EXPLOSION_THRESHOLD = 10.0  # If weight norm grows > this, flag warning

# ==============================================================================
# SRNN-2AFC COMPATIBILITY SETTINGS
# ==============================================================================

# These match srnn-2afc exactly for reference
SRNN_2AFC_SETTINGS = {
    'hidden_size': 500,  # srnn-2afc uses 500 (we use 256 + 30 = 286)
    'learning_rate': 3e-4,  # Matches LEARNING_RATE_STAGE1
    'grad_clip_value': 1.5,  # Matches GRAD_CLIP
    'batch_size': 64,  # Matches BATCH_SIZE
    'beta': 1.6,  # Matches BETA_SFA
    'sfa_ratio': 0.25,  # Matches SFA_RATIO
    'alpha': 100.0,  # Matches ALPHA_SG (fixed Mar 2 2026)
    'l2_reg': False,  # srnn-2afc doesn't use L2 weight reg (we do, from paper)
    'fr_reg': True,  # srnn-2afc uses firing rate regularization (1e-9)
    'fr_reg_value': 1e-9,  # Much smaller than our 0.1 (paper value)
}

# Note: Our config differs from srnn-2afc in:
# - Network size (286 total vs 500)
# - Weight decay (0.1 vs none) - from paper
# - Firing rate reg scale (0.1 vs 1e-9) - from paper
# - Task structure (4AFC with cue/delay vs 2AFC)

# ==============================================================================
# SUMMARY
# ==============================================================================

def print_config():
    """Print configuration summary"""
    print("=" * 80)
    print("NORSE SPIKING NEURAL NETWORK CONFIGURATION")
    print("=" * 80)
    print(f"\nTraining:")
    print(f"  Learning Rate (Stage 1): {LEARNING_RATE_STAGE1}")
    print(f"  Learning Rate (Stage 2): {LEARNING_RATE_STAGE2}")
    print(f"  Batch Size: {BATCH_SIZE}")
    print(f"  Gradient Clip: {GRAD_CLIP}")
    print(f"  Weight Decay: {WEIGHT_DECAY}")
    print(f"  L2 Weight Reg: {L2_WEIGHT_REG}")
    print(f"  L2 Firing Rate Reg: {L2_FIRING_RATE_REG}")

    print(f"\nArchitecture:")
    print(f"  PFC Units: {N_PFC}")
    print(f"  MD Units: {N_MD}")
    print(f"  Total Hidden: {N_PFC + N_MD}")
    print(f"  E/I Ratio: {EI_RATIO} (Dale: {DALE})")
    print(f"  Gated Decoder: {USE_GATED_DECODER}")

    print(f"\nNorse LIF Parameters:")
    print(f"  dt: {DT * 1000:.1f}ms")
    print(f"  tau_mem: {TAU_MEM * 1000:.1f}ms")
    print(f"  V_th: {V_TH * 1000:.1f}mV")
    print(f"  SFA beta: {BETA_SFA} (ratio: {SFA_RATIO})")
    print(f"  Alpha (surrogate): {ALPHA_SG}")

    print(f"\nTask:")
    print(f"  Trial duration: {(FIXATION + CUEING + CUEING_DELAY + STIMULUS + DECISION) * 1000:.0f}ms")
    print(f"  Alternate contexts: {ALTERNATE_CONTEXTS}")
    print(f"  Contexts: HL_task ↔ RDM_task")

    print(f"\nDevice: {DEVICE}")
    print(f"Seed: {SEED}")
    print("=" * 80)

if __name__ == '__main__':
    print_config()
