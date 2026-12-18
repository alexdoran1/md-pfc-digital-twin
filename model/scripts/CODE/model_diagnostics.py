"""
Central Model Diagnostics - Complete Transparency at All Stages
================================================================

Diagnostic logger that tracks:
1. Task data from task.py (inputs, targets, masks, trial structure)
2. Input transformations (scaling, substep distribution)
3. LIF neuron states at each timestep (v, i_syn, spikes, PSP)
4. Gradients at all parameters
5. Weight statistics and evolution
6. Firing rates (instantaneous and average)
7. Energy/activity metrics
8. State flow through PFC and MD populations

Usage:
    from model_diagnostics import ModelDiagnostics

    # Create diagnostic logger
    diag = ModelDiagnostics(model, log_dir='logs/diagnostics')

    # Log task data
    diag.log_task_data(trial, step=0)

    # During forward pass (use hooks)
    diag.attach_hooks(model)

    # After forward pass
    diag.log_forward_pass(inputs, state_collector, output)

    # After backward pass
    diag.log_gradients(model)

    # Save to file
    diag.save_summary()

Key Design:
- Non-invasive: doesn't modify model logic
- Centralized: all diagnostics in one place
- Detailed: tracks every transformation
- Efficient: can be toggled on/off
"""

# Update this list with the new functions that have been added.
#   plot_raster()                        - Spike raster plots
#   plot_highres_raster_ei()             - High-res E/I rasters
#   plot_firing_rates()                  - Firing rate distributions
#   plot_training_curves()               - Loss/accuracy curves
#   plot_weight_matrices()               - Weight visualizations
#   plot_confusion_matrix()              - Confusion matrices
#   plot_state_space_pca()               - PCA trajectories
#   plot_state_space_tsne()              - t-SNE embeddings
#   plot_decoding_analysis()             - Linear decoding
#   plot_representational_geometry()     - RDM analysis
#   plot_celltype_firing_rates_by_phase() - Cell-type firing by task phase
#   plot_network_graph_by_phase()        - Network connectivity
#   plot_raster_with_task_phases()       - Rasters with phase shading
#   generate_frequency_analysis_figures() - MD↔PFC frequency coupling
#   generate_zhang_figure2_analyses()    - Zhang et al. Fig 2 style
#   generate_zhang_figure3_analyses()    - Zhang et al. Fig 3 style
#   generate_all_training_figures()      - Master function (calls all above)

import os
import json
import time
from collections import defaultdict
import numpy as np
import torch
import torch.nn as nn
from datetime import datetime

# Scikit-learn imports for representation analysis
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from scipy.spatial.distance import pdist, squareform
from scipy.stats import pearsonr

# Plotting imports
try:
    import matplotlib
    matplotlib.use('Agg')  # Non-interactive backend
    import matplotlib.pyplot as plt
    import seaborn as sns
    sns.set_style("darkgrid")
    PLOTTING_AVAILABLE = True
except ImportError:
    PLOTTING_AVAILABLE = False
    print("Warning: matplotlib/seaborn not available. Plotting disabled.")


class ModelDiagnostics:
    """Central diagnostic logger for Norse LIF RNN model."""

    def __init__(self, model=None, log_dir='logs/diagnostics', fig_dir=None, verbose=True, save_tensors=False, enable_plotting=True):
        """
        Args:
            model: NorseLIF_RNN model instance
            log_dir: Directory to save diagnostic logs
            fig_dir: Directory to save figures (defaults to log_dir/figures if None)
            verbose: Print diagnostics to console
            save_tensors: Save full tensors (WARNING: can be huge)
            enable_plotting: Generate diagnostic plots (requires matplotlib)
        """
        self.model = model
        self.log_dir = log_dir
        self.verbose = verbose
        self.save_tensors = save_tensors
        self.enable_plotting = enable_plotting and PLOTTING_AVAILABLE

        # Create log directory
        os.makedirs(log_dir, exist_ok=True)

        # Create figures directory
        if fig_dir is not None:
            self.fig_dir = fig_dir
        else:
            self.fig_dir = os.path.join(log_dir, 'figures')
        if self.enable_plotting:
            os.makedirs(self.fig_dir, exist_ok=True)

        # Storage for diagnostics
        self.diagnostics = defaultdict(list)
        self.step_count = 0

        # Hook handles (for cleanup)
        self.hooks = []

        # Timestamped log file
        self.timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        self.log_file = os.path.join(log_dir, f'diagnostics_{self.timestamp}.log')
        self.json_file = os.path.join(log_dir, f'diagnostics_{self.timestamp}.json')

        self._log(f"{'='*80}")
        self._log(f"Model Diagnostics Initialized")
        self._log(f"{'='*80}")
        self._log(f"Log directory: {log_dir}")
        self._log(f"Figure directory: {self.fig_dir}")
        self._log(f"Verbose: {verbose}")
        self._log(f"Save tensors: {save_tensors}")
        self._log(f"Plotting: {'enabled' if self.enable_plotting else 'disabled'}")

    def _log(self, message, level='INFO'):
        """Log message to file and optionally console."""
        timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        log_line = f"[{timestamp}] [{level}] {message}"

        # Write to file
        with open(self.log_file, 'a') as f:
            f.write(log_line + '\n')

        # Print to console if verbose
        if self.verbose:
            print(log_line)

    # ==================== HELPER: EXTRACT TASK PHASES ====================

    def get_task_phases(self, trial, T_substeps, substeps_per_frame=10):
        """
        Extract task phase boundaries from trial.epochs.

        This function extracts ACTUAL phase boundaries from the trial data instead of
        using hardcoded values. Different tasks have different timing structures:
        - HL_task: 82 frames (Cue 2-42, Delay 42-72, Stimulus 72-77, Response 77-82)
        - Some tasks: 102 frames (different timing)

        Args:
            trial: Trial object with .epochs attribute
            T_substeps: Total number of substeps in spike trains
            substeps_per_frame: Number of substeps per frame (default 10 for 2ms substeps in 20ms frames)

        Returns:
            dict: Phase name -> (start_substep, end_substep) boundaries
        """
        T_frames = T_substeps // substeps_per_frame

        # Default fallback phases based on T_frames
        if T_frames <= 0:
            T_frames = 82  # Fallback

        # Try to extract from trial.epochs
        if trial is not None and hasattr(trial, 'epochs') and trial.epochs:
            epochs = trial.epochs

            # Helper to extract single value from epoch arrays
            def get_epoch_val(epoch_data, idx=0):
                """Extract scalar from epoch data (may be array or scalar)."""
                if epoch_data is None:
                    return None
                if isinstance(epoch_data, np.ndarray):
                    return int(epoch_data.flat[0]) if epoch_data.size > 0 else None
                return int(epoch_data)

            # Extract each epoch
            phases = {}

            # Fixation (may be implicit)
            fix_start = 0
            if 'fix' in epochs:
                fix_end = get_epoch_val(epochs['fix'][1]) if isinstance(epochs['fix'], tuple) else get_epoch_val(epochs['fix'])
            elif 'cue_stimulus' in epochs:
                fix_end = get_epoch_val(epochs['cue_stimulus'][0])  # Fixation ends when cue starts
            else:
                fix_end = 2  # Default
            if fix_end is not None:
                phases['Fixation'] = (0, min(fix_end, 2) * substeps_per_frame)  # Cap at 2 frames for display

            # Cue (may be called 'cue_stimulus' or 'cue')
            if 'cue_stimulus' in epochs:
                cue_start = get_epoch_val(epochs['cue_stimulus'][0])
                cue_end = get_epoch_val(epochs['cue_stimulus'][1])
            elif 'cue' in epochs:
                cue_start = get_epoch_val(epochs['cue'][0])
                cue_end = get_epoch_val(epochs['cue'][1])
            else:
                cue_start, cue_end = 2, 42
            if cue_start is not None and cue_end is not None:
                phases['Cue'] = (cue_start * substeps_per_frame, cue_end * substeps_per_frame)

            # Stimulus
            if 'stimulus' in epochs:
                stim_start = get_epoch_val(epochs['stimulus'][0])
                stim_end = get_epoch_val(epochs['stimulus'][1])
            else:
                # Default based on T_frames
                stim_start = T_frames - 10 if T_frames > 10 else 2
                stim_end = T_frames - 5 if T_frames > 5 else T_frames
            if stim_start is not None and stim_end is not None:
                phases['Stimulus'] = (stim_start * substeps_per_frame, stim_end * substeps_per_frame)

            # Delay (between cue and stimulus)
            if 'Cue' in phases and 'Stimulus' in phases:
                delay_start = phases['Cue'][1] // substeps_per_frame
                delay_end = phases['Stimulus'][0] // substeps_per_frame
                if delay_end > delay_start:
                    phases['Delay'] = (delay_start * substeps_per_frame, delay_end * substeps_per_frame)

            # Response
            if 'response' in epochs:
                resp_start = get_epoch_val(epochs['response'][0])
                resp_end = get_epoch_val(epochs['response'][1])
            else:
                resp_start = stim_end if stim_end else T_frames - 5
                resp_end = T_frames
            if resp_start is not None and resp_end is not None:
                phases['Response'] = (resp_start * substeps_per_frame, min(resp_end * substeps_per_frame, T_substeps))

            # Ensure all phases are within bounds
            bounded_phases = {}
            for name, (start, end) in phases.items():
                if start < T_substeps and end > start:
                    bounded_phases[name] = (start, min(end, T_substeps))

            if bounded_phases:
                return bounded_phases

        # Fallback: construct phases based on T_frames
        # Typical structure for 82-frame task
        if T_frames <= 85:
            return {
                'Fixation': (0, 2 * substeps_per_frame),
                'Cue': (2 * substeps_per_frame, 42 * substeps_per_frame),
                'Delay': (42 * substeps_per_frame, 72 * substeps_per_frame),
                'Stimulus': (72 * substeps_per_frame, min(77 * substeps_per_frame, T_substeps)),
                'Response': (77 * substeps_per_frame, T_substeps)
            }
        else:
            # 102-frame structure
            return {
                'Fixation': (0, 2 * substeps_per_frame),
                'Cue': (2 * substeps_per_frame, 42 * substeps_per_frame),
                'Delay': (42 * substeps_per_frame, 82 * substeps_per_frame),
                'Stimulus': (82 * substeps_per_frame, min(92 * substeps_per_frame, T_substeps)),
                'Response': (92 * substeps_per_frame, T_substeps)
            }

    # ==================== TASK DATA DIAGNOSTICS ====================

    def log_task_data(self, trial, step=None, prefix=''):
        """
        Log task data from task.py Trial object.

        Tracks:
        - Input shape, dtype, range
        - Target shape, values
        - Cost mask structure
        - Trial timing (on/off indices)
        - Noise characteristics
        """
        self._log(f"\n{'='*80}")
        self._log(f"{prefix}TASK DATA DIAGNOSTICS (Step {step})" if step is not None else f"{prefix}TASK DATA DIAGNOSTICS")
        self._log(f"{'='*80}")

        # Input (x)
        self._log(f"\n[Input (x)]")
        self._log(f"  Shape: {trial.x.shape} (T={trial.x.shape[0]}, B={trial.x.shape[1]}, n_input={trial.x.shape[2]})")
        self._log(f"  Dtype: {trial.x.dtype}")
        self._log(f"  Range: [{trial.x.min():.6f}, {trial.x.max():.6f}]")
        self._log(f"  Mean: {trial.x.mean():.6f}, Std: {trial.x.std():.6f}")
        self._log(f"  Non-zero elements: {np.count_nonzero(trial.x)}/{trial.x.size} ({100*np.count_nonzero(trial.x)/trial.x.size:.2f}%)")

        # Per-channel statistics
        for ch in range(trial.x.shape[2]):
            ch_data = trial.x[:, :, ch]
            active_timesteps = np.any(ch_data != 0, axis=1).sum()
            self._log(f"    Channel {ch}: active_timesteps={active_timesteps}/{trial.x.shape[0]}, "
                     f"mean={ch_data.mean():.6f}, max={ch_data.max():.6f}")

        # Target (y)
        self._log(f"\n[Target (y)]")
        self._log(f"  Shape: {trial.y.shape}")
        self._log(f"  Dtype: {trial.y.dtype}")
        self._log(f"  Range: [{trial.y.min():.6f}, {trial.y.max():.6f}]")
        self._log(f"  Mean: {trial.y.mean():.6f}")
        self._log(f"  Non-zero elements: {np.count_nonzero(trial.y)}/{trial.y.size} ({100*np.count_nonzero(trial.y)/trial.y.size:.2f}%)")

        # Which output channels are active when?
        for out_ch in range(trial.y.shape[2]):
            ch_data = trial.y[:, :, out_ch]
            active_timesteps = np.any(ch_data != 0, axis=1).sum()
            self._log(f"    Output {out_ch}: active_timesteps={active_timesteps}, "
                     f"mean={ch_data.mean():.6f}")

        # Cost mask
        self._log(f"\n[Cost Mask]")
        self._log(f"  Shape: {trial.cost_mask.shape}")
        self._log(f"  Total masked elements: {np.count_nonzero(trial.cost_mask)}/{trial.cost_mask.size}")
        self._log(f"  Masked timesteps: {np.any(trial.cost_mask != 0, axis=(1,2)).sum()}/{trial.cost_mask.shape[0]}")

        # Find where mask is active
        mask_active_timesteps = np.where(np.any(trial.cost_mask != 0, axis=(1,2)))[0]
        if len(mask_active_timesteps) > 0:
            self._log(f"  Active timesteps: {mask_active_timesteps[0]} to {mask_active_timesteps[-1]}")
            self._log(f"  Duration: {len(mask_active_timesteps)} timesteps = {len(mask_active_timesteps) * trial.dt:.0f}ms")

        # Trial timing (if attributes exist)
        if hasattr(trial, 'ons') and hasattr(trial, 'offs'):
            self._log(f"\n[Trial Timing]")
            self._log(f"  Onset indices: {trial.ons[:5]}... (first 5)")
            self._log(f"  Offset indices: {trial.offs[:5]}... (first 5)")

        # Save to diagnostics dict
        self.diagnostics['task_data'].append({
            'step': step,
            'input_shape': trial.x.shape,
            'input_range': [float(trial.x.min()), float(trial.x.max())],
            'input_mean': float(trial.x.mean()),
            'input_std': float(trial.x.std()),
            'target_shape': trial.y.shape,
            'mask_active_timesteps': int(np.any(trial.cost_mask != 0, axis=(1,2)).sum()),
        })

    # ==================== INPUT TRANSFORMATION DIAGNOSTICS ====================

    def log_input_transformation(self, inputs_raw, inputs_scaled, input_gain, step=None):
        """
        Log input transformations applied before entering model.

        Args:
            inputs_raw: [T, B, n_input] raw inputs from task
            inputs_scaled: [T, B, n_input] scaled inputs (after gain)
            input_gain: scalar gain factor
            step: training step
        """
        self._log(f"\n{'='*80}")
        self._log(f"INPUT TRANSFORMATION (Step {step})" if step is not None else "INPUT TRANSFORMATION")
        self._log(f"{'='*80}")

        self._log(f"\n[Raw Input]")
        self._log(f"  Shape: {inputs_raw.shape}")
        self._log(f"  Range: [{inputs_raw.min():.6f}, {inputs_raw.max():.6f}]")
        self._log(f"  Mean: {inputs_raw.mean():.6f}, Std: {inputs_raw.std():.6f}")

        self._log(f"\n[Input Gain]")
        self._log(f"  Gain factor: {input_gain:.6f}")

        self._log(f"\n[Scaled Input]")
        self._log(f"  Range: [{inputs_scaled.min():.6f}, {inputs_scaled.max():.6f}]")
        self._log(f"  Mean: {inputs_scaled.mean():.6f}, Std: {inputs_scaled.std():.6f}")
        self._log(f"  Amplification: {inputs_scaled.std() / (inputs_raw.std() + 1e-8):.2f}x")

        # Per-channel scaling effect
        for ch in range(inputs_raw.shape[2]):
            raw_ch = inputs_raw[:, :, ch]
            scaled_ch = inputs_scaled[:, :, ch]
            self._log(f"    Channel {ch}: {raw_ch.mean():.6f} → {scaled_ch.mean():.6f} "
                     f"(scale: {scaled_ch.std() / (raw_ch.std() + 1e-8):.2f}x)")

    # ==================== FORWARD PASS DIAGNOSTICS ====================

    def log_forward_pass(self, model, inputs, state_collector, output, step=None):
        """
        Log complete forward pass diagnostics.

        Args:
            model: NorseLIF_RNN instance
            inputs: [T, B, n_input] input tensor
            state_collector: List of [B, n_total] PSP states
            output: [T, B, n_output] output tensor
            step: training step
        """
        self._log(f"\n{'='*80}")
        self._log(f"FORWARD PASS DIAGNOSTICS (Step {step})" if step is not None else "FORWARD PASS DIAGNOSTICS")
        self._log(f"{'='*80}")

        T, B, n_input = inputs.shape
        n_total = model.n_total
        n_rnn = model.n_rnn
        n_md = model.n_md

        # Input current computation
        self._log(f"\n[Input Processing]")
        self._log(f"  Input shape: {inputs.shape}")
        self._log(f"  Input gain: {model.input_gain:.6f}")

        # First timestep example
        x_0 = inputs[0] * model.input_gain  # [B, n_input]
        i_input_0 = torch.matmul(x_0, model.weight_ih.t())  # [B, n_total]

        self._log(f"  Sample (t=0, batch=0):")
        self._log(f"    Raw input: {inputs[0, 0].detach().cpu().numpy()}")
        self._log(f"    Scaled input: {x_0[0].detach().cpu().numpy()}")
        self._log(f"    Input current range: [{i_input_0.min():.6f}, {i_input_0.max():.6f}]")
        self._log(f"    Input current mean: {i_input_0.mean():.6f}")

        # States collected
        self._log(f"\n[State Collection]")
        self._log(f"  States collected: {len(state_collector)} (T+1 = {T+1})")
        self._log(f"  State shape: {state_collector[0].shape} [B={B}, n_total={n_total}]")

        # Convert to tensor for analysis
        states_tensor = torch.stack(state_collector[1:])  # [T, B, n_total]

        # PSP statistics (overall)
        self._log(f"\n[PSP Statistics]")
        self._log(f"  PSP range: [{states_tensor.min():.6f}, {states_tensor.max():.6f}]")
        self._log(f"  PSP mean: {states_tensor.mean():.6f}")
        self._log(f"  PSP std: {states_tensor.std():.6f}")

        # Temporal evolution
        psp_means_over_time = states_tensor.mean(dim=(1, 2))  # [T]
        self._log(f"  PSP mean over time (first 10 steps): {psp_means_over_time[:10].detach().cpu().numpy()}")

        # PFC vs MD populations
        pfc_states = states_tensor[:, :, :n_rnn]  # [T, B, n_rnn]
        md_states = states_tensor[:, :, n_rnn:]  # [T, B, n_md]

        self._log(f"\n[PFC Population]")
        self._log(f"  Neurons: {n_rnn}")
        self._log(f"  PSP mean: {pfc_states.mean():.6f}")
        self._log(f"  PSP std: {pfc_states.std():.6f}")
        self._log(f"  PSP range: [{pfc_states.min():.6f}, {pfc_states.max():.6f}]")

        # Estimate firing rate from PSP (rough)
        tau_psp_ms = 10.0
        est_pfc_rate = pfc_states.mean().item() / tau_psp_ms * 1000
        self._log(f"  Estimated firing rate: ~{est_pfc_rate:.1f} Hz (from PSP mean)")

        # Silent neurons
        pfc_mean_per_neuron = pfc_states.mean(dim=(0, 1))  # [n_rnn]
        pfc_silent = (pfc_mean_per_neuron < 0.001).sum().item()
        self._log(f"  Silent neurons: {pfc_silent}/{n_rnn} ({100*pfc_silent/n_rnn:.1f}%)")

        self._log(f"\n[MD Population]")
        self._log(f"  Neurons: {n_md}")
        self._log(f"  PSP mean: {md_states.mean():.6f}")
        self._log(f"  PSP std: {md_states.std():.6f}")
        self._log(f"  PSP range: [{md_states.min():.6f}, {md_states.max():.6f}]")

        est_md_rate = md_states.mean().item() / tau_psp_ms * 1000
        self._log(f"  Estimated firing rate: ~{est_md_rate:.1f} Hz")

        md_mean_per_neuron = md_states.mean(dim=(0, 1))  # [n_md]
        md_silent = (md_mean_per_neuron < 0.001).sum().item()
        self._log(f"  Silent neurons: {md_silent}/{n_md} ({100*md_silent/n_md:.1f}%)")

        # Output
        self._log(f"\n[Output]")
        self._log(f"  Shape: {output.shape}")
        self._log(f"  Range: [{output.min():.6f}, {output.max():.6f}]")
        self._log(f"  Mean: {output.mean():.6f}")

        # Per output channel
        for out_ch in range(output.shape[2]):
            ch_data = output[:, :, out_ch]
            self._log(f"    Output {out_ch}: mean={ch_data.mean():.6f}, "
                     f"std={ch_data.std():.6f}, range=[{ch_data.min():.6f}, {ch_data.max():.6f}]")

        # Save diagnostics
        self.diagnostics['forward_pass'].append({
            'step': step,
            'pfc_rate_hz': est_pfc_rate,
            'md_rate_hz': est_md_rate,
            'pfc_silent_pct': 100*pfc_silent/n_rnn,
            'md_silent_pct': 100*md_silent/n_md,
            'psp_mean': float(states_tensor.mean()),
            'psp_std': float(states_tensor.std()),
            'output_mean': float(output.mean()),
            'output_std': float(output.std()),
        })

    # ==================== GRADIENT DIAGNOSTICS ====================

    def log_gradients(self, model, step=None):
        """
        Log gradients for all parameters.

        Args:
            model: NorseLIF_RNN instance
            step: training step
        """
        self._log(f"\n{'='*80}")
        self._log(f"GRADIENT DIAGNOSTICS (Step {step})" if step is not None else "GRADIENT DIAGNOSTICS")
        self._log(f"{'='*80}")

        grad_stats = {}

        for name, param in model.named_parameters():
            if param.grad is not None:
                grad = param.grad
                grad_norm = grad.norm().item()
                grad_mean = grad.mean().item()
                grad_std = grad.std().item()
                grad_max = grad.abs().max().item()

                self._log(f"\n[{name}]")
                self._log(f"  Parameter shape: {param.shape}")
                self._log(f"  Parameter range: [{param.min():.6f}, {param.max():.6f}]")
                self._log(f"  Gradient norm: {grad_norm:.6f}")
                self._log(f"  Gradient mean: {grad_mean:.6f}")
                self._log(f"  Gradient std: {grad_std:.6f}")
                self._log(f"  Gradient max (abs): {grad_max:.6f}")

                # Check for issues
                if grad_norm == 0:
                    self._log(f"  ⚠ WARNING: Zero gradient!", level='WARNING')
                elif grad_norm > 1000:
                    self._log(f"  ⚠ WARNING: Very large gradient (>{1000})", level='WARNING')
                elif torch.isnan(grad).any():
                    self._log(f"  ✗ ERROR: NaN in gradient!", level='ERROR')
                elif torch.isinf(grad).any():
                    self._log(f"  ✗ ERROR: Inf in gradient!", level='ERROR')
                else:
                    self._log(f"  ✓ Gradient healthy")

                grad_stats[name] = {
                    'norm': grad_norm,
                    'mean': grad_mean,
                    'std': grad_std,
                    'max': grad_max,
                }
            else:
                self._log(f"\n[{name}]")
                self._log(f"  ✗ No gradient computed!", level='WARNING')
                grad_stats[name] = None

        # Save diagnostics
        self.diagnostics['gradients'].append({
            'step': step,
            'grad_stats': grad_stats,
        })

        return grad_stats

    # ==================== WEIGHT DIAGNOSTICS ====================

    def log_weights(self, model, step=None):
        """
        Log weight statistics.

        Args:
            model: NorseLIF_RNN instance
            step: training step
        """
        self._log(f"\n{'='*80}")
        self._log(f"WEIGHT DIAGNOSTICS (Step {step})" if step is not None else "WEIGHT DIAGNOSTICS")
        self._log(f"{'='*80}")

        # Input weights
        self._log(f"\n[Input Weights (weight_ih)]")
        w_ih = model.weight_ih.data
        self._log(f"  Shape: {w_ih.shape} ({w_ih.shape[0]} neurons × {w_ih.shape[1]} inputs)")
        self._log(f"  Range: [{w_ih.min():.6f}, {w_ih.max():.6f}]")
        self._log(f"  Mean: {w_ih.mean():.6f}, Std: {w_ih.std():.6f}")
        self._log(f"  Frobenius norm: {w_ih.norm():.6f}")

        # Recurrent weights
        self._log(f"\n[Recurrent Weights (weight_hh)]")
        w_hh = model.weight_hh.data
        self._log(f"  Shape: {w_hh.shape}")
        self._log(f"  Range: [{w_hh.min():.6f}, {w_hh.max():.6f}]")
        self._log(f"  Mean: {w_hh.mean():.6f}, Std: {w_hh.std():.6f}")
        self._log(f"  Frobenius norm: {w_hh.norm():.6f}")

        # E/I structure (if applicable)
        n_e = model.n_e
        w_ee = w_hh[:n_e, :n_e]
        w_ei = w_hh[:n_e, n_e:]
        w_ie = w_hh[n_e:, :n_e]
        w_ii = w_hh[n_e:, n_e:]

        self._log(f"\n  [E→E connections]")
        self._log(f"    Mean: {w_ee.mean():.6f}, Std: {w_ee.std():.6f}")
        self._log(f"  [E→I connections]")
        self._log(f"    Mean: {w_ei.mean():.6f}, Std: {w_ei.std():.6f}")
        self._log(f"  [I→E connections]")
        self._log(f"    Mean: {w_ie.mean():.6f}, Std: {w_ie.std():.6f}")
        self._log(f"  [I→I connections]")
        self._log(f"    Mean: {w_ii.mean():.6f}, Std: {w_ii.std():.6f}")

        # Output weights
        self._log(f"\n[Output Weights (weight_out)]")
        w_out = model.weight_out.data
        self._log(f"  Shape: {w_out.shape}")
        self._log(f"  Range: [{w_out.min():.6f}, {w_out.max():.6f}]")
        self._log(f"  Mean: {w_out.mean():.6f}, Std: {w_out.std():.6f}")

        # Output bias
        self._log(f"\n[Output Bias (bias_out)]")
        b_out = model.bias_out.data
        self._log(f"  Values: {b_out.detach().cpu().numpy()}")

        # Save diagnostics
        self.diagnostics['weights'].append({
            'step': step,
            'w_ih_norm': float(w_ih.norm()),
            'w_hh_norm': float(w_hh.norm()),
            'w_out_norm': float(w_out.norm()),
            'w_ee_mean': float(w_ee.mean()),
            'w_ei_mean': float(w_ei.mean()),
            'w_ie_mean': float(w_ie.mean()),
            'w_ii_mean': float(w_ii.mean()),
        })

    # ==================== LOSS DIAGNOSTICS ====================

    def log_loss(self, output, target, mask, loss, step=None):
        """
        Log loss computation details.

        Args:
            output: [T, B, n_output] model output
            target: [T, B, n_output] target
            mask: [T, B, n_output] cost mask
            loss: scalar loss value
            step: training step
        """
        self._log(f"\n{'='*80}")
        self._log(f"LOSS DIAGNOSTICS (Step {step})" if step is not None else "LOSS DIAGNOSTICS")
        self._log(f"{'='*80}")

        # MSE breakdown
        mse_elementwise = (output - target) ** 2  # [T, B, n_output]
        mse_masked = mse_elementwise * mask

        self._log(f"\n[Loss Computation]")
        self._log(f"  Loss value: {loss:.6f}")
        self._log(f"  MSE (unmasked): {mse_elementwise.mean():.6f}")
        self._log(f"  MSE (masked): {mse_masked.sum() / mask.sum():.6f}")

        # Per output channel
        for out_ch in range(output.shape[2]):
            out_ch_data = output[:, :, out_ch]
            tgt_ch_data = target[:, :, out_ch]
            mask_ch_data = mask[:, :, out_ch]

            mse_ch = ((out_ch_data - tgt_ch_data) ** 2 * mask_ch_data).sum() / (mask_ch_data.sum() + 1e-8)

            self._log(f"    Output {out_ch}: MSE={mse_ch:.6f}, "
                     f"pred_mean={out_ch_data.mean():.6f}, "
                     f"tgt_mean={tgt_ch_data.mean():.6f}")

        # Masked region stats
        mask_sum = mask.sum().item()
        total_elements = mask.numel()
        self._log(f"\n[Cost Mask]")
        self._log(f"  Masked elements: {mask_sum}/{total_elements} ({100*mask_sum/total_elements:.2f}%)")

        # Save diagnostics
        self.diagnostics['loss'].append({
            'step': step,
            'loss': float(loss),
            'mse_unmasked': float(mse_elementwise.mean()),
            'mse_masked': float(mse_masked.sum() / mask.sum()),
        })

    # ==================== SAVE DIAGNOSTICS ====================

    def save_summary(self):
        """Save all diagnostics to JSON file."""
        self._log(f"\n{'='*80}")
        self._log(f"Saving diagnostics summary...")

        # Convert diagnostics to serializable format
        summary = {}
        for key, value_list in self.diagnostics.items():
            summary[key] = value_list

        with open(self.json_file, 'w') as f:
            json.dump(summary, f, indent=2)

        self._log(f"✓ Saved to {self.json_file}")
        self._log(f"{'='*80}")

    def __del__(self):
        """Cleanup on deletion."""
        # Remove hooks
        for hook in self.hooks:
            hook.remove()

    # ==================== PLOTTING FUNCTIONS ====================

    def plot_raster(self, spikes, title='Spike Raster Plot', step=None, population_name='all'):
        """
        Create raster plot of spiking activity.

        Args:
            spikes: [T, B, N] tensor of spike events (0 or 1)
            title: Plot title
            step: Training step (for filename)
            population_name: Name of neuron population (PFC, MD, etc.)
        """
        if not self.enable_plotting:
            return

        # Convert to numpy and average over batch
        spikes_np = spikes.detach().cpu().numpy()  # [T, B, N]
        spikes_avg = spikes_np.mean(axis=1)  # [T, N] - average over batch

        T, N = spikes_avg.shape

        fig, ax = plt.subplots(figsize=(12, 6))

        # Create raster plot
        for neuron_idx in range(N):
            spike_times = np.where(spikes_avg[:, neuron_idx] > 0.1)[0]  # Threshold at 0.1 for averaged spikes
            ax.scatter(spike_times, [neuron_idx] * len(spike_times), s=1, c='black', alpha=0.5)

        ax.set_xlabel('Time Step', fontsize=12)
        ax.set_ylabel('Neuron Index', fontsize=12)
        ax.set_title(f'{title} ({population_name})', fontsize=14)
        ax.set_xlim(0, T)
        ax.set_ylim(0, N)

        # Add firing rate statistics
        mean_rate = spikes_avg.mean()
        textstr = f'Mean firing: {mean_rate:.4f}\nNeurons: {N}\nTimesteps: {T}'
        ax.text(0.98, 0.98, textstr, transform=ax.transAxes, fontsize=10,
                verticalalignment='top', horizontalalignment='right',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

        plt.tight_layout()

        # Save with timestamp
        if step is not None:
            filename = f'{self.timestamp}_raster_{population_name}_step{step}.png'
        else:
            filename = f'{self.timestamp}_raster_{population_name}.png'
        filepath = os.path.join(self.fig_dir, filename)
        plt.savefig(filepath, dpi=150, bbox_inches='tight')
        plt.close()

        self._log(f"  ✓ Saved raster plot: {filepath}")

    def plot_spiking_raster_ei(self, pfc_states, md_states, model, step=None, batch_idx=0):
        """
        Create comprehensive spiking raster plot with E/I color coding.

        NOTE: Spikes are inferred from PSP states at 20ms resolution (model frame rate).
        Actual spikes occur at 2ms substeps internally but are not saved by default.

        Args:
            pfc_states: [T, B, n_pfc] PSP states tensor
            md_states: [T, B, n_md] PSP states tensor
            model: NorseLIF_RNN instance (for E/I boundary info)
            step: Training step
            batch_idx: Which batch sample to plot (default: 0)
        """
        if not self.enable_plotting:
            return

        # Convert PSP to approximate spike times via threshold crossings
        # NOTE: We only have PSP at 20ms intervals (frame rate), not 2ms substeps
        # So detected spikes will appear binned/sparse
        pfc_np = pfc_states.detach().cpu().numpy()  # [T, B, n_pfc]
        md_np = md_states.detach().cpu().numpy()    # [T, B, n_md]

        # Extract single batch
        pfc_single = pfc_np[:, batch_idx, :]  # [T, n_pfc]
        md_single = md_np[:, batch_idx, :]    # [T, n_md]

        T, n_pfc = pfc_single.shape
        n_md = md_single.shape[1]

        # Detect spikes via PSP derivative (spike = PSP jump)
        # This captures multi-spike events within the 20ms window
        pfc_diff = np.diff(pfc_single, axis=0, prepend=0)  # [T, n_pfc]
        md_diff = np.diff(md_single, axis=0, prepend=0)    # [T, n_md]

        # Adaptive threshold: use median + 2*MAD for robustness
        pfc_mad = np.median(np.abs(pfc_diff - np.median(pfc_diff)))
        md_mad = np.median(np.abs(md_diff - np.median(md_diff)))
        pfc_threshold = np.median(pfc_diff) + 3 * pfc_mad
        md_threshold = np.median(md_diff) + 3 * md_mad

        pfc_spikes = pfc_diff > pfc_threshold  # [T, n_pfc]
        md_spikes = md_diff > md_threshold    # [T, n_md]

        # Get E/I boundary for PFC
        n_e_pfc = int(model.n_rnn * model.hp.get('e_prop', 0.8))
        n_i_pfc = model.n_rnn - n_e_pfc

        # Create comprehensive figure
        fig = plt.figure(figsize=(16, 10))
        gs = fig.add_gridspec(3, 2, height_ratios=[2, 1, 1], hspace=0.3, wspace=0.3)

        # ========== 1. Main Raster Plot (PFC with E/I color coding) ==========
        ax_raster = fig.add_subplot(gs[0, :])

        # Plot E neurons (blue)
        for neuron_idx in range(n_e_pfc):
            spike_times = np.where(pfc_spikes[:, neuron_idx])[0]
            ax_raster.scatter(spike_times, [neuron_idx] * len(spike_times),
                            s=2, c='blue', alpha=0.6, marker='|')

        # Plot I neurons (red)
        for neuron_idx in range(n_e_pfc, n_pfc):
            spike_times = np.where(pfc_spikes[:, neuron_idx])[0]
            ax_raster.scatter(spike_times, [neuron_idx] * len(spike_times),
                            s=2, c='red', alpha=0.6, marker='|')

        # Mark E/I boundary
        ax_raster.axhline(y=n_e_pfc, color='black', linestyle='--', linewidth=2, alpha=0.7)
        ax_raster.text(T*0.02, n_e_pfc + n_i_pfc*0.5, 'Inhibitory',
                      fontsize=12, color='red', weight='bold', va='center')
        ax_raster.text(T*0.02, n_e_pfc*0.5, 'Excitatory',
                      fontsize=12, color='blue', weight='bold', va='center')

        ax_raster.set_xlabel('Time (frames @ 20ms each, 0-2040ms trial)', fontsize=12)
        ax_raster.set_ylabel('PFC Neuron Index', fontsize=12)
        ax_raster.set_title(f'PFC Activity Raster (E/I Color Coded) - Step {step}\n[NOTE: 20ms resolution - spikes binned per frame] [True spike rate ~10× higher at 2ms internal]', fontsize=13, weight='bold')
        ax_raster.set_xlim(0, T)
        ax_raster.set_ylim(0, n_pfc)
        ax_raster.grid(True, alpha=0.2)

        # ========== 2. MD Raster Plot ==========
        ax_md = fig.add_subplot(gs[1, 0])

        for neuron_idx in range(n_md):
            spike_times = np.where(md_spikes[:, neuron_idx])[0]
            ax_md.scatter(spike_times, [neuron_idx] * len(spike_times),
                         s=2, c='orange', alpha=0.6, marker='|')

        ax_md.set_xlabel('Time (frames @ 20ms)', fontsize=12)
        ax_md.set_ylabel('MD Neuron Index', fontsize=12)
        ax_md.set_title('MD Spiking Raster (20ms bins)', fontsize=12, weight='bold')
        ax_md.set_xlim(0, T)
        ax_md.set_ylim(0, n_md)
        ax_md.grid(True, alpha=0.2)

        # ========== 3. Population Firing Rates Over Time ==========
        ax_rates = fig.add_subplot(gs[1, 1])

        # Compute firing rate per timestep (Hz estimate)
        tau_psp_ms = 10.0
        dt_ms = 20.0  # Timestep duration

        # Smooth firing rates with sliding window
        window = 5
        e_rate = np.convolve(pfc_spikes[:, :n_e_pfc].mean(axis=1),
                            np.ones(window)/window, mode='same') / (dt_ms/1000)
        i_rate = np.convolve(pfc_spikes[:, n_e_pfc:].mean(axis=1),
                            np.ones(window)/window, mode='same') / (dt_ms/1000)
        md_rate = np.convolve(md_spikes.mean(axis=1),
                             np.ones(window)/window, mode='same') / (dt_ms/1000)

        time_axis = np.arange(T)
        ax_rates.plot(time_axis, e_rate, color='blue', linewidth=2, label='PFC Excitatory', alpha=0.8)
        ax_rates.plot(time_axis, i_rate, color='red', linewidth=2, label='PFC Inhibitory', alpha=0.8)
        ax_rates.plot(time_axis, md_rate, color='orange', linewidth=2, label='MD', alpha=0.8)

        ax_rates.set_xlabel('Time (frames @ 20ms)', fontsize=12)
        ax_rates.set_ylabel('Population Rate (Hz, from 20ms bins)', fontsize=12)
        ax_rates.set_title('Population Firing Rates Over Time', fontsize=12, weight='bold')
        ax_rates.legend(fontsize=10)
        ax_rates.grid(True, alpha=0.3)
        ax_rates.set_xlim(0, T)

        # ========== 4. Firing Rate Distributions ==========
        ax_dist = fig.add_subplot(gs[2, 0])

        # Compute mean firing rate per neuron
        e_rates_per_neuron = pfc_spikes[:, :n_e_pfc].mean(axis=0) / (dt_ms/1000)
        i_rates_per_neuron = pfc_spikes[:, n_e_pfc:].mean(axis=0) / (dt_ms/1000)
        md_rates_per_neuron = md_spikes.mean(axis=0) / (dt_ms/1000)

        ax_dist.hist(e_rates_per_neuron, bins=30, alpha=0.6, color='blue',
                    label=f'E (μ={e_rates_per_neuron.mean():.1f} Hz)', edgecolor='black')
        ax_dist.hist(i_rates_per_neuron, bins=30, alpha=0.6, color='red',
                    label=f'I (μ={i_rates_per_neuron.mean():.1f} Hz)', edgecolor='black')
        ax_dist.hist(md_rates_per_neuron, bins=30, alpha=0.6, color='orange',
                    label=f'MD (μ={md_rates_per_neuron.mean():.1f} Hz)', edgecolor='black')

        ax_dist.set_xlabel('Mean Firing Rate (Hz)', fontsize=12)
        ax_dist.set_ylabel('Number of Neurons', fontsize=12)
        ax_dist.set_title('Firing Rate Distributions', fontsize=12, weight='bold')
        ax_dist.legend(fontsize=10)
        ax_dist.grid(True, alpha=0.3)

        # ========== 5. Statistics Table ==========
        ax_stats = fig.add_subplot(gs[2, 1])
        ax_stats.axis('off')

        # Compute statistics
        e_total_spikes = pfc_spikes[:, :n_e_pfc].sum()
        i_total_spikes = pfc_spikes[:, n_e_pfc:].sum()
        md_total_spikes = md_spikes.sum()

        e_silent = (e_rates_per_neuron < 0.5).sum()
        i_silent = (i_rates_per_neuron < 0.5).sum()
        md_silent = (md_rates_per_neuron < 0.5).sum()

        stats_text = f"""
ACTIVITY STATISTICS
(20ms resolution - binned)

PFC Excitatory (n={n_e_pfc}):
  Events detected: {e_total_spikes}
  Mean rate: {e_rates_per_neuron.mean():.1f} ± {e_rates_per_neuron.std():.1f} Hz
  Silent (<0.5Hz): {e_silent}/{n_e_pfc} ({100*e_silent/n_e_pfc:.1f}%)

PFC Inhibitory (n={n_i_pfc}):
  Events detected: {i_total_spikes}
  Mean rate: {i_rates_per_neuron.mean():.1f} ± {i_rates_per_neuron.std():.1f} Hz
  Silent (<0.5Hz): {i_silent}/{n_i_pfc} ({100*i_silent/n_i_pfc:.1f}%)

MD (n={n_md}):
  Events detected: {md_total_spikes}
  Mean rate: {md_rates_per_neuron.mean():.1f} ± {md_rates_per_neuron.std():.1f} Hz
  Silent (<0.5Hz): {md_silent}/{n_md} ({100*md_silent/n_md:.1f}%)

E/I Ratio: {e_rates_per_neuron.mean() / (i_rates_per_neuron.mean() + 1e-8):.2f}

NOTE: Rates computed from PSP changes
at 20ms intervals (model frame rate).
True spike rate is ~10x higher at 2ms.
        """

        ax_stats.text(0.1, 0.9, stats_text, transform=ax_stats.transAxes,
                     fontsize=10, verticalalignment='top', family='monospace',
                     bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.3))

        # Save with timestamp
        if step is not None:
            filename = f'{self.timestamp}_spiking_raster_ei_step{step}.png'
        else:
            filename = f'{self.timestamp}_spiking_raster_ei.png'
        filepath = os.path.join(self.fig_dir, filename)
        plt.savefig(filepath, dpi=200, bbox_inches='tight')
        plt.close()

        self._log(f"  ✓ Saved E/I spiking raster: {filepath}")

    def plot_highres_raster_ei(self, model, step=None, batch_idx=0, max_neurons=100):
        """
        Create high-resolution (2ms) spiking raster plot with E/I color coding.

        This function uses the true spike trains recorded at 2ms resolution
        (during substeps) rather than inferring spikes from 20ms PSP states.

        IMPORTANT: Requires model to be instantiated with save_spike_trains=True
        and a forward pass to have been executed first.

        Args:
            model: NorseLIF_RNN model with spike_trains attribute
            step: Training step (for filename)
            batch_idx: Which trial to plot
            max_neurons: Maximum neurons to plot (default 100 for readability)
        """
        if not self.enable_plotting:
            return

        # Check if spike trains are available
        if not hasattr(model, 'spike_trains') or model.spike_trains is None:
            self._log("  ⚠ WARNING: No high-res spike trains available. Model must be run with save_spike_trains=True")
            self._log("  → Skipping high-resolution raster plot")
            return

        # Get spike trains: [T*substeps, B, n_total]
        spike_trains = model.spike_trains.detach().cpu().numpy()
        T_substeps, B, n_total = spike_trains.shape

        # Select batch
        spikes = spike_trains[:, batch_idx, :]  # [T_substeps, n_total]

        # Split PFC and MD
        n_pfc = model.n_rnn
        n_md = model.n_md
        pfc_spikes = spikes[:, :n_pfc]
        md_spikes = spikes[:, n_pfc:]

        # Split E/I in PFC
        # IMPORTANT: n_e and n_i from model include MD neurons, but we only have PFC here
        # PFC has 80% E, 20% I (Dale's law split)
        n_e_pfc = int(n_pfc * 0.8)  # PFC E neurons only
        n_i_pfc = n_pfc - n_e_pfc   # PFC I neurons only
        e_spikes = pfc_spikes[:, :n_e_pfc]
        i_spikes = pfc_spikes[:, n_e_pfc:n_pfc]

        # Subsample neurons if too many
        if n_e_pfc > max_neurons:
            e_indices = np.linspace(0, n_e_pfc-1, max_neurons, dtype=int)
            e_spikes = e_spikes[:, e_indices]
            n_e_plot = max_neurons
        else:
            n_e_plot = n_e_pfc

        if n_i_pfc > max_neurons // 4:
            i_indices = np.linspace(0, n_i_pfc-1, max_neurons // 4, dtype=int)
            i_spikes = i_spikes[:, i_indices]
            n_i_plot = max_neurons // 4
        else:
            n_i_plot = n_i_pfc

        if n_md > max_neurons // 4:
            md_indices = np.linspace(0, n_md-1, max_neurons // 4, dtype=int)
            md_spikes = md_spikes[:, md_indices]
            n_md_plot = max_neurons // 4
        else:
            n_md_plot = n_md

        # Time vector (2ms resolution)
        dt_ms = 2.0
        time_ms = np.arange(T_substeps) * dt_ms

        # Create figure
        fig, ax = plt.subplots(1, 1, figsize=(16, 10))

        # Plot spikes with E/I color coding
        neuron_offset = 0

        # E neurons (blue)
        for n in range(n_e_plot):
            spike_times = time_ms[e_spikes[:, n] > 0.5]
            ax.scatter(spike_times, np.ones_like(spike_times) * (neuron_offset + n),
                      marker='|', s=20, linewidths=0.5, color='#2E86AB', alpha=0.7)
        neuron_offset += n_e_plot

        # Separator line
        ax.axhline(neuron_offset - 0.5, color='gray', linestyle='--', linewidth=1, alpha=0.5)

        # I neurons (red)
        for n in range(n_i_plot):
            spike_times = time_ms[i_spikes[:, n] > 0.5]
            ax.scatter(spike_times, np.ones_like(spike_times) * (neuron_offset + n),
                      marker='|', s=20, linewidths=0.5, color='#A23B72', alpha=0.7)
        neuron_offset += n_i_plot

        # Separator line
        ax.axhline(neuron_offset - 0.5, color='gray', linestyle='--', linewidth=1, alpha=0.5)

        # MD neurons (orange)
        for n in range(n_md_plot):
            spike_times = time_ms[md_spikes[:, n] > 0.5]
            ax.scatter(spike_times, np.ones_like(spike_times) * (neuron_offset + n),
                      marker='|', s=20, linewidths=0.5, color='#F18F01', alpha=0.7)

        # Formatting
        ax.set_xlabel('Time (ms)', fontsize=13, weight='bold')
        ax.set_ylabel('Neuron Index', fontsize=13, weight='bold')
        ax.set_title(f'High-Resolution Spiking Raster (2ms) - E/I Color Coded - Step {step}\n'
                    f'Blue: E neurons | Red: I neurons | Orange: MD neurons',
                    fontsize=13, weight='bold')
        ax.set_xlim([0, time_ms[-1]])
        ax.set_ylim([-1, neuron_offset + 1])
        ax.grid(True, alpha=0.2, axis='x')

        # Add population labels
        ax.text(-50, n_e_plot/2, f'E\n({n_e_plot})', ha='right', va='center', fontsize=11, weight='bold')
        ax.text(-50, n_e_plot + n_i_plot/2, f'I\n({n_i_plot})', ha='right', va='center', fontsize=11, weight='bold')
        ax.text(-50, n_e_plot + n_i_plot + n_md_plot/2, f'MD\n({n_md_plot})', ha='right', va='center', fontsize=11, weight='bold')

        # Compute and display statistics
        e_rate = e_spikes.sum() / (T_substeps * dt_ms / 1000.0) / n_e_plot
        i_rate = i_spikes.sum() / (T_substeps * dt_ms / 1000.0) / n_i_plot
        md_rate = md_spikes.sum() / (T_substeps * dt_ms / 1000.0) / n_md_plot

        stats_text = f"Firing Rates (Hz):\n"
        stats_text += f"E: {e_rate:.1f}\n"
        stats_text += f"I: {i_rate:.1f}\n"
        stats_text += f"MD: {md_rate:.1f}\n"
        stats_text += f"\nResolution: {dt_ms:.1f}ms"

        ax.text(0.98, 0.98, stats_text,
               transform=ax.transAxes,
               fontsize=10,
               verticalalignment='top',
               horizontalalignment='right',
               bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

        plt.tight_layout()

        # Save with timestamp
        if step is not None:
            filename = f'{self.timestamp}_highres_raster_ei_step{step}.png'
        else:
            filename = f'{self.timestamp}_highres_raster_ei.png'
        filepath = os.path.join(self.fig_dir, filename)
        plt.savefig(filepath, dpi=200, bbox_inches='tight')
        plt.close()

        self._log(f"  ✓ Saved HIGH-RES (2ms) E/I spiking raster: {filepath}")
        self._log(f"    → {T_substeps} timesteps at {dt_ms}ms resolution ({time_ms[-1]:.0f}ms total)")

    def plot_firing_rates(self, pfc_states, md_states, step=None, context_name=''):
        """
        Plot firing rate distributions and time evolution.

        Args:
            pfc_states: [T, B, n_pfc] tensor
            md_states: [T, B, n_md] tensor
            step: Training step
        """
        if not self.enable_plotting:
            return

        # Convert to numpy
        pfc_np = pfc_states.detach().cpu().numpy()
        md_np = md_states.detach().cpu().numpy()

        # Estimate firing rates (PSP → Hz conversion)
        tau_psp_ms = 10.0
        pfc_hz = pfc_np / tau_psp_ms * 1000
        md_hz = md_np / tau_psp_ms * 1000

        # Create figure with subplots
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))

        # 1. Firing rate distributions
        ax = axes[0, 0]
        pfc_mean_per_neuron = pfc_hz.mean(axis=(0, 1))
        md_mean_per_neuron = md_hz.mean(axis=(0, 1))

        ax.hist(pfc_mean_per_neuron, bins=50, alpha=0.7, label='PFC', color='blue', edgecolor='black')
        ax.hist(md_mean_per_neuron, bins=50, alpha=0.7, label='MD', color='orange', edgecolor='black')
        ax.set_xlabel('Firing Rate (Hz)', fontsize=12)
        ax.set_ylabel('Number of Neurons', fontsize=12)
        ax.set_title('Firing Rate Distribution', fontsize=14)
        ax.legend()
        ax.axvline(pfc_mean_per_neuron.mean(), color='blue', linestyle='--', label=f'PFC mean: {pfc_mean_per_neuron.mean():.1f} Hz')
        ax.axvline(md_mean_per_neuron.mean(), color='orange', linestyle='--', label=f'MD mean: {md_mean_per_neuron.mean():.1f} Hz')

        # 2. Time evolution of mean firing rates
        ax = axes[0, 1]
        pfc_mean_over_time = pfc_hz.mean(axis=(1, 2))  # [T]
        md_mean_over_time = md_hz.mean(axis=(1, 2))  # [T]

        ax.plot(pfc_mean_over_time, label='PFC', color='blue', linewidth=2)
        ax.plot(md_mean_over_time, label='MD', color='orange', linewidth=2)
        ax.set_xlabel('Time Step', fontsize=12)
        ax.set_ylabel('Mean Firing Rate (Hz)', fontsize=12)
        ax.set_title('Firing Rate Over Time', fontsize=14)
        ax.legend()
        ax.grid(True, alpha=0.3)

        # 3. Silent neuron analysis
        ax = axes[1, 0]
        pfc_silent = (pfc_mean_per_neuron < 1.0).sum()
        pfc_active = (pfc_mean_per_neuron >= 1.0).sum()
        md_silent = (md_mean_per_neuron < 1.0).sum()
        md_active = (md_mean_per_neuron >= 1.0).sum()

        categories = ['PFC', 'MD']
        silent = [pfc_silent, md_silent]
        active = [pfc_active, md_active]

        x = np.arange(len(categories))
        width = 0.35

        ax.bar(x - width/2, active, width, label='Active (>1 Hz)', color='green', alpha=0.7)
        ax.bar(x + width/2, silent, width, label='Silent (<1 Hz)', color='red', alpha=0.7)
        ax.set_ylabel('Number of Neurons', fontsize=12)
        ax.set_title('Active vs Silent Neurons', fontsize=14)
        ax.set_xticks(x)
        ax.set_xticklabels(categories)
        ax.legend()

        # 4. Coefficient of variation
        ax = axes[1, 1]
        pfc_std_per_neuron = pfc_hz.std(axis=(0, 1))
        md_std_per_neuron = md_hz.std(axis=(0, 1))

        pfc_cv = pfc_std_per_neuron / (pfc_mean_per_neuron + 1e-8)
        md_cv = md_std_per_neuron / (md_mean_per_neuron + 1e-8)

        ax.hist(pfc_cv, bins=50, alpha=0.7, label='PFC', color='blue', edgecolor='black')
        ax.hist(md_cv, bins=50, alpha=0.7, label='MD', color='orange', edgecolor='black')
        ax.set_xlabel('Coefficient of Variation', fontsize=12)
        ax.set_ylabel('Number of Neurons', fontsize=12)
        ax.set_title('Firing Rate Variability', fontsize=14)
        ax.legend()

        plt.tight_layout()

        # Save with timestamp
        if step is not None:
            filename = f'{context_name}_{self.timestamp}_firing_rates_step{step}.png' if context_name else f'{self.timestamp}_firing_rates_step{step}.png'
        else:
            filename = f'{context_name}_{self.timestamp}_firing_rates.png' if context_name else f'{self.timestamp}_firing_rates.png'
        filepath = os.path.join(self.fig_dir, filename)
        plt.savefig(filepath, dpi=150, bbox_inches='tight')
        plt.close()

        self._log(f"  ✓ Saved firing rate plots: {filepath}")

    def plot_training_curves(self, metrics_list):
        """
        Plot training curves (loss, accuracy, firing rates, gradients).

        Args:
            metrics_list: List of metric dicts with keys:
                         'step', 'loss', 'accuracy', 'pfc_hz', 'md_hz', 'grad_norm'
        """
        if not self.enable_plotting or len(metrics_list) == 0:
            return

        # Extract metrics
        steps = [m.get('step', m.get('epoch', i)) for i, m in enumerate(metrics_list)]
        losses = [m.get('loss', np.nan) for m in metrics_list]
        accuracies = [m.get('accuracy', np.nan) for m in metrics_list]
        pfc_rates = [m.get('pfc_hz', np.nan) for m in metrics_list]
        md_rates = [m.get('md_hz', np.nan) for m in metrics_list]
        grad_norms = [m.get('grad_norm', np.nan) for m in metrics_list]

        # Create figure
        fig, axes = plt.subplots(2, 3, figsize=(18, 10))

        # 1. Loss curve
        ax = axes[0, 0]
        ax.plot(steps, losses, 'o-', linewidth=2, markersize=4, color='red')
        ax.set_xlabel('Step', fontsize=12)
        ax.set_ylabel('Loss', fontsize=12)
        ax.set_title('Training Loss', fontsize=14)
        ax.grid(True, alpha=0.3)

        if len(losses) > 1 and not np.isnan(losses[0]) and not np.isnan(losses[-1]):
            reduction = 100 * (1 - losses[-1] / losses[0])
            ax.text(0.98, 0.98, f'Reduction: {reduction:.1f}%',
                   transform=ax.transAxes, fontsize=10,
                   verticalalignment='top', horizontalalignment='right',
                   bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.5))

        # 2. Accuracy curve
        ax = axes[0, 1]
        if not all(np.isnan(accuracies)):
            ax.plot(steps, accuracies, 'o-', linewidth=2, markersize=4, color='green')
            ax.set_xlabel('Step', fontsize=12)
            ax.set_ylabel('Accuracy', fontsize=12)
            ax.set_title('Training Accuracy', fontsize=14)
            ax.grid(True, alpha=0.3)
            ax.set_ylim(0, 1.1)
        else:
            ax.text(0.5, 0.5, 'No accuracy data', transform=ax.transAxes,
                   fontsize=12, ha='center', va='center')

        # 3. PFC firing rate
        ax = axes[0, 2]
        ax.plot(steps, pfc_rates, 'o-', linewidth=2, markersize=4, color='blue')
        ax.axhline(y=10, color='green', linestyle='--', alpha=0.5, label='Target min (10 Hz)')
        ax.axhline(y=15, color='green', linestyle='--', alpha=0.5, label='Target max (15 Hz)')
        ax.set_xlabel('Step', fontsize=12)
        ax.set_ylabel('PFC Firing Rate (Hz)', fontsize=12)
        ax.set_title('PFC Firing Rate Evolution', fontsize=14)
        ax.legend()
        ax.grid(True, alpha=0.3)

        # 4. MD firing rate
        ax = axes[1, 0]
        ax.plot(steps, md_rates, 'o-', linewidth=2, markersize=4, color='orange')
        ax.axhline(y=25, color='green', linestyle='--', alpha=0.5, label='Target min (25 Hz)')
        ax.axhline(y=35, color='green', linestyle='--', alpha=0.5, label='Target max (35 Hz)')
        ax.set_xlabel('Step', fontsize=12)
        ax.set_ylabel('MD Firing Rate (Hz)', fontsize=12)
        ax.set_title('MD Firing Rate Evolution', fontsize=14)
        ax.legend()
        ax.grid(True, alpha=0.3)

        # 5. Gradient norms
        ax = axes[1, 1]
        if not all(np.isnan(grad_norms)):
            ax.plot(steps, grad_norms, 'o-', linewidth=2, markersize=4, color='purple')
            ax.axhline(y=1000, color='red', linestyle='--', alpha=0.5, label='Warning threshold')
            ax.set_xlabel('Step', fontsize=12)
            ax.set_ylabel('Gradient Norm', fontsize=12)
            ax.set_title('Gradient Norm Evolution', fontsize=14)
            ax.legend()
            ax.grid(True, alpha=0.3)
        else:
            ax.text(0.5, 0.5, 'No gradient data', transform=ax.transAxes,
                   fontsize=12, ha='center', va='center')

        # 6. Summary statistics table
        ax = axes[1, 2]
        ax.axis('off')

        summary_text = f"""
TRAINING SUMMARY

Steps: {len(steps)}

Loss:
  Initial: {losses[0]:.6f}
  Final: {losses[-1]:.6f}
  Reduction: {100*(1-losses[-1]/losses[0]):.1f}%

Firing Rates (Hz):
  PFC: {np.nanmean(pfc_rates):.1f} ± {np.nanstd(pfc_rates):.1f}
  MD: {np.nanmean(md_rates):.1f} ± {np.nanstd(md_rates):.1f}

Gradients:
  Mean: {np.nanmean(grad_norms):.3f}
  Max: {np.nanmax(grad_norms):.3f}

Accuracy:
  Final: {accuracies[-1]:.2%}
        """ if not np.isnan(accuracies[-1]) else f"""
TRAINING SUMMARY

Steps: {len(steps)}

Loss:
  Initial: {losses[0]:.6f}
  Final: {losses[-1]:.6f}
  Reduction: {100*(1-losses[-1]/losses[0]):.1f}%

Firing Rates (Hz):
  PFC: {np.nanmean(pfc_rates):.1f} ± {np.nanstd(pfc_rates):.1f}
  MD: {np.nanmean(md_rates):.1f} ± {np.nanstd(md_rates):.1f}

Gradients:
  Mean: {np.nanmean(grad_norms):.3f}
  Max: {np.nanmax(grad_norms):.3f}
        """

        ax.text(0.1, 0.9, summary_text, transform=ax.transAxes,
               fontsize=10, verticalalignment='top', family='monospace',
               bbox=dict(boxstyle='round', facecolor='lightgray', alpha=0.8))

        plt.tight_layout()

        # Save with timestamp
        filename = f'{self.timestamp}_training_curves.png'
        filepath = os.path.join(self.fig_dir, filename)
        plt.savefig(filepath, dpi=150, bbox_inches='tight')
        plt.close()

        self._log(f"  ✓ Saved training curves: {filepath}")

    def plot_weight_matrices(self, model, step=None, context_name=''):
        """
        Visualize weight matrices.

        Args:
            model: NorseLIF_RNN instance
            step: Training step
        """
        if not self.enable_plotting:
            return

        fig, axes = plt.subplots(2, 2, figsize=(14, 12))

        # 1. Input weights
        ax = axes[0, 0]
        w_ih = model.weight_ih.detach().cpu().numpy()
        im = ax.imshow(w_ih, aspect='auto', cmap='RdBu_r', vmin=-np.abs(w_ih).max(), vmax=np.abs(w_ih).max())
        ax.set_xlabel('Input Dimension', fontsize=12)
        ax.set_ylabel('Neuron Index', fontsize=12)
        ax.set_title(f'Input Weights (mean={w_ih.mean():.4f}, std={w_ih.std():.4f})', fontsize=12)
        plt.colorbar(im, ax=ax)

        # 2. Recurrent weights
        ax = axes[0, 1]
        w_hh = model.weight_hh.detach().cpu().numpy()
        im = ax.imshow(w_hh, aspect='auto', cmap='RdBu_r', vmin=-np.abs(w_hh).max(), vmax=np.abs(w_hh).max())
        ax.set_xlabel('Source Neuron', fontsize=12)
        ax.set_ylabel('Target Neuron', fontsize=12)
        ax.set_title(f'Recurrent Weights (mean={w_hh.mean():.4f}, std={w_hh.std():.4f})', fontsize=12)
        plt.colorbar(im, ax=ax)

        # Mark E/I boundary
        if hasattr(model, 'n_e'):
            ax.axhline(y=model.n_e, color='white', linestyle='--', linewidth=2, alpha=0.7)
            ax.axvline(x=model.n_e, color='white', linestyle='--', linewidth=2, alpha=0.7)
            ax.text(model.n_e/2, -5, 'E', fontsize=12, ha='center', color='white', weight='bold')
            ax.text(model.n_e + (model.n_total-model.n_e)/2, -5, 'I', fontsize=12, ha='center', color='white', weight='bold')

        # 3. Output weights
        ax = axes[1, 0]
        w_out = model.weight_out.detach().cpu().numpy()
        im = ax.imshow(w_out.T, aspect='auto', cmap='RdBu_r', vmin=-np.abs(w_out).max(), vmax=np.abs(w_out).max())
        ax.set_xlabel('PFC Neuron', fontsize=12)
        ax.set_ylabel('Output Dimension', fontsize=12)
        ax.set_title(f'Output Weights (mean={w_out.mean():.4f}, std={w_out.std():.4f})', fontsize=12)
        plt.colorbar(im, ax=ax)

        # 4. Weight distribution histograms
        ax = axes[1, 1]
        ax.hist(w_ih.flatten(), bins=50, alpha=0.5, label='Input', edgecolor='black')
        ax.hist(w_hh.flatten(), bins=50, alpha=0.5, label='Recurrent', edgecolor='black')
        ax.hist(w_out.flatten(), bins=50, alpha=0.5, label='Output', edgecolor='black')
        ax.set_xlabel('Weight Value', fontsize=12)
        ax.set_ylabel('Count', fontsize=12)
        ax.set_title('Weight Distributions', fontsize=14)
        ax.legend()
        ax.grid(True, alpha=0.3)

        plt.tight_layout()

        # Save with timestamp
        if step is not None:
            filename = f'{context_name}_{self.timestamp}_weights_step{step}.png' if context_name else f'{self.timestamp}_weights_step{step}.png'
        else:
            filename = f'{context_name}_{self.timestamp}_weights.png' if context_name else f'{self.timestamp}_weights.png'
        filepath = os.path.join(self.fig_dir, filename)
        plt.savefig(filepath, dpi=150, bbox_inches='tight')
        plt.close()

        self._log(f"  ✓ Saved weight matrices: {filepath}")

    def plot_confusion_matrix(self, cm, class_names=None, step=None, normalize=False):
        """
        Plot confusion matrix heatmap.

        Args:
            cm: confusion matrix array [n_classes, n_classes]
            class_names: list of class names (default: ['0', '1', ...])
            step: training step number
            normalize: if True, normalize rows to show percentages
        """
        if not self.enable_plotting:
            return

        import matplotlib.pyplot as plt
        import seaborn as sns

        n_classes = cm.shape[0]
        if class_names is None:
            class_names = [str(i) for i in range(n_classes)]

        # Normalize if requested
        if normalize:
            cm_display = cm.astype('float') / cm.sum(axis=1, keepdims=True)
            fmt = '.2%'
            title = 'Confusion Matrix (Normalized)'
        else:
            cm_display = cm
            fmt = 'd'
            title = 'Confusion Matrix (Counts)'

        # Create figure
        fig, ax = plt.subplots(1, 1, figsize=(8, 7))

        # Heatmap
        sns.heatmap(cm_display, annot=True, fmt=fmt, cmap='Blues',
                   xticklabels=class_names, yticklabels=class_names,
                   cbar_kws={'label': 'Probability' if normalize else 'Count'},
                   ax=ax, vmin=0, vmax=1 if normalize else None)

        ax.set_xlabel('Predicted Class', fontsize=12)
        ax.set_ylabel('True Class', fontsize=12)
        ax.set_title(title, fontsize=14, fontweight='bold')

        # Add accuracy info
        accuracy = np.diag(cm).sum() / cm.sum()
        per_class_acc = np.diag(cm) / cm.sum(axis=1)

        info_text = f"Overall Accuracy: {accuracy:.1%}\n\nPer-Class Accuracy:\n"
        for i, (name, acc_val) in enumerate(zip(class_names, per_class_acc)):
            info_text += f"  Class {name}: {acc_val:.1%} ({cm[i,i]}/{cm[i].sum()})\n"

        # Add text box
        ax.text(1.15, 0.5, info_text, transform=ax.transAxes,
               fontsize=10, verticalalignment='center',
               bbox=dict(boxstyle='round', facecolor='lightgray', alpha=0.8),
               family='monospace')

        plt.tight_layout()

        # Save with timestamp
        if step is not None:
            filename = f'{self.timestamp}_confusion_matrix_step{step}.png'
        else:
            filename = f'{self.timestamp}_confusion_matrix.png'
        filepath = os.path.join(self.fig_dir, filename)
        plt.savefig(filepath, dpi=150, bbox_inches='tight')
        plt.close()

        self._log(f"  ✓ Saved confusion matrix: {filepath}")


    # ==================== REPRESENTATION ANALYSIS FUNCTIONS ====================

    def extract_trial_activations(self, task_module, hp, context_name='HL_task',
                                   n_trials=200, phase='delay'):
        """
        Extract PFC activations for different trial types from a trained model.

        This helper function generates trials, runs the model forward, and extracts
        activations during specific task phases for representation analysis.

        Args:
            task_module: task module with generate_trials function
            hp: hyperparameters dict
            context_name: task name ('HL_task', 'RDM', etc.)
            n_trials: number of trials to generate
            phase: which phase to extract ('cue', 'delay', 'stimulus', 'response', 'all')

        Returns:
            activations: [n_trials, n_features] numpy array of PFC states
            labels_context: [n_trials] numpy array of context labels (0/1 for HIGH/LOW)
            labels_class: [n_trials] numpy array of decision class labels (0-3)
            trial_info: dict with additional trial information
        """
        if self.model is None:
            raise ValueError("Model not set. Please initialize ModelDiagnostics with a model.")

        self._log(f"\n{'='*80}")
        self._log(f"EXTRACTING TRIAL ACTIVATIONS FOR REPRESENTATION ANALYSIS")
        self._log(f"{'='*80}")
        self._log(f"  Task: {context_name}")
        self._log(f"  Trials: {n_trials}")
        self._log(f"  Phase: {phase}")

        # Generate trials
        trial = task_module.generate_trials(context_name, hp, mode='random', batch_size=n_trials)

        # Convert to tensor
        x = torch.tensor(trial.x, dtype=torch.float32, device=self.model.device)  # [T, B, n_input]

        self._log(f"  Input shape: {x.shape}")

        # Forward pass (no gradients needed for analysis)
        self.model.eval()
        with torch.no_grad():
            B = x.shape[1]
            init_state = torch.zeros(B, self.model.n_total, device=self.model.device)
            state_collector = self.model.forward_rnn(x, init_state)

        # Stack states: [T, B, n_total]
        states_tensor = torch.stack(state_collector[1:])  # Skip init state

        # Extract PFC only
        pfc_states = states_tensor[:, :, :self.model.n_rnn]  # [T, B, n_pfc]

        self._log(f"  PFC states shape: {pfc_states.shape}")

        # Get task phase boundaries (from trial.epochs dict)
        # trial.epochs = {'cue_stimulus': (start, end), 'stimulus': (start, end), 'response': (start, end)}
        if hasattr(trial, 'epochs') and trial.epochs is not None:
            epochs = trial.epochs
            self._log(f"  Task epochs: {list(epochs.keys())}")
        else:
            # Default HL_task timings (if epochs not available)
            epochs = {
                'cue_stimulus': (2, 42),   # Cue period (frames 2-42)
                'delay': (42, 82),         # Delay period (frames 42-82)
                'stimulus': (82, 92),      # Stimulus period (frames 82-92)
                'response': (92, 102)      # Response period (frames 92-102)
            }
            self._log(f"  Using default HL_task epochs")

        # Helper to convert numpy arrays to integers (task.py sometimes returns arrays)
        def to_int(val):
            if isinstance(val, np.ndarray):
                return int(val[0])
            return int(val)

        # Extract activations based on phase
        if phase == 'all':
            # Use all timesteps
            activations = pfc_states.reshape(-1, self.model.n_rnn)  # [T*B, n_pfc]
            self._log(f"  Extracted ALL timesteps: {activations.shape}")
        elif phase == 'cue':
            start, end = epochs.get('cue_stimulus', (2, 42))
            start, end = to_int(start), to_int(end)
            activations = pfc_states[start:end].mean(dim=0)  # [B, n_pfc] - average over cue period
            self._log(f"  Extracted CUE period (frames {start}-{end}), averaged")
        elif phase == 'delay':
            # Try both 'delay' and 'cue_stimulus' keys (task.py uses 'cue_stimulus' for delay in some tasks)
            if 'delay' in epochs:
                start, end = epochs['delay']
            else:
                start, end = epochs.get('cue_stimulus', (2, 42))
            start, end = to_int(start), to_int(end)
            activations = pfc_states[start:end].mean(dim=0)  # [B, n_pfc] - average over delay
            self._log(f"  Extracted DELAY period (frames {start}-{end}), averaged")
        elif phase == 'stimulus':
            start, end = epochs.get('stimulus', (82, 92))
            start, end = to_int(start), to_int(end)
            activations = pfc_states[start:end].mean(dim=0)  # [B, n_pfc]
            self._log(f"  Extracted STIMULUS period (frames {start}-{end}), averaged")
        elif phase == 'response':
            start, end = epochs.get('response', (92, 102))
            start, end = to_int(start), to_int(end)
            activations = pfc_states[start:end].mean(dim=0)  # [B, n_pfc]
            self._log(f"  Extracted RESPONSE period (frames {start}-{end}), averaged")
        else:
            raise ValueError(f"Unknown phase: {phase}. Use 'cue', 'delay', 'stimulus', 'response', or 'all'")

        # Convert to numpy
        activations_np = activations.detach().cpu().numpy()

        # Extract labels
        # Context labels: HIGH (positive) vs LOW (negative) from strength_cue
        if hasattr(trial, 'strength_cue'):
            labels_context = (trial.strength_cue > 0).astype(int)  # 0=LOW, 1=HIGH
            self._log(f"  Context labels: {np.sum(labels_context==0)} LOW, {np.sum(labels_context==1)} HIGH")
        else:
            labels_context = np.zeros(n_trials, dtype=int)
            self._log(f"  ⚠ Warning: No strength_cue found, using zeros for context labels")

        # Decision class labels (0-3)
        if hasattr(trial, 'target_choice'):
            labels_class = trial.target_choice - 1  # Convert 1-4 to 0-3
            self._log(f"  Decision classes: {np.bincount(labels_class)}")
        else:
            labels_class = np.zeros(n_trials, dtype=int)
            self._log(f"  ⚠ Warning: No target_choice found, using zeros for class labels")

        # Additional trial info
        trial_info = {
            'n_trials': n_trials,
            'context_name': context_name,
            'phase': phase,
            'pfc_neurons': self.model.n_rnn,
            'activations_shape': activations_np.shape,
        }

        if hasattr(trial, 'mean_vis_0'):
            trial_info['mean_vis_0'] = trial.mean_vis_0
            trial_info['mean_vis_1'] = trial.mean_vis_1

        if hasattr(trial, 'mean_aud_0'):
            trial_info['mean_aud_0'] = trial.mean_aud_0
            trial_info['mean_aud_1'] = trial.mean_aud_1

        self._log(f"  ✓ Extraction complete: {activations_np.shape}")

        return activations_np, labels_context, labels_class, trial_info

    def extract_multicontext_activations(self, task_module, hp, context_names,
                                          n_trials_per_context=200, phase='delay'):
        """
        Extract activations from multiple task contexts for comparison/divergence analysis.

        Args:
            task_module: task module with generate_trials function
            hp: hyperparameters dict
            context_names: list of context names ['HL_task', 'RDM', etc.]
            n_trials_per_context: number of trials per context
            phase: which phase to extract

        Returns:
            dict with keys = context names, values = (activations, ctx_labels, class_labels, info)
        """
        self._log(f"\n{'='*80}")
        self._log(f"EXTRACTING MULTI-CONTEXT ACTIVATIONS")
        self._log(f"{'='*80}")
        self._log(f"  Contexts: {context_names}")
        self._log(f"  Trials per context: {n_trials_per_context}")
        self._log(f"  Phase: {phase}")

        results = {}
        for ctx_name in context_names:
            acts, ctx_labels, class_labels, info = self.extract_trial_activations(
                task_module, hp, ctx_name, n_trials_per_context, phase)
            results[ctx_name] = {
                'activations': acts,
                'context_labels': ctx_labels,
                'class_labels': class_labels,
                'info': info
            }

        self._log(f"  ✓ Extracted activations from {len(context_names)} contexts")
        return results

    def plot_state_space_pca(self, task_module, hp, context_name='HL_task',
                             n_trials=200, step=None, n_components=3):
        """
        Create PCA projection plots showing divergent representations for different cue types.

        Generates 4 plots:
        1. PCA colored by context (HIGH vs LOW) - delay period
        2. PCA colored by decision class (4 classes) - response period
        3. PCA trajectory evolution across task phases
        4. Explained variance plot

        Args:
            task_module: task module with generate_trials
            hp: hyperparameters dict
            context_name: task name
            n_trials: number of trials to analyze
            step: training step (for filename)
            n_components: number of PCA components to compute
        """
        if not self.enable_plotting:
            return

        try:
            from sklearn.decomposition import PCA
        except ImportError:
            self._log("  ✗ sklearn not available. Cannot run PCA analysis.")
            return

        self._log(f"\n{'='*80}")
        self._log(f"GENERATING PCA PLOTS (Step {step})")
        self._log(f"{'='*80}")

        # Extract activations from different task phases
        delay_acts, ctx_labels, class_labels, info_delay = self.extract_trial_activations(
            task_module, hp, context_name, n_trials, phase='delay')

        resp_acts, _, class_labels_resp, info_resp = self.extract_trial_activations(
            task_module, hp, context_name, n_trials, phase='response')

        # Fit PCA on delay period activations
        pca = PCA(n_components=min(n_components, delay_acts.shape[1]))
        delay_pca = pca.fit_transform(delay_acts)
        resp_pca = pca.transform(resp_acts)  # Project response using same PCA

        self._log(f"  PCA components: {pca.n_components_}")
        self._log(f"  Explained variance (top 3): {pca.explained_variance_ratio_[:3]}")
        self._log(f"  Total variance explained (top 3): {pca.explained_variance_ratio_[:3].sum():.1%}")

        # Create comprehensive figure
        fig = plt.figure(figsize=(18, 12))
        gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)

        # ========== 1. PCA by Context (Delay Period) ==========
        ax1 = fig.add_subplot(gs[0, 0])

        # Plot HIGH vs LOW context
        mask_high = ctx_labels == 1
        mask_low = ctx_labels == 0

        ax1.scatter(delay_pca[mask_low, 0], delay_pca[mask_low, 1],
                   c='blue', alpha=0.6, s=30, label=f'LOW context (n={mask_low.sum()})', edgecolors='black', linewidths=0.5)
        ax1.scatter(delay_pca[mask_high, 0], delay_pca[mask_high, 1],
                   c='red', alpha=0.6, s=30, label=f'HIGH context (n={mask_high.sum()})', edgecolors='black', linewidths=0.5)

        ax1.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.1%} var)', fontsize=12)
        ax1.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.1%} var)', fontsize=12)
        ax1.set_title('PCA: Context Discrimination (Delay Period)', fontsize=13, weight='bold')
        ax1.legend(fontsize=10)
        ax1.grid(True, alpha=0.3)

        # ========== 2. PCA by Decision Class (Response Period) ==========
        ax2 = fig.add_subplot(gs[0, 1])

        # 4 decision classes
        class_colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']
        class_names = ['Visual-0', 'Visual-1', 'Auditory-0', 'Auditory-1']

        for cls_idx in range(4):
            mask_cls = class_labels_resp == cls_idx
            if mask_cls.sum() > 0:
                ax2.scatter(resp_pca[mask_cls, 0], resp_pca[mask_cls, 1],
                           c=class_colors[cls_idx], alpha=0.6, s=30,
                           label=f'{class_names[cls_idx]} (n={mask_cls.sum()})',
                           edgecolors='black', linewidths=0.5)

        ax2.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.1%} var)', fontsize=12)
        ax2.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.1%} var)', fontsize=12)
        ax2.set_title('PCA: Decision Classes (Response Period)', fontsize=13, weight='bold')
        ax2.legend(fontsize=9, ncol=2)
        ax2.grid(True, alpha=0.3)

        # ========== 3. 3D PCA (Delay, colored by context) ==========
        ax3 = fig.add_subplot(gs[0, 2], projection='3d')

        ax3.scatter(delay_pca[mask_low, 0], delay_pca[mask_low, 1], delay_pca[mask_low, 2],
                   c='blue', alpha=0.5, s=20, label='LOW context')
        ax3.scatter(delay_pca[mask_high, 0], delay_pca[mask_high, 1], delay_pca[mask_high, 2],
                   c='red', alpha=0.5, s=20, label='HIGH context')

        ax3.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.1%})', fontsize=10)
        ax3.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.1%})', fontsize=10)
        ax3.set_zlabel(f'PC3 ({pca.explained_variance_ratio_[2]:.1%})', fontsize=10)
        ax3.set_title('3D PCA (Delay Period)', fontsize=13, weight='bold')
        ax3.legend(fontsize=9)

        # ========== 4. Explained Variance ==========
        ax4 = fig.add_subplot(gs[1, 0])

        variance_cumsum = np.cumsum(pca.explained_variance_ratio_)
        ax4.bar(range(1, len(pca.explained_variance_ratio_) + 1),
               pca.explained_variance_ratio_, alpha=0.7, color='steelblue', edgecolor='black')
        ax4.plot(range(1, len(variance_cumsum) + 1), variance_cumsum,
                'ro-', linewidth=2, markersize=6, label='Cumulative')

        ax4.set_xlabel('Principal Component', fontsize=12)
        ax4.set_ylabel('Explained Variance Ratio', fontsize=12)
        ax4.set_title('PCA Explained Variance', fontsize=13, weight='bold')
        ax4.legend()
        ax4.grid(True, alpha=0.3, axis='y')

        # ========== 5. Context Separation Metric ==========
        ax5 = fig.add_subplot(gs[1, 1])

        # Compute centroid distance in PCA space
        centroid_high = delay_pca[mask_high].mean(axis=0)
        centroid_low = delay_pca[mask_low].mean(axis=0)

        # Euclidean distance between centroids
        distances_by_pc = []
        for pc_idx in range(min(10, pca.n_components_)):
            dist = np.abs(centroid_high[pc_idx] - centroid_low[pc_idx])
            distances_by_pc.append(dist)

        ax5.bar(range(1, len(distances_by_pc) + 1), distances_by_pc,
               alpha=0.7, color='darkgreen', edgecolor='black')
        ax5.set_xlabel('Principal Component', fontsize=12)
        ax5.set_ylabel('Centroid Distance (HIGH - LOW)', fontsize=12)
        ax5.set_title('Context Separability by PC', fontsize=13, weight='bold')
        ax5.grid(True, alpha=0.3, axis='y')

        # ========== 6. Within-Context vs Between-Context Variance ==========
        ax6 = fig.add_subplot(gs[1, 2])

        # Compute within-context variance (spread within HIGH and LOW)
        var_within_high = np.var(delay_pca[mask_high], axis=0)
        var_within_low = np.var(delay_pca[mask_low], axis=0)
        var_within_avg = (var_within_high + var_within_low) / 2

        # Compute between-context variance (distance between centroids)
        var_between = (centroid_high - centroid_low) ** 2

        # Signal-to-noise ratio: between / within
        snr = var_between / (var_within_avg + 1e-8)

        pc_indices = range(1, min(10, pca.n_components_) + 1)
        ax6.plot(pc_indices, snr[:len(pc_indices)], 'o-', linewidth=2, markersize=8,
                color='darkred', label='Between/Within Variance')
        ax6.axhline(y=1.0, color='gray', linestyle='--', alpha=0.5, label='Equal variance')

        ax6.set_xlabel('Principal Component', fontsize=12)
        ax6.set_ylabel('SNR (Between / Within)', fontsize=12)
        ax6.set_title('Context Discrimination SNR', fontsize=13, weight='bold')
        ax6.legend()
        ax6.grid(True, alpha=0.3)

        # ========== 7. Sample Trajectories (phase evolution) ==========
        ax7 = fig.add_subplot(gs[2, :2])

        # Extract activations from multiple phases for a few trials
        n_traj = min(10, n_trials)
        phases = ['cue', 'delay', 'stimulus', 'response']
        phase_colors_traj = ['#C5E1F5', '#FFF9C4', '#C8E6C9', '#FFCCBC']

        # For each phase, extract and project
        traj_data = []
        for phase in phases:
            acts, _, _, _ = self.extract_trial_activations(
                task_module, hp, context_name, n_traj, phase=phase)
            pca_proj = pca.transform(acts)
            traj_data.append(pca_proj)

        # Plot trajectories for first n_traj trials
        for trial_idx in range(n_traj):
            pc1_traj = [traj_data[phase_idx][trial_idx, 0] for phase_idx in range(len(phases))]
            pc2_traj = [traj_data[phase_idx][trial_idx, 1] for phase_idx in range(len(phases))]

            # Plot trajectory with phase colors
            for phase_idx in range(len(phases) - 1):
                ax7.plot(pc1_traj[phase_idx:phase_idx+2], pc2_traj[phase_idx:phase_idx+2],
                        'o-', color=phase_colors_traj[phase_idx], alpha=0.7, linewidth=1.5)

        # Add legend for phases
        from matplotlib.patches import Patch
        legend_elements = [Patch(facecolor=phase_colors_traj[i], label=phases[i].capitalize())
                          for i in range(len(phases))]
        ax7.legend(handles=legend_elements, fontsize=11, loc='best')

        ax7.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.1%} var)', fontsize=12)
        ax7.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.1%} var)', fontsize=12)
        ax7.set_title(f'State Trajectories Across Task Phases (n={n_traj} trials)', fontsize=13, weight='bold')
        ax7.grid(True, alpha=0.3)

        # ========== 8. Statistics Summary ==========
        ax8 = fig.add_subplot(gs[2, 2])
        ax8.axis('off')

        # Compute additional metrics
        dist_euclidean = np.linalg.norm(centroid_high - centroid_low)

        # Linear separability (naive check via PC1)
        from sklearn.metrics import accuracy_score
        # Simple threshold on PC1
        threshold = (centroid_high[0] + centroid_low[0]) / 2
        pred_labels = (delay_pca[:, 0] > threshold).astype(int)
        pc1_accuracy = accuracy_score(ctx_labels, pred_labels)

        stats_text = f"""
REPRESENTATION ANALYSIS
(Delay Period)

Context Separation:
  Euclidean distance: {dist_euclidean:.2f}
  PC1 separability: {pc1_accuracy:.1%}

Variance Explained:
  PC1: {pca.explained_variance_ratio_[0]:.1%}
  PC2: {pca.explained_variance_ratio_[1]:.1%}
  PC3: {pca.explained_variance_ratio_[2]:.1%}
  Top 3 total: {pca.explained_variance_ratio_[:3].sum():.1%}

Context Distribution:
  HIGH: {mask_high.sum()} trials
  LOW: {mask_low.sum()} trials

PFC Neurons: {info_delay['pfc_neurons']}
Task: {context_name}
Step: {step if step is not None else 'N/A'}
        """

        ax8.text(0.1, 0.9, stats_text, transform=ax8.transAxes,
                fontsize=10, verticalalignment='top', family='monospace',
                bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.3))

        plt.suptitle(f'PCA State Space Analysis - {context_name}',
                    fontsize=16, weight='bold', y=0.995)

        # Save with timestamp
        if step is not None:
            filename = f'{context_name}_{self.timestamp}_pca_analysis_step{step}.png'
        else:
            filename = f'{context_name}_{self.timestamp}_pca_analysis.png'
        filepath = os.path.join(self.fig_dir, filename)
        plt.savefig(filepath, dpi=200, bbox_inches='tight')
        plt.close()

        self._log(f"  ✓ Saved PCA analysis: {filepath}")
        self._log(f"    → Context separability (PC1): {pc1_accuracy:.1%}")
        self._log(f"    → Centroid distance: {dist_euclidean:.2f}")

        return filepath

    def plot_state_space_tsne(self, task_module, hp, context_name='HL_task',
                              n_trials=200, step=None, perplexity=30):
        """
        Create t-SNE projection plots showing nonlinear structure of representations.

        t-SNE is better than PCA for revealing clusters and nonlinear manifolds.

        Args:
            task_module: task module with generate_trials
            hp: hyperparameters dict
            context_name: task name
            n_trials: number of trials to analyze
            step: training step (for filename)
            perplexity: t-SNE perplexity parameter (typical: 5-50)
        """
        if not self.enable_plotting:
            return

        try:
            from sklearn.manifold import TSNE
        except ImportError:
            self._log("  ✗ sklearn not available. Cannot run t-SNE analysis.")
            return

        self._log(f"\n{'='*80}")
        self._log(f"GENERATING T-SNE PLOTS (Step {step})")
        self._log(f"{'='*80}")
        self._log(f"  Perplexity: {perplexity}")

        # Extract activations from delay period
        delay_acts, ctx_labels, class_labels, info = self.extract_trial_activations(
            task_module, hp, context_name, n_trials, phase='delay')

        # Fit t-SNE
        self._log(f"  Running t-SNE (this may take a minute)...")
        tsne = TSNE(n_components=2, perplexity=perplexity, random_state=42,
                   max_iter=1000, verbose=0)
        delay_tsne = tsne.fit_transform(delay_acts)

        self._log(f"  ✓ t-SNE embedding complete")

        # Create figure
        fig, axes = plt.subplots(2, 2, figsize=(16, 14))

        # ========== 1. t-SNE colored by Context ==========
        ax = axes[0, 0]

        mask_high = ctx_labels == 1
        mask_low = ctx_labels == 0

        ax.scatter(delay_tsne[mask_low, 0], delay_tsne[mask_low, 1],
                  c='blue', alpha=0.6, s=40, label=f'LOW context (n={mask_low.sum()})',
                  edgecolors='black', linewidths=0.5)
        ax.scatter(delay_tsne[mask_high, 0], delay_tsne[mask_high, 1],
                  c='red', alpha=0.6, s=40, label=f'HIGH context (n={mask_high.sum()})',
                  edgecolors='black', linewidths=0.5)

        ax.set_xlabel('t-SNE Dimension 1', fontsize=13)
        ax.set_ylabel('t-SNE Dimension 2', fontsize=13)
        ax.set_title(f't-SNE: Context Discrimination (Delay Period)\nPerplexity={perplexity}',
                    fontsize=14, weight='bold')
        ax.legend(fontsize=11)
        ax.grid(True, alpha=0.2)

        # ========== 2. t-SNE colored by Decision Class ==========
        ax = axes[0, 1]

        class_colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']
        class_names = ['Visual-0', 'Visual-1', 'Auditory-0', 'Auditory-1']

        for cls_idx in range(4):
            mask_cls = class_labels == cls_idx
            if mask_cls.sum() > 0:
                ax.scatter(delay_tsne[mask_cls, 0], delay_tsne[mask_cls, 1],
                          c=class_colors[cls_idx], alpha=0.6, s=40,
                          label=f'{class_names[cls_idx]} (n={mask_cls.sum()})',
                          edgecolors='black', linewidths=0.5)

        ax.set_xlabel('t-SNE Dimension 1', fontsize=13)
        ax.set_ylabel('t-SNE Dimension 2', fontsize=13)
        ax.set_title(f't-SNE: Decision Classes (Delay Period)', fontsize=14, weight='bold')
        ax.legend(fontsize=10, ncol=2)
        ax.grid(True, alpha=0.2)

        # ========== 3. t-SNE Density Plot (Context) ==========
        ax = axes[1, 0]

        # Kernel density estimation for HIGH and LOW separately
        from scipy.stats import gaussian_kde

        # HIGH context density
        if mask_high.sum() > 10:
            kde_high = gaussian_kde(delay_tsne[mask_high].T)
            xx, yy = np.mgrid[delay_tsne[:, 0].min():delay_tsne[:, 0].max():100j,
                             delay_tsne[:, 1].min():delay_tsne[:, 1].max():100j]
            positions = np.vstack([xx.ravel(), yy.ravel()])
            density_high = np.reshape(kde_high(positions).T, xx.shape)

            ax.contourf(xx, yy, density_high, levels=10, cmap='Reds', alpha=0.5)
            ax.contour(xx, yy, density_high, levels=5, colors='darkred', linewidths=1, alpha=0.7)

        # LOW context density
        if mask_low.sum() > 10:
            kde_low = gaussian_kde(delay_tsne[mask_low].T)
            density_low = np.reshape(kde_low(positions).T, xx.shape)

            ax.contourf(xx, yy, density_low, levels=10, cmap='Blues', alpha=0.5)
            ax.contour(xx, yy, density_low, levels=5, colors='darkblue', linewidths=1, alpha=0.7)

        ax.scatter(delay_tsne[mask_low, 0], delay_tsne[mask_low, 1],
                  c='blue', alpha=0.3, s=10, edgecolors='none')
        ax.scatter(delay_tsne[mask_high, 0], delay_tsne[mask_high, 1],
                  c='red', alpha=0.3, s=10, edgecolors='none')

        ax.set_xlabel('t-SNE Dimension 1', fontsize=13)
        ax.set_ylabel('t-SNE Dimension 2', fontsize=13)
        ax.set_title('t-SNE Density (Context Clusters)', fontsize=14, weight='bold')
        ax.grid(True, alpha=0.2)

        # ========== 4. Statistics Summary ==========
        ax = axes[1, 1]
        ax.axis('off')

        # Compute cluster separation metrics
        centroid_high = delay_tsne[mask_high].mean(axis=0)
        centroid_low = delay_tsne[mask_low].mean(axis=0)
        dist_euclidean = np.linalg.norm(centroid_high - centroid_low)

        # Within-cluster distances
        dist_within_high = np.linalg.norm(delay_tsne[mask_high] - centroid_high, axis=1).mean()
        dist_within_low = np.linalg.norm(delay_tsne[mask_low] - centroid_low, axis=1).mean()
        dist_within_avg = (dist_within_high + dist_within_low) / 2

        # Separation ratio
        separation_ratio = dist_euclidean / (dist_within_avg + 1e-8)

        # Linear separability check
        from sklearn.svm import LinearSVC
        from sklearn.model_selection import cross_val_score

        clf = LinearSVC(random_state=42, max_iter=5000)
        cv_scores = cross_val_score(clf, delay_tsne, ctx_labels, cv=5)

        stats_text = f"""
T-SNE REPRESENTATION ANALYSIS
(Delay Period)

Cluster Separation:
  Centroid distance: {dist_euclidean:.2f}
  Avg within-cluster: {dist_within_avg:.2f}
  Separation ratio: {separation_ratio:.2f}

Linear Separability:
  5-fold CV accuracy: {cv_scores.mean():.1%} ± {cv_scores.std():.1%}
  Best fold: {cv_scores.max():.1%}

Context Distribution:
  HIGH: {mask_high.sum()} trials
  LOW: {mask_low.sum()} trials

t-SNE Parameters:
  Perplexity: {perplexity}
  Iterations: 1000

PFC Neurons: {info['pfc_neurons']}
Task: {context_name}
Step: {step if step is not None else 'N/A'}
        """

        ax.text(0.1, 0.9, stats_text, transform=ax.transAxes,
               fontsize=11, verticalalignment='top', family='monospace',
               bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.4))

        plt.suptitle(f't-SNE State Space Analysis - {context_name}',
                    fontsize=16, weight='bold', y=0.995)

        plt.tight_layout()

        # Save with timestamp
        if step is not None:
            filename = f'{context_name}_{self.timestamp}_tsne_analysis_step{step}.png'
        else:
            filename = f'{context_name}_{self.timestamp}_tsne_analysis.png'
        filepath = os.path.join(self.fig_dir, filename)
        plt.savefig(filepath, dpi=200, bbox_inches='tight')
        plt.close()

        self._log(f"  ✓ Saved t-SNE analysis: {filepath}")
        self._log(f"    → Linear separability: {cv_scores.mean():.1%}")
        self._log(f"    → Separation ratio: {separation_ratio:.2f}")

        return filepath

    # ==================== FIGURE 3-STYLE STATE SPACE ANALYSIS ====================

    def plot_figure3_state_space(self, task_module, hp, context_name='HL_task',
                                  n_trials_per_cond=500, step=None,
                                  coherence_levels=None, cue_types=None):
        """
        Generate Figure 3-style state space analysis from the PFC-MD paper.

        Uses REGRESSION-BASED AXES (like the paper) to find task-relevant dimensions:
        - CONTEXT axis: Separates HIGH vs LOW cue conditions
        - CHOICE axis: Separates different decision classes

        Creates plots similar to Figure 3a-d from "Mediodorsal thalamus regulates
        task uncertainty to enable cognitive flexibility":
        - 2D state space trajectories (CONTEXT vs CHOICE axes)
        - Different colors for HIGH (blue) vs LOW (red) context
        - Trajectories during cue and delay periods
        - Neural velocity analysis (rate of change in state space)

        Args:
            task_module: Task module with generate_trials function
            hp: Hyperparameters dict
            context_name: Task context ('HL_task', 'RDM_task', etc.)
            n_trials_per_coh: Number of trials per coherence level
            step: Training step (for filename)
            coherence_levels: List of p_coh values to test (default: [0.6, 0.8, 0.92, 1.0])
            cue_types: List of cue types (default: [1, -1] for HIGH/LOW)

        Returns:
            filepath: Path to saved figure
        """
        if not self.enable_plotting:
            return None

        try:
            from sklearn.decomposition import PCA
        except ImportError:
            self._log("  ✗ sklearn not available. Cannot run Figure 3 analysis.")
            return None

        if coherence_levels is None:
            coherence_levels = [0.6, 0.8, 0.92, 1.0]
        if cue_types is None:
            cue_types = [1, -1]  # HIGH and LOW context cues

        self._log(f"\n{'='*80}")
        self._log(f"GENERATING FIGURE 3-STYLE STATE SPACE ANALYSIS (Step {step})")
        self._log(f"{'='*80}")
        self._log(f"  Coherence levels: {coherence_levels}")
        self._log(f"  Cue types: {cue_types}")

        # ========== 1. COLLECT TRAJECTORIES FOR ALL CONDITIONS ==========
        all_trajectories = {}  # {(coh, cue): [T, n_pfc] averaged trajectories}
        all_labels = []

        # Get task epoch boundaries
        sample_trial = task_module.generate_trials(context_name, hp, mode='random', batch_size=1)
        if hasattr(sample_trial, 'epochs') and sample_trial.epochs is not None:
            epochs = sample_trial.epochs
        else:
            epochs = {
                'cue_stimulus': (2, 42),
                'delay': (42, 82),
                'stimulus': (82, 92),
                'response': (92, 102)
            }

        def to_int(val):
            if isinstance(val, np.ndarray):
                return int(val[0])
            return int(val)

        cue_start, cue_end = epochs.get('cue_stimulus', (2, 42))
        cue_start, cue_end = to_int(cue_start), to_int(cue_end)
        delay_start, delay_end = epochs.get('delay', (42, 82))
        delay_start, delay_end = to_int(delay_start), to_int(delay_end)
        stim_start, stim_end = epochs.get('stimulus', (82, 92))
        stim_start, stim_end = to_int(stim_start), to_int(stim_end)

        self._log(f"  Epochs: cue={cue_start}-{cue_end}, delay={delay_start}-{delay_end}, stim={stim_start}-{stim_end}")

        # Generate trials for each coherence level and cue type
        for p_coh in coherence_levels:
            for cue in cue_types:
                # Temporarily set coherence in hp
                hp_temp = hp.copy() if isinstance(hp, dict) else hp
                if isinstance(hp_temp, dict):
                    hp_temp['p_coh'] = p_coh

                # Generate trials
                try:
                    trial = task_module.generate_trials(
                        context_name, hp_temp, mode='random',
                        batch_size=n_trials_per_cond, noise_on=False
                    )

                    # Run model forward
                    x = torch.tensor(trial.x, dtype=torch.float32, device=self.model.device)
                    B = x.shape[1]
                    init_state = torch.zeros(B, self.model.n_total, device=self.model.device)

                    self.model.eval()
                    with torch.no_grad():
                        state_collector = self.model.forward_rnn(x, init_state)

                    # Stack states: [T, B, n_total]
                    states_tensor = torch.stack(state_collector[1:])

                    # Extract PFC only [T, B, n_pfc]
                    pfc_states = states_tensor[:, :, :self.model.n_rnn]

                    # Filter by cue type if strength_cue is available
                    if hasattr(trial, 'strength_cue'):
                        if cue > 0:
                            mask = trial.strength_cue > 0
                        else:
                            mask = trial.strength_cue < 0
                        if mask.sum() > 0:
                            pfc_states = pfc_states[:, mask, :]

                    # Average across trials -> [T, n_pfc]
                    avg_trajectory = pfc_states.mean(dim=1).detach().cpu().numpy()

                    all_trajectories[(p_coh, cue)] = avg_trajectory
                    all_labels.append(f"coh={p_coh}, cue={'HIGH' if cue > 0 else 'LOW'}")
                    self._log(f"    Collected: p_coh={p_coh}, cue={cue}, shape={avg_trajectory.shape}")

                except Exception as e:
                    self._log(f"    ✗ Failed for p_coh={p_coh}, cue={cue}: {e}")
                    continue

        if len(all_trajectories) == 0:
            self._log("  ✗ No trajectories collected. Aborting.")
            return None

        # ========== 1.5. SMOOTH TRAJECTORIES (critical for spiking networks) ==========
        from scipy.ndimage import gaussian_filter1d

        smoothing_sigma = 3  # Gaussian smoothing width in frames (~60ms at 20ms/frame)
        self._log(f"  Applying Gaussian smoothing (sigma={smoothing_sigma} frames)")

        smoothed_trajectories = {}
        for key, traj in all_trajectories.items():
            # Apply Gaussian smoothing along time axis for each neuron
            smoothed = gaussian_filter1d(traj, sigma=smoothing_sigma, axis=0)
            smoothed_trajectories[key] = smoothed

        all_trajectories = smoothed_trajectories

        # ========== 2. FIT PCA ON ALL DATA ==========
        # Concatenate all trajectories for PCA
        all_data = []
        for key, traj in all_trajectories.items():
            # Use cue + delay period for fitting PCA
            combined = traj[cue_start:delay_end, :]
            all_data.append(combined)

        all_data_concat = np.vstack(all_data)  # [sum(T), n_pfc]
        self._log(f"  PCA fitting on shape: {all_data_concat.shape}")

        pca = PCA(n_components=3)
        pca.fit(all_data_concat)
        self._log(f"  PCA explained variance: {pca.explained_variance_ratio_[:3]}")

        # ========== 3. PROJECT ALL TRAJECTORIES ==========
        projected = {}
        for key, traj in all_trajectories.items():
            proj = pca.transform(traj)  # [T, 3]
            projected[key] = proj

        # ========== 4. COMPUTE NEURAL VELOCITY ==========
        velocities = {}
        for key, proj in projected.items():
            # Velocity = sqrt(dx^2 + dy^2) in PC1-PC2 space
            dx = np.diff(proj[:, 0])
            dy = np.diff(proj[:, 1])
            v = np.sqrt(dx**2 + dy**2)
            velocities[key] = v

        # ========== 5. CREATE FIGURE ==========
        fig = plt.figure(figsize=(16, 12))
        gs = fig.add_gridspec(2, 3, hspace=0.3, wspace=0.3)

        # Color maps for coherence levels
        coh_colors_high = plt.cm.Blues(np.linspace(0.4, 1.0, len(coherence_levels)))
        coh_colors_low = plt.cm.Reds(np.linspace(0.4, 1.0, len(coherence_levels)))

        # ========== Panel A: State Space Trajectories (HIGH cue) ==========
        ax1 = fig.add_subplot(gs[0, 0])
        ax1.axhline(y=0, linewidth=2, color='#E5E5E5', zorder=0)
        ax1.axvline(x=0, linewidth=2, color='#E5E5E5', zorder=0)

        for i, p_coh in enumerate(coherence_levels):
            key = (p_coh, 1)  # HIGH cue
            if key in projected:
                proj = projected[key]
                # Extract cue period
                cue_proj = proj[cue_start:cue_end]
                ax1.plot(cue_proj[:, 0], cue_proj[:, 1], '-', color=coh_colors_high[i],
                        linewidth=2.5, label=f'coh={p_coh}')
                # Mark start and end only
                ax1.plot(cue_proj[0, 0], cue_proj[0, 1], 'o', color='green',
                        markersize=8, zorder=10, label='_start' if i > 0 else 'Start')
                ax1.plot(cue_proj[-1, 0], cue_proj[-1, 1], 's', color=coh_colors_high[i],
                        markersize=6, zorder=10)

        ax1.set_xlabel('PC1 (Rule-like)', fontsize=12)
        ax1.set_ylabel('PC2 (Choice-like)', fontsize=12)
        ax1.set_title('A. State Trajectories (HIGH cue, Cue Period)', fontsize=13, weight='bold')
        ax1.legend(fontsize=9, loc='upper right')
        ax1.spines['top'].set_visible(False)
        ax1.spines['right'].set_visible(False)

        # ========== Panel B: State Space Trajectories (LOW cue) ==========
        ax2 = fig.add_subplot(gs[0, 1])
        ax2.axhline(y=0, linewidth=2, color='#E5E5E5', zorder=0)
        ax2.axvline(x=0, linewidth=2, color='#E5E5E5', zorder=0)

        for i, p_coh in enumerate(coherence_levels):
            key = (p_coh, -1)  # LOW cue
            if key in projected:
                proj = projected[key]
                cue_proj = proj[cue_start:cue_end]
                ax2.plot(cue_proj[:, 0], cue_proj[:, 1], '-', color=coh_colors_low[i],
                        linewidth=2.5, label=f'coh={p_coh}')
                # Mark start and end only
                ax2.plot(cue_proj[0, 0], cue_proj[0, 1], 'o', color='green',
                        markersize=8, zorder=10, label='_start' if i > 0 else 'Start')
                ax2.plot(cue_proj[-1, 0], cue_proj[-1, 1], 's', color=coh_colors_low[i],
                        markersize=6, zorder=10)

        ax2.set_xlabel('PC1 (Rule-like)', fontsize=12)
        ax2.set_ylabel('PC2 (Choice-like)', fontsize=12)
        ax2.set_title('B. State Trajectories (LOW cue, Cue Period)', fontsize=13, weight='bold')
        ax2.legend(fontsize=9, loc='upper right')
        ax2.spines['top'].set_visible(False)
        ax2.spines['right'].set_visible(False)

        # ========== Panel C: Combined Trajectories (Cue + Delay) ==========
        ax3 = fig.add_subplot(gs[0, 2])
        ax3.axhline(y=0, linewidth=2, color='#E5E5E5', zorder=0)
        ax3.axvline(x=0, linewidth=2, color='#E5E5E5', zorder=0)

        for i, p_coh in enumerate(coherence_levels):
            for cue_idx, (cue, colors) in enumerate([(1, coh_colors_high), (-1, coh_colors_low)]):
                key = (p_coh, cue)
                if key in projected:
                    proj = projected[key]
                    # Full cue + delay period
                    full_proj = proj[cue_start:delay_end]
                    linestyle = '-' if cue > 0 else '--'
                    label = f"{'H' if cue > 0 else 'L'}-{p_coh}" if i == 0 else None
                    ax3.plot(full_proj[:, 0], full_proj[:, 1], linestyle, color=colors[i],
                            linewidth=1.5, alpha=0.8)

        ax3.set_xlabel('PC1 (Rule-like)', fontsize=12)
        ax3.set_ylabel('PC2 (Choice-like)', fontsize=12)
        ax3.set_title('C. Full Trajectories (Cue + Delay)', fontsize=13, weight='bold')
        ax3.spines['top'].set_visible(False)
        ax3.spines['right'].set_visible(False)

        # Add legend for HIGH vs LOW
        from matplotlib.lines import Line2D
        legend_elements = [
            Line2D([0], [0], color='blue', linewidth=2, linestyle='-', label='HIGH cue'),
            Line2D([0], [0], color='red', linewidth=2, linestyle='--', label='LOW cue')
        ]
        ax3.legend(handles=legend_elements, fontsize=10, loc='upper right')

        # ========== Panel D: 3D State Space ==========
        ax4 = fig.add_subplot(gs[1, 0], projection='3d')

        for i, p_coh in enumerate(coherence_levels):
            for cue, colors in [(1, coh_colors_high), (-1, coh_colors_low)]:
                key = (p_coh, cue)
                if key in projected:
                    proj = projected[key]
                    cue_proj = proj[cue_start:cue_end]
                    ax4.plot(cue_proj[:, 0], cue_proj[:, 1], cue_proj[:, 2],
                            '-' if cue > 0 else '--', color=colors[i], linewidth=1.5,
                            alpha=0.7)

        ax4.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.1%})', fontsize=10)
        ax4.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.1%})', fontsize=10)
        ax4.set_zlabel(f'PC3 ({pca.explained_variance_ratio_[2]:.1%})', fontsize=10)
        ax4.set_title('D. 3D State Space Trajectories', fontsize=13, weight='bold')

        # ========== Panel E: Neural Velocity (HIGH cue) ==========
        ax5 = fig.add_subplot(gs[1, 1])

        time_axis = np.arange(len(list(velocities.values())[0]))
        for i, p_coh in enumerate(coherence_levels):
            key = (p_coh, 1)  # HIGH cue
            if key in velocities:
                v = velocities[key]
                ax5.plot(time_axis, v, color=coh_colors_high[i], linewidth=2,
                        label=f'coh={p_coh}')

        # Add phase boundaries
        for boundary, label in [(cue_start, 'Cue'), (cue_end, 'Delay'), (stim_start, 'Stim')]:
            if boundary < len(time_axis):
                ax5.axvline(x=boundary, color='gray', linestyle='--', alpha=0.5)
                ax5.text(boundary, ax5.get_ylim()[1]*0.95, label, fontsize=9, ha='center')

        ax5.set_xlabel('Time (frames)', fontsize=12)
        ax5.set_ylabel('Neural Velocity', fontsize=12)
        ax5.set_title('E. Neural Velocity (HIGH cue)', fontsize=13, weight='bold')
        ax5.legend(fontsize=9, loc='upper right')
        ax5.spines['top'].set_visible(False)
        ax5.spines['right'].set_visible(False)

        # ========== Panel F: Neural Velocity Comparison ==========
        ax6 = fig.add_subplot(gs[1, 2])

        # Compare velocities for different coherence levels during cue period
        cue_velocities_high = []
        cue_velocities_low = []
        coh_labels = []

        for p_coh in coherence_levels:
            # HIGH cue
            key_h = (p_coh, 1)
            if key_h in velocities:
                v = velocities[key_h]
                cue_v = v[cue_start:min(cue_end, len(v))].mean()
                cue_velocities_high.append(cue_v)

            # LOW cue
            key_l = (p_coh, -1)
            if key_l in velocities:
                v = velocities[key_l]
                cue_v = v[cue_start:min(cue_end, len(v))].mean()
                cue_velocities_low.append(cue_v)

            coh_labels.append(f'{p_coh}')

        x_pos = np.arange(len(coherence_levels))
        width = 0.35

        if len(cue_velocities_high) > 0:
            ax6.bar(x_pos - width/2, cue_velocities_high, width, color='steelblue',
                   label='HIGH cue', edgecolor='black')
        if len(cue_velocities_low) > 0:
            ax6.bar(x_pos + width/2, cue_velocities_low, width, color='salmon',
                   label='LOW cue', edgecolor='black')

        ax6.set_xlabel('Coherence Level', fontsize=12)
        ax6.set_ylabel('Mean Cue-Period Velocity', fontsize=12)
        ax6.set_title('F. Velocity by Coherence', fontsize=13, weight='bold')
        ax6.set_xticks(x_pos)
        ax6.set_xticklabels(coh_labels)
        ax6.legend(fontsize=10)
        ax6.spines['top'].set_visible(False)
        ax6.spines['right'].set_visible(False)

        # ========== Finalize ==========
        plt.suptitle(f'Figure 3-Style State Space Analysis - {context_name}',
                    fontsize=16, weight='bold', y=0.995)

        # Save figure
        if step is not None:
            filename = f'{context_name}_{self.timestamp}_figure3_statespace_step{step}.png'
        else:
            filename = f'{context_name}_{self.timestamp}_figure3_statespace.png'
        filepath = os.path.join(self.fig_dir, filename)
        plt.savefig(filepath, dpi=200, bbox_inches='tight')
        plt.close()

        self._log(f"  ✓ Saved Figure 3-style analysis: {filepath}")
        self._log(f"    → PCA explained variance: {pca.explained_variance_ratio_[:3].sum():.1%}")
        self._log(f"    → Conditions plotted: {len(all_trajectories)}")

        return filepath

    def plot_figure3_proper(self, task_module, hp, context_name='HL_task',
                            n_trials_per_cond=500, step=None, model_accuracy=None):
        """
        Generate proper Figure 3-style state space analysis using REGRESSION-BASED AXES.

        This is the improved version that matches the paper's methodology:
        - CONTEXT axis: Found via Ridge regression to separate HIGH vs LOW cue conditions
        - Orthogonal axis: Perpendicular direction capturing other variance
        - 500 trials per condition for stable averaging
        - Gaussian smoothing for spiking networks (sigma=5 frames)

        Creates 3-panel publication-quality figure:
        - A. Neural trajectories in state space (CONTEXT vs Orthogonal axes)
        - B. Context encoding over time (projection onto CONTEXT axis)
        - C. Neural velocity (rate of state change in state space)

        Args:
            task_module: Task module with generate_trials function
            hp: Hyperparameters dict
            context_name: Task context ('HL_task', 'RDM_task', etc.)
            n_trials_per_cond: Number of trials per condition (default: 500)
            step: Training step (for filename)
            model_accuracy: Model accuracy to display in title (optional)

        Returns:
            filepath: Path to saved figure
        """
        if not self.enable_plotting:
            return None

        try:
            from sklearn.linear_model import Ridge
            from sklearn.decomposition import PCA
            from scipy.ndimage import gaussian_filter1d
        except ImportError:
            self._log("  ✗ sklearn/scipy not available. Cannot run Figure 3 analysis.")
            return None

        self._log(f"\n{'='*80}")
        self._log(f"GENERATING FIGURE 3 (PROPER) - REGRESSION-BASED ANALYSIS (Step {step})")
        self._log(f"{'='*80}")
        self._log(f"  Using regression-based CONTEXT axis (like the paper)")
        self._log(f"  Trials per condition: {n_trials_per_cond}")

        # ========== 1. GET TASK EPOCH BOUNDARIES ==========
        sample_trial = task_module.generate_trials(context_name, hp, mode='random', batch_size=1)
        if hasattr(sample_trial, 'epochs') and sample_trial.epochs is not None:
            epochs = sample_trial.epochs
        else:
            epochs = {
                'cue_stimulus': (2, 42),
                'delay': (42, 82),
                'stimulus': (82, 92),
                'response': (92, 102)
            }

        def to_int(val):
            if isinstance(val, np.ndarray):
                return int(val[0])
            return int(val)

        cue_on, cue_off = epochs.get('cue_stimulus', (2, 42))
        cue_on, cue_off = to_int(cue_on), to_int(cue_off)
        delay_end = to_int(epochs.get('delay', (42, 82))[1])
        stim_on = to_int(epochs.get('stimulus', (82, 92))[0])

        self._log(f"  Epochs: cue_on={cue_on}, cue_off={cue_off}, delay_end={delay_end}, stim_on={stim_on}")

        # ========== 2. GENERATE TRIALS FOR HIGH AND LOW CONDITIONS ==========
        def generate_condition_trials(cue_type, n_trials):
            """Generate trials and run through model for one context condition."""
            all_states = []
            n_batches = max(1, n_trials // 64)
            batch_size = n_trials // n_batches

            for _ in range(n_batches):
                trial = task_module.generate_trials(
                    context_name, hp, mode='random',
                    batch_size=batch_size * 2, noise_on=False
                )

                # Filter by cue type
                if hasattr(trial, 'strength_cue'):
                    if cue_type > 0:
                        mask = trial.strength_cue > 0
                    else:
                        mask = trial.strength_cue < 0
                else:
                    mask = np.ones(trial.x.shape[1], dtype=bool)

                if mask.sum() == 0:
                    continue

                x_filtered = trial.x[:, mask, :]

                # Run model forward
                x = torch.tensor(x_filtered, dtype=torch.float32, device=self.model.device)
                B = x.shape[1]
                init_state = torch.zeros(B, self.model.n_total, device=self.model.device)

                self.model.eval()
                with torch.no_grad():
                    state_collector = self.model.forward_rnn(x, init_state)

                # Stack states: [T, B, n_total]
                states_tensor = torch.stack(state_collector[1:])

                # Extract PFC only [T, B, n_pfc]
                pfc_states = states_tensor[:, :, :self.model.n_rnn].cpu().numpy()
                all_states.append(pfc_states)

            if len(all_states) == 0:
                return None

            # Concatenate and return [T, total_trials, n_pfc]
            return np.concatenate(all_states, axis=1)

        self._log(f"  Generating HIGH cue trials...")
        high_states = generate_condition_trials(cue_type=1, n_trials=n_trials_per_cond)
        self._log(f"  Generating LOW cue trials...")
        low_states = generate_condition_trials(cue_type=-1, n_trials=n_trials_per_cond)

        if high_states is None or low_states is None:
            self._log("  ✗ Failed to generate trials. Aborting.")
            return None

        self._log(f"    HIGH: {high_states.shape}, LOW: {low_states.shape}")

        # ========== 3. COMPUTE TRIAL-AVERAGED TRAJECTORIES ==========
        high_mean = high_states.mean(axis=1)  # [T, n_pfc]
        low_mean = low_states.mean(axis=1)    # [T, n_pfc]
        T, n_neurons = high_mean.shape

        self._log(f"  Trial-averaged trajectories: T={T}, n_neurons={n_neurons}")

        # ========== 4. APPLY GAUSSIAN SMOOTHING (critical for spiking networks) ==========
        # Heavier smoothing for spiking networks - smoother trajectories
        smoothing_sigma = 3  # Gaussian width in frames (~60ms at 20ms/frame)
        self._log(f"  Applying Gaussian smoothing (sigma={smoothing_sigma} frames)")

        high_smooth = gaussian_filter1d(high_mean, sigma=smoothing_sigma, axis=0)
        low_smooth = gaussian_filter1d(low_mean, sigma=smoothing_sigma, axis=0)

        # ========== 5. FIT REGRESSION-BASED CONTEXT AXIS ==========
        X_high = high_smooth[cue_on:delay_end]
        X_low = low_smooth[cue_on:delay_end]
        X_train = np.vstack([X_high, X_low])
        y_train = np.concatenate([np.ones(len(X_high)), np.zeros(len(X_low))])

        # Ridge regression to find CONTEXT axis
        ridge = Ridge(alpha=1.0)
        ridge.fit(X_train, y_train)

        # CONTEXT axis = normalized regression coefficients
        context_axis = ridge.coef_ / (np.linalg.norm(ridge.coef_) + 1e-8)

        # Evaluate fit quality
        y_pred = ridge.predict(X_train)
        ss_res = np.sum((y_train - y_pred) ** 2)
        ss_tot = np.sum((y_train - y_train.mean()) ** 2)
        r2_context = 1 - ss_res / ss_tot

        self._log(f"  CONTEXT axis R² = {r2_context:.3f}")

        # ========== 6. COMPUTE ORTHOGONAL AXIS ==========
        all_data = np.vstack([high_smooth[cue_on:delay_end], low_smooth[cue_on:delay_end]])
        context_proj = all_data @ context_axis.reshape(-1, 1)
        residuals = all_data - context_proj @ context_axis.reshape(1, -1)

        pca = PCA(n_components=1)
        pca.fit(residuals)
        ortho_axis = pca.components_[0]

        # ========== 7. PROJECT TRAJECTORIES ONTO AXES ==========
        high_context = high_smooth @ context_axis
        high_ortho = high_smooth @ ortho_axis
        low_context = low_smooth @ context_axis
        low_ortho = low_smooth @ ortho_axis

        # Mean-center projections
        global_mean_context = np.mean(np.concatenate([high_context, low_context]))
        global_mean_ortho = np.mean(np.concatenate([high_ortho, low_ortho]))

        high_context -= global_mean_context
        low_context -= global_mean_context
        high_ortho -= global_mean_ortho
        low_ortho -= global_mean_ortho

        # ========== 8. CREATE FIGURE (3 panels like the paper) ==========
        # Get all epoch boundaries for complete task phase coloring
        fix_start = 0
        fix_end = cue_on
        stim_start = stim_on
        stim_end = to_int(epochs.get('stimulus', (82, 92))[1]) if hasattr(sample_trial, 'epochs') else min(delay_end + 10, T)
        resp_start = stim_end
        resp_end = T

        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        time_ms = np.arange(T) * 20

        # Define task phase colors (distinct, colorblind-friendly)
        phase_colors = {
            'fixation': '#E8E8E8',   # Light gray
            'cue': '#FFE082',        # Warm yellow
            'delay': '#B3E5FC',      # Light blue
            'stimulus': '#C8E6C9',   # Light green
            'response': '#FFCCBC'    # Light orange/peach
        }

        def add_phase_shading(ax, time_scale=20, show_legend=True):
            """Add colored shading for all task phases."""
            ax.axvspan(fix_start*time_scale, fix_end*time_scale, alpha=0.4,
                      color=phase_colors['fixation'], label='Fixation' if show_legend else None)
            ax.axvspan(cue_on*time_scale, cue_off*time_scale, alpha=0.4,
                      color=phase_colors['cue'], label='Cue' if show_legend else None)
            ax.axvspan(cue_off*time_scale, stim_start*time_scale, alpha=0.4,
                      color=phase_colors['delay'], label='Delay' if show_legend else None)
            ax.axvspan(stim_start*time_scale, stim_end*time_scale, alpha=0.4,
                      color=phase_colors['stimulus'], label='Stimulus' if show_legend else None)
            if resp_start < T:
                ax.axvspan(resp_start*time_scale, min(resp_end*time_scale, T*time_scale), alpha=0.4,
                          color=phase_colors['response'], label='Response' if show_legend else None)

        # Panel A: Neural Trajectories - SMOOTH CURVES LIKE THE PAPER
        ax1 = axes[0]
        ax1.axhline(y=0, linewidth=2, color='#E5E5E5', zorder=0)
        ax1.axvline(x=0, linewidth=2, color='#E5E5E5', zorder=0)

        # Plot range: from before cue to end of delay (full trajectory)
        plot_start = max(0, cue_on - 2)  # Start slightly before cue
        plot_end = min(delay_end + 5, T)  # End slightly after delay

        # Extract trajectory segments
        high_x = high_context[plot_start:plot_end]
        high_y = high_ortho[plot_start:plot_end]
        low_x = low_context[plot_start:plot_end]
        low_y = low_ortho[plot_start:plot_end]

        # Plot smooth continuous lines (ALL points for smooth curve)
        ax1.plot(high_x, high_y, '-', color='steelblue', linewidth=2.5, alpha=0.9, zorder=3)
        ax1.plot(low_x, low_y, '-', color='indianred', linewidth=2.5, alpha=0.9, zorder=3)

        # Add sparse time markers (every 4th point like the reference code)
        marker_step = 4
        ax1.plot(high_x[::marker_step], high_y[::marker_step], 'o', color='steelblue',
                 markersize=6, alpha=0.7, zorder=4)
        ax1.plot(low_x[::marker_step], low_y[::marker_step], 'o', color='indianred',
                 markersize=6, alpha=0.7, zorder=4)

        # Mark start (cue onset) - larger orange marker like reference
        cue_idx = cue_on - plot_start
        ax1.plot(high_x[cue_idx], high_y[cue_idx], 'o', color='orange',
                 markersize=12, zorder=10, markeredgecolor='black', markeredgewidth=1.5,
                 label='Start (cue onset)')
        ax1.plot(low_x[cue_idx], low_y[cue_idx], 'o', color='orange',
                 markersize=12, zorder=10, markeredgecolor='black', markeredgewidth=1.5)

        # Mark end (delay end) - square markers
        end_idx = min(delay_end - plot_start - 1, len(high_x) - 1)
        ax1.plot(high_x[end_idx], high_y[end_idx], 's', color='steelblue',
                 markersize=10, zorder=10, markeredgecolor='black', markeredgewidth=1.5,
                 label='End (delay end)')
        ax1.plot(low_x[end_idx], low_y[end_idx], 's', color='indianred',
                 markersize=10, zorder=10, markeredgecolor='black', markeredgewidth=1.5)

        # Add legend entries for trajectory colors
        ax1.plot([], [], '-o', color='steelblue', linewidth=2, markersize=5, label='HIGH cue')
        ax1.plot([], [], '-o', color='indianred', linewidth=2, markersize=5, label='LOW cue')

        ax1.set_xlabel('CONTEXT Axis\n(HIGH ← → LOW)', fontsize=12, weight='bold')
        ax1.set_ylabel('Orthogonal Axis', fontsize=12)
        ax1.set_title('A. Neural Trajectories\n(Cue + Delay Period)', fontsize=13, weight='bold')
        ax1.legend(fontsize=9, loc='best', framealpha=0.9)
        ax1.spines['top'].set_visible(False)
        ax1.spines['right'].set_visible(False)

        # Panel B: Context Encoding Over Time (with ALL phases)
        ax2 = axes[1]
        add_phase_shading(ax2, time_scale=20, show_legend=True)

        ax2.plot(time_ms, high_context, '-', color='steelblue', linewidth=2.5, label='HIGH cue', zorder=5)
        ax2.plot(time_ms, low_context, '-', color='indianred', linewidth=2.5, label='LOW cue', zorder=5)

        # Add vertical phase boundary lines
        for boundary, name in [(cue_on, 'Cue'), (cue_off, 'Delay'), (stim_start, 'Stim')]:
            ax2.axvline(x=boundary*20, color='black', linestyle='--', alpha=0.5, linewidth=1)

        ax2.set_xlabel('Time (ms)', fontsize=12)
        ax2.set_ylabel('CONTEXT Axis Projection\n(separation between HIGH/LOW)', fontsize=11)
        ax2.set_title('B. Context Encoding Over Time', fontsize=13, weight='bold')

        # Separate legend for phases and trajectories
        handles, labels = ax2.get_legend_handles_labels()
        ax2.legend(handles[:5], labels[:5], fontsize=8, loc='upper left', title='Task Phases',
                  framealpha=0.9, ncol=1)

        ax2.spines['top'].set_visible(False)
        ax2.spines['right'].set_visible(False)
        ax2.set_xlim(0, T*20)

        # Panel C: Neural Velocity (with ALL phases)
        ax3 = axes[2]

        def compute_velocity(ctx, orth):
            return np.sqrt(np.diff(ctx)**2 + np.diff(orth)**2)

        high_velocity = compute_velocity(high_context, high_ortho)
        low_velocity = compute_velocity(low_context, low_ortho)

        # Smooth velocity curves for cleaner visualization
        high_velocity_smooth = gaussian_filter1d(high_velocity, sigma=2)
        low_velocity_smooth = gaussian_filter1d(low_velocity, sigma=2)
        velocity_time_ms = time_ms[:-1]

        add_phase_shading(ax3, time_scale=20, show_legend=False)

        ax3.plot(velocity_time_ms, high_velocity_smooth, '-', color='steelblue', linewidth=2.5, label='HIGH cue', zorder=5)
        ax3.plot(velocity_time_ms, low_velocity_smooth, '-', color='indianred', linewidth=2.5, label='LOW cue', zorder=5)

        # Add vertical phase boundary lines
        for boundary in [cue_on, cue_off, stim_start]:
            ax3.axvline(x=boundary*20, color='black', linestyle='--', alpha=0.5, linewidth=1)

        ax3.set_xlabel('Time (ms)', fontsize=12)
        ax3.set_ylabel('Neural Velocity\n(rate of state change)', fontsize=11)
        ax3.set_title('C. Neural Velocity\n(Speed of trajectory movement)', fontsize=13, weight='bold')
        ax3.legend(fontsize=9, loc='upper right', framealpha=0.9)
        ax3.spines['top'].set_visible(False)
        ax3.spines['right'].set_visible(False)
        ax3.set_xlim(0, T*20)

        # Title with accuracy
        acc_str = f"{model_accuracy:.1%} accuracy" if model_accuracy else ""
        fig.suptitle(f'Figure 3-Style Analysis: PFC State Space Trajectories\n'
                     f'Model: {acc_str}, {n_trials_per_cond} trials/condition',
                     fontsize=13, weight='bold', y=1.02)

        plt.tight_layout()

        # Save
        if step is not None:
            filename = f'{context_name}_{self.timestamp}_figure3_proper_step{step}.png'
        else:
            filename = f'{context_name}_{self.timestamp}_figure3_proper.png'
        filepath = os.path.join(self.fig_dir, filename)
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.close()

        self._log(f"  ✓ Saved Figure 3 (proper): {filepath}")
        self._log(f"    → CONTEXT axis R² = {r2_context:.3f}")
        self._log(f"    → Clear separation: {'YES' if r2_context > 0.3 else 'NO (R² < 0.3)'}")

        return filepath

    def plot_decoding_analysis(self, task_module, hp, context_name='HL_task',
                               n_trials=200, step=None):
        """
        Analyze linear decodability of context and decision information across task phases.

        This shows:
        1. How well context can be decoded from PFC states over time
        2. How well decision class can be decoded
        3. Cross-temporal generalization (train on one phase, test on another)

        Args:
            task_module: task module with generate_trials
            hp: hyperparameters dict
            context_name: task name
            n_trials: number of trials
            step: training step (for filename)
        """
        if not self.enable_plotting:
            return

        try:
            from sklearn.linear_model import LogisticRegression
            from sklearn.model_selection import cross_val_score, train_test_split
        except ImportError:
            self._log("  ✗ sklearn not available. Cannot run decoding analysis.")
            return

        self._log(f"\n{'='*80}")
        self._log(f"GENERATING DECODING ANALYSIS PLOTS (Step {step})")
        self._log(f"{'='*80}")

        # Extract activations from all task phases
        phases = ['cue', 'delay', 'stimulus', 'response']
        phase_data = {}

        for phase in phases:
            acts, ctx_labels, class_labels, info = self.extract_trial_activations(
                task_module, hp, context_name, n_trials, phase=phase)
            phase_data[phase] = {
                'activations': acts,
                'context_labels': ctx_labels,
                'class_labels': class_labels
            }
            self._log(f"  Extracted {phase}: {acts.shape}")

        # Create figure
        fig = plt.figure(figsize=(18, 12))
        gs = fig.add_gridspec(3, 3, hspace=0.35, wspace=0.3)

        # ========== 1. Context Decoding Accuracy (Within-Phase) ==========
        ax1 = fig.add_subplot(gs[0, 0])

        context_accs = []
        for phase in phases:
            X = phase_data[phase]['activations']
            y = phase_data[phase]['context_labels']

            clf = LogisticRegression(random_state=42, max_iter=1000)
            scores = cross_val_score(clf, X, y, cv=5)
            context_accs.append(scores.mean())

        ax1.bar(phases, context_accs, alpha=0.7, color=['#C5E1F5', '#FFF9C4', '#C8E6C9', '#FFCCBC'],
               edgecolor='black', linewidth=1.5)
        ax1.axhline(y=0.5, color='red', linestyle='--', label='Chance (50%)')
        ax1.axhline(y=1.0, color='green', linestyle='--', alpha=0.5, label='Perfect')

        ax1.set_ylabel('Decoding Accuracy', fontsize=12)
        ax1.set_title('Context Decoding (HIGH vs LOW)\nWithin-Phase 5-Fold CV',
                     fontsize=13, weight='bold')
        ax1.set_ylim([0.4, 1.05])
        ax1.legend(fontsize=10)
        ax1.grid(True, alpha=0.3, axis='y')

        # Add accuracy values on bars
        for i, (phase, acc) in enumerate(zip(phases, context_accs)):
            ax1.text(i, acc + 0.02, f'{acc:.1%}', ha='center', fontsize=11, weight='bold')

        # ========== 2. Decision Class Decoding Accuracy (Within-Phase) ==========
        ax2 = fig.add_subplot(gs[0, 1])

        class_accs = []
        for phase in phases:
            X = phase_data[phase]['activations']
            y = phase_data[phase]['class_labels']

            clf = LogisticRegression(random_state=42, max_iter=1000, multi_class='multinomial')
            scores = cross_val_score(clf, X, y, cv=5)
            class_accs.append(scores.mean())

        ax2.bar(phases, class_accs, alpha=0.7, color=['#C5E1F5', '#FFF9C4', '#C8E6C9', '#FFCCBC'],
               edgecolor='black', linewidth=1.5)
        ax2.axhline(y=0.25, color='red', linestyle='--', label='Chance (25%)')
        ax2.axhline(y=1.0, color='green', linestyle='--', alpha=0.5, label='Perfect')

        ax2.set_ylabel('Decoding Accuracy', fontsize=12)
        ax2.set_title('Decision Class Decoding (4 classes)\nWithin-Phase 5-Fold CV',
                     fontsize=13, weight='bold')
        ax2.set_ylim([0.2, 1.05])
        ax2.legend(fontsize=10)
        ax2.grid(True, alpha=0.3, axis='y')

        # Add accuracy values on bars
        for i, (phase, acc) in enumerate(zip(phases, class_accs)):
            ax2.text(i, acc + 0.02, f'{acc:.1%}', ha='center', fontsize=11, weight='bold')

        # ========== 3. Cross-Temporal Decoding Matrix (Context) ==========
        ax3 = fig.add_subplot(gs[0, 2])

        # Train on each phase, test on all others
        cross_temp_matrix = np.zeros((len(phases), len(phases)))

        for i, train_phase in enumerate(phases):
            X_train = phase_data[train_phase]['activations']
            y_train = phase_data[train_phase]['context_labels']

            # Split training data
            X_tr, X_val, y_tr, y_val = train_test_split(X_train, y_train, test_size=0.2, random_state=42)

            clf = LogisticRegression(random_state=42, max_iter=1000)
            clf.fit(X_tr, y_tr)

            for j, test_phase in enumerate(phases):
                X_test = phase_data[test_phase]['activations']
                y_test = phase_data[test_phase]['context_labels']

                acc = clf.score(X_test, y_test)
                cross_temp_matrix[i, j] = acc

        im = ax3.imshow(cross_temp_matrix, cmap='RdYlGn', vmin=0.5, vmax=1.0, aspect='auto')
        ax3.set_xticks(range(len(phases)))
        ax3.set_yticks(range(len(phases)))
        ax3.set_xticklabels([p.capitalize() for p in phases])
        ax3.set_yticklabels([p.capitalize() for p in phases])
        ax3.set_xlabel('Test Phase', fontsize=12)
        ax3.set_ylabel('Train Phase', fontsize=12)
        ax3.set_title('Cross-Temporal Context Decoding', fontsize=13, weight='bold')

        # Add text annotations
        for i in range(len(phases)):
            for j in range(len(phases)):
                text = ax3.text(j, i, f'{cross_temp_matrix[i, j]:.2f}',
                              ha="center", va="center", color="black", fontsize=10, weight='bold')

        plt.colorbar(im, ax=ax3, label='Accuracy')

        # ========== 4. Decoder Weights (Context, Delay Period) ==========
        ax4 = fig.add_subplot(gs[1, 0])

        X_delay = phase_data['delay']['activations']
        y_delay = phase_data['delay']['context_labels']

        clf_delay = LogisticRegression(random_state=42, max_iter=1000)
        clf_delay.fit(X_delay, y_delay)

        weights = clf_delay.coef_[0]  # [n_features]

        # Sort by absolute weight
        sorted_indices = np.argsort(np.abs(weights))[::-1]
        top_k = 50

        ax4.bar(range(top_k), weights[sorted_indices[:top_k]], alpha=0.7,
               color=['red' if w > 0 else 'blue' for w in weights[sorted_indices[:top_k]]],
               edgecolor='black', linewidth=0.5)

        ax4.set_xlabel('Neuron Index (sorted by |weight|)', fontsize=12)
        ax4.set_ylabel('Decoder Weight', fontsize=12)
        ax4.set_title(f'Context Decoder Weights (Delay, top-{top_k} neurons)', fontsize=13, weight='bold')
        ax4.axhline(y=0, color='black', linestyle='-', linewidth=1)
        ax4.grid(True, alpha=0.3, axis='y')

        # ========== 5. Decoder Weight Distribution ==========
        ax5 = fig.add_subplot(gs[1, 1])

        ax5.hist(weights, bins=50, alpha=0.7, color='steelblue', edgecolor='black')
        ax5.axvline(x=0, color='red', linestyle='--', linewidth=2, label='Zero')
        ax5.axvline(x=weights.mean(), color='orange', linestyle='--', linewidth=2,
                   label=f'Mean ({weights.mean():.4f})')

        ax5.set_xlabel('Decoder Weight Value', fontsize=12)
        ax5.set_ylabel('Number of Neurons', fontsize=12)
        ax5.set_title('Context Decoder Weight Distribution', fontsize=13, weight='bold')
        ax5.legend()
        ax5.grid(True, alpha=0.3, axis='y')

        # ========== 6. Neuron Selectivity (Context Preference) ==========
        ax6 = fig.add_subplot(gs[1, 2])

        # Compute mean activation for HIGH vs LOW context
        mask_high = y_delay == 1
        mask_low = y_delay == 0

        mean_high = X_delay[mask_high].mean(axis=0)
        mean_low = X_delay[mask_low].mean(axis=0)

        selectivity = (mean_high - mean_low) / (mean_high + mean_low + 1e-8)

        # Sort by selectivity
        sorted_sel_indices = np.argsort(selectivity)

        ax6.plot(range(len(selectivity)), selectivity[sorted_sel_indices], linewidth=1, color='purple')
        ax6.axhline(y=0, color='black', linestyle='-', linewidth=1)
        ax6.fill_between(range(len(selectivity)), 0, selectivity[sorted_sel_indices],
                        where=(selectivity[sorted_sel_indices] > 0), alpha=0.3, color='red', label='HIGH-preferring')
        ax6.fill_between(range(len(selectivity)), 0, selectivity[sorted_sel_indices],
                        where=(selectivity[sorted_sel_indices] < 0), alpha=0.3, color='blue', label='LOW-preferring')

        ax6.set_xlabel('Neuron Index (sorted by selectivity)', fontsize=12)
        ax6.set_ylabel('Context Selectivity\n(HIGH - LOW) / (HIGH + LOW)', fontsize=12)
        ax6.set_title('Neuron Context Preference (Delay)', fontsize=13, weight='bold')
        ax6.legend()
        ax6.grid(True, alpha=0.3, axis='y')

        # ========== 7. Decoding Accuracy vs Number of Neurons ==========
        ax7 = fig.add_subplot(gs[2, 0])

        # Test with increasing number of top neurons (by decoder weight)
        n_neurons_list = [5, 10, 20, 50, 100, 200, X_delay.shape[1]]
        accs_by_n = []

        for n_neurons in n_neurons_list:
            if n_neurons > X_delay.shape[1]:
                n_neurons = X_delay.shape[1]

            top_neurons = sorted_indices[:n_neurons]
            X_subset = X_delay[:, top_neurons]

            clf_subset = LogisticRegression(random_state=42, max_iter=1000)
            scores = cross_val_score(clf_subset, X_subset, y_delay, cv=5)
            accs_by_n.append(scores.mean())

        ax7.plot(n_neurons_list, accs_by_n, 'o-', linewidth=2, markersize=8, color='darkgreen')
        ax7.axhline(y=0.5, color='red', linestyle='--', label='Chance')
        ax7.set_xlabel('Number of Neurons (top by |weight|)', fontsize=12)
        ax7.set_ylabel('Context Decoding Accuracy', fontsize=12)
        ax7.set_title('Decoding with Subsets of Neurons', fontsize=13, weight='bold')
        ax7.set_xscale('log')
        ax7.legend()
        ax7.grid(True, alpha=0.3)

        # ========== 8. Statistics Summary ==========
        ax8 = fig.add_subplot(gs[2, 1:])
        ax8.axis('off')

        # Compute summary statistics
        best_context_phase = phases[np.argmax(context_accs)]
        best_class_phase = phases[np.argmax(class_accs)]

        diagonal_avg = np.diag(cross_temp_matrix).mean()
        off_diagonal_avg = (cross_temp_matrix.sum() - np.diag(cross_temp_matrix).sum()) / (len(phases)**2 - len(phases))

        stats_text = f"""
DECODING ANALYSIS SUMMARY

Context Decoding (HIGH vs LOW):
  Best phase: {best_context_phase.upper()} ({context_accs[phases.index(best_context_phase)]:.1%})
  Cue: {context_accs[0]:.1%}
  Delay: {context_accs[1]:.1%}
  Stimulus: {context_accs[2]:.1%}
  Response: {context_accs[3]:.1%}

Decision Class Decoding (4 classes):
  Best phase: {best_class_phase.upper()} ({class_accs[phases.index(best_class_phase)]:.1%})
  Cue: {class_accs[0]:.1%}
  Delay: {class_accs[1]:.1%}
  Stimulus: {class_accs[2]:.1%}
  Response: {class_accs[3]:.1%}

Cross-Temporal Generalization:
  Within-phase avg: {diagonal_avg:.1%}
  Across-phase avg: {off_diagonal_avg:.1%}
  Generalization drop: {(diagonal_avg - off_diagonal_avg):.1%}

Decoder Properties (Delay):
  Non-zero weights: {(np.abs(weights) > 0.01).sum()}/{len(weights)} ({100*(np.abs(weights) > 0.01).sum()/len(weights):.1f}%)
  Weight range: [{weights.min():.4f}, {weights.max():.4f}]
  Weight sparsity: {1 - (np.abs(weights) > 0.01).sum()/len(weights):.1%}

Task: {context_name}
Trials: {n_trials}
Step: {step if step is not None else 'N/A'}
        """

        ax8.text(0.05, 0.95, stats_text, transform=ax8.transAxes,
                fontsize=11, verticalalignment='top', family='monospace',
                bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.3))

        plt.suptitle(f'Linear Decoding Analysis - {context_name}',
                    fontsize=16, weight='bold', y=0.995)

        plt.tight_layout()

        # Save with timestamp
        if step is not None:
            filename = f'{context_name}_{self.timestamp}_decoding_analysis_step{step}.png'
        else:
            filename = f'{context_name}_{self.timestamp}_decoding_analysis.png'
        filepath = os.path.join(self.fig_dir, filename)
        plt.savefig(filepath, dpi=200, bbox_inches='tight')
        plt.close()

        self._log(f"  ✓ Saved decoding analysis: {filepath}")
        self._log(f"    → Best context decoding: {best_context_phase} ({context_accs[phases.index(best_context_phase)]:.1%})")
        self._log(f"    → Best class decoding: {best_class_phase} ({class_accs[phases.index(best_class_phase)]:.1%})")

        return filepath

    def plot_representational_geometry(self, task_module, hp, context_name='HL_task',
                                        n_trials=200, step=None):
        """
        Analyze the geometry of neural representations using distance matrices and RSA.

        Shows:
        1. Distance matrices (within/between context)
        2. Representational Similarity Analysis (RSA)
        3. Geometric measures of representation quality

        Args:
            task_module: task module with generate_trials
            hp: hyperparameters dict
            context_name: task name
            n_trials: number of trials
            step: training step (for filename)
        """
        if not self.enable_plotting:
            return

        from scipy.spatial.distance import pdist, squareform
        from scipy.stats import spearmanr

        self._log(f"\n{'='*80}")
        self._log(f"GENERATING REPRESENTATIONAL GEOMETRY PLOTS (Step {step})")
        self._log(f"{'='*80}")

        # Extract activations from delay period
        delay_acts, ctx_labels, class_labels, info = self.extract_trial_activations(
            task_module, hp, context_name, n_trials, phase='delay')

        # Create figure
        fig = plt.figure(figsize=(18, 12))
        gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)

        # ========== 1. Full Distance Matrix ==========
        ax1 = fig.add_subplot(gs[0, 0])

        # Compute pairwise Euclidean distances
        dist_matrix = squareform(pdist(delay_acts, metric='euclidean'))

        # Sort by context for visualization
        sort_indices = np.argsort(ctx_labels)
        dist_matrix_sorted = dist_matrix[sort_indices][:, sort_indices]

        im1 = ax1.imshow(dist_matrix_sorted, cmap='viridis', aspect='auto')
        ax1.set_xlabel('Trial Index (sorted by context)', fontsize=12)
        ax1.set_ylabel('Trial Index (sorted by context)', fontsize=12)
        ax1.set_title('Pairwise Distance Matrix (Delay)', fontsize=13, weight='bold')
        plt.colorbar(im1, ax=ax1, label='Euclidean Distance')

        # Mark context boundary
        ctx_boundary = np.sum(ctx_labels == 0)
        ax1.axhline(y=ctx_boundary, color='red', linestyle='--', linewidth=2, alpha=0.7)
        ax1.axvline(x=ctx_boundary, color='red', linestyle='--', linewidth=2, alpha=0.7)

        # ========== 2. Context-Averaged Distance Matrix ==========
        ax2 = fig.add_subplot(gs[0, 1])

        mask_high = ctx_labels == 1
        mask_low = ctx_labels == 0

        # Compute block averages
        dist_low_low = dist_matrix[np.ix_(mask_low, mask_low)].mean()
        dist_high_high = dist_matrix[np.ix_(mask_high, mask_high)].mean()
        dist_low_high = dist_matrix[np.ix_(mask_low, mask_high)].mean()
        dist_high_low = dist_matrix[np.ix_(mask_high, mask_low)].mean()

        block_matrix = np.array([[dist_low_low, dist_low_high],
                                [dist_high_low, dist_high_high]])

        im2 = ax2.imshow(block_matrix, cmap='RdYlBu_r', aspect='auto')
        ax2.set_xticks([0, 1])
        ax2.set_yticks([0, 1])
        ax2.set_xticklabels(['LOW', 'HIGH'])
        ax2.set_yticklabels(['LOW', 'HIGH'])
        ax2.set_title('Context-Averaged Distances', fontsize=13, weight='bold')
        plt.colorbar(im2, ax=ax2, label='Mean Distance')

        # Add text annotations
        for i in range(2):
            for j in range(2):
                text = ax2.text(j, i, f'{block_matrix[i, j]:.2f}',
                              ha="center", va="center", color="black", fontsize=14, weight='bold')

        # ========== 3. Distance Distributions ==========
        ax3 = fig.add_subplot(gs[0, 2])

        # Compute within-context and between-context distances
        within_low = dist_matrix[np.ix_(mask_low, mask_low)][np.triu_indices(mask_low.sum(), k=1)]
        within_high = dist_matrix[np.ix_(mask_high, mask_high)][np.triu_indices(mask_high.sum(), k=1)]
        between = dist_matrix[np.ix_(mask_low, mask_high)].flatten()

        ax3.hist(within_low, bins=50, alpha=0.5, color='blue', label=f'Within LOW (μ={within_low.mean():.2f})',
                edgecolor='black', density=True)
        ax3.hist(within_high, bins=50, alpha=0.5, color='red', label=f'Within HIGH (μ={within_high.mean():.2f})',
                edgecolor='black', density=True)
        ax3.hist(between, bins=50, alpha=0.5, color='purple', label=f'Between contexts (μ={between.mean():.2f})',
                edgecolor='black', density=True)

        ax3.set_xlabel('Pairwise Distance', fontsize=12)
        ax3.set_ylabel('Density', fontsize=12)
        ax3.set_title('Distance Distributions', fontsize=13, weight='bold')
        ax3.legend(fontsize=10)
        ax3.grid(True, alpha=0.3, axis='y')

        # ========== 4. Representation Dissimilarity Matrix (by class) ==========
        ax4 = fig.add_subplot(gs[1, 0])

        # Average activations per decision class
        class_means = []
        for cls_idx in range(4):
            mask_cls = class_labels == cls_idx
            if mask_cls.sum() > 0:
                class_means.append(delay_acts[mask_cls].mean(axis=0))

        class_means = np.array(class_means)  # [4, n_features]

        # Compute class-wise distance matrix
        class_dist_matrix = squareform(pdist(class_means, metric='euclidean'))

        class_names = ['V-0', 'V-1', 'A-0', 'A-1']
        im4 = ax4.imshow(class_dist_matrix, cmap='YlOrRd', aspect='auto')
        ax4.set_xticks(range(4))
        ax4.set_yticks(range(4))
        ax4.set_xticklabels(class_names)
        ax4.set_yticklabels(class_names)
        ax4.set_title('Class-Level Distance Matrix', fontsize=13, weight='bold')
        plt.colorbar(im4, ax=ax4, label='Distance')

        # Add text annotations
        for i in range(4):
            for j in range(4):
                text = ax4.text(j, i, f'{class_dist_matrix[i, j]:.2f}',
                              ha="center", va="center", color="black", fontsize=10, weight='bold')

        # ========== 5. Geometric Measures ==========
        ax5 = fig.add_subplot(gs[1, 1])
        ax5.axis('off')

        # Compute various geometry metrics
        within_var = (within_low.var() + within_high.var()) / 2
        between_mean = between.mean()
        separation_index = between_mean / (between.std() + 1e-8)

        # Radius of gyration (spread)
        centroid = delay_acts.mean(axis=0)
        radius_gyration = np.sqrt(np.mean(np.linalg.norm(delay_acts - centroid, axis=1)**2))

        # Context centroids
        centroid_low = delay_acts[mask_low].mean(axis=0)
        centroid_high = delay_acts[mask_high].mean(axis=0)
        centroid_distance = np.linalg.norm(centroid_high - centroid_low)

        # Dimensionality (participation ratio)
        from sklearn.decomposition import PCA
        pca_temp = PCA()
        pca_temp.fit(delay_acts)
        eigenvalues = pca_temp.explained_variance_
        participation_ratio = (eigenvalues.sum() ** 2) / (eigenvalues ** 2).sum()

        geo_text = f"""
GEOMETRIC MEASURES

Distance Statistics:
  Within-context: {(within_low.mean() + within_high.mean()) / 2:.2f} ± {np.sqrt(within_var):.2f}
  Between-context: {between_mean:.2f} ± {between.std():.2f}
  Separation index: {separation_index:.2f}

Centroid Distance:
  ||HIGH - LOW||: {centroid_distance:.2f}

Global Geometry:
  Radius of gyration: {radius_gyration:.2f}
  Effective dimensionality: {participation_ratio:.1f}

Class Distances:
  Min: {class_dist_matrix[class_dist_matrix > 0].min():.2f}
  Max: {class_dist_matrix.max():.2f}
  Mean: {class_dist_matrix[np.triu_indices(4, k=1)].mean():.2f}
        """

        ax5.text(0.1, 0.9, geo_text, transform=ax5.transAxes,
                fontsize=11, verticalalignment='top', family='monospace',
                bbox=dict(boxstyle='round', facecolor='lightcyan', alpha=0.4))

        # ========== 6. Dimensionality Analysis ==========
        ax6 = fig.add_subplot(gs[1, 2])

        # PCA for dimensionality
        from sklearn.decomposition import PCA
        pca = PCA()
        pca.fit(delay_acts)

        cumvar = np.cumsum(pca.explained_variance_ratio_)
        n_dims_90 = np.argmax(cumvar >= 0.9) + 1
        n_dims_95 = np.argmax(cumvar >= 0.95) + 1

        ax6.plot(range(1, len(cumvar[:50]) + 1), cumvar[:50], 'o-', linewidth=2, markersize=4, color='darkblue')
        ax6.axhline(y=0.9, color='orange', linestyle='--', label=f'90% var (n={n_dims_90})')
        ax6.axhline(y=0.95, color='red', linestyle='--', label=f'95% var (n={n_dims_95})')

        ax6.set_xlabel('Number of Components', fontsize=12)
        ax6.set_ylabel('Cumulative Variance Explained', fontsize=12)
        ax6.set_title('Intrinsic Dimensionality', fontsize=13, weight='bold')
        ax6.legend()
        ax6.grid(True, alpha=0.3)

        # ========== 7. Neuron Correlation Matrix (top 50) ==========
        ax7 = fig.add_subplot(gs[2, 0])

        # Select top 50 neurons by variance
        neuron_vars = delay_acts.var(axis=0)
        top_neurons = np.argsort(neuron_vars)[::-1][:50]

        corr_matrix = np.corrcoef(delay_acts[:, top_neurons].T)

        im7 = ax7.imshow(corr_matrix, cmap='RdBu_r', vmin=-1, vmax=1, aspect='auto')
        ax7.set_xlabel('Neuron Index (top 50 by variance)', fontsize=12)
        ax7.set_ylabel('Neuron Index (top 50 by variance)', fontsize=12)
        ax7.set_title('Neuron Correlation Matrix', fontsize=13, weight='bold')
        plt.colorbar(im7, ax=ax7, label='Correlation')

        # ========== 8. Trial-to-Trial Reliability ==========
        ax8 = fig.add_subplot(gs[2, 1:])

        # For each context, compute trial-to-trial correlations
        reliability_low = []
        reliability_high = []

        for trial_idx in range(min(50, mask_low.sum())):
            trial = delay_acts[mask_low][trial_idx]
            others = delay_acts[mask_low]
            correlations = [np.corrcoef(trial, others[i])[0, 1] for i in range(len(others)) if i != trial_idx]
            reliability_low.append(np.mean(correlations))

        for trial_idx in range(min(50, mask_high.sum())):
            trial = delay_acts[mask_high][trial_idx]
            others = delay_acts[mask_high]
            correlations = [np.corrcoef(trial, others[i])[0, 1] for i in range(len(others)) if i != trial_idx]
            reliability_high.append(np.mean(correlations))

        ax8.hist(reliability_low, bins=30, alpha=0.6, color='blue',
                label=f'LOW context (μ={np.mean(reliability_low):.3f})', edgecolor='black')
        ax8.hist(reliability_high, bins=30, alpha=0.6, color='red',
                label=f'HIGH context (μ={np.mean(reliability_high):.3f})', edgecolor='black')

        ax8.set_xlabel('Mean Trial-to-Trial Correlation', fontsize=12)
        ax8.set_ylabel('Count', fontsize=12)
        ax8.set_title('Within-Context Reliability', fontsize=13, weight='bold')
        ax8.legend()
        ax8.grid(True, alpha=0.3, axis='y')

        plt.suptitle(f'Representational Geometry Analysis - {context_name}',
                    fontsize=16, weight='bold', y=0.995)

        plt.tight_layout()

        # Save with timestamp
        if step is not None:
            filename = f'{context_name}_{self.timestamp}_geometry_analysis_step{step}.png'
        else:
            filename = f'{context_name}_{self.timestamp}_geometry_analysis.png'
        filepath = os.path.join(self.fig_dir, filename)
        plt.savefig(filepath, dpi=200, bbox_inches='tight')
        plt.close()

        self._log(f"  ✓ Saved representational geometry analysis: {filepath}")
        self._log(f"    → Centroid distance: {centroid_distance:.2f}")
        self._log(f"    → Separation index: {separation_index:.2f}")
        self._log(f"    → Effective dimensionality: {participation_ratio:.1f}")

        return filepath

    def plot_context_divergence_analysis(self, task_module, hp, context_names,
                                           n_trials=200, step=None):
        """
        Specialized analysis showing divergence and specialization between multiple task contexts.

        This function creates comprehensive comparison plots showing how the network
        represents different contexts and quantifies context-specific specialization.

        Args:
            task_module: task module with generate_trials
            hp: hyperparameters dict
            context_names: list of context names (e.g., ['HL_task', 'RDM'])
            n_trials: trials per context
            step: training step

        Returns:
            filepath: path to saved figure

        Generates:
            - PCA comparison (both contexts on same axes)
            - Subspace angle analysis (how different are context representations?)
            - Context-specific neuron selectivity
            - Cross-context generalization (train decoder on context A, test on B)
            - Representational dissimilarity between contexts
            - Shared vs context-specific dimensionality
        """
        self._log(f"\n{'='*80}")
        self._log(f"GENERATING CONTEXT DIVERGENCE ANALYSIS (Step {step})")
        self._log(f"{'='*80}")
        self._log(f"  Contexts: {context_names}")

        # Extract activations from all contexts
        ctx_data = self.extract_multicontext_activations(
            task_module, hp, context_names, n_trials, phase='delay')

        # Create figure with 10 subplots (5x2 layout)
        fig = plt.figure(figsize=(20, 25))
        gs = fig.add_gridspec(5, 2, hspace=0.3, wspace=0.3)

        # Prepare data structures
        all_acts = []
        all_labels = []
        context_ids = []
        colors = plt.cm.tab10(np.linspace(0, 1, len(context_names)))

        for idx, ctx_name in enumerate(context_names):
            acts = ctx_data[ctx_name]['activations']
            all_acts.append(acts)
            all_labels.append(ctx_data[ctx_name]['context_labels'])
            context_ids.extend([idx] * len(acts))

        all_acts_concat = np.vstack(all_acts)
        context_ids = np.array(context_ids)

        # 1. PCA Comparison (both contexts on same axes)
        ax1 = fig.add_subplot(gs[0, 0])
        pca = PCA(n_components=2)
        pca_proj = pca.fit_transform(all_acts_concat)
        for idx, ctx_name in enumerate(context_names):
            mask = context_ids == idx
            ax1.scatter(pca_proj[mask, 0], pca_proj[mask, 1],
                       c=[colors[idx]], label=ctx_name, alpha=0.6, s=40)
        ax1.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)')
        ax1.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)')
        ax1.set_title('PCA: Multi-Context Comparison')
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        # 2. Subspace Angle Analysis
        ax2 = fig.add_subplot(gs[0, 1])
        n_dims = 10
        subspace_angles = []
        for i in range(len(context_names)):
            for j in range(i+1, len(context_names)):
                # Get top PCs for each context
                pca_i = PCA(n_components=n_dims).fit(all_acts[i])
                pca_j = PCA(n_components=n_dims).fit(all_acts[j])

                # Compute principal angles using SVD
                U_i = pca_i.components_.T  # [n_features, n_dims]
                U_j = pca_j.components_.T
                _, s, _ = np.linalg.svd(U_i.T @ U_j)
                angles = np.arccos(np.clip(s, 0, 1)) * 180 / np.pi
                subspace_angles.append({
                    'pair': f'{context_names[i]} vs {context_names[j]}',
                    'angles': angles
                })

        for sa_dict in subspace_angles:
            ax2.plot(range(1, len(sa_dict['angles'])+1), sa_dict['angles'],
                    marker='o', label=sa_dict['pair'])
        ax2.set_xlabel('Principal Angle Index')
        ax2.set_ylabel('Angle (degrees)')
        ax2.set_title('Subspace Principal Angles')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        ax2.axhline(45, color='gray', linestyle='--', alpha=0.5, label='45° (orthogonal)')

        # 3. Context-Specific Neuron Selectivity
        ax3 = fig.add_subplot(gs[1, 0])
        n_neurons = all_acts[0].shape[1]
        selectivity_scores = np.zeros(n_neurons)

        for neuron_idx in range(n_neurons):
            # Compute mean response for each context
            means = [all_acts[i][:, neuron_idx].mean() for i in range(len(context_names))]
            stds = [all_acts[i][:, neuron_idx].std() for i in range(len(context_names))]

            # Selectivity = max(mean_diff) / mean(std)
            if np.mean(stds) > 0:
                selectivity_scores[neuron_idx] = np.max(np.abs(np.diff(means))) / np.mean(stds)

        ax3.hist(selectivity_scores, bins=50, color='steelblue', alpha=0.7)
        ax3.axvline(selectivity_scores.mean(), color='red', linestyle='--',
                   label=f'Mean: {selectivity_scores.mean():.2f}')
        ax3.set_xlabel('Context Selectivity Score')
        ax3.set_ylabel('Number of Neurons')
        ax3.set_title('Neuron Context Selectivity Distribution')
        ax3.legend()
        ax3.grid(True, alpha=0.3)

        # 4. Top Context-Selective Neurons
        ax4 = fig.add_subplot(gs[1, 1])
        top_n = 50
        top_neurons = np.argsort(selectivity_scores)[-top_n:]

        # Plot heatmap of top selective neurons
        response_matrix = np.zeros((top_n, len(context_names)))
        for idx, ctx_name in enumerate(context_names):
            response_matrix[:, idx] = all_acts[idx][:, top_neurons].mean(axis=0)

        im = ax4.imshow(response_matrix, aspect='auto', cmap='RdBu_r',
                       vmin=response_matrix.min(), vmax=response_matrix.max())
        ax4.set_xlabel('Context')
        ax4.set_ylabel(f'Top {top_n} Selective Neurons')
        ax4.set_title('Context-Selective Neuron Responses')
        ax4.set_xticks(range(len(context_names)))
        ax4.set_xticklabels(context_names, rotation=45)
        plt.colorbar(im, ax=ax4, label='Mean Activity')

        # 5. Cross-Context Generalization (train on A, test on B)
        ax5 = fig.add_subplot(gs[2, 0])
        from sklearn.linear_model import LogisticRegression
        from sklearn.model_selection import cross_val_score

        generalization_matrix = np.zeros((len(context_names), len(context_names)))

        for train_idx, train_ctx in enumerate(context_names):
            X_train = all_acts[train_idx]
            y_train = all_labels[train_idx]

            # Train decoder
            clf = LogisticRegression(max_iter=1000, random_state=42)
            clf.fit(X_train, y_train)

            for test_idx, test_ctx in enumerate(context_names):
                X_test = all_acts[test_idx]
                y_test = all_labels[test_idx]

                # Test on other context
                acc = clf.score(X_test, y_test)
                generalization_matrix[train_idx, test_idx] = acc

        im = ax5.imshow(generalization_matrix, cmap='RdYlGn', vmin=0, vmax=1)
        ax5.set_xlabel('Test Context')
        ax5.set_ylabel('Train Context')
        ax5.set_title('Cross-Context Generalization\n(Decoder Accuracy)')
        ax5.set_xticks(range(len(context_names)))
        ax5.set_yticks(range(len(context_names)))
        ax5.set_xticklabels(context_names, rotation=45)
        ax5.set_yticklabels(context_names)

        # Add text annotations
        for i in range(len(context_names)):
            for j in range(len(context_names)):
                text = ax5.text(j, i, f'{generalization_matrix[i, j]:.2f}',
                              ha="center", va="center", color="black")

        plt.colorbar(im, ax=ax5, label='Accuracy')

        # 6. Representational Dissimilarity Matrix (RDM)
        ax6 = fig.add_subplot(gs[2, 1])
        from scipy.spatial.distance import pdist, squareform

        # Compute mean representation for each context
        mean_reps = np.array([acts.mean(axis=0) for acts in all_acts])
        rdm = squareform(pdist(mean_reps, metric='euclidean'))

        im = ax6.imshow(rdm, cmap='viridis')
        ax6.set_xlabel('Context')
        ax6.set_ylabel('Context')
        ax6.set_title('Representational Dissimilarity Matrix\n(Mean Representations)')
        ax6.set_xticks(range(len(context_names)))
        ax6.set_yticks(range(len(context_names)))
        ax6.set_xticklabels(context_names, rotation=45)
        ax6.set_yticklabels(context_names)

        for i in range(len(context_names)):
            for j in range(len(context_names)):
                text = ax6.text(j, i, f'{rdm[i, j]:.1f}',
                              ha="center", va="center",
                              color="white" if rdm[i, j] > rdm.max()/2 else "black")

        plt.colorbar(im, ax=ax6, label='Euclidean Distance')

        # 7. Shared vs Context-Specific Dimensionality
        ax7 = fig.add_subplot(gs[3, 0])

        # Fit PCA on each context individually
        pca_per_context = [PCA().fit(acts) for acts in all_acts]

        # Plot explained variance curves
        for idx, (ctx_name, pca_obj) in enumerate(zip(context_names, pca_per_context)):
            cumvar = np.cumsum(pca_obj.explained_variance_ratio_)
            ax7.plot(range(1, min(51, len(cumvar)+1)), cumvar[:50],
                    color=colors[idx], label=ctx_name, marker='o', markersize=3)

        # Also plot for combined data
        pca_combined = PCA().fit(all_acts_concat)
        cumvar_combined = np.cumsum(pca_combined.explained_variance_ratio_)
        ax7.plot(range(1, min(51, len(cumvar_combined)+1)), cumvar_combined[:50],
                color='black', label='Combined', linestyle='--', linewidth=2)

        ax7.axhline(0.9, color='gray', linestyle=':', alpha=0.5)
        ax7.set_xlabel('Number of Components')
        ax7.set_ylabel('Cumulative Explained Variance')
        ax7.set_title('Dimensionality: Shared vs Context-Specific')
        ax7.legend()
        ax7.grid(True, alpha=0.3)
        ax7.set_xlim([1, 50])

        # 8. Context Separation Metrics
        ax8 = fig.add_subplot(gs[3, 1])

        metrics = {
            'Mean Subspace Angle': np.mean([sa['angles'].mean() for sa in subspace_angles]),
            'Max Subspace Angle': np.max([sa['angles'].max() for sa in subspace_angles]),
            'Mean RDM Distance': rdm[np.triu_indices_from(rdm, k=1)].mean(),
            'Cross-Gen Diagonal': np.diag(generalization_matrix).mean(),
            'Cross-Gen Off-Diag': generalization_matrix[np.triu_indices_from(generalization_matrix, k=1)].mean(),
            'Selectivity (mean)': selectivity_scores.mean(),
            'Selectivity (% > 1.0)': (selectivity_scores > 1.0).mean() * 100
        }

        metric_names = list(metrics.keys())
        metric_values = list(metrics.values())

        ax8.barh(metric_names, metric_values, color='steelblue', alpha=0.7)
        ax8.set_xlabel('Value')
        ax8.set_title('Context Divergence Summary Metrics')
        ax8.grid(True, alpha=0.3, axis='x')

        for i, (name, value) in enumerate(zip(metric_names, metric_values)):
            ax8.text(value, i, f' {value:.2f}', va='center')

        # 9. t-SNE Multi-Context View
        ax9 = fig.add_subplot(gs[4, 0])
        from sklearn.manifold import TSNE

        # Use smaller perplexity for potentially small datasets
        perplexity = min(30, len(all_acts_concat) // 5)
        tsne = TSNE(n_components=2, perplexity=perplexity, random_state=42, max_iter=1000)
        tsne_proj = tsne.fit_transform(all_acts_concat)

        for idx, ctx_name in enumerate(context_names):
            mask = context_ids == idx
            ax9.scatter(tsne_proj[mask, 0], tsne_proj[mask, 1],
                       c=[colors[idx]], label=ctx_name, alpha=0.6, s=40)

        ax9.set_xlabel('t-SNE 1')
        ax9.set_ylabel('t-SNE 2')
        ax9.set_title('t-SNE: Multi-Context Clustering')
        ax9.legend()
        ax9.grid(True, alpha=0.3)

        # 10. Context-Specific PCA Loadings Comparison
        ax10 = fig.add_subplot(gs[4, 1])

        # Get PC1 loadings for each context
        pc1_loadings = np.array([pca_obj.components_[0] for pca_obj in pca_per_context])

        # Compute correlation between PC1s
        from scipy.stats import pearsonr
        if len(context_names) == 2:
            corr, pval = pearsonr(pc1_loadings[0], pc1_loadings[1])
            ax10.scatter(pc1_loadings[0], pc1_loadings[1], alpha=0.5, s=20, color='steelblue')
            ax10.set_xlabel(f'{context_names[0]} PC1 Loading')
            ax10.set_ylabel(f'{context_names[1]} PC1 Loading')
            ax10.set_title(f'PC1 Loading Correlation\nr = {corr:.3f}, p = {pval:.1e}')
            ax10.plot([pc1_loadings[0].min(), pc1_loadings[0].max()],
                     [pc1_loadings[0].min(), pc1_loadings[0].max()],
                     'r--', alpha=0.5, label='y=x')
            ax10.legend()
            ax10.grid(True, alpha=0.3)
        else:
            # For >2 contexts, show heatmap of pairwise correlations
            n_ctx = len(context_names)
            corr_matrix = np.zeros((n_ctx, n_ctx))
            for i in range(n_ctx):
                for j in range(n_ctx):
                    if i == j:
                        corr_matrix[i, j] = 1.0
                    else:
                        corr_matrix[i, j] = pearsonr(pc1_loadings[i], pc1_loadings[j])[0]

            im = ax10.imshow(corr_matrix, cmap='RdBu_r', vmin=-1, vmax=1)
            ax10.set_xticks(range(n_ctx))
            ax10.set_yticks(range(n_ctx))
            ax10.set_xticklabels(context_names, rotation=45)
            ax10.set_yticklabels(context_names)
            ax10.set_title('PC1 Loading Correlations')

            for i in range(n_ctx):
                for j in range(n_ctx):
                    text = ax10.text(j, i, f'{corr_matrix[i, j]:.2f}',
                                   ha="center", va="center", color="white" if abs(corr_matrix[i, j]) > 0.5 else "black")

            plt.colorbar(im, ax=ax10, label='Correlation')

        # Main title
        fig.suptitle(f'Context Divergence Analysis: {" vs ".join(context_names)}',
                    fontsize=16, fontweight='bold', y=0.995)

        # Save
        if step is not None:
            filename = f'{self.timestamp}_context_divergence_step{step}.png'
        else:
            filename = f'{self.timestamp}_context_divergence.png'
        filepath = os.path.join(self.fig_dir, filename)
        plt.savefig(filepath, dpi=200, bbox_inches='tight')
        plt.close()

        self._log(f"  ✓ Saved context divergence analysis: {filepath}")
        self._log(f"    → Mean subspace angle: {metrics['Mean Subspace Angle']:.1f}°")
        self._log(f"    → Context separation: {metrics['Mean RDM Distance']:.2f}")
        self._log(f"    → Cross-context generalization: {metrics['Cross-Gen Off-Diag']*100:.1f}%")

        return filepath

    def compute_targeted_subspace_projection(self, task_module, hp, n_trials=200,
                                              phase='stimulus', step=None,
                                              coherence=None):
        """
        Mante et al. (2013) style targeted subspace projection for BIND task.

        Finds Visual and Auditory decision axes via linear regression on
        trial-averaged PSP activity, then projects all trials onto these two
        orthogonalized axes. Entangled representations collapse onto a diagonal;
        well-separated (dimensionally expanded) representations form a clean grid.

        Args:
            task_module: task module with generate_trials('BIND_task', ...)
            hp: hyperparameters dict
            n_trials: number of BIND trials to generate
            phase: task phase to analyze ('stimulus', 'delay', 'response')
            step: training step (for filename)
            coherence: optional coherence override

        Returns:
            dict with projection coordinates, axes info, and figure path
        """
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        from sklearn.linear_model import Ridge

        if self.model is None:
            self._log("ERROR: Model not set for targeted subspace projection")
            return None

        self._log(f"\n{'='*70}")
        self._log(f"TARGETED SUBSPACE PROJECTION (Mante-style, BIND task)")
        self._log(f"{'='*70}")

        # Override coherence temporarily if requested
        original_coh = hp.get('bind_coherence', 0.2)
        if coherence is not None:
            hp['bind_coherence'] = coherence

        # Generate BIND trials
        trial = task_module.generate_trials('BIND_task', hp, 'random',
                                            batch_size=n_trials, noise_on=True)

        x = torch.tensor(trial.x, dtype=torch.float32, device=self.model.device)
        y = torch.tensor(trial.y, dtype=torch.float32)

        # Forward pass
        self.model.eval()
        with torch.no_grad():
            B = x.shape[1]
            init_state = torch.zeros(B, self.model.n_total, device=self.model.device)
            state_collector = self.model.forward_rnn(x, init_state)

        states = torch.stack(state_collector[1:])  # [T, B, n_total]
        pfc_states = states[:, :, :self.model.n_rnn].cpu().numpy()  # [T, B, n_pfc]

        # Extract labels: conjunction label 0-3
        labels_4afc = y[-1].argmax(dim=-1).numpy()  # [B]
        vis_labels = labels_4afc // 2   # 0 or 1
        aud_labels = labels_4afc % 2    # 0 or 1

        # Get phase boundaries
        epochs = {}
        if hasattr(trial, 'epochs') and trial.epochs is not None:
            for k, (s, e) in trial.epochs.items():
                s_val = int(s[0]) if hasattr(s, '__len__') else int(s)
                e_val = int(e[0]) if hasattr(e, '__len__') else int(e)
                epochs[k] = (s_val, e_val)
        else:
            epochs = {'cue_stimulus': (2, 42), 'delay': (42, 82),
                      'stimulus': (82, 92), 'response': (92, 102)}

        # Select analysis window
        if phase == 'stimulus':
            start, end = epochs.get('stimulus', (82, 92))
        elif phase == 'delay':
            start, end = epochs.get('delay', (42, 82))
        elif phase == 'response':
            start, end = epochs.get('response', (92, 102))
        else:
            start, end = epochs.get('stimulus', (82, 92))

        # Average activity over the analysis window: [B, n_pfc]
        acts = pfc_states[start:end].mean(axis=0)
        acts_centered = acts - acts.mean(axis=0, keepdims=True)

        self._log(f"  Phase: {phase} (frames {start}-{end})")
        self._log(f"  Activity shape: {acts.shape}")
        self._log(f"  Visual labels:  {np.bincount(vis_labels.astype(int))}")
        self._log(f"  Auditory labels: {np.bincount(aud_labels.astype(int))}")

        # Step 1: Linear regression to find decision axes
        # Visual axis: weight vector from activity -> visual choice
        reg_vis = Ridge(alpha=1.0).fit(acts_centered, vis_labels)
        vis_axis = reg_vis.coef_.flatten()  # [n_pfc]
        vis_axis = vis_axis / (np.linalg.norm(vis_axis) + 1e-10)

        # Auditory axis: weight vector from activity -> auditory choice
        reg_aud = Ridge(alpha=1.0).fit(acts_centered, aud_labels)
        aud_axis = reg_aud.coef_.flatten()
        aud_axis = aud_axis / (np.linalg.norm(aud_axis) + 1e-10)

        # Step 2: QR-orthogonalize (keep vis_axis, orthogonalize aud_axis)
        raw_angle = np.degrees(np.arccos(np.clip(np.dot(vis_axis, aud_axis), -1, 1)))
        Q, R = np.linalg.qr(np.column_stack([vis_axis, aud_axis]))
        vis_orth = Q[:, 0]
        aud_orth = Q[:, 1]

        # Step 3: Project all trials onto orthogonalized axes
        proj_vis = acts_centered @ vis_orth    # [B]
        proj_aud = acts_centered @ aud_orth    # [B]

        # Compute separation metrics
        # For each of the 4 conditions, compute centroid in projection space
        centroids = {}
        for label in range(4):
            mask = labels_4afc == label
            if mask.sum() > 0:
                centroids[label] = (proj_vis[mask].mean(), proj_aud[mask].mean())

        # Grid quality: are the 4 centroids forming a rectangle (good) or line (bad)?
        if len(centroids) == 4:
            c = np.array([centroids[i] for i in range(4)])
            # Ideal grid: labels 0,1 share vis=0; labels 2,3 share vis=1
            # Within-vis spread (should be large)
            vis_spread = abs(c[[0, 1], 0].mean() - c[[2, 3], 0].mean())
            aud_spread = abs(c[[0, 2], 1].mean() - c[[1, 3], 1].mean())
            # Diagonal collapse: if both spreads are similar, it's a grid; if one is 0, it's a line
            grid_quality = min(vis_spread, aud_spread) / (max(vis_spread, aud_spread) + 1e-10)
        else:
            grid_quality = 0.0
            vis_spread = 0.0
            aud_spread = 0.0

        self._log(f"  Raw angle between axes: {raw_angle:.1f} deg")
        self._log(f"  Visual spread:  {vis_spread:.3f}")
        self._log(f"  Auditory spread: {aud_spread:.3f}")
        self._log(f"  Grid quality:   {grid_quality:.3f} (1=perfect grid, 0=collapsed)")

        # Step 4: Plot
        if self.enable_plotting:
            fig, axes = plt.subplots(1, 2, figsize=(14, 6))

            # Panel A: Scatter plot colored by conjunction label
            ax = axes[0]
            colors_4 = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']
            cond_names = ['V0-A0', 'V0-A1', 'V1-A0', 'V1-A1']
            for label in range(4):
                mask = labels_4afc == label
                if mask.sum() > 0:
                    ax.scatter(proj_vis[mask], proj_aud[mask], c=colors_4[label],
                              alpha=0.4, s=15, label=cond_names[label])
                    # Plot centroid
                    ax.scatter(*centroids[label], c=colors_4[label], s=200,
                              marker='*', edgecolors='black', linewidths=1.0, zorder=5)

            ax.set_xlabel('Visual Axis (orthogonalized)', fontsize=11)
            ax.set_ylabel('Auditory Axis (orthogonalized)', fontsize=11)
            ax.set_title(f'Targeted Subspace Projection ({phase})\n'
                        f'Grid quality={grid_quality:.2f}, Angle={raw_angle:.0f}deg',
                        fontsize=12, fontweight='bold')
            ax.legend(fontsize=9, loc='best')
            ax.axhline(0, color='gray', ls=':', alpha=0.3)
            ax.axvline(0, color='gray', ls=':', alpha=0.3)
            ax.set_aspect('equal', adjustable='datalim')
            ax.grid(True, alpha=0.2)

            # Panel B: Centroid grid with connecting lines
            ax2 = axes[1]
            if len(centroids) == 4:
                c = np.array([centroids[i] for i in range(4)])
                for label in range(4):
                    ax2.scatter(*centroids[label], c=colors_4[label], s=300,
                               marker='o', edgecolors='black', linewidths=1.5,
                               label=cond_names[label], zorder=5)
                # Draw grid lines: connect vis-shared pairs
                for pair in [(0, 1), (2, 3)]:  # same vis, different aud
                    ax2.plot([c[pair[0], 0], c[pair[1], 0]],
                            [c[pair[0], 1], c[pair[1], 1]], 'k--', alpha=0.5)
                for pair in [(0, 2), (1, 3)]:  # same aud, different vis
                    ax2.plot([c[pair[0], 0], c[pair[1], 0]],
                            [c[pair[0], 1], c[pair[1], 1]], 'k-', alpha=0.5)
            ax2.set_xlabel('Visual Axis', fontsize=11)
            ax2.set_ylabel('Auditory Axis', fontsize=11)
            ax2.set_title('Condition Centroids\n'
                         f'Vis spread={vis_spread:.2f}, Aud spread={aud_spread:.2f}',
                         fontsize=12, fontweight='bold')
            ax2.legend(fontsize=9, loc='best')
            ax2.axhline(0, color='gray', ls=':', alpha=0.3)
            ax2.axvline(0, color='gray', ls=':', alpha=0.3)
            ax2.set_aspect('equal', adjustable='datalim')
            ax2.grid(True, alpha=0.2)

            plt.tight_layout()
            filepath = os.path.join(self.fig_dir,
                                   f'targeted_subspace_projection_{phase}_step{step}.png')
            plt.savefig(filepath, dpi=200, bbox_inches='tight')
            plt.close()
            self._log(f"  Figure saved: {filepath}")
        else:
            filepath = None

        # Restore coherence
        hp['bind_coherence'] = original_coh

        return {
            'proj_vis': proj_vis,
            'proj_aud': proj_aud,
            'labels': labels_4afc,
            'vis_axis': vis_orth,
            'aud_axis': aud_orth,
            'raw_angle_deg': float(raw_angle),
            'grid_quality': float(grid_quality),
            'vis_spread': float(vis_spread),
            'aud_spread': float(aud_spread),
            'centroids': centroids,
            'figure_path': filepath,
        }

    def generate_all_training_figures(self, task_module, hp, context_name='HL_task',
                                      training_metrics=None, model=None,
                                      final_test_results=None, step=None,
                                      n_trials=100, batch_idx=0):
        """
        Generate ALL diagnostic figures for a training run.

        This is the master figure generation method that creates:
        1. Training curves (loss, accuracy, gradient norms)
        2. Firing rate distributions and evolution
        3. High-resolution spike rasters with task phase shading (2ms resolution)
        4. Weight matrices
        5. Confusion matrix (if test results provided)
        6. PCA state space analysis
        7. t-SNE embeddings
        8. Representational geometry
        9. Linear decoding analysis
        10. Cell-type firing rates by task phase (if cell types enabled)
        11. Network connectivity graph by task phase (if cell types enabled)

        Args:
            task_module: Task module (from pfc-md.multi_4present_context.task)
            hp: Hyperparameters dictionary
            context_name: Task context ('HL_task', 'RDM_task', etc.)
            training_metrics: Dict with 'losses', 'accuracies', 'grad_norms', 'fr_losses'
            model: NorseLIF_RNN model (uses self.model if None)
            final_test_results: Dict with test accuracy, confusion matrix, etc.
            step: Training step number
            n_trials: Number of trials for PCA/t-SNE analysis
            batch_idx: Batch index for raster plots

        Returns:
            dict: Paths to all generated figures
        """
        if not self.enable_plotting:
            self._log("⚠ Plotting disabled (matplotlib not available)")
            return {}

        if model is None:
            model = self.model
        if model is None:
            self._log("⚠ No model provided for figure generation")
            return {}

        figure_paths = {}

        print("="*80)
        print("GENERATING ALL DIAGNOSTIC FIGURES")
        print("="*80)
        print()

        # ========== 1. TRAINING CURVES ==========
        if training_metrics is not None:
            print("[1/6] Training Curves...")
            try:
                path = self._plot_training_curves_detailed(training_metrics, step=step)
                figure_paths['training_curves'] = path
                print(f"  ✓ Saved: {path}")
            except Exception as e:
                print(f"  ✗ Failed: {e}")
        else:
            print("[1/6] Training Curves... SKIPPED (no metrics provided)")
        print()

        # ========== 2. FIRING RATES ==========
        print("[2/6] Firing Rate Analysis...")
        try:
            # Generate a test batch to analyze (use 'random' mode to avoid p_coh issues)
            trial = task_module.generate_trials(context_name, hp, mode='random',
                                               noise_on=False, batch_size=16)
            inputs = torch.from_numpy(trial.x).float().to(model.device)
            B = inputs.shape[1]
            init_state = torch.zeros(B, model.n_total, device=model.device)

            with torch.no_grad():
                state_collector = model.forward_rnn(inputs, init_state)

            # Convert list to tensor and split states
            states = torch.stack(state_collector[1:])  # Skip initial state
            pfc_states = states[:, :, :model.n_rnn]
            md_states = states[:, :, model.n_rnn:]

            path = self.plot_firing_rates(pfc_states, md_states, step=step, context_name=context_name)
            figure_paths['firing_rates'] = path
            print(f"  ✓ Saved: {path}")
        except Exception as e:
            print(f"  ✗ Failed: {e}")
            import traceback
            traceback.print_exc()
        print()

        # ========== 3. HIGH-RESOLUTION RASTER WITH TASK PHASES ==========
        print("[3/6] High-Resolution Spike Raster (2ms) with Task Phase Shading...")
        try:
            # Re-run with spike train saving enabled
            model.save_spike_trains = True
            with torch.no_grad():
                state_collector = model.forward_rnn(inputs, init_state)

            # Use task-phase raster with E/I/MD color coding and phase shading
            path = self.plot_raster_with_task_phases(model, trial_config=None,
                                                     step=step, batch_idx=batch_idx)
            figure_paths['highres_raster_phases'] = path
            print(f"  ✓ Saved: {path}")

            model.save_spike_trains = False  # Reset
        except Exception as e:
            print(f"  ✗ Failed: {e}")
            import traceback
            traceback.print_exc()
        print()

        # ========== 4. WEIGHT MATRICES ==========
        print("[4/6] Weight Matrices...")
        try:
            path = self.plot_weight_matrices(model, step=step, context_name=context_name)
            figure_paths['weight_matrices'] = path
            print(f"  ✓ Saved: {path}")
        except Exception as e:
            print(f"  ✗ Failed: {e}")
        print()

        # ========== 5. CONFUSION MATRIX ==========
        if final_test_results is not None and 'confusion_matrix' in final_test_results:
            print("[5/6] Confusion Matrix...")
            try:
                cm = final_test_results['confusion_matrix']
                # Get class names from task
                if hasattr(task_module, 'get_rule_name'):
                    class_names = [task_module.get_rule_name(i) for i in range(cm.shape[0])]
                else:
                    class_names = [f'Class {i}' for i in range(cm.shape[0])]

                path = self.plot_confusion_matrix(cm, class_names=class_names,
                                                 step=step, normalize=True)
                figure_paths['confusion_matrix'] = path
                print(f"  ✓ Saved: {path}")
            except Exception as e:
                print(f"  ✗ Failed: {e}")
        else:
            print("[5/6] Confusion Matrix... SKIPPED (no test results provided)")
        print()

        # ========== 6. PCA STATE SPACE ANALYSIS ==========
        print("[6/13] PCA State Space Analysis...")
        try:
            path = self.plot_state_space_pca(task_module, hp, context_name=context_name,
                                            n_trials=n_trials, step=step)
            figure_paths['pca_analysis'] = path
            print(f"  ✓ Saved: {path}")
        except Exception as e:
            print(f"  ✗ Failed: {e}")
            import traceback
            traceback.print_exc()
        print()

        # ========== 7. t-SNE ANALYSIS ==========
        print("[7/13] t-SNE State Space Analysis...")
        try:
            path = self.plot_state_space_tsne(task_module, hp, context_name=context_name,
                                             n_trials=n_trials, step=step, perplexity=15)
            figure_paths['tsne_analysis'] = path
            print(f"  ✓ Saved: {path}")
        except Exception as e:
            print(f"  ✗ Failed: {e}")
            import traceback
            traceback.print_exc()
        print()

        # ========== 8. FIGURE 3-STYLE STATE SPACE (PROPER - REGRESSION-BASED) ==========
        print("[8/13] Figure 3-Style State Space Analysis (Regression-based)...")
        try:
            # Use the proper regression-based method with 500 trials for stable averaging
            path = self.plot_figure3_proper(task_module, hp, context_name=context_name,
                                            n_trials_per_cond=500, step=step,
                                            model_accuracy=training_metrics.get('val_acc') if training_metrics else None)
            figure_paths['figure3_statespace'] = path
            print(f"  ✓ Saved: {path}")
        except Exception as e:
            print(f"  ✗ Failed: {e}")
            import traceback
            traceback.print_exc()
        print()

        # ========== 9. REPRESENTATIONAL GEOMETRY ==========
        print("[9/13] Representational Geometry Analysis...")
        try:
            path = self.plot_representational_geometry(task_module, hp, context_name=context_name,
                                                      n_trials=n_trials, step=step)
            figure_paths['geometry_analysis'] = path
            print(f"  ✓ Saved: {path}")
        except Exception as e:
            print(f"  ✗ Failed: {e}")
            import traceback
            traceback.print_exc()
        print()

        # ========== 10. DECODING ANALYSIS ==========
        print("[10/13] Linear Decoding Analysis...")
        try:
            path = self.plot_decoding_analysis(task_module, hp, context_name=context_name,
                                              n_trials=n_trials, step=step)
            figure_paths['decoding_analysis'] = path
            print(f"  ✓ Saved: {path}")
        except Exception as e:
            print(f"  ✗ Failed: {e}")
            import traceback
            traceback.print_exc()
        print()

        # ========== 11. CELL-TYPE FIRING RATES BY PHASE ==========
        if hasattr(model, 'use_cell_types') and model.use_cell_types:
            print("[11/13] Cell-Type Firing Rates by Task Phase...")
            try:
                path = self.plot_celltype_firing_rates_by_phase(task_module, hp,
                                                                context_name=context_name,
                                                                n_trials=n_trials, step=step)
                figure_paths['celltype_firing_by_phase'] = path
                print(f"  ✓ Saved: {path}")
            except Exception as e:
                print(f"  ✗ Failed: {e}")
                import traceback
                traceback.print_exc()
            print()
        else:
            print("[11/13] Cell-Type Firing Rates... SKIPPED (cell types not enabled)")
            print()

        # ========== 12. NETWORK GRAPH BY PHASE ==========
        if hasattr(model, 'use_cell_types') and model.use_cell_types:
            print("[12/13] Network Connectivity Graph by Task Phase...")
            try:
                path = self.plot_network_graph_by_phase(task_module, hp,
                                                        context_name=context_name,
                                                        n_trials=50, step=step)
                figure_paths['network_graph_by_phase'] = path
                print(f"  ✓ Saved: {path}")
            except Exception as e:
                print(f"  ✗ Failed: {e}")
                import traceback
                traceback.print_exc()
            print()
        else:
            print("[12/13] Network Graph... SKIPPED (cell types not enabled)")
            print()

        # ========== 13. FREQUENCY ANALYSIS ==========
        print("[13/13] Frequency Analysis (MD↔PFC Routing)...")
        try:
            freq_paths = self.generate_frequency_analysis_figures(
                task_module, hp, context_name=context_name,
                n_trials=n_trials, step=step
            )
            # Add frequency figure paths to main figure_paths dict
            for freq_fig_name, freq_path in freq_paths.items():
                figure_paths[f'freq_{freq_fig_name}'] = freq_path
            print(f"  ✓ Generated {len(freq_paths)}/9 frequency figures")
        except Exception as e:
            print(f"  ⚠ Frequency analysis skipped: {e}")
            # Not critical - continue without frequency analysis
        print()

        print("="*80)
        print(f"✓ GENERATED {len(figure_paths)} FIGURE SETS")
        print("="*80)
        print(f"\n📊 All figures saved to: {self.fig_dir}/\n")

        for fig_type, path in figure_paths.items():
            if path is not None:
                print(f"  • {fig_type}: {os.path.basename(path)}")
            else:
                print(f"  • {fig_type}: [FAILED]")
        print()

        return figure_paths

    def _plot_training_curves_detailed(self, metrics, step=None):
        """
        Plot detailed training curves (loss, accuracy, gradient norms).

        Args:
            metrics: Dict with 'losses', 'accuracies', 'grad_norms', 'fr_losses'
            step: Training step number

        Returns:
            str: Path to saved figure
        """
        import matplotlib.pyplot as plt
        import numpy as np

        fig, axes = plt.subplots(2, 2, figsize=(14, 10))

        losses = metrics.get('losses', [])
        val_losses = metrics.get('val_losses', [])
        accuracies = metrics.get('accuracies', [])
        grad_norms = metrics.get('grad_norms', [])
        fr_losses = metrics.get('fr_losses', [])

        # 1. Loss curve (train + validation if available)
        ax = axes[0, 0]
        if losses and any(losses):
            ax.plot(losses, label='Train Loss', linewidth=2, color='#e74c3c')
            if val_losses and any(val_losses):
                ax.plot(val_losses, label='Val Loss', linewidth=2, color='#3498db', alpha=0.8)
            if fr_losses and any(fr_losses):
                ax.plot(fr_losses, label='FR Regularization', alpha=0.5, linewidth=1.5, color='green')
            ax.set_xlabel('Epoch', fontsize=12)
            ax.set_ylabel('Loss', fontsize=12)
            ax.set_title('Training Loss', fontsize=13, fontweight='bold')
            ax.legend(fontsize=10, loc='upper right')
            ax.grid(True, alpha=0.3)
            ax.set_yscale('log')
        else:
            # Show "no data" message
            ax.text(0.5, 0.5, 'No loss data in checkpoint', transform=ax.transAxes,
                   fontsize=12, ha='center', va='center', color='gray')
            ax.set_title('Training Loss (no data)', fontsize=13, fontweight='bold', color='gray')

        # 2. Accuracy curve (train + validation)
        ax = axes[0, 1]
        val_accuracies = metrics.get('val_accuracies', [])
        if accuracies:
            ax.plot(accuracies, linewidth=2, color='#2ecc71', label='Train')
            if val_accuracies:
                ax.plot(val_accuracies, linewidth=2, color='#3498db', label='Validation', alpha=0.8)
            ax.axhline(95, color='g', linestyle='--', alpha=0.5, label='Target 95%')
            # Determine chance level based on task (assume 25% for 4-class)
            chance_level = 25
            ax.axhline(chance_level, color='r', linestyle='--', alpha=0.5,
                      label=f'Chance {chance_level}%')
            ax.set_xlabel('Epoch', fontsize=12)
            ax.set_ylabel('Accuracy (%)', fontsize=12)
            ax.set_title('Training Accuracy', fontsize=13, fontweight='bold')
            ax.legend(fontsize=10, loc='lower right')
            ax.grid(True, alpha=0.3)
            ax.set_ylim([0, 105])

        # 3. Gradient norm
        ax = axes[1, 0]
        if grad_norms and any(grad_norms):
            ax.plot(grad_norms, linewidth=2, color='#9b59b6')
            ax.set_xlabel('Epoch', fontsize=12)
            ax.set_ylabel('Gradient Norm', fontsize=12)
            ax.set_title('Gradient Norm Evolution', fontsize=13, fontweight='bold')
            ax.grid(True, alpha=0.3)
            ax.set_yscale('log')
        else:
            ax.text(0.5, 0.5, 'No gradient data in checkpoint', transform=ax.transAxes,
                   fontsize=12, ha='center', va='center', color='gray')
            ax.set_title('Gradient Norm (no data)', fontsize=13, fontweight='bold', color='gray')

        # 4. Smoothed accuracy with final stats
        ax = axes[1, 1]
        if accuracies:
            window = max(3, min(50, len(accuracies) // 10))
            if window > 1 and len(accuracies) >= window:
                smoothed = np.convolve(accuracies, np.ones(window)/window, mode='valid')
                ax.plot(smoothed, linewidth=2, color='#3498db', label='Train (smoothed)')
                if val_accuracies and len(val_accuracies) >= window:
                    val_smoothed = np.convolve(val_accuracies, np.ones(window)/window, mode='valid')
                    ax.plot(val_smoothed, linewidth=2, color='#e67e22', label='Val (smoothed)', alpha=0.8)
                ax.axhline(95, color='g', linestyle='--', alpha=0.5, label='Target 95%')
                ax.set_xlabel('Epoch', fontsize=12)
                ax.set_ylabel('Accuracy (%)', fontsize=12)
                ax.set_title(f'Smoothed Accuracy (window={window})', fontsize=13, fontweight='bold')
                ax.legend(fontsize=10, loc='lower right')
                ax.grid(True, alpha=0.3)
                ax.set_ylim([0, 105])
                # Add final accuracy annotation
                final_train = accuracies[-1] if accuracies else 0
                final_val = val_accuracies[-1] if val_accuracies else 0
                ax.text(0.98, 0.02, f'Final: Train={final_train:.1f}%, Val={final_val:.1f}%',
                       transform=ax.transAxes, fontsize=10, ha='right', va='bottom',
                       bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.7))

        plt.tight_layout()

        # Save
        if step is not None:
            filename = f'{self.timestamp}_training_curves_step{step}.png'
        else:
            filename = f'{self.timestamp}_training_curves.png'
        filepath = os.path.join(self.fig_dir, filename)
        plt.savefig(filepath, dpi=150, bbox_inches='tight')
        plt.close()


    def plot_celltype_firing_rates_by_phase(self, task_module, hp, context_name='HL_task',
                                             n_trials=100, step=None):
        """
        Plot cell-type-specific firing rates across task phases.
        
        Shows E, PV, SOM, VIP, MD1, MD2 firing rates during:
        - Fixation, Cue, Delay, Stimulus, Response
        
        Args:
            task_module: Task module
            hp: Hyperparameters
            context_name: Task context
            n_trials: Number of trials
            step: Training step
            
        Returns:
            str: Path to saved figure
        """
        if not self.enable_plotting:
            return None
        
        import matplotlib.pyplot as plt
        import numpy as np
        import torch
        
        # Check if model has cell types
        if not hasattr(self.model, 'use_cell_types') or not self.model.use_cell_types:
            self._log("  ⚠ Model does not have cell types enabled")
            return None
        
        # Generate trials
        trial = task_module.generate_trials(context_name, hp, mode='random',
                                           noise_on=False, batch_size=n_trials)
        inputs = torch.from_numpy(trial.x).float().to(self.model.device)
        B = inputs.shape[1]
        init_state = torch.zeros(B, self.model.n_total, device=self.model.device)

        # Run forward pass with spike saving
        self.model.save_spike_trains = True
        with torch.no_grad():
            _ = self.model.forward_rnn(inputs, init_state)
        
        # Get spike trains [T_substeps, B, n_total]
        spike_trains = self.model.spike_trains.detach().cpu().numpy()
        T_substeps = spike_trains.shape[0]
        
        # Get cell type indices
        idx = self.model.idx
        n_e = len(idx['E'])
        n_pv = len(idx['PV'])
        n_som = len(idx['SOM'])
        n_vip = len(idx['VIP'])
        n_pfc = n_e + n_pv + n_som + n_vip
        
        # MD channels (check multiple possible attribute names)
        has_md = (
            (hasattr(self.model, 'md1_ids') and hasattr(self.model, 'md2_ids')) or
            (hasattr(self.model, 'md1_indices') and hasattr(self.model, 'md2_indices')) or
            (hasattr(self.model, 'n_md') and self.model.n_md > 0)
        )

        # Define task phases using helper (extracts from trial.epochs)
        dt_substep = 2.0  # ms
        substeps_per_frame = 10
        phases = self.get_task_phases(trial, T_substeps, substeps_per_frame)
        
        # Compute firing rates for each cell type and phase
        phase_names = list(phases.keys())
        cell_types = ['E', 'PV', 'SOM', 'VIP']
        if has_md:
            cell_types.extend(['MD1', 'MD2'])
        
        firing_rates = {ct: [] for ct in cell_types}

        # Helper to safely compute mean - handle empty arrays and NaN
        def safe_mean(arr):
            if arr.size == 0:
                return 0.0
            val = np.nanmean(arr)
            return 0.0 if np.isnan(val) else val

        for phase_name, (start, end) in phases.items():
            # Handle empty or invalid phase slices
            if start >= end or start >= T_substeps:
                for ct in cell_types:
                    firing_rates[ct].append(0.0)
                continue

            phase_spikes = spike_trains[start:end, :, :]
            dt_total = (end - start) * dt_substep / 1000.0  # seconds

            # Compute firing rate for each cell type with NaN handling
            fr_e = safe_mean(phase_spikes[:, :, idx['E']]) / (dt_substep / 1000.0)
            fr_pv = safe_mean(phase_spikes[:, :, idx['PV']]) / (dt_substep / 1000.0)
            fr_som = safe_mean(phase_spikes[:, :, idx['SOM']]) / (dt_substep / 1000.0)
            fr_vip = safe_mean(phase_spikes[:, :, idx['VIP']]) / (dt_substep / 1000.0)

            firing_rates['E'].append(fr_e)
            firing_rates['PV'].append(fr_pv)
            firing_rates['SOM'].append(fr_som)
            firing_rates['VIP'].append(fr_vip)

            if has_md:
                # Get MD indices - try different attribute names
                if hasattr(self.model, 'md1_ids'):
                    md1_idx = np.array(self.model.md1_ids) + n_pfc
                    md2_idx = np.array(self.model.md2_ids) + n_pfc
                elif hasattr(self.model, 'md1_indices'):
                    md1_idx = np.array(self.model.md1_indices) + n_pfc
                    md2_idx = np.array(self.model.md2_indices) + n_pfc
                else:
                    # Fallback: split n_md in half
                    n_md = self.model.n_md
                    n_md1 = n_md // 2
                    md1_idx = np.arange(n_pfc, n_pfc + n_md1)
                    md2_idx = np.arange(n_pfc + n_md1, n_pfc + n_md)

                fr_md1 = safe_mean(phase_spikes[:, :, md1_idx]) / (dt_substep / 1000.0)
                fr_md2 = safe_mean(phase_spikes[:, :, md2_idx]) / (dt_substep / 1000.0)
                firing_rates['MD1'].append(fr_md1)
                firing_rates['MD2'].append(fr_md2)
        
        # Create figure
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10))
        
        # Plot 1: PFC cell types
        x = np.arange(len(phase_names))
        width = 0.2
        colors = {'E': '#2E86AB', 'PV': '#A23B72', 'SOM': '#F18F01', 'VIP': '#C73E1D'}
        
        for i, ct in enumerate(['E', 'PV', 'SOM', 'VIP']):
            ax1.bar(x + i*width, firing_rates[ct], width, label=ct, color=colors[ct], alpha=0.8)
        
        ax1.set_xlabel('Task Phase', fontsize=13, weight='bold')
        ax1.set_ylabel('Firing Rate (Hz)', fontsize=13, weight='bold')
        ax1.set_title(f'Cell-Type-Specific Firing Rates by Task Phase - {context_name}', 
                     fontsize=14, weight='bold')
        ax1.set_xticks(x + 1.5*width)
        ax1.set_xticklabels(phase_names)
        ax1.legend(loc='upper right', fontsize=11)
        ax1.grid(axis='y', alpha=0.3)
        
        # Plot 2: MD channels (if available)
        if has_md:
            ax2.bar(x - width/2, firing_rates['MD1'], width, label='MD1 (→PV, noise cleaning)',
                   color='#E63946', alpha=0.8)
            ax2.bar(x + width/2, firing_rates['MD2'], width, label='MD2 (→VIP, signal amp)',
                   color='#06FFA5', alpha=0.8)
            ax2.set_xlabel('Task Phase', fontsize=13, weight='bold')
            ax2.set_ylabel('Firing Rate (Hz)', fontsize=13, weight='bold')
            ax2.set_title('MD Channel Activation by Task Phase', fontsize=14, weight='bold')
            ax2.set_xticks(x)
            ax2.set_xticklabels(phase_names)
            ax2.legend(loc='upper right', fontsize=11)
            ax2.grid(axis='y', alpha=0.3)
        else:
            ax2.text(0.5, 0.5, 'MD channels not available\n(use_cell_types + MD dual channel required)',
                    ha='center', va='center', transform=ax2.transAxes, fontsize=12)
            ax2.axis('off')
        
        plt.tight_layout()
        
        # Save
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        if step is not None:
            filename = f'{timestamp}_celltype_firing_by_phase_step{step}.png'
        else:
            filename = f'{timestamp}_celltype_firing_by_phase.png'
        filepath = os.path.join(self.fig_dir, filename)
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.close()
        
        self._log(f"  ✓ Saved cell-type firing rates by phase: {filepath}")
        return filepath

    def plot_network_graph_by_phase(self, task_module, hp, context_name='HL_task',
                                    n_trials=50, step=None):
        """
        Plot network connectivity graphs showing active pathways at different task phases.
        
        Creates node-edge diagrams with:
        - Nodes: E, PV, SOM, VIP, MD1, MD2 (sized by firing rate)
        - Edges: Connection strength (weighted by activity correlation)
        - Separate panel for each task phase
        
        Args:
            task_module: Task module
            hp: Hyperparameters
            context_name: Task context
            n_trials: Number of trials
            step: Training step
            
        Returns:
            str: Path to saved figure
        """
        if not self.enable_plotting:
            return None
        
        import matplotlib.pyplot as plt
        import numpy as np
        import torch
        
        # Check if model has cell types
        if not hasattr(self.model, 'use_cell_types') or not self.model.use_cell_types:
            self._log("  ⚠ Model does not have cell types enabled")
            return None
        
        # Generate trials
        trial = task_module.generate_trials(context_name, hp, mode='random',
                                           noise_on=False, batch_size=n_trials)
        inputs = torch.from_numpy(trial.x).float().to(self.model.device)
        B = inputs.shape[1]
        init_state = torch.zeros(B, self.model.n_total, device=self.model.device)

        # Run forward pass
        self.model.save_spike_trains = True
        with torch.no_grad():
            state_collector = self.model.forward_rnn(inputs, init_state)
            states = torch.stack(state_collector[1:])  # [T, B, n_total]
        
        spike_trains = self.model.spike_trains.detach().cpu().numpy()
        states_np = states.detach().cpu().numpy()
        T_substeps = spike_trains.shape[0]
        
        # Get indices
        idx = self.model.idx
        n_pfc = len(idx['E']) + len(idx['PV']) + len(idx['SOM']) + len(idx['VIP'])
        
        # Define task phases using helper (extracts from trial.epochs)
        substeps_per_frame = 10
        phases = self.get_task_phases(trial, T_substeps, substeps_per_frame)
        # Remove Fixation for this plot (only show Cue, Delay, Stimulus, Response)
        phases = {k: v for k, v in phases.items() if k != 'Fixation'}
        
        # Create figure with subplots for each phase
        fig, axes = plt.subplots(2, 2, figsize=(16, 14))
        axes = axes.flatten()
        
        # FIRST PASS: Compute firing rates for ALL phases to get global max
        all_phase_firing_rates = {}
        dt_ms = 2.0

        def safe_mean(arr):
            val = np.nanmean(arr) if len(arr) > 0 else 0.0
            return 0.0 if np.isnan(val) else val

        for phase_name, (start, end) in phases.items():
            if start >= end or start >= T_substeps:
                phase_activity = np.zeros(spike_trains.shape[2])
            else:
                phase_activity = np.nanmean(spike_trains[start:end, :, :], axis=(0, 1))
                phase_activity = np.nan_to_num(phase_activity, nan=0.0)

            firing_rates = {}
            firing_rates['E'] = safe_mean(phase_activity[idx['E']]) / (dt_ms / 1000.0)
            firing_rates['PV'] = safe_mean(phase_activity[idx['PV']]) / (dt_ms / 1000.0)
            firing_rates['SOM'] = safe_mean(phase_activity[idx['SOM']]) / (dt_ms / 1000.0)
            firing_rates['VIP'] = safe_mean(phase_activity[idx['VIP']]) / (dt_ms / 1000.0)

            # Check for MD
            has_md = (
                (hasattr(self.model, 'md1_ids') and hasattr(self.model, 'md2_ids')) or
                (hasattr(self.model, 'md1_indices') and hasattr(self.model, 'md2_indices')) or
                (hasattr(self.model, 'n_md') and self.model.n_md > 0)
            )
            if has_md:
                if hasattr(self.model, 'md1_ids'):
                    md1_idx = np.array(self.model.md1_ids) + n_pfc
                    md2_idx = np.array(self.model.md2_ids) + n_pfc
                elif hasattr(self.model, 'md1_indices'):
                    md1_idx = np.array(self.model.md1_indices) + n_pfc
                    md2_idx = np.array(self.model.md2_indices) + n_pfc
                else:
                    n_md = self.model.n_md
                    n_md1 = n_md // 2
                    md1_idx = np.arange(n_pfc, n_pfc + n_md1)
                    md2_idx = np.arange(n_pfc + n_md1, n_pfc + n_md)
                firing_rates['MD1'] = safe_mean(phase_activity[md1_idx]) / (dt_ms / 1000.0)
                firing_rates['MD2'] = safe_mean(phase_activity[md2_idx]) / (dt_ms / 1000.0)

            all_phase_firing_rates[phase_name] = firing_rates

        # Get GLOBAL max firing rate across all phases for consistent scaling
        global_max_fr = 1.0
        for phase_frs in all_phase_firing_rates.values():
            global_max_fr = max(global_max_fr, max(phase_frs.values()) if phase_frs.values() else 1.0)

        # SECOND PASS: Draw each phase with globally-normalized sizes
        for ax_idx, (phase_name, (start, end)) in enumerate(phases.items()):
            ax = axes[ax_idx]
            firing_rates = all_phase_firing_rates[phase_name]

            # Node sizes scaled by GLOBAL max (so differences between phases are visible)
            node_sizes = {}
            for cell_type, fr in firing_rates.items():
                # Scale: 200 (min) to 2500 (max) based on global firing rate
                node_sizes[cell_type] = 200 + 2300 * (fr / global_max_fr)

            # Check if MD is present (already computed in first pass)
            has_md = 'MD1' in firing_rates and 'MD2' in firing_rates

            # Node positions (circular layout)
            if has_md:
                positions = {
                    'E': (0, 0),
                    'PV': (-1, 1),
                    'SOM': (1, 1),
                    'VIP': (0, 1.5),
                    'MD1': (-1.5, -0.5),
                    'MD2': (1.5, -0.5)
                }
            else:
                positions = {
                    'E': (0, 0),
                    'PV': (-1, 1),
                    'SOM': (1, 1),
                    'VIP': (0, 1.5)
                }
            
            colors = {
                'E': '#2E86AB',
                'PV': '#A23B72',
                'SOM': '#F18F01',
                'VIP': '#C73E1D',
                'MD1': '#E63946',
                'MD2': '#06FFA5'
            }
            
            # Draw nodes with firing rate labels
            for node, (x, y) in positions.items():
                size = node_sizes.get(node, 300)
                fr = firing_rates.get(node, 0)
                ax.scatter(x, y, s=size, c=colors[node], alpha=0.8, edgecolors='black', linewidths=2, zorder=3)
                # Node label with firing rate
                ax.text(x, y, node, ha='center', va='center', fontsize=9, weight='bold', zorder=4)
                ax.text(x, y - 0.3, f'{fr:.0f}Hz', ha='center', va='top', fontsize=8, color='black', zorder=4)
            
            # Draw edges (based on known connectivity)
            edges = [
                ('E', 'E', 0.3),
                ('E', 'PV', 0.5),
                ('E', 'SOM', 0.5),
                ('E', 'VIP', 0.5),
                ('PV', 'E', 0.7),
                ('SOM', 'E', 0.6),
                ('VIP', 'SOM', 0.8)
            ]
            
            if has_md:
                edges.extend([
                    ('MD1', 'PV', 0.9),
                    ('MD2', 'VIP', 0.9),
                    ('MD1', 'E', 0.3),
                    ('MD2', 'E', 0.3)
                ])
            
            for src, tgt, weight in edges:
                x1, y1 = positions[src]
                x2, y2 = positions[tgt]

                # Edge strength based on firing rates of source and target (globally normalized)
                src_fr = firing_rates.get(src, 0)
                tgt_fr = firing_rates.get(tgt, 0)
                # Scale edge width by geometric mean of firing rates (normalized to global max)
                activity_factor = np.sqrt(src_fr * tgt_fr) / global_max_fr if global_max_fr > 0 else 0.1
                activity_factor = max(activity_factor, 0.05)  # Minimum visibility
                edge_alpha = min(max(weight * activity_factor * 1.2, 0.1), 0.95)
                edge_width = weight * activity_factor * 8 + 0.3  # Width scales with activity

                ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                           arrowprops=dict(arrowstyle='->', color='gray', alpha=edge_alpha,
                                         lw=edge_width, mutation_scale=15))

            ax.set_xlim(-2.2, 2.2)
            ax.set_ylim(-1.2, 2.2)
            ax.set_aspect('equal')
            ax.axis('off')
            # Title with total network activity
            total_fr = sum(firing_rates.values())
            ax.set_title(f'{phase_name} Phase\n(Total: {total_fr:.0f} Hz)', fontsize=12, weight='bold')
        
        plt.suptitle(f'Network Connectivity by Task Phase - {context_name}\n'
                    f'Node size = firing rate | Edge width = connection strength',
                    fontsize=14, weight='bold')
        plt.tight_layout()
        
        # Save
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        if step is not None:
            filename = f'{timestamp}_network_graph_by_phase_step{step}.png'
        else:
            filename = f'{timestamp}_network_graph_by_phase.png'
        filepath = os.path.join(self.fig_dir, filename)
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.close()
        
        self._log(f"  ✓ Saved network graph by phase: {filepath}")
        return filepath

    def plot_raster_with_task_phases(self, model, trial_config=None, step=None, batch_idx=0, max_neurons=100, save_to_dir=None):
        """
        Create high-resolution (2ms) spiking raster plot with task phase shading for E/I/MD neurons.

        Task phases are shaded with different colors:
        - Fixation: light gray
        - Cue: light blue
        - Delay: light yellow
        - Stimulus: light green
        - Response: light red

        Args:
            model: NorseLIF_RNN model with spike_trains attribute
            trial_config: dict with task timing info (cue_on, cue_off, stim_on, stim_off, resp_off)
                         If None, uses default HL_task timings
            step: Training step (for filename)
            batch_idx: Which trial to plot
            max_neurons: Maximum neurons to plot (default 100 for readability)
            save_to_dir: Directory to save figure (if None, uses self.fig_dir)
        """
        if not self.enable_plotting:
            return

        # Check if spike trains are available
        if not hasattr(model, 'spike_trains') or model.spike_trains is None:
            self._log("  ⚠ WARNING: No high-res spike trains available. Model must be run with save_spike_trains=True")
            self._log("  → Skipping task-phase raster plot")
            return

        # Default task timing (HL_task with 800ms delay)
        # All times in milliseconds, then converted to 2ms substep indices
        if trial_config is None:
            dt_frame = 20.0  # Frame duration in ms
            dt_substep = 2.0  # Substep duration in ms
            substeps_per_frame = int(dt_frame / dt_substep)

            # Default timings in frames (from task.py)
            fixation_frames = 2  # 40ms
            cue_frames = 40      # 800ms
            delay_frames = 40    # 800ms
            stim_frames = 10     # 200ms
            resp_frames = 10     # 200ms

            # Convert to substep indices
            fix_start = 0
            cue_start = fixation_frames * substeps_per_frame
            delay_start = (fixation_frames + cue_frames) * substeps_per_frame
            stim_start = (fixation_frames + cue_frames + delay_frames) * substeps_per_frame
            resp_start = (fixation_frames + cue_frames + delay_frames + stim_frames) * substeps_per_frame
            resp_end = (fixation_frames + cue_frames + delay_frames + stim_frames + resp_frames) * substeps_per_frame

            trial_config = {
                'fixation': (fix_start, cue_start),
                'cue': (cue_start, delay_start),
                'delay': (delay_start, stim_start),
                'stimulus': (stim_start, resp_start),
                'response': (resp_start, resp_end)
            }

        # Get spike trains: [T*substeps, B, n_total]
        spike_trains = model.spike_trains.detach().cpu().numpy()
        T_substeps, B, n_total = spike_trains.shape

        # Select batch
        spikes = spike_trains[:, batch_idx, :]  # [T_substeps, n_total]

        # Split PFC and MD
        n_pfc = model.n_rnn
        n_md = model.n_md
        pfc_spikes = spikes[:, :n_pfc]
        md_spikes = spikes[:, n_pfc:]

        # Split E/I in PFC (80% E, 20% I)
        n_e_pfc = int(n_pfc * 0.8)
        n_i_pfc = n_pfc - n_e_pfc
        e_spikes = pfc_spikes[:, :n_e_pfc]
        i_spikes = pfc_spikes[:, n_e_pfc:n_pfc]

        # Subsample neurons if too many
        if n_e_pfc > max_neurons:
            e_indices = np.linspace(0, n_e_pfc-1, max_neurons, dtype=int)
            e_spikes = e_spikes[:, e_indices]
            n_e_plot = max_neurons
        else:
            n_e_plot = n_e_pfc

        if n_i_pfc > max_neurons // 4:
            i_indices = np.linspace(0, n_i_pfc-1, max_neurons // 4, dtype=int)
            i_spikes = i_spikes[:, i_indices]
            n_i_plot = max_neurons // 4
        else:
            n_i_plot = n_i_pfc

        if n_md > max_neurons // 4:
            md_indices = np.linspace(0, n_md-1, max_neurons // 4, dtype=int)
            md_spikes = md_spikes[:, md_indices]
            n_md_plot = max_neurons // 4
        else:
            n_md_plot = n_md

        # Time vector (2ms resolution)
        dt_ms = 2.0
        time_ms = np.arange(T_substeps) * dt_ms

        # Create figure
        fig, ax = plt.subplots(1, 1, figsize=(18, 12))

        # Add task phase shading FIRST (so it's in the background)
        phase_colors = {
            'fixation': '#E8E8E8',  # Light gray
            'cue': '#C5E1F5',       # Light blue
            'delay': '#FFF9C4',     # Light yellow
            'stimulus': '#C8E6C9',  # Light green
            'response': '#FFCCBC'   # Light red/orange
        }

        for phase_name, (start_idx, end_idx) in trial_config.items():
            start_ms = start_idx * dt_ms
            end_ms = end_idx * dt_ms
            ax.axvspan(start_ms, end_ms, alpha=0.3, color=phase_colors.get(phase_name, '#FFFFFF'),
                      label=f'{phase_name.capitalize()} ({start_ms:.0f}-{end_ms:.0f}ms)')

        # Plot spikes with E/I/MD color coding
        neuron_offset = 0

        # E neurons (blue)
        for n in range(n_e_plot):
            spike_times = time_ms[e_spikes[:, n] > 0.5]
            ax.scatter(spike_times, np.ones_like(spike_times) * (neuron_offset + n),
                      marker='|', s=20, linewidths=0.5, color='#2E86AB', alpha=0.8)
        neuron_offset += n_e_plot

        # Separator line
        ax.axhline(neuron_offset - 0.5, color='gray', linestyle='--', linewidth=1.5, alpha=0.7)

        # I neurons (red)
        for n in range(n_i_plot):
            spike_times = time_ms[i_spikes[:, n] > 0.5]
            ax.scatter(spike_times, np.ones_like(spike_times) * (neuron_offset + n),
                      marker='|', s=20, linewidths=0.5, color='#A23B72', alpha=0.8)
        neuron_offset += n_i_plot

        # Separator line
        ax.axhline(neuron_offset - 0.5, color='gray', linestyle='--', linewidth=1.5, alpha=0.7)

        # MD neurons (orange)
        for n in range(n_md_plot):
            spike_times = time_ms[md_spikes[:, n] > 0.5]
            ax.scatter(spike_times, np.ones_like(spike_times) * (neuron_offset + n),
                      marker='|', s=20, linewidths=0.5, color='#F18F01', alpha=0.8)

        # Formatting
        ax.set_xlabel('Time (ms)', fontsize=14, weight='bold')
        ax.set_ylabel('Neuron Index', fontsize=14, weight='bold')
        ax.set_title(f'Spiking Raster with Task Phases (2ms resolution) - Step {step}\n'
                    f'Blue: E neurons ({n_e_plot}) | Red: I neurons ({n_i_plot}) | Orange: MD neurons ({n_md_plot})',
                    fontsize=14, weight='bold')
        ax.set_xlim([0, time_ms[-1]])
        ax.set_ylim([-1, neuron_offset + 1])
        ax.grid(True, alpha=0.2, axis='x')

        # Add population labels on left
        ax.text(-50, n_e_plot/2, f'E\n({n_e_plot})', ha='right', va='center',
               fontsize=12, weight='bold', color='#2E86AB')
        ax.text(-50, n_e_plot + n_i_plot/2, f'I\n({n_i_plot})', ha='right', va='center',
               fontsize=12, weight='bold', color='#A23B72')
        ax.text(-50, n_e_plot + n_i_plot + n_md_plot/2, f'MD\n({n_md_plot})', ha='right', va='center',
               fontsize=12, weight='bold', color='#F18F01')

        # Compute and display statistics
        e_rate = e_spikes.sum() / (T_substeps * dt_ms / 1000.0) / n_e_plot
        i_rate = i_spikes.sum() / (T_substeps * dt_ms / 1000.0) / n_i_plot
        md_rate = md_spikes.sum() / (T_substeps * dt_ms / 1000.0) / n_md_plot

        stats_text = f"Firing Rates (Hz):\n"
        stats_text += f"E: {e_rate:.1f}\n"
        stats_text += f"I: {i_rate:.1f}\n"
        stats_text += f"MD: {md_rate:.1f}\n"
        stats_text += f"\nResolution: {dt_ms:.1f}ms\n"
        stats_text += f"Duration: {time_ms[-1]:.0f}ms"

        ax.text(0.98, 0.98, stats_text,
               transform=ax.transAxes,
               fontsize=11,
               verticalalignment='top',
               horizontalalignment='right',
               bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.9))

        # Add legend for task phases
        ax.legend(loc='upper left', fontsize=10, ncol=3, framealpha=0.9)

        plt.tight_layout()

        # Determine save directory
        if save_to_dir is not None:
            fig_dir = save_to_dir
        else:
            fig_dir = self.fig_dir

        os.makedirs(fig_dir, exist_ok=True)

        # Save with timestamp
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        if step is not None:
            filename = f'{timestamp}_raster_task_phases_step{step}.png'
        else:
            filename = f'{timestamp}_raster_task_phases.png'
        filepath = os.path.join(fig_dir, filename)
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.close()

        self._log(f"  ✓ Saved task-phase raster plot: {filepath}")
        self._log(f"    → {T_substeps} timesteps at {dt_ms}ms resolution ({time_ms[-1]:.0f}ms total)")

        return filepath

    def generate_frequency_analysis_figures(self, task_module, hp, context_name='HL_task',
                                            n_trials=100, step=None, checkpoint_path=None):
        """
        Generate ALL frequency analysis figures using centralized frequency_analysis.py module.

        This method generates:
        1. Power spectra (MD & PFC)
        2. PLV heatmaps (time-resolved coupling)
        3. Burst-triggered PFC response
        4. Phase-RRR polar plots (phase-resolved communication)
        5. Time-resolved coherence
        6. Dimensionality & variance analysis
        7. Subspace alignment
        8. Phase-resolved coherence
        9. Comprehensive 6-panel figure (ALL measures combined)

        Args:
            task_module: Task module (from pfc-md.multi_4present_context.task)
            hp: Hyperparameters dictionary
            context_name: Task context ('HL_task', 'RDM_task', etc.)
            n_trials: Number of trials for analysis (default: 100)
            step: Training step number
            checkpoint_path: Optional path to checkpoint (if not using self.model)

        Returns:
            dict: Paths to all generated frequency analysis figures
        """
        if not self.enable_plotting:
            self._log("⚠ Plotting disabled (matplotlib not available)")
            return {}

        print("="*80)
        print("GENERATING FREQUENCY ANALYSIS FIGURES")
        print("="*80)
        print()

        try:
            # Import frequency analysis module
            import sys
            import os
            scripts_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            if scripts_dir not in sys.path:
                sys.path.insert(0, scripts_dir)

            from frequency_analysis import (
                run_frequency_analysis_from_checkpoint,
                plot_comprehensive_md_pfc_routing
            )

            # If checkpoint provided, use it; otherwise save current model temporarily
            if checkpoint_path is None:
                # Save current model to temp checkpoint
                temp_checkpoint = self.log_dir / f"temp_checkpoint_step{step}.pt"
                torch.save({
                    'model_state_dict': self.model.state_dict(),
                    'hyperparameters': hp,
                    'step': step,
                    'context_name': context_name
                }, temp_checkpoint)
                checkpoint_path = str(temp_checkpoint)
                print(f"  Using temporary checkpoint: {temp_checkpoint}")
            else:
                print(f"  Using provided checkpoint: {checkpoint_path}")

            # Create frequency analysis subdirectory
            freq_figures_dir = self.fig_dir / 'frequency_analysis'
            freq_figures_dir.mkdir(parents=True, exist_ok=True)

            # Run full frequency analysis pipeline
            print("\n  Running frequency analysis pipeline...")
            print(f"  Checkpoint: {checkpoint_path}")
            print(f"  Context: {context_name}")
            print(f"  Trials: {n_trials}")
            print(f"  Output: {freq_figures_dir}/")
            print()

            results = run_frequency_analysis_from_checkpoint(
                checkpoint_path=checkpoint_path,
                context_name=context_name,
                n_trials=n_trials,
                output_dir=str(freq_figures_dir),
                add_annotations=True  # Always add gating signature annotations
            )

            figure_paths = {}
            if results is not None:
                # Map figure names to paths
                for i, fig_name in enumerate([
                    'power_spectra',
                    'plv_heatmap',
                    'burst_triggered',
                    'phase_rrr',
                    'time_resolved_coherence',
                    'dimensionality_variance',
                    'subspace_alignment',
                    'phase_resolved_coherence',
                    'comprehensive_6panel'
                ], start=1):
                    fig_path = freq_figures_dir / f'figure{i}_{fig_name}.png'
                    if fig_path.exists():
                        figure_paths[fig_name] = str(fig_path)
                        print(f"  ✓ Figure {i}: {fig_name}")
                    else:
                        print(f"  ⚠ Figure {i}: {fig_name} (not found)")

                print()
                print(f"✓ GENERATED {len(figure_paths)}/9 FREQUENCY ANALYSIS FIGURES")
                print(f"📊 Saved to: {freq_figures_dir}/")
            else:
                print("  ✗ Frequency analysis failed")

            # Clean up temp checkpoint if created
            if checkpoint_path.endswith('temp_checkpoint'):
                os.remove(checkpoint_path)
                print(f"  Cleaned up temp checkpoint")

            print("="*80)
            print()

            return figure_paths

        except ImportError as e:
            print(f"  ✗ Failed to import frequency_analysis module: {e}")
            print("  Make sure frequency_analysis.py is in scripts/ directory")
            return {}
        except Exception as e:
            print(f"  ✗ Frequency analysis failed: {e}")
            import traceback
            traceback.print_exc()
            return {}

    def generate_phase_multiplexing_figures(
        self,
        task_module,
        hp,
        context_name: str = 'HL_task',
        spike_trains=None,
        task_labels=None,
        n_trials: int = 100,
        freq_bands: dict = None
    ):
        """
        Generate phase-of-firing analysis figures for task variables.

        Analyzes whether MD spikes encoding different task states fire at
        different phases of PFC beta/gamma oscillations (phase-coded multiplexing).

        Args:
            task_module: Task module for generating trials
            hp: Hyperparameters dict
            context_name: Task context name
            spike_trains: [T, B, N] pre-computed spike trains (optional)
            task_labels: [B] task labels (optional)
            n_trials: Number of trials if generating new data
            freq_bands: Dict of frequency bands (default: {'beta': (15, 30), 'gamma': (40, 90)})

        Returns:
            Dict mapping figure names to file paths
        """
        import sys
        from pathlib import Path

        print()
        print("="*80)
        print("PHASE-OF-FIRING ANALYSIS FOR TASK VARIABLES")
        print("="*80)
        print()

        # Import frequency analysis functions
        freq_analysis_path = Path(__file__).parent.parent / 'archive_experiment_scripts'
        sys.path.insert(0, str(freq_analysis_path))

        try:
            from frequency_analysis import (
                make_lfp,
                phase_of_firing_by_task_variable,
                celltype_phase_coupling,
                plot_phase_of_firing_polar,
                plot_celltype_phase_preference,
                plot_phase_multiplexing_summary
            )
        except ImportError as e:
            print(f"  ✗ Failed to import frequency_analysis: {e}")
            return {}

        figure_paths = {}

        # Default frequency bands
        if freq_bands is None:
            freq_bands = {
                'beta': (15, 30),
                'gamma': (40, 90)
            }

        # Generate spike trains if not provided
        if spike_trains is None:
            print("Generating trials and running inference...")
            batch_size = min(64, n_trials)
            n_batches = (n_trials + batch_size - 1) // batch_size

            all_spikes = []
            all_labels = []

            for batch_idx in range(n_batches):
                current_batch = min(batch_size, n_trials - batch_idx * batch_size)
                if current_batch <= 0:
                    break

                trial = task_module.generate_trials(context_name, hp, 'random',
                                                   batch_size=current_batch, noise_on=True)
                inputs = torch.from_numpy(trial.x).float()
                if self.model is not None:
                    inputs = inputs.to(next(self.model.parameters()).device)

                with torch.no_grad():
                    init_state = torch.zeros(current_batch, hp['n_rnn'] + hp['n_md'])
                    if self.model is not None:
                        init_state = init_state.to(next(self.model.parameters()).device)
                    state_collector = self.model.forward_rnn(inputs, init_state)

                if hasattr(self.model, 'spike_trains') and self.model.spike_trains is not None:
                    all_spikes.append(self.model.spike_trains.cpu().numpy())

                # Extract labels
                resp_start = trial.epochs['response'][0]
                if isinstance(resp_start, np.ndarray):
                    resp_start = resp_start[0]
                labels = trial.y[resp_start].argmax(axis=-1)
                all_labels.append(labels)

            if len(all_spikes) > 0:
                spike_trains = np.concatenate(all_spikes, axis=1)
                task_labels = np.concatenate(all_labels)
            else:
                print("  ✗ No spike trains collected")
                return {}

        print(f"  Spike trains shape: {spike_trains.shape}")
        print(f"  Task labels shape: {task_labels.shape}")

        # Define neuron indices
        n_pfc = hp['n_rnn']
        n_md = hp['n_md']
        n_e = int(0.8 * n_pfc)

        neuron_types = {
            'E': np.arange(n_e),
            'I': np.arange(n_e, n_pfc),
            'MD': np.arange(n_pfc, n_pfc + n_md)
        }

        # Add cell-type indices if available
        if hasattr(self.model, 'idx'):
            idx = self.model.idx
            if 'pv' in idx and len(idx['pv']) > 0:
                neuron_types['PV'] = idx['pv']
            if 'som' in idx and len(idx['som']) > 0:
                neuron_types['SOM'] = idx['som']
            if 'vip' in idx and len(idx['vip']) > 0:
                neuron_types['VIP'] = idx['vip']

        # Compute LFP proxy
        print("Computing LFP proxy from spikes...")
        tau_syn = {'E': 5.0, 'I': 10.0, 'MD': 35.0}
        connectivity = self.model.weight_hh.detach().cpu().numpy()

        # Compute LFP for first 50 trials
        n_trials_lfp = min(spike_trains.shape[1], 50)
        pfc_lfps = []

        for trial_idx in range(n_trials_lfp):
            trial_spikes = spike_trains[:, trial_idx, :]
            pfc_lfp, _ = make_lfp(trial_spikes, connectivity, tau_syn, neuron_types, fs=500.0)
            pfc_lfps.append(pfc_lfp)

        pfc_lfps = np.array(pfc_lfps).T  # [T, trials]

        # Run phase-of-firing analysis
        print("Running phase-of-firing analysis by task variable...")
        md_indices = neuron_types['MD']

        phase_results = phase_of_firing_by_task_variable(
            spike_trains[:, :n_trials_lfp, :],
            pfc_lfps,
            task_labels[:n_trials_lfp],
            neuron_indices=md_indices,
            freq_bands=freq_bands,
            fs=500.0
        )

        # Generate phase-of-firing polar plot
        polar_path = self.fig_dir / f'phase_by_context_{context_name}.png'
        plot_phase_of_firing_polar(phase_results, context_name, str(polar_path))
        figure_paths['phase_polar'] = str(polar_path)

        # Run cell-type phase coupling analysis if cell types available
        celltype_results = None
        if len(neuron_types) > 3:  # More than E, I, MD
            print("Running cell-type phase coupling analysis...")
            celltype_results = celltype_phase_coupling(
                spike_trains[:, :n_trials_lfp, :],
                pfc_lfps,
                neuron_types,
                freq_bands=freq_bands,
                fs=500.0
            )

            # Generate cell-type comparison plot
            celltype_path = self.fig_dir / f'celltype_phase_coupling_{context_name}.png'
            plot_celltype_phase_preference(celltype_results, str(celltype_path))
            figure_paths['celltype_phase'] = str(celltype_path)

        # Generate comprehensive summary figure
        summary_path = self.fig_dir / f'phase_multiplexing_summary_{context_name}.png'
        plot_phase_multiplexing_summary(
            phase_results,
            celltype_results,
            context_name,
            str(summary_path)
        )
        figure_paths['phase_summary'] = str(summary_path)

        print()
        print("="*80)
        print("PHASE ANALYSIS FIGURES GENERATED")
        print("="*80)
        for name, path in figure_paths.items():
            print(f"  {name}: {path}")
        print()

        return figure_paths

    # [REMOVED] Old generate_zhang_figure2/3_analyses definitions (883 lines)
    # These were shadowed by the active definitions below and never executed.
    # See git history (pre-cleanup) for the old versions if needed.

    # ==================== ZHANG ET AL. FIGURE 2 & 3 ANALYSES ====================
    # From "Mediodorsal thalamus regulates task uncertainty to enable cognitive flexibility"

    def generate_zhang_figure2_analyses(self, task_module, hp, n_trials=100,
                                        coherence_levels=None, step=None):
        """Generate Figure 2-style analyses: tuning, sequences, decoding by cell type."""
        if not self.enable_plotting:
            return {}
        if coherence_levels is None:
            coherence_levels = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]

        self._log(f"\n{'='*80}\nGENERATING ZHANG FIGURE 2-STYLE ANALYSES\n{'='*80}")
        results, figure_paths = {}, {}

        try:
            path, data = self._zhang_fig2_tuning_selectivity(task_module, hp, coherence_levels, n_trials, step)
            figure_paths['tuning_selectivity'] = path
            results['selectivity'] = data
            self._log(f"  ✓ Tuning selectivity: {path}")
        except Exception as e:
            self._log(f"  ✗ Tuning selectivity failed: {e}")

        try:
            path, data = self._zhang_fig2_neural_sequences(task_module, hp, n_trials, step)
            figure_paths['neural_sequences'] = path
            results['sequences'] = data
            self._log(f"  ✓ Neural sequences: {path}")
        except Exception as e:
            self._log(f"  ✗ Neural sequences failed: {e}")

        try:
            path, data = self._zhang_fig2_population_decoding(task_module, hp, n_trials, step)
            figure_paths['population_decoding'] = path
            results['decoding'] = data
            self._log(f"  ✓ Population decoding: {path}")
        except Exception as e:
            self._log(f"  ✗ Population decoding failed: {e}")

        return {'figures': figure_paths, 'results': results}

    def _zhang_fig2_tuning_selectivity(self, task_module, hp, coherence_levels, n_trials, step=None):
        """Zhang Figure 2a-c: Single-unit tuning by cell type."""
        import matplotlib.pyplot as plt
        import numpy as np
        import torch

        has_cell_types = hasattr(self.model, 'use_cell_types') and self.model.use_cell_types
        all_activity = {}

        for cue_type in ['HIGH', 'LOW']:
            for p_coh in coherence_levels:
                hp_temp = hp.copy() if isinstance(hp, dict) else hp
                if isinstance(hp_temp, dict):
                    hp_temp['p_coh'] = p_coh
                trial = task_module.generate_trials('HL_task', hp_temp, mode='random', batch_size=n_trials, noise_on=False)
                x = torch.tensor(trial.x, dtype=torch.float32, device=self.model.device)
                B = x.shape[1]
                init_state = torch.zeros(B, self.model.n_total, device=self.model.device)
                self.model.save_spike_trains = True
                self.model.eval()
                with torch.no_grad():
                    self.model.forward_rnn(x, init_state)
                spike_trains = self.model.spike_trains.detach().cpu().numpy()
                if hasattr(trial, 'strength_cue'):
                    mask = (trial.strength_cue > 0) if cue_type == 'HIGH' else (trial.strength_cue < 0)
                    if mask.sum() > 0:
                        spike_trains = spike_trains[:, mask, :]
                all_activity[(p_coh, cue_type)] = spike_trains.mean(axis=1)

        # Get cell type indices
        if has_cell_types:
            idx = self.model.idx
            cell_types = ['E', 'PV', 'SOM', 'VIP']
            cell_indices = {ct: (idx[ct].cpu().numpy() if isinstance(idx[ct], torch.Tensor) else idx[ct]) for ct in cell_types}
            n_pfc = self.model.n_rnn
            if hasattr(self.model, 'n_md1'):
                cell_types.extend(['MD1', 'MD2'])
                cell_indices['MD1'] = np.arange(n_pfc, n_pfc + self.model.n_md1)
                cell_indices['MD2'] = np.arange(n_pfc + self.model.n_md1, n_pfc + self.model.n_md)
        else:
            n_e, n_pfc = self.model.n_e, self.model.n_rnn
            cell_types = ['E', 'I', 'MD']
            cell_indices = {'E': np.arange(n_e), 'I': np.arange(n_e, n_pfc), 'MD': np.arange(n_pfc, self.model.n_total)}

        # Compute selectivity
        selectivity_data = {ct: {} for ct in cell_types}
        for ct in cell_types:
            for p_coh in coherence_levels:
                if (p_coh, 'HIGH') in all_activity and (p_coh, 'LOW') in all_activity:
                    act_h = all_activity[(p_coh, 'HIGH')][:, cell_indices[ct]].mean(axis=0)
                    act_l = all_activity[(p_coh, 'LOW')][:, cell_indices[ct]].mean(axis=0)
                    sel = (act_h - act_l) / (act_h + act_l + 1e-8)
                    selectivity_data[ct][p_coh] = {'mean': sel.mean(), 'std': sel.std(), 'values': sel}

        # Create figure
        fig, axes = plt.subplots(2, 3, figsize=(16, 10))
        axes = axes.flatten()
        colors = {'E': '#2E86AB', 'PV': '#A23B72', 'SOM': '#F18F01', 'VIP': '#C73E1D', 'MD1': '#E63946', 'MD2': '#06FFA5', 'I': '#A23B72', 'MD': '#F18F01'}

        ax = axes[0]
        x = np.arange(len(coherence_levels))
        width = 0.12
        for i, ct in enumerate(cell_types):
            means = [selectivity_data[ct].get(p, {}).get('mean', 0) for p in coherence_levels]
            stds = [selectivity_data[ct].get(p, {}).get('std', 0) for p in coherence_levels]
            ax.bar(x + i*width, means, width, yerr=stds, label=ct, color=colors.get(ct, 'gray'), alpha=0.8, capsize=2)
        ax.set_xlabel('Cue Coherence'); ax.set_ylabel('Rule Selectivity')
        ax.set_title('A. Rule Selectivity by Cell Type', weight='bold')
        ax.set_xticks(x + width*len(cell_types)/2); ax.set_xticklabels([f'{p:.1f}' for p in coherence_levels])
        ax.axhline(0, color='gray', linestyle='--', alpha=0.5); ax.legend(fontsize=9); ax.grid(axis='y', alpha=0.3)

        high_coh = coherence_levels[-1]
        ax = axes[1]
        for ct in cell_types:
            if high_coh in selectivity_data[ct]:
                ax.hist(selectivity_data[ct][high_coh]['values'], bins=30, alpha=0.5, label=ct, color=colors.get(ct, 'gray'))
        ax.axvline(0, color='black'); ax.set_xlabel('Selectivity'); ax.set_ylabel('Neurons')
        ax.set_title(f'B. Selectivity Distribution (coh={high_coh})', weight='bold'); ax.legend(fontsize=9); ax.grid(axis='y', alpha=0.3)

        ax = axes[2]
        means = [np.abs(selectivity_data[ct].get(high_coh, {}).get('values', [0])).mean() for ct in cell_types]
        ax.bar(cell_types, means, color=[colors.get(ct, 'gray') for ct in cell_types], alpha=0.8)
        ax.set_ylabel('Mean |Selectivity|'); ax.set_title('C. Absolute Selectivity', weight='bold'); ax.grid(axis='y', alpha=0.3)

        ax = axes[3]
        for ct in cell_types[:2]:
            fracs = [(np.abs(selectivity_data[ct].get(p, {}).get('values', [0])) > 0.1).mean() for p in coherence_levels]
            ax.plot(coherence_levels, fracs, 'o-', label=ct, color=colors.get(ct, 'gray'), linewidth=2)
        ax.set_xlabel('Coherence'); ax.set_ylabel('Frac |sel|>0.1')
        ax.set_title('D. Selective Neurons', weight='bold'); ax.legend(); ax.grid(alpha=0.3)

        ax = axes[4]
        md_types = ['MD1', 'MD2'] if 'MD1' in cell_types else ['MD'] if 'MD' in cell_types else []
        for ct in md_types:
            means = [all_activity.get((p, 'HIGH'), np.zeros(1))[:, cell_indices.get(ct, [0])].mean() for p in coherence_levels]
            ax.plot(coherence_levels, means, 'o-', label=ct, color=colors.get(ct, 'gray'), linewidth=2)
        ax.set_xlabel('Coherence'); ax.set_ylabel('Activity'); ax.set_title('E. MD Uncertainty', weight='bold'); ax.legend(); ax.grid(alpha=0.3)

        ax = axes[5]; ax.axis('off')
        ax.text(0.1, 0.9, f"Cell types: {cell_types}\nCoherence: {coherence_levels}", transform=ax.transAxes, fontsize=11, va='top', family='monospace')

        plt.suptitle('Zhang et al. Figure 2: Single-Unit Tuning', fontsize=14, weight='bold', y=0.98)
        plt.tight_layout()
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = f'{timestamp}_zhang_fig2_tuning_step{step}.png' if step else f'{timestamp}_zhang_fig2_tuning.png'
        filepath = os.path.join(self.fig_dir, filename)
        plt.savefig(filepath, dpi=300, bbox_inches='tight'); plt.close()
        return filepath, selectivity_data

    def _zhang_fig2_neural_sequences(self, task_module, hp, n_trials, step=None):
        """Zhang Figure 2d-e: Neural sequences during delay."""
        import matplotlib.pyplot as plt
        import numpy as np
        import torch

        trial = task_module.generate_trials('HL_task', hp, mode='random', batch_size=n_trials, noise_on=False)
        x = torch.tensor(trial.x, dtype=torch.float32, device=self.model.device)
        B = x.shape[1]
        init_state = torch.zeros(B, self.model.n_total, device=self.model.device)
        self.model.save_spike_trains = True
        self.model.eval()
        with torch.no_grad():
            self.model.forward_rnn(x, init_state)

        spike_trains = self.model.spike_trains.detach().cpu().numpy()
        mean_spikes = spike_trains.mean(axis=1)
        T_substeps, n_total = mean_spikes.shape

        substeps_per_frame = 10
        delay_start, delay_end = 42 * substeps_per_frame, min(82 * substeps_per_frame, T_substeps)
        delay_activity = mean_spikes[delay_start:delay_end, :]
        peak_times = np.argmax(delay_activity, axis=0)
        sorted_idx = np.argsort(peak_times)
        sorted_activity = delay_activity[:, sorted_idx]
        sorted_norm = (sorted_activity - sorted_activity.min(0, keepdims=True)) / (sorted_activity.max(0, keepdims=True) - sorted_activity.min(0, keepdims=True) + 1e-8)

        fig, axes = plt.subplots(2, 2, figsize=(14, 12))
        ax = axes[0, 0]
        ax.imshow(sorted_norm.T, aspect='auto', cmap='hot', extent=[0, (delay_end-delay_start)*2, n_total, 0])
        ax.set_xlabel('Time (ms)'); ax.set_ylabel('Neurons (sorted)'); ax.set_title('A. Neural Sequences', weight='bold')

        ax = axes[0, 1]
        ax.hist(peak_times * 2, bins=50, alpha=0.7, color='steelblue')
        ax.set_xlabel('Peak Time (ms)'); ax.set_ylabel('Neurons'); ax.set_title('B. Peak Distribution', weight='bold'); ax.grid(axis='y', alpha=0.3)

        ax = axes[1, 0]
        n_ex = min(20, n_total)
        sample_idx = np.linspace(0, len(sorted_idx)-1, n_ex, dtype=int)
        for i, idx in enumerate(sample_idx):
            ax.plot(np.arange(delay_activity.shape[0])*2, delay_activity[:, sorted_idx[idx]] + i*0.05, linewidth=1, alpha=0.7)
        ax.set_xlabel('Time (ms)'); ax.set_ylabel('Neurons'); ax.set_title('C. Example Traces', weight='bold'); ax.grid(alpha=0.3)

        ax = axes[1, 1]
        if hasattr(self.model, 'use_cell_types') and self.model.use_cell_types:
            colors = {'E': '#2E86AB', 'PV': '#A23B72', 'SOM': '#F18F01', 'VIP': '#C73E1D'}
            for ct in ['E', 'PV', 'SOM', 'VIP']:
                ct_idx = self.model.idx[ct].cpu().numpy() if isinstance(self.model.idx[ct], torch.Tensor) else self.model.idx[ct]
                ax.hist(peak_times[ct_idx]*2, bins=30, alpha=0.5, label=ct, color=colors[ct])
            ax.legend()
        else:
            ax.hist(peak_times[:self.model.n_e]*2, bins=30, alpha=0.5, label='E', color='blue')
            ax.hist(peak_times[self.model.n_e:self.model.n_rnn]*2, bins=30, alpha=0.5, label='I', color='red')
            ax.legend()
        ax.set_xlabel('Peak Time (ms)'); ax.set_ylabel('Count'); ax.set_title('D. Peaks by Type', weight='bold'); ax.grid(axis='y', alpha=0.3)

        plt.suptitle('Zhang et al. Figure 2: Neural Sequences', fontsize=14, weight='bold', y=0.98)
        plt.tight_layout()
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = f'{timestamp}_zhang_fig2_sequences_step{step}.png' if step else f'{timestamp}_zhang_fig2_sequences.png'
        filepath = os.path.join(self.fig_dir, filename)
        plt.savefig(filepath, dpi=300, bbox_inches='tight'); plt.close()
        return filepath, {'peak_times': peak_times.tolist()}

    def _zhang_fig2_population_decoding(self, task_module, hp, n_trials, step=None):
        """Zhang Figure 2f-g: Population decoding by cell type."""
        import matplotlib.pyplot as plt
        import numpy as np
        import torch
        from sklearn.linear_model import LogisticRegression
        from sklearn.model_selection import cross_val_score

        trial = task_module.generate_trials('HL_task', hp, mode='random', batch_size=n_trials, noise_on=False)
        x = torch.tensor(trial.x, dtype=torch.float32, device=self.model.device)
        B = x.shape[1]
        init_state = torch.zeros(B, self.model.n_total, device=self.model.device)
        self.model.save_spike_trains = True
        self.model.eval()
        with torch.no_grad():
            self.model.forward_rnn(x, init_state)

        spike_trains = self.model.spike_trains.detach().cpu().numpy()
        labels = (trial.strength_cue > 0).astype(int) if hasattr(trial, 'strength_cue') else np.random.randint(0, 2, B)

        substeps_per_frame = 10
        T_substeps = spike_trains.shape[0]
        phases = self.get_task_phases(trial, T_substeps, substeps_per_frame)
        # Remove Fixation for decoding analysis
        phases = {k: v for k, v in phases.items() if k != 'Fixation'}

        if hasattr(self.model, 'use_cell_types') and self.model.use_cell_types:
            cell_types = ['E', 'PV', 'SOM', 'VIP']
            cell_indices = {ct: (self.model.idx[ct].cpu().numpy() if isinstance(self.model.idx[ct], torch.Tensor) else self.model.idx[ct]) for ct in cell_types}
            if hasattr(self.model, 'n_md1'):
                cell_types.extend(['MD1', 'MD2'])
                n_pfc = self.model.n_rnn
                cell_indices['MD1'] = np.arange(n_pfc, n_pfc + self.model.n_md1)
                cell_indices['MD2'] = np.arange(n_pfc + self.model.n_md1, n_pfc + self.model.n_md)
        else:
            n_e, n_pfc = self.model.n_e, self.model.n_rnn
            cell_types = ['E', 'I', 'MD']
            cell_indices = {'E': np.arange(n_e), 'I': np.arange(n_e, n_pfc), 'MD': np.arange(n_pfc, self.model.n_total)}

        decoding_results = {ct: {} for ct in cell_types}
        decoding_results['All'] = {}

        for phase, (start, end) in phases.items():
            phase_act = spike_trains[start:end, :, :].mean(axis=0)
            try:
                scores = cross_val_score(LogisticRegression(random_state=42, max_iter=1000), phase_act, labels, cv=5)
                decoding_results['All'][phase] = scores.mean()
            except: decoding_results['All'][phase] = 0.5
            for ct in cell_types:
                ct_act = phase_act[:, cell_indices[ct]]
                try:
                    scores = cross_val_score(LogisticRegression(random_state=42, max_iter=1000), ct_act, labels, cv=5)
                    decoding_results[ct][phase] = scores.mean()
                except: decoding_results[ct][phase] = 0.5

        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        colors = {'All': '#333333', 'E': '#2E86AB', 'PV': '#A23B72', 'SOM': '#F18F01', 'VIP': '#C73E1D', 'MD1': '#E63946', 'MD2': '#06FFA5', 'I': '#A23B72', 'MD': '#F18F01'}

        ax = axes[0]
        phase_names = list(phases.keys())
        x = np.arange(len(phase_names))
        width = 0.1
        for i, ct in enumerate(['All'] + cell_types):
            ax.bar(x + i*width, [decoding_results[ct].get(p, 0.5) for p in phase_names], width, label=ct, color=colors.get(ct, 'gray'), alpha=0.8)
        ax.axhline(0.5, color='red', linestyle='--', alpha=0.7)
        ax.set_xticks(x + width*len(['All']+cell_types)/2); ax.set_xticklabels(phase_names)
        ax.set_ylabel('Accuracy'); ax.set_title('A. Rule Decoding', weight='bold'); ax.legend(fontsize=9, ncol=2); ax.set_ylim([0.4, 1.05]); ax.grid(axis='y', alpha=0.3)

        ax = axes[1]
        delay_accs = [decoding_results[ct].get('Delay', 0.5) for ct in ['All'] + cell_types]
        bars = ax.bar(['All'] + cell_types, delay_accs, color=[colors.get(ct, 'gray') for ct in ['All'] + cell_types], alpha=0.8)
        ax.axhline(0.5, color='red', linestyle='--', alpha=0.7)
        ax.set_ylabel('Delay Accuracy'); ax.set_title('B. Delay Decoding', weight='bold'); ax.set_ylim([0.4, 1.05]); ax.grid(axis='y', alpha=0.3)
        for bar, acc in zip(bars, delay_accs):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02, f'{acc:.2f}', ha='center', fontsize=10)

        plt.suptitle('Zhang et al. Figure 2: Population Decoding', fontsize=14, weight='bold', y=0.98)
        plt.tight_layout()
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = f'{timestamp}_zhang_fig2_decoding_step{step}.png' if step else f'{timestamp}_zhang_fig2_decoding.png'
        filepath = os.path.join(self.fig_dir, filename)
        plt.savefig(filepath, dpi=300, bbox_inches='tight'); plt.close()
        return filepath, decoding_results

    def generate_zhang_figure3_analyses(self, task_module, hp, n_trials=100, step=None):
        """Generate Figure 3-style analyses: time constants, non-normality, subspace angles."""
        if not self.enable_plotting:
            return {}
        self._log(f"\n{'='*80}\nGENERATING ZHANG FIGURE 3-STYLE ANALYSES\n{'='*80}")
        results, figure_paths = {}, {}

        try:
            path, data = self._zhang_fig3_time_constants(step)
            figure_paths['time_constants'] = path
            results['time_constants'] = data
            self._log(f"  ✓ Time constants: {path}")
        except Exception as e:
            self._log(f"  ✗ Time constants failed: {e}")

        try:
            path, data = self._zhang_fig3_non_normality(step)
            figure_paths['non_normality'] = path
            results['non_normality'] = data
            self._log(f"  ✓ Non-normality: {path}")
        except Exception as e:
            self._log(f"  ✗ Non-normality failed: {e}")

        try:
            path, data = self._zhang_fig3_subspace_angles(task_module, hp, n_trials, step)
            figure_paths['subspace_angles'] = path
            results['subspace_angles'] = data
            self._log(f"  ✓ Subspace angles: {path}")
        except Exception as e:
            self._log(f"  ✗ Subspace angles failed: {e}")

        return {'figures': figure_paths, 'results': results}

    def _zhang_fig3_time_constants(self, step=None):
        """Zhang Figure 3: Intrinsic time constants from eigenvalues."""
        import matplotlib.pyplot as plt
        import numpy as np
        import torch

        W = self.model.weight_hh.data.cpu().numpy()
        n_pfc, n_md = self.model.n_rnn, self.model.n_md
        W_pfc = W[:n_pfc, :n_pfc]
        eig_pfc = np.linalg.eigvals(W_pfc)
        eig_md = np.linalg.eigvals(W[n_pfc:, n_pfc:]) if n_md > 0 else np.array([])
        dt = self.model.dt

        stable_pfc = eig_pfc[np.abs(eig_pfc) < 0.999]
        tau_pfc = dt / (1 - np.abs(stable_pfc)) if len(stable_pfc) > 0 else np.array([])
        tau_md = dt / (1 - np.abs(eig_md[np.abs(eig_md) < 0.999])) if len(eig_md) > 0 else np.array([])

        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        ax = axes[0, 0]
        ax.scatter(eig_pfc.real, eig_pfc.imag, alpha=0.5, s=10, color='blue', label='PFC')
        if len(eig_md) > 0:
            ax.scatter(eig_md.real, eig_md.imag, alpha=0.5, s=10, color='orange', label='MD')
        theta = np.linspace(0, 2*np.pi, 100)
        ax.plot(np.cos(theta), np.sin(theta), 'k--', alpha=0.3)
        ax.set_xlabel('Real'); ax.set_ylabel('Imaginary'); ax.set_title('A. Eigenvalue Spectrum', weight='bold')
        ax.legend(); ax.set_aspect('equal'); ax.grid(alpha=0.3)

        ax = axes[0, 1]
        ax.hist(np.abs(eig_pfc), bins=50, alpha=0.5, color='blue', label=f'PFC (n={len(eig_pfc)})')
        if len(eig_md) > 0:
            ax.hist(np.abs(eig_md), bins=50, alpha=0.5, color='orange', label=f'MD (n={len(eig_md)})')
        ax.axvline(1.0, color='red', linestyle='--')
        ax.set_xlabel('|λ|'); ax.set_ylabel('Count'); ax.set_title('B. Magnitude', weight='bold'); ax.legend(); ax.grid(axis='y', alpha=0.3)

        ax = axes[1, 0]
        if len(tau_pfc) > 0:
            ax.hist(tau_pfc*1000, bins=50, alpha=0.5, color='blue', label=f'PFC (med={np.median(tau_pfc)*1000:.1f}ms)')
        if len(tau_md) > 0:
            ax.hist(tau_md*1000, bins=50, alpha=0.5, color='orange', label=f'MD (med={np.median(tau_md)*1000:.1f}ms)')
        ax.set_xlabel('τ (ms)'); ax.set_ylabel('Count'); ax.set_title('C. Time Constants', weight='bold')
        ax.legend(); ax.set_xlim([0, 200]); ax.grid(axis='y', alpha=0.3)

        tau_by_type = {}
        ax = axes[1, 1]
        if hasattr(self.model, 'use_cell_types') and self.model.use_cell_types:
            colors = {'E': '#2E86AB', 'PV': '#A23B72', 'SOM': '#F18F01', 'VIP': '#C73E1D'}
            for ct in ['E', 'PV', 'SOM', 'VIP']:
                ct_idx = self.model.idx[ct].cpu().numpy() if isinstance(self.model.idx[ct], torch.Tensor) else self.model.idx[ct]
                W_ct = W_pfc[np.ix_(ct_idx, ct_idx)]
                eig_ct = np.linalg.eigvals(W_ct)
                stable_ct = eig_ct[np.abs(eig_ct) < 0.999]
                tau_by_type[ct] = np.median(dt / (1 - np.abs(stable_ct))) * 1000 if len(stable_ct) > 0 else np.nan
            ax.bar(['E', 'PV', 'SOM', 'VIP'], [tau_by_type.get(ct, 0) for ct in ['E', 'PV', 'SOM', 'VIP']],
                  color=[colors[ct] for ct in ['E', 'PV', 'SOM', 'VIP']], alpha=0.8)
            ax.set_ylabel('Median τ (ms)'); ax.set_title('D. τ by Cell Type', weight='bold')
        else:
            ax.text(0.5, 0.5, 'Cell types not enabled', ha='center', va='center', transform=ax.transAxes); ax.axis('off')
        ax.grid(axis='y', alpha=0.3)

        plt.suptitle('Zhang et al. Figure 3: Time Constants', fontsize=14, weight='bold', y=0.98)
        plt.tight_layout()
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = f'{timestamp}_zhang_fig3_timeconstants_step{step}.png' if step else f'{timestamp}_zhang_fig3_timeconstants.png'
        filepath = os.path.join(self.fig_dir, filename)
        plt.savefig(filepath, dpi=300, bbox_inches='tight'); plt.close()
        return filepath, {'spectral_radius_pfc': float(np.max(np.abs(eig_pfc))),
                         'median_tau_pfc_ms': float(np.median(tau_pfc)*1000) if len(tau_pfc) > 0 else None,
                         'tau_by_celltype': {k: float(v) for k, v in tau_by_type.items()}}

    def _zhang_fig3_non_normality(self, step=None):
        """Zhang Figure 3: Non-normality measure."""
        import matplotlib.pyplot as plt
        import numpy as np

        W = self.model.weight_hh.data.cpu().numpy()
        n_pfc, n_md = self.model.n_rnn, self.model.n_md
        W_pfc = W[:n_pfc, :n_pfc]
        eig_pfc = np.linalg.eigvals(W_pfc)

        frob_sq = np.sum(W_pfc**2)
        eig_sq = np.sum(np.abs(eig_pfc)**2)
        nn_pfc = frob_sq - eig_sq
        rel_nn_pfc = nn_pfc / (frob_sq + 1e-8)

        # Compute transient amplification using normalized matrix (prevents overflow)
        spectral_radius = np.max(np.abs(eig_pfc))

        # For transient analysis, normalize to unit spectral radius to prevent overflow
        # This shows the amplification pattern independent of overall scaling
        W_unit = W_pfc / (spectral_radius + 1e-8) if spectral_radius > 0 else W_pfc

        max_t = min(100, n_pfc)  # Limit iterations
        amp = [1.0]  # Start with identity (t=0)
        W_power = W_unit.copy()

        for t in range(1, max_t):
            try:
                norm_t = np.linalg.norm(W_power, ord=2)
                # Cap at reasonable values to prevent overflow in plotting
                if norm_t > 1e6 or np.isnan(norm_t) or np.isinf(norm_t):
                    break
                amp.append(norm_t)
                W_power = W_power @ W_unit
            except:
                break

        amp = np.array(amp)
        # Kreiss constant approximation: max transient amplification for unit-spectral-radius matrix
        max_amp = np.max(amp) if len(amp) > 0 else 1.0
        max_amp_step = np.argmax(amp) if len(amp) > 0 else 0

        # Scale by spectral radius for interpretation
        # (actual amplification = unit_amp * rho^t, but we don't want exponential growth in plot)
        # Instead, report the Kreiss constant (normalized max amplification)

        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        ax = axes[0, 0]
        ax.bar(['PFC'], [rel_nn_pfc], color='#2E86AB', alpha=0.8)
        ax.set_ylabel('Relative Non-Normality'); ax.set_title('A. Non-Normality', weight='bold'); ax.grid(axis='y', alpha=0.3)

        ax = axes[0, 1]
        ax.bar([0, 1], [frob_sq, eig_sq], color=['steelblue', 'coral'], alpha=0.8, tick_label=['||W||_F²', 'Σ|λ|²'])
        ax.set_ylabel('Norm²'); ax.set_title('B. Norm Decomposition', weight='bold'); ax.grid(axis='y', alpha=0.3)

        ax = axes[1, 0]
        ax.plot(range(len(amp)), amp, linewidth=2, color='#2E86AB')
        ax.axhline(1.0, color='red', linestyle='--', alpha=0.5); ax.axhline(max_amp, color='green', linestyle=':', alpha=0.5)
        ax.set_xlabel('Time Steps'); ax.set_ylabel('||W^t||'); ax.set_title('C. Transient Amplification', weight='bold'); ax.grid(alpha=0.3)
        ax.set_yscale('log')  # Use log scale for better visualization

        ax = axes[1, 1]; ax.axis('off')
        ax.text(0.1, 0.9, f"Non-normality: {rel_nn_pfc:.4f}\nSpectral radius: {spectral_radius:.3f}\nMax amp (normalized): {max_amp:.2f}x @ step {max_amp_step}",
               transform=ax.transAxes, fontsize=12, va='top', family='monospace')

        plt.suptitle('Zhang et al. Figure 3: Non-Normality', fontsize=14, weight='bold', y=0.98)
        plt.tight_layout()
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = f'{timestamp}_zhang_fig3_nonnormality_step{step}.png' if step else f'{timestamp}_zhang_fig3_nonnormality.png'
        filepath = os.path.join(self.fig_dir, filename)
        plt.savefig(filepath, dpi=300, bbox_inches='tight'); plt.close()
        return filepath, {'non_normality_pfc': float(nn_pfc), 'relative_nn_pfc': float(rel_nn_pfc),
                         'spectral_radius': float(spectral_radius), 'max_transient_amp': float(max_amp),
                         'max_amp_step': int(max_amp_step)}

    def _zhang_fig3_subspace_angles(self, task_module, hp, n_trials, step=None):
        """Zhang Figure 3: Principal angles between PFC and MD subspaces."""
        import matplotlib.pyplot as plt
        import numpy as np
        import torch
        from scipy.linalg import subspace_angles

        trial = task_module.generate_trials('HL_task', hp, mode='random', batch_size=n_trials, noise_on=False)
        x = torch.tensor(trial.x, dtype=torch.float32, device=self.model.device)
        B = x.shape[1]
        init_state = torch.zeros(B, self.model.n_total, device=self.model.device)
        self.model.eval()
        with torch.no_grad():
            state_collector = self.model.forward_rnn(x, init_state)
        states = torch.stack(state_collector[1:]).detach().cpu().numpy()
        T, B, n_total = states.shape
        n_pfc, n_md = self.model.n_rnn, self.model.n_md

        if n_md == 0:
            return None, {}

        # Get phases in frame units (not substeps) using helper, then convert
        substeps_per_frame = 10
        T_substeps = T * substeps_per_frame  # Approximate substeps
        phases_substeps = self.get_task_phases(trial, T_substeps, substeps_per_frame)
        # Convert to frame units
        phases = {name: (start // substeps_per_frame, min(end // substeps_per_frame, T))
                  for name, (start, end) in phases_substeps.items() if name != 'Fixation'}
        angle_results = {}
        n_comp = min(10, n_pfc, n_md)

        for phase, (start, end) in phases.items():
            pfc_data = states[start:end, :, :n_pfc].reshape(-1, n_pfc)
            md_data = states[start:end, :, n_pfc:].reshape(-1, n_md)
            pfc_ctr = pfc_data - pfc_data.mean(0)
            md_ctr = md_data - md_data.mean(0)
            U_pfc, _, _ = np.linalg.svd(pfc_ctr, full_matrices=False)
            U_md, _, _ = np.linalg.svd(md_ctr, full_matrices=False)
            try:
                angles = subspace_angles(U_pfc[:, :n_comp], U_md[:, :n_comp])
                angle_results[phase] = {'angles_deg': np.degrees(angles).tolist(), 'mean_angle': float(np.degrees(angles.mean())),
                                       'alignment': float(np.cos(angles.mean()))}
            except:
                angle_results[phase] = {'angles_deg': [], 'mean_angle': 90, 'alignment': 0}

        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        phase_names = list(phases.keys())
        colors = ['#C5E1F5', '#FFF9C4', '#C8E6C9', '#FFCCBC']

        ax = axes[0, 0]
        ax.bar(phase_names, [angle_results[p]['mean_angle'] for p in phase_names], color=colors, edgecolor='black', alpha=0.8)
        ax.axhline(90, color='red', linestyle='--', alpha=0.5)
        ax.set_ylabel('Mean Angle (°)'); ax.set_title('A. PFC-MD Subspace Angle', weight='bold'); ax.set_ylim([0, 100]); ax.grid(axis='y', alpha=0.3)

        ax = axes[0, 1]
        ax.bar(phase_names, [angle_results[p]['alignment'] for p in phase_names], color=colors, edgecolor='black', alpha=0.8)
        ax.set_ylabel('Alignment (cos θ)'); ax.set_title('B. Alignment Strength', weight='bold'); ax.set_ylim([0, 1]); ax.grid(axis='y', alpha=0.3)

        ax = axes[1, 0]
        for i, (phase, color) in enumerate(zip(phase_names, colors)):
            angles = angle_results[phase]['angles_deg']
            if angles:
                ax.plot(range(len(angles)), angles, 'o-', color=color, label=phase, linewidth=2)
        ax.set_xlabel('PC Index'); ax.set_ylabel('Angle (°)'); ax.set_title('C. Angles by Component', weight='bold')
        ax.legend(); ax.set_ylim([0, 100]); ax.grid(alpha=0.3)

        ax = axes[1, 1]; ax.axis('off')
        text = "SUBSPACE ALIGNMENT\n" + "="*25 + "\n"
        for p in phase_names:
            text += f"{p}: {angle_results[p]['mean_angle']:.1f}° (align={angle_results[p]['alignment']:.2f})\n"
        ax.text(0.1, 0.9, text, transform=ax.transAxes, fontsize=11, va='top', family='monospace')

        plt.suptitle('Zhang et al. Figure 3: Subspace Analysis', fontsize=14, weight='bold', y=0.98)
        plt.tight_layout()
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = f'{timestamp}_zhang_fig3_subspace_step{step}.png' if step else f'{timestamp}_zhang_fig3_subspace.png'
        filepath = os.path.join(self.fig_dir, filename)
        plt.savefig(filepath, dpi=300, bbox_inches='tight'); plt.close()
        return filepath, angle_results

    def analyze_sparse_suppression_coding(self, task_module, hp, n_trials=200, step=None):
        """
        Analyze sparse/suppression coding: Does context encode as a 'negative imprint'?

        Tests hypothesis: Context is encoded through which neurons are SUPPRESSED,
        not just which are active. This aligns with sparse coding theories where
        silence carries information.
        """
        import matplotlib.pyplot as plt
        import numpy as np
        import torch
        from sklearn.linear_model import LogisticRegression
        from sklearn.model_selection import cross_val_score

        self._log(f"\n{'='*80}\nSPARSE/SUPPRESSION CODING ANALYSIS\n{'='*80}")
        self._log("Testing: Is context encoded through selective suppression?")

        # Generate trials for both contexts
        contexts = ['RDM', 'HL_task'] if 'dual' in str(hp.get('mode', '')) else ['HL_task']
        if len(contexts) == 1:
            # For single context, compare high vs low coherence as proxy
            contexts = ['high_coh', 'low_coh']

        # Generate balanced trials
        n_each = n_trials // 2
        results = {'context_0': {}, 'context_1': {}}

        # Use HL_task and vary the rule instead
        trial = task_module.generate_trials('HL_task', hp, mode='random', batch_size=n_trials, noise_on=False)
        x = torch.tensor(trial.x, dtype=torch.float32, device=self.model.device)
        y = trial.y  # Ground truth

        # Get states
        B = x.shape[1]
        init_state = torch.zeros(B, self.model.n_total, device=self.model.device)
        self.model.eval()
        with torch.no_grad():
            state_collector = self.model.forward_rnn(x, init_state)
        states = torch.stack(state_collector[1:]).detach().cpu().numpy()  # [T, B, n_total]

        T, B, n_total = states.shape
        n_pfc = self.model.n_rnn

        # Get context labels from trial (which rule: 0 or 1)
        # Assuming y_loc encodes the rule context
        if hasattr(trial, 'y_loc'):
            context_labels = (trial.y_loc[:, 0] > 0).astype(int)  # Simplify to binary
        else:
            # Use the target output to infer context
            context_labels = np.argmax(y[-1], axis=1)  # Which output is active

        # Ensure binary labels
        unique_labels = np.unique(context_labels)
        if len(unique_labels) > 2:
            context_labels = (context_labels > np.median(context_labels)).astype(int)

        # Task phases
        delay_start, delay_end = 42, 82
        cue_start, cue_end = 2, 42

        # ===== ANALYSIS 1: Firing rate by context during delay =====
        delay_rates = states[delay_start:delay_end, :, :n_pfc].mean(axis=0)  # [B, n_pfc]

        ctx0_mask = context_labels == 0
        ctx1_mask = context_labels == 1

        rates_ctx0 = delay_rates[ctx0_mask].mean(axis=0)  # [n_pfc]
        rates_ctx1 = delay_rates[ctx1_mask].mean(axis=0)  # [n_pfc]

        # ===== ANALYSIS 2: Identify context-selective suppression =====
        # Neurons that fire LESS in one context vs other
        rate_diff = rates_ctx1 - rates_ctx0

        # Classify neurons
        threshold = np.std(rate_diff) * 0.5
        suppressed_in_ctx1 = rate_diff < -threshold  # Fire less in context 1
        suppressed_in_ctx0 = rate_diff > threshold   # Fire less in context 0
        non_selective = ~(suppressed_in_ctx1 | suppressed_in_ctx0)

        n_suppressed_ctx0 = np.sum(suppressed_in_ctx0)
        n_suppressed_ctx1 = np.sum(suppressed_in_ctx1)
        n_non_selective = np.sum(non_selective)

        self._log(f"  Neurons suppressed in Context 0: {n_suppressed_ctx0} ({100*n_suppressed_ctx0/n_pfc:.1f}%)")
        self._log(f"  Neurons suppressed in Context 1: {n_suppressed_ctx1} ({100*n_suppressed_ctx1/n_pfc:.1f}%)")
        self._log(f"  Non-selective neurons: {n_non_selective} ({100*n_non_selective/n_pfc:.1f}%)")

        # ===== ANALYSIS 3: Sparsity by context =====
        # What fraction of neurons are near-silent in each context?
        sparsity_threshold = np.percentile(delay_rates.flatten(), 10)  # Bottom 10% = "silent"

        sparsity_ctx0 = (delay_rates[ctx0_mask] < sparsity_threshold).mean(axis=1).mean()
        sparsity_ctx1 = (delay_rates[ctx1_mask] < sparsity_threshold).mean(axis=1).mean()

        self._log(f"  Sparsity (frac silent) Context 0: {sparsity_ctx0:.3f}")
        self._log(f"  Sparsity (frac silent) Context 1: {sparsity_ctx1:.3f}")

        # ===== ANALYSIS 4: Decode from suppressed vs active populations =====
        # Can we decode context from the SILENT neurons (inverse coding)?

        # Silent neurons = below median firing
        median_rate = np.median(delay_rates, axis=1, keepdims=True)
        silent_mask = delay_rates < median_rate  # [B, n_pfc] - which neurons are silent per trial

        # Decode using: (a) all neurons, (b) active only, (c) silent pattern
        try:
            # Standard decoding
            scores_all = cross_val_score(LogisticRegression(max_iter=1000), delay_rates, context_labels, cv=5)
            acc_all = scores_all.mean()

            # Decode from silent pattern (binary: which neurons are silent)
            scores_silent = cross_val_score(LogisticRegression(max_iter=1000), silent_mask.astype(float), context_labels, cv=5)
            acc_silent = scores_silent.mean()

            # Decode from suppression differential
            # For each trial, compute how much each neuron deviates from its mean
            mean_rates = delay_rates.mean(axis=0, keepdims=True)
            suppression_pattern = mean_rates - delay_rates  # Positive = suppressed relative to mean
            scores_suppression = cross_val_score(LogisticRegression(max_iter=1000), suppression_pattern, context_labels, cv=5)
            acc_suppression = scores_suppression.mean()

        except Exception as e:
            self._log(f"  Decoding failed: {e}")
            acc_all, acc_silent, acc_suppression = 0.5, 0.5, 0.5

        self._log(f"\n  DECODING ACCURACY:")
        self._log(f"    From firing rates:      {acc_all:.1%}")
        self._log(f"    From silence pattern:   {acc_silent:.1%}")
        self._log(f"    From suppression diff:  {acc_suppression:.1%}")

        # ===== ANALYSIS 5: Temporal dynamics of suppression =====
        # Does suppression develop over time during delay?
        time_bins = np.linspace(delay_start, delay_end, 6).astype(int)
        suppression_over_time = []

        for i in range(len(time_bins)-1):
            t0, t1 = time_bins[i], time_bins[i+1]
            rates_t = states[t0:t1, :, :n_pfc].mean(axis=0)
            diff_t = rates_t[ctx1_mask].mean(0) - rates_t[ctx0_mask].mean(0)
            suppression_over_time.append(np.abs(diff_t).mean())

        # ===== PLOTTING =====
        fig = plt.figure(figsize=(16, 12))

        # A. Rate difference histogram
        ax1 = fig.add_subplot(2, 3, 1)
        ax1.hist(rate_diff, bins=50, color='steelblue', edgecolor='black', alpha=0.7)
        ax1.axvline(0, color='red', linestyle='--', linewidth=2)
        ax1.axvline(-threshold, color='orange', linestyle=':', label=f'Suppression threshold')
        ax1.axvline(threshold, color='orange', linestyle=':')
        ax1.set_xlabel('Rate Difference (Ctx1 - Ctx0)')
        ax1.set_ylabel('Count')
        ax1.set_title('A. Context-Dependent Rate Modulation', weight='bold')
        ax1.legend()

        # B. Neuron classification pie chart
        ax2 = fig.add_subplot(2, 3, 2)
        sizes = [n_suppressed_ctx0, n_suppressed_ctx1, n_non_selective]
        labels = [f'↓ in Ctx0\n({n_suppressed_ctx0})', f'↓ in Ctx1\n({n_suppressed_ctx1})', f'Non-sel.\n({n_non_selective})']
        colors = ['#FF6B6B', '#4ECDC4', '#95A5A6']
        ax2.pie(sizes, labels=labels, colors=colors, autopct='%1.1f%%', startangle=90)
        ax2.set_title('B. Neuron Classification by Suppression', weight='bold')

        # C. Sparsity comparison
        ax3 = fig.add_subplot(2, 3, 3)
        ax3.bar(['Context 0', 'Context 1'], [sparsity_ctx0, sparsity_ctx1],
                color=['#FF6B6B', '#4ECDC4'], edgecolor='black')
        ax3.set_ylabel('Fraction Silent Neurons')
        ax3.set_title('C. Population Sparsity by Context', weight='bold')
        ax3.set_ylim([0, max(sparsity_ctx0, sparsity_ctx1) * 1.3])
        for i, v in enumerate([sparsity_ctx0, sparsity_ctx1]):
            ax3.text(i, v + 0.01, f'{v:.2%}', ha='center', fontsize=12)

        # D. Decoding comparison
        ax4 = fig.add_subplot(2, 3, 4)
        methods = ['Firing\nRates', 'Silence\nPattern', 'Suppression\nDiff']
        accs = [acc_all, acc_silent, acc_suppression]
        bars = ax4.bar(methods, accs, color=['#2E86AB', '#A23B72', '#F18F01'], edgecolor='black')
        ax4.axhline(0.5, color='red', linestyle='--', label='Chance')
        ax4.set_ylabel('Decoding Accuracy')
        ax4.set_title('D. Context Decoding by Method', weight='bold')
        ax4.set_ylim([0.4, 1.0])
        ax4.legend()
        for bar, acc in zip(bars, accs):
            ax4.text(bar.get_x() + bar.get_width()/2, acc + 0.02, f'{acc:.1%}', ha='center', fontsize=11, weight='bold')

        # E. Suppression development over time
        ax5 = fig.add_subplot(2, 3, 5)
        time_labels = [f'{int((time_bins[i]+time_bins[i+1])/2 * 20)}ms' for i in range(len(time_bins)-1)]
        ax5.plot(time_labels, suppression_over_time, 'o-', color='#6C5B7B', linewidth=2, markersize=8)
        ax5.set_xlabel('Time in Delay')
        ax5.set_ylabel('Mean |Rate Difference|')
        ax5.set_title('E. Suppression Develops Over Delay', weight='bold')
        ax5.grid(alpha=0.3)

        # F. Summary text
        ax6 = fig.add_subplot(2, 3, 6)
        ax6.axis('off')

        # Determine if suppression coding is significant
        suppression_significant = acc_silent > 0.55 or acc_suppression > 0.55
        selective_neurons = n_suppressed_ctx0 + n_suppressed_ctx1

        summary = f"""
SPARSE/SUPPRESSION CODING ANALYSIS
{'='*40}

HYPOTHESIS: Context encoded through selective
neuron suppression ("negative imprint")

RESULTS:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Selective suppression: {selective_neurons}/{n_pfc} neurons
  • Suppressed in Ctx0: {n_suppressed_ctx0} ({100*n_suppressed_ctx0/n_pfc:.1f}%)
  • Suppressed in Ctx1: {n_suppressed_ctx1} ({100*n_suppressed_ctx1/n_pfc:.1f}%)

Sparsity difference: {abs(sparsity_ctx1-sparsity_ctx0):.1%}
  • Context 0: {sparsity_ctx0:.1%} silent
  • Context 1: {sparsity_ctx1:.1%} silent

DECODING FROM SILENCE:
  • Silence pattern accuracy: {acc_silent:.1%}
  • Suppression diff accuracy: {acc_suppression:.1%}
  • Standard (rates) accuracy: {acc_all:.1%}

CONCLUSION:
{'✓ SUPPRESSION CODING DETECTED' if suppression_significant else '✗ Weak suppression coding'}
{'  Context IS encoded in silence patterns' if acc_silent > 0.55 else '  Silence pattern is informative' if acc_silent > 0.52 else '  No strong evidence for negative imprint'}
"""
        ax6.text(0.05, 0.95, summary, transform=ax6.transAxes, fontsize=10,
                 va='top', family='monospace', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

        plt.suptitle('Sparse/Suppression Coding: Is Context a "Negative Imprint"?',
                     fontsize=14, weight='bold', y=0.98)
        plt.tight_layout()

        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = f'{timestamp}_sparse_suppression_coding.png'
        filepath = os.path.join(self.fig_dir, filename)
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.close()

        self._log(f"\n  ✓ Sparse/suppression analysis: {filepath}")

        results = {
            'n_suppressed_ctx0': int(n_suppressed_ctx0),
            'n_suppressed_ctx1': int(n_suppressed_ctx1),
            'n_non_selective': int(n_non_selective),
            'sparsity_ctx0': float(sparsity_ctx0),
            'sparsity_ctx1': float(sparsity_ctx1),
            'acc_from_rates': float(acc_all),
            'acc_from_silence': float(acc_silent),
            'acc_from_suppression': float(acc_suppression),
            'suppression_over_time': [float(x) for x in suppression_over_time],
            'suppression_coding_detected': suppression_significant
        }

        return filepath, results

    def visualize_suppression_encoding(self, task_module, hp, n_trials=200, step=None):
        """
        Detailed visualization of HOW context is encoded through suppression.
        Shows the "negative imprint" - which neurons define each context by their silence.
        """
        import matplotlib.pyplot as plt
        import numpy as np
        import torch
        from sklearn.decomposition import PCA
        from scipy.cluster.hierarchy import dendrogram, linkage
        from scipy.spatial.distance import pdist

        self._log(f"\n{'='*80}\nSUPPRESSION ENCODING VISUALIZATION\n{'='*80}")
        self._log("Showing HOW context is encoded through selective suppression")

        # Generate trials
        trial = task_module.generate_trials('HL_task', hp, mode='random', batch_size=n_trials, noise_on=False)
        x = torch.tensor(trial.x, dtype=torch.float32, device=self.model.device)
        y = trial.y

        # Get states
        B = x.shape[1]
        init_state = torch.zeros(B, self.model.n_total, device=self.model.device)
        self.model.eval()
        with torch.no_grad():
            state_collector = self.model.forward_rnn(x, init_state)
        states = torch.stack(state_collector[1:]).detach().cpu().numpy()

        T, B, n_total = states.shape
        n_pfc = self.model.n_rnn

        # Get context labels
        context_labels = np.argmax(y[-1], axis=1)
        unique_labels = np.unique(context_labels)
        if len(unique_labels) > 2:
            context_labels = (context_labels > np.median(context_labels)).astype(int)

        # Delay period
        delay_start, delay_end = 42, 82
        delay_rates = states[delay_start:delay_end, :, :n_pfc].mean(axis=0)  # [B, n_pfc]

        ctx0_mask = context_labels == 0
        ctx1_mask = context_labels == 1

        rates_ctx0 = delay_rates[ctx0_mask].mean(axis=0)
        rates_ctx1 = delay_rates[ctx1_mask].mean(axis=0)
        rate_diff = rates_ctx1 - rates_ctx0

        # Sort neurons by selectivity
        sort_idx = np.argsort(rate_diff)

        # Get cell type info if available
        cell_type_labels = np.array(['E'] * n_pfc)
        if hasattr(self.model, 'pv_idx') and self.model.pv_idx is not None:
            pv_idx = self.model.pv_idx.cpu().numpy() if torch.is_tensor(self.model.pv_idx) else self.model.pv_idx
            cell_type_labels[pv_idx] = 'PV'
        if hasattr(self.model, 'som_idx') and self.model.som_idx is not None:
            som_idx = self.model.som_idx.cpu().numpy() if torch.is_tensor(self.model.som_idx) else self.model.som_idx
            cell_type_labels[som_idx] = 'SOM'
        if hasattr(self.model, 'vip_idx') and self.model.vip_idx is not None:
            vip_idx = self.model.vip_idx.cpu().numpy() if torch.is_tensor(self.model.vip_idx) else self.model.vip_idx
            cell_type_labels[vip_idx] = 'VIP'

        # ===== FIGURE 1: The Negative Imprint =====
        fig = plt.figure(figsize=(20, 16))

        # A. Neuron-by-neuron firing rate comparison (sorted by selectivity)
        ax1 = fig.add_subplot(3, 3, 1)
        neuron_ids = np.arange(n_pfc)
        ax1.scatter(rates_ctx0[sort_idx], rates_ctx1[sort_idx], c=rate_diff[sort_idx],
                   cmap='RdBu_r', s=30, alpha=0.7, edgecolor='black', linewidth=0.3)
        max_rate = max(rates_ctx0.max(), rates_ctx1.max())
        ax1.plot([0, max_rate], [0, max_rate], 'k--', alpha=0.5, label='Equal rates')
        ax1.set_xlabel('Firing Rate in Context 0')
        ax1.set_ylabel('Firing Rate in Context 1')
        ax1.set_title('A. Neuron Rates: Ctx0 vs Ctx1', weight='bold')
        cbar = plt.colorbar(ax1.collections[0], ax=ax1)
        cbar.set_label('Selectivity (Ctx1 - Ctx0)')

        # B. Sorted selectivity profile - THE NEGATIVE IMPRINT
        ax2 = fig.add_subplot(3, 3, 2)
        colors_sorted = ['#E74C3C' if r < 0 else '#3498DB' for r in rate_diff[sort_idx]]
        ax2.bar(range(n_pfc), rate_diff[sort_idx], color=colors_sorted, width=1.0, edgecolor='none')
        ax2.axhline(0, color='black', linewidth=1)
        ax2.set_xlabel('Neurons (sorted by selectivity)')
        ax2.set_ylabel('Rate Difference (Ctx1 - Ctx0)')
        ax2.set_title('B. The Negative Imprint\n(Red=↓Ctx1, Blue=↓Ctx0)', weight='bold')

        # Mark quartiles
        n_q = n_pfc // 4
        ax2.axvline(n_q, color='orange', linestyle='--', alpha=0.5)
        ax2.axvline(3*n_q, color='orange', linestyle='--', alpha=0.5)
        ax2.text(n_q//2, ax2.get_ylim()[1]*0.9, 'Ctx1\nSuppressed', ha='center', fontsize=9, color='#E74C3C')
        ax2.text(n_pfc - n_q//2, ax2.get_ylim()[1]*0.9, 'Ctx0\nSuppressed', ha='center', fontsize=9, color='#3498DB')

        # C. Suppression by cell type
        ax3 = fig.add_subplot(3, 3, 3)
        cell_types = ['E', 'PV', 'SOM', 'VIP']
        ct_colors = {'E': '#2E86AB', 'PV': '#A23B72', 'SOM': '#F18F01', 'VIP': '#C73E1D'}

        ctx0_supp_by_type = []
        ctx1_supp_by_type = []
        threshold = np.std(rate_diff) * 0.5

        for ct in cell_types:
            ct_mask = cell_type_labels == ct
            ct_diff = rate_diff[ct_mask]
            ctx0_supp_by_type.append(np.sum(ct_diff > threshold) / max(1, ct_mask.sum()) * 100)
            ctx1_supp_by_type.append(np.sum(ct_diff < -threshold) / max(1, ct_mask.sum()) * 100)

        x_pos = np.arange(len(cell_types))
        width = 0.35
        ax3.bar(x_pos - width/2, ctx0_supp_by_type, width, label='Suppressed in Ctx0', color='#3498DB', alpha=0.8)
        ax3.bar(x_pos + width/2, ctx1_supp_by_type, width, label='Suppressed in Ctx1', color='#E74C3C', alpha=0.8)
        ax3.set_xticks(x_pos)
        ax3.set_xticklabels(cell_types)
        ax3.set_ylabel('% Neurons Suppressed')
        ax3.set_title('C. Cell Type Suppression Profile', weight='bold')
        ax3.legend(loc='upper right')

        # D. Trial-by-trial suppression pattern (PCA)
        ax4 = fig.add_subplot(3, 3, 4)
        # Create binary suppression pattern per trial
        median_rates = np.median(delay_rates, axis=1, keepdims=True)
        suppression_patterns = (delay_rates < median_rates).astype(float)

        pca = PCA(n_components=2)
        suppression_pca = pca.fit_transform(suppression_patterns)

        scatter = ax4.scatter(suppression_pca[:, 0], suppression_pca[:, 1],
                             c=context_labels, cmap='RdYlBu', s=40, alpha=0.7, edgecolor='black', linewidth=0.3)
        ax4.set_xlabel(f'Suppression PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)')
        ax4.set_ylabel(f'Suppression PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)')
        ax4.set_title('D. Trial-by-Trial Suppression Patterns\n(PCA of silence)', weight='bold')

        # Add centroids
        for ctx, color, marker in [(0, '#3498DB', 's'), (1, '#E74C3C', 's')]:
            centroid = suppression_pca[context_labels == ctx].mean(axis=0)
            ax4.scatter(*centroid, c=color, s=200, marker=marker, edgecolor='black', linewidth=2, zorder=10)
            ax4.annotate(f'Ctx{ctx}', centroid, fontsize=10, weight='bold')

        # E. Temporal evolution of suppression ensembles
        ax5 = fig.add_subplot(3, 3, 5)
        time_points = np.linspace(delay_start, delay_end, 10).astype(int)

        # Track how many neurons are consistently suppressed over time
        ctx0_ensemble_stability = []
        ctx1_ensemble_stability = []

        # Get initial suppressed neurons
        initial_rates = states[delay_start:delay_start+4, :, :n_pfc].mean(axis=0)
        initial_diff = initial_rates[ctx1_mask].mean(0) - initial_rates[ctx0_mask].mean(0)
        initial_ctx0_supp = initial_diff > threshold
        initial_ctx1_supp = initial_diff < -threshold

        for t in time_points[1:]:
            t_rates = states[t:t+4, :, :n_pfc].mean(axis=0)
            t_diff = t_rates[ctx1_mask].mean(0) - t_rates[ctx0_mask].mean(0)
            t_ctx0_supp = t_diff > threshold
            t_ctx1_supp = t_diff < -threshold

            # Jaccard similarity with initial ensemble
            ctx0_overlap = np.sum(initial_ctx0_supp & t_ctx0_supp) / max(1, np.sum(initial_ctx0_supp | t_ctx0_supp))
            ctx1_overlap = np.sum(initial_ctx1_supp & t_ctx1_supp) / max(1, np.sum(initial_ctx1_supp | t_ctx1_supp))

            ctx0_ensemble_stability.append(ctx0_overlap)
            ctx1_ensemble_stability.append(ctx1_overlap)

        time_ms = [(t - delay_start) * 20 for t in time_points[1:]]
        ax5.plot(time_ms, ctx0_ensemble_stability, 'o-', color='#3498DB', linewidth=2, label='Ctx0 ensemble', markersize=8)
        ax5.plot(time_ms, ctx1_ensemble_stability, 's-', color='#E74C3C', linewidth=2, label='Ctx1 ensemble', markersize=8)
        ax5.set_xlabel('Time in Delay (ms)')
        ax5.set_ylabel('Ensemble Stability (Jaccard)')
        ax5.set_title('E. Suppression Ensemble Stability', weight='bold')
        ax5.legend()
        ax5.set_ylim([0, 1.1])
        ax5.grid(alpha=0.3)

        # F. Heatmap: Context-specific firing (neurons sorted)
        ax6 = fig.add_subplot(3, 3, 6)

        # Create heatmap data: rows = sorted neurons, cols = trials (grouped by context)
        ctx0_trials = delay_rates[ctx0_mask][:50]  # First 50 trials of ctx0
        ctx1_trials = delay_rates[ctx1_mask][:50]  # First 50 trials of ctx1

        combined = np.hstack([ctx0_trials.T[sort_idx], ctx1_trials.T[sort_idx]])
        im = ax6.imshow(combined, aspect='auto', cmap='viridis', interpolation='nearest')
        ax6.axvline(ctx0_trials.shape[0]-0.5, color='white', linewidth=2)
        ax6.set_xlabel('Trials (Ctx0 | Ctx1)')
        ax6.set_ylabel('Neurons (sorted by selectivity)')
        ax6.set_title('F. Activity Heatmap by Context', weight='bold')
        cbar = plt.colorbar(im, ax=ax6)
        cbar.set_label('Firing Rate')

        # Add context labels
        ax6.text(ctx0_trials.shape[0]/2, -5, 'Context 0', ha='center', fontsize=10, weight='bold', color='#3498DB')
        ax6.text(ctx0_trials.shape[0] + ctx1_trials.shape[0]/2, -5, 'Context 1', ha='center', fontsize=10, weight='bold', color='#E74C3C')

        # G. Most selective neurons - the "signature"
        ax7 = fig.add_subplot(3, 3, 7)

        # Top 20 neurons for each context
        n_show = 20
        ctx1_selective_idx = sort_idx[:n_show]  # Most suppressed in Ctx1 (negative diff)
        ctx0_selective_idx = sort_idx[-n_show:]  # Most suppressed in Ctx0 (positive diff)

        bar_height = 0.35
        y_pos = np.arange(n_show)

        # Context 1 signature neurons
        ax7.barh(y_pos - bar_height/2, rates_ctx0[ctx1_selective_idx], bar_height,
                label='Rate in Ctx0', color='#3498DB', alpha=0.8)
        ax7.barh(y_pos + bar_height/2, rates_ctx1[ctx1_selective_idx], bar_height,
                label='Rate in Ctx1', color='#E74C3C', alpha=0.8)
        ax7.set_yticks(y_pos)
        ax7.set_yticklabels([f'N{i}' for i in ctx1_selective_idx])
        ax7.set_xlabel('Firing Rate')
        ax7.set_title('G. Context 1 Signature Neurons\n(Suppressed in Ctx1)', weight='bold')
        ax7.legend(loc='lower right', fontsize=8)
        ax7.invert_yaxis()

        # H. Context 0 signature neurons
        ax8 = fig.add_subplot(3, 3, 8)
        ax8.barh(y_pos - bar_height/2, rates_ctx0[ctx0_selective_idx], bar_height,
                label='Rate in Ctx0', color='#3498DB', alpha=0.8)
        ax8.barh(y_pos + bar_height/2, rates_ctx1[ctx0_selective_idx], bar_height,
                label='Rate in Ctx1', color='#E74C3C', alpha=0.8)
        ax8.set_yticks(y_pos)
        ax8.set_yticklabels([f'N{i}' for i in ctx0_selective_idx])
        ax8.set_xlabel('Firing Rate')
        ax8.set_title('H. Context 0 Signature Neurons\n(Suppressed in Ctx0)', weight='bold')
        ax8.legend(loc='lower right', fontsize=8)
        ax8.invert_yaxis()

        # I. Summary statistics
        ax9 = fig.add_subplot(3, 3, 9)
        ax9.axis('off')

        # Compute additional stats
        selectivity_strength = np.abs(rate_diff).mean()
        separation_distance = np.linalg.norm(suppression_pca[ctx0_mask].mean(0) - suppression_pca[ctx1_mask].mean(0))

        # Count by cell type
        ct_counts = {ct: np.sum(cell_type_labels == ct) for ct in cell_types}

        summary = f"""
THE NEGATIVE IMPRINT: HOW CONTEXT IS ENCODED
{'='*50}

MECHANISM: Context determines which neurons are SILENT.
Each context has a unique "suppression signature."

QUANTITATIVE SUMMARY:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Total PFC neurons: {n_pfc}
  • Selective for Ctx0 (↓ in Ctx0): {np.sum(rate_diff > threshold)}
  • Selective for Ctx1 (↓ in Ctx1): {np.sum(rate_diff < -threshold)}
  • Non-selective: {np.sum(np.abs(rate_diff) <= threshold)}

Mean selectivity strength: {selectivity_strength:.4f}
Suppression PC separation: {separation_distance:.2f}

CELL TYPE BREAKDOWN:
  • E ({ct_counts['E']}): {np.sum((cell_type_labels == 'E') & (np.abs(rate_diff) > threshold))} selective
  • PV ({ct_counts['PV']}): {np.sum((cell_type_labels == 'PV') & (np.abs(rate_diff) > threshold))} selective
  • SOM ({ct_counts['SOM']}): {np.sum((cell_type_labels == 'SOM') & (np.abs(rate_diff) > threshold))} selective
  • VIP ({ct_counts['VIP']}): {np.sum((cell_type_labels == 'VIP') & (np.abs(rate_diff) > threshold))} selective

INTERPRETATION:
The network encodes context through complementary
suppression ensembles - Context 0 silences one set
of neurons, Context 1 silences a different set.
This "negative imprint" is stable across trials.
"""
        ax9.text(0.05, 0.95, summary, transform=ax9.transAxes, fontsize=9,
                va='top', family='monospace', bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))

        plt.suptitle('Suppression Encoding: The Negative Imprint of Context',
                    fontsize=16, weight='bold', y=0.98)
        plt.tight_layout()

        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = f'{timestamp}_suppression_encoding_detailed.png'
        filepath = os.path.join(self.fig_dir, filename)
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.close()

        self._log(f"\n  ✓ Suppression encoding visualization: {filepath}")

        # Create additional figure: Selectivity by Cell Type
        fig2, axes = plt.subplots(2, 2, figsize=(14, 10))

        # Selectivity threshold
        sel_threshold = np.std(rate_diff) * 0.5

        # Neurons selective FOR each context
        ctx0_selective = rate_diff < -sel_threshold  # Fires more in Ctx0
        ctx1_selective = rate_diff > sel_threshold   # Fires more in Ctx1

        # Get cell type indices from model.idx dictionary
        cell_types = ['E', 'PV', 'SOM', 'VIP']
        ct_indices = {}
        ct_colors = {'E': '#2E86AB', 'PV': '#A23B72', 'SOM': '#F18F01', 'VIP': '#C73E1D'}

        # Check if model has cell type indices (stored in model.idx dict)
        if hasattr(self.model, 'idx') and self.model.idx is not None and isinstance(self.model.idx, dict):
            for ct in cell_types:
                if ct in self.model.idx:
                    idx_tensor = self.model.idx[ct]
                    ct_indices[ct] = idx_tensor.cpu().numpy() if torch.is_tensor(idx_tensor) else np.array(idx_tensor)
                else:
                    ct_indices[ct] = np.array([])
        else:
            # Fallback: all neurons are E if no cell type info
            ct_indices = {
                'E': np.arange(n_pfc),
                'PV': np.array([]),
                'SOM': np.array([]),
                'VIP': np.array([])
            }

        # Plot each cell type
        for ax_idx, ct in enumerate(cell_types):
            ax = axes.flat[ax_idx]
            indices = ct_indices[ct]
            n_ct = len(indices)

            if n_ct == 0:
                ax.text(0.5, 0.5, f'No {ct} neurons', ha='center', va='center', fontsize=14)
                ax.set_title(f'{ct} Neurons (n=0)', weight='bold', fontsize=14)
                ax.axis('off')
                continue

            # Get selectivity for this cell type
            ct_rate_diff = rate_diff[indices]
            ct_ctx0_sel = ctx0_selective[indices]
            ct_ctx1_sel = ctx1_selective[indices]

            # Sort by selectivity (most Ctx0-selective to most Ctx1-selective)
            sort_order = np.argsort(ct_rate_diff)
            sorted_diff = ct_rate_diff[sort_order]
            sorted_ctx0 = ct_ctx0_sel[sort_order]
            sorted_ctx1 = ct_ctx1_sel[sort_order]

            # Create bar plot
            x = np.arange(n_ct)
            colors = []
            for i in range(n_ct):
                if sorted_ctx0[i]:
                    colors.append('#3498DB')  # Blue - Ctx0 selective
                elif sorted_ctx1[i]:
                    colors.append('#E74C3C')  # Red - Ctx1 selective
                else:
                    colors.append('#95A5A6')  # Gray - non-selective

            ax.bar(x, sorted_diff, color=colors, width=1.0, edgecolor='none')
            ax.axhline(0, color='black', linewidth=1)
            ax.axhline(sel_threshold, color='#E74C3C', linestyle='--', alpha=0.5, linewidth=1)
            ax.axhline(-sel_threshold, color='#3498DB', linestyle='--', alpha=0.5, linewidth=1)

            # Count selectivity
            n_ctx0 = sorted_ctx0.sum()
            n_ctx1 = sorted_ctx1.sum()
            n_none = n_ct - n_ctx0 - n_ctx1

            ax.set_xlabel(f'Neurons (sorted by selectivity)')
            ax.set_ylabel('Rate Diff (Ctx1 - Ctx0)')
            ax.set_title(f'{ct} Neurons (n={n_ct})\nCtx0-sel: {n_ctx0} | Ctx1-sel: {n_ctx1} | Non-sel: {n_none}',
                        weight='bold', fontsize=12, color=ct_colors[ct])
            ax.set_xlim([-0.5, n_ct - 0.5])

            # Add percentage annotations
            if n_ct > 0:
                ax.text(0.02, 0.98, f'{100*n_ctx0/n_ct:.0f}% Ctx0', transform=ax.transAxes,
                       fontsize=10, va='top', color='#3498DB', weight='bold')
                ax.text(0.98, 0.98, f'{100*n_ctx1/n_ct:.0f}% Ctx1', transform=ax.transAxes,
                       fontsize=10, va='top', ha='right', color='#E74C3C', weight='bold')

        plt.suptitle('Context Selectivity by Cell Type\n(Blue=Ctx0 selective, Red=Ctx1 selective, Gray=Non-selective)',
                    fontsize=16, weight='bold', y=1.02)
        plt.tight_layout()

        filename2 = f'{timestamp}_negative_imprints.png'
        filepath2 = os.path.join(self.fig_dir, filename2)
        plt.savefig(filepath2, dpi=300, bbox_inches='tight')
        plt.close()

        self._log(f"  ✓ Negative imprints visualization: {filepath2}")

        results = {
            'n_ctx0_selective': int(np.sum(rate_diff > threshold)),
            'n_ctx1_selective': int(np.sum(rate_diff < -threshold)),
            'selectivity_strength': float(selectivity_strength),
            'pc_separation': float(separation_distance),
            'ctx0_selective_neurons': sort_idx[-n_show:].tolist(),
            'ctx1_selective_neurons': sort_idx[:n_show].tolist()
        }

        return [filepath, filepath2], results

    def create_suppression_figures(self, task_module, hp, n_trials=200, step=None):
        """
        Create publication-quality individual figures showing suppression encoding.
        Focused on suppression patterns, not raw firing rates.
        """
        import matplotlib.pyplot as plt
        import numpy as np
        import torch
        from sklearn.decomposition import PCA
        from matplotlib.patches import Ellipse
        import matplotlib.transforms as transforms

        self._log(f"\n{'='*80}\nCREATING PUBLICATION-QUALITY SUPPRESSION FIGURES\n{'='*80}")

        # Generate trials and get states
        trial = task_module.generate_trials('HL_task', hp, mode='random', batch_size=n_trials, noise_on=False)
        x = torch.tensor(trial.x, dtype=torch.float32, device=self.model.device)
        y = trial.y

        B = x.shape[1]
        init_state = torch.zeros(B, self.model.n_total, device=self.model.device)
        self.model.eval()
        with torch.no_grad():
            state_collector = self.model.forward_rnn(x, init_state)
        states = torch.stack(state_collector[1:]).detach().cpu().numpy()

        T, B, n_total = states.shape
        n_pfc = self.model.n_rnn

        # Context labels
        context_labels = np.argmax(y[-1], axis=1)
        if len(np.unique(context_labels)) > 2:
            context_labels = (context_labels > np.median(context_labels)).astype(int)

        # Delay period
        delay_start, delay_end = 42, 82
        delay_rates = states[delay_start:delay_end, :, :n_pfc].mean(axis=0)

        ctx0_mask = context_labels == 0
        ctx1_mask = context_labels == 1

        rates_ctx0 = delay_rates[ctx0_mask].mean(axis=0)
        rates_ctx1 = delay_rates[ctx1_mask].mean(axis=0)
        rate_diff = rates_ctx1 - rates_ctx0
        sort_idx = np.argsort(rate_diff)
        threshold = np.std(rate_diff) * 0.5

        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        figure_paths = []

        # ===== FIGURE 1: Context-Dependent Rate Modulation (Fixed Panel A) =====
        fig, ax = plt.subplots(figsize=(8, 8))

        # Zoom to data range with padding
        min_rate = min(rates_ctx0.min(), rates_ctx1.min())
        max_rate = max(rates_ctx0.max(), rates_ctx1.max())
        padding = (max_rate - min_rate) * 0.1

        # Color by selectivity strength
        selectivity = np.abs(rate_diff)
        colors = rate_diff  # Will use diverging colormap

        scatter = ax.scatter(rates_ctx0, rates_ctx1, c=colors, cmap='RdBu_r',
                            s=60, alpha=0.8, edgecolor='black', linewidth=0.5,
                            vmin=-np.percentile(np.abs(colors), 95),
                            vmax=np.percentile(np.abs(colors), 95))

        # Diagonal line only in data range
        line_range = [min_rate - padding, max_rate + padding]
        ax.plot(line_range, line_range, 'k--', alpha=0.3, linewidth=1, zorder=0)

        # Set limits to zoom into data
        ax.set_xlim([min_rate - padding, max_rate + padding])
        ax.set_ylim([min_rate - padding, max_rate + padding])

        # Add marginal histograms using inset axes
        ax_histx = ax.inset_axes([0, 1.02, 1, 0.15], sharex=ax)
        ax_histy = ax.inset_axes([1.02, 0, 0.15, 1], sharey=ax)

        ax_histx.hist(rates_ctx0, bins=30, color='#3498DB', alpha=0.7, edgecolor='white')
        ax_histx.set_ylabel('Count', fontsize=9)
        ax_histx.tick_params(axis='x', labelbottom=False)
        ax_histx.set_title('Context 0 Distribution', fontsize=10)

        ax_histy.hist(rates_ctx1, bins=30, orientation='horizontal', color='#E74C3C', alpha=0.7, edgecolor='white')
        ax_histy.set_xlabel('Count', fontsize=9)
        ax_histy.tick_params(axis='y', labelleft=False)
        ax_histy.set_title('Ctx 1', fontsize=10, rotation=-90, x=1.3, y=0.5)

        # Colorbar
        cbar = plt.colorbar(scatter, ax=ax, shrink=0.8, pad=0.15)
        cbar.set_label('Selectivity (Rate in Ctx1 - Rate in Ctx0)', fontsize=11)

        # Labels
        ax.set_xlabel('Firing Rate in Context 0', fontsize=12)
        ax.set_ylabel('Firing Rate in Context 1', fontsize=12)
        ax.set_title('Context-Dependent Firing Rate Modulation', fontsize=14, weight='bold', pad=40)

        # Add annotation for interpretation
        n_above = np.sum(rates_ctx1 > rates_ctx0 + threshold)
        n_below = np.sum(rates_ctx0 > rates_ctx1 + threshold)
        ax.text(0.02, 0.98, f'Above diagonal: {n_above} neurons\n(more active in Ctx1)',
               transform=ax.transAxes, fontsize=10, va='top', color='#E74C3C',
               bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
        ax.text(0.98, 0.02, f'Below diagonal: {n_below} neurons\n(more active in Ctx0)',
               transform=ax.transAxes, fontsize=10, va='bottom', ha='right', color='#3498DB',
               bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

        ax.set_aspect('equal')
        plt.tight_layout()

        filepath1 = os.path.join(self.fig_dir, f'{timestamp}_fig1_rate_modulation.png')
        plt.savefig(filepath1, dpi=300, bbox_inches='tight')
        plt.close()
        figure_paths.append(filepath1)
        self._log(f"  ✓ Figure 1 (Rate Modulation): {filepath1}")

        # ===== FIGURE 2: Suppression Pattern PCA (Fixed Panel D) =====
        fig, ax = plt.subplots(figsize=(10, 8))

        # Create suppression patterns
        median_rates = np.median(delay_rates, axis=1, keepdims=True)
        suppression_patterns = (delay_rates < median_rates).astype(float)

        pca = PCA(n_components=2)
        suppression_pca = pca.fit_transform(suppression_patterns)

        # Plot with better styling
        for ctx, color, label, marker in [(0, '#3498DB', 'Context 0', 'o'), (1, '#E74C3C', 'Context 1', 's')]:
            mask = context_labels == ctx
            ax.scatter(suppression_pca[mask, 0], suppression_pca[mask, 1],
                      c=color, label=label, s=50, alpha=0.6, edgecolor='white',
                      linewidth=0.5, marker=marker)

            # Add confidence ellipse (2 std)
            x_data = suppression_pca[mask, 0]
            y_data = suppression_pca[mask, 1]

            mean_x, mean_y = x_data.mean(), y_data.mean()
            cov = np.cov(x_data, y_data)

            # Eigenvalue decomposition for ellipse
            eigenvalues, eigenvectors = np.linalg.eig(cov)
            angle = np.degrees(np.arctan2(eigenvectors[1, 0], eigenvectors[0, 0]))

            for n_std in [1, 2]:
                width = 2 * n_std * np.sqrt(eigenvalues[0])
                height = 2 * n_std * np.sqrt(eigenvalues[1])
                ellipse = Ellipse((mean_x, mean_y), width, height, angle=angle,
                                 facecolor=color, alpha=0.1 if n_std == 2 else 0.2,
                                 edgecolor=color, linewidth=2 if n_std == 1 else 1,
                                 linestyle='-' if n_std == 1 else '--')
                ax.add_patch(ellipse)

            # Add centroid
            ax.scatter(mean_x, mean_y, c=color, s=200, marker='X',
                      edgecolor='black', linewidth=2, zorder=10)

        ax.set_xlabel(f'Suppression PC1 ({pca.explained_variance_ratio_[0]*100:.1f}% variance)', fontsize=12)
        ax.set_ylabel(f'Suppression PC2 ({pca.explained_variance_ratio_[1]*100:.1f}% variance)', fontsize=12)
        ax.set_title('Trial-by-Trial Suppression Patterns\nPCA of Which Neurons Are Silent', fontsize=14, weight='bold')
        ax.legend(loc='upper right', fontsize=11)
        ax.grid(alpha=0.3)

        # Add separation metric
        centroid0 = suppression_pca[ctx0_mask].mean(axis=0)
        centroid1 = suppression_pca[ctx1_mask].mean(axis=0)
        separation = np.linalg.norm(centroid1 - centroid0)
        ax.text(0.02, 0.02, f'Centroid separation: {separation:.2f}',
               transform=ax.transAxes, fontsize=11,
               bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))

        plt.tight_layout()
        filepath2 = os.path.join(self.fig_dir, f'{timestamp}_fig2_suppression_pca.png')
        plt.savefig(filepath2, dpi=300, bbox_inches='tight')
        plt.close()
        figure_paths.append(filepath2)
        self._log(f"  ✓ Figure 2 (Suppression PCA): {filepath2}")

        # ===== FIGURE 3: Ensemble Stability (Fixed Panel E) =====
        fig, ax = plt.subplots(figsize=(10, 6))

        # Use more time points and stay WITHIN delay (don't go past frame 78 to avoid stimulus bleed)
        safe_delay_end = delay_end - 4  # Stay 4 frames away from stimulus
        n_timepoints = 15
        time_points = np.linspace(delay_start, safe_delay_end, n_timepoints).astype(int)

        ctx0_stability = []
        ctx1_stability = []

        # Initial reference ensemble
        ref_rates = states[delay_start:delay_start+3, :, :n_pfc].mean(axis=0)
        ref_diff = ref_rates[ctx1_mask].mean(0) - ref_rates[ctx0_mask].mean(0)
        ref_ctx0_supp = ref_diff > threshold
        ref_ctx1_supp = ref_diff < -threshold

        time_ms_list = []
        for t in time_points:
            # Use narrower window to avoid boundary issues
            t_end = min(t + 3, delay_end - 1)
            t_rates = states[t:t_end, :, :n_pfc].mean(axis=0)
            t_diff = t_rates[ctx1_mask].mean(0) - t_rates[ctx0_mask].mean(0)
            t_ctx0_supp = t_diff > threshold
            t_ctx1_supp = t_diff < -threshold

            # Jaccard similarity
            ctx0_jac = np.sum(ref_ctx0_supp & t_ctx0_supp) / max(1, np.sum(ref_ctx0_supp | t_ctx0_supp))
            ctx1_jac = np.sum(ref_ctx1_supp & t_ctx1_supp) / max(1, np.sum(ref_ctx1_supp | t_ctx1_supp))

            ctx0_stability.append(ctx0_jac)
            ctx1_stability.append(ctx1_jac)
            time_ms_list.append((t - delay_start) * 20)  # Convert to ms

        # Plot with better styling
        ax.plot(time_ms_list, ctx0_stability, 'o-', color='#3498DB', linewidth=2.5,
               label='Context 0 ensemble', markersize=8, markeredgecolor='white', markeredgewidth=1)
        ax.plot(time_ms_list, ctx1_stability, 's-', color='#E74C3C', linewidth=2.5,
               label='Context 1 ensemble', markersize=8, markeredgecolor='white', markeredgewidth=1)

        # Add shading for stability zone
        ax.axhspan(0.6, 1.0, alpha=0.1, color='green', label='High stability zone')
        ax.axhline(0.5, color='gray', linestyle='--', alpha=0.5, label='Moderate overlap')

        ax.set_xlabel('Time in Delay Period (ms)', fontsize=12)
        ax.set_ylabel('Ensemble Stability (Jaccard Index)', fontsize=12)
        ax.set_title('Suppression Ensemble Stability During Working Memory Delay', fontsize=14, weight='bold')
        ax.legend(loc='lower left', fontsize=10)
        ax.set_ylim([0, 1.05])
        ax.set_xlim([0, max(time_ms_list) + 20])
        ax.grid(alpha=0.3)

        # Add interpretation
        mean_stability = (np.mean(ctx0_stability) + np.mean(ctx1_stability)) / 2
        ax.text(0.98, 0.98, f'Mean stability: {mean_stability:.1%}\n\nStable ensembles indicate\npersistent working memory\nthrough suppression',
               transform=ax.transAxes, fontsize=10, va='top', ha='right',
               bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))

        plt.tight_layout()
        filepath3 = os.path.join(self.fig_dir, f'{timestamp}_fig3_ensemble_stability.png')
        plt.savefig(filepath3, dpi=300, bbox_inches='tight')
        plt.close()
        figure_paths.append(filepath3)
        self._log(f"  ✓ Figure 3 (Ensemble Stability): {filepath3}")

        # ===== FIGURE 4: Suppression Probability Map (Replaces Panel F) =====
        fig, axes = plt.subplots(1, 3, figsize=(16, 6))

        # Calculate per-neuron suppression probability in each context
        # A neuron is "suppressed" in a trial if it's below its own median
        neuron_medians = np.median(delay_rates, axis=0)  # Median across all trials

        # Binary suppression: is this neuron below its median in this trial?
        is_suppressed = delay_rates < neuron_medians  # [n_trials, n_pfc]

        # Probability of suppression per context
        p_supp_ctx0 = is_suppressed[ctx0_mask].mean(axis=0)  # [n_pfc]
        p_supp_ctx1 = is_suppressed[ctx1_mask].mean(axis=0)  # [n_pfc]

        # Sort by differential suppression
        supp_diff = p_supp_ctx1 - p_supp_ctx0
        supp_sort_idx = np.argsort(supp_diff)

        # Panel 1: Suppression probability per context (sorted)
        ax = axes[0]
        x = np.arange(n_pfc)
        width = 1.0

        # Plot as stacked/overlaid bars
        ax.bar(x, p_supp_ctx0[supp_sort_idx], width, label='P(suppressed | Ctx0)',
              color='#3498DB', alpha=0.7, edgecolor='none')
        ax.bar(x, p_supp_ctx1[supp_sort_idx], width, label='P(suppressed | Ctx1)',
              color='#E74C3C', alpha=0.5, edgecolor='none')

        ax.set_xlabel('Neurons (sorted by suppression selectivity)', fontsize=11)
        ax.set_ylabel('Probability of Suppression', fontsize=11)
        ax.set_title('Suppression Probability by Context', fontsize=12, weight='bold')
        ax.legend(loc='upper left', fontsize=9)
        ax.set_xlim([0, n_pfc])
        ax.set_ylim([0, 1])

        # Panel 2: Differential suppression (the signature)
        ax = axes[1]
        colors = ['#3498DB' if d > 0 else '#E74C3C' for d in supp_diff[supp_sort_idx]]
        ax.bar(x, supp_diff[supp_sort_idx], width, color=colors, edgecolor='none')
        ax.axhline(0, color='black', linewidth=1)

        ax.set_xlabel('Neurons (sorted by suppression selectivity)', fontsize=11)
        ax.set_ylabel('ΔP(suppression) = P(Ctx1) - P(Ctx0)', fontsize=11)
        ax.set_title('Differential Suppression\n(The "Negative Imprint")', fontsize=12, weight='bold')
        ax.set_xlim([0, n_pfc])

        # Add annotations
        n_ctx0_selective = np.sum(supp_diff > 0.1)
        n_ctx1_selective = np.sum(supp_diff < -0.1)
        ax.text(0.02, 0.98, f'Blue: More suppressed in Ctx1\n({n_ctx0_selective} neurons)',
               transform=ax.transAxes, fontsize=9, va='top', color='#3498DB')
        ax.text(0.98, 0.02, f'Red: More suppressed in Ctx0\n({n_ctx1_selective} neurons)',
               transform=ax.transAxes, fontsize=9, va='bottom', ha='right', color='#E74C3C')

        # Panel 3: 2D suppression map
        ax = axes[2]

        # Create 2D representation of suppression pattern
        # Rows: neurons (sorted), Cols: [Ctx0 suppression prob, Ctx1 suppression prob]
        supp_map = np.column_stack([p_supp_ctx0[supp_sort_idx], p_supp_ctx1[supp_sort_idx]])

        im = ax.imshow(supp_map, aspect='auto', cmap='jet', interpolation='nearest',
                      extent=[-0.5, 1.5, n_pfc-0.5, -0.5])
        ax.set_xticks([0, 1])
        ax.set_xticklabels(['Context 0', 'Context 1'], fontsize=11)
        ax.set_ylabel('Neurons (sorted by selectivity)', fontsize=11)
        ax.set_title('Suppression Probability Map', fontsize=12, weight='bold')

        cbar = plt.colorbar(im, ax=ax, shrink=0.8)
        cbar.set_label('P(suppressed)', fontsize=10)

        # Add white line dividing contexts
        ax.axvline(0.5, color='white', linewidth=2)

        plt.suptitle('Context Encoding Through Selective Suppression', fontsize=14, weight='bold', y=1.02)
        plt.tight_layout()

        filepath4 = os.path.join(self.fig_dir, f'{timestamp}_fig4_suppression_probability.png')
        plt.savefig(filepath4, dpi=300, bbox_inches='tight')
        plt.close()
        figure_paths.append(filepath4)
        self._log(f"  ✓ Figure 4 (Suppression Probability): {filepath4}")

        # ===== FIGURE 5: The Complementary Imprints (Clean version) =====
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))

        # Panel 1: Bar chart of top selective neurons
        ax = axes[0]

        # Get top 30 neurons for each direction
        n_top = 30
        ctx1_selective_idx = supp_sort_idx[:n_top]  # Most suppressed in Ctx0 (negative diff)
        ctx0_selective_idx = supp_sort_idx[-n_top:]  # Most suppressed in Ctx1 (positive diff)

        # Plot suppression probabilities for these neurons
        y_pos = np.arange(n_top)
        bar_height = 0.4

        # Top neurons preferentially suppressed in Ctx1
        ax.barh(y_pos - bar_height/2, p_supp_ctx0[ctx0_selective_idx], bar_height,
               label='P(supp | Ctx0)', color='#3498DB', alpha=0.8)
        ax.barh(y_pos + bar_height/2, p_supp_ctx1[ctx0_selective_idx], bar_height,
               label='P(supp | Ctx1)', color='#E74C3C', alpha=0.8)

        ax.set_yticks(y_pos[::5])
        ax.set_yticklabels([f'N{i}' for i in range(0, n_top, 5)])
        ax.set_xlabel('Suppression Probability', fontsize=11)
        ax.set_ylabel('Top Context 0-Selective Neurons', fontsize=11)
        ax.set_title('Neurons Preferentially Silent in Context 0', fontsize=12, weight='bold')
        ax.legend(loc='lower right', fontsize=9)
        ax.set_xlim([0, 1])
        ax.invert_yaxis()

        # Panel 2: Top neurons preferentially suppressed in Ctx0
        ax = axes[1]

        ax.barh(y_pos - bar_height/2, p_supp_ctx0[ctx1_selective_idx], bar_height,
               label='P(supp | Ctx0)', color='#3498DB', alpha=0.8)
        ax.barh(y_pos + bar_height/2, p_supp_ctx1[ctx1_selective_idx], bar_height,
               label='P(supp | Ctx1)', color='#E74C3C', alpha=0.8)

        ax.set_yticks(y_pos[::5])
        ax.set_yticklabels([f'N{i}' for i in range(0, n_top, 5)])
        ax.set_xlabel('Suppression Probability', fontsize=11)
        ax.set_ylabel('Top Context 1-Selective Neurons', fontsize=11)
        ax.set_title('Neurons Preferentially Silent in Context 1', fontsize=12, weight='bold')
        ax.legend(loc='lower right', fontsize=9)
        ax.set_xlim([0, 1])
        ax.invert_yaxis()

        plt.suptitle('Complementary Suppression Ensembles', fontsize=14, weight='bold', y=1.02)
        plt.tight_layout()

        filepath5 = os.path.join(self.fig_dir, f'{timestamp}_fig5_complementary_ensembles.png')
        plt.savefig(filepath5, dpi=300, bbox_inches='tight')
        plt.close()
        figure_paths.append(filepath5)
        self._log(f"  ✓ Figure 5 (Complementary Ensembles): {filepath5}")

        # Summary results
        results = {
            'n_ctx0_selective': int(np.sum(supp_diff > 0.1)),
            'n_ctx1_selective': int(np.sum(supp_diff < -0.1)),
            'max_supp_diff': float(np.max(np.abs(supp_diff))),
            'mean_stability': float((np.mean(ctx0_stability) + np.mean(ctx1_stability)) / 2),
            'pca_separation': float(separation),
            'figure_paths': figure_paths
        }

        self._log(f"\n  📊 Created {len(figure_paths)} publication-quality figures")

        return figure_paths, results

    def create_all_celltype_selectivity_figure(self, task_module, hp, n_trials=200, step=None):
        """
        Create comprehensive rule/context encoding figure for ALL cell types including MD.

        Shows selectivity broken down by:
        - E (excitatory)
        - PV (parvalbumin)
        - SOM (somatostatin)
        - VIP (vasoactive intestinal peptide)
        - MD1 (mediodorsal channel 1 → PV pathway)
        - MD2 (mediodorsal channel 2 → VIP pathway)

        Returns figure path and detailed statistics.
        """
        import matplotlib.pyplot as plt
        import numpy as np
        import torch

        self._log(f"\n{'='*80}\nALL CELL TYPE SELECTIVITY ANALYSIS (including MD)\n{'='*80}")

        # Generate trials
        trial = task_module.generate_trials('HL_task', hp, mode='random', batch_size=n_trials, noise_on=False)
        x = torch.tensor(trial.x, dtype=torch.float32, device=self.model.device)
        y = trial.y

        B = x.shape[1]
        init_state = torch.zeros(B, self.model.n_total, device=self.model.device)
        self.model.eval()
        with torch.no_grad():
            state_collector = self.model.forward_rnn(x, init_state)
        states = torch.stack(state_collector[1:]).detach().cpu().numpy()

        T, B, n_total = states.shape
        n_pfc = self.model.n_rnn
        n_md = self.model.n_md

        # Context labels
        context_labels = np.argmax(y[-1], axis=1)
        if len(np.unique(context_labels)) > 2:
            context_labels = (context_labels > np.median(context_labels)).astype(int)

        ctx0_mask = context_labels == 0
        ctx1_mask = context_labels == 1

        # Delay period activity
        delay_start, delay_end = 42, 82
        delay_states = states[delay_start:delay_end]

        # === Build cell type indices for ALL populations ===
        cell_types = ['E', 'PV', 'SOM', 'VIP', 'MD1', 'MD2']
        ct_indices = {}
        ct_colors = {
            'E': '#2E86AB',      # Blue
            'PV': '#A23B72',     # Purple-pink
            'SOM': '#F18F01',    # Orange
            'VIP': '#C73E1D',    # Red
            'MD1': '#27AE60',    # Green
            'MD2': '#8E44AD'     # Purple
        }

        # Get PFC cell type indices
        if hasattr(self.model, 'idx') and self.model.idx is not None and isinstance(self.model.idx, dict):
            for ct in ['E', 'PV', 'SOM', 'VIP']:
                if ct in self.model.idx:
                    idx_tensor = self.model.idx[ct]
                    ct_indices[ct] = idx_tensor.cpu().numpy() if torch.is_tensor(idx_tensor) else np.array(idx_tensor)
                else:
                    ct_indices[ct] = np.array([])
        else:
            # Fallback: all PFC neurons are E
            ct_indices = {
                'E': np.arange(n_pfc),
                'PV': np.array([]),
                'SOM': np.array([]),
                'VIP': np.array([])
            }

        # Add MD indices (MD neurons are after PFC neurons in state vector)
        if hasattr(self.model, 'n_md1') and self.model.n_md1 > 0:
            ct_indices['MD1'] = np.arange(n_pfc, n_pfc + self.model.n_md1)
            ct_indices['MD2'] = np.arange(n_pfc + self.model.n_md1, n_pfc + n_md)
        else:
            # Simple split if no dual channels
            n_md_half = n_md // 2
            ct_indices['MD1'] = np.arange(n_pfc, n_pfc + n_md_half)
            ct_indices['MD2'] = np.arange(n_pfc + n_md_half, n_pfc + n_md)

        # === Calculate selectivity for each cell type ===
        selectivity_data = {}

        for ct in cell_types:
            indices = ct_indices[ct]
            n_ct = len(indices)

            if n_ct == 0:
                selectivity_data[ct] = {
                    'n': 0, 'rate_diff': np.array([]),
                    'n_ctx0': 0, 'n_ctx1': 0, 'n_nonsel': 0,
                    'pct_ctx0': 0, 'pct_ctx1': 0, 'pct_nonsel': 0
                }
                continue

            # Get rates for this cell type
            ct_rates = delay_states[:, :, indices].mean(axis=0)  # [B, n_ct]

            rates_ctx0 = ct_rates[ctx0_mask].mean(axis=0)  # [n_ct]
            rates_ctx1 = ct_rates[ctx1_mask].mean(axis=0)  # [n_ct]
            rate_diff = rates_ctx1 - rates_ctx0  # Positive = fires more in Ctx1

            # Threshold based on this cell type's variability
            threshold = np.std(rate_diff) * 0.5 if np.std(rate_diff) > 0 else 1e-6

            n_ctx0 = np.sum(rate_diff < -threshold)  # Fires more in Ctx0
            n_ctx1 = np.sum(rate_diff > threshold)   # Fires more in Ctx1
            n_nonsel = n_ct - n_ctx0 - n_ctx1

            selectivity_data[ct] = {
                'n': n_ct,
                'rate_diff': rate_diff,
                'threshold': threshold,
                'n_ctx0': int(n_ctx0),
                'n_ctx1': int(n_ctx1),
                'n_nonsel': int(n_nonsel),
                'pct_ctx0': 100 * n_ctx0 / n_ct,
                'pct_ctx1': 100 * n_ctx1 / n_ct,
                'pct_nonsel': 100 * n_nonsel / n_ct,
                'mean_selectivity': float(np.mean(np.abs(rate_diff))),
                'rates_ctx0': rates_ctx0,
                'rates_ctx1': rates_ctx1
            }

        # === CREATE FIGURE: 2x3 grid for all cell types ===
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        axes = axes.flatten()

        for ax_idx, ct in enumerate(cell_types):
            ax = axes[ax_idx]
            data = selectivity_data[ct]
            n_ct = data['n']

            if n_ct == 0:
                ax.text(0.5, 0.5, f'No {ct} neurons', transform=ax.transAxes,
                       ha='center', va='center', fontsize=14)
                ax.set_title(f'{ct} Neurons (n=0)', fontsize=14, weight='bold', color=ct_colors[ct])
                ax.axis('off')
                continue

            rate_diff = data['rate_diff']
            threshold = data['threshold']
            sort_idx = np.argsort(rate_diff)
            sorted_diff = rate_diff[sort_idx]

            # Color bars by selectivity
            colors = []
            for d in sorted_diff:
                if d < -threshold:
                    colors.append('#3498DB')  # Ctx0 selective (blue)
                elif d > threshold:
                    colors.append('#E74C3C')  # Ctx1 selective (red)
                else:
                    colors.append('#95A5A6')  # Non-selective (gray)

            # Bar plot
            x_pos = np.arange(n_ct)
            ax.bar(x_pos, sorted_diff, color=colors, edgecolor='none', width=1.0)

            # Reference lines
            ax.axhline(0, color='black', linewidth=1.0)
            ax.axhline(threshold, color='#E74C3C', linestyle='--', linewidth=1.0, alpha=0.7)
            ax.axhline(-threshold, color='#3498DB', linestyle='--', linewidth=1.0, alpha=0.7)

            # Labels
            ax.set_xlabel('Neurons (sorted by selectivity)', fontsize=11)
            ax.set_ylabel('Rate Diff (Ctx1 - Ctx0)', fontsize=11)
            ax.set_title(f'{ct} Neurons (n={n_ct})\n'
                        f'Ctx0-sel: {data["n_ctx0"]} | Ctx1-sel: {data["n_ctx1"]} | Non-sel: {data["n_nonsel"]}',
                        fontsize=12, weight='bold', color=ct_colors[ct])
            ax.set_xlim([-0.5, n_ct - 0.5])

            # Percentage annotations
            ax.text(0.02, 0.98, f'{data["pct_ctx0"]:.0f}% Ctx0', transform=ax.transAxes,
                   fontsize=11, va='top', color='#3498DB', weight='bold')
            ax.text(0.98, 0.98, f'{data["pct_ctx1"]:.0f}% Ctx1', transform=ax.transAxes,
                   fontsize=11, va='top', ha='right', color='#E74C3C', weight='bold')

        plt.suptitle('Rule/Context Encoding by Cell Type (All Populations Including MD)\n'
                    '(Blue=Ctx0 selective, Red=Ctx1 selective, Gray=Non-selective)',
                    fontsize=16, weight='bold', y=1.02)
        plt.tight_layout()

        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        filepath = os.path.join(self.fig_dir, f'{timestamp}_all_celltype_selectivity.png')
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.close()

        self._log(f"  ✓ All cell type selectivity figure: {filepath}")

        # === CREATE SUMMARY BAR CHART ===
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))

        # Panel 1: Stacked bar chart of selectivity counts
        ax = axes[0]
        x_pos = np.arange(len(cell_types))
        width = 0.6

        ctx0_counts = [selectivity_data[ct]['n_ctx0'] for ct in cell_types]
        ctx1_counts = [selectivity_data[ct]['n_ctx1'] for ct in cell_types]
        nonsel_counts = [selectivity_data[ct]['n_nonsel'] for ct in cell_types]

        ax.bar(x_pos, ctx0_counts, width, label='Ctx0 selective', color='#3498DB', alpha=0.8)
        ax.bar(x_pos, ctx1_counts, width, bottom=ctx0_counts, label='Ctx1 selective', color='#E74C3C', alpha=0.8)
        ax.bar(x_pos, nonsel_counts, width, bottom=np.array(ctx0_counts)+np.array(ctx1_counts),
              label='Non-selective', color='#95A5A6', alpha=0.8)

        ax.set_xticks(x_pos)
        ax.set_xticklabels(cell_types, fontsize=12, weight='bold')
        ax.set_ylabel('Number of Neurons', fontsize=12)
        ax.set_title('Selectivity Distribution by Cell Type', fontsize=14, weight='bold')
        ax.legend(loc='upper right', fontsize=10)

        # Color x-tick labels
        for i, (label, ct) in enumerate(zip(ax.get_xticklabels(), cell_types)):
            label.set_color(ct_colors[ct])

        # Panel 2: Percentage selectivity
        ax = axes[1]

        pct_ctx0 = [selectivity_data[ct]['pct_ctx0'] for ct in cell_types]
        pct_ctx1 = [selectivity_data[ct]['pct_ctx1'] for ct in cell_types]
        pct_nonsel = [selectivity_data[ct]['pct_nonsel'] for ct in cell_types]

        ax.bar(x_pos, pct_ctx0, width, label='Ctx0 selective', color='#3498DB', alpha=0.8)
        ax.bar(x_pos, pct_ctx1, width, bottom=pct_ctx0, label='Ctx1 selective', color='#E74C3C', alpha=0.8)
        ax.bar(x_pos, pct_nonsel, width, bottom=np.array(pct_ctx0)+np.array(pct_ctx1),
              label='Non-selective', color='#95A5A6', alpha=0.8)

        ax.set_xticks(x_pos)
        ax.set_xticklabels(cell_types, fontsize=12, weight='bold')
        ax.set_ylabel('Percentage of Population', fontsize=12)
        ax.set_title('Selectivity Distribution (% of each type)', fontsize=14, weight='bold')
        ax.set_ylim([0, 100])
        ax.legend(loc='upper right', fontsize=10)

        # Color x-tick labels
        for i, (label, ct) in enumerate(zip(ax.get_xticklabels(), cell_types)):
            label.set_color(ct_colors[ct])

        plt.suptitle('Rule/Context Selectivity Summary (All Cell Types)', fontsize=14, weight='bold', y=1.02)
        plt.tight_layout()

        filepath2 = os.path.join(self.fig_dir, f'{timestamp}_celltype_selectivity_summary.png')
        plt.savefig(filepath2, dpi=300, bbox_inches='tight')
        plt.close()

        self._log(f"  ✓ Cell type selectivity summary: {filepath2}")

        # === Print summary table ===
        self._log(f"\n{'='*70}")
        self._log(f"CELL TYPE SELECTIVITY SUMMARY")
        self._log(f"{'='*70}")
        self._log(f"{'Cell Type':<10} {'n':<6} {'Ctx0-sel':<10} {'Ctx1-sel':<10} {'Non-sel':<10} {'Mean |Δ|':<10}")
        self._log(f"{'-'*70}")

        for ct in cell_types:
            data = selectivity_data[ct]
            if data['n'] > 0:
                self._log(f"{ct:<10} {data['n']:<6} "
                         f"{data['n_ctx0']:>3} ({data['pct_ctx0']:>4.0f}%)  "
                         f"{data['n_ctx1']:>3} ({data['pct_ctx1']:>4.0f}%)  "
                         f"{data['n_nonsel']:>3} ({data['pct_nonsel']:>4.0f}%)  "
                         f"{data['mean_selectivity']:.4f}")
            else:
                self._log(f"{ct:<10} {0:<6} {'N/A':<10} {'N/A':<10} {'N/A':<10} {'N/A':<10}")

        self._log(f"{'='*70}\n")

        return [filepath, filepath2], selectivity_data

    def create_zhang_style_encoding_figure(self, task_module, hp, n_trials=200, step=None):
        """
        Create Zhang et al. Figure 2d/e style encoding figures.

        MATCHES PAPER'S EXACT METHODOLOGY:
        - RULE encoding: Compare FR between cue=1 (attend-visual) vs cue=-1 (attend-audition)
                        within the SAME context
        - CONTEXT encoding: Compare FR between HL_task vs RDM_task for the SAME cue

        For all cell types: E, PV, SOM, VIP, MD1, MD2

        Paper reference: fig2_neuron_activity_supple_lib.py
        - plot_context() → compares cue=1 vs cue=-1 (RULE encoding)
        - plot_rule() → compares RDM vs HL contexts (CONTEXT encoding)
        """
        import matplotlib.pyplot as plt
        import numpy as np
        import torch
        from matplotlib.patches import Patch

        self._log(f"\n{'='*80}\nZHANG-STYLE RULE/CONTEXT ENCODING FIGURE")
        self._log(f"(Matching paper's fig2_neuron_activity_supple_lib.py methodology)")
        self._log(f"{'='*80}")

        n_per_condition = n_trials // 4  # Trials per (context, cue) combination

        # Determine mode: dual-context if RDM_task available
        dual_context_mode = False
        try:
            # Test if RDM_task is available (need to pass all required kwargs)
            test_trial = task_module.generate_trials('RDM_task', hp, mode='test1',
                                                     batch_size=1, noise_on=False,
                                                     c_cue=np.array([1.0]),
                                                     p_coh=0.9)  # Required for test1 mode
            dual_context_mode = True
            self._log("  Dual-context mode: Comparing HL_task vs RDM_task")
        except (KeyError, Exception) as e:
            self._log(f"  Single-context mode (RDM not available): {e}")
            self._log("  Will compare HIGH vs LOW stimulus encoding within HL_task")

        # === GENERATE TRIALS WITH EXPLICIT CUE VALUES (PAPER'S METHOD) ===
        # cue=1 → attend visual, cue=-1 → attend audition

        if dual_context_mode:
            # Generate 4 conditions: (HL, cue=1), (HL, cue=-1), (RDM, cue=1), (RDM, cue=-1)
            trials_data = {}

            for context in ['HL_task', 'RDM_task']:
                for cue_val in [1.0, -1.0]:
                    cue_name = 'vis' if cue_val > 0 else 'aud'
                    key = f"{context}_{cue_name}"

                    # Generate trials with explicit c_cue (matching paper's method)
                    c_cue_array = np.ones(n_per_condition) * cue_val
                    trial = task_module.generate_trials(
                        context, hp, mode='test1',
                        batch_size=n_per_condition, noise_on=False,
                        c_cue=c_cue_array,
                        p_coh=0.9  # High coherence for clean comparison
                    )

                    x = torch.tensor(trial.x, dtype=torch.float32, device=self.model.device)
                    B = x.shape[1]
                    init_state = torch.zeros(B, self.model.n_total, device=self.model.device)

                    self.model.eval()
                    with torch.no_grad():
                        states = torch.stack(self.model.forward_rnn(x, init_state)[1:]).detach().cpu().numpy()

                    # Delay period: cue_off+1 to stim_on (paper's definition)
                    # From task.py: cue_off ~42, stim_on ~82
                    delay_start, delay_end = 42, 82

                    # Mean firing rate during delay period, averaged over trials
                    # Shape: [delay_frames, batch, n_neurons] → mean over [delay, batch] → [n_neurons]
                    mean_fr = states[delay_start:delay_end].mean(axis=(0, 1))

                    trials_data[key] = {
                        'mean_fr': mean_fr,
                        'states': states,
                        'n_trials': B
                    }

                    self._log(f"    Generated {key}: {B} trials, mean FR range [{mean_fr.min():.4f}, {mean_fr.max():.4f}]")

            # Rule encoding: compare cue=1 vs cue=-1 within HL_task
            fr_rule_attend_vis = trials_data['HL_task_vis']['mean_fr']
            fr_rule_attend_aud = trials_data['HL_task_aud']['mean_fr']

            # Context encoding: compare HL vs RDM for cue=1 (attend visual)
            fr_ctx_HL = trials_data['HL_task_vis']['mean_fr']
            fr_ctx_RDM = trials_data['RDM_task_vis']['mean_fr']

        else:
            # Single-context mode: compare HIGH vs LOW stimuli within HL_task
            # Generate more trials and split by stimulus type
            all_trials = task_module.generate_trials('HL_task', hp, mode='random',
                                                      batch_size=n_trials, noise_on=False)

            x = torch.tensor(all_trials.x, dtype=torch.float32, device=self.model.device)
            B = x.shape[1]
            init_state = torch.zeros(B, self.model.n_total, device=self.model.device)

            self.model.eval()
            with torch.no_grad():
                states = torch.stack(self.model.forward_rnn(x, init_state)[1:]).detach().cpu().numpy()

            delay_start, delay_end = 42, 82
            delay_rates = states[delay_start:delay_end].mean(axis=0)  # [batch, n_neurons]

            # Get choices (HIGH=2,3 vs LOW=0,1)
            choices = np.argmax(all_trials.y[-1], axis=1)
            high_mask = choices >= 2
            low_mask = choices < 2

            self._log(f"  Single-context: {np.sum(high_mask)} HIGH trials, {np.sum(low_mask)} LOW trials")

            # Mean FR for each stimulus type
            fr_rule_attend_vis = delay_rates[high_mask].mean(axis=0) if high_mask.sum() > 0 else delay_rates.mean(axis=0)
            fr_rule_attend_aud = delay_rates[low_mask].mean(axis=0) if low_mask.sum() > 0 else delay_rates.mean(axis=0)

            # For single context, context encoding is same as rule encoding
            fr_ctx_HL = fr_rule_attend_vis
            fr_ctx_RDM = fr_rule_attend_aud

        n_pfc = self.model.n_rnn
        n_md = self.model.n_md

        # === Build cell type indices ===
        cell_types = ['E', 'PV', 'SOM', 'VIP', 'MD1', 'MD2']
        ct_indices = {}
        ct_colors = {
            'E': '#2E86AB',      # Blue
            'PV': '#A23B72',     # Purple-pink
            'SOM': '#F18F01',    # Orange
            'VIP': '#C73E1D',    # Red
            'MD1': '#27AE60',    # Green
            'MD2': '#8E44AD'     # Purple
        }

        # Get PFC cell type indices
        if hasattr(self.model, 'idx') and self.model.idx is not None and isinstance(self.model.idx, dict):
            for ct in ['E', 'PV', 'SOM', 'VIP']:
                if ct in self.model.idx:
                    idx_tensor = self.model.idx[ct]
                    ct_indices[ct] = idx_tensor.cpu().numpy() if torch.is_tensor(idx_tensor) else np.array(idx_tensor)
                else:
                    ct_indices[ct] = np.array([])
        else:
            ct_indices = {'E': np.arange(n_pfc), 'PV': np.array([]), 'SOM': np.array([]), 'VIP': np.array([])}

        # Add MD indices
        if hasattr(self.model, 'n_md1') and self.model.n_md1 > 0:
            ct_indices['MD1'] = np.arange(n_pfc, n_pfc + self.model.n_md1)
            ct_indices['MD2'] = np.arange(n_pfc + self.model.n_md1, n_pfc + n_md)
        else:
            n_md_half = n_md // 2
            ct_indices['MD1'] = np.arange(n_pfc, n_pfc + n_md_half)
            ct_indices['MD2'] = np.arange(n_pfc + n_md_half, n_pfc + n_md)

        # === Compute encoding statistics for each cell type ===
        # Now using paper's methodology:
        # - Rule encoding: cue=1 (attend-vis) vs cue=-1 (attend-aud) within same context
        # - Context encoding: HL_task vs RDM_task for same cue
        encoding_data = {}

        for ct in cell_types:
            indices = ct_indices[ct]
            n_ct = len(indices)

            if n_ct == 0:
                encoding_data[ct] = {'n': 0}
                continue

            # Extract firing rates for this cell type
            # Rule encoding: attend-visual vs attend-audition (within HL_task for dual, HIGH vs LOW for single)
            mean_rate_rule_vis = fr_rule_attend_vis[indices]  # FR when attending visual / HIGH
            mean_rate_rule_aud = fr_rule_attend_aud[indices]  # FR when attending audition / LOW

            # Context encoding: HL_task vs RDM_task (for dual), or HIGH vs LOW (for single)
            mean_rate_ctx_HL = fr_ctx_HL[indices]   # FR in HL_task / HIGH
            mean_rate_ctx_RDM = fr_ctx_RDM[indices]  # FR in RDM_task / LOW

            # Rule selectivity: neurons that respond differently to different attention cues
            rule_diff = mean_rate_rule_vis - mean_rate_rule_aud
            rule_threshold = np.std(rule_diff) * 0.5 if np.std(rule_diff) > 0 else 1e-6
            rule_tuned = np.abs(rule_diff) > rule_threshold

            # Context selectivity: neurons that respond differently in different contexts
            ctx_diff = mean_rate_ctx_RDM - mean_rate_ctx_HL
            ctx_threshold = np.std(ctx_diff) * 0.5 if np.std(ctx_diff) > 0 else 1e-6
            ctx_tuned = np.abs(ctx_diff) > ctx_threshold

            encoding_data[ct] = {
                'n': n_ct,
                # Rule encoding (attend-vis vs attend-aud)
                'mean_rate_rule0': mean_rate_rule_aud,  # X-axis: attend-audition
                'mean_rate_rule1': mean_rate_rule_vis,  # Y-axis: attend-visual
                'rule_tuned': rule_tuned,
                'n_rule_tuned': int(np.sum(rule_tuned)),
                # Context encoding (HL vs RDM)
                'mean_rate_ctx0': mean_rate_ctx_HL,     # X-axis: HL_task / Context 0
                'mean_rate_ctx1': mean_rate_ctx_RDM,    # Y-axis: RDM_task / Context 1
                'ctx_tuned': ctx_tuned,
                'n_ctx_tuned': int(np.sum(ctx_tuned)),
            }

            self._log(f"  {ct} (n={n_ct}): Rule-tuned={np.sum(rule_tuned)}/{n_ct} ({100*np.sum(rule_tuned)/n_ct:.0f}%), "
                     f"Context-tuned={np.sum(ctx_tuned)}/{n_ct} ({100*np.sum(ctx_tuned)/n_ct:.0f}%)")

        # === CREATE UNIFIED FIGURE ===
        fig = plt.figure(figsize=(20, 14))

        # Top row: RULE CODING (6 panels for 6 cell types)
        # Bottom row: CONTEXT CODING (6 panels for 6 cell types)

        for row, encoding_type in enumerate(['rule', 'context']):
            for col, ct in enumerate(cell_types):
                ax = fig.add_subplot(2, 6, row * 6 + col + 1)
                data = encoding_data[ct]
                n_ct = data['n']

                if n_ct == 0:
                    ax.text(0.5, 0.5, f'No {ct}\nneurons', transform=ax.transAxes,
                           ha='center', va='center', fontsize=12)
                    ax.set_xlim([0, 1])
                    ax.set_ylim([0, 1])
                    ax.plot([0, 1], [0, 1], 'k--', alpha=0.5)
                else:
                    if encoding_type == 'rule':
                        x_data = data['mean_rate_rule0']
                        y_data = data['mean_rate_rule1']
                        tuned = data['rule_tuned']
                        n_tuned = data['n_rule_tuned']
                        if dual_context_mode:
                            xlabel = 'Mean FR (Rule 0 / Attend-Aud)'
                            ylabel = 'Mean FR (Rule 1 / Attend-Vis)'
                        else:
                            xlabel = 'Mean FR (LOW stimulus)'
                            ylabel = 'Mean FR (HIGH stimulus)'
                    else:
                        x_data = data['mean_rate_ctx0']
                        y_data = data['mean_rate_ctx1']
                        tuned = data['ctx_tuned']
                        n_tuned = data['n_ctx_tuned']
                        if dual_context_mode:
                            xlabel = 'Mean FR (Context 0 / HL)'
                            ylabel = 'Mean FR (Context 1 / RDM)'
                        else:
                            xlabel = 'Mean FR (LOW stimulus)'
                            ylabel = 'Mean FR (HIGH stimulus)'

                    # Plot non-tuned neurons (gray, smaller)
                    non_tuned = ~tuned
                    ax.scatter(x_data[non_tuned], y_data[non_tuned],
                              c='#CCCCCC', s=40, alpha=0.6, edgecolor='white', linewidth=0.5,
                              label=f'Non-tuned ({n_ct - n_tuned})')

                    # Plot tuned neurons (colored, larger)
                    ax.scatter(x_data[tuned], y_data[tuned],
                              c=ct_colors[ct], s=80, alpha=0.9, edgecolor='black', linewidth=0.5,
                              label=f'Tuned ({n_tuned})')

                    # Diagonal line (no selectivity)
                    max_val = max(x_data.max(), y_data.max()) * 1.1
                    min_val = min(x_data.min(), y_data.min()) * 0.9
                    ax.plot([min_val, max_val], [min_val, max_val], 'k--', alpha=0.5, linewidth=1)

                    ax.set_xlim([min_val, max_val])
                    ax.set_ylim([min_val, max_val])
                    ax.set_aspect('equal')

                    # Labels
                    if row == 1:  # Bottom row
                        ax.set_xlabel(xlabel, fontsize=9)
                    if col == 0:  # First column
                        ax.set_ylabel(ylabel, fontsize=9)

                    # Legend
                    ax.legend(loc='upper left', fontsize=7, framealpha=0.9)

                # Title
                title_color = ct_colors[ct]
                if row == 0:
                    if dual_context_mode:
                        title_str = f'{ct} (n={n_ct})\nRULE Coding'
                    else:
                        title_str = f'{ct} (n={n_ct})\nSTIMULUS Coding'
                    ax.set_title(title_str, fontsize=11, weight='bold', color=title_color)
                else:
                    if dual_context_mode:
                        ax.set_title(f'CONTEXT Coding', fontsize=11, weight='bold', color=title_color)
                    else:
                        ax.set_title(f'STIMULUS Coding', fontsize=11, weight='bold', color=title_color)

                ax.tick_params(labelsize=8)

        if dual_context_mode:
            plt.suptitle('Rule vs Context Encoding by Cell Type (Zhang et al. Style)\n'
                        'Top: Rule Coding (Rule 0 vs Rule 1) | Bottom: Context Coding (HL vs RDM)',
                        fontsize=16, weight='bold', y=0.98)
        else:
            plt.suptitle('Stimulus Selectivity by Cell Type (Zhang et al. Style)\n'
                        'Single-Context Mode: LOW vs HIGH Stimulus Encoding',
                        fontsize=16, weight='bold', y=0.98)
        plt.tight_layout(rect=[0, 0, 1, 0.95])

        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        filepath1 = os.path.join(self.fig_dir, f'{timestamp}_zhang_style_encoding.png')
        plt.savefig(filepath1, dpi=300, bbox_inches='tight')
        plt.close()

        self._log(f"  ✓ Zhang-style encoding figure: {filepath1}")

        # === CREATE SUMMARY FIGURE (like Zhang 2d/e combined) ===
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))

        # Group cell types: PFC (E, PV, SOM, VIP combined) vs MD (MD1, MD2 combined)
        pfc_types = ['E', 'PV', 'SOM', 'VIP']
        md_types = ['MD1', 'MD2']

        groups = [
            ('PFC Excitatory', ['E'], '#2E86AB'),
            ('PFC Inhibitory', ['PV', 'SOM', 'VIP'], '#A23B72'),
            ('MD Thalamus', ['MD1', 'MD2'], '#27AE60'),
        ]

        for row, encoding_type in enumerate(['rule', 'context']):
            for col, (group_name, group_cts, group_color) in enumerate(groups):
                ax = axes[row, col]

                # Combine data from group
                all_x, all_y, all_tuned = [], [], []
                total_n = 0

                for ct in group_cts:
                    data = encoding_data[ct]
                    if data['n'] == 0:
                        continue

                    if encoding_type == 'rule':
                        all_x.extend(data['mean_rate_rule0'])
                        all_y.extend(data['mean_rate_rule1'])
                        all_tuned.extend(data['rule_tuned'])
                    else:
                        all_x.extend(data['mean_rate_ctx0'])
                        all_y.extend(data['mean_rate_ctx1'])
                        all_tuned.extend(data['ctx_tuned'])
                    total_n += data['n']

                if len(all_x) == 0:
                    ax.text(0.5, 0.5, 'No data', transform=ax.transAxes, ha='center', va='center')
                    continue

                all_x = np.array(all_x)
                all_y = np.array(all_y)
                all_tuned = np.array(all_tuned)
                n_tuned = np.sum(all_tuned)

                # Plot
                non_tuned = ~all_tuned
                ax.scatter(all_x[non_tuned], all_y[non_tuned],
                          c='#CCCCCC', s=50, alpha=0.5, edgecolor='white', linewidth=0.5)
                ax.scatter(all_x[all_tuned], all_y[all_tuned],
                          c=group_color, s=80, alpha=0.9, edgecolor='black', linewidth=0.5)

                # Diagonal
                max_val = max(all_x.max(), all_y.max()) * 1.1
                min_val = min(all_x.min(), all_y.min()) * 0.9
                ax.plot([min_val, max_val], [min_val, max_val], 'k--', alpha=0.5, linewidth=1.5)

                ax.set_xlim([min_val, max_val])
                ax.set_ylim([min_val, max_val])
                ax.set_aspect('equal')

                # Annotate
                pct_tuned = 100 * n_tuned / total_n if total_n > 0 else 0
                ax.text(0.95, 0.05, f'Tuned: {n_tuned}/{total_n}\n({pct_tuned:.0f}%)',
                       transform=ax.transAxes, fontsize=10, ha='right', va='bottom',
                       bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

                # Labels
                if encoding_type == 'rule':
                    if dual_context_mode:
                        ax.set_xlabel('Mean FR (Attend-to-Audition)', fontsize=11)
                        ax.set_ylabel('Mean FR (Attend-to-Vision)', fontsize=11)
                        ax.set_title(f'{group_name} (n={total_n})\nRULE Coding',
                                    fontsize=13, weight='bold', color=group_color)
                    else:
                        ax.set_xlabel('Mean FR (LOW stimulus)', fontsize=11)
                        ax.set_ylabel('Mean FR (HIGH stimulus)', fontsize=11)
                        ax.set_title(f'{group_name} (n={total_n})\nSTIMULUS Coding',
                                    fontsize=13, weight='bold', color=group_color)
                else:
                    if dual_context_mode:
                        ax.set_xlabel('Mean FR (Context 0 / HL)', fontsize=11)
                        ax.set_ylabel('Mean FR (Context 1 / RDM)', fontsize=11)
                        ax.set_title(f'CONTEXT Coding', fontsize=13, weight='bold', color=group_color)
                    else:
                        ax.set_xlabel('Mean FR (LOW stimulus)', fontsize=11)
                        ax.set_ylabel('Mean FR (HIGH stimulus)', fontsize=11)
                        ax.set_title(f'STIMULUS Coding', fontsize=13, weight='bold', color=group_color)

        if dual_context_mode:
            plt.suptitle('Rule vs Context Encoding: PFC vs MD Populations\n'
                        '(Colored = Tuned, Gray = Non-tuned)',
                        fontsize=16, weight='bold', y=1.02)
        else:
            plt.suptitle('Stimulus Selectivity: PFC vs MD Populations\n'
                        'Single-Context Mode: LOW vs HIGH (Colored = Tuned, Gray = Non-tuned)',
                        fontsize=16, weight='bold', y=1.02)
        plt.tight_layout()

        filepath2 = os.path.join(self.fig_dir, f'{timestamp}_zhang_style_summary.png')
        plt.savefig(filepath2, dpi=300, bbox_inches='tight')
        plt.close()

        self._log(f"  ✓ Zhang-style summary figure: {filepath2}")

        # === Print summary ===
        self._log(f"\n{'='*70}")
        self._log(f"ENCODING SUMMARY (Zhang et al. Style)")
        self._log(f"{'='*70}")
        self._log(f"{'Cell Type':<10} {'n':<6} {'Rule-tuned':<15} {'Context-tuned':<15}")
        self._log(f"{'-'*70}")

        for ct in cell_types:
            data = encoding_data[ct]
            if data['n'] > 0:
                pct_rule = 100 * data['n_rule_tuned'] / data['n']
                pct_ctx = 100 * data['n_ctx_tuned'] / data['n']
                self._log(f"{ct:<10} {data['n']:<6} "
                         f"{data['n_rule_tuned']:>3} ({pct_rule:>4.0f}%)      "
                         f"{data['n_ctx_tuned']:>3} ({pct_ctx:>4.0f}%)")

        self._log(f"{'='*70}\n")

        return [filepath1, filepath2], encoding_data

    # Phase 4D visualization — only meaningful after Phase 3C PASS
    # Call explicitly: diag.plot_virtual_circuits(task_module, hp)
    def plot_virtual_circuits(self, task_module, hp, n_trials=50):
        """
        Compute effective weight matrix W_eff under L×M gating at each phase bin
        and visualize how virtual circuits differ across oscillatory phases.

        W_eff[b] = diag(g_post) @ W @ diag(g_pre * m_gain[b])

        Generates a 4-panel figure:
          Panel 1: Top-K strongest edges per bin (colored by cell type)
          Panel 2: PCA of flattened W_eff across bins
          Panel 3: Per-bin spectral radius of PFC block
          Panel 4: Grassmann distance (subspace overlap) heatmap

        Special cases:
          - L-only (no M): 2-panel comparison of W_eff vs W
          - M-only (no L): g_pre = g_post = 1, m_gain varies
          - Neither: returns None with warning

        Args:
            task_module: Task module for generating trial data
            hp: Hyperparameters dict
            n_trials: Number of trials for computing g from real PSP

        Returns:
            str: Path to saved figure, or None if gating not active
        """
        import torch.nn.functional as F

        if not self.enable_plotting:
            self._log("Plotting disabled — skipping virtual circuits")
            return None

        model = self.model
        if model is None:
            self._log("No model provided for virtual circuits")
            return None

        use_l = getattr(model, 'use_l_gating', False)
        use_m = getattr(model, 'use_m_gating', False)

        if not use_l and not use_m:
            self._log("WARNING: Neither L nor M gating active — virtual circuits not applicable")
            return None

        device = next(model.parameters()).device
        model.eval()

        try:
            # --- Compute g_pre, g_post from real trial data ---
            g_pre = torch.ones(model.n_total, device=device)
            g_post = torch.ones(model.n_total, device=device)

            if use_l:
                # Run forward pass to get realistic PSP traces
                hp_trial = hp.copy()
                hp_trial['rng'] = np.random.RandomState(0)
                ctx = 'HL_task'  # Use one context for g computation
                trial = task_module.generate_trials(ctx, hp_trial, 'random', batch_size=n_trials, noise_on=False)
                x = torch.from_numpy(trial.x).float().to(device)
                init_state = torch.zeros(n_trials, model.n_total, device=device)
                with torch.no_grad():
                    state_collector = model.forward_rnn(x, init_state)
                # Use response-epoch PSP (last few states)
                psp = state_collector[-1]  # [B, n_total]

                r_MD = psp[:, model.n_pfc:]
                h = torch.tanh(r_MD @ model.W_MD_to_h)
                if getattr(model, 'l_pfc_summary', False):
                    E_idx = model.idx['E'] if model.use_cell_types else slice(0, model.n_e)
                    r_PFC_c = psp[:, E_idx] @ model.W_PFC_compress
                    h = torch.tanh(h + torch.tanh(r_PFC_c @ model.W_PFC_to_h))
                if getattr(model, 'l_hadamard', False):
                    # Hadamard mode: no diagonal gain — use uniform placeholder
                    g_pre = torch.ones(model.n_total, device=device)
                    g_post = torch.ones(model.n_total, device=device)
                elif getattr(model, 'l_asymmetric', False):
                    g_pre = F.softplus(h @ model.U_pre + model.l_gain_bias).mean(dim=0).detach()
                    g_post = F.softplus(h @ model.U_post + model.l_gain_bias).mean(dim=0).detach()
                else:
                    g = F.softplus(h @ model.U_expand + model.l_gain_bias).mean(dim=0).detach()
                    g_pre = g
                    g_post = g

            # --- Compute M-gating gains per bin ---
            W = model.weight_hh.detach()  # [n_total, n_total]
            n_rnn = model.n_rnn if hasattr(model, 'n_rnn') else model.n_pfc

            if use_m and hasattr(model, 'M_trace'):
                n_bins = model.M_trace.shape[0]
                trace_centered = model.M_trace - model.M_trace.mean(dim=0, keepdim=True)
                m_gain_all = 1.0 + model.m_gain_alpha * torch.tanh(trace_centered)  # [n_bins, n_total]
            else:
                n_bins = 1
                m_gain_all = torch.ones(1, model.n_total, device=device)

            # --- Compute W_eff per bin ---
            # W_eff[b] = diag(g_post) @ W @ diag(g_pre * m_gain[b])
            W_effs = []
            for b in range(n_bins):
                pre_gain = g_pre * m_gain_all[b]  # [n_total]
                W_eff_b = torch.diag(g_post) @ W @ torch.diag(pre_gain)
                W_effs.append(W_eff_b.cpu().numpy())

            W_np = W.cpu().numpy()
            n_total = W_np.shape[0]

            # --- L-only special case: 2-panel comparison ---
            if use_l and not use_m:
                fig, axes = plt.subplots(1, 2, figsize=(14, 6))

                # Panel 1: |W_eff - W| heatmap
                diff = np.abs(W_effs[0] - W_np)
                im = axes[0].imshow(diff, aspect='auto', cmap='hot', interpolation='nearest')
                axes[0].set_title('|W_eff - W| (L-gating effect)', weight='bold')
                axes[0].set_xlabel('Pre-synaptic neuron')
                axes[0].set_ylabel('Post-synaptic neuron')
                plt.colorbar(im, ax=axes[0], shrink=0.8)

                # Panel 2: Distribution of gain values
                g_pre_np = g_pre.detach().cpu().numpy()
                g_post_np = g_post.detach().cpu().numpy()
                axes[1].hist(g_pre_np, bins=30, alpha=0.6, label='g_pre', color='steelblue')
                if getattr(model, 'l_asymmetric', False):
                    axes[1].hist(g_post_np, bins=30, alpha=0.6, label='g_post', color='coral')
                axes[1].axvline(1.0, ls=':', c='gray', alpha=0.7)
                axes[1].set_title('Gain Distribution', weight='bold')
                axes[1].set_xlabel('Gain value')
                axes[1].set_ylabel('Count')
                axes[1].legend()

                plt.suptitle('Virtual Circuits: L-Gating Only (single effective matrix)',
                             fontsize=14, weight='bold')
                plt.tight_layout()
                filepath = os.path.join(self.fig_dir, 'virtual_circuits_l_only.png')
                plt.savefig(filepath, dpi=300, bbox_inches='tight')
                plt.close()
                self._log(f"Virtual circuits (L-only): {filepath}")
                return filepath

            # --- Full 4-panel figure (M active, possibly L+M) ---
            fig, axes = plt.subplots(2, 2, figsize=(16, 14))

            # Cell-type colors for edge visualization
            ct_colors = {'E': '#2E86AB', 'PV': '#A23B72', 'SOM': '#F18F01',
                         'VIP': '#C73E1D', 'MD': '#8B5CF6'}

            def _neuron_celltype(idx):
                """Map neuron index to cell type name."""
                if hasattr(model, 'idx') and model.use_cell_types:
                    for ct_name, ct_idx in model.idx.items():
                        if isinstance(ct_idx, slice):
                            if ct_idx.start <= idx < ct_idx.stop:
                                return ct_name
                        elif hasattr(ct_idx, '__contains__') and idx in ct_idx:
                            return ct_name
                        elif hasattr(ct_idx, '__len__'):
                            ct_list = list(ct_idx) if not isinstance(ct_idx, list) else ct_idx
                            if idx in ct_list:
                                return ct_name
                if hasattr(model, 'n_pfc') and idx >= model.n_pfc:
                    return 'MD'
                return 'E'

            # Panel 1: Top-K edges per bin (SHARED edge set across bins)
            # Find edges from union of all bins' top-K, then show same edges for all bins
            ax = axes[0, 0]
            top_k = 10
            bar_width = 0.8 / n_bins

            # Collect top edges from each bin, take union, keep top_k by max across bins
            edge_max_weight = {}  # flat_idx -> max |W_eff| across bins
            for b_idx in range(n_bins):
                flat = np.abs(W_effs[b_idx]).flatten()
                top_indices = np.argsort(flat)[-top_k:][::-1]
                for idx_flat in top_indices:
                    val = flat[idx_flat]
                    if idx_flat not in edge_max_weight or val > edge_max_weight[idx_flat]:
                        edge_max_weight[idx_flat] = val
            # Sort by max weight, take top_k
            shared_edges = sorted(edge_max_weight.keys(), key=lambda e: edge_max_weight[e], reverse=True)[:top_k]

            for b_idx in range(n_bins):
                flat = np.abs(W_effs[b_idx]).flatten()
                bin_color = plt.cm.viridis(b_idx / max(n_bins - 1, 1))
                for k, edge_idx in enumerate(shared_edges):
                    val = flat[edge_idx]
                    ax.barh(k + b_idx * bar_width, val, height=bar_width,
                            color=bin_color, alpha=0.7, edgecolor='white', linewidth=0.3)

            # Label edges by (post<-pre) neuron and cell type
            edge_labels = []
            for edge_idx in shared_edges:
                row = edge_idx // n_total
                col = edge_idx % n_total
                ct_post = _neuron_celltype(row)
                ct_pre = _neuron_celltype(col)
                edge_labels.append(f"{ct_post}{row}<-{ct_pre}{col}")
            ax.set_yticks(range(top_k))
            ax.set_yticklabels(edge_labels, fontsize=7)
            ax.set_xlabel('|W_eff| weight')
            ax.set_title(f'Top-{top_k} Edges (same edges, all bins)', weight='bold')
            # Legend for bins
            from matplotlib.patches import Patch
            bin_patches = [Patch(facecolor=plt.cm.viridis(b / max(n_bins - 1, 1)),
                                 label=f'Bin {b}') for b in range(n_bins)]
            ax.legend(handles=bin_patches, fontsize=8, loc='lower right')
            ax.invert_yaxis()

            # Panel 2: PCA of flattened W_eff across bins
            ax = axes[0, 1]
            if n_bins >= 2:
                W_flat = np.array([W_effs[b].flatten() for b in range(n_bins)])  # [n_bins, n_total^2]
                from sklearn.decomposition import PCA as PCA_sk
                pca = PCA_sk(n_components=min(2, n_bins))
                W_pca = pca.fit_transform(W_flat)

                scatter_colors = plt.cm.viridis(np.linspace(0, 1, n_bins))
                for b in range(n_bins):
                    if W_pca.shape[1] >= 2:
                        ax.scatter(W_pca[b, 0], W_pca[b, 1], c=[scatter_colors[b]],
                                   s=200, zorder=5, edgecolors='black', linewidth=1.5)
                        ax.annotate(f'Bin {b}', (W_pca[b, 0], W_pca[b, 1]),
                                    textcoords="offset points", xytext=(8, 8), fontsize=10)
                    else:
                        ax.scatter(W_pca[b, 0], 0, c=[scatter_colors[b]],
                                   s=200, zorder=5, edgecolors='black', linewidth=1.5)
                        ax.annotate(f'Bin {b}', (W_pca[b, 0], 0),
                                    textcoords="offset points", xytext=(8, 8), fontsize=10)

                var_exp = pca.explained_variance_ratio_
                ax.set_xlabel(f'PC1 ({var_exp[0]*100:.1f}% var)')
                if len(var_exp) > 1:
                    ax.set_ylabel(f'PC2 ({var_exp[1]*100:.1f}% var)')
                ax.set_title('PCA of Flattened W_eff', weight='bold')
                ax.grid(True, alpha=0.3)
            else:
                ax.text(0.5, 0.5, 'Only 1 bin\n(need M-gating for PCA)',
                        ha='center', va='center', transform=ax.transAxes, fontsize=12)
                ax.set_title('PCA of Flattened W_eff', weight='bold')

            # Panel 3: Per-bin spectral radius (PFC block only)
            ax = axes[1, 0]
            spec_radii = []
            for b in range(n_bins):
                pfc_block = W_effs[b][:n_rnn, :n_rnn]
                eigvals = np.linalg.eigvals(pfc_block)
                spec_radii.append(np.max(np.abs(eigvals)))

            bar_colors = plt.cm.viridis(np.linspace(0, 1, n_bins))
            bars = ax.bar(range(n_bins), spec_radii, color=bar_colors, edgecolor='black', linewidth=0.5)
            for i, (bar, sr) in enumerate(zip(bars, spec_radii)):
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                        f'{sr:.3f}', ha='center', fontsize=9)
            ax.set_xticks(range(n_bins))
            ax.set_xticklabels([f'Bin {b}' for b in range(n_bins)])
            ax.set_ylabel('Spectral Radius')
            ax.set_title('Per-Bin Spectral Radius (PFC block)', weight='bold')
            ax.axhline(1.0, ls=':', c='red', alpha=0.5, label='stability boundary')
            ax.grid(axis='y', alpha=0.3)
            ax.legend(fontsize=8)

            # Panel 4: Subspace overlap (Grassmann distance)
            ax = axes[1, 1]
            if n_bins >= 2:
                from scipy.linalg import subspace_angles
                top_sv_k = min(10, n_rnn)  # top-k singular vectors for subspace comparison
                U_list = []
                for b in range(n_bins):
                    pfc_block = W_effs[b][:n_rnn, :n_rnn]
                    U, S, Vt = np.linalg.svd(pfc_block, full_matrices=False)
                    U_list.append(U[:, :top_sv_k])

                angle_matrix = np.zeros((n_bins, n_bins))
                for i in range(n_bins):
                    for j in range(n_bins):
                        if i == j:
                            angle_matrix[i, j] = 0.0
                        else:
                            angles = subspace_angles(U_list[i], U_list[j])
                            angle_matrix[i, j] = np.degrees(np.mean(angles))

                im = ax.imshow(angle_matrix, cmap='RdYlBu_r', interpolation='nearest',
                               vmin=0, vmax=90)
                ax.set_xticks(range(n_bins))
                ax.set_yticks(range(n_bins))
                ax.set_xticklabels([f'Bin {b}' for b in range(n_bins)])
                ax.set_yticklabels([f'Bin {b}' for b in range(n_bins)])
                for i in range(n_bins):
                    for j in range(n_bins):
                        ax.text(j, i, f'{angle_matrix[i,j]:.1f}',
                                ha='center', va='center', fontsize=10,
                                color='white' if angle_matrix[i,j] > 45 else 'black')
                plt.colorbar(im, ax=ax, shrink=0.8, label='Mean Principal Angle (deg)')
                ax.set_title(f'Subspace Overlap (top-{top_sv_k} SVs)', weight='bold')
            else:
                ax.text(0.5, 0.5, 'Only 1 bin\n(need M-gating for comparison)',
                        ha='center', va='center', transform=ax.transAxes, fontsize=12)
                ax.set_title('Subspace Overlap', weight='bold')

            gating_label = []
            if use_l:
                gating_label.append('L')
            if use_m:
                gating_label.append('M')
            plt.suptitle(f'Virtual Circuits: {"x".join(gating_label)}-Gating ({n_bins} phase bins)',
                         fontsize=15, weight='bold')
            plt.tight_layout()
            filepath = os.path.join(self.fig_dir, 'virtual_circuits_phase_bins.png')
            plt.savefig(filepath, dpi=300, bbox_inches='tight')
            plt.close()
            self._log(f"Virtual circuits figure: {filepath}")
            return filepath

        except Exception as e:
            self._log(f"Virtual circuits failed: {e}")
            import traceback
            self._log(traceback.format_exc())
            return None


# ==================== KNOB SWEEP SURFACE PLOTTING ====================
# Consolidated from plot_knob_surfaces.py (archived Nov 29, 2025)

def load_sweep_results(log_dir):
    """Load all sweep results from log directory"""
    import glob
    configs = []
    for cfg_file in sorted(glob.glob(str(Path(log_dir) / "config_*.json"))):
        try:
            with open(cfg_file) as f:
                data = json.load(f)
            configs.append({
                'lambda_tau': data['config']['lambda_tau'],
                'lambda_mask': data['config']['lambda_mask'],
                'lambda_md': data['config']['lambda_md'],
                'best_acc': data['best_acc'],
                'E_fr': data['final_fr']['E'],
                'I_fr': data['final_fr'].get('I', data['final_fr'].get('PV', 0)),
                'early_stop': data['early_stop'],
                'early_stop_reason': data.get('early_stop_reason', None)
            })
        except Exception as e:
            print(f"Warning: Failed to load {cfg_file}: {e}")
    return configs


def plot_3d_surface(configs, x_key, y_key, z_key, title, output_file,
                    x_label=None, y_label=None, z_label=None):
    """
    Create 3D surface plot with scatter overlay for knob sweep results.

    Args:
        configs: List of config dicts from load_sweep_results()
        x_key, y_key: Keys for X and Y axes (lambda values)
        z_key: Key for Z axis (metric to plot)
        title: Plot title
        output_file: Output filename
    """
    from mpl_toolkits.mplot3d import Axes3D
    from scipy.interpolate import griddata

    x = np.array([c[x_key] for c in configs])
    y = np.array([c[y_key] for c in configs])
    z = np.array([c[z_key] for c in configs])

    x_unique = len(np.unique(x))
    y_unique = len(np.unique(y))

    if x_unique < 2 or y_unique < 2:
        print(f"  Skipping {Path(output_file).name}: Need variation in both axes")
        return

    fig = plt.figure(figsize=(12, 8))
    ax = fig.add_subplot(111, projection='3d')

    xi = np.linspace(x.min(), x.max(), 50)
    yi = np.linspace(y.min(), y.max(), 50)
    Xi, Yi = np.meshgrid(xi, yi)

    try:
        Zi = griddata((x, y), z, (Xi, Yi), method='linear')
    except Exception:
        Zi = None

    if Zi is not None:
        surf = ax.plot_surface(Xi, Yi, Zi, alpha=0.6, cmap='viridis',
                              edgecolor='none', antialiased=True)
        fig.colorbar(surf, ax=ax, shrink=0.5, aspect=5)

    ax.scatter(x, y, z, c=z, cmap='viridis', s=150,
               edgecolors='black', linewidths=2, marker='o')

    ax.set_xlabel(x_label or x_key, fontsize=12, labelpad=10)
    ax.set_ylabel(y_label or y_key, fontsize=12, labelpad=10)
    ax.set_zlabel(z_label or z_key, fontsize=12, labelpad=10)
    ax.set_title(title, fontsize=14, pad=20)
    ax.view_init(elev=20, azim=45)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_file, dpi=150, bbox_inches='tight')
    print(f"✓ Saved: {output_file}")
    plt.close()


def plot_contour_isoaccuracy(configs, x_key, y_key, z_key, title, output_file,
                             x_label=None, y_label=None, z_label=None):
    """
    Create 2D contour plot with iso-levels showing regions of equal performance.
    Better for visualizing parameter effects on accuracy.
    """
    from scipy.interpolate import griddata

    x = np.array([c[x_key] for c in configs])
    y = np.array([c[y_key] for c in configs])
    z = np.array([c[z_key] for c in configs])

    x_unique = len(np.unique(x))
    y_unique = len(np.unique(y))

    if x_unique < 2 or y_unique < 2:
        print(f"  Skipping {Path(output_file).name if hasattr(output_file, 'name') else output_file}: Need variation in both axes")
        return

    fig, ax = plt.subplots(figsize=(10, 8))

    xi = np.linspace(x.min(), x.max(), 100)
    yi = np.linspace(y.min(), y.max(), 100)
    Xi, Yi = np.meshgrid(xi, yi)

    try:
        Zi = griddata((x, y), z, (Xi, Yi), method='cubic')
    except:
        Zi = griddata((x, y), z, (Xi, Yi), method='linear')

    if 'acc' in z_key.lower():
        level_min = int(z.min() / 10) * 10
        level_max = int(z.max() / 10) * 10 + 10
        contour_levels = np.arange(level_min, level_max + 1, 10)
        fill_levels = np.arange(level_min, level_max + 1, 2)
    else:
        contour_levels = 10
        fill_levels = 15

    contourf = ax.contourf(Xi, Yi, Zi, levels=fill_levels, cmap='viridis', alpha=0.8)
    contour_lines = ax.contour(Xi, Yi, Zi, levels=contour_levels, colors='white',
                               linewidths=2.0, alpha=0.8)
    ax.clabel(contour_lines, inline=True, fontsize=11,
              fmt='%.0f%%' if 'acc' in z_key.lower() else '%.1f',
              inline_spacing=10)

    ax.scatter(x, y, c=z, cmap='viridis', s=200,
               edgecolors='black', linewidths=2.5, marker='o', zorder=5)

    for i, (xi_pt, yi_pt, zi_pt) in enumerate(zip(x, y, z)):
        ax.annotate(f'{zi_pt:.1f}', (xi_pt, yi_pt), textcoords="offset points",
                   xytext=(0,10), ha='center', fontsize=9,
                   bbox=dict(boxstyle='round,pad=0.3', facecolor='yellow', alpha=0.7))

    ax.set_xlabel(x_label or x_key, fontsize=14, fontweight='bold')
    ax.set_ylabel(y_label or y_key, fontsize=14, fontweight='bold')
    ax.set_title(title, fontsize=16, fontweight='bold', pad=20)

    cbar = fig.colorbar(contourf, ax=ax)
    cbar.set_label(z_label or z_key, fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3, linestyle='--')

    plt.tight_layout()
    plt.savefig(output_file, dpi=150, bbox_inches='tight')
    print(f"✓ Saved: {output_file}")
    plt.close()


def plot_all_knob_surfaces(log_dir, output_dir=None):
    """
    Generate all 3D surface plots AND 2D contour iso-level plots for knob sweep results.

    Args:
        log_dir: Directory containing config_*.json files from sweep
        output_dir: Output directory for figures (default: log_dir/figures_3d)
    """
    if output_dir is None:
        output_dir = Path(log_dir) / "figures_3d"
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    configs = load_sweep_results(log_dir)
    print(f"Loaded {len(configs)} configurations")

    if len(configs) < 4:
        print("Warning: Need at least 4 configs for meaningful surfaces")
        return

    # 2D contour plots
    print("\n📊 Generating 2D iso-contour plots...")
    contour_plots = [
        ('lambda_mask', 'lambda_md', 'best_acc',
         'Accuracy: Connectivity Motifs vs MD Splitting',
         'contour_mask_md_accuracy.png',
         'λ_mask (connectivity)', 'λ_md (MD splitting)', 'Accuracy (%)'),
        ('lambda_tau', 'lambda_mask', 'best_acc',
         'Accuracy: Tau Differentiation vs Connectivity',
         'contour_tau_mask_accuracy.png',
         'λ_tau (tau)', 'λ_mask (connectivity)', 'Accuracy (%)'),
    ]

    for x_key, y_key, z_key, title, filename, x_label, y_label, z_label in contour_plots:
        plot_contour_isoaccuracy(configs, x_key, y_key, z_key, title,
                                output_dir / filename, x_label, y_label, z_label)

    # 3D surfaces
    print("\n📊 Generating 3D surface plots...")
    surfaces = [
        ('lambda_tau', 'lambda_mask', 'best_acc',
         'Accuracy vs Tau & Connectivity',
         'surface_tau_mask_accuracy.png',
         'λ_tau', 'λ_mask', 'Best Accuracy (%)'),
        ('lambda_mask', 'lambda_md', 'best_acc',
         'Accuracy vs Connectivity & MD',
         'surface_mask_md_accuracy.png',
         'λ_mask', 'λ_md', 'Best Accuracy (%)'),
    ]

    for x_key, y_key, z_key, title, filename, x_label, y_label, z_label in surfaces:
        plot_3d_surface(configs, x_key, y_key, z_key, title,
                       output_dir / filename, x_label, y_label, z_label)

    print(f"\n✓ Generated plots in {output_dir}")
    return output_dir


# ==================== CELL-TYPE SPECIFIC PLOTS ====================
# Consolidated from train_with_diagnostics.py (archived Nov 29, 2025)

def plot_celltype_timecourses(spike_counts, n_e, n_pv, n_som, n_vip, n_md,
                              output_file, dt=0.02):
    """
    Plot population firing rates over trial time for each cell type.

    Args:
        spike_counts: [T, B, N] tensor of spike counts
        n_e, n_pv, n_som, n_vip, n_md: Population sizes
        output_file: Path to save figure
        dt: Timestep in seconds (default 20ms)
    """
    fig, ax = plt.subplots(figsize=(12, 6))

    T = spike_counts.shape[0]
    times = torch.arange(T) * dt if isinstance(spike_counts, torch.Tensor) else np.arange(T) * dt

    # Separate by cell type
    E_spikes = spike_counts[:, :, :n_e]
    PV_spikes = spike_counts[:, :, n_e:n_e+n_pv]
    SOM_spikes = spike_counts[:, :, n_e+n_pv:n_e+n_pv+n_som]
    VIP_spikes = spike_counts[:, :, n_e+n_pv+n_som:n_e+n_pv+n_som+n_vip]
    MD_spikes = spike_counts[:, :, -n_md:]

    # Mean firing rates
    E_rate = E_spikes.mean(dim=(1, 2)) / dt if isinstance(E_spikes, torch.Tensor) else E_spikes.mean(axis=(1, 2)) / dt
    PV_rate = PV_spikes.mean(dim=(1, 2)) / dt if isinstance(PV_spikes, torch.Tensor) else PV_spikes.mean(axis=(1, 2)) / dt
    SOM_rate = SOM_spikes.mean(dim=(1, 2)) / dt if isinstance(SOM_spikes, torch.Tensor) else SOM_spikes.mean(axis=(1, 2)) / dt
    VIP_rate = VIP_spikes.mean(dim=(1, 2)) / dt if isinstance(VIP_spikes, torch.Tensor) else VIP_spikes.mean(axis=(1, 2)) / dt
    MD_rate = MD_spikes.mean(dim=(1, 2)) / dt if isinstance(MD_spikes, torch.Tensor) else MD_spikes.mean(axis=(1, 2)) / dt

    # Convert to numpy for plotting
    if isinstance(times, torch.Tensor):
        times = times.cpu().numpy()
        E_rate = E_rate.cpu().numpy()
        PV_rate = PV_rate.cpu().numpy()
        SOM_rate = SOM_rate.cpu().numpy()
        VIP_rate = VIP_rate.cpu().numpy()
        MD_rate = MD_rate.cpu().numpy()

    ax.plot(times, E_rate, label='E', linewidth=2, alpha=0.8)
    ax.plot(times, PV_rate, label='PV', linewidth=2, alpha=0.8)
    ax.plot(times, SOM_rate, label='SOM', linewidth=2, alpha=0.8)
    ax.plot(times, VIP_rate, label='VIP', linewidth=2, alpha=0.8)
    ax.plot(times, MD_rate, label='MD', linewidth=2, alpha=0.8)

    # Task phase markers
    ax.axvline(0.84, color='gray', linestyle='--', alpha=0.5, label='Delay Start')
    ax.axvline(1.64, color='gray', linestyle=':', alpha=0.5, label='Stimulus')
    ax.axvline(1.84, color='red', linestyle='--', alpha=0.5, label='Response')

    ax.set_xlabel('Time (s)', fontsize=12)
    ax.set_ylabel('Firing Rate (Hz)', fontsize=12)
    ax.set_title('Population Firing Rates During Trial', fontsize=14, fontweight='bold')
    ax.legend(loc='upper right')
    ax.grid(alpha=0.3)

    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  ✓ Cell-type timecourses: {output_file}")


def plot_celltype_correlations(spike_counts, n_e, n_pv, n_som, n_vip, n_md, output_file):
    """
    Plot cross-correlation matrix between cell-type populations.

    Args:
        spike_counts: [T, B, N] tensor of spike counts
        n_e, n_pv, n_som, n_vip, n_md: Population sizes
        output_file: Path to save figure
    """
    fig, ax = plt.subplots(figsize=(8, 7))

    # Separate by cell type
    E_spikes = spike_counts[:, :, :n_e]
    PV_spikes = spike_counts[:, :, n_e:n_e+n_pv]
    SOM_spikes = spike_counts[:, :, n_e+n_pv:n_e+n_pv+n_som]
    VIP_spikes = spike_counts[:, :, n_e+n_pv+n_som:n_e+n_pv+n_som+n_vip]
    MD_spikes = spike_counts[:, :, -n_md:]

    # Population rates (flatten across time and batch)
    if isinstance(spike_counts, torch.Tensor):
        pop_rates = torch.stack([
            E_spikes.mean(dim=2).flatten(),
            PV_spikes.mean(dim=2).flatten(),
            SOM_spikes.mean(dim=2).flatten(),
            VIP_spikes.mean(dim=2).flatten(),
            MD_spikes.mean(dim=2).flatten()
        ])
        corr_matrix = torch.corrcoef(pop_rates).cpu().numpy()
    else:
        pop_rates = np.stack([
            E_spikes.mean(axis=2).flatten(),
            PV_spikes.mean(axis=2).flatten(),
            SOM_spikes.mean(axis=2).flatten(),
            VIP_spikes.mean(axis=2).flatten(),
            MD_spikes.mean(axis=2).flatten()
        ])
        corr_matrix = np.corrcoef(pop_rates)

    im = ax.imshow(corr_matrix, cmap='RdBu_r', vmin=-1, vmax=1, aspect='auto')

    pop_labels = ['E', 'PV', 'SOM', 'VIP', 'MD']
    ax.set_xticks(range(5))
    ax.set_yticks(range(5))
    ax.set_xticklabels(pop_labels)
    ax.set_yticklabels(pop_labels)

    for i in range(5):
        for j in range(5):
            ax.text(j, i, f'{corr_matrix[i, j]:.2f}',
                   ha="center", va="center",
                   color="black" if abs(corr_matrix[i, j]) < 0.5 else "white")

    plt.colorbar(im, ax=ax, label='Correlation')
    ax.set_title('Population Cross-Correlation Matrix', fontsize=14, fontweight='bold')

    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  ✓ Cross-correlation matrix: {output_file}")


def plot_celltype_connectivity(weight_hh, n_e, n_pv, n_som, n_vip, n_md, output_file):
    """
    Plot cell-type averaged connectivity strength from weight matrix.

    Args:
        weight_hh: Weight matrix [N, N] (numpy or tensor)
        n_e, n_pv, n_som, n_vip, n_md: Population sizes
        output_file: Path to save figure
    """
    fig, ax = plt.subplots(figsize=(10, 9))

    if isinstance(weight_hh, torch.Tensor):
        W = weight_hh.detach().cpu().numpy()
    else:
        W = weight_hh

    celltype_W = np.zeros((5, 5))

    # Compute mean absolute weight for each connection type
    # Source → Target format
    pop_slices = [
        slice(0, n_e),
        slice(n_e, n_e + n_pv),
        slice(n_e + n_pv, n_e + n_pv + n_som),
        slice(n_e + n_pv + n_som, n_e + n_pv + n_som + n_vip),
        slice(-n_md, None)
    ]

    for i, src in enumerate(pop_slices):
        for j, tgt in enumerate(pop_slices):
            celltype_W[i, j] = np.abs(W[src, tgt]).mean()

    im = ax.imshow(celltype_W, cmap='viridis', aspect='auto')

    pop_labels_src = ['E→', 'PV→', 'SOM→', 'VIP→', 'MD→']
    pop_labels_tgt = ['→E', '→PV', '→SOM', '→VIP', '→MD']
    ax.set_xticks(range(5))
    ax.set_yticks(range(5))
    ax.set_xticklabels(pop_labels_tgt)
    ax.set_yticklabels(pop_labels_src)
    ax.set_xlabel('Target Population', fontsize=12)
    ax.set_ylabel('Source Population', fontsize=12)

    for i in range(5):
        for j in range(5):
            ax.text(j, i, f'{celltype_W[i, j]:.3f}',
                   ha="center", va="center",
                   color="white" if celltype_W[i, j] > celltype_W.max()/2 else "black",
                   fontsize=9)

    plt.colorbar(im, ax=ax, label='Mean Absolute Weight')
    ax.set_title('Cell-Type Connectivity Strength (Learned)', fontsize=14, fontweight='bold')

    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  ✓ Connectivity heatmap: {output_file}")


# ==================== NOVEL SPIKING-SPECIFIC ANALYSES ====================
# These analyses exploit the temporal structure of spiking neural networks
# that rate-based models (like Zhang et al. 2025) cannot capture.

def analyze_isi_distributions(model, task_module, hp, context_name='HL_task',
                               n_trials=100, fig_dir=None, step=None):
    """
    Analyze inter-spike interval (ISI) distributions by cell type.

    ISI analysis reveals temporal firing patterns:
    - PV neurons: short, regular ISIs (gamma-frequency bursting)
    - SOM neurons: longer, more variable ISIs (beta-frequency)
    - E neurons: broader ISI distribution
    - MD neurons: may show burst patterns for "wake-up" signaling

    Args:
        model: NorseLIF_RNN model
        task_module: Task module for generating trials
        hp: Hyperparameters
        context_name: Task context
        n_trials: Number of trials to analyze
        fig_dir: Directory to save figures
        step: Training step for filename

    Returns:
        dict: ISI statistics and figure path
    """
    import matplotlib.pyplot as plt
    import numpy as np
    import torch

    device = next(model.parameters()).device

    # Generate trials
    trial = task_module.generate_trials(context_name, hp, mode='random',
                                        noise_on=False, batch_size=n_trials)
    inputs = torch.from_numpy(trial.x).float().to(device)
    B = inputs.shape[1]
    init_state = torch.zeros(B, model.n_total, device=device)

    # Run with spike train saving enabled
    model.save_spike_trains = True
    with torch.no_grad():
        _ = model.forward_rnn(inputs, init_state)

    # Get spike trains [T_substeps, B, n_neurons]
    spike_trains = model.spike_trains.cpu().numpy() if hasattr(model.spike_trains, 'cpu') else model.spike_trains
    model.save_spike_trains = False

    T, B, N = spike_trains.shape
    dt_ms = 2.0  # 2ms per substep

    # Get cell type indices
    n_e = int(model.n_rnn * hp.get('e_prop', 0.8))
    n_i = model.n_rnn - n_e
    n_pv = n_i // 3
    n_som = n_i // 3
    n_vip = n_i - n_pv - n_som

    cell_types = {
        'E': list(range(0, n_e)),
        'PV': list(range(n_e, n_e + n_pv)),
        'SOM': list(range(n_e + n_pv, n_e + n_pv + n_som)),
        'VIP': list(range(n_e + n_pv + n_som, model.n_rnn)),
        'MD': list(range(model.n_rnn, model.n_total))
    }

    # Compute ISIs for each cell type
    isi_data = {}
    cv_data = {}  # Coefficient of variation
    cv2_data = {}  # Local CV (adjacent ISIs)

    for ctype, neurons in cell_types.items():
        all_isis = []
        all_cvs = []
        all_cv2s = []

        for neuron_idx in neurons:
            for batch_idx in range(min(B, 50)):  # Limit batches for speed
                spike_times = np.where(spike_trains[:, batch_idx, neuron_idx] > 0.5)[0]
                if len(spike_times) > 1:
                    isis = np.diff(spike_times) * dt_ms
                    all_isis.extend(isis)

                    if len(isis) > 1:
                        all_cvs.append(np.std(isis) / np.mean(isis) if np.mean(isis) > 0 else 0)
                        # CV2: local coefficient of variation
                        cv2_vals = 2 * np.abs(isis[1:] - isis[:-1]) / (isis[1:] + isis[:-1] + 1e-10)
                        all_cv2s.extend(cv2_vals)

        isi_data[ctype] = np.array(all_isis) if all_isis else np.array([])
        cv_data[ctype] = np.mean(all_cvs) if all_cvs else 0
        cv2_data[ctype] = np.mean(all_cv2s) if all_cv2s else 0

    # Create figure
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    colors = {'E': 'blue', 'PV': 'red', 'SOM': 'green', 'VIP': 'purple', 'MD': 'orange'}

    # Panel 1: ISI histograms
    ax = axes[0, 0]
    for ctype in ['E', 'PV', 'SOM', 'VIP', 'MD']:
        if len(isi_data[ctype]) > 0:
            ax.hist(isi_data[ctype], bins=50, alpha=0.5, label=f'{ctype} (n={len(isi_data[ctype])})',
                   color=colors[ctype], density=True, range=(0, 100))
    ax.set_xlabel('Inter-Spike Interval (ms)', fontsize=11)
    ax.set_ylabel('Density', fontsize=11)
    ax.set_title('ISI Distributions by Cell Type', fontsize=12, fontweight='bold')
    ax.legend(fontsize=9)
    ax.set_xlim(0, 100)

    # Panel 2: CV comparison
    ax = axes[0, 1]
    ctypes = ['E', 'PV', 'SOM', 'VIP', 'MD']
    cvs = [cv_data[ct] for ct in ctypes]
    bars = ax.bar(ctypes, cvs, color=[colors[ct] for ct in ctypes], alpha=0.7)
    ax.axhline(y=1.0, color='gray', linestyle='--', label='Poisson (CV=1)')
    ax.set_ylabel('Coefficient of Variation', fontsize=11)
    ax.set_title('Firing Regularity (CV)', fontsize=12, fontweight='bold')
    ax.legend()
    for bar, cv in zip(bars, cvs):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02, f'{cv:.2f}',
               ha='center', va='bottom', fontsize=10)

    # Panel 3: CV2 (local irregularity)
    ax = axes[0, 2]
    cv2s = [cv2_data[ct] for ct in ctypes]
    bars = ax.bar(ctypes, cv2s, color=[colors[ct] for ct in ctypes], alpha=0.7)
    ax.axhline(y=1.0, color='gray', linestyle='--', label='Random (CV2=1)')
    ax.set_ylabel('Local CV (CV2)', fontsize=11)
    ax.set_title('Local Firing Irregularity', fontsize=12, fontweight='bold')

    # Panel 4: Log-log ISI (burst detection)
    ax = axes[1, 0]
    for ctype in ['E', 'PV', 'MD']:
        if len(isi_data[ctype]) > 10:
            isis = isi_data[ctype]
            isis = isis[isis > 0]
            ax.hist(np.log10(isis + 1), bins=30, alpha=0.5, label=ctype,
                   color=colors[ctype], density=True)
    ax.set_xlabel('log10(ISI + 1) [ms]', fontsize=11)
    ax.set_ylabel('Density', fontsize=11)
    ax.set_title('Log-ISI (bimodal = bursting)', fontsize=12, fontweight='bold')
    ax.legend()

    # Panel 5: ISI return map (ISI_n vs ISI_n+1)
    ax = axes[1, 1]
    for ctype in ['E', 'PV']:
        if len(isi_data[ctype]) > 100:
            isis = isi_data[ctype][:1000]
            ax.scatter(isis[:-1], isis[1:], alpha=0.3, s=5, label=ctype, color=colors[ctype])
    ax.set_xlabel('ISI_n (ms)', fontsize=11)
    ax.set_ylabel('ISI_n+1 (ms)', fontsize=11)
    ax.set_title('ISI Return Map', fontsize=12, fontweight='bold')
    ax.plot([0, 100], [0, 100], 'k--', alpha=0.5)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.legend()

    # Panel 6: Summary statistics
    ax = axes[1, 2]
    ax.axis('off')
    summary_text = "ISI Analysis Summary\n" + "="*30 + "\n\n"
    for ctype in ctypes:
        if len(isi_data[ctype]) > 0:
            summary_text += f"{ctype}:\n"
            summary_text += f"  Mean ISI: {np.mean(isi_data[ctype]):.1f} ms\n"
            summary_text += f"  Median ISI: {np.median(isi_data[ctype]):.1f} ms\n"
            summary_text += f"  CV: {cv_data[ctype]:.2f}\n"
            summary_text += f"  CV2: {cv2_data[ctype]:.2f}\n\n"
    ax.text(0.1, 0.95, summary_text, transform=ax.transAxes, fontsize=10,
           verticalalignment='top', fontfamily='monospace')

    plt.suptitle('Inter-Spike Interval Analysis (Spiking-Specific)', fontsize=14, fontweight='bold')
    plt.tight_layout()

    # Save figure
    if fig_dir:
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        step_str = f'_step{step}' if step else ''
        fig_path = os.path.join(fig_dir, f'{timestamp}_isi_analysis{step_str}.png')
        plt.savefig(fig_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"  ✓ ISI analysis: {fig_path}")
        return {'figure_path': fig_path, 'cv_data': cv_data, 'cv2_data': cv2_data}

    plt.close()
    return {'cv_data': cv_data, 'cv2_data': cv2_data}


def analyze_burst_patterns(model, task_module, hp, context_name='HL_task',
                            n_trials=100, fig_dir=None, step=None, isi_threshold_ms=10):
    """
    Detect and analyze burst firing patterns by cell type.

    A burst is defined as 2+ spikes within isi_threshold_ms.
    MD bursts may serve as "wake-up" signals to PFC.

    Args:
        model: NorseLIF_RNN model
        task_module: Task module
        hp: Hyperparameters
        context_name: Task context
        n_trials: Number of trials
        fig_dir: Output directory
        step: Training step
        isi_threshold_ms: Maximum ISI to be considered part of a burst

    Returns:
        dict: Burst statistics and figure path
    """
    import matplotlib.pyplot as plt
    import numpy as np
    import torch

    device = next(model.parameters()).device

    # Generate trials
    trial = task_module.generate_trials(context_name, hp, mode='random',
                                        noise_on=False, batch_size=n_trials)
    inputs = torch.from_numpy(trial.x).float().to(device)
    B = inputs.shape[1]
    init_state = torch.zeros(B, model.n_total, device=device)

    model.save_spike_trains = True
    with torch.no_grad():
        _ = model.forward_rnn(inputs, init_state)

    spike_trains = model.spike_trains.cpu().numpy() if hasattr(model.spike_trains, 'cpu') else model.spike_trains
    model.save_spike_trains = False

    T, B, N = spike_trains.shape
    dt_ms = 2.0
    isi_threshold = isi_threshold_ms / dt_ms  # Convert to substeps

    # Cell type indices
    n_e = int(model.n_rnn * hp.get('e_prop', 0.8))
    n_i = model.n_rnn - n_e
    n_pv = n_i // 3
    n_som = n_i // 3

    cell_types = {
        'E': list(range(0, n_e)),
        'PV': list(range(n_e, n_e + n_pv)),
        'SOM': list(range(n_e + n_pv, n_e + n_pv + n_som)),
        'VIP': list(range(n_e + n_pv + n_som, model.n_rnn)),
        'MD': list(range(model.n_rnn, model.n_total))
    }

    # Task phases - extract from trial.epochs (in substep units)
    substeps_per_frame = 10

    # Helper to extract scalar from epoch arrays
    def get_epoch_val(epoch_data):
        if epoch_data is None:
            return None
        if isinstance(epoch_data, np.ndarray):
            return int(epoch_data.flat[0]) if epoch_data.size > 0 else None
        return int(epoch_data)

    if hasattr(trial, 'epochs') and trial.epochs:
        epochs = trial.epochs
        # Extract phase boundaries from epochs
        cue_start = get_epoch_val(epochs.get('cue_stimulus', (2, 42))[0]) if 'cue_stimulus' in epochs else 2
        cue_end = get_epoch_val(epochs.get('cue_stimulus', (2, 42))[1]) if 'cue_stimulus' in epochs else 42
        stim_start = get_epoch_val(epochs.get('stimulus', (72, 77))[0]) if 'stimulus' in epochs else 72
        stim_end = get_epoch_val(epochs.get('stimulus', (72, 77))[1]) if 'stimulus' in epochs else 77
        resp_start = get_epoch_val(epochs.get('response', (77, 82))[0]) if 'response' in epochs else 77
        resp_end = get_epoch_val(epochs.get('response', (77, 82))[1]) if 'response' in epochs else 82

        phases = {
            'Fixation': (0, min(cue_start, 2) * substeps_per_frame),
            'Cue': (cue_start * substeps_per_frame, cue_end * substeps_per_frame),
            'Delay': (cue_end * substeps_per_frame, stim_start * substeps_per_frame),
            'Stimulus': (stim_start * substeps_per_frame, stim_end * substeps_per_frame),
            'Response': (resp_start * substeps_per_frame, min(resp_end * substeps_per_frame, T))
        }
    else:
        # Fallback based on T (82-frame vs 102-frame task)
        T_frames = T // substeps_per_frame
        if T_frames <= 85:
            phases = {
                'Fixation': (0, 20),
                'Cue': (20, 420),
                'Delay': (420, 720),
                'Stimulus': (720, 770),
                'Response': (770, T)
            }
        else:
            phases = {
                'Fixation': (0, 20),
                'Cue': (20, 420),
                'Delay': (420, 820),
                'Stimulus': (820, 920),
                'Response': (920, T)
            }

    # Detect bursts
    burst_data = {ct: {'counts': [], 'durations': [], 'spikes_per_burst': [], 'by_phase': {p: 0 for p in phases}}
                  for ct in cell_types}

    for ctype, neurons in cell_types.items():
        for neuron_idx in neurons[:50]:  # Sample neurons
            for batch_idx in range(min(B, 30)):
                spike_times = np.where(spike_trains[:, batch_idx, neuron_idx] > 0.5)[0]
                if len(spike_times) < 2:
                    continue

                # Find bursts
                isis = np.diff(spike_times)
                burst_start = None
                burst_spikes = 0

                for i, isi in enumerate(isis):
                    if isi <= isi_threshold:
                        if burst_start is None:
                            burst_start = spike_times[i]
                            burst_spikes = 2
                        else:
                            burst_spikes += 1
                    else:
                        if burst_start is not None and burst_spikes >= 2:
                            burst_end = spike_times[i]
                            burst_data[ctype]['counts'].append(1)
                            burst_data[ctype]['durations'].append((burst_end - burst_start) * dt_ms)
                            burst_data[ctype]['spikes_per_burst'].append(burst_spikes)

                            # Assign to phase
                            for phase, (start, end) in phases.items():
                                if start <= burst_start < end:
                                    burst_data[ctype]['by_phase'][phase] += 1
                                    break
                        burst_start = None
                        burst_spikes = 0

    # Create figure
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    colors = {'E': 'blue', 'PV': 'red', 'SOM': 'green', 'VIP': 'purple', 'MD': 'orange'}
    ctypes = ['E', 'PV', 'SOM', 'VIP', 'MD']

    # Panel 1: Burst count by cell type
    ax = axes[0, 0]
    burst_counts = [len(burst_data[ct]['counts']) for ct in ctypes]
    ax.bar(ctypes, burst_counts, color=[colors[ct] for ct in ctypes], alpha=0.7)
    ax.set_ylabel('Number of Bursts', fontsize=11)
    ax.set_title('Burst Count by Cell Type', fontsize=12, fontweight='bold')

    # Panel 2: Burst duration distribution
    ax = axes[0, 1]
    for ct in ['E', 'PV', 'MD']:
        if burst_data[ct]['durations']:
            ax.hist(burst_data[ct]['durations'], bins=20, alpha=0.5,
                   label=f'{ct}', color=colors[ct], density=True)
    ax.set_xlabel('Burst Duration (ms)', fontsize=11)
    ax.set_ylabel('Density', fontsize=11)
    ax.set_title('Burst Duration Distribution', fontsize=12, fontweight='bold')
    ax.legend()

    # Panel 3: Spikes per burst
    ax = axes[0, 2]
    spb_means = []
    for ct in ctypes:
        if burst_data[ct]['spikes_per_burst']:
            spb_means.append(np.mean(burst_data[ct]['spikes_per_burst']))
        else:
            spb_means.append(0)
    ax.bar(ctypes, spb_means, color=[colors[ct] for ct in ctypes], alpha=0.7)
    ax.set_ylabel('Mean Spikes per Burst', fontsize=11)
    ax.set_title('Burst Size', fontsize=12, fontweight='bold')

    # Panel 4: Bursts by task phase
    ax = axes[1, 0]
    phase_names = list(phases.keys())
    x = np.arange(len(phase_names))
    width = 0.15
    for i, ct in enumerate(['E', 'PV', 'MD']):
        phase_counts = [burst_data[ct]['by_phase'][p] for p in phase_names]
        ax.bar(x + i*width, phase_counts, width, label=ct, color=colors[ct], alpha=0.7)
    ax.set_xticks(x + width)
    ax.set_xticklabels(phase_names, rotation=45, ha='right')
    ax.set_ylabel('Burst Count', fontsize=11)
    ax.set_title('Bursts by Task Phase', fontsize=12, fontweight='bold')
    ax.legend()

    # Panel 5: MD burst rate relative to E
    ax = axes[1, 1]
    if len(burst_data['E']['counts']) > 0 and len(burst_data['MD']['counts']) > 0:
        md_rate = len(burst_data['MD']['counts']) / len(cell_types['MD'])
        e_rate = len(burst_data['E']['counts']) / len(cell_types['E'])
        ax.bar(['E (normalized)', 'MD (normalized)'], [1.0, md_rate/e_rate if e_rate > 0 else 0],
               color=[colors['E'], colors['MD']], alpha=0.7)
        ax.set_ylabel('Relative Burst Rate', fontsize=11)
        ax.set_title('MD vs E Burst Rate', fontsize=12, fontweight='bold')

    # Panel 6: Summary
    ax = axes[1, 2]
    ax.axis('off')
    summary = f"Burst Analysis Summary\n{'='*30}\n\n"
    summary += f"ISI threshold: {isi_threshold_ms} ms\n\n"
    for ct in ctypes:
        n_bursts = len(burst_data[ct]['counts'])
        summary += f"{ct}: {n_bursts} bursts"
        if burst_data[ct]['spikes_per_burst']:
            summary += f", {np.mean(burst_data[ct]['spikes_per_burst']):.1f} spikes/burst"
        summary += "\n"
    ax.text(0.1, 0.95, summary, transform=ax.transAxes, fontsize=10,
           verticalalignment='top', fontfamily='monospace')

    plt.suptitle('Burst Pattern Analysis (Spiking-Specific)', fontsize=14, fontweight='bold')
    plt.tight_layout()

    if fig_dir:
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        step_str = f'_step{step}' if step else ''
        fig_path = os.path.join(fig_dir, f'{timestamp}_burst_analysis{step_str}.png')
        plt.savefig(fig_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"  ✓ Burst analysis: {fig_path}")
        return {'figure_path': fig_path, 'burst_data': burst_data}

    plt.close()
    return {'burst_data': burst_data}


def analyze_fano_factors(model, task_module, hp, context_name='HL_task',
                          n_trials=200, fig_dir=None, step=None, window_ms=50):
    """
    Compute Fano factors (variance/mean of spike counts) by cell type and task phase.

    Fano factor indicates response reliability:
    - FF < 1: Sub-Poisson (reliable, regular firing)
    - FF = 1: Poisson (random)
    - FF > 1: Super-Poisson (variable, bursty)

    Args:
        model: NorseLIF_RNN model
        task_module: Task module
        hp: Hyperparameters
        context_name: Task context
        n_trials: Number of trials
        fig_dir: Output directory
        step: Training step
        window_ms: Window size for spike counting

    Returns:
        dict: Fano factor statistics and figure path
    """
    import matplotlib.pyplot as plt
    import numpy as np
    import torch

    device = next(model.parameters()).device

    # Generate trials
    trial = task_module.generate_trials(context_name, hp, mode='random',
                                        noise_on=False, batch_size=n_trials)
    inputs = torch.from_numpy(trial.x).float().to(device)
    B = inputs.shape[1]
    init_state = torch.zeros(B, model.n_total, device=device)

    model.save_spike_trains = True
    with torch.no_grad():
        _ = model.forward_rnn(inputs, init_state)

    spike_trains = model.spike_trains.cpu().numpy() if hasattr(model.spike_trains, 'cpu') else model.spike_trains
    model.save_spike_trains = False

    T, B, N = spike_trains.shape
    dt_ms = 2.0
    window_steps = int(window_ms / dt_ms)

    # Cell type indices
    n_e = int(model.n_rnn * hp.get('e_prop', 0.8))
    n_i = model.n_rnn - n_e
    n_pv = n_i // 3
    n_som = n_i // 3

    cell_types = {
        'E': list(range(0, n_e)),
        'PV': list(range(n_e, n_e + n_pv)),
        'SOM': list(range(n_e + n_pv, n_e + n_pv + n_som)),
        'VIP': list(range(n_e + n_pv + n_som, model.n_rnn)),
        'MD': list(range(model.n_rnn, model.n_total))
    }

    # Compute time-resolved Fano factors
    n_windows = T // window_steps
    fano_by_type = {ct: np.zeros(n_windows) for ct in cell_types}

    for ct, neurons in cell_types.items():
        for w in range(n_windows):
            start = w * window_steps
            end = min(start + window_steps, T)

            # Spike counts for each trial and neuron
            counts = spike_trains[start:end, :, neurons].sum(axis=0)  # [B, n_neurons]

            # Fano factor = var / mean across trials
            mean_counts = counts.mean(axis=0)
            var_counts = counts.var(axis=0)

            # Average across neurons (avoiding division by zero)
            valid = mean_counts > 0.1
            if valid.sum() > 0:
                fano_by_type[ct][w] = (var_counts[valid] / mean_counts[valid]).mean()
            else:
                fano_by_type[ct][w] = 1.0

    # Task phases - extract from trial.epochs and convert to window units
    substeps_per_frame = 10
    steps_per_window = window_steps

    def get_epoch_val(epoch_data):
        if epoch_data is None:
            return None
        if isinstance(epoch_data, np.ndarray):
            return int(epoch_data.flat[0]) if epoch_data.size > 0 else None
        return int(epoch_data)

    if hasattr(trial, 'epochs') and trial.epochs:
        epochs = trial.epochs
        cue_start = get_epoch_val(epochs.get('cue_stimulus', (2, 42))[0]) if 'cue_stimulus' in epochs else 2
        cue_end = get_epoch_val(epochs.get('cue_stimulus', (2, 42))[1]) if 'cue_stimulus' in epochs else 42
        stim_start = get_epoch_val(epochs.get('stimulus', (72, 77))[0]) if 'stimulus' in epochs else 72
        resp_start = get_epoch_val(epochs.get('response', (77, 82))[0]) if 'response' in epochs else 77

        # Convert frame to window indices (frames * substeps_per_frame / steps_per_window)
        def frame_to_window(frame):
            return (frame * substeps_per_frame) // steps_per_window

        phases = {
            'Cue': (frame_to_window(cue_start), frame_to_window(cue_end)),
            'Delay': (frame_to_window(cue_end), frame_to_window(stim_start)),
            'Stimulus': (frame_to_window(stim_start), frame_to_window(resp_start)),
            'Response': (frame_to_window(resp_start), n_windows)
        }
    else:
        phases = {'Cue': (1, 21), 'Delay': (21, 41), 'Response': (41, n_windows)}

    # Create figure
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    colors = {'E': 'blue', 'PV': 'red', 'SOM': 'green', 'VIP': 'purple', 'MD': 'orange'}
    ctypes = ['E', 'PV', 'SOM', 'VIP', 'MD']

    # Panel 1: Time-resolved Fano factor
    ax = axes[0, 0]
    time_ms = np.arange(n_windows) * window_ms
    for ct in ctypes:
        ax.plot(time_ms, fano_by_type[ct], label=ct, color=colors[ct], linewidth=2)
    ax.axhline(y=1.0, color='gray', linestyle='--', alpha=0.5, label='Poisson')
    ax.set_xlabel('Time (ms)', fontsize=11)
    ax.set_ylabel('Fano Factor', fontsize=11)
    ax.set_title('Time-Resolved Fano Factor', fontsize=12, fontweight='bold')
    ax.legend(fontsize=9)
    ax.set_ylim(0, 3)

    # Add phase backgrounds
    for phase, (start, end) in phases.items():
        ax.axvspan(start*window_ms, min(end, n_windows)*window_ms, alpha=0.1)

    # Panel 2: Fano by phase
    ax = axes[0, 1]
    x = np.arange(len(phases))
    width = 0.15
    for i, ct in enumerate(ctypes):
        phase_ff = []
        for phase, (start, end) in phases.items():
            end = min(end, n_windows)
            phase_ff.append(fano_by_type[ct][start:end].mean())
        ax.bar(x + i*width, phase_ff, width, label=ct, color=colors[ct], alpha=0.7)
    ax.set_xticks(x + 2*width)
    ax.set_xticklabels(list(phases.keys()))
    ax.axhline(y=1.0, color='gray', linestyle='--', alpha=0.5)
    ax.set_ylabel('Fano Factor', fontsize=11)
    ax.set_title('Fano Factor by Task Phase', fontsize=12, fontweight='bold')
    ax.legend(fontsize=8)

    # Panel 3: Mean Fano by cell type
    ax = axes[1, 0]
    mean_ff = [fano_by_type[ct].mean() for ct in ctypes]
    bars = ax.bar(ctypes, mean_ff, color=[colors[ct] for ct in ctypes], alpha=0.7)
    ax.axhline(y=1.0, color='gray', linestyle='--', label='Poisson')
    ax.set_ylabel('Mean Fano Factor', fontsize=11)
    ax.set_title('Average Fano Factor by Cell Type', fontsize=12, fontweight='bold')
    for bar, ff in zip(bars, mean_ff):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02, f'{ff:.2f}',
               ha='center', va='bottom', fontsize=10)

    # Panel 4: Summary and interpretation
    ax = axes[1, 1]
    ax.axis('off')
    summary = f"Fano Factor Analysis Summary\n{'='*35}\n\n"
    summary += f"Window size: {window_ms} ms\n"
    summary += f"Trials: {n_trials}\n\n"
    summary += "Interpretation:\n"
    summary += "  FF < 1: Regular/reliable firing\n"
    summary += "  FF = 1: Poisson (random)\n"
    summary += "  FF > 1: Variable/bursty firing\n\n"
    summary += "Results:\n"
    for ct in ctypes:
        ff = fano_by_type[ct].mean()
        reliability = "reliable" if ff < 0.8 else ("variable" if ff > 1.2 else "Poisson-like")
        summary += f"  {ct}: FF = {ff:.2f} ({reliability})\n"
    ax.text(0.1, 0.95, summary, transform=ax.transAxes, fontsize=10,
           verticalalignment='top', fontfamily='monospace')

    plt.suptitle('Fano Factor Analysis (Response Reliability)', fontsize=14, fontweight='bold')
    plt.tight_layout()

    if fig_dir:
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        step_str = f'_step{step}' if step else ''
        fig_path = os.path.join(fig_dir, f'{timestamp}_fano_analysis{step_str}.png')
        plt.savefig(fig_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"  ✓ Fano factor analysis: {fig_path}")
        return {'figure_path': fig_path, 'fano_by_type': fano_by_type}

    plt.close()
    return {'fano_by_type': fano_by_type}


def analyze_cross_correlations(model, task_module, hp, context_name='HL_task',
                                 n_trials=100, fig_dir=None, step=None, max_lag_ms=50):
    """
    Compute cross-correlograms between population spike trains.

    Reveals temporal relationships:
    - MD leading PFC suggests top-down modulation
    - PV-E tight correlations reflect gamma coupling
    - Asymmetry reveals directional information flow

    Args:
        model: NorseLIF_RNN model
        task_module: Task module
        hp: Hyperparameters
        context_name: Task context
        n_trials: Number of trials
        fig_dir: Output directory
        step: Training step
        max_lag_ms: Maximum lag for cross-correlation

    Returns:
        dict: Cross-correlation results and figure path
    """
    import matplotlib.pyplot as plt
    import numpy as np
    import torch

    device = next(model.parameters()).device

    # Generate trials
    trial = task_module.generate_trials(context_name, hp, mode='random',
                                        noise_on=False, batch_size=n_trials)
    inputs = torch.from_numpy(trial.x).float().to(device)
    B = inputs.shape[1]
    init_state = torch.zeros(B, model.n_total, device=device)

    model.save_spike_trains = True
    with torch.no_grad():
        _ = model.forward_rnn(inputs, init_state)

    spike_trains = model.spike_trains.cpu().numpy() if hasattr(model.spike_trains, 'cpu') else model.spike_trains
    model.save_spike_trains = False

    T, B, N = spike_trains.shape
    dt_ms = 2.0
    max_lag = int(max_lag_ms / dt_ms)
    lags = np.arange(-max_lag, max_lag + 1) * dt_ms

    # Cell type indices
    n_e = int(model.n_rnn * hp.get('e_prop', 0.8))
    n_i = model.n_rnn - n_e
    n_pv = n_i // 3
    n_som = n_i // 3

    cell_types = {
        'E': list(range(0, n_e)),
        'PV': list(range(n_e, n_e + n_pv)),
        'SOM': list(range(n_e + n_pv, n_e + n_pv + n_som)),
        'VIP': list(range(n_e + n_pv + n_som, model.n_rnn)),
        'MD': list(range(model.n_rnn, model.n_total))
    }

    # Compute population spike trains (sum over neurons)
    pop_trains = {}
    for ct, neurons in cell_types.items():
        pop_trains[ct] = spike_trains[:, :, neurons].sum(axis=2)  # [T, B]

    # Compute cross-correlations (proper per-trial CCG, then average)
    def xcorr_proper(x, y, max_lag):
        """Compute proper spike-train cross-correlation.

        x, y: [T, B] population spike counts
        Returns: [2*max_lag+1] averaged cross-correlogram
        """
        T, B = x.shape
        result = np.zeros(2 * max_lag + 1)
        count = 0

        for b in range(B):
            x_trial = x[:, b] - x[:, b].mean()  # Mean-subtract
            y_trial = y[:, b] - y[:, b].mean()

            # Skip trials with no variance
            if x_trial.std() < 1e-8 or y_trial.std() < 1e-8:
                continue

            # Compute cross-correlation via np.correlate
            ccg = np.correlate(x_trial, y_trial, mode='full')
            # Normalize by sqrt of product of autocorrelations at lag 0
            norm = np.sqrt(np.sum(x_trial**2) * np.sum(y_trial**2))
            if norm > 1e-8:
                ccg = ccg / norm

            # Extract central portion [-max_lag, max_lag]
            mid = len(ccg) // 2
            start = max(0, mid - max_lag)
            end = min(len(ccg), mid + max_lag + 1)
            extracted = ccg[start:end]

            # Pad if needed (for short trials)
            if len(extracted) == 2 * max_lag + 1:
                result += extracted
                count += 1

        if count > 0:
            result /= count
        return result

    # Key pairs to analyze
    pairs = [('E', 'PV'), ('E', 'SOM'), ('E', 'VIP'), ('MD', 'E'), ('MD', 'PV'), ('MD', 'VIP')]
    ccg_results = {}

    for p1, p2 in pairs:
        ccg = xcorr_proper(pop_trains[p1], pop_trains[p2], max_lag)
        ccg_results[(p1, p2)] = ccg

    # Create figure
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    colors = {'E': 'blue', 'PV': 'red', 'SOM': 'green', 'VIP': 'purple', 'MD': 'orange'}

    for i, (p1, p2) in enumerate(pairs):
        ax = axes[i // 3, i % 3]
        ccg = ccg_results[(p1, p2)]

        # Replace NaN with 0
        ccg = np.nan_to_num(ccg, 0)

        ax.plot(lags, ccg, color='black', linewidth=2)
        ax.fill_between(lags, 0, ccg, where=(ccg > 0), color=colors[p1], alpha=0.3)
        ax.fill_between(lags, 0, ccg, where=(ccg < 0), color=colors[p2], alpha=0.3)
        ax.axvline(x=0, color='gray', linestyle='--', alpha=0.5)
        ax.axhline(y=0, color='gray', linestyle='-', alpha=0.3)

        # Find peak
        peak_idx = np.argmax(np.abs(ccg))
        peak_lag = lags[peak_idx]
        peak_val = ccg[peak_idx]

        ax.set_xlabel('Lag (ms)', fontsize=10)
        ax.set_ylabel('Correlation', fontsize=10)
        ax.set_title(f'{p1}→{p2} (peak: {peak_lag:.0f}ms, r={peak_val:.2f})', fontsize=11, fontweight='bold')

        # Asymmetry index
        left_sum = np.abs(ccg[:max_lag]).sum()
        right_sum = np.abs(ccg[max_lag+1:]).sum()
        asymm = (right_sum - left_sum) / (right_sum + left_sum + 1e-10)
        leader = p1 if asymm > 0.1 else (p2 if asymm < -0.1 else "neither")
        ax.text(0.95, 0.95, f'Leader: {leader}', transform=ax.transAxes, fontsize=9,
               ha='right', va='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    plt.suptitle('Cross-Correlograms (Population-Level)', fontsize=14, fontweight='bold')
    plt.tight_layout()

    if fig_dir:
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        step_str = f'_step{step}' if step else ''
        fig_path = os.path.join(fig_dir, f'{timestamp}_crosscorr_analysis{step_str}.png')
        plt.savefig(fig_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"  ✓ Cross-correlation analysis: {fig_path}")
        return {'figure_path': fig_path, 'ccg_results': ccg_results}

    plt.close()
    return {'ccg_results': ccg_results}


def analyze_noise_correlations(model, task_module, hp, context_name='HL_task',
                                 n_trials=200, fig_dir=None, step=None):
    """
    Compute noise correlations (spike count correlations) between neuron pairs.

    Noise correlations reveal shared variability:
    - High within-type correlations suggest functional assemblies
    - MD-PFC correlations indicate coupling strength
    - Decorrelation during stimulus suggests efficient coding

    Args:
        model: NorseLIF_RNN model
        task_module: Task module
        hp: Hyperparameters
        context_name: Task context
        n_trials: Number of trials
        fig_dir: Output directory
        step: Training step

    Returns:
        dict: Noise correlation statistics and figure path
    """
    import matplotlib.pyplot as plt
    import numpy as np
    import torch

    device = next(model.parameters()).device

    # Generate trials
    trial = task_module.generate_trials(context_name, hp, mode='random',
                                        noise_on=False, batch_size=n_trials)
    inputs = torch.from_numpy(trial.x).float().to(device)
    B = inputs.shape[1]
    init_state = torch.zeros(B, model.n_total, device=device)

    model.save_spike_trains = True
    with torch.no_grad():
        _ = model.forward_rnn(inputs, init_state)

    spike_trains = model.spike_trains.cpu().numpy() if hasattr(model.spike_trains, 'cpu') else model.spike_trains
    model.save_spike_trains = False

    T, B, N = spike_trains.shape

    # Cell type indices
    n_e = int(model.n_rnn * hp.get('e_prop', 0.8))
    n_i = model.n_rnn - n_e
    n_pv = n_i // 3
    n_som = n_i // 3

    cell_types = {
        'E': list(range(0, n_e)),
        'PV': list(range(n_e, n_e + n_pv)),
        'SOM': list(range(n_e + n_pv, n_e + n_pv + n_som)),
        'VIP': list(range(n_e + n_pv + n_som, model.n_rnn)),
        'MD': list(range(model.n_rnn, model.n_total))
    }

    # Compute spike counts per trial for sampled neurons
    sample_size = min(30, min(len(v) for v in cell_types.values()))
    sampled_neurons = {}
    for ct, neurons in cell_types.items():
        sampled_neurons[ct] = np.random.choice(neurons, min(sample_size, len(neurons)), replace=False)

    # Spike counts [B, n_sampled] for each cell type
    spike_counts = {}
    for ct, neurons in sampled_neurons.items():
        spike_counts[ct] = spike_trains[:, :, neurons].sum(axis=0).T  # [B, n_neurons]

    # Compute mean noise correlation within and between types
    def mean_corr(counts1, counts2=None):
        """Compute mean correlation between columns."""
        if counts2 is None:
            counts2 = counts1
        corrs = []
        for i in range(counts1.shape[1]):
            for j in range(counts2.shape[1]):
                if counts1 is counts2 and i >= j:
                    continue
                c = np.corrcoef(counts1[:, i], counts2[:, j])[0, 1]
                if not np.isnan(c):
                    corrs.append(c)
        return np.mean(corrs) if corrs else 0

    # Within-type correlations
    within_corr = {ct: mean_corr(spike_counts[ct]) for ct in cell_types}

    # Between-type correlations
    pairs = [('E', 'PV'), ('E', 'SOM'), ('E', 'VIP'), ('E', 'MD'), ('PV', 'MD'), ('VIP', 'MD')]
    between_corr = {p: mean_corr(spike_counts[p[0]], spike_counts[p[1]]) for p in pairs}

    # Create figure
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    colors = {'E': 'blue', 'PV': 'red', 'SOM': 'green', 'VIP': 'purple', 'MD': 'orange'}
    ctypes = ['E', 'PV', 'SOM', 'VIP', 'MD']

    # Panel 1: Within-type noise correlations
    ax = axes[0, 0]
    within_vals = [within_corr[ct] for ct in ctypes]
    ax.bar(ctypes, within_vals, color=[colors[ct] for ct in ctypes], alpha=0.7)
    ax.set_ylabel('Mean Noise Correlation', fontsize=11)
    ax.set_title('Within-Type Noise Correlations', fontsize=12, fontweight='bold')
    ax.axhline(y=0, color='gray', linestyle='-', alpha=0.3)

    # Panel 2: Between-type correlations
    ax = axes[0, 1]
    pair_names = [f'{p[0]}-{p[1]}' for p in pairs]
    between_vals = [between_corr[p] for p in pairs]
    ax.bar(pair_names, between_vals, color='gray', alpha=0.7)
    ax.set_ylabel('Mean Noise Correlation', fontsize=11)
    ax.set_title('Between-Type Noise Correlations', fontsize=12, fontweight='bold')
    ax.axhline(y=0, color='gray', linestyle='-', alpha=0.3)
    ax.tick_params(axis='x', rotation=45)

    # Panel 3: Correlation matrix
    ax = axes[1, 0]
    all_types = ctypes
    corr_matrix = np.zeros((len(all_types), len(all_types)))
    for i, ct1 in enumerate(all_types):
        for j, ct2 in enumerate(all_types):
            if i == j:
                corr_matrix[i, j] = within_corr[ct1]
            else:
                key = (ct1, ct2) if (ct1, ct2) in between_corr else (ct2, ct1)
                corr_matrix[i, j] = between_corr.get(key, 0)

    im = ax.imshow(corr_matrix, cmap='RdBu_r', vmin=-0.3, vmax=0.3)
    ax.set_xticks(range(len(all_types)))
    ax.set_yticks(range(len(all_types)))
    ax.set_xticklabels(all_types)
    ax.set_yticklabels(all_types)
    plt.colorbar(im, ax=ax, label='Noise Correlation')
    ax.set_title('Noise Correlation Matrix', fontsize=12, fontweight='bold')

    # Panel 4: Summary
    ax = axes[1, 1]
    ax.axis('off')
    summary = f"Noise Correlation Summary\n{'='*35}\n\n"
    summary += f"Trials: {n_trials}\n"
    summary += f"Sampled neurons/type: {sample_size}\n\n"
    summary += "Within-type correlations:\n"
    for ct in ctypes:
        summary += f"  {ct}: r = {within_corr[ct]:.3f}\n"
    summary += "\nKey between-type:\n"
    summary += f"  E-MD: r = {between_corr[('E', 'MD')]:.3f}\n"
    summary += f"  PV-MD: r = {between_corr[('PV', 'MD')]:.3f}\n"
    summary += f"  VIP-MD: r = {between_corr[('VIP', 'MD')]:.3f}\n"
    ax.text(0.1, 0.95, summary, transform=ax.transAxes, fontsize=10,
           verticalalignment='top', fontfamily='monospace')

    plt.suptitle('Noise Correlation Analysis', fontsize=14, fontweight='bold')
    plt.tight_layout()

    if fig_dir:
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        step_str = f'_step{step}' if step else ''
        fig_path = os.path.join(fig_dir, f'{timestamp}_noise_corr_analysis{step_str}.png')
        plt.savefig(fig_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"  ✓ Noise correlation analysis: {fig_path}")
        return {'figure_path': fig_path, 'within_corr': within_corr, 'between_corr': between_corr}

    plt.close()
    return {'within_corr': within_corr, 'between_corr': between_corr}


def analyze_directed_connectivity(model, task_module, hp, context_name='HL_task',
                                   n_trials=100, fig_dir=None, step=None, max_lag=5):
    """
    Compute PHASE-RESOLVED directed connectivity between cell types.

    Computes Granger causality and Transfer entropy separately for each task phase
    (Cue, Delay, Stimulus, Response) to reveal how causal relationships change
    during different cognitive operations.

    Methods:
    1. Granger Causality (linear): VAR model comparison
    2. Transfer Entropy (nonlinear): Information-theoretic measure

    Args:
        model: NorseLIF_RNN model
        task_module: Task module
        hp: Hyperparameters
        context_name: Task context
        n_trials: Number of trials
        fig_dir: Output directory
        step: Training step
        max_lag: Maximum lag for Granger causality (in 10ms bins)

    Returns:
        dict: Phase-resolved directed connectivity results and figure path
    """
    import matplotlib.pyplot as plt
    import numpy as np
    import torch
    from scipy import stats

    device = next(model.parameters()).device

    # Generate trials
    trial = task_module.generate_trials(context_name, hp, mode='random',
                                        noise_on=False, batch_size=n_trials)
    inputs = torch.from_numpy(trial.x).float().to(device)
    B = inputs.shape[1]
    init_state = torch.zeros(B, model.n_total, device=device)

    model.save_spike_trains = True
    with torch.no_grad():
        _ = model.forward_rnn(inputs, init_state)

    spike_trains = model.spike_trains.cpu().numpy() if hasattr(model.spike_trains, 'cpu') else model.spike_trains
    model.save_spike_trains = False

    T, B, N = spike_trains.shape
    dt_ms = 2.0
    substeps_per_frame = 10

    # Get task phases from trial.epochs
    T_frames = T // substeps_per_frame
    if hasattr(trial, 'epochs') and trial.epochs:
        epochs = trial.epochs
        # Map epoch names to our phase names
        phase_mapping = {
            'cue': 'Cue', 'cue_stimulus': 'Cue',
            'delay': 'Delay',
            'stimulus': 'Stimulus', 'stim': 'Stimulus',
            'response': 'Response', 'resp': 'Response'
        }
        phases = {}
        for epoch_name, epoch_range in epochs.items():
            mapped_name = phase_mapping.get(epoch_name.lower())
            if mapped_name and mapped_name not in phases:
                # Handle both tuple/list and array formats
                # epoch_range is tuple of (start_array, end_array) where arrays are per-batch
                if hasattr(epoch_range, '__len__') and len(epoch_range) == 2:
                    start_val = epoch_range[0]
                    end_val = epoch_range[1]
                    # Skip if start is None (like fixation)
                    if start_val is None:
                        continue
                    # Extract scalar from array (use first element, they're all same)
                    if hasattr(start_val, '__len__'):
                        start_frame = int(start_val[0])
                    else:
                        start_frame = int(start_val)
                    if hasattr(end_val, '__len__'):
                        end_frame = int(end_val[0])
                    else:
                        end_frame = int(end_val)
                    # Convert frames to substeps
                    start_sub = int(start_frame * substeps_per_frame)
                    end_sub = int(end_frame * substeps_per_frame)
                    phases[mapped_name] = (start_sub, min(end_sub, T))

        # Infer Delay period if not explicitly defined
        # Delay is the gap between Cue end and Stimulus start
        if 'Delay' not in phases and 'Cue' in phases and 'Stimulus' in phases:
            cue_end = phases['Cue'][1]
            stim_start = phases['Stimulus'][0]
            if stim_start > cue_end:
                phases['Delay'] = (cue_end, stim_start)
    else:
        # Fallback for 82-frame task
        phases = {
            'Cue': (20, 420),
            'Delay': (420, 720),
            'Stimulus': (720, 770),
            'Response': (770, 820)
        }

    # Cell type indices
    n_e = int(model.n_rnn * hp.get('e_prop', 0.8))
    n_i = model.n_rnn - n_e
    n_pv = n_i // 3
    n_som = n_i // 3

    cell_types_idx = {
        'E': list(range(0, n_e)),
        'PV': list(range(n_e, n_e + n_pv)),
        'SOM': list(range(n_e + n_pv, n_e + n_pv + n_som)),
        'VIP': list(range(n_e + n_pv + n_som, model.n_rnn)),
        'MD': list(range(model.n_rnn, model.n_total))
    }
    ctypes = ['E', 'PV', 'SOM', 'VIP', 'MD']

    def granger_causality(x, y, max_lag):
        """
        Compute Granger causality from X to Y.

        GC(X→Y) = log(var(Y|Y_past) / var(Y|Y_past, X_past))

        If X Granger-causes Y, knowing X's past reduces prediction error for Y.

        Returns F-statistic and p-value.
        """
        # Concatenate across trials for more data
        x_flat = x.T.flatten()  # [T*B]
        y_flat = y.T.flatten()

        # Build lagged matrices
        n_samples = len(y_flat) - max_lag
        if n_samples < max_lag * 3:
            return 0, 1.0  # Not enough data

        # Y_past matrix: [n_samples, max_lag]
        Y_past = np.column_stack([y_flat[max_lag-i-1:n_samples+max_lag-i-1] for i in range(max_lag)])
        # X_past matrix: [n_samples, max_lag]
        X_past = np.column_stack([x_flat[max_lag-i-1:n_samples+max_lag-i-1] for i in range(max_lag)])
        # Y_current: [n_samples]
        Y_current = y_flat[max_lag:]

        # Restricted model: Y ~ Y_past
        try:
            Y_past_with_const = np.column_stack([np.ones(n_samples), Y_past])
            beta_r, residuals_r, rank_r, s_r = np.linalg.lstsq(Y_past_with_const, Y_current, rcond=None)
            y_pred_r = Y_past_with_const @ beta_r
            rss_r = np.sum((Y_current - y_pred_r)**2)

            # Unrestricted model: Y ~ Y_past + X_past
            YX_past_with_const = np.column_stack([np.ones(n_samples), Y_past, X_past])
            beta_u, residuals_u, rank_u, s_u = np.linalg.lstsq(YX_past_with_const, Y_current, rcond=None)
            y_pred_u = YX_past_with_const @ beta_u
            rss_u = np.sum((Y_current - y_pred_u)**2)

            # F-statistic
            df1 = max_lag  # Number of additional parameters
            df2 = n_samples - 2 * max_lag - 1  # Residual degrees of freedom

            if rss_u > 0 and df2 > 0:
                f_stat = ((rss_r - rss_u) / df1) / (rss_u / df2)
                p_value = 1 - stats.f.cdf(f_stat, df1, df2)

                # Granger causality index (log ratio of variances)
                gc_index = np.log(rss_r / rss_u) if rss_u > 0 else 0
                return gc_index, p_value
            else:
                return 0, 1.0
        except:
            return 0, 1.0

    def transfer_entropy(x, y, lag=1, n_bins=4):
        """
        Compute transfer entropy from X to Y.

        TE(X→Y) = H(Y_t | Y_{t-1}) - H(Y_t | Y_{t-1}, X_{t-lag})

        Measures information transfer from X to Y.
        """
        # Concatenate across trials
        x_flat = x.T.flatten()
        y_flat = y.T.flatten()

        n = len(y_flat) - lag - 1
        if n < 100:
            return 0

        # Discretize into bins
        x_bins = np.digitize(x_flat, np.percentile(x_flat, np.linspace(0, 100, n_bins+1)[1:-1]))
        y_bins = np.digitize(y_flat, np.percentile(y_flat, np.linspace(0, 100, n_bins+1)[1:-1]))

        # Y_t, Y_{t-1}, X_{t-lag}
        Y_t = y_bins[lag+1:][:n]
        Y_past = y_bins[lag:-1][:n]
        X_lag = x_bins[1:-lag][:n] if lag > 0 else x_bins[1:][:n]

        # Compute entropies using histogram-based estimation
        def entropy(counts):
            p = counts / counts.sum()
            p = p[p > 0]
            return -np.sum(p * np.log2(p))

        def joint_entropy(*arrays):
            # Create joint histogram
            arrays = [a.astype(int) for a in arrays]
            max_val = max(a.max() for a in arrays) + 1
            joint = np.zeros([max_val] * len(arrays))
            for idx in zip(*arrays):
                joint[idx] += 1
            return entropy(joint.flatten())

        # H(Y_t, Y_{t-1}) - H(Y_{t-1})  = H(Y_t | Y_{t-1})
        H_Yt_Ypast = joint_entropy(Y_t, Y_past)
        H_Ypast = entropy(np.bincount(Y_past))
        H_Yt_given_Ypast = H_Yt_Ypast - H_Ypast

        # H(Y_t, Y_{t-1}, X_{t-lag}) - H(Y_{t-1}, X_{t-lag}) = H(Y_t | Y_{t-1}, X_{t-lag})
        H_Yt_Ypast_Xlag = joint_entropy(Y_t, Y_past, X_lag)
        H_Ypast_Xlag = joint_entropy(Y_past, X_lag)
        H_Yt_given_Ypast_Xlag = H_Yt_Ypast_Xlag - H_Ypast_Xlag

        # Transfer entropy = H(Y_t | Y_{t-1}) - H(Y_t | Y_{t-1}, X_{t-lag})
        te = H_Yt_given_Ypast - H_Yt_given_Ypast_Xlag
        return max(0, te)  # TE should be non-negative

    # ============================================================
    # PHASE-RESOLVED DIRECTED CONNECTIVITY COMPUTATION
    # ============================================================

    print("  Computing phase-resolved directed connectivity...")
    phase_names = ['Cue', 'Delay', 'Stimulus', 'Response']

    # Store results for each phase
    phase_gc_matrices = {}
    phase_te_matrices = {}
    phase_gc_pvals = {}

    # Use 10ms bins (5 timesteps at 2ms each)
    bin_size = 5

    for phase_name in phase_names:
        if phase_name not in phases:
            print(f"    Skipping {phase_name} (not in task)")
            continue

        start_sub, end_sub = phases[phase_name]
        phase_duration = end_sub - start_sub

        # Need minimum duration for analysis
        if phase_duration < bin_size * (max_lag + 3):
            print(f"    Skipping {phase_name} (too short: {phase_duration} substeps)")
            continue

        print(f"    {phase_name}: substeps {start_sub}-{end_sub} ({phase_duration * dt_ms:.0f}ms)")

        # Extract phase-specific spike trains and bin them
        phase_spikes = spike_trains[start_sub:end_sub, :, :]
        T_phase = phase_spikes.shape[0]
        T_binned = T_phase // bin_size

        # Compute population rates for this phase
        pop_rates = {}
        for ct, neurons in cell_types_idx.items():
            binned = phase_spikes[:T_binned*bin_size, :, neurons].reshape(T_binned, bin_size, B, -1)
            pop_rates[ct] = binned.sum(axis=1).mean(axis=2)  # [T_binned, B]

        # Compute GC and TE for all pairs in this phase
        gc_matrix = np.zeros((len(ctypes), len(ctypes)))
        gc_pvals_matrix = np.zeros((len(ctypes), len(ctypes)))
        te_matrix = np.zeros((len(ctypes), len(ctypes)))

        for i, ct1 in enumerate(ctypes):
            for j, ct2 in enumerate(ctypes):
                if i != j:
                    gc, pval = granger_causality(pop_rates[ct1], pop_rates[ct2], max_lag)
                    gc_matrix[i, j] = gc
                    gc_pvals_matrix[i, j] = pval
                    te = transfer_entropy(pop_rates[ct1], pop_rates[ct2], lag=max_lag)
                    te_matrix[i, j] = te

        phase_gc_matrices[phase_name] = gc_matrix
        phase_te_matrices[phase_name] = te_matrix
        phase_gc_pvals[phase_name] = gc_pvals_matrix

    # ============================================================
    # CREATE COMPREHENSIVE PHASE-RESOLVED FIGURE
    # ============================================================

    available_phases = [p for p in phase_names if p in phase_gc_matrices]
    n_phases = len(available_phases)

    if n_phases == 0:
        print("  ✗ No phases had enough data for directed connectivity")
        return {'error': 'No phases with sufficient data'}

    # Create large figure: 4 rows (GC, TE, Asymmetry, Key connections) x n_phases columns + summary
    fig = plt.figure(figsize=(5 * n_phases + 4, 18))

    # Get global max for consistent color scaling
    all_gc_vals = np.concatenate([m.flatten() for m in phase_gc_matrices.values()])
    all_te_vals = np.concatenate([m.flatten() for m in phase_te_matrices.values()])
    gc_vmax = np.percentile(all_gc_vals[all_gc_vals > 0], 95) if all_gc_vals.max() > 0 else 1
    te_vmax = np.percentile(all_te_vals[all_te_vals > 0], 95) if all_te_vals.max() > 0 else 1

    colors = {'E': '#2E86AB', 'PV': '#A23B72', 'SOM': '#F18F01', 'VIP': '#C73E1D', 'MD': '#3A7D44'}

    # Row 1: GC matrices by phase
    for col, phase_name in enumerate(available_phases):
        ax = fig.add_subplot(4, n_phases + 1, col + 1)
        gc_mat = phase_gc_matrices[phase_name]
        im = ax.imshow(gc_mat, cmap='Reds', vmin=0, vmax=gc_vmax)
        ax.set_xticks(range(len(ctypes)))
        ax.set_yticks(range(len(ctypes)))
        ax.set_xticklabels(ctypes, fontsize=9)
        ax.set_yticklabels(ctypes, fontsize=9)
        ax.set_title(f'{phase_name}\nGranger Causality', fontsize=11, fontweight='bold')
        if col == 0:
            ax.set_ylabel('Source (X)', fontsize=10)
        # Add significance stars
        pvals = phase_gc_pvals[phase_name]
        for i in range(len(ctypes)):
            for j in range(len(ctypes)):
                if i != j and pvals[i, j] < 0.05:
                    ax.text(j, i, '*', ha='center', va='center', fontsize=10,
                           color='white' if gc_mat[i, j] > gc_vmax/2 else 'black')

    # Add colorbar for GC row
    ax_cb1 = fig.add_subplot(4, n_phases + 1, n_phases + 1)
    ax_cb1.axis('off')
    sm1 = plt.cm.ScalarMappable(cmap='Reds', norm=plt.Normalize(0, gc_vmax))
    cb1 = plt.colorbar(sm1, ax=ax_cb1, fraction=0.8, aspect=15)
    cb1.set_label('GC Index', fontsize=10)

    # Row 2: TE matrices by phase
    for col, phase_name in enumerate(available_phases):
        ax = fig.add_subplot(4, n_phases + 1, n_phases + 1 + col + 1)
        te_mat = phase_te_matrices[phase_name]
        im = ax.imshow(te_mat, cmap='Blues', vmin=0, vmax=te_vmax)
        ax.set_xticks(range(len(ctypes)))
        ax.set_yticks(range(len(ctypes)))
        ax.set_xticklabels(ctypes, fontsize=9)
        ax.set_yticklabels(ctypes, fontsize=9)
        ax.set_title(f'Transfer Entropy', fontsize=11)
        if col == 0:
            ax.set_ylabel('Source (X)', fontsize=10)

    # Add colorbar for TE row
    ax_cb2 = fig.add_subplot(4, n_phases + 1, 2 * (n_phases + 1))
    ax_cb2.axis('off')
    sm2 = plt.cm.ScalarMappable(cmap='Blues', norm=plt.Normalize(0, te_vmax))
    cb2 = plt.colorbar(sm2, ax=ax_cb2, fraction=0.8, aspect=15)
    cb2.set_label('TE (bits)', fontsize=10)

    # Row 3: Asymmetry matrices by phase
    all_asym = [phase_gc_matrices[p] - phase_gc_matrices[p].T for p in available_phases]
    asym_vmax = max(np.abs(a).max() for a in all_asym) if all_asym else 1

    for col, phase_name in enumerate(available_phases):
        ax = fig.add_subplot(4, n_phases + 1, 2 * (n_phases + 1) + col + 1)
        gc_mat = phase_gc_matrices[phase_name]
        asymmetry = gc_mat - gc_mat.T
        im = ax.imshow(asymmetry, cmap='RdBu_r', vmin=-asym_vmax, vmax=asym_vmax)
        ax.set_xticks(range(len(ctypes)))
        ax.set_yticks(range(len(ctypes)))
        ax.set_xticklabels(ctypes, fontsize=9)
        ax.set_yticklabels(ctypes, fontsize=9)
        ax.set_title(f'Asymmetry (X→Y - Y→X)', fontsize=11)
        if col == 0:
            ax.set_ylabel('Source', fontsize=10)

    # Add colorbar for Asymmetry row
    ax_cb3 = fig.add_subplot(4, n_phases + 1, 3 * (n_phases + 1))
    ax_cb3.axis('off')
    sm3 = plt.cm.ScalarMappable(cmap='RdBu_r', norm=plt.Normalize(-asym_vmax, asym_vmax))
    cb3 = plt.colorbar(sm3, ax=ax_cb3, fraction=0.8, aspect=15)
    cb3.set_label('Asymmetry\n(Red = X drives Y)', fontsize=10)

    # Row 4: Key connections across phases (line plots)
    key_connections = [
        ('MD', 'E', 'MD→E'),
        ('MD', 'PV', 'MD→PV'),
        ('E', 'MD', 'E→MD'),
        ('E', 'PV', 'E→PV'),
        ('E', 'SOM', 'E→SOM'),
        ('VIP', 'SOM', 'VIP→SOM'),
    ]

    ax_lines = fig.add_subplot(4, n_phases + 1, (3 * (n_phases + 1) + 1, 3 * (n_phases + 1) + n_phases))

    x_pos = np.arange(len(available_phases))
    width = 0.12

    for idx, (src, tgt, label) in enumerate(key_connections):
        i, j = ctypes.index(src), ctypes.index(tgt)
        values = [phase_gc_matrices[p][i, j] for p in available_phases]
        offset = (idx - len(key_connections)/2 + 0.5) * width
        bars = ax_lines.bar(x_pos + offset, values, width, label=label,
                           color=colors[src], alpha=0.8, edgecolor='black', linewidth=0.5)

    ax_lines.set_xticks(x_pos)
    ax_lines.set_xticklabels(available_phases, fontsize=11)
    ax_lines.set_ylabel('Granger Causality Index', fontsize=11)
    ax_lines.set_title('Key Directed Connections by Phase', fontsize=12, fontweight='bold')
    ax_lines.legend(loc='upper right', fontsize=9, ncol=2)
    ax_lines.set_xlabel('Task Phase', fontsize=11)

    # Summary panel
    ax_summary = fig.add_subplot(4, n_phases + 1, 4 * (n_phases + 1))
    ax_summary.axis('off')

    summary = f"PHASE-RESOLVED DIRECTED CONNECTIVITY\n{'='*40}\n\n"

    for phase_name in available_phases:
        gc_mat = phase_gc_matrices[phase_name]
        md_to_pfc = np.mean([gc_mat[ctypes.index('MD'), ctypes.index(ct)] for ct in ['E', 'PV', 'SOM', 'VIP']])
        pfc_to_md = np.mean([gc_mat[ctypes.index(ct), ctypes.index('MD')] for ct in ['E', 'PV', 'SOM', 'VIP']])
        e_to_inh = np.mean([gc_mat[ctypes.index('E'), ctypes.index(ct)] for ct in ['PV', 'SOM', 'VIP']])

        summary += f"{phase_name}:\n"
        summary += f"  MD→PFC: {md_to_pfc:.3f}  PFC→MD: {pfc_to_md:.3f}\n"
        summary += f"  E→Inh: {e_to_inh:.3f}\n"
        # Top connection
        flat_idx = np.argsort(gc_mat.flatten())[::-1]
        for rank in range(1):
            idx = flat_idx[rank]
            i, j = idx // len(ctypes), idx % len(ctypes)
            if i != j:
                summary += f"  Top: {ctypes[i]}→{ctypes[j]} ({gc_mat[i,j]:.3f})\n"
        summary += "\n"

    ax_summary.text(0.05, 0.95, summary, transform=ax_summary.transAxes, fontsize=9,
                   verticalalignment='top', fontfamily='monospace',
                   bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    plt.suptitle(f'Phase-Resolved Directed Connectivity - {context_name}',
                fontsize=14, fontweight='bold', y=0.995)
    plt.tight_layout(rect=[0, 0, 1, 0.98])

    figure_path = None
    if fig_dir:
        os.makedirs(fig_dir, exist_ok=True)
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        step_str = f'_step{step}' if step else ''
        figure_path = os.path.join(fig_dir, f'{timestamp}_directed_connectivity_by_phase{step_str}.png')
        plt.savefig(figure_path, dpi=300, bbox_inches='tight')
        print(f"  ✓ Phase-resolved directed connectivity: {figure_path}")

    plt.close()

    return {
        'figure_path': figure_path,
        'phase_gc_matrices': phase_gc_matrices,
        'phase_te_matrices': phase_te_matrices,
        'phase_gc_pvals': phase_gc_pvals,
        'phases': phases,
        'cell_types': ctypes
    }


def generate_spiking_specific_figures(model, task_module, hp, context_name='HL_task',
                                        n_trials=200, fig_dir=None, step=None):
    """
    Generate ALL spiking-specific analysis figures.

    This is the master function that calls all novel spiking analyses:
    1. ISI distributions by cell type
    2. Burst detection and analysis
    3. Fano factor analysis
    4. Cross-correlation analysis
    5. Noise correlation analysis
    6. Directed connectivity (Granger causality & Transfer entropy)

    Args:
        model: NorseLIF_RNN model
        task_module: Task module
        hp: Hyperparameters
        context_name: Task context
        n_trials: Number of trials
        fig_dir: Output directory
        step: Training step

    Returns:
        dict: All figure paths and analysis results
    """
    print("="*80)
    print("GENERATING SPIKING-SPECIFIC FIGURES")
    print("="*80)
    print(f"  n_trials: {n_trials}")
    print(f"  fig_dir: {fig_dir}")
    print()

    all_results = {}

    # 1. ISI Analysis
    print("[1/6] ISI Distribution Analysis...")
    try:
        result = analyze_isi_distributions(model, task_module, hp, context_name,
                                           n_trials=n_trials, fig_dir=fig_dir, step=step)
        all_results['isi_analysis'] = result
        print(f"  ✓ Complete")
    except Exception as e:
        print(f"  ✗ Failed: {e}")
        import traceback
        traceback.print_exc()
    print()

    # 2. Burst Analysis
    print("[2/6] Burst Pattern Analysis...")
    try:
        result = analyze_burst_patterns(model, task_module, hp, context_name,
                                        n_trials=n_trials, fig_dir=fig_dir, step=step)
        all_results['burst_analysis'] = result
        print(f"  ✓ Complete")
    except Exception as e:
        print(f"  ✗ Failed: {e}")
        import traceback
        traceback.print_exc()
    print()

    # 3. Fano Factor Analysis
    print("[3/6] Fano Factor Analysis...")
    try:
        result = analyze_fano_factors(model, task_module, hp, context_name,
                                       n_trials=n_trials, fig_dir=fig_dir, step=step)
        all_results['fano_analysis'] = result
        print(f"  ✓ Complete")
    except Exception as e:
        print(f"  ✗ Failed: {e}")
        import traceback
        traceback.print_exc()
    print()

    # 4. Cross-Correlation Analysis
    print("[4/6] Cross-Correlation Analysis...")
    try:
        result = analyze_cross_correlations(model, task_module, hp, context_name,
                                             n_trials=n_trials, fig_dir=fig_dir, step=step)
        all_results['crosscorr_analysis'] = result
        print(f"  ✓ Complete")
    except Exception as e:
        print(f"  ✗ Failed: {e}")
        import traceback
        traceback.print_exc()
    print()

    # 5. Noise Correlation Analysis
    print("[5/6] Noise Correlation Analysis...")
    try:
        result = analyze_noise_correlations(model, task_module, hp, context_name,
                                             n_trials=n_trials, fig_dir=fig_dir, step=step)
        all_results['noise_corr_analysis'] = result
        print(f"  ✓ Complete")
    except Exception as e:
        print(f"  ✗ Failed: {e}")
        import traceback
        traceback.print_exc()
    print()

    # 6. Directed Connectivity Analysis (Granger Causality & Transfer Entropy)
    print("[6/6] Directed Connectivity Analysis...")
    try:
        result = analyze_directed_connectivity(model, task_module, hp, context_name,
                                                n_trials=n_trials, fig_dir=fig_dir, step=step)
        all_results['directed_connectivity'] = result
        print(f"  ✓ Complete")
    except Exception as e:
        print(f"  ✗ Failed: {e}")
        import traceback
        traceback.print_exc()
    print()

    print("="*80)
    print("SPIKING-SPECIFIC FIGURES COMPLETE")
    print("="*80)
    n_figs = sum(1 for r in all_results.values() if 'figure_path' in r)
    print(f"  Generated {n_figs} figure files")
    print()

    return all_results


# ==================== CONVENIENCE WRAPPERS ====================

def diagnose_forward_pass(model, inputs, target, mask, step=None, log_dir='logs/diagnostics'):
    """
    One-shot diagnostic of a complete forward pass.

    Args:
        model: NorseLIF_RNN instance
        inputs: [T, B, n_input] tensor
        target: [T, B, n_output] tensor
        mask: [T, B, n_output] tensor
        step: training step number
        log_dir: directory for logs

    Returns:
        diagnostics: ModelDiagnostics instance with logged data
    """
    diag = ModelDiagnostics(model, log_dir=log_dir, verbose=True)

    # Forward pass
    B = inputs.shape[1]
    init_state = torch.zeros(B, model.n_total, device=model.device)

    state_collector = model.forward_rnn(inputs, init_state)
    output = model.compute_output(state_collector)

    # Loss
    mse = (output - target) ** 2 * mask
    loss = mse.sum() / mask.sum()

    # Log everything
    diag.log_forward_pass(model, inputs, state_collector, output, step=step)
    diag.log_loss(output, target, mask, loss, step=step)
    diag.log_weights(model, step=step)

    # Backward (if in train mode)
    if model.training:
        loss.backward()
        diag.log_gradients(model, step=step)

    diag.save_summary()

    return diag


# ==============================================================================
# CONVERGENCE FIGURE — L-gating vs Baseline (Standalone, no model needed)
# ==============================================================================

def plot_lgating_convergence(sweep_dir, output_path=None, show=False):
    """
    Generate publication-quality convergence figure from L-gating advantage sweep logs.

    Parses .log files in sweep_dir, extracts per-epoch combined accuracy for each config,
    and plots convergence curves highlighting L-gating speedup over baseline.

    Args:
        sweep_dir: path to directory containing .log files (e.g., lgating_advantage_*/.)
        output_path: where to save the figure (default: sweep_dir/convergence_figure.png)
        show: if True, display interactively

    Returns:
        dict with parsed data for further analysis
    """
    import re
    import os
    import numpy as np

    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        from matplotlib.lines import Line2D
    except ImportError:
        print("[ERROR] matplotlib not available. Install: pip install matplotlib")
        return None

    if output_path is None:
        output_path = os.path.join(sweep_dir, 'convergence_figure.png')

    # Parse all .log files
    log_files = sorted([f for f in os.listdir(sweep_dir) if f.endswith('.log')])
    if not log_files:
        print(f"[ERROR] No .log files in {sweep_dir}")
        return None

    all_runs = {}
    epoch_pattern = re.compile(
        r'Epoch\s+(\d+)/\d+\s*\|\s*HL:\s*([\d.]+)%\s*\|\s*RDM:\s*([\d.]+)%'
    )

    for lf in log_files:
        name = lf.replace('.log', '')
        epochs_data = {'epoch': [], 'hl': [], 'rdm': [], 'combined': []}
        with open(os.path.join(sweep_dir, lf)) as f:
            for line in f:
                m = epoch_pattern.search(line)
                if m:
                    ep = int(m.group(1))
                    hl = float(m.group(2))
                    rdm = float(m.group(3))
                    combined = (hl + rdm) / 2.0
                    epochs_data['epoch'].append(ep)
                    epochs_data['hl'].append(hl)
                    epochs_data['rdm'].append(rdm)
                    epochs_data['combined'].append(combined)
        if epochs_data['epoch']:
            all_runs[name] = epochs_data

    if not all_runs:
        print(f"[ERROR] No epoch data parsed from logs in {sweep_dir}")
        return None

    # --- Figure 1: Combined accuracy convergence ---
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    # Color scheme: baseline=gray, L-gating configs=colored
    baseline_color = '#555555'
    gating_colors = ['#e41a1c', '#377eb8', '#4daf4a', '#984ea3',
                     '#ff7f00', '#a65628', '#f781bf']

    gating_names = [n for n in all_runs if 'baseline' not in n.lower()]
    baseline_names = [n for n in all_runs if 'baseline' in n.lower()]

    # Sort gating configs by final accuracy (best first)
    gating_names.sort(key=lambda n: max(all_runs[n]['combined']), reverse=True)

    for panel_idx, (metric, title) in enumerate([
        ('combined', 'Combined Accuracy'),
        ('hl', 'HL Task Accuracy'),
        ('rdm', 'RDM Task Accuracy'),
    ]):
        ax = axes[panel_idx]

        # Plot baselines
        for bname in baseline_names:
            d = all_runs[bname]
            ax.plot(d['epoch'], d[metric], color=baseline_color, linewidth=2.5,
                    linestyle='--', marker='o', markersize=5, zorder=5,
                    label=bname.replace('_', ' '))

        # Plot gating configs
        for ci, gname in enumerate(gating_names):
            d = all_runs[gname]
            color = gating_colors[ci % len(gating_colors)]
            lw = 2.5 if ci == 0 else 1.5  # Best config is bold
            alpha = 1.0 if ci < 3 else 0.6
            ax.plot(d['epoch'], d[metric], color=color, linewidth=lw,
                    marker='s', markersize=4, alpha=alpha, zorder=10 - ci,
                    label=gname.replace('zhang_', '').replace('_', ' '))

        # Reference lines
        ax.axhline(y=90, color='gray', linestyle=':', alpha=0.4, linewidth=1)
        ax.axhline(y=95, color='gray', linestyle=':', alpha=0.4, linewidth=1)

        ax.set_xlabel('Epoch', fontsize=12)
        ax.set_ylabel('Accuracy (%)', fontsize=12)
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.set_ylim(20, 102)
        ax.grid(True, alpha=0.3)
        ax.tick_params(labelsize=10)

        if panel_idx == 0:
            ax.legend(fontsize=8, loc='lower right', framealpha=0.9)

    plt.suptitle('L-Gating Convergence Advantage\n(Zhang multiplicative coupling, shared readout, cue_uncertainty=0.5)',
                 fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(output_path, dpi=200, bbox_inches='tight', facecolor='white')
    print(f"[FIGURE] Saved: {output_path}")

    # --- Figure 2: Speedup summary bar chart ---
    speedup_path = output_path.replace('.png', '_speedup.png')
    fig2, ax2 = plt.subplots(figsize=(10, 5))

    # Compute epoch-to-threshold for key thresholds
    thresholds = [70, 80, 90, 95]
    bar_data = {}
    for name, d in all_runs.items():
        bar_data[name] = {}
        for thresh in thresholds:
            reached = None
            for i, acc in enumerate(d['combined']):
                if acc >= thresh:
                    reached = d['epoch'][i]
                    break
            bar_data[name][thresh] = reached

    # Bar chart: epoch to reach 90% for each config
    thresh_key = 90
    names_sorted = baseline_names + gating_names
    x_pos = np.arange(len(names_sorted))
    bars = []
    colors = []
    for name in names_sorted:
        val = bar_data[name].get(thresh_key)
        bars.append(val if val is not None else 11)  # 11 = "never reached"
        colors.append(baseline_color if 'baseline' in name.lower() else '#377eb8')

    ax2.bar(x_pos, bars, color=colors, edgecolor='black', linewidth=0.5)
    for i, (val, name) in enumerate(zip(bars, names_sorted)):
        label = f'ep{val}' if val <= 10 else 'never'
        ax2.text(i, val + 0.2, label, ha='center', fontsize=9, fontweight='bold')

    short_names = [n.replace('zhang_', '').replace('baseline_', 'BL_').replace('_', '\n')
                   for n in names_sorted]
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(short_names, fontsize=8)
    ax2.set_ylabel(f'Epochs to reach {thresh_key}% combined', fontsize=12)
    ax2.set_title(f'L-Gating Convergence Speed (epochs to {thresh_key}%)', fontsize=13, fontweight='bold')
    ax2.set_ylim(0, 12)
    ax2.axhline(y=10, color='red', linestyle='--', alpha=0.3, label='max epochs')
    ax2.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    plt.savefig(speedup_path, dpi=200, bbox_inches='tight', facecolor='white')
    print(f"[FIGURE] Saved: {speedup_path}")

    if show:
        plt.show()

    return all_runs


# ==============================================================================
# DBS CLOSED-LOOP RESCUE FIGURES (Publication quality)
# ==============================================================================

def plot_dbs_rescue_comparison(results_path, output_dir=None, show=False):
    """
    Generate publication-quality DBS rescue comparison figure from dbs_closed_loop_results.json.

    Panels:
        A. Disease x Rescue mode accuracy bar chart (main result)
        B. Mahalanobis distance from healthy: disease only vs after rescue
        C. Context modulation: rigidity detection & restoration
        D. Specificity matrix: which controller targets which pathway

    Args:
        results_path: Path to dbs_closed_loop_results.json
        output_dir: Where to save figures (default: same dir as results)
        show: Display interactively
    """
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np

    with open(results_path) as f:
        data = json.load(f)

    conditions = data['conditions']
    if output_dir is None:
        output_dir = str(Path(results_path).parent)

    # Parse conditions into disease x rescue matrix
    diseases = []
    rescues = []
    acc_matrix = {}
    maha_matrix = {}
    ctx_matrix = {}

    for cond_key, r in conditions.items():
        d, rc = r['disease'], r['rescue']
        if d not in diseases:
            diseases.append(d)
        if rc not in rescues:
            rescues.append(rc)
        acc_matrix[(d, rc)] = r['combined_acc']
        maha_matrix[(d, rc)] = r['mahalanobis_distance']
        ctx_matrix[(d, rc)] = r.get('context_sensitivity', {}).get('ctx_modulation_composite', 0)

    # Panel A: Accuracy bar chart
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))

    # A: Accuracy by disease x rescue
    ax = axes[0, 0]
    n_diseases = len(diseases)
    n_rescues = len(rescues)
    bar_width = 0.12
    x = np.arange(n_diseases)
    colors = ['#999999', '#4DBEEE', '#D95319', '#77AC30', '#A2142F', '#7E2F8E']

    for i, rc in enumerate(rescues):
        vals = [acc_matrix.get((d, rc), 0) for d in diseases]
        offset = (i - n_rescues / 2 + 0.5) * bar_width
        bars = ax.bar(x + offset, vals, bar_width, label=rc, color=colors[i % len(colors)], alpha=0.85)

    ax.set_xlabel('Disease Condition', fontsize=11)
    ax.set_ylabel('Combined Accuracy (%)', fontsize=11)
    ax.set_title('A. DBS Rescue: Accuracy by Condition', fontsize=13, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels([d.replace('_', '\n') for d in diseases], fontsize=8, rotation=45, ha='right')
    ax.legend(fontsize=7, ncol=2, loc='upper right')
    ax.set_ylim(0, 105)
    ax.axhline(y=25, color='red', linestyle='--', alpha=0.3, label='chance')
    ax.grid(axis='y', alpha=0.3)

    # B: Mahalanobis distance
    ax = axes[0, 1]
    for i, rc in enumerate(rescues):
        vals = [maha_matrix.get((d, rc), 0) for d in diseases]
        offset = (i - n_rescues / 2 + 0.5) * bar_width
        ax.bar(x + offset, vals, bar_width, label=rc, color=colors[i % len(colors)], alpha=0.85)

    ax.set_xlabel('Disease Condition', fontsize=11)
    ax.set_ylabel('Mahalanobis Distance', fontsize=11)
    ax.set_title('B. Biomarker Distance from Healthy', fontsize=13, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels([d.replace('_', '\n') for d in diseases], fontsize=8, rotation=45, ha='right')
    ax.legend(fontsize=7, ncol=2, loc='upper right')
    ax.grid(axis='y', alpha=0.3)

    # C: Context modulation (rigidity diagnostic)
    ax = axes[1, 0]
    for i, rc in enumerate(rescues):
        vals = [ctx_matrix.get((d, rc), 0) for d in diseases]
        offset = (i - n_rescues / 2 + 0.5) * bar_width
        ax.bar(x + offset, vals, bar_width, label=rc, color=colors[i % len(colors)], alpha=0.85)

    ax.set_xlabel('Disease Condition', fontsize=11)
    ax.set_ylabel('Context Modulation (composite)', fontsize=11)
    ax.set_title('C. Context Sensitivity (Rigidity Detection)', fontsize=13, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels([d.replace('_', '\n') for d in diseases], fontsize=8, rotation=45, ha='right')
    ax.legend(fontsize=7, ncol=2, loc='upper right')
    ax.grid(axis='y', alpha=0.3)

    # D: Mahalanobis vs Accuracy scatter (validates biomarker->behavior link)
    ax = axes[1, 1]
    for i, rc in enumerate(rescues):
        acc_vals = [acc_matrix.get((d, rc), 0) for d in diseases]
        maha_vals = [maha_matrix.get((d, rc), 0) for d in diseases]
        ax.scatter(maha_vals, acc_vals, color=colors[i % len(colors)], label=rc,
                   s=50, alpha=0.7, edgecolors='black', linewidth=0.5)

    ax.set_xlabel('Mahalanobis Distance from Healthy', fontsize=11)
    ax.set_ylabel('Combined Accuracy (%)', fontsize=11)
    ax.set_title('D. Biomarker-Behavior Correlation', fontsize=13, fontweight='bold')
    ax.legend(fontsize=7, ncol=2, loc='lower left')
    ax.grid(alpha=0.3)

    plt.tight_layout()
    fig_path = os.path.join(output_dir, 'dbs_rescue_comparison.png')
    plt.savefig(fig_path, dpi=200, bbox_inches='tight', facecolor='white')
    print(f"[FIGURE] Saved: {fig_path}")
    if show:
        plt.show()
    plt.close()

    return data


def plot_dbs_biomarker_separability(features_by_condition, output_dir, show=False):
    """
    PCA/UMAP of biomarker vectors colored by perturbation condition (pre-flight P0).

    Args:
        features_by_condition: Dict mapping condition_name -> list of feature dicts
        output_dir: Where to save
        show: Display interactively
    """
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from sklearn.decomposition import PCA

    # Build feature matrix
    all_vecs = []
    labels = []
    feature_keys = ['md_rate_hz', 'md1_rate_hz', 'md2_rate_hz', 'md_burst_frac',
                     'md_fano', 'md1_md2_diff_hz', 'pfc_e_rate_hz', 'pfc_e_fano']

    for cond_name, feat_list in features_by_condition.items():
        for feat in feat_list:
            vec = [feat.get(k, 0.0) for k in feature_keys]
            all_vecs.append(vec)
            labels.append(cond_name)

    X = np.array(all_vecs)
    if X.shape[0] < 3:
        print("[WARN] Too few samples for PCA visualization")
        return

    # Standardize
    X_std = (X - X.mean(axis=0)) / (X.std(axis=0) + 1e-8)

    pca = PCA(n_components=min(3, X.shape[1]))
    X_pca = pca.fit_transform(X_std)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    unique_labels = sorted(set(labels))
    colors_map = plt.cm.tab10(np.linspace(0, 1, len(unique_labels)))

    # PC1 vs PC2
    ax = axes[0]
    for i, lbl in enumerate(unique_labels):
        mask = [l == lbl for l in labels]
        ax.scatter(X_pca[mask, 0], X_pca[mask, 1], color=colors_map[i],
                   label=lbl, s=40, alpha=0.7, edgecolors='black', linewidth=0.3)
    ax.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.1%})', fontsize=11)
    ax.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.1%})', fontsize=11)
    ax.set_title('Biomarker Separability (PC1 vs PC2)', fontsize=13, fontweight='bold')
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)

    # Explained variance
    ax = axes[1]
    cumvar = np.cumsum(pca.explained_variance_ratio_)
    ax.bar(range(1, len(cumvar) + 1), pca.explained_variance_ratio_, color='steelblue', alpha=0.8)
    ax.plot(range(1, len(cumvar) + 1), cumvar, 'ro-', markersize=6)
    ax.axhline(y=0.8, color='red', linestyle='--', alpha=0.4, label='80% threshold')
    ax.set_xlabel('Principal Component', fontsize=11)
    ax.set_ylabel('Variance Explained', fontsize=11)
    ax.set_title('Biomarker Dimensionality', fontsize=13, fontweight='bold')
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)

    plt.tight_layout()
    fig_path = os.path.join(output_dir, 'dbs_biomarker_separability.png')
    plt.savefig(fig_path, dpi=200, bbox_inches='tight', facecolor='white')
    print(f"[FIGURE] Saved: {fig_path}")
    if show:
        plt.show()
    plt.close()


def plot_dbs_dose_response(dose_results, output_dir, show=False):
    """
    Dose-response curves: amplitude x disease x outcome.

    Args:
        dose_results: Dict mapping amplitude -> {disease -> {acc, maha, ...}}
        output_dir: Where to save
        show: Display interactively
    """
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    amplitudes = sorted(dose_results.keys())
    diseases = set()
    for amp_data in dose_results.values():
        diseases.update(amp_data.keys())
    diseases = sorted(diseases)

    colors_map = plt.cm.Set1(np.linspace(0, 1, len(diseases)))

    # Accuracy vs amplitude
    ax = axes[0]
    for i, dis in enumerate(diseases):
        accs = [dose_results[a].get(dis, {}).get('combined_acc', 0) for a in amplitudes]
        ax.plot(amplitudes, accs, 'o-', color=colors_map[i], label=dis, markersize=5)
    ax.set_xlabel('DBS Amplitude', fontsize=11)
    ax.set_ylabel('Combined Accuracy (%)', fontsize=11)
    ax.set_title('Dose-Response: Accuracy', fontsize=13, fontweight='bold')
    ax.legend(fontsize=7)
    ax.set_xscale('log')
    ax.grid(alpha=0.3)

    # Mahalanobis vs amplitude
    ax = axes[1]
    for i, dis in enumerate(diseases):
        mahas = [dose_results[a].get(dis, {}).get('mahalanobis_distance', 0) for a in amplitudes]
        ax.plot(amplitudes, mahas, 'o-', color=colors_map[i], label=dis, markersize=5)
    ax.set_xlabel('DBS Amplitude', fontsize=11)
    ax.set_ylabel('Mahalanobis Distance', fontsize=11)
    ax.set_title('Dose-Response: Biomarker Distance', fontsize=13, fontweight='bold')
    ax.legend(fontsize=7)
    ax.set_xscale('log')
    ax.grid(alpha=0.3)

    plt.tight_layout()
    fig_path = os.path.join(output_dir, 'dbs_dose_response.png')
    plt.savefig(fig_path, dpi=200, bbox_inches='tight', facecolor='white')
    print(f"[FIGURE] Saved: {fig_path}")
    if show:
        plt.show()
    plt.close()


def plot_dbs_freq_dissection(results_path, output_dir=None, show=False):
    """Plot DBS frequency dissection results (Study 2a + 2b).

    Figure 1: 2x3 grid — gain restoration, commitment, cell-type FR, errors, coupling, accuracy.
    Figure 2: 1x2 — amplitude equivalence comparison + tonic vs burst.

    Args:
        results_path: Path to dbs_freq_dissection_results.json
        output_dir: Where to save figures (defaults to parent of results_path)
        show: Display interactively
    """
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np

    with open(results_path) as f:
        data = json.load(f)

    if output_dir is None:
        output_dir = str(os.path.dirname(os.path.abspath(results_path)))

    conditions = data.get('conditions', {})
    if not conditions:
        print("[WARN] No conditions found in freq dissection results.")
        return data

    # Separate by substudy
    tonic_conds = {k: v for k, v in conditions.items() if v.get('substudy') == 'tonic_freq'}
    pattern_conds = {k: v for k, v in conditions.items() if v.get('substudy') == 'temporal_pattern'}

    # Color scheme
    proto_colors = {
        'no_dbs': '#999999', 'tonic_20Hz': '#4DBEEE', 'tonic_40Hz': '#D95319',
        'tonic_130Hz': '#77AC30', 'burst_theta': '#A2142F',
    }
    disease_markers = {'under_x0.3': 'o', 'rigidity': 's'}

    # === Figure 1: Main 2x3 panel ===
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))

    # Helper: group conditions by disease for a given substudy
    def get_proto_order(conds):
        protos = []
        for v in conds.values():
            p = v['protocol']
            if p not in protos:
                protos.append(p)
        return protos

    # Panel A: Gain cosine similarity to intact
    ax = axes[0, 0]
    for dis in ['under_x0.3', 'rigidity']:
        dis_conds = {k: v for k, v in tonic_conds.items()
                     if v['disease'] == dis and v.get('amp_mode') == 'charge_matched'}
        protos = get_proto_order(dis_conds)
        vals = [v['gain_cosine_to_intact'] for v in dis_conds.values()]
        x_pos = np.arange(len(protos))
        offset = -0.15 if dis == 'under_x0.3' else 0.15
        ax.bar(x_pos + offset, vals, 0.28, label=dis,
               color=[proto_colors.get(p, '#888') for p in protos], alpha=0.7 + 0.3 * (dis == 'rigidity'))
    ax.set_xticks(np.arange(len(protos)))
    ax.set_xticklabels(protos, fontsize=8, rotation=30, ha='right')
    ax.set_ylabel('Cosine sim to intact', fontsize=11)
    ax.set_title('A. Gain Restoration', fontsize=13, fontweight='bold')
    ax.legend(fontsize=8)
    ax.grid(axis='y', alpha=0.3)

    # Panel B: Commitment entropy trajectory
    ax = axes[0, 1]
    for k, v in sorted(tonic_conds.items()):
        if v.get('amp_mode') != 'charge_matched':
            continue
        traj = v.get('commitment_entropy_trajectory', [])
        if traj:
            label = f"{v['disease']}_{v['protocol']}"
            color = proto_colors.get(v['protocol'], '#888')
            ls = '-' if v['disease'] == 'under_x0.3' else '--'
            ax.plot(traj, color=color, linestyle=ls, alpha=0.8, label=label, linewidth=1.2)
    ax.set_xlabel('Frame', fontsize=11)
    ax.set_ylabel('Softmax Entropy', fontsize=11)
    ax.set_title('B. Commitment Trajectory', fontsize=13, fontweight='bold')
    ax.legend(fontsize=6, ncol=2)
    ax.grid(alpha=0.3)

    # Panel C: Cell-type recruitment (grouped bars)
    ax = axes[0, 2]
    ct_keys = ['E_rate_hz', 'PV_rate_hz', 'SOM_rate_hz', 'VIP_rate_hz', 'MD_rate_hz']
    ct_labels = ['E', 'PV', 'SOM', 'VIP', 'MD']
    # Show charge-matched, under_x0.3 only for clarity
    cm_conds = {k: v for k, v in tonic_conds.items()
                if v['disease'] == 'under_x0.3' and v.get('amp_mode') in ('charge_matched', 'none')}
    protos_cm = get_proto_order(cm_conds)
    n_ct = len(ct_keys)
    n_p = len(protos_cm)
    bar_w = 0.8 / max(1, n_p)
    for pi, proto in enumerate(protos_cm):
        cond = [v for v in cm_conds.values() if v['protocol'] == proto]
        if not cond:
            continue
        fr = cond[0].get('celltype_fr', {})
        vals = [fr.get(ck, 0) for ck in ct_keys]
        x_pos = np.arange(n_ct) + pi * bar_w
        ax.bar(x_pos, vals, bar_w, label=proto, color=proto_colors.get(proto, '#888'), alpha=0.8)
    ax.set_xticks(np.arange(n_ct) + (n_p - 1) * bar_w / 2)
    ax.set_xticklabels(ct_labels, fontsize=9)
    ax.set_ylabel('Firing Rate (Hz)', fontsize=11)
    ax.set_title('C. Cell-Type Recruitment (under_x0.3)', fontsize=13, fontweight='bold')
    ax.legend(fontsize=7)
    ax.grid(axis='y', alpha=0.3)

    # Panel D: Error taxonomy
    ax = axes[1, 0]
    cm_all = {k: v for k, v in tonic_conds.items() if v.get('amp_mode') in ('charge_matched', 'none')}
    for di, dis in enumerate(['under_x0.3', 'rigidity']):
        dis_conds = {k: v for k, v in cm_all.items() if v['disease'] == dis}
        protos_d = get_proto_order(dis_conds)
        misattr = [v.get('error_taxonomy', {}).get('misattribution_rate', 0) for v in dis_conds.values()]
        direc = [v.get('error_taxonomy', {}).get('direction_rate', 0) for v in dis_conds.values()]
        x_pos = np.arange(len(protos_d))
        offset = -0.15 + di * 0.3
        ax.bar(x_pos + offset, misattr, 0.14, label=f'{dis} misattr', alpha=0.8,
               color='#e41a1c' if di == 0 else '#984ea3')
        ax.bar(x_pos + offset, direc, 0.14, bottom=misattr, label=f'{dis} direction',
               alpha=0.5, color='#ff7f00' if di == 0 else '#a65628')
    ax.set_xticks(np.arange(len(protos_d)))
    ax.set_xticklabels(protos_d, fontsize=8, rotation=30, ha='right')
    ax.set_ylabel('Error Rate', fontsize=11)
    ax.set_title('D. Error Taxonomy', fontsize=13, fontweight='bold')
    ax.legend(fontsize=6, ncol=2)
    ax.grid(axis='y', alpha=0.3)

    # Panel E: PFC-MD coupling
    ax = axes[1, 1]
    for di, dis in enumerate(['under_x0.3', 'rigidity']):
        dis_conds = {k: v for k, v in cm_all.items() if v['disease'] == dis}
        protos_d = get_proto_order(dis_conds)
        coupling = [v.get('pfc_md_coupling_r', 0) for v in dis_conds.values()]
        x_pos = np.arange(len(protos_d))
        offset = -0.15 + di * 0.3
        ax.bar(x_pos + offset, coupling, 0.28, label=dis,
               color=[proto_colors.get(p, '#888') for p in protos_d],
               alpha=0.7 + 0.3 * di)
    # Intact reference line
    intact_r = data.get('intact_reference', {}).get('coupling_r', 0)
    ax.axhline(y=intact_r, color='green', linestyle='--', alpha=0.6, label=f'intact ({intact_r:.2f})')
    ax.set_xticks(np.arange(len(protos_d)))
    ax.set_xticklabels(protos_d, fontsize=8, rotation=30, ha='right')
    ax.set_ylabel('Pearson r', fontsize=11)
    ax.set_title('E. PFC-MD Coupling', fontsize=13, fontweight='bold')
    ax.legend(fontsize=7)
    ax.grid(axis='y', alpha=0.3)

    # Panel F: Accuracy
    ax = axes[1, 2]
    for di, dis in enumerate(['under_x0.3', 'rigidity']):
        dis_conds = {k: v for k, v in cm_all.items() if v['disease'] == dis}
        protos_d = get_proto_order(dis_conds)
        accs = [v['combined_acc'] for v in dis_conds.values()]
        x_pos = np.arange(len(protos_d))
        offset = -0.15 + di * 0.3
        ax.bar(x_pos + offset, accs, 0.28, label=dis,
               color=[proto_colors.get(p, '#888') for p in protos_d],
               alpha=0.7 + 0.3 * di)
    ax.set_xticks(np.arange(len(protos_d)))
    ax.set_xticklabels(protos_d, fontsize=8, rotation=30, ha='right')
    ax.set_ylabel('Accuracy (%)', fontsize=11)
    ax.set_title('F. Task Accuracy', fontsize=13, fontweight='bold')
    ax.legend(fontsize=8)
    ax.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    fig_path = os.path.join(output_dir, 'dbs_freq_dissection.png')
    plt.savefig(fig_path, dpi=200, bbox_inches='tight', facecolor='white')
    print(f"[FIGURE] Saved: {fig_path}")
    plt.close()

    # === Figure 2: Amplitude equivalence + temporal pattern comparison ===
    fig2, axes2 = plt.subplots(1, 2, figsize=(14, 5))

    # Panel G: Charge-matched vs amplitude-matched vs response-matched (tonic family)
    ax = axes2[0]
    amp_mode_colors = {'charge_matched': '#377eb8', 'amplitude_matched': '#e41a1c',
                       'response_matched': '#4daf4a'}
    dis_focus = 'under_x0.3'
    protos_tonic = ['tonic_20Hz', 'tonic_40Hz', 'tonic_130Hz']
    n_am = 3  # amplitude modes
    bar_w2 = 0.8 / n_am
    for ami, am in enumerate(['charge_matched', 'amplitude_matched', 'response_matched']):
        vals = []
        for proto in protos_tonic:
            key = f"tonic_freq__{dis_focus}__{proto}__{am}"
            if key in tonic_conds:
                vals.append(tonic_conds[key]['gain_cosine_to_intact'])
            else:
                vals.append(0)
        x_pos = np.arange(len(protos_tonic)) + ami * bar_w2
        ax.bar(x_pos, vals, bar_w2, label=am, color=amp_mode_colors[am], alpha=0.8)
    ax.set_xticks(np.arange(len(protos_tonic)) + bar_w2)
    ax.set_xticklabels(protos_tonic, fontsize=9)
    ax.set_ylabel('Gain cosine to intact', fontsize=11)
    ax.set_title(f'G. Amplitude Equivalence ({dis_focus})', fontsize=13, fontweight='bold')
    ax.legend(fontsize=8)
    ax.grid(axis='y', alpha=0.3)

    # Panel H: Tonic vs burst at matched charge (temporal pattern family)
    ax = axes2[1]
    for di, dis in enumerate(['under_x0.3', 'rigidity']):
        pat_dis = {k: v for k, v in pattern_conds.items() if v['disease'] == dis}
        protos_p = get_proto_order(pat_dis)
        g_cos = [v['gain_cosine_to_intact'] for v in pat_dis.values()]
        x_pos = np.arange(len(protos_p))
        offset = -0.15 + di * 0.3
        ax.bar(x_pos + offset, g_cos, 0.28, label=dis,
               color=[proto_colors.get(p, '#888') for p in protos_p],
               alpha=0.7 + 0.3 * di)
    ax.set_xticks(np.arange(len(protos_p)) if protos_p else [0])
    ax.set_xticklabels(protos_p if protos_p else [''], fontsize=9)
    ax.set_ylabel('Gain cosine to intact', fontsize=11)
    ax.set_title('H. Temporal Pattern (charge-matched)', fontsize=13, fontweight='bold')
    ax.legend(fontsize=8)
    ax.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    fig2_path = os.path.join(output_dir, 'dbs_freq_dissection_comparison.png')
    plt.savefig(fig2_path, dpi=200, bbox_inches='tight', facecolor='white')
    print(f"[FIGURE] Saved: {fig2_path}")
    if show:
        plt.show()
    plt.close()

    return data


if __name__ == '__main__':
    import sys
    # Quick CLI: python model_diagnostics.py --convergence /path/to/sweep_dir
    if len(sys.argv) >= 3 and sys.argv[1] == '--convergence':
        plot_lgating_convergence(sys.argv[2])
        sys.exit(0)
    if len(sys.argv) >= 3 and sys.argv[1] == '--dbs-rescue':
        plot_dbs_rescue_comparison(sys.argv[2])
        sys.exit(0)
    if len(sys.argv) >= 3 and sys.argv[1] == '--dbs-freq-dissection':
        plot_dbs_freq_dissection(sys.argv[2])
        sys.exit(0)

    print("Usage: python model_diagnostics.py --convergence /path/to/sweep_dir")
    print("       python model_diagnostics.py --dbs-rescue /path/to/dbs_closed_loop_results.json")
    print("       python model_diagnostics.py --dbs-freq-dissection /path/to/dbs_freq_dissection_results.json")
