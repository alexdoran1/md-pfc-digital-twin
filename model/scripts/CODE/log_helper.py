#!/usr/bin/env python3
"""
Log Helper - Automatic log organization for SPIKING_MODEL project

This module provides utilities to automatically route logs to the correct folders
based on the type of experiment or analysis being run.

Usage:
    from log_helper import get_log_path

    # In your training script:
    log_path = get_log_path('training', experiment_name='phase2_coherence', seed=42)
    # Returns: logs/experiments/coherence_aware/phase2_coherence_seed42/

    # In your analysis script:
    log_path = get_log_path('analysis', analysis_type='psychometric')
    # Returns: logs/analysis/psychometric/
"""

import os
from pathlib import Path
from datetime import datetime

# Base logs directory
LOGS_BASE = Path(__file__).parent / "logs"

# Log folder structure
LOG_ROUTES = {
    # Production checkpoints (keep these!)
    'production': LOGS_BASE / 'production',
    'phase2_gated': LOGS_BASE / 'phase2_gated',

    # Experiments (training runs with variations)
    'coherence_aware': LOGS_BASE / 'experiments' / 'coherence_aware',
    'pfc_only': LOGS_BASE / 'experiments' / 'pfc_only',
    'coherence_FIXED': LOGS_BASE / 'experiments' / 'coherence_FIXED',
    'experiment': LOGS_BASE / 'experiments',  # Generic experiments

    # Analysis (post-hoc analysis of trained models)
    'analysis': LOGS_BASE / 'analysis',
    'psychometric': LOGS_BASE / 'analysis' / 'psychometric',
    'md_causal': LOGS_BASE / 'analysis' / 'md_causal',
    'comprehensive': LOGS_BASE / 'analysis' / 'comprehensive',

    # Comparisons (model vs model)
    'comparison': LOGS_BASE / 'comparisons',

    # Verification (quick checks, smoke tests)
    'verification': LOGS_BASE / 'verification',

    # Development (temporary/debug logs)
    'dev': LOGS_BASE / 'dev',
    'debug': LOGS_BASE / 'dev' / 'debug',
}


def get_log_path(category, experiment_name=None, seed=None, timestamp=True,
                 analysis_type=None, create_dir=True):
    """
    Get the appropriate log directory path based on experiment type.

    Args:
        category: One of:
            - 'production': For production-ready checkpoints (89.1% model, etc.)
            - 'phase2_gated': Active phase2_gated development
            - 'coherence_aware': Coherence-aware training experiments
            - 'pfc_only': PFC-only (no MD) experiments
            - 'coherence_FIXED': Fixed coherence experiments
            - 'experiment': Generic experiment (will create timestamped folder)
            - 'analysis': Post-hoc analysis (specify analysis_type)
            - 'comparison': Model comparison runs
            - 'verification': Quick verification/smoke tests
            - 'dev': Development/debug logs

        experiment_name: Optional experiment name (e.g., 'phase2_coherence')
        seed: Optional seed number (will be appended to directory name)
        timestamp: If True, append timestamp to directory name (default: True for non-production)
        analysis_type: For category='analysis', specify: 'psychometric', 'md_causal', 'comprehensive'
        create_dir: If True, create the directory if it doesn't exist

    Returns:
        Path object pointing to the log directory

    Examples:
        >>> get_log_path('coherence_aware', seed=42)
        logs/experiments/coherence_aware/run_20251112_110530_seed42/

        >>> get_log_path('analysis', analysis_type='psychometric')
        logs/analysis/psychometric/

        >>> get_log_path('production')
        logs/production/
    """

    # Handle analysis subcategories
    if category == 'analysis' and analysis_type:
        if analysis_type in LOG_ROUTES:
            base_path = LOG_ROUTES[analysis_type]
        else:
            base_path = LOG_ROUTES['analysis'] / analysis_type
    else:
        # Get base path from routes
        base_path = LOG_ROUTES.get(category, LOG_ROUTES['dev'])

    # Build directory name
    dir_parts = []

    if experiment_name:
        dir_parts.append(experiment_name)

    if timestamp and category not in ['production', 'phase2_gated']:
        dir_parts.append(datetime.now().strftime('%Y%m%d_%H%M%S'))

    if seed is not None:
        dir_parts.append(f'seed{seed}')

    # Construct full path
    if dir_parts:
        if category in ['coherence_aware', 'pfc_only', 'coherence_FIXED']:
            # For these, use pattern: phase2_{category}_seed{X}
            if experiment_name and 'phase2' in experiment_name:
                full_path = base_path / f"{experiment_name}_seed{seed}" if seed else base_path / experiment_name
            else:
                full_path = base_path / '_'.join(dir_parts)
        else:
            full_path = base_path / '_'.join(dir_parts)
    else:
        full_path = base_path

    # Create directory if requested
    if create_dir:
        full_path.mkdir(parents=True, exist_ok=True)

    return full_path


def get_log_file(category, filename=None, **kwargs):
    """
    Get a complete log file path (directory + filename).

    Args:
        category: Log category (see get_log_path)
        filename: Log filename (if None, generates one)
        **kwargs: Passed to get_log_path

    Returns:
        Path object pointing to the log file

    Examples:
        >>> get_log_file('coherence_aware', 'training.log', seed=42)
        logs/experiments/coherence_aware/run_20251112_110530_seed42/training.log
    """
    log_dir = get_log_path(category, **kwargs)

    if filename is None:
        # Generate default filename
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = f"{category}_{timestamp}.log"

    return log_dir / filename


def cleanup_empty_dirs(base_path=None):
    """
    Remove empty directories in the logs folder.

    Args:
        base_path: Base path to clean (default: LOGS_BASE)
    """
    if base_path is None:
        base_path = LOGS_BASE

    base_path = Path(base_path)

    # Walk bottom-up to catch nested empty directories
    for dirpath, dirnames, filenames in os.walk(base_path, topdown=False):
        dirpath = Path(dirpath)

        # Skip protected directories
        if any(protected in str(dirpath) for protected in ['production', 'phase2_gated', 'archive_old_logs']):
            continue

        # Check if directory is empty
        if not any(dirpath.iterdir()):
            try:
                dirpath.rmdir()
                print(f"Removed empty directory: {dirpath.relative_to(LOGS_BASE)}")
            except OSError:
                pass


def print_log_structure():
    """Print the current log folder structure."""
    print("Log Folder Structure:")
    print("=" * 60)
    print(f"Base: {LOGS_BASE}")
    print()

    for category, path in sorted(LOG_ROUTES.items()):
        exists = "✓" if path.exists() else "✗"
        print(f"{exists} {category:20s} → {path.relative_to(LOGS_BASE.parent)}")


# Example usage patterns
USAGE_EXAMPLES = """
Usage Examples
==============

1. Phase 2 Gated Training (Production)
---------------------------------------
from log_helper import get_log_path

log_dir = get_log_path('phase2_gated')
checkpoint_path = log_dir / 'gated_readout_checkpoint.pt'

# Save logs to: logs/phase2_gated/


2. Coherence-Aware Experiment
------------------------------
log_dir = get_log_path('coherence_aware', experiment_name='phase2_coherence', seed=42)

# Creates: logs/experiments/coherence_aware/phase2_coherence_seed42/


3. Psychometric Analysis
-------------------------
log_dir = get_log_path('analysis', analysis_type='psychometric')
results_file = log_dir / 'psychometric_curves.png'

# Saves to: logs/analysis/psychometric/


4. Model Comparison
-------------------
log_file = get_log_file('comparison', 'pfc_vs_pfcmd.log', timestamp=True)

# Creates: logs/comparisons/pfc_vs_pfcmd_20251112_110530.log


5. Quick Verification
---------------------
log_dir = get_log_path('verification', experiment_name='smoke_test', timestamp=True)

# Creates: logs/verification/smoke_test_20251112_110530/


6. Debug/Development
--------------------
log_dir = get_log_path('dev', experiment_name='test_feature_X')

# Creates: logs/dev/test_feature_X/
"""


if __name__ == '__main__':
    # When run directly, show structure and examples
    print_log_structure()
    print("\n" + USAGE_EXAMPLES)

    # Optionally clean up empty directories
    import sys
    if '--cleanup' in sys.argv:
        print("\nCleaning up empty directories...")
        cleanup_empty_dirs()
