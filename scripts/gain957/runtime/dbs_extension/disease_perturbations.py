"""Model-derived MD perturbations (P1-P4).

All operate on an already-loaded NorseLIF_RNN model without modifying training logic.
P1, P2 are static weight modifications applied once at load.
P3, P4 are per-substep callables installed as `model._disease_perturbation`.

The model's forward_rnn checks for `model._disease_perturbation` at the DBS injection
callsite (same hook pattern). The callable signature is:

    fn(model, frame_idx, substep_idx, md_spikes_prev) -> Optional[Tensor[1, n_md]]

The returned tensor is added to the MD slice of `i_total` (same path as DBS injection).
Return None to skip injection on that substep.

Usage from train.py eval_only path:

    from scripts.OUTPUT.dbs_extension.disease_perturbations import apply_perturbation
    apply_perturbation(model, name='reduced_mult', strength=0.6)
    # static perts: weights already modified; hook may also be installed
    # ... run eval ...
    clear_perturbation(model)
"""
from __future__ import annotations

from typing import Optional, Callable
import torch
import os
import numpy as np


PERTURBATION_NAMES = ('none', 'reduced_mult', 'reduced_add', 'burst_dampen', 'md_noise', 'pv_hypo', 'md_drive_reduction', 'schizo_composite', 'mult_add_lesion', 'ei_imbalance', 'ei_imbalance_pv', 'ei_imbalance_all', 'ei_imbalance_pv_pfc', 'md_hypofunction', 'md_excitability', 'md_inhibition_up', 'pv_output_hypo',
                      # [2026-09-11, SCZ_MODELING, matrix 34.122] literature-accurate variants, opt-in.
                      # The originals above are UNCHANGED so every existing dump keeps its meaning.
                      'ei_imbalance_cellwise', 'ei_imbalance_pv_cellwise', 'ei_imbalance_pv_pfc_cellwise',
                      'md_pv_contact_loss', 'md_pv_contact_loss_syn',
                      # [2026-09-14, paper-plan lane] fourth Figure 3 mechanism: pyramidal synaptic gain loss (E -> E scaling).
                      'pyr_synaptic_gain_loss',
                      # [2026-09-15] partial DREADD expression: Parnaudeau's transgene reached 27 +/- 6 % of MD
                      # neurons and their headline statistic is a FRACTION OF UNITS, which a uniform scalar cannot move.
                      'md_excitability_partial', 'md_excitability_uniform',
                      # [2026-10-01, DBS chat W2] pattern-loss and named operator faults (see FAULT_CLASS).
                      'md2_gain_row_permute', 'md2_input_row_permute', 'md_cue_flatten', 'md_cue_flatten_cells',
                      'gain_half', 'drive_half',
                      # [2026-10-05, validation chat, WORKPC_JOB step 4] input LOSS that changes WHICH MD2 cells are driven.
                      'md2_input_patchy_loss')

# [EI-IMBALANCE 2026-08-16, FAULT lane] Fixed RNG seed for the connection-removal priority
# ranking. Held constant so the severity ladder is NESTED (s=0.90 removes a strict superset of
# what s=0.80 removes) and severity is therefore an ordered variable rather than an independent
# random draw per cell. Changing it changes every severity in the ladder at once.
EI_PRIORITY_SEED = 20260816


def _get_idx(model, name):
    """Pull a cell-type index tensor from model.idx dict. Returns None if cell-types not used."""
    idx_dict = getattr(model, 'idx', None)
    if idx_dict is None:
        return None
    return idx_dict.get(name, None)


def _save_original_weights(model, attr_names):
    """Cache original weight tensors so clear_perturbation can restore them."""
    if not hasattr(model, '_disease_orig_weights'):
        model._disease_orig_weights = {}
    for attr in attr_names:
        if attr in model._disease_orig_weights:
            continue
        param = getattr(model, attr, None)
        if param is None:
            continue
        model._disease_orig_weights[attr] = param.data.clone()


def _restore_original_weights(model):
    """Restore any cached weights."""
    cache = getattr(model, '_disease_orig_weights', None)
    if cache is None:
        return
    for attr, orig in cache.items():
        param = getattr(model, attr, None)
        if param is None:
            continue
        param.data.copy_(orig)
    model._disease_orig_weights = {}


def _p1_reduced_mult(model, strength: float) -> dict:
    """Scale the entire multiplicative coupling matrix W_MD_to_pfc by (1 - strength).

    Verified empirically that scaling just PV-target columns leaves performance
    intact because the gain modulation operates across all 316 post-synaptic neurons.
    Scaling the whole matrix is equivalent to the documented `--hybrid_mult_off`
    ablation (Mult OFF -> -11.6pp on hybrid late-cue per MEMORY).

    Applies to mult and hybrid checkpoints. No-op on baseline_shared and additive.
    """
    if not hasattr(model, 'W_MD_to_pfc'):
        return {'applied': False, 'reason': 'no W_MD_to_pfc on this checkpoint'}
    # Only meaningful if the multiplicative pathway is in use (l_zhang + not pure additive).
    is_mult_pathway = getattr(model, 'l_zhang', False) and not (
        getattr(model, 'l_additive', False) and not getattr(model, 'l_hybrid', False)
    )
    if not is_mult_pathway:
        return {'applied': False, 'reason': 'no multiplicative pathway active on this checkpoint'}

    _save_original_weights(model, ['W_MD_to_pfc'])
    scale = 1.0 - float(strength)
    with torch.no_grad():
        model.W_MD_to_pfc.data.mul_(scale)
    return {
        'applied': True,
        'attr': 'W_MD_to_pfc',
        'scope': 'full_matrix',
        'scale': scale,
    }


def _p2_reduced_add(model, strength: float) -> dict:
    """Scale the entire additive coupling matrix by (1 - strength).

    On hybrid: scales W_MD_to_PFC_add (separate additive parameter, hybrid-only).
    On additive: W_MD_to_pfc IS the additive projection, so scales it.
    On mult/baseline: no-op.

    Matches the documented `--hybrid_add_off` ablation (Add OFF -> -74.1pp on hybrid).
    """
    is_hybrid = getattr(model, 'l_hybrid', False) and hasattr(model, 'W_MD_to_PFC_add')
    is_additive = getattr(model, 'l_additive', False) and not is_hybrid
    if not (is_hybrid or is_additive):
        return {'applied': False, 'reason': 'no additive pathway on this checkpoint'}

    attr = 'W_MD_to_PFC_add' if is_hybrid else 'W_MD_to_pfc'
    _save_original_weights(model, [attr])
    scale = 1.0 - float(strength)
    with torch.no_grad():
        getattr(model, attr).data.mul_(scale)
    return {
        'applied': True,
        'attr': attr,
        'scope': 'full_matrix',
        'scale': scale,
    }


def _p_mult_add_lesion(model, strength: float) -> dict:
    """MECHANISM CONTROL (2026-07-28, DBS-LOOP): cut BOTH MD->PFC arms in ONE call so the tonic-MD rescue
    cannot ride the intact additive arm. Applies reduced_mult@strength (scales W_MD_to_pfc) AND reduced_add@1.0
    (fully removes W_MD_to_PFC_add). Both weights are cached by _save_original_weights (accumulates), so
    clear_perturbation restores both. Must be a single perturbation name because apply_perturbation calls
    clear_perturbation before each apply (two separate calls would undo the first).

    Interpretation: if the closed loop STILL rescues switch_acc here, it works through the residual mult
    (driven harder) = restores the multiplicative operation; if it fails (unlike the mult-only fault), the
    earlier rescue rode the intact additive arm.
    """
    m = _p1_reduced_mult(model, strength)
    a = _p2_reduced_add(model, 1.0)
    return {
        'applied': bool(m.get('applied')) and bool(a.get('applied')),
        'mult': m, 'add': a,
        'note': 'reduced_mult@%.2f + reduced_add@1.0 (both MD->PFC arms cut; mechanism control)' % float(strength),
    }


class _BurstDampenHook:
    """P3 per-substep hook: inject -k * recent MD spike rate into MD i_total.

    Suppresses rapid follow-on spikes (bursts) while preserving tonic mean rate.
    Mechanism: maintain rolling MD spike count over last `window_substeps` substeps,
    inject negative current proportional to current rate.

    The hook is called from the model forward_rnn AFTER the previous substep's spikes
    are available via `md_spikes_prev` (shape [B, n_md]).
    """
    def __init__(self, strength: float, window_substeps: int = 10, gain: float = 5.0):
        self.strength = float(strength)
        self.window = int(window_substeps)
        self.gain = float(gain)
        self._buffer = None  # deque-like list of recent spike counts per neuron
        self.total_injections = 0

    def reset(self):
        self._buffer = None
        self.total_injections = 0

    def __call__(self, model, frame_idx, substep_idx, md_spikes_prev):
        # md_spikes_prev: [B, n_md] from previous substep, or None on the very first call.
        if md_spikes_prev is None:
            return None
        # Rolling buffer of last `window` substeps. Mean spike count per neuron per substep
        # is the per-neuron instantaneous rate (in spikes/substep).
        if self._buffer is None:
            self._buffer = [md_spikes_prev.detach()]
        else:
            self._buffer.append(md_spikes_prev.detach())
            if len(self._buffer) > self.window:
                self._buffer.pop(0)
        if len(self._buffer) < 2:
            return None
        recent_rate = torch.stack(self._buffer, dim=0).mean(dim=0)  # [B, n_md]
        injection = -self.strength * self.gain * recent_rate
        self.total_injections += 1
        return injection  # [B, n_md] — broadcast to MD slice


class _MDNoiseHook:
    """P4 per-substep hook: Gaussian noise into MD i_total."""
    def __init__(self, strength: float, std_at_strength_1: float = 1.5, seed: Optional[int] = None):
        self.strength = float(strength)
        self.std = float(std_at_strength_1) * float(strength)
        self.gen = torch.Generator()
        if seed is not None:
            self.gen.manual_seed(int(seed))
        self.total_injections = 0

    def reset(self):
        self.total_injections = 0

    def __call__(self, model, frame_idx, substep_idx, md_spikes_prev):
        if self.std == 0.0:
            return None
        # md_spikes_prev gives us batch size and n_md.
        if md_spikes_prev is None:
            # Fall back to model.n_md and infer batch from a model state. Skip on first call.
            return None
        noise = torch.randn(
            md_spikes_prev.shape,
            generator=self.gen,
            device='cpu',
        ).to(md_spikes_prev.device) * self.std
        self.total_injections += 1
        return noise



def _p_pv_hypo(model, strength: float) -> dict:
    """Eval-time PV hypofunction: scale E->PV recurrent weights by (1 - strength).

    Mirrors training-time --e_to_pv_scale (norse_lif_rnn.py:1146) which only
    applies during model construction; at eval the diseased state must be
    re-imposed on the trained weights. This is the runtime alternative the
    DBS section requires; e_to_pv_scale alone produces an intact network at
    eval (no perturbation applied), giving the flat 95% line bug.
    """
    if not hasattr(model, 'weight_hh') or not hasattr(model, 'idx'):
        return {'applied': False, 'reason': 'no weight_hh or idx on this checkpoint'}
    if 'E' not in model.idx or 'PV' not in model.idx:
        return {'applied': False, 'reason': 'no E or PV cell-types (baseline_shared?)'}

    _save_original_weights(model, ['weight_hh'])
    e_idx = model.idx['E']
    pv_idx = model.idx['PV']
    import torch as _torch
    if isinstance(e_idx, _torch.Tensor):
        e_idx_t = e_idx.to(model.weight_hh.device)
    else:
        e_idx_t = _torch.tensor(e_idx, device=model.weight_hh.device)
    if isinstance(pv_idx, _torch.Tensor):
        pv_idx_t = pv_idx.to(model.weight_hh.device)
    else:
        pv_idx_t = _torch.tensor(pv_idx, device=model.weight_hh.device)

    scale = float(1.0 - strength)
    mean_before = model.weight_hh.data[pv_idx_t[:, None], e_idx_t[None, :]].mean().item()
    model.weight_hh.data[pv_idx_t[:, None], e_idx_t[None, :]] *= scale
    mean_after = model.weight_hh.data[pv_idx_t[:, None], e_idx_t[None, :]].mean().item()

    return {
        'applied': True,
        'attr': 'weight_hh[PV, E]',
        'scale': scale,
        'mean_w_before': mean_before,
        'mean_w_after': mean_after,
        'n_PV': int(pv_idx_t.numel()),
        'n_E': int(e_idx_t.numel()),
    }



def _p_md_drive_reduction(model, strength: float) -> dict:
    """Joint scale of both MD->PFC arms by (1-strength). Mimics MD drive-reduction
    at the operator level (less MD input reaches PFC via both pathways equally).
    Different from P3 weight-zeroing because the perturbation is reachable: pushing
    MD harder via stim restores effective drive through the still-functional weights.

    ⚠️ [2026-09-11, matrix 34.122] SIGN PROBLEM, PARTIALLY ACCURATE. Scaling the gain arm pulls g
    toward softplus(bias) (~1) from BOTH sides, and this RAISES MD1 firing (+90% at 0.9 on s456,
    earlier measured run) instead of removing excitation. The mechanism is NOT established: an earlier
    note here said the additive arm is net-inhibitory, but on s456 W_MD_to_PFC_add is >= 0 everywhere
    (audit 2026-09-11), so any inhibition would be network-level, which needs a forward pass to show. It also leaves
    the channel-specific MD1->PV / MD2->VIP synapses in weight_hh untouched. Chun 2014 (its assigned
    thalamocortical-weakening anchor) is not in the corpus. For the held 22q11 anatomy use
    md_pv_contact_loss.
    """
    is_hybrid = getattr(model, 'l_hybrid', False) and hasattr(model, 'W_MD_to_PFC_add')
    is_mult = getattr(model, 'l_zhang', False) and hasattr(model, 'W_MD_to_pfc')
    if not (is_hybrid or is_mult):
        return {'applied': False, 'reason': 'no MD->PFC pathway on this checkpoint'}
    attrs = []
    if is_mult: attrs.append('W_MD_to_pfc')
    if is_hybrid: attrs.append('W_MD_to_PFC_add')
    _save_original_weights(model, attrs)
    scale = 1.0 - float(strength)
    with torch.no_grad():
        for a in attrs:
            getattr(model, a).data.mul_(scale)
    return {'applied': True, 'attrs': attrs, 'scope': 'joint_md_to_pfc', 'scale': scale}


def _p_schizo_composite(model, strength: float) -> dict:
    """Schizo as P1+P2+pv_hypo+joint-drive-reduction at clinically plausible weights.
    strength is the overall severity multiplier; individual components scaled by it.
    Decomposition: cortical-gain = pv_hypo 0.5*s; drive-reduction = joint 0.3*s.
    """
    s = float(strength)
    pv_s = 0.5 * s
    drive_s = 0.3 * s
    # Apply PV hypo (modifies weight_hh[PV,E])
    info_pv = _p_pv_hypo(model, pv_s)
    # Apply joint drive reduction (modifies W_MD_to_pfc and W_MD_to_PFC_add)
    info_drive = _p_md_drive_reduction(model, drive_s)
    return {
        'applied': info_pv.get('applied', False) or info_drive.get('applied', False),
        'pv_hypo_strength': pv_s,
        'md_drive_reduction_strength': drive_s,
        'pv_hypo_info': info_pv,
        'drive_reduction_info': info_drive,
    }


def _p_ei_imbalance(model, strength: float, source: str = 'SOM', targets: str = 'E',
                    selection: str = 'synapse') -> dict:
    """Cortical E/I imbalance by INCREASED CONNECTION SPARSITY of inhibitory -> excitatory synapses.

    IT IS SYNAPSE DELETION, NOT GRADED WEAKENING. A deleted synapse is set to EXACTLY zero and every
    surviving synapse keeps its trained weight, bit for bit. Verified by direct measurement on
    CANON_n1024_s42 E60 at severity 0.30: 14384 of 47947 PV->E synapses deleted, deleted entries
    exactly 0.0, survivors max|delta| = 0.0, no entry anywhere is merely scaled, and the rest of
    weight_hh (including every MD block) is untouched. The network is NOT retrained afterwards.

    ⚠️ SELECTION RULE IS OURS, NOT ZHANG'S. Zhang's Methods state that a percentage of connections is
    set to zero; they do NOT state in the text that the zeroed connections were chosen at random. We
    choose them by a fixed-seed random priority, which is a natural reading given their sparsity
    framing and Monte Carlo realisations, but it is an implementation choice and must be described as
    "increased connection sparsity" rather than as "Zhang's random synaptic deletion". Checking their
    released code would settle it; that has not been done.
    ✅ SETTLED 2026-09-11 (matrix 34.122): Zhang's released code is in this repo. Their operators
    rm_SOM_PC and rm_PV_PC (pfc-md/multi_4present_context/tools.py:275-281, 646-662; figure5.py:480
    uses percent_zeros=0.5) zero the outputs ONTO PC (E rows only; tools.py:720-728 builds the mask
    [post, pre]) of the FIRST int(n_source * p) source cells, BY INDEX. That is CELL-WISE silencing of
    whole presynaptic cells, not random single-synapse pruning. selection='cell' with targets='E'
    reproduces it exactly (ei_imbalance_cellwise, ei_imbalance_pv_cellwise). targets='PFC' with 'cell'
    (ei_imbalance_pv_pfc_cellwise) is Zhang's Methods-text "PV->PFC" reading with their cell rule, NOT a
    released operator; on s456 PV->SOM/VIP hold 0 synapses, so it equals PV->E plus PV->PV.
    Zhang RETRAINED thalamocortical weights after each lesion; these faults are acute (no retraining). selection='synapse' (the default, kept so existing dumps
    keep their meaning) is the diffuse pruning described above: same expected mass removed, different
    structure. The *_cellwise fault names select 'cell'.

    This is the Zhang et al. 2025 (Nat Commun 16:2640) method, implemented as they describe it.
    Their Fig 5 E/I-imbalance model: "this was done by increasing the sparsity of prefrontal
    SOM->Exc connections to reduce inhibition". Their Fig 9 schizophrenia model (Methods): "we
    further modified PV->PFC connectivity by setting a small percentage of connections to zeros,
    so that the PFC network with the new intra-cortical connectivity Wrec_new had cortical E/I
    imbalance or reduced inhibition". Both are the same operation on a different presynaptic
    population, so `source` selects it. The deficit is LESS INHIBITION onto pyramidal cells.

    MECHANISM. weight_hh[i, j] = connection FROM j TO i (norse_lif_rnn.py:1491), so I->E is
    weight_hh[E_rows, I_cols]. A fraction `strength` of the currently NONZERO entries in that
    block is set to zero. Only existing synapses are removed; zeros stay zero, and no sign is
    ever flipped, so Dale's law is preserved by construction.

    SEVERITY = the fraction of existing I->E synapses removed, in [0, 1]. It is a fraction on the
    same scale as the reduced_mult severity, so the two faults share one severity ladder.

    NESTED LADDER. Each existing synapse is given a fixed random priority from
    EI_PRIORITY_SEED, and the lowest-priority `strength` fraction is removed. Severity 0.90
    therefore removes a strict superset of severity 0.80 and the ladder is monotone in the
    connectivity actually deleted, not merely in a parameter. A per-severity independent draw
    would add draw noise to every rung and make a non-monotonic response ambiguous between the
    fault and the RNG.

    MEASURED ON CANONICAL HYBRID CANON_n1024_s42 E60 (weights read, no GPU): PV->E is 86.1%
    dense with mean |w| 0.00334 and SOM->E is 45.5% dense with mean |w| 0.00052, so PV->E
    carries ~92% of the inhibition arriving at E and SOM->E carries ~8%. VIP->E has ZERO
    connections in this architecture (VIP acts through SOM). Consequence: the literal Zhang
    Fig-5 choice (source='SOM') has little dynamic range in THIS model even though it is the
    faithful port, while source='PV' (their Fig 9 choice) is where the E/I lever actually is.
    Both are provided; do not assume the SOM version reproduces their effect size here.
    """
    if not hasattr(model, 'weight_hh') or getattr(model, 'idx', None) is None:
        return {'applied': False, 'reason': 'no weight_hh or cell-type idx on this checkpoint'}
    idx = model.idx
    src = str(source).upper()
    if src == 'ALL':
        src_names = [k for k in ('PV', 'SOM', 'VIP') if k in idx]
    else:
        src_names = [src]
    # targets = the POSTSYNAPTIC rows. 'E' is inhibition onto pyramidal cells only (Zhang Fig 5's
    # SOM->Exc). 'PFC' is inhibition onto EVERY prefrontal cell type, which is the literal reading of
    # their Fig 9 "PV->PFC connectivity", and it additionally removes PV->PV, PV->SOM and PV->VIP.
    # Those extra deletions are DISINHIBITORY on the interneurons themselves, so the net effect is not
    # a simple scaling of the E-only lesion and has to be measured rather than assumed.
    tgt = str(targets).upper()
    tgt_names = ['E'] if tgt == 'E' else [k for k in ('E', 'PV', 'SOM', 'VIP') if k in idx]
    missing = [k for k in src_names + tgt_names if k not in idx]
    if missing:
        return {'applied': False, 'reason': f'missing cell-type indices {missing}'}

    frac = float(strength)
    if not (0.0 < frac <= 1.0):
        return {'applied': False, 'reason': f'ei_imbalance severity must be in (0, 1]; got {frac}'}

    _save_original_weights(model, ['weight_hh'])
    dev = model.weight_hh.device
    e_t = torch.cat([
        (idx[k].to(dev) if isinstance(idx[k], torch.Tensor) else torch.tensor(idx[k], device=dev))
        for k in tgt_names
    ])
    src_t = torch.cat([
        (idx[k].to(dev) if isinstance(idx[k], torch.Tensor) else torch.tensor(idx[k], device=dev))
        for k in src_names
    ])

    if str(selection).lower() == 'cell':
        # ZHANG'S RELEASED OPERATOR (rm_SOM_PC / rm_PV_PC): silence ALL target outputs of the FIRST
        # int(n_source * strength) source cells, by index. int() is floor, as in their code.
        if len(src_names) != 1:
            return {'applied': False, 'reason': "selection='cell' needs ONE source population; "
                                                "Zhang has no all-interneuron cell operator"}
        n_src = int(src_t.numel())
        n_cells = int(n_src * frac)
        if n_cells == 0:
            return {'applied': False, 'reason': f'severity {frac} x {n_src} cells floors to 0 cells'}
        cells = src_t[:n_cells]
        with torch.no_grad():
            blk0 = model.weight_hh.data[e_t[:, None], src_t[None, :]].clone()
            n_exist = int((blk0 != 0).sum().item())
            if n_exist == 0:
                return {'applied': False,
                        'reason': f'{"+".join(src_names)}->{"+".join(tgt_names)} block has zero connections'}
            model.weight_hh.data[e_t[:, None], cells[None, :]] = 0.0
            blk1 = model.weight_hh.data[e_t[:, None], src_t[None, :]]
            sum_before, sum_after = float(blk0.sum().item()), float(blk1.sum().item())
            n_after = int((blk1 != 0).sum().item())
        return {
            'applied': True,
            'attr': 'weight_hh[%s, %s]' % ('+'.join(tgt_names), '+'.join(src_names)),
            'target_pops': tgt_names, 'source_pops': src_names,
            'method': 'silence_all_outputs_of_whole_source_cells',
            'selection_rule': 'cellwise_first_by_index_AS_ZHANG_RELEASED_CODE',
            'severity_frac_cells': frac, 'n_source_cells': n_src, 'n_cells_silenced': n_cells,
            'frac_cells_realised': float(n_cells / n_src),
            'n_synapses_existing': n_exist, 'n_synapses_removed': int(n_exist - n_after),
            'sum_w_before': sum_before, 'sum_w_after': sum_after,
            'inhibition_retained_frac': float(sum_after / sum_before) if sum_before != 0 else None,
            'n_E': int(e_t.numel()),
        }

    with torch.no_grad():
        blk = model.weight_hh.data[e_t[:, None], src_t[None, :]]
        nz = (blk != 0)
        n_exist = int(nz.sum().item())
        if n_exist == 0:
            return {'applied': False,
                    'reason': f'{"+".join(src_names)}->E block has zero existing connections'}
        sum_before = float(blk.sum().item())
        absmean_before = float(blk[nz].abs().mean().item())

        # Fixed-priority ranking over the EXISTING synapses -> nested severity ladder.
        gen = np.random.default_rng(EI_PRIORITY_SEED)
        prio = torch.from_numpy(gen.random(n_exist)).to(dev)
        n_cut = int(round(frac * n_exist))
        n_cut = max(0, min(n_exist, n_cut))
        if n_cut == 0:
            return {'applied': False, 'reason': f'severity {frac} rounds to 0 of {n_exist} synapses'}
        cut_thresh = torch.kthvalue(prio, n_cut).values
        cut_mask_flat = prio <= cut_thresh

        new_blk = blk.clone()
        nz_pos = nz.nonzero(as_tuple=False)
        cut_pos = nz_pos[cut_mask_flat]
        new_blk[cut_pos[:, 0], cut_pos[:, 1]] = 0.0
        model.weight_hh.data[e_t[:, None], src_t[None, :]] = new_blk

        sum_after = float(new_blk.sum().item())
        n_after = int((new_blk != 0).sum().item())

    return {
        'applied': True,
        'attr': 'weight_hh[%s, %s]' % ('+'.join(tgt_names), '+'.join(src_names)),
        'target_pops': tgt_names,
        'method': 'increased_I_to_E_connection_sparsity',
        'selection_rule': 'random_fixed_priority_OURS_NOT_ZHANG',
        'source_pops': src_names,
        'severity_frac_removed': frac,
        'n_synapses_existing': n_exist,
        'n_synapses_removed': int(n_exist - n_after),
        'frac_removed_realised': float((n_exist - n_after) / max(1, n_exist)),
        'sum_w_before': sum_before,
        'sum_w_after': sum_after,
        'inhibition_retained_frac': float(sum_after / sum_before) if sum_before != 0 else None,
        'mean_abs_w_existing': absmean_before,
        'priority_seed': EI_PRIORITY_SEED,
        'n_E': int(e_t.numel()),
        'n_source': int(src_t.numel()),
    }


def _p_md_pv_contact_loss(model, strength: float, routes: str = 'all') -> dict:
    """22q11 FAULT: MD contacts FEWER PV interneurons in PFC. Added 2026-09-11 (matrix 34.122).

    🔴 [2026-09-11, matrix 34.127h, FIRST EVAL] routes='all' (the default, name `md_pv_contact_loss`) COLLAPSES
    the canonical s456 network at 0.36: PFC-E 3.41 -> 0.51 Hz, PV 27.5 -> 56.1 Hz, switch accuracy
    0.756 -> 0.459 (chained, clarity 0.2). The cause is the GAIN column, not the anatomy: MD holds PV's gain
    at the 5.0 ceiling in healthy (median g 5.0), and PV's recurrent current is net-inhibitory, so pinning
    g to softplus(bias) = 1.0 disinhibits those PV cells (the reduced_mult signature, restricted to PV).
    routes='synaptic' (name `md_pv_contact_loss_syn`) removes only the SYNAPTIC routes, weight_hh[PV, MD]
    and the additive arm W_MD_to_PFC_add[:, PV], and keeps the gain column: the literal reading of
    "MD makes fewer synapses onto PV cells". Which one is construct-valid is decided by the eval, not here.

    SOURCE, held in the corpus: Zhang et al. 2025 Nat Commun 16:2640, Fig 9e-g, p.16, with Methods
    p.21. In Df(h22q11)/+ mice, trans-synaptic MD->PFC tracing (AAV1-hSyn-Cre into MD, DIO-mCherry
    into PFC, PV immunostaining) shows MD neurons innervate FEWER PV+ interneurons (n=3 animals per
    group, two-tailed rank-sum p=0.032, Fig 9g legend p.16).
    ⚠️ [audit 2026-09-11] THE MEASURE IS THE % OF MD-LABELLED PFC NEURONS THAT ARE PV+, not the % of
    PV cells that are MD-innervated. Medians read at 400 dpi: about 0.16 WT vs 0.105 22Q11DS, a ~34%
    drop. Mapping that to "fraction of PV cells denervated" assumes equal labelled-cell counts per
    animal, so the dose below is DERIVED, not measured.
    Rescue (Fig 9i): SSFO over cue+delay for 5 trials at the switch, 19 sessions / 4 mice, rank-sum
    p=0.0095. Stats caveat: an exact two-sided rank test on 3 vs 3 animals cannot go below p=0.10, so
    Fig 9g's p=0.032 did not use the animal as the unit.
    No other fault in this file removes MD->PV contacts; this is the only held 22q11 mouse anatomy.

    IMPLEMENTATION. The finding is anatomical and CELL-WISE: some PV cells stop being MD targets. So
    the first int(n_PV * strength) PV cells (by index, the same selection rule as Zhang's own released
    operators) lose ALL MD input, on every route MD uses to reach PFC in this model:
      weight_hh[PV_rows, MD_cols]      the channel-segregated MD1->PV synapses (weight_hh is [post, pre])
      W_MD_to_pfc[:, PV_cols]          the multiplicative gain arm ([MD, post]); a zero column leaves
                                       that PV cell's gain at its MD-free baseline
      W_MD_to_PFC_add[:, PV_cols]      the additive arm, same orientation
    Weights are removed, never rescaled or sign-flipped. MD's other targets are untouched.
    NOTE (verified norse_lif_rnn.py:1139-1150, 3964, 3998-3999): g = softplus(h_fb + bias) and the gain is
    SYMMETRIC (W (.) g g^T), so a zero column pins that PV cell's g at softplus(bias) on BOTH its
    incoming and outgoing synapses. MD therefore also stops modulating that cell's output onto E. That
    follows from the model's gain form, not from Zhang's anatomy; read effects on PV->E with that in mind.
    VALIDATED 2026-09-11 on CANON2_N28_s456 E50 at 0.4: 27 of 68 PV cells, 15,079 entries zeroed, 0
    outside the intended block, clear_perturbation restores byte-identically.

    Zhang RETRAINED the thalamocortical weights after their lesions; this fault is applied to a trained
    network without retraining (acute, not developmental).

    DOSE. strength = fraction of PV cells that lose MD input. Fig 9g implies 0.34-0.36 (two independent 400 dpi reads;
    23-24 of 68 cells). DERIVED, above. The paper set uses 0.36 (matrix 34.127a).
    """
    if not hasattr(model, 'weight_hh') or getattr(model, 'idx', None) is None or 'PV' not in model.idx:
        return {'applied': False, 'reason': 'no weight_hh or PV cell-type idx on this checkpoint'}
    frac = float(strength)
    if not (0.0 < frac <= 1.0):
        return {'applied': False, 'reason': f'md_pv_contact_loss severity must be in (0, 1]; got {frac}'}
    n_rnn = int(getattr(model, 'n_rnn', model.weight_hh.shape[0] - int(getattr(model, 'n_md', 0))))
    n_md = int(getattr(model, 'n_md', model.weight_hh.shape[0] - n_rnn))
    pv = model.idx['PV']
    pv = pv.to(model.weight_hh.device) if isinstance(pv, torch.Tensor) else torch.tensor(pv, device=model.weight_hh.device)
    n_cells = int(pv.numel() * frac)
    if n_cells == 0:
        return {'applied': False, 'reason': f'severity {frac} x {pv.numel()} PV cells floors to 0'}
    cells = pv[:n_cells]
    if routes not in ('all', 'synaptic'):
        raise ValueError(f"md_pv_contact_loss routes must be 'all' or 'synaptic'; got {routes!r}")
    arm_names = ('W_MD_to_pfc', 'W_MD_to_PFC_add') if routes == 'all' else ('W_MD_to_PFC_add',)
    arms = [a for a in arm_names if getattr(model, a, None) is not None]
    _save_original_weights(model, ['weight_hh'] + arms)
    md_cols = torch.arange(n_rnn, n_rnn + n_md, device=model.weight_hh.device)
    removed = {}
    with torch.no_grad():
        blk = model.weight_hh.data[cells[:, None], md_cols[None, :]]
        removed['weight_hh[PV,MD]'] = float(blk.abs().sum().item())
        model.weight_hh.data[cells[:, None], md_cols[None, :]] = 0.0
        for a in arms:
            W = getattr(model, a).data
            removed[a + '[:,PV]'] = float(W[:, cells].abs().sum().item())
            W[:, cells] = 0.0
    return {'applied': True, 'method': 'remove_all_MD_input_to_a_fraction_of_PV_cells',
            'routes': routes,
            'selection_rule': 'cellwise_first_by_index', 'attrs': ['weight_hh'] + arms,
            'n_pv_cells': int(pv.numel()), 'n_pv_cells_denervated': n_cells,
            'frac_cells_realised': float(n_cells / pv.numel()), 'abs_weight_removed': removed,
            'reference': 'Zhang 2025 Nat Commun 16:2640 Fig 9e-g p.16 (22Q11DS, fewer MD->PV contacts)'}


def _p_md_hypofunction(model, strength: float) -> dict:
    """MD HYPOFUNCTION: reduce the excitatory synaptic drive INTO MD, so MD itself fires less.

    WHY THIS FAULT EXISTS. Every other perturbation in this file lesions a weight matrix on
    MD's OUTPUT side or inside cortex. None of them changes what MD itself does, so MD's own
    spike train and MD's own field potential are untouched by construction. That is a problem
    for a device whose biomarker is read from an MD electrode: the fault we model is invisible
    to the sensor we claim reads it. `md_drive_reduction` in particular scales W_MD_to_pfc /
    W_MD_to_PFC_add, i.e. MD's output, and leaves MD firing exactly as before.

    WHAT IT MODELS. Zhou et al. 2026 Nat Neurosci (Grin2a Y700X+/-, the patient-derived point
    mutation) report MD HYPOFUNCTION: optogenetic inhibition of MD in wild-type phenocopies the
    mutant's behavioural deficit, and enhancing MD activity rescues it. Grin2a encodes the
    GluN2A NMDA receptor subunit, so the construct-valid lesion is a reduction of NMDA-mediated
    excitatory synaptic drive onto MD, not a change to MD's own axonal output.

    ⚠️ [2026-09-11, matrix 34.122] PARTIALLY ACCURATE; THE SENTENCE ABOVE IS AN INFERENCE, NOT ZHOU'S DATA.
    Zhou's causal test is direct MD inhibition with iC++ in CaMKII+ MD cells (= md_excitability). The
    published Zhou 2026 (Nat Neurosci 29:1122, read in matrix 34.125) has one slice result: MORE
    spontaneous inhibitory charge onto MD (P=0.0016), attributed to TRN since MD has no local
    interneurons. That lowers MD's operating point (md_excitability), not cortical excitation onto MD.
    The cortical route is the authors' untested alternative (Discussion p.10). So this fault's anchor is
    INDIRECT: keep it as the afferent MD axis and a mechanism hypothesis, not as Zhou's lesion.

    IMPLEMENTATION. Scale the PFC-E -> MD block of weight_hh by (1 - strength). That is the
    excitatory synaptic input MD receives, which is exactly what a hypofunctional NMDA receptor
    reduces. MD's intrinsic properties and its output projections are left alone.

    WHY IT IS THE RIGHT SHAPE FOR THE DEVICE STORY. The lesion sits on a SYNAPSE into MD, while
    the actuator injects current into MD directly. So stimulation bypasses the lesioned synapse
    rather than pushing harder through it, which is the mechanism Zhou's rescue implies. A
    lesion of MD's output weights has no such property.
    """
    if not hasattr(model, 'weight_hh'):
        return {'applied': False, 'reason': 'no weight_hh'}
    n_rnn = getattr(model, 'n_rnn', None)
    n_md = getattr(model, 'n_md', 0)
    if not n_rnn or not n_md:
        return {'applied': False, 'reason': 'no MD population'}
    E = _get_idx(model, 'E')
    if E is None:
        return {'applied': False, 'reason': 'no cell-type index'}
    _save_original_weights(model, ['weight_hh'])
    scale = 1.0 - float(strength)
    with torch.no_grad():
        W = model.weight_hh.data
        # rows = postsynaptic MD, cols = presynaptic PFC-E
        W[n_rnn:n_rnn + n_md, :][:, E] *= scale
    return {'applied': True, 'attrs': ['weight_hh'], 'scope': 'pfc_E_to_MD_input',
            'scale': scale,
            'reference': 'Zhou et al. 2026 Nat Neurosci, Grin2a Y700X MD hypofunction'}


# Parnaudeau 2013 p.1153 Fig 1C reports TWO fractions and they answer different questions: the transgene reached
# 27 +/- 6 % of MD neurons OVERALL, but expression PEAKED AT 66 +/- 9.6 % AT THE INJECTION SITE, and the units they
# recorded come from that site. So the fraction that matches their RECORDED POPULATION is 0.66, while 0.27 matches
# the whole nucleus. Measured consequence (matrix 33.122): at 0.27 the choice-window flattening is right but the
# population rate drop saturates at -7 % against the mouse -38.7 %, because the unaffected 73 % carry the rate.
# Override per run with MD_EXPRESSION_FRACTION=<x> in the environment; the default stays the whole-nucleus value.
MD_EXPRESSION_FRACTION = float(os.environ.get("MD_EXPRESSION_FRACTION", 0.27))
MD_EXPRESSION_SEED = 20260915      # fixed so the affected set is NESTED across strengths, as in the EI ladder


def _p_md_excitability_partial(model, strength: float) -> dict:
    """MD hypoexcitability in a PARTIALLY EXPRESSING population, as in the actual DREADD experiment.

    WHY THIS IS A DIFFERENT FAULT AND NOT A RELABEL (the test this file demands of any new name: is there
    an OBSERVABLE that distinguishes them?). `md_excitability` multiplies MD's baseline current by one
    scalar for EVERY MD cell, so every cell moves together and the population stays homogeneous.
    Parnaudeau's headline statistic is a FRACTION OF UNITS: 42.5 % of MD units are significantly beta-locked
    at choice in controls and 6.1 % under CNO (p.1156 Fig 5A), and their transgene was expressed in
    27 +/- 6 % of MD neurons (p.1153 Fig 1C). A uniform shift cannot generate a heterogeneous
    fraction-of-units change: it moves the whole distribution, it does not split it. That is an observable
    difference, measurable as the spread of per-unit MRL within an arm, so this earns its own name.

    IMPLEMENTATION. `md_ou_boost` is consumed as a scalar multiplier on MD's slice of the baseline current
    (norse_lif_rnn.py:2338, `i_baseline[:, n_pfc:] * _md_ou_boost`). A tensor of shape [n_md] broadcasts
    there elementwise, so the affected subset is expressed by a vector carrying (1 - strength) on the
    expressing cells and 1.0 on the rest. The cell set is drawn once with a fixed seed so a severity ladder
    is nested rather than a fresh random draw per dose.

    CAVEAT carried with every number: the debug print at norse_lif_rnn.py:2354 formats this value with
    %.1f and will raise on a tensor, so the model must not be built with the one-time OU debug enabled.
    It fires only on the first forward of a fresh model instance and is guarded by `_celltype_ou_printed`,
    which this function sets in advance for that reason.
    """
    tgt = None
    for a in ('md_ou_boost', 'md_baseline_current', 'baseline_current_md', 'md_baseline'):
        if hasattr(model, a) and getattr(model, a) is not None:
            tgt = a
            break
    if tgt is None:
        return {'applied': False, 'reason': 'no MD baseline-current attribute on this model'}
    n_md = int(getattr(model, 'n_md', 0) or 0)
    if n_md <= 0:
        return {'applied': False, 'reason': 'model reports no MD cells'}
    val = getattr(model, tgt)
    try:
        base = float(val)
    except (TypeError, ValueError):
        return {'applied': False, 'reason': f'{tgt} is already non-scalar; refusing to stack partial expression'}
    import numpy as _np
    import torch as _torch
    rng = _np.random.default_rng(MD_EXPRESSION_SEED)
    order = rng.permutation(n_md)
    n_expr = max(1, int(round(MD_EXPRESSION_FRACTION * n_md)))
    expressing = _np.sort(order[:n_expr])
    vec = _np.full(n_md, base, dtype=_np.float32)
    vec[expressing] = base * (1.0 - float(strength))
    dev = getattr(model, 'device', None)
    try:
        ref = next(model.parameters())
        t = _torch.as_tensor(vec, dtype=ref.dtype, device=ref.device)
    except Exception:
        t = _torch.as_tensor(vec, dtype=_torch.float32) if dev is None else _torch.as_tensor(vec, dtype=_torch.float32, device=dev)
    if not hasattr(model, '_pert_scalar_backup'):
        model._pert_scalar_backup = {}
    model._pert_scalar_backup[tgt] = val
    model._celltype_ou_printed = True        # see CAVEAT: the %.1f debug print cannot format a tensor
    setattr(model, tgt, t)
    return {'applied': True, 'attrs': [tgt], 'scope': 'md_intrinsic_drive_partial_expression',
            'n_md': n_md, 'n_expressing': int(n_expr), 'expressing_fraction': float(n_expr) / n_md,
            'scale_on_expressing': 1.0 - float(strength), 'expression_seed': MD_EXPRESSION_SEED,
            'reference': ('Parnaudeau et al. 2013 Neuron 77:1151-1162 p.1153 Fig 1C, hM4D transgene '
                          'expressed in 27 +/- 6 % of MD neurons; p.1156 Fig 5A, the beta-locking '
                          'statistic is a FRACTION OF UNITS (42.5 % control vs 6.1 % CNO)'),
            'provenance_note': ('Distinct from md_excitability by an observable: this produces a '
                                'heterogeneous MD population, measurable as the within-arm spread of '
                                'per-unit MRL, where the uniform scalar cannot.')}


def _p_md_excitability(model, strength: float) -> dict:
    """SUPERSEDED 2026-09-15 as the default. Reachable ONLY as `md_excitability_uniform`.

    This applies the excitability change UNIFORMLY to every MD cell. The experiment it is meant to model did
    not: 27 +/- 6 % of MD neurons expressed the transgene and the reported statistic is a fraction of units.
    A uniform shift moves the whole population together and cannot split it, so this form can never reproduce
    the leg it was being scored against. KEPT so that every dump recorded before 2026-09-15, all of which used
    this form, can still be re-scored with the code that produced them.

    MD HYPOFUNCTION, intrinsic route: reduce MD's tonic baseline drive so MD fires less.

    Companion to _p_md_hypofunction. That one lesions the SYNAPSE into MD (the NMDA-receptor
    route, construct-valid for Grin2a). This one lowers MD's intrinsic operating point, which is
    the closer analogue of the optogenetic MD-inhibition experiment Zhou et al. 2026 use to
    phenocopy the mutant in wild-type mice. Keeping them separate matters because they are
    distinguishable at the electrode: a synaptic lesion changes how MD responds to cortical
    input, an excitability lesion shifts MD's rate with the input intact.

    ⚠️ [2026-09-11, matrix 34.125/34.126] CORRECTIONS. (a) "construct-valid for Grin2a" above is
    RETRACTED for md_hypofunction: the published Zhou 2026 slice data show MORE inhibition onto MD
    (TRN the likely source), which grounds THIS fault on mechanism, phenocopy and rescue. (b) This
    fault MULTIPLIES md_ou_boost, which scales MD's whole OU current, mean (mu=2.0) and noise together
    (norse_lif_rnn.py:2316). It is not a subtractive shift and not a shunting conductance.

    [2026-09-03] THIS ENTRY ALSO CARRIES THE GRIN2A SPONTANEOUS-IPSC PROVENANCE, AND A SEPARATE
    `md_tonic_inhibition` NAME WAS ADDED AND THEN WITHDRAWN THE SAME DAY. The reason it was
    withdrawn is the correct test, and it is not "do the two have different citations":
    **IS THERE ANY OBSERVABLE THAT DISTINGUISHES THEM?** The tonic form as implemented moved the
    SAME scalar to the SAME value, so it produced byte-identical model state and therefore
    identical predictions on every measure recorded. That is ONE INTERVENTION WITH TWO LABELS.
    A registry entry is a CLAIM OF DISTINCTNESS, and the registry is what tooling, arm counts and
    a skimming reader actually consume -- a caveat in an info dict does not travel with an arm
    count into a table. Two faults sharing a mechanism while carrying different citations is
    exactly how one result gets counted twice. DISCLOSURE MITIGATES; STRUCTURE PREVENTS.

    WHAT WOULD EARN IT A SEPARATE NAME, CONCRETELY: implement the tonic form as a REAL STANDING
    CONDUCTANCE with its own term, not as a scaling of `md_ou_boost`. A conductance differs from a
    scalar excitability change in TIME COURSE and in HOW IT INTERACTS WITH INPUT DRIVE, so it
    would be separable in principle and testable in practice. Until that difference exists in the
    code there is nothing to separate.

    AND A CORRECTION TO THE JUSTIFICATION, so it is not attached to the wrong implementation:
    "Zhou measured SPONTANEOUS IPSC charge, which by definition has no modelled presynaptic
    driver" is a good argument for preferring a tonic CONDUCTANCE over scaling a projection.
    It is NOT an argument for the scalar below, which has the same presynaptic-independence
    property as this function already had and no more. **That construct-validity argument
    justifies the conductance NOT YET WRITTEN, not this scalar.**
    """
    tgt = None
    for a in ('md_baseline_current', 'md_ou_boost', 'baseline_current_md', 'md_baseline'):
        if hasattr(model, a) and getattr(model, a) is not None:
            tgt = a
            break
    if tgt is None:
        return {'applied': False,
                'reason': 'no MD baseline-current attribute on this model; use md_hypofunction'}
    if not hasattr(model, '_pert_scalar_backup'):
        model._pert_scalar_backup = {}
    val = getattr(model, tgt)
    model._pert_scalar_backup[tgt] = val
    scale = 1.0 - float(strength)
    try:
        setattr(model, tgt, val * scale)
    except Exception as e:
        return {'applied': False, 'reason': f'could not scale {tgt}: {e}'}
    return {'applied': True, 'attrs': [tgt], 'scope': 'md_intrinsic_drive', 'scale': scale,
            'reference': ('Zhou et al. 2026 Nat Neurosci 29:1122 p.1128 Fig 5a, optogenetic MD '
                          'inhibition (iC++) phenocopying the mutant in wild-type'),
            'reference_2': ('Zhou et al. 2026 p.1126 Fig 3e-g, INCREASED SPONTANEOUS IPSC charge '
                            'onto medial MD, unpaired two-tailed t, P=0.0016, t=3.402, d.f.=37, '
                            '23 WT cells / 4 mice vs 16 mutant / 4 mice'),
            'provenance_note': ('TWO citations, ONE mechanism. This is the correct reading: a '
                                'second independent line of evidence for the same intervention is '
                                'a STRENGTH of the evidence, not a second arm.')}


def _p_md_inhibition_up(model, strength: float) -> dict:
    """MD HYPOFUNCTION via more inhibition onto MD. ⛔ RETIRED (matrix 34.125): WRONG LOCUS.

    [2026-09-11] The "construct-valid / the one to prefer" wording below is RETRACTED. Zhou 2026 has
    the right sign (more inhibitory charge onto MD, P=0.0016) but mouse MD has no local interneurons
    and the authors name the TRN; a PFC-interneuron -> MD weight is neither. In a TRN-less model the
    carrier of this finding is md_excitability.

    WHY THIS EXISTS SEPARATELY FROM md_hypofunction. Both lower MD firing, but they are not the
    same lesion and they are distinguishable at the electrode. `md_hypofunction` scales the
    PFC-E -> MD excitatory block DOWN, i.e. MD receives less drive. This one scales the
    PFC-I -> MD inhibitory block UP, i.e. MD receives more suppression with its excitatory
    drive intact.

    WHAT IT MODELS, and why it is the one to prefer. Zhou et al. 2026 Nat Neurosci 29:1122
    p.1126 Fig 3e-g measure the mechanism directly in Grin2a Y700X mutants: **INCREASED
    inhibitory synaptic charge in medial MD** (spontaneous IPSC charge, nC, unpaired two-tailed
    t, P = 0.0016, t = 3.402, d.f. = 37; 23 WT cells / 4 mice vs 16 mutant / 4 mice). That is
    more inhibition ONTO MD, not less excitation INTO it. Our ledger previously recorded this
    result with the sign INVERTED (see _stale_claims STALE_0902c), traceable to a published
    legend error where the Fig 3f,g legend says "FR" while the panels are labelled
    "sIPS charge (nC)".

    TARGET. `weight_hh[MD rows, PV/SOM/VIP cols]`. train.py:3017-3029 applies Dale to the full
    PFC->MD row block including the interneuron columns, so these entries are genuinely
    negative and scaling their magnitude up increases inhibition.

    NOTE ON WHAT THIS IS NOT. Zhou measure SPONTANEOUS IPSC charge, which is a synaptic
    property of the MD cell. We are scaling a cortico-thalamic projection weight. The sign and
    the direction of the effect on MD rate match; the anatomical locus does not necessarily.
    State that when citing it rather than implying we reproduce their measurement.
    """
    if not hasattr(model, 'weight_hh'):
        return {'applied': False, 'reason': 'no weight_hh'}
    n_rnn = getattr(model, 'n_rnn', None)
    n_md = getattr(model, 'n_md', 0)
    if not n_rnn or not n_md:
        return {'applied': False, 'reason': 'no MD population'}
    idx = getattr(model, 'idx', None)
    if idx is None:
        return {'applied': False, 'reason': 'no cell-type index'}
    _save_original_weights(model, ['weight_hh'])
    scale = 1.0 + float(strength)
    moved = 0.0
    with torch.no_grad():
        W = model.weight_hh.data
        for ct in ('PV', 'SOM', 'VIP'):
            cols = idx[ct]
            before = float(W[n_rnn:n_rnn + n_md, :][:, cols].abs().sum())
            W[n_rnn:n_rnn + n_md, cols] *= scale
            moved += float(W[n_rnn:n_rnn + n_md, :][:, cols].abs().sum()) - before
    return {'applied': True, 'attrs': ['weight_hh'], 'scope': 'pfc_I_to_MD_inhibition',
            'scale': scale, 'abs_weight_added': moved,
            'reference': 'Zhou et al. 2026 Nat Neurosci 29:1122 Fig 3e-g, increased inhibitory '
                         'synaptic charge in medial MD, P=0.0016'}


def _p_pv_output_hypo(model, strength: float) -> dict:
    """PV hypofunction on the OUTPUT side: scale PV -> pyramidal inhibition down.

    WHY THIS EXISTS AND WHY `pv_hypo` IS NOT IT. `_p_pv_hypo` scales
    `weight_hh[PV rows, E cols]` = the E -> PV drive, i.e. PV's INPUT. Three independent sources
    put the schizophrenia lesion on PV's OUTPUT instead:

      * Toader et al. 2020 Schizophr Bull 46(4):981-989 suppress PV cells optogenetically (Arch),
        so PV fires LESS and delivers LESS inhibition. Measured: basal 20-60 Hz power UP 10-635%
        (25/34 electrodes, 9 Arch vs 6 eYFP mice), SNR DOWN, trial-to-trial reliability DOWN, and
        NO significant behavioural impairment.
      * Zhang et al. 2025 Nat Commun (PDF p.13; was mis-cited p.19) simulate schizophrenia by
        "reduc[ing] prefrontal cortical PV inhibition". ⚠️ [audit 2026-09-11] Their IMPLEMENTED
        Fig 9 lesion is connection DELETION (Methods p.21), i.e. the ei_imbalance_pv family; the
        graded weakening this fault does matches only the p.20 E/I derivation ("If the synaptic
        strengths ... are reduced", a conditional) and Delevich's favoured release mechanism.
      * Delevich et al. 2020 eNeuro localise the deficit to PV -> pyramidal OUTPUT with MD -> PV
        INTACT.

    AND THE TWO ARE NOT INTERCHANGEABLE, THEY HAVE OPPOSITE SIGNS ON PV ITSELF. Cutting PV's INPUT
    makes PV fire MORE in this network, not less: measured +4.3 / +12.4 / +33.3 / +68.2% as the
    E->PV drive is cut 10/25/50/75%, with the excitatory rate pinned at 7.04-7.58 Hz. That is the
    inhibition-stabilised-network paradoxical response, and it means `pv_hypo` moves PV in the
    OPPOSITE direction to the manipulation the literature performs.

    IMPLEMENTATION. Scale `weight_hh[E rows, PV cols]` by (1 - strength): less inhibition arriving
    at pyramidal cells, PV's own drive untouched. This is the disinhibition lesion.

    NOTE ON WHAT IT IS NOT. Toader silence the CELLS; we weaken the SYNAPSE. Both reduce inhibition
    reaching pyramidal cells, so the downstream prediction is shared, but PV's own firing rate is
    NOT expected to match theirs (they force it down; here it is free to compensate). Score this
    fault on the DOWNSTREAM measures, not on PV rate.
    """
    if not hasattr(model, 'weight_hh') or not hasattr(model, 'idx'):
        return {'applied': False, 'reason': 'no weight_hh or idx on this checkpoint'}
    if 'E' not in model.idx or 'PV' not in model.idx:
        return {'applied': False, 'reason': 'no E or PV cell types'}
    _save_original_weights(model, ['weight_hh'])
    e_idx, pv_idx = model.idx['E'], model.idx['PV']
    scale = float(1.0 - strength)
    with torch.no_grad():
        W = model.weight_hh.data
        before = float(W[e_idx][:, pv_idx].abs().mean())
        W[e_idx[:, None], pv_idx[None, :]] *= scale
        after = float(W[e_idx][:, pv_idx].abs().mean())
    return {'applied': True, 'attr': 'weight_hh[E, PV]', 'scope': 'pv_to_pyramidal_output',
            'scale': scale, 'mean_abs_w_before': before, 'mean_abs_w_after': after,
            'reference': ('Toader 2020 Schizophr Bull 46:981 (Arch PV suppression); '
                          'Zhang 2025 Nat Commun PDF p.13 (+p.20 E/I derivation); Delevich 2020 eNeuro')}


def _p_pyr_synaptic_gain_loss(model, strength: float) -> dict:
    """Pyramidal synaptic gain loss: scale the recurrent E -> E block down. [2026-09-14, paper-plan lane]

    WHAT IT MODELS. The fourth circuit mechanism of the Figure 3 set (boss meeting 2026-09-14): loss of
    excitatory synaptic efficacy onto prefrontal pyramidal cells. PRIMARY ANCHOR, the paper the plan names:
    Adams et al. 2022 Biol Psychiatry 91:202 (DOI 10.1016/j.biopsych.2021.07.024, open access): dynamic causal modelling of resting EEG, MMN, 40 Hz ASSR and resting fMRI in 108 patients, 57 relatives, 107 controls; every paradigm is best explained by greater self-inhibition, i.e. DECREASED SYNAPTIC GAIN, in (superficial) pyramidal cells, strongest frontally.
    Adams' gain is the slope of the pyramidal input-to-output relation in a neural mass model; the user's
    mapping (plan, decision 2) is the recurrent E -> E block, the in-cortex part of that slope, leaving
    MD -> E and the stimulus input intact so the fault does not overlap the thalamocortical faults.
    Supporting post-mortem and PET
    evidence puts a synaptic / dendritic-spine deficit on DLPFC pyramidal cells (Glantz & Lewis 2000,
    deep-layer-3 basilar spine density about 23 % lower, FROM MEMORY, PDF NOT HELD; Onwordi 2020 SV2A
    PET, lower frontal synaptic density, PDF NOT HELD), reviewed and tied to E/I balance by Howes &
    Shatalina 2022 Biol Psychiatry 92:501 (queued for the corpus, DOI 10.1016/j.biopsych.2022.06.017).
    Provisional dose 0.23 until the primary PDFs are read; every number above is to be verified.

    IMPLEMENTATION. Multiply `weight_hh[E rows, E cols]` (E -> E, post x pre) by (1 - strength). Only the
    recurrent excitatory block moves: E -> interneuron, interneuron -> E, PFC -> MD and every MD arm keep
    their trained values, so the fault is separable from md_hypofunction (E -> MD), pv_output_hypo
    (PV -> E) and md_pv_contact_loss (MD -> PV). Same graded-weakening convention as pv_output_hypo.

    WHAT IT IS NOT. Spine loss removes CONTACTS; this weakens every E -> E contact uniformly (the same
    gradation-versus-deletion caveat as pv_output_hypo against the ei_imbalance_pv family). A cell-wise
    deletion variant would be the Zhang-style alternative if the graded form proves too mild. No MD-rate
    anchor exists for it: score on PFC-E rate, recurrent amplification and the coupling legs.
    """
    if not hasattr(model, 'weight_hh') or not hasattr(model, 'idx'):
        return {'applied': False, 'reason': 'no weight_hh or idx on this checkpoint'}
    if 'E' not in model.idx:
        return {'applied': False, 'reason': 'no E cell type'}
    _save_original_weights(model, ['weight_hh'])
    e_idx = model.idx['E']
    scale = float(1.0 - strength)
    with torch.no_grad():
        W = model.weight_hh.data
        before = float(W[e_idx][:, e_idx].abs().mean())
        W[e_idx[:, None], e_idx[None, :]] *= scale
        after = float(W[e_idx][:, e_idx].abs().mean())
    return {'applied': True, 'attr': 'weight_hh[E, E]', 'scope': 'e_to_e_recurrent',
            'scale': scale, 'mean_abs_w_before': before, 'mean_abs_w_after': after,
            'reference': ('Adams 2022 Biol Psychiatry 91:202 (DCM, pyramidal synaptic gain loss; primary); '
                          'Howes & Shatalina 2022 Biol Psychiatry 92:501 (review, queued); Glantz & Lewis 2000 and '
                          'Onwordi 2020 (primary anchors, PDFs not held, numbers unverified)')}


# ======================================================================================================
# [2026-10-01, DBS chat, W2] PATTERN-LOSS faults + NAMED OPERATOR faults.
# Context: under the v2 recipe (F1 balanced MD vis/aud rates, F2b --gain_balanced_map) the context is carried by
# WHICH MD2 cells are active x HOW each MD2 cell's gain weight is spread over E cells, not by the MD2 rate level.
# A level fault (md_hypofunction, md_excitability, gain_half) cannot remove a pattern; these faults remove the
# pattern while leaving every level the model reads out (column totals, per-cell input distribution, row totals).
# F2b INTERACTION (read norse_lif_rnn.py:4503, _v2_balanced_map, applied at FORWARD time to the masked gain arm):
# it rescales each E column so its MD2 total equals the population MEAN total. It therefore (a) is invariant to a
# permutation of MD2 rows (column totals unchanged), so md2_gain_row_permute survives it; (b) leaves a UNIFORM
# rescale of all MD2 rows (gain_half) intact, because the equalisation target is the mean of the already-scaled
# totals, so the effective map is scaled by exactly (1 - s); (c) ERASES any per-E-cell scaling.
# ======================================================================================================
PATTERN_SEED = 20261001   # fixed so the permuted MD2-row set is NESTED across strengths (as EI_PRIORITY_SEED)


def _md_split(model):
    """(n_rnn, n_md, n_md1) with the same convention as policy_eval.py: n_md1 = model.n_md1 else n_md // 2."""
    n_rnn, n_md = int(getattr(model, 'n_rnn', 0)), int(getattr(model, 'n_md', 0))
    return n_rnn, n_md, int(getattr(model, 'n_md1', n_md // 2))


def _derange_perm(n, frac, seed):
    """Index vector `perm` (new[i] = old[perm[i]]) that moves round(frac * n) rows among themselves.

    The moved set is the first m entries of a seeded random order (NESTED across frac) and the rows are cyclically
    shifted along that order, so no moved row keeps its own content (a derangement) and frac = 1 moves every row.
    Returns (perm, m); perm is None when m < 2 (a single row has nowhere to go)."""
    m = int(round(float(frac) * n))
    if m < 2:
        return None, m
    sel = np.random.RandomState(int(seed)).permutation(n)[:m]
    perm = np.arange(n)
    perm[sel] = np.roll(sel, -1)
    return perm, m


def _row_permute_block(W, r0, r1, c0, c1, perm):
    """In place: rows r0:r1 of W[:, c0:c1] take the content of rows perm. Returns (orig_block, new_block)."""
    pt = torch.as_tensor(perm, device=W.device, dtype=torch.long)
    old = W[r0:r1, c0:c1].clone()
    W[r0:r1, c0:c1] = old[pt]
    return old, W[r0:r1, c0:c1]


def _perm_invariants(old, new):
    """Hard checks: every column keeps the same multiset of entries (so column totals are equal in exact arithmetic)."""
    if not torch.equal(old.sort(dim=0).values, new.sort(dim=0).values):
        raise RuntimeError('[W2] row permutation changed a column multiset (cannot happen unless the block was aliased)')
    d = float((old.double().abs().sum(0) - new.double().abs().sum(0)).abs().max())
    a, b = old.flatten().double(), new.flatten().double()
    c = float(torch.corrcoef(torch.stack([a, b]))[0, 1]) if float(a.std()) > 0 and float(b.std()) > 0 else float('nan')
    return d, c


def _p_md2_gain_row_permute(model, strength: float, seed: Optional[int] = None) -> dict:
    """PATTERN LOSS on the MD2 -> cortex gain map: permute a fraction `strength` of the MD2 ROWS of W_MD_to_pfc among
    themselves, i.e. WHICH MD2 cell gains WHICH cortical cells is scrambled.

    W_MD_to_pfc is [n_md, n_total] with rows = presynaptic MD and columns = postsynaptic PFC (norse_lif_rnn.py:4534).
    The gain is g_i = sigmoid(sum_k |W[k, i]| psp_MD2_k(t - delay)), so a row permutation leaves every column's multiset of
    MD2 entries, hence every cell's TOTAL MD2 weight, exactly unchanged. The gain level, the balanced-map renormalisation
    (F2b normalises column totals, which a row permutation does not change) and the MD2 firing rate are untouched; only
    the cell-to-cell pattern breaks. MD1 rows are not moved (they do not enter the gain under --gain_src_md2).

    strength = fraction of the n_md2 rows moved, in (0, 1]; round(strength * n_md2) must be >= 2. Moved rows are a seeded,
    nested selection (PATTERN_SEED unless `seed` is given), shifted cyclically so no moved row keeps its own content."""
    if not hasattr(model, 'W_MD_to_pfc'):
        return {'applied': False, 'reason': 'no W_MD_to_pfc on this checkpoint'}
    n_rnn, n_md, n1 = _md_split(model)
    if not (0 < n1 < n_md):
        return {'applied': False, 'reason': 'no MD1/MD2 split'}
    perm, m = _derange_perm(n_md - n1, strength, PATTERN_SEED if seed is None else seed)
    if perm is None:
        return {'applied': False, 'reason': f'strength {strength} moves {m} of {n_md - n1} MD2 rows; need >= 2'}
    _save_original_weights(model, ['W_MD_to_pfc'])
    with torch.no_grad():
        old, new = _row_permute_block(model.W_MD_to_pfc.data, n1, n_md, 0, model.W_MD_to_pfc.shape[1], perm)
        dtot, corr = _perm_invariants(old, new)
    return {'applied': True, 'attr': 'W_MD_to_pfc', 'scope': 'md2_gain_rows_permuted', 'n_rows_moved': int(m),
            'n_md2': int(n_md - n1), 'max_abs_column_total_delta': dtot, 'corr_with_original': corr,
            'seed': int(PATTERN_SEED if seed is None else seed)}


def _p_md2_input_row_permute(model, strength: float, seed: Optional[int] = None) -> dict:
    """PATTERN LOSS on the cortical input to MD2: permute a fraction `strength` of the MD2 ROWS of weight_hh[:, PFC cols]
    among themselves, i.e. WHICH MD2 cell receives WHICH cortical input is scrambled relative to the (unchanged) gain map.

    weight_hh[i, j] is FROM j TO i, so rows = postsynaptic MD2 cells and columns 0:n_rnn = presynaptic PFC cells. Each MD2
    cell keeps its own input distribution (rows are moved whole), every PFC cell keeps its total projection onto MD2, and
    column signs are unchanged (Dale preserved), so mean MD2 rate is preserved to first order. Same seeded, nested,
    derangement selection as md2_gain_row_permute."""
    if not hasattr(model, 'weight_hh'):
        return {'applied': False, 'reason': 'no weight_hh'}
    n_rnn, n_md, n1 = _md_split(model)
    if not (0 < n1 < n_md) or n_rnn <= 0:
        return {'applied': False, 'reason': 'no MD1/MD2 split'}
    perm, m = _derange_perm(n_md - n1, strength, PATTERN_SEED if seed is None else seed)
    if perm is None:
        return {'applied': False, 'reason': f'strength {strength} moves {m} of {n_md - n1} MD2 rows; need >= 2'}
    _save_original_weights(model, ['weight_hh'])
    with torch.no_grad():
        old, new = _row_permute_block(model.weight_hh.data, n_rnn + n1, n_rnn + n_md, 0, n_rnn, perm)
        dtot, corr = _perm_invariants(old, new)
    return {'applied': True, 'attr': 'weight_hh[MD2, PFC]', 'scope': 'md2_input_rows_permuted', 'n_rows_moved': int(m),
            'n_md2': int(n_md - n1), 'max_abs_column_total_delta': dtot, 'corr_with_original': corr,
            'seed': int(PATTERN_SEED if seed is None else seed)}


def _p_md2_input_patchy_loss(model, strength: float, seed: Optional[int] = None) -> dict:
    """INPUT LOSS on a subset of MD2 cells: zero the PFC-E -> MD2 weights (weight_hh[MD2 rows, E cols]) for a fraction
    `strength` of MD2 cells, chosen by a fixed-seed ranking so the ladder is NESTED (p=0.7 removes a superset of p=0.5).
    Unlike md_hypofunction (uniform scaling of all cortex->MD weights, which keeps WHICH MD cells fire), this silences the
    cortical drive of specific MD2 cells and so changes which cells carry gain. Inhibitory inputs and MD1 are untouched."""
    if not hasattr(model, 'weight_hh'):
        return {'applied': False, 'reason': 'no weight_hh'}
    n_rnn, n_md, n1 = _md_split(model)
    if not (0 < n1 < n_md) or n_rnn <= 0:
        return {'applied': False, 'reason': 'no MD1/MD2 split'}
    idx = getattr(model, 'idx', None)
    if idx is None or 'E' not in idx:
        return {'applied': False, 'reason': 'no E index'}
    n2 = n_md - n1; m = int(round(float(strength) * n2))
    if m < 1:
        return {'applied': False, 'reason': f'strength {strength} selects 0 of {n2} MD2 cells'}
    sd_ = PATTERN_SEED if seed is None else seed
    order = torch.as_tensor(np.random.default_rng([int(sd_), 9]).permutation(n2)[:m], dtype=torch.long)
    rows = n_rnn + n1 + order; cols = torch.as_tensor(idx['E'], dtype=torch.long).reshape(-1)
    _save_original_weights(model, ['weight_hh'])
    with torch.no_grad():
        blk = model.weight_hh.data[rows[:, None], cols[None, :]]
        removed = float(blk.abs().sum()); nnz = int((blk != 0).sum())
        model.weight_hh.data[rows[:, None], cols[None, :]] = 0.0
    return {'applied': True, 'attr': 'weight_hh[MD2 subset, E]', 'scope': 'md2_input_patchy_loss', 'n_cells_lost': m,
            'n_md2': int(n2), 'n_entries_zeroed': nnz, 'abs_weight_removed': removed, 'seed': int(sd_),
            'cells_lost_md2_index': [int(v) for v in order.tolist()]}


def _cue_columns(model):
    """HL cue input columns = range(n_ring_RDM, n_ring_RDM + n_ring_HL) (task.py _HL_task: dim_start = n_ring_RDM,
    cue_dim = n_ring_HL; every cue channel is driven with the SAME HL_sequences). Canonical layout n_input=6, ring 2+2:
    cue = columns {2, 3}. Stimulus is on columns n_input-6 .. n_input-3 = {0, 1, 2, 3}; column n_input-1 = constant rule-id."""
    hp = getattr(model, 'hp', None) or {}
    r, h = int(hp.get('n_ring_RDM', 0)), int(hp.get('n_ring_HL', 0))
    return list(range(r, r + h)), hp


def _p_md_cue_flatten(model, strength: float, axis: str = 'cols') -> dict:
    """PATTERN LOSS on the direct context-cue drive to MD: blend the MD rows of the HL cue columns of weight_ih toward a
    mean, `strength` = 0 none, 1 fully flat.

    axis='cols'  (the literal spec, name md_cue_flatten): each MD row's cue-column entries move toward that row's mean
                 across the cue columns; every MD row's TOTAL over the cue columns is preserved.
                 MEASURED STRUCTURAL NULL ON THE CUE: both HL cue columns carry the identical sequence (task.py _HL_task),
                 so the cue-epoch drive of MD cell m is (W[m,2] + W[m,3]) * c, which a total-preserving blend cannot change.
                 What it does change is the AUDITORY STIMULUS drive: columns {2,3} are also the aud_0 / aud_1 stimulus
                 channels (task.py: stimulus on -6..-3 of n_input=6), carried in the stimulus epoch with different values.
                 That is a stimulus lesion labelled as a cue lesion, the same time-multiplexing trap norse_lif_rnn.py
                 documents at the pfc_no_cue refusal. So this form REFUSES under DISEASE_PERTURBATION_STRICT (default).
    axis='cells' (name md_cue_flatten_cells): within each MD population (MD1, MD2) every cue column's entries move toward
                 their across-cell mean; each column's population total (the mean cue drive per cell) is preserved, the
                 cell-to-cell PATTERN of the cue drive is what flattens. It still changes the aud stimulus drive pattern
                 on the shared columns (weight_ih is time-invariant), reported in info['cue_cols_shared_with_stimulus']."""
    if not hasattr(model, 'weight_ih'):
        return {'applied': False, 'reason': 'no weight_ih'}
    cols, hp = _cue_columns(model)
    n_rnn, n_md, n1 = _md_split(model)
    if not cols or n_md <= 0:
        return {'applied': False, 'reason': 'no HL cue columns (n_ring_HL = 0) or no MD population'}
    n_in = int(model.weight_ih.shape[1])
    shared = [c for c in cols if c in range(n_in - 6, n_in - 2)]
    null_on_cue = bool(axis == 'cols' and len(cols) >= 2 and str(hp.get('rule_name', 'HL_task')) == 'HL_task')
    if null_on_cue:
        msg = (f"[W2] md_cue_flatten (axis='cols') on HL cue columns {cols}: both columns carry the identical cue sequence, "
               f"so a row-total-preserving blend leaves the cue-epoch drive unchanged by construction and only alters the "
               f"aud stimulus drive on shared columns {shared}. Use md_cue_flatten_cells, or set DISEASE_PERTURBATION_STRICT=0.")
        if os.environ.get('DISEASE_PERTURBATION_STRICT', '1') != '0':
            raise RuntimeError(msg)
        print('WARNING ' + msg)
    _save_original_weights(model, ['weight_ih'])
    s = float(strength)
    with torch.no_grad():
        W = model.weight_ih.data
        blk = W[n_rnn:n_rnn + n_md][:, cols].clone()
        if axis == 'cols':
            tgt = blk.mean(dim=1, keepdim=True).expand_as(blk)
        else:
            tgt = torch.empty_like(blk)
            for a, b in ((0, n1), (n1, n_md)):
                tgt[a:b] = blk[a:b].mean(dim=0, keepdim=True).expand(b - a, -1)
        W[n_rnn:n_rnn + n_md, cols] = (1.0 - s) * blk + s * tgt
    return {'applied': True, 'attr': 'weight_ih[MD, cue cols]', 'scope': f'md_cue_flatten_{axis}', 'cue_cols': cols,
            'cue_cols_shared_with_stimulus': shared, 'cue_epoch_null': null_on_cue, 'blend': s}


def _p_gain_half(model, strength: float) -> dict:
    """OPERATOR fault, definition copied from ZHANGSW policy_eval.py:427: W_MD_to_pfc[n_md1:, :] *= (1 - s), i.e. every MD2 row
    of the gain map. UNDER F2b this is NOT renormalised away: _v2_balanced_map equalises E-column totals to their MEAN, and
    the mean scales with s, so the effective gain map is scaled by exactly (1 - s) (verified in test_w2_faults.py)."""
    if not hasattr(model, 'W_MD_to_pfc'):
        return {'applied': False, 'reason': 'no W_MD_to_pfc'}
    n_rnn, n_md, n1 = _md_split(model)
    _save_original_weights(model, ['W_MD_to_pfc'])
    with torch.no_grad():
        model.W_MD_to_pfc.data[n1:, :] *= (1.0 - float(strength))
    return {'applied': True, 'attr': 'W_MD_to_pfc', 'scope': 'md2_gain_rows', 'scale': 1.0 - float(strength),
            'definition': 'W_MD_to_pfc[%d:, :] x %g' % (n1, 1 - float(strength))}


def _p_drive_half(model, strength: float) -> dict:
    """OPERATOR fault, definition copied from ZHANGSW policy_eval.py:429: weight_hh[n_e:n_rnn, n_rnn:] *= (1 - s), i.e. every
    interneuron row (PV, SOM, VIP) x every MD column (MD1 and MD2): the MD -> interneuron drive. Not touched by F2b."""
    if not hasattr(model, 'weight_hh') or getattr(model, 'idx', None) is None or 'E' not in model.idx:
        return {'applied': False, 'reason': 'no weight_hh or E index'}
    n_rnn, n_md, _ = _md_split(model)
    n_e = int(model.idx['E'].numel())
    if not torch.equal(model.idx['E'].cpu().long(), torch.arange(n_e)):
        return {'applied': False, 'reason': 'E cells are not the first n_e indices'}
    _save_original_weights(model, ['weight_hh'])
    with torch.no_grad():
        model.weight_hh.data[n_e:n_rnn, n_rnn:] *= (1.0 - float(strength))
    return {'applied': True, 'attr': 'weight_hh[interneurons, MD]', 'scope': 'md_to_interneuron_drive',
            'scale': 1.0 - float(strength), 'definition': 'weight_hh[%d:%d, %d:] x %g' % (n_e, n_rnn, n_rnn, 1 - float(strength))}


# Fault classes for the pattern-vs-level-vs-drive experiments. 'control' = cortical faults that leave the MD
# operator and the MD readout alone. md_cue_flatten is the literal spec and refuses under STRICT (see its docstring);
# md_cue_flatten_cells is the working form of the same idea.
FAULT_CLASS = {
    'level': ('md_hypofunction', 'md_excitability', 'gain_half', 'md_drive_reduction'),
    'pattern': ('md2_gain_row_permute', 'md2_input_row_permute', 'md_cue_flatten', 'md_cue_flatten_cells',
                'md2_input_patchy_loss'),   # [2026-10-05] input loss that changes WHICH MD2 cells carry gain
    'drive': ('pv_output_hypo', 'md_pv_contact_loss_syn', 'drive_half'),
    'control': ('pyr_synaptic_gain_loss', 'ei_imbalance'),   # ei_imbalance = SOM -> E synapse removal (1.0 = all removed)
}


def apply_perturbation(model, name: str, strength: float, seed: Optional[int] = None,
                       _skip_clear: bool = False) -> dict:
    """Apply a named perturbation to a loaded model.

    Returns a dict describing what was applied. Caller should keep this for logging.
    """
    if name not in PERTURBATION_NAMES:
        raise ValueError(f'unknown perturbation {name!r}; expected one of {PERTURBATION_NAMES}')

    if name == 'none' or strength == 0.0:
        if not _skip_clear:
            clear_perturbation(model)
        return {'name': name, 'strength': float(strength), 'applied': False, 'reason': 'no-op'}

    # [2026-09-11, SCZ_MODELING, independent code test] SEVERITY RANGE GUARD. These faults multiply a
    # weight block or scalar by (1 - strength), so strength > 1 makes the factor NEGATIVE and flips the
    # sign of every entry (measured at 1.5: all 191,378 E->MD and all 55,634 PV->E weights flipped,
    # md_ou_boost -0.5) while still reporting applied=True, i.e. a silent Dale violation. Fail fast.
    # schizo_composite applies 0.5*s and 0.3*s, so its sign-safe ceiling is s = 2.0. No existing dump
    # used a value outside these ranges.
    _UNIT_RANGE = ('reduced_mult', 'reduced_add', 'pv_hypo', 'md_drive_reduction', 'mult_add_lesion',
                   'md_hypofunction', 'md_excitability', 'md_excitability_partial', 'md_excitability_uniform',
                   'pv_output_hypo', 'pyr_synaptic_gain_loss',
                   'md2_gain_row_permute', 'md2_input_row_permute', 'md_cue_flatten', 'md_cue_flatten_cells',
                   'gain_half', 'drive_half', 'md2_input_patchy_loss')
    _s = float(strength)
    if name in _UNIT_RANGE and not (0.0 < _s <= 1.0):
        raise ValueError(f'{name} severity must be in (0, 1]; got {_s} (factor 1 - s would flip the sign)')
    if name == 'schizo_composite' and not (0.0 < _s <= 2.0):
        raise ValueError(f'schizo_composite severity must be in (0, 2]; got {_s}')
    if name == 'md_inhibition_up' and not (_s > 0.0):
        raise ValueError(f'md_inhibition_up severity must be > 0; got {_s}')

    # Clear any prior perturbation before applying a new one.
    # [2026-09-09] _skip_clear=True is used by apply_perturbations() to STACK faults: without it
    # the second fault restores the original weights and silently undoes the first.
    if not _skip_clear:
        clear_perturbation(model)

    info = {'name': name, 'strength': float(strength)}

    if name == 'reduced_mult':
        info.update(_p1_reduced_mult(model, strength))
    elif name == 'reduced_add':
        info.update(_p2_reduced_add(model, strength))
    elif name == 'burst_dampen':
        hook = _BurstDampenHook(strength=strength)
        model._disease_perturbation = hook
        info.update({'applied': True, 'hook_type': 'burst_dampen'})
    elif name == 'pv_hypo':
        info.update(_p_pv_hypo(model, strength))
    elif name == "md_drive_reduction":
        info.update(_p_md_drive_reduction(model, strength))
    elif name == "schizo_composite":
        info.update(_p_schizo_composite(model, strength))
    elif name == "mult_add_lesion":
        info.update(_p_mult_add_lesion(model, strength))
    elif name == 'ei_imbalance':
        info.update(_p_ei_imbalance(model, strength, source='SOM'))
    elif name == 'ei_imbalance_pv':
        info.update(_p_ei_imbalance(model, strength, source='PV'))
        # [2026-09-11, 34.122] Delevich 2020's -39.5% mIPSC frequency pools ALL GABA terminals onto E,
        # so 0.395 is a LOWER BOUND on the PV-only severity. Matched dose = 0.395 / PV share of E's
        # inhibition, MEASURED on canonical CANON2_N28_s456 E50: 0.915 by |w| -> 0.43; 0.716 by synapse
        # count -> 0.55. (An earlier 0.60 used CANON_n1024_s42's count share 0.654; wrong checkpoint.)
        # Checkpoint-specific: recompute these for any other network.
        info.update({'anchor_severity_lower_bound': 0.395, 'anchor_severity_weight': 0.43,
                     'anchor_severity_count': 0.55,
                     'anchor_mechanism_note': 'Delevich favour reduced PV release (=pv_output_hypo); '
                                              'synapse loss is their alternative'})
    elif name == 'ei_imbalance_all':
        info.update(_p_ei_imbalance(model, strength, source='ALL'))
    elif name == 'ei_imbalance_pv_pfc':
        info.update(_p_ei_imbalance(model, strength, source='PV', targets='PFC'))
    elif name == 'md_hypofunction':
        info.update(_p_md_hypofunction(model, strength))
    elif name in ('md_excitability', 'md_excitability_partial'):
        # [2026-09-15, USER: make the right form the default and required] The canonical name now resolves to the
        # PARTIAL-EXPRESSION form, because that is what the experiment did: Parnaudeau's hM4D transgene reached
        # 27 +/- 6 % of MD neurons (p.1153 Fig 1C) and the headline statistic is a FRACTION OF UNITS (42.5 -> 6.1 %,
        # p.1156 Fig 5A), which a population-uniform scalar cannot move. This gap was logged repeatedly (matrix
        # 7659, 9811, 10027: 'a uniform scalar is a different object even at matched power') and never acted on;
        # every fault number recorded before today used the uniform form. The old behaviour is still reachable,
        # ONLY under its own explicit name, so old dumps can be re-scored and the two can be compared.
        info.update(_p_md_excitability_partial(model, strength))
    elif name == 'md_excitability_uniform':
        info.update(_p_md_excitability(model, strength))
    elif name == 'md_inhibition_up':
        info.update(_p_md_inhibition_up(model, strength))
    elif name == 'pv_output_hypo':
        info.update(_p_pv_output_hypo(model, strength))
    elif name == 'pyr_synaptic_gain_loss':
        info.update(_p_pyr_synaptic_gain_loss(model, strength))
    elif name == 'md2_gain_row_permute':
        info.update(_p_md2_gain_row_permute(model, strength, seed=seed))
    elif name == 'md2_input_row_permute':
        info.update(_p_md2_input_row_permute(model, strength, seed=seed))
    elif name == 'md2_input_patchy_loss':
        info.update(_p_md2_input_patchy_loss(model, strength, seed=seed))
    elif name == 'md_cue_flatten':
        info.update(_p_md_cue_flatten(model, strength, axis='cols'))
    elif name == 'md_cue_flatten_cells':
        info.update(_p_md_cue_flatten(model, strength, axis='cells'))
    elif name == 'gain_half':
        info.update(_p_gain_half(model, strength))
    elif name == 'drive_half':
        info.update(_p_drive_half(model, strength))
    # [2026-09-11, matrix 34.122] cell-wise variants reproduce Zhang 2025's RELEASED operators
    # (tools.py:646-662: all outputs of the first int(n*p) source cells). Opt-in; defaults above unchanged.
    elif name == 'ei_imbalance_cellwise':
        info.update(_p_ei_imbalance(model, strength, source='SOM', selection='cell'))
    elif name == 'ei_imbalance_pv_cellwise':
        info.update(_p_ei_imbalance(model, strength, source='PV', selection='cell'))
    elif name == 'ei_imbalance_pv_pfc_cellwise':
        info.update(_p_ei_imbalance(model, strength, source='PV', targets='PFC', selection='cell'))
    elif name == 'md_pv_contact_loss':
        info.update(_p_md_pv_contact_loss(model, strength))
    elif name == 'md_pv_contact_loss_syn':
        # [2026-09-11, 34.127h] synaptic routes only; the gain column is kept (see the docstring).
        info.update(_p_md_pv_contact_loss(model, strength, routes='synaptic'))
    elif name == "md_noise":
        hook = _MDNoiseHook(strength=strength, seed=seed)
        model._disease_perturbation = hook
        info.update({'applied': True, 'hook_type': 'md_noise'})

    # ================================================================================
    # [DEAD-CELL GUARD 2026-09-03] MAKE A NO-OP FAULT ANNOUNCE ITSELF.
    # ================================================================================
    # WHY. A fault family queued on 2026-09-03 had 9 DEAD CELLS OF 18 and none of them
    # announced it:
    #   (a) `reduced_mult` REFUSES on an additive checkpoint (correctly - there is no
    #       multiplicative arm to scale) and returns applied=False, killing 3 cells while
    #       the dump still writes rows that look like results;
    #   (b) `md_inhibition_up` becomes an EXACT NO-OP once --no_i_to_md is on, because it
    #       scales precisely the block that flag zeroes, and it returns applied=True with
    #       ZERO weight changed - a silent null that reads as a scientific negative.
    # Neither is a crash. Both produce complete, plausible, empty rows. That is the
    # silent-failure shape this project's own rules are mostly about.
    #
    # THE GUARD: measure the ACTUAL weight delta, not the flag. A perturbation that claims
    # applied=True and moved nothing is a defect regardless of why. Set
    # DISEASE_PERTURBATION_STRICT=0 to downgrade to a warning (for a deliberate null arm).
    _delta = float('nan')
    try:
        _bk = getattr(model, '_disease_orig_weights', None)
        if _bk:
            _d = 0.0
            for _attr, _orig in _bk.items():
                _cur = getattr(model, _attr, None)
                if _cur is not None:
                    _cur = _cur.data if hasattr(_cur, 'data') else _cur
                    _d += float((_cur - _orig.to(_cur.device)).abs().sum())
            _delta = _d
    except Exception as _e:                      # never let the guard break a run
        info['guard_error'] = repr(_e)[:120]
    info['abs_weight_delta'] = _delta

    # EXEMPT IS NOT UNCHECKED. Hook and scalar faults legitimately move no weights, but a hook
    # that FAILED TO ATTACH also moves no weights, and the weight test cannot tell the two apart.
    # So each exempted category gets its own POSITIVE LIVENESS ASSERTION rather than being trusted
    # by construction -- the thing nobody checks is exactly where the defect lives.
    _hooked = hasattr(model, '_disease_perturbation') and getattr(model, '_disease_perturbation', None) is not None
    _sc_bk = getattr(model, '_pert_scalar_backup', None) or {}
    _sc_moved = False
    for _k, _v0 in _sc_bk.items():
        try:
            _vn = getattr(model, _k, None)
            # [2026-09-15] A scalar may legitimately be REPLACED BY A PER-UNIT VECTOR (md_excitability_partial
            # expresses the fault in 27 % of MD cells that way). `vector != scalar` is then an elementwise
            # comparison whose truth value is ambiguous, and the bare `!=` raised or read False, so this guard
            # reported a live fault as a silent no-op. Compare shape first, then contents, before falling back.
            if hasattr(_vn, "shape") or hasattr(_v0, "shape"):
                import numpy as _np2
                _a0 = _np2.asarray(_v0, dtype=float) if not hasattr(_v0, "detach") else _v0.detach().cpu().numpy()
                _a1 = _np2.asarray(_vn, dtype=float) if not hasattr(_vn, "detach") else _vn.detach().cpu().numpy()
                if _a0.shape != _a1.shape or not _np2.allclose(_a0, _a1):
                    _sc_moved = True
                    break
                continue
            if _vn != _v0:
                _sc_moved = True
                break
        except Exception:
            pass
    info['hook_live'] = bool(_hooked)
    info['scalar_moved'] = bool(_sc_moved)
    _scalars = bool(_sc_bk)

    # A fault that declared a hook but did not attach one, or edited scalars that did not move.
    if info.get('applied') and (info.get('hook_type') and not _hooked):
        _m = (f"[DEAD-CELL GUARD] perturbation {name!r} declares hook_type "
              f"{info.get('hook_type')!r} but NO hook is attached to the model. The cell will run "
              f"unperturbed and its row is not a null result.")
        info['dead_cell'] = True
        if os.environ.get('DISEASE_PERTURBATION_STRICT', '1') != '0':
            raise RuntimeError(_m)
        print("WARNING " + _m)
    if info.get('applied') and _scalars and not _sc_moved and not _hooked:
        _m = (f"[DEAD-CELL GUARD] perturbation {name!r} backed up scalars but NONE of them "
              f"changed value. Silent no-op on the scalar path.")
        info['dead_cell'] = True
        if os.environ.get('DISEASE_PERTURBATION_STRICT', '1') != '0':
            raise RuntimeError(_m)
        print("WARNING " + _m)

    if info.get('applied') and not _hooked and not _scalars:
        import math as _math
        # NON-FINITE IS A FAILED MEASUREMENT, NOT A PASS, AND IT IS CHECKED EXPLICITLY.
        # The first version of this guard read a backup attribute that does not exist
        # (`_pert_weight_backup`; the real name is `_disease_orig_weights`), which left _delta as
        # NaN. Written as `delta > tol` a NaN would have SILENTLY PASSED EVERYTHING; written as
        # below it raises, which is the self-correcting direction. Keep it this way so a future
        # rename cannot reintroduce the quiet version.
        if not _math.isfinite(_delta) or _delta == 0.0:
            _msg = (f"[DEAD-CELL GUARD] perturbation {name!r} @ strength {strength} reports "
                    f"applied=True but changed NO weights (abs_weight_delta={_delta}). "
                    f"This is a silent no-op and any row from it is not a null result. "
                    f"Common cause: the target block was zeroed by another flag "
                    f"(e.g. md_inhibition_up under --no_i_to_md).")
            info['dead_cell'] = True
            if os.environ.get('DISEASE_PERTURBATION_STRICT', '1') != '0':
                raise RuntimeError(_msg)
            print("WARNING " + _msg)
    elif not info.get('applied'):
        _msg = (f"[DEAD-CELL GUARD] perturbation {name!r} was REFUSED: "
                f"{info.get('reason', 'no reason given')}. The cell produced no perturbation.")
        info['dead_cell'] = True
        if os.environ.get('DISEASE_PERTURBATION_STRICT', '1') != '0':
            raise RuntimeError(_msg)
        print("WARNING " + _msg)

    model._disease_perturbation_info = info
    return info


def _restore_scalars(model) -> None:
    """Undo _p_md_excitability's scalar edits (weights are handled by
    _restore_original_weights)."""
    bk = getattr(model, '_pert_scalar_backup', None)
    if bk:
        for k, v in bk.items():
            try:
                setattr(model, k, v)
            except Exception:
                pass
        model._pert_scalar_backup = {}


def clear_perturbation(model) -> None:
    _restore_scalars(model)
    """Remove any active perturbation. Restores cached weights and clears the hook."""
    _restore_original_weights(model)
    if hasattr(model, '_disease_perturbation'):
        try:
            model._disease_perturbation = None
        except Exception:
            pass
    if hasattr(model, '_disease_perturbation_info'):
        try:
            del model._disease_perturbation_info
        except Exception:
            pass

class _CompositeHook:
    """Sum the currents of SEVERAL hook faults so a second hook cannot overwrite the first.

    [2026-09-09, SCZ_MODELING 34.19] Both hook faults install by bare assignment to
    `model._disease_perturbation`, and the forward pass (norse_lif_rnn.py:2395) reads ONE callable and
    calls it once per substep. So `apply_perturbations` composed WEIGHT faults correctly but silently
    dropped all but the last HOOK fault, and the dead-cell guard could not see it: with any hook attached
    `hook_live` reads True for every hook fault, and `abs_weight_delta` is legitimately 0.0 for all of
    them, so both rows read applied=True / hook_live=True while one never ran.

    Summation is the correct composition because both hooks return a current ADDED to the MD slice of
    `i_total`. `reset()` is forwarded because `_BurstDampenHook` and `_MDNoiseHook` both carry per-run state.
    """

    def __init__(self, hooks):
        self.hooks = list(hooks)

    def __call__(self, model, frame_idx, substep_idx, md_spikes_prev):
        total = None
        for h in self.hooks:
            out = h(model, frame_idx, substep_idx, md_spikes_prev)
            if out is None:
                continue
            total = out if total is None else total + out
        return total

    def reset(self):
        for h in self.hooks:
            r = getattr(h, 'reset', None)
            if callable(r):
                r()

    def __len__(self):
        return len(self.hooks)


def apply_perturbations(model, faults, seed=None) -> dict:
    """Apply SEVERAL faults at once, in order, without any of them undoing the others.

    `faults` = iterable of (name, strength). Clears once up front, then applies each with
    `_skip_clear=True`. Returns {'names': [...], 'strengths': [...], 'order': 'a+b', 'applied': bool,
    'per_fault': [info, ...]}, so a log line names exactly what was installed.

    WHY THIS EXISTS: the interaction index (change under two faults minus the sum of the single-fault
    changes) is the paper's factorial claim and it cannot be computed with a one-fault API.
    """
    faults = [(n, float(s_)) for n, s_ in faults if n and n != 'none' and float(s_) != 0.0]
    clear_perturbation(model)
    if not faults:
        return {'names': [], 'strengths': [], 'order': '', 'applied': False, 'per_fault': []}
    infos, hooks = [], []
    for n, s_ in faults:
        infos.append(apply_perturbation(model, name=n, strength=s_, seed=seed, _skip_clear=True))
        # [2026-09-09] A hook fault installs by assigning model._disease_perturbation, so the NEXT hook
        # would overwrite it. Capture each one as it is installed, then re-install the sum below.
        if infos[-1].get('hook_type'):
            h = getattr(model, '_disease_perturbation', None)
            if h is not None:
                hooks.append(h)
    n_hooks_requested = sum(1 for i in infos if i.get('hook_type'))
    if len(hooks) > 1:
        model._disease_perturbation = _CompositeHook(hooks)
    # LIVENESS ASSERTION (SCZ_MODELING 34.19): count hooks REQUESTED against hooks REACHABLE from the
    # model. A per-fault flag reads a SHARED attribute and cannot tell "my hook is attached" from
    # "someone's hook is attached", which is exactly how the overwrite stayed silent.
    _inst = getattr(model, '_disease_perturbation', None)
    n_hooks_reachable = (len(_inst) if isinstance(_inst, _CompositeHook)
                         else (1 if _inst is not None else 0))
    if n_hooks_requested != n_hooks_reachable:
        raise RuntimeError(
            f"[apply_perturbations] {n_hooks_requested} hook fault(s) requested but "
            f"{n_hooks_reachable} reachable from the model; a hook was overwritten. "
            f"faults={[n for n, _ in faults]}")
    out = {'names': [n for n, _ in faults], 'strengths': [s_ for _, s_ in faults],
           'order': '+'.join(f'{n}@{s_:g}' for n, s_ in faults),
           'applied': any(i.get('applied') for i in infos), 'per_fault': infos,
           'n_hooks_requested': n_hooks_requested, 'n_hooks_reachable': n_hooks_reachable,
           'hooks_composed': bool(len(hooks) > 1)}
    try:
        model._disease_perturbation_info = out
    except Exception:
        pass
    return out


if __name__ == '__main__':
    # [2026-09-11, matrix 34.126] WEIGHT-LEVEL SELF-TEST. Usage: python disease_perturbations.py <checkpoint.pt>
    # For each fault: applied=True, every changed entry lies inside the intended block and is now exactly 0,
    # and clear_perturbation restores every tensor byte-identically. CPU only; no forward pass.
    import sys, types, os
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..', 'pfc-md', 'multi_4present_context'))
    from cell_type_utils import make_type_indices
    ck = torch.load(sys.argv[1], map_location='cpu', weights_only=False)
    sd, hp = ck['model_state_dict'], ck['hp']
    n_rnn, n_md = hp['n_rnn'], hp['n_md']
    n_e = int(n_rnn * hp['e_prop']); n_i = n_rnn - n_e
    ATTRS = ('weight_hh', 'W_MD_to_pfc', 'W_MD_to_PFC_add')

    def _fresh():
        m = types.SimpleNamespace(n_rnn=n_rnn, n_md=n_md, l_hybrid=True, l_zhang=True,
                                  idx=make_type_indices(n_e, n_i // 3, n_i // 3, n_i - 2 * (n_i // 3)))
        for a in ATTRS:
            setattr(m, a, torch.nn.Parameter(sd[a].clone(), requires_grad=False))
        return m

    def _mask(shape, rows, cols):
        M = torch.zeros(shape, dtype=torch.bool); M[rows[:, None], cols[None, :]] = True; return M

    idx = _fresh().idx; E, PV, SOM = idx['E'], idx['PV'], idx['SOM']
    PFC = torch.cat([idx[k] for k in ('E', 'PV', 'SOM', 'VIP')]); H = sd['weight_hh'].shape
    md, allmd, pv40 = torch.arange(n_rnn, n_rnn + n_md), torch.arange(n_md), PV[:int(PV.numel() * .4)]
    cases = [('ei_imbalance_cellwise', .5, {'weight_hh': _mask(H, E, SOM[:int(SOM.numel() * .5)])}),
             ('ei_imbalance_pv_cellwise', .5, {'weight_hh': _mask(H, E, PV[:int(PV.numel() * .5)])}),
             ('ei_imbalance_pv_pfc_cellwise', .5, {'weight_hh': _mask(H, PFC, PV[:int(PV.numel() * .5)])}),
             ('md_pv_contact_loss', .4, {'weight_hh': _mask(H, pv40, md),
                                         'W_MD_to_pfc': _mask(sd['W_MD_to_pfc'].shape, allmd, pv40),
                                         'W_MD_to_PFC_add': _mask(sd['W_MD_to_PFC_add'].shape, allmd, pv40)}),
             ('ei_imbalance', .5, {'weight_hh': _mask(H, E, SOM)}),
             ('ei_imbalance_pv', .5, {'weight_hh': _mask(H, E, PV)}),
             ('ei_imbalance_pv_pfc', .5, {'weight_hh': _mask(H, PFC, PV)}),
             ('md2_input_patchy_loss', .5, {'weight_hh': _mask(H, torch.arange(n_rnn + int(hp.get('n_md1', n_md // 2)), n_rnn + n_md), E)})]
    all_ok = True
    for nm, s, allowed in cases:
        m = _fresh(); info = apply_perturbation(m, nm, s)
        ch = {a: (getattr(m, a).data != sd[a]).nonzero() for a in ATTRS}
        n = sum(d.shape[0] for d in ch.values())
        bad = sum(int((~allowed[a][d[:, 0], d[:, 1]]).sum()) if a in allowed else d.shape[0]
                  for a, d in ch.items() if d.shape[0])
        nz = sum(int((getattr(m, a).data[d[:, 0], d[:, 1]] != 0).sum()) for a, d in ch.items() if d.shape[0])
        clear_perturbation(m)
        rest = all(torch.equal(getattr(m, a).data, sd[a]) for a in ATTRS)
        ok = bool(info.get('applied')) and n > 0 and bad == 0 and nz == 0 and rest
        all_ok &= ok
        print(f"{'PASS' if ok else 'FAIL'} {nm}@{s}: zeroed={n} outside={bad} nonzero_after={nz} restored={rest} "
              f"cells={info.get('n_cells_silenced', info.get('n_pv_cells_denervated'))} "
              f"kept={info.get('inhibition_retained_frac')}")
    # SCALING faults [audit 2026-09-11]: every changed entry lies in the block and equals orig*scale.
    MDr = torch.arange(n_rnn, n_rnn + n_md)
    scal = [('md_hypofunction', .5, {'weight_hh': (_mask(H, MDr, E), .5)}),
            ('pv_output_hypo', .5, {'weight_hh': (_mask(H, E, PV), .5)}),
            ('pyr_synaptic_gain_loss', .5, {'weight_hh': (_mask(H, E, E), .5)}),
            ('md_drive_reduction', .5, {'W_MD_to_pfc': (torch.ones_like(sd['W_MD_to_pfc'], dtype=torch.bool), .5),
                                        'W_MD_to_PFC_add': (torch.ones_like(sd['W_MD_to_PFC_add'], dtype=torch.bool), .5)})]
    for nm, s, allowed in scal:
        m = _fresh(); info = apply_perturbation(m, nm, s); ok = bool(info.get('applied'))
        for a in ATTRS:
            W0, W1 = sd[a], getattr(m, a).data
            if a in allowed:
                M, sc = allowed[a]
                ok &= torch.allclose(W1[M], W0[M] * sc) and torch.equal(W1[~M], W0[~M]) and bool((W0[M] != 0).any())
            else:
                ok &= torch.equal(W1, W0)
        clear_perturbation(m); ok &= all(torch.equal(getattr(m, a).data, sd[a]) for a in ATTRS)
        all_ok &= ok; print(f"{'PASS' if ok else 'FAIL'} {nm}@{s}: block scaled x{1 - s}, rest untouched, restored")
    m = _fresh(); m.md_ou_boost = float(hp.get('md_ou_boost', 1.0)); b0 = m.md_ou_boost
    info = apply_perturbation(m, 'md_excitability', .375)
    ok = bool(info.get('applied')) and abs(m.md_ou_boost - b0 * .625) < 1e-12 and all(torch.equal(getattr(m, a).data, sd[a]) for a in ATTRS)
    clear_perturbation(m); ok &= (m.md_ou_boost == b0)
    all_ok &= ok; print(f"{'PASS' if ok else 'FAIL'} md_excitability@0.375: md_ou_boost {b0} -> x0.625, no weight moved, restored")
    print('ALL PASS' if all_ok else 'SOME FAILED'); sys.exit(0 if all_ok else 1)
