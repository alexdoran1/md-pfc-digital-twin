"""
Cell Type Utilities for PFC-MD Spiking Network

Provides functions for:
- Splitting inhibitory populations into PV/SOM/VIP subtypes
- Creating cell-type-specific connectivity masks
- Enforcing Dale's law (sign constraints)
- Managing MD dual-channel targeting (MD1→PV, MD2→VIP)

References:
- PV/SOM/VIP circuit motifs: Pfeffer et al., Nat Neurosci 2013
- VIP→SOM disinhibition: Pi et al., Nature 2013
- PV↔gamma, SOM↔beta: Chen et al., Neuron 2017
"""

import torch


def split_inhibitory(n_i, pv_frac=None, som_frac=None):
    """
    Split generic inhibitory population into three subtypes.

    MATCHES ORIGINAL PFC-MD: Uses EQUAL splits (i_size_one each)
    This aligns with tools.py mask_type1_train() convention.

    Args:
        n_i: Total number of inhibitory neurons
        pv_frac: DEPRECATED (kept for compatibility, not used)
        som_frac: DEPRECATED (kept for compatibility, not used)

    Returns:
        n_pv: Number of parvalbumin neurons (fast perisomatic inhibition, gamma)
        n_som: Number of somatostatin neurons (slow dendritic inhibition, beta)
        n_vip: Number of VIP neurons (disinhibitory, targets SOM)

    Note:
        Original pfc-md uses EQUAL splits: n_pv = n_som = n_vip = n_i // 3
        Remainder neurons assigned to maintain total
    """
    i_size_one = n_i // 3
    n_pv = i_size_one
    n_som = i_size_one
    n_vip = n_i - (n_pv + n_som)  # Handles remainder
    return n_pv, n_som, n_vip


def make_type_indices(n_e, n_pv, n_som, n_vip):
    """
    Create neuron index ranges for each cell type.

    Args:
        n_e: Number of excitatory neurons
        n_pv: Number of PV neurons
        n_som: Number of SOM neurons
        n_vip: Number of VIP neurons

    Returns:
        idx: Dict with keys 'E', 'PV', 'SOM', 'VIP'
             Each value is a torch.Tensor of neuron indices

    Layout:
        [0 ... n_e-1]: Excitatory
        [n_e ... n_e+n_pv-1]: PV
        [n_e+n_pv ... n_e+n_pv+n_som-1]: SOM
        [n_e+n_pv+n_som ... n_total-1]: VIP
    """
    idx = {}
    idx['E'] = torch.arange(0, n_e)
    base = n_e
    idx['PV'] = torch.arange(base, base + n_pv)
    base += n_pv
    idx['SOM'] = torch.arange(base, base + n_som)
    base += n_som
    idx['VIP'] = torch.arange(base, base + n_vip)
    return idx


def pfc_mask(n_total, idx, in_degree_K=None, som_som=True):
    """
    Create connectivity mask enforcing PFC microcircuit motifs.

    in_degree_K (default None = dense, byte-identical to the original behavior):
        If set to a positive int, each postsynaptic neuron keeps at most K of its allowed
        presynaptic partners (randomly subsampled via the GLOBAL torch RNG, so the sparsity is
        deterministic and seed-dependent given train.py's torch.manual_seed(seed)). This holds the
        recurrent IN-DEGREE constant as N grows (constant-in-degree connectivity) instead of letting
        it scale with N, addressing the scale-dependent E-starvation diagnosed Jun 14. Dale's law and
        the cell-type block structure are preserved (we only drop allowed edges, never flip signs).

    Args:
        n_total: Total number of neurons (n_e + n_pv + n_som + n_vip)
        idx: Dict of cell-type indices from make_type_indices()

    Returns:
        M: [n_total, n_total] binary mask (1=allow, 0=block)
           Rows: postsynaptic neurons
           Cols: presynaptic neurons

    Circuit motifs enforced (from paper):
        E → E, PV, SOM, VIP (excitatory neurons drive all types)
        PV → E, PV (perisomatic inhibition + self-regulation)
        SOM → E, PV, SOM, VIP (dendritic inhibition + cross-inhibition)
        VIP → SOM (strong disinhibition)

    Forbidden connections (zero in mask):
        PV → VIP = 0 (blocked)
        PV → SOM = 0 (blocked)
        VIP → E = 0 (blocked)
        VIP → PV = 0 (blocked)

    Reference:
        Pfeffer et al., Nat Neurosci 2013 - VIP→SOM disinhibitory motif, I→I connections
        Pi et al., Nature 2013 - VIP-mediated disinhibition in cortex
        Chen et al., Neuron 2017 - PV/SOM distinct roles in oscillations
    """
    M = torch.zeros(n_total, n_total)  # rows: post, cols: pre
    E = idx['E']
    PV = idx['PV']
    SOM = idx['SOM']
    VIP = idx['VIP']

    # E → all cell types (allow learning, sign enforced by Dale's law)
    M[E[:, None], E] = 1.0      # E → E recurrence
    M[PV[:, None], E] = 1.0     # E → PV
    M[SOM[:, None], E] = 1.0    # E → SOM
    M[VIP[:, None], E] = 1.0    # E → VIP

    # PV → E (broad perisomatic inhibition, gamma generator)
    M[E[:, None], PV] = 1.0

    # PV → PV (self-regulation, prevents runaway gamma oscillations)
    M[PV[:, None], PV] = 1.0

    # SOM → E (dendritic inhibition, slower, beta-associated)
    M[E[:, None], SOM] = 1.0

    # SOM → PV (cross-inhibitory stabilization, beta-gamma coupling)
    M[PV[:, None], SOM] = 1.0

    # SOM -> SOM. Pfeffer, Xue, He, Huang & Scanziani 2013 Nat Neurosci 16:1068 report that
    # SOM cells specifically AVOID inhibiting each other, while PV cells do inhibit each
    # other. The legacy default (1.0) contradicts that measurement and is kept only so
    # existing checkpoints reproduce; pass som_som=False for the measured connectivity.
    if som_som:
        M[SOM[:, None], SOM] = 1.0

    # SOM → VIP (cross-inhibitory stabilization)
    M[VIP[:, None], SOM] = 1.0

    # VIP → SOM (disinhibition - opens gate to E when VIP active)
    M[SOM[:, None], VIP] = 1.0

    # VIP → PV: blocked (empirical finding - VIP mainly targets SOM)
    # M[PV[:, None], VIP] = 0.0  # (already zero, explicit for clarity)

    # Constant-in-degree subsampling (flag-guarded; default-off path above is unchanged).
    if in_degree_K is not None and int(in_degree_K) > 0:
        K = int(in_degree_K)
        edges_before = float(M.sum().item())
        for i in range(n_total):
            allowed = torch.nonzero(M[i] > 0, as_tuple=False).flatten()
            if allowed.numel() > K:
                perm = torch.randperm(allowed.numel())  # global RNG = seed-dependent + reproducible
                M[i, allowed[perm[K:]]] = 0.0
        edges_after = float(M.sum().item())
        print(f"  [CONST-IN-DEGREE] K={K}: edges {int(edges_before)} -> {int(edges_after)}, "
              f"mean PFC in-degree {edges_before/n_total:.0f} -> {edges_after/n_total:.0f}", flush=True)

    return M


def overlap_mask(n_e, overlap_pct):
    """Create E-to-E connectivity mask for constrained pool overlap.

    Splits E neurons into three contiguous groups:
      [0 : n_vis_excl]                     = visual-exclusive
      [n_vis_excl : n_vis_excl + n_shared]  = shared (both pools)
      [n_vis_excl + n_shared : n_e]         = auditory-exclusive

    Allowed: vis-excl <-> vis-excl, vis-excl <-> shared, shared <-> shared,
             aud-excl <-> aud-excl, aud-excl <-> shared
    Blocked: vis-excl <-> aud-excl (both directions)

    Returns:
        M_ee: [n_e, n_e] binary mask (rows=post, cols=pre)
        pool_info: dict with pool sizes and index ranges
    """
    n_shared = int(overlap_pct / 100.0 * n_e)
    n_vis_excl = (n_e - n_shared) // 2
    n_aud_excl = n_e - n_shared - n_vis_excl

    M_ee = torch.ones(n_e, n_e)

    if n_vis_excl > 0 and n_aud_excl > 0:
        aud_start = n_vis_excl + n_shared
        # Block vis-excl <-> aud-excl (both directions)
        M_ee[aud_start:n_e, 0:n_vis_excl] = 0.0
        M_ee[0:n_vis_excl, aud_start:n_e] = 0.0

    pool_info = {
        'n_shared': n_shared,
        'n_vis_excl': n_vis_excl,
        'n_aud_excl': n_aud_excl,
    }
    return M_ee, pool_info


def md_masks(n_total, idx, md1_ids, md2_ids,
             md_e_rel=None, md_channel_overlap=0.0, md_binary_mask=False,
             md_som_frac=0.0, rng=None):
    """
    Create MD->PFC connectivity masks for dual channels.

    ------------------------------------------------------------------------------------------
    2026-09-02 BUG FIX + LITERATURE RECALIBRATION. READ THIS BEFORE CHANGING ANYTHING.

    THE BUG (measured, not inferred). This function returned a NON-BINARY mask (E rows = 0.3),
    and that mask is re-applied MULTIPLICATIVELY after every optimizer step at TWO sites:
    norse_lif_rnn.py:3036-3037 (apply_dale_constraint, per-step under --dale_full) and
    utils.py:387-388 (project_spectral_radius_hard_cap, called at train.py:3937 immediately
    after optimizer.step()). So the MD->E block was multiplied by 0.3*0.3 = 0.09 EVERY STEP.
    Its fixed point is w ~ 0.099 * lr * grad: the MD->E weights were pinned at a tenth of ONE
    gradient step, permanently. They did not fail to learn, they were structurally prevented
    from learning.

    MEASURED on four canonical checkpoints (mean |w| of the block):
        hybrid s21    MD1->PV 2.96e-02  vs MD1->E 1.59e-05  ( 1861x)  104832/104832 nonzero
        additive s21  MD1->PV 2.14e-02  vs MD1->E 5.55e-06  ( 3850x)  104832/104832 nonzero
        CANON_s42     MD1->PV 2.29e-02  vs MD1->E 2.53e-07  (90000x)   15811/104832 nonzero
        ADD_s21_LRD3  MD1->PV 5.21e-04  vs MD1->E 6.74e-07  (  773x)   40555/104832 nonzero
    The same block being 100% nonzero in one model and 15% nonzero in another, with values 60x
    apart, is float underflow from repeated multiplication. It is not a training outcome.

    THE FIX. Separate the two jobs the old return value was doing at once:
      * the MASK says WHERE a synapse may exist (binary, safe to re-apply every step);
      * the INIT SCALE says HOW STRONG it starts (applied ONCE, see md_init_scales).
    md_masks() still returns the legacy fused array by default, so every existing checkpoint and
    every default-flag run stays byte-identical. md_binary_mask=True selects the fixed path.

    THE RECALIBRATION (why 0.3 was the wrong number even before the decay). The old 0.3 made
    MD->E three times WEAKER than MD->PV. The measured anatomy runs the other way:
      * Collins, Anastasiades, Marlin & Carter 2018, Neuron: MD-evoked EPSC onto L2/3 pyramidal
        467 +- 91 pA (the largest MD-evoked current in our corpus); L5 pyramidal 153 +- 30 pA.
      * Delevich, Tucciarone, Huang & Li 2015, J Neurosci 35:5743: MD->PV EPSC 167.2 pA.
    md_e_rel is the MD->E : MD->PV amplitude ratio. CAVEAT, and the reason this is a flag rather
    than a new hardcoded default: those two numbers come from two different papers and
    preparations, which is a family crossing under CLAUDE.md rule 9. Prefer a within-paper ratio
    if one exists.

    THE OVERLAP (Mukherjee, Lam, Wimmer & Halassa 2021, Nature). The two MD populations are
    separable but NOT disjoint: D2-expressing cells target VIP, GRIK4-expressing cells target
    PV, with a reported 5-15% overlap. The legacy masks are perfectly disjoint (MD1->VIP and
    MD2->PV measured as hard zero in every checkpoint above). md_channel_overlap adds that
    fraction of cross-channel targets, drawn from `rng` so it is reproducible.

    Args:
        n_total: total PFC neurons
        idx: dict of cell-type indices
        md1_ids / md2_ids: indices of the two MD channels
        md_e_rel: MD->E strength relative to MD->PV. None = legacy 0.3. Used for the fused
            legacy mask; under md_binary_mask=True the mask is binary and the strength is
            carried by md_init_scales() instead.
        md_channel_overlap: fraction of MD1 cells that also contact VIP, and of MD2 cells that
            also contact PV (Mukherjee 2021: 0.05-0.15). 0.0 = legacy disjoint channels.
        md_binary_mask: False = legacy fused mask (BUGGY, decays MD->E to zero; kept so old runs
            reproduce). True = binary mask, safe to re-apply every step.
        md_som_frac: fraction of MD cells contacting SOM. 0.0 = legacy (no MD->SOM at all).
        rng: torch.Generator for the overlap draw (None = global RNG, seed-dependent).

    Returns:
        M_md1: [n_total, n_md1], M_md2: [n_total, n_md2]

    Legacy connectivity (unchanged when md_binary_mask=False):
        MD1 -> PV 1.0, MD1 -> E 0.3, MD2 -> VIP 1.0, MD2 -> E 0.3, all else 0.
    """
    n_md1, n_md2 = len(md1_ids), len(md2_ids)
    M_md1 = torch.zeros(n_total, n_md1)
    M_md2 = torch.zeros(n_total, n_md2)

    PV, VIP, E, SOM = idx['PV'], idx['VIP'], idx['E'], idx['SOM']
    e_rel = 0.3 if md_e_rel is None else float(md_e_rel)

    # primary channels: Delevich 2015 MD->PV, Mukherjee 2021 MD-D2->VIP
    M_md1[PV[:, None], :] = 1.0
    M_md2[VIP[:, None], :] = 1.0

    # MD -> pyramidal: Collins 2018, the largest MD-evoked current
    M_md1[E[:, None], :] = 1.0 if md_binary_mask else e_rel
    M_md2[E[:, None], :] = 1.0 if md_binary_mask else e_rel

    if md_binary_mask:
        ov = float(md_channel_overlap)
        if ov > 0:
            k1 = int(round(ov * n_md1))
            k2 = int(round(ov * n_md2))
            if k1 > 0:
                M_md1[VIP[:, None], torch.randperm(n_md1, generator=rng)[:k1]] = 1.0
            if k2 > 0:
                M_md2[PV[:, None], torch.randperm(n_md2, generator=rng)[:k2]] = 1.0
            print("  [MD-OVERLAP] Mukherjee 2021 %.0f%%: %d MD1 cells also -> VIP, "
                  "%d MD2 cells also -> PV" % (ov * 100, k1, k2))

        sf = float(md_som_frac)
        if sf > 0:
            k1 = int(round(sf * n_md1))
            k2 = int(round(sf * n_md2))
            if k1 > 0:
                M_md1[SOM[:, None], torch.randperm(n_md1, generator=rng)[:k1]] = 1.0
            if k2 > 0:
                M_md2[SOM[:, None], torch.randperm(n_md2, generator=rng)[:k2]] = 1.0
            print("  [MD-SOM] %.0f%%: %d MD1, %d MD2 cells -> SOM" % (sf * 100, k1, k2))

    return M_md1, M_md2


def md_init_scales(n_total, idx, md_e_rel=0.68, md_pv_rel=1.0, md_vip_rel=1.0,
                   md_som_rel=0.30):
    """Per-postsynaptic-cell-type INIT strengths for the MD->PFC blocks.

    Applied ONCE at initialisation and never re-applied, so nothing decays. Returns a
    [n_total] vector of row-wise multipliers for the MD->PFC init weights.

    Defaults encode the measured anatomy, from a WITHIN-PAPER ratio.

    CORRECTED 2026-09-02b. The first version of this function defaulted to 2.80, taken as
    Collins et al. 2018 L2/3 pyramidal 467 +- 91 pA divided by Delevich et al. 2015 MD->PV
    167.2 pA. That is a CROSS-PAPER, cross-preparation ratio (CLAUDE.md rule 9 family crossing)
    and the within-paper number contradicts it:

        Delevich, Tucciarone, Huang & Li 2015 J Neurosci 35:5743, Fig 4F, dACC layer 3,
        SAME slices, SAME 9 paired recordings:
            MD -> PV interneuron   167.2 +- 30.0 pA   (n = 9 cells / 3 animals)
            MD -> pyramidal        113.7 +- 48.8 pA   (n = 9, paired)
            ratio 1.47, paired t(8) = 1.84, P = 0.10, NOT SIGNIFICANT.

    So in one preparation MD drives PV and pyramidal cells roughly EQUALLY, with PV marginally
    ahead and the difference not resolvable. 113.7/167.2 = 0.68 is the point estimate;
    md_e_rel = 1.0 is equally defensible given P = 0.10 and is the honest null.

        MD -> E   0.68  Delevich 2015 Fig 4F within-paper, P = 0.10 (i.e. ~equal to PV).
        MD -> PV  1.00  reference (Delevich 2015 Fig 4F).
        MD -> VIP 1.00  SEE THE WARNING BELOW. No amplitude difference exists to encode.
        MD -> SOM 0.30  only used when md_som_frac > 0; MD->SOM is measured to be ~ABSENT
                        (Delevich 2015: SOM spikes are driven by local polysynaptic
                        excitation, not direct MD input, and silencing SOM INCREASES
                        feedforward inhibition), so the default md_som_frac of 0.0 is correct
                        and this scale should normally never be used.

    WARNING ON md_vip_rel, and it is a mechanism error not a value error. Anastasiades,
    Collins & Carter 2021 Neuron 109:314 Fig 3A-C measure MD onto VIP+ at -41 +- 13 pA and
    onto VIP- at -57 +- 22 pA, P = 0.68: the AMPLITUDES ARE EQUAL. The VIP bias they report is
    an EXCITABILITY effect (MD-driven spike probability 0.81 +- 0.10 for VIP+ vs 0.33 +- 0.13
    for VIP-, P = 0.04), not a synaptic-weight effect. Encoding it as a weight, which is what
    this parameter does, encodes the wrong mechanism. Left at 1.0 for that reason.

    AND A SCOPE LIMIT ON ALL OF THE ABOVE: every number here is from dACC or L2/3 sensory
    cortex. Kamalova, Manoocheri, Liu & Carter 2024 J Neurosci is the only corpus paper
    measuring MD onto PV/SOM/VIP/CCK in PRELIMBIC layer 3, which is the region this model is
    nominally about, and it reports MD-evoked firing probability PV 0.46 +- 0.13 vs paired
    pyramidal 0.59 +- 0.14 (P = 0.43, n.s.), SOM 0.43 vs 0.83 (P = 0.02), VIP 0.12 +- 0.10 vs
    0.94 +- 0.06 (P = 0.008), and fast-spiking CCK 0.91 +- 0.07 vs 0.27 +- 0.12 (P = 0.03) --
    i.e. in PL the strongest MD-driven interneuron is CCK, which this model does not have, and
    PL L3 contains almost no PV at all (2.3 +- 0.5 cells/slice vs SOM 13.5, VIP 14.3).
    """
    v = torch.ones(n_total)
    v[idx['E']] = float(md_e_rel)
    v[idx['PV']] = float(md_pv_rel)
    v[idx['VIP']] = float(md_vip_rel)
    v[idx['SOM']] = float(md_som_rel)
    return v

def apply_dale(W, idx):
    """
    Enforce Dale's law: sign constraints on synaptic weights.

    Excitatory neurons (E) must have only positive outgoing weights.
    Inhibitory neurons (PV, SOM, VIP) must have only negative outgoing weights.

    Args:
        W: [n_post, n_pre] weight matrix
        idx: Dict of cell-type indices

    Returns:
        W: Weight matrix with Dale's law enforced

    Implementation:
        E columns: ReLU (keep only positive)
        I columns: -ReLU (keep only negative)

    Note:
        This is applied AFTER gradient updates during training.
        Projection-based approach (hard constraint).
        Alternative: Use separate E/I weight matrices (soft constraint).

    Reference:
        Dale's principle (1935) - neurons release same NT at all synapses
        Computational implementation: Song et al., Nat Neurosci 2016
    """
    E = idx['E']
    # Concatenate all inhibitory indices
    I = torch.cat([idx['PV'], idx['SOM'], idx['VIP']])

    # Excitatory outputs: must be ≥ 0
    W[:, E] = torch.relu(W[:, E])

    # Inhibitory outputs: must be ≤ 0
    W[:, I] = -torch.relu(-W[:, I])

    return W


# ============================================================================
# Synaptic time constant presets
# ============================================================================

def get_synaptic_taus(device='cpu'):
    """
    Cell-type-specific synaptic time constants.

    Returns:
        tau_syn: Dict with keys 'PV', 'SOM', 'VIP', 'E'
                 Values in seconds

    Time constants:
        PV: 5ms (fast GABA_A, perisomatic, enables gamma ~40-80Hz)
        SOM: 40ms (slow GABA_A + GABA_B-like, dendritic, enables beta ~13-30Hz)
        VIP: 10ms (intermediate GABA_A)
        E: 35ms (AMPA/NMDA blend, from existing optimal config)

    Rationale:
        Fast PV → rapid feedback inhibition → gamma oscillations
        Slow SOM → sustained dendritic inhibition → beta oscillations
        VIP intermediate → gates SOM on intermediate timescale

    Reference:
        Bartos et al., Nat Rev Neurosci 2007 - PV fast kinetics
        Murayama et al., Nat Neurosci 2009 - SOM dendritic kinetics
        Chen et al., Neuron 2017 - distinct PV/SOM oscillation roles
    """
    tau_syn = {
        'PV': torch.tensor(0.005, device=device),   # 5ms - fast
        'SOM': torch.tensor(0.040, device=device),  # 40ms - slow
        'VIP': torch.tensor(0.010, device=device),  # 10ms - intermediate
        'E': torch.tensor(0.035, device=device)     # 35ms - excitatory (existing optimal)
    }
    return tau_syn


# ============================================================================
# Validation utilities
# ============================================================================

def validate_mask(M, idx, verbose=True):
    """
    Validate connectivity mask structure.

    Args:
        M: [n_total, n_total] connectivity mask
        idx: Dict of cell-type indices
        verbose: Print validation report

    Returns:
        valid: True if all checks pass

    Checks:
        - E→all connections allowed
        - PV→E connections allowed
        - PV→PV connections allowed (self-regulation)
        - SOM→E connections allowed
        - SOM→PV connections allowed (cross-inhibitory stabilization)
        - SOM→VIP connections allowed (cross-inhibitory stabilization)
        - VIP→SOM connections allowed (disinhibition)
        - VIP→PV connections blocked
    """
    valid = True
    report = []

    E = idx['E']
    PV = idx['PV']
    SOM = idx['SOM']
    VIP = idx['VIP']

    # Check E → all
    if not torch.all(M[PV[:, None], E] == 1.0):
        valid = False
        report.append("❌ E → PV connections not all enabled")
    else:
        report.append("✅ E → PV connections enabled")

    if not torch.all(M[SOM[:, None], E] == 1.0):
        valid = False
        report.append("❌ E → SOM connections not all enabled")
    else:
        report.append("✅ E → SOM connections enabled")

    if not torch.all(M[VIP[:, None], E] == 1.0):
        valid = False
        report.append("❌ E → VIP connections not all enabled")
    else:
        report.append("✅ E → VIP connections enabled")

    # Check inhibitory → E
    if not torch.all(M[E[:, None], PV] == 1.0):
        valid = False
        report.append("❌ PV → E connections not all enabled")
    else:
        report.append("✅ PV → E connections enabled")

    if not torch.all(M[E[:, None], SOM] == 1.0):
        valid = False
        report.append("❌ SOM → E connections not all enabled")
    else:
        report.append("✅ SOM → E connections enabled")

    # Check I → I connections (NEW: stability circuits)
    if not torch.all(M[PV[:, None], PV] == 1.0):
        valid = False
        report.append("❌ PV → PV connections not all enabled")
    else:
        report.append("✅ PV → PV self-regulation enabled")

    if not torch.all(M[PV[:, None], SOM] == 1.0):
        valid = False
        report.append("❌ SOM → PV connections not all enabled")
    else:
        report.append("✅ SOM → PV cross-inhibition enabled")

    if not torch.all(M[VIP[:, None], SOM] == 1.0):
        valid = False
        report.append("❌ SOM → VIP connections not all enabled")
    else:
        report.append("✅ SOM → VIP cross-inhibition enabled")

    # Check VIP → SOM (disinhibition)
    if not torch.all(M[SOM[:, None], VIP] == 1.0):
        valid = False
        report.append("❌ VIP → SOM connections not all enabled")
    else:
        report.append("✅ VIP → SOM disinhibition enabled")

    # Check VIP → PV (should be blocked)
    if torch.any(M[PV[:, None], VIP] > 0):
        valid = False
        report.append("❌ VIP → PV connections not blocked")
    else:
        report.append("✅ VIP → PV connections blocked (correct)")

    if verbose:
        print("\n".join(report))
        print(f"\nOverall: {'✅ VALID' if valid else '❌ INVALID'}")

    return valid


def validate_dale(W, idx, tol=1e-6, verbose=True):
    """
    Validate Dale's law enforcement.

    Args:
        W: [n_post, n_pre] weight matrix
        idx: Dict of cell-type indices
        tol: Numerical tolerance for sign violations
        verbose: Print validation report

    Returns:
        valid: True if no sign violations

    Checks:
        - All E outputs ≥ 0 (within tolerance)
        - All I outputs ≤ 0 (within tolerance)
    """
    valid = True
    report = []

    E = idx['E']
    I = torch.cat([idx['PV'], idx['SOM'], idx['VIP']])

    # Check excitatory outputs
    e_violations = torch.sum(W[:, E] < -tol)
    if e_violations > 0:
        valid = False
        report.append(f"❌ E neurons: {e_violations} negative weight violations")
    else:
        report.append(f"✅ E neurons: all outputs positive (Dale's law)")

    # Check inhibitory outputs
    i_violations = torch.sum(W[:, I] > tol)
    if i_violations > 0:
        valid = False
        report.append(f"❌ I neurons: {i_violations} positive weight violations")
    else:
        report.append(f"✅ I neurons: all outputs negative (Dale's law)")

    if verbose:
        print("\n".join(report))
        print(f"\nDale's law: {'✅ ENFORCED' if valid else '❌ VIOLATED'}")

    return valid


# ============================================================================
# DIAGNOSTIC UTILITIES - Added for cell-type validation
# ============================================================================

def diagnose_connectivity(W, M, idx, verbose=True):
    """
    Comprehensive connectivity diagnostics.

    Args:
        W: [n_post, n_pre] weight matrix
        M: [n_post, n_pre] connectivity mask
        idx: Dict of cell-type indices
        verbose: Print diagnostic report

    Returns:
        diagnostics: Dict with connectivity statistics
    """
    E = idx['E']
    PV = idx['PV']
    SOM = idx['SOM']
    VIP = idx['VIP']

    diag = {}

    # Masked weights (actual active connections)
    W_active = W * M

    # Connection counts
    diag['E_to_E_count'] = torch.sum(M[E[:, None], E] > 0).item()
    diag['E_to_PV_count'] = torch.sum(M[PV[:, None], E] > 0).item()
    diag['E_to_SOM_count'] = torch.sum(M[SOM[:, None], E] > 0).item()
    diag['E_to_VIP_count'] = torch.sum(M[VIP[:, None], E] > 0).item()
    diag['PV_to_E_count'] = torch.sum(M[E[:, None], PV] > 0).item()
    diag['PV_to_PV_count'] = torch.sum(M[PV[:, None], PV] > 0).item()
    diag['SOM_to_E_count'] = torch.sum(M[E[:, None], SOM] > 0).item()
    diag['SOM_to_PV_count'] = torch.sum(M[PV[:, None], SOM] > 0).item()
    diag['SOM_to_SOM_count'] = torch.sum(M[SOM[:, None], SOM] > 0).item()  # NEW
    diag['SOM_to_VIP_count'] = torch.sum(M[VIP[:, None], SOM] > 0).item()
    diag['VIP_to_SOM_count'] = torch.sum(M[SOM[:, None], VIP] > 0).item()
    diag['VIP_to_PV_count'] = torch.sum(M[PV[:, None], VIP] > 0).item()

    # Weight statistics (active connections only)
    diag['E_to_E_mean'] = W_active[E[:, None], E][M[E[:, None], E] > 0].mean().item()
    diag['E_to_PV_mean'] = W_active[PV[:, None], E][M[PV[:, None], E] > 0].mean().item()
    diag['PV_to_E_mean'] = W_active[E[:, None], PV][M[E[:, None], PV] > 0].mean().item()
    diag['VIP_to_SOM_mean'] = W_active[SOM[:, None], VIP][M[SOM[:, None], VIP] > 0].mean().item()

    if verbose:
        print("\n" + "="*70)
        print("CONNECTIVITY DIAGNOSTICS")
        print("="*70)
        print(f"\nConnection Counts:")
        print(f"  E → E:     {diag['E_to_E_count']:6d} connections")
        print(f"  E → PV:    {diag['E_to_PV_count']:6d} connections")
        print(f"  E → SOM:   {diag['E_to_SOM_count']:6d} connections")
        print(f"  E → VIP:   {diag['E_to_VIP_count']:6d} connections")
        print(f"  PV → E:    {diag['PV_to_E_count']:6d} connections")
        print(f"  PV → PV:   {diag['PV_to_PV_count']:6d} connections (self-regulation)")
        print(f"  SOM → E:   {diag['SOM_to_E_count']:6d} connections")
        print(f"  SOM → PV:  {diag['SOM_to_PV_count']:6d} connections (cross-inhibition)")
        print(f"  SOM → SOM: {diag['SOM_to_SOM_count']:6d} connections (self-regulation)")
        print(f"  SOM → VIP: {diag['SOM_to_VIP_count']:6d} connections (cross-inhibition)")
        print(f"  VIP → SOM: {diag['VIP_to_SOM_count']:6d} connections (disinhibition)")
        print(f"  VIP → PV:  {diag['VIP_to_PV_count']:6d} connections (should be 0)")
        print(f"\nWeight Statistics (mean):")
        print(f"  E → E:     {diag['E_to_E_mean']:+.4f}")
        print(f"  E → PV:    {diag['E_to_PV_mean']:+.4f}")
        print(f"  PV → E:    {diag['PV_to_E_mean']:+.4f}")
        print(f"  VIP → SOM: {diag['VIP_to_SOM_mean']:+.4f}")
        print("="*70 + "\n")

    return diag


def diagnose_activity(z_pfc, idx, dt=0.002, verbose=True):
    """
    Diagnose cell-type-specific activity patterns.

    Args:
        z_pfc: [T, B, n_pfc] spike trains (binary) - ONLY PFC neurons
        idx: Dict of cell-type indices (within PFC only, not including MD)
        dt: Time step in seconds
        verbose: Print diagnostic report

    Returns:
        diagnostics: Dict with firing rate statistics per cell type
    """
    E = idx['E']
    PV = idx['PV']
    SOM = idx['SOM']
    VIP = idx['VIP']

    diag = {}

    # Ensure indices are within bounds of z_pfc (in case MD is included)
    n_pfc = z_pfc.shape[2]
    E_safe = E[E < n_pfc]
    PV_safe = PV[PV < n_pfc]
    SOM_safe = SOM[SOM < n_pfc]
    VIP_safe = VIP[VIP < n_pfc]

    # Firing rates (Hz)
    if len(E_safe) > 0:
        diag['E_fr_mean'] = z_pfc[:, :, E_safe].float().mean().item() / dt
    else:
        diag['E_fr_mean'] = 0.0

    if len(PV_safe) > 0:
        diag['PV_fr_mean'] = z_pfc[:, :, PV_safe].float().mean().item() / dt
    else:
        diag['PV_fr_mean'] = 0.0

    if len(SOM_safe) > 0:
        diag['SOM_fr_mean'] = z_pfc[:, :, SOM_safe].float().mean().item() / dt
    else:
        diag['SOM_fr_mean'] = 0.0

    if len(VIP_safe) > 0:
        diag['VIP_fr_mean'] = z_pfc[:, :, VIP_safe].float().mean().item() / dt
    else:
        diag['VIP_fr_mean'] = 0.0

    # Active neuron fraction
    if len(E_safe) > 0:
        diag['E_active_frac'] = (z_pfc[:, :, E_safe].sum(dim=(0,1)) > 0).float().mean().item()
    else:
        diag['E_active_frac'] = 0.0

    if len(PV_safe) > 0:
        diag['PV_active_frac'] = (z_pfc[:, :, PV_safe].sum(dim=(0,1)) > 0).float().mean().item()
    else:
        diag['PV_active_frac'] = 0.0

    if len(SOM_safe) > 0:
        diag['SOM_active_frac'] = (z_pfc[:, :, SOM_safe].sum(dim=(0,1)) > 0).float().mean().item()
    else:
        diag['SOM_active_frac'] = 0.0

    if len(VIP_safe) > 0:
        diag['VIP_active_frac'] = (z_pfc[:, :, VIP_safe].sum(dim=(0,1)) > 0).float().mean().item()
    else:
        diag['VIP_active_frac'] = 0.0

    if verbose:
        print("\n" + "="*70)
        print("ACTIVITY DIAGNOSTICS")
        print("="*70)
        print(f"\nFiring Rates (Hz):")
        print(f"  E:   {diag['E_fr_mean']:6.2f} Hz (n={len(E_safe)})")
        print(f"  PV:  {diag['PV_fr_mean']:6.2f} Hz (n={len(PV_safe)})")
        print(f"  SOM: {diag['SOM_fr_mean']:6.2f} Hz (n={len(SOM_safe)})")
        print(f"  VIP: {diag['VIP_fr_mean']:6.2f} Hz (n={len(VIP_safe)})")
        print(f"\nActive Neuron Fraction:")
        print(f"  E:   {diag['E_active_frac']*100:6.1f}%")
        print(f"  PV:  {diag['PV_active_frac']*100:6.1f}%")
        print(f"  SOM: {diag['SOM_active_frac']*100:6.1f}%")
        print(f"  VIP: {diag['VIP_active_frac']*100:6.1f}%")
        print("="*70 + "\n")

    return diag


def diagnose_information_flow(x_in, h_pfc, y_out, idx, verbose=True):
    """
    Diagnose information flow through the network.

    Args:
        x_in: [T, B, n_input] input signal
        h_pfc: [T, B, n_pfc] PFC hidden states (currents or PSPs) - ONLY PFC
        y_out: [T, B, n_output] output predictions
        idx: Dict of cell-type indices (within PFC only)
        verbose: Print diagnostic report

    Returns:
        diagnostics: Dict with information flow statistics
    """
    E = idx['E']
    PV = idx['PV']
    SOM = idx['SOM']
    VIP = idx['VIP']

    # Ensure indices within bounds
    n_pfc = h_pfc.shape[2]
    E_safe = E[E < n_pfc]
    PV_safe = PV[PV < n_pfc]
    SOM_safe = SOM[SOM < n_pfc]
    VIP_safe = VIP[VIP < n_pfc]

    diag = {}

    # Signal-to-noise ratio (variance / mean abs)
    diag['input_snr'] = x_in.var().item() / (x_in.abs().mean().item() + 1e-8)

    if len(E_safe) > 0:
        diag['E_snr'] = h_pfc[:, :, E_safe].var().item() / (h_pfc[:, :, E_safe].abs().mean().item() + 1e-8)
        diag['E_range'] = (h_pfc[:, :, E_safe].max() - h_pfc[:, :, E_safe].min()).item()
    else:
        diag['E_snr'] = 0.0
        diag['E_range'] = 0.0

    if len(PV_safe) > 0:
        diag['PV_snr'] = h_pfc[:, :, PV_safe].var().item() / (h_pfc[:, :, PV_safe].abs().mean().item() + 1e-8)
        diag['PV_range'] = (h_pfc[:, :, PV_safe].max() - h_pfc[:, :, PV_safe].min()).item()
    else:
        diag['PV_snr'] = 0.0
        diag['PV_range'] = 0.0

    if len(SOM_safe) > 0:
        diag['SOM_snr'] = h_pfc[:, :, SOM_safe].var().item() / (h_pfc[:, :, SOM_safe].abs().mean().item() + 1e-8)
        diag['SOM_range'] = (h_pfc[:, :, SOM_safe].max() - h_pfc[:, :, SOM_safe].min()).item()
    else:
        diag['SOM_snr'] = 0.0
        diag['SOM_range'] = 0.0

    if len(VIP_safe) > 0:
        diag['VIP_snr'] = h_pfc[:, :, VIP_safe].var().item() / (h_pfc[:, :, VIP_safe].abs().mean().item() + 1e-8)
        diag['VIP_range'] = (h_pfc[:, :, VIP_safe].max() - h_pfc[:, :, VIP_safe].min()).item()
    else:
        diag['VIP_snr'] = 0.0
        diag['VIP_range'] = 0.0

    diag['output_snr'] = y_out.var().item() / (y_out.abs().mean().item() + 1e-8)

    if verbose:
        print("\n" + "="*70)
        print("INFORMATION FLOW DIAGNOSTICS")
        print("="*70)
        print(f"\nSignal-to-Noise Ratio:")
        print(f"  Input:  {diag['input_snr']:.4f}")
        print(f"  E:      {diag['E_snr']:.4f}")
        print(f"  PV:     {diag['PV_snr']:.4f}")
        print(f"  SOM:    {diag['SOM_snr']:.4f}")
        print(f"  VIP:    {diag['VIP_snr']:.4f}")
        print(f"  Output: {diag['output_snr']:.4f}")
        print(f"\nDynamic Range:")
        print(f"  E:   {diag['E_range']:.4f}")
        print(f"  PV:  {diag['PV_range']:.4f}")
        print(f"  SOM: {diag['SOM_range']:.4f}")
        print(f"  VIP: {diag['VIP_range']:.4f}")
        print("="*70 + "\n")

    return diag


def diagnose_gradients(model, verbose=True):
    """
    Diagnose gradient flow through cell-type connections.

    Args:
        model: NorseLIF_RNN instance with use_cell_types=True
        verbose: Print diagnostic report

    Returns:
        diagnostics: Dict with gradient statistics
    """
    if not hasattr(model, 'use_cell_types') or not model.use_cell_types:
        if verbose:
            print("⚠️  Model does not have cell types enabled")
        return {}

    diag = {}

    # Weight gradients
    if model.weight_hh.grad is not None:
        W_grad = model.weight_hh.grad
        M = model.pfc_mask
        idx = model.idx

        E = idx['E']
        PV = idx['PV']
        SOM = idx['SOM']
        VIP = idx['VIP']

        # Gradient norms for each connection type
        diag['E_to_E_grad_norm'] = W_grad[E[:, None], E][M[E[:, None], E] > 0].norm().item()
        diag['E_to_PV_grad_norm'] = W_grad[PV[:, None], E][M[PV[:, None], E] > 0].norm().item()
        diag['PV_to_E_grad_norm'] = W_grad[E[:, None], PV][M[E[:, None], PV] > 0].norm().item()
        diag['VIP_to_SOM_grad_norm'] = W_grad[SOM[:, None], VIP][M[SOM[:, None], VIP] > 0].norm().item()

        # Overall gradient health
        diag['total_grad_norm'] = W_grad.norm().item()
        diag['grad_max'] = W_grad.abs().max().item()
        diag['grad_mean'] = W_grad.abs().mean().item()

        if verbose:
            print("\n" + "="*70)
            print("GRADIENT FLOW DIAGNOSTICS")
            print("="*70)
            print(f"\nGradient Norms by Connection:")
            print(f"  E → E:     {diag['E_to_E_grad_norm']:.6f}")
            print(f"  E → PV:    {diag['E_to_PV_grad_norm']:.6f}")
            print(f"  PV → E:    {diag['PV_to_E_grad_norm']:.6f}")
            print(f"  VIP → SOM: {diag['VIP_to_SOM_grad_norm']:.6f}")
            print(f"\nOverall Gradient Health:")
            print(f"  Total norm: {diag['total_grad_norm']:.6f}")
            print(f"  Max:        {diag['grad_max']:.6f}")
            print(f"  Mean:       {diag['grad_mean']:.6f}")

            # Check for vanishing/exploding gradients
            if diag['total_grad_norm'] < 1e-8:
                print(f"  ⚠️  WARNING: Vanishing gradients detected!")
            elif diag['total_grad_norm'] > 100:
                print(f"  ⚠️  WARNING: Exploding gradients detected!")
            else:
                print(f"  ✅ Gradient flow healthy")
            print("="*70 + "\n")
    else:
        if verbose:
            print("⚠️  No gradients available (run backward pass first)")

    return diag
