"""Canonical profile: the best-known model configuration as train.py's DEFAULTS, and exact config inheritance on --resume.

WHY (user, 2026-09-11): "make all best switches on or off by default so no one has to switch anything on or off; the
models run the best canonical version automatically, without explicit description of anything."

Two rules, applied by train.py immediately before parse_args() (hook: `canonical_profile.apply(parser)`):
  1. FRESH RUN (no --resume): every key in CANONICAL becomes the argparse default. `python train.py --seed S
     --run_name X` trains the canonical model; no flag strings needed.
  2. --resume <ckpt>: the checkpoint's OWN launch args (<ckpt dir>/hp.json["args"], the only reliable record; the
     checkpoint's hp["seed"] is stale, matrix 33.188) become the defaults, except the experiment / IO / schedule keys
     below. A flag the checkpoint predates keeps its ORIGINAL argparse default: by the repo's convention every new flag
     defaults to the byte-identical legacy behaviour, which is how that checkpoint was trained. The canonical profile
     is NOT applied on resume, so an old checkpoint is never silently given a newer mechanism. This retires the
     documented bug class "--resume restores weights only; every forgotten flag reverts to an argparse default"
     (train.py [GUARD 2026-07-16], landed at least 3 times).
Explicit command-line flags always win. Every canonical boolean has a --no-<flag> off switch.

To change the canonical model, edit CANONICAL here and nowhere else, citing the matrix entry that justifies the change.
Set CANON_PROFILE_DRYRUN=1 to print the effective configuration and exit before any model is built.
"""
import argparse
import json
import os
import sys

PROFILE = "CANON4 2026-09-15"   # CANON3 mechanisms + two-context task + band recipe = RT3 (user ruling 2026-09-15, matrix 33.109)

CANONICAL = {
    # ---- CANON2 N28 architecture + training (launcher /home/alexdoran/gpufill_20260909.sh; matrix 33.342f) ----
    # [CANON4 2026-09-15, USER: "default should be the required setup so no one can forget to set something"]
    # The canonical training run is the two-context (volatile) task on the band recipe, exactly what
    # RT3_canon3_band_n1024_s{456,21,404} trained (launched 12:20). Retire this line only by editing it here.
    "mode": "volatile_4afc", "l_zhang": True, "l_hybrid": True, "shared_readout": True,
    # [COUPLING FORM 2026-09-17] Both published hybrid MD->PFC models tie the two arms to ONE
    # projection (Zhang Eq S15 p.66; Hummos 2022 p.18 verbatim). Ours was the only two-matrix
    # version, and the untied arm is what training grew into a thalamic driver. KEEPS BOTH ARMS.
    "l_zhang_faithful": True,
    # Soft bound instead of a hard ceiling: bounded (rates cannot run away) but never saturating,
    # so interneuron gain carries gradient. Hard clamp pinned PV/SOM/VIP 69-74% of substeps at 5.0.
    "zhang_sigmoid_gate": True,
    # [ADD-FORM SWITCH 2026-09-17] Pinned so the canonical additive current cannot drift.
    # Still 'rawh' = prior behaviour; flips to the smoke-test/audit winner as a separate change.
    "faithful_add_form": "rawh",
    # [CANONICAL DEFAULT 2026-09-18] Was 1.0, which with form 'rawh' is the MEASURED DEAD pair:
    # E 0.3 Hz, accuracy pinned at chance, P0 0.04. A fresh launch trained the broken model.
    # 8.3e-5 is the leading configuration: RAWH_p0match, 93.2% at epoch 11/25, P0 34.35 over
    # 471,500 substeps (the only P0 measured after the single-substep sampling bug was fixed).
    # The FORM stays 'rawh' = Eq (S15) taken literally ("+ h"), so canonical takes no position
    # on the convention p.66 leaves ambiguous; only the SCALE changes, and it is a unit
    # conversion the paper never needed: our h comes from W_MD_to_pfc, a gain PRE-ACTIVATION
    # matrix (74.66% negative, PFC column sums ~ -23), not from an excitatory FNN.
    # PROVISIONAL: revise if RAWH_p0match fails to hold >=95%, or if a CANON_* run beats it.
    "faithful_add_scale": 0.000083,
    "l_gain_max": 1.0, "l_gain_min": 0.0,  # [ZHANG REST 2026-09-17] with g(0)=0.5 these bounds make g = sigmoid(h_fb) exactly, so L = g g^T in (0,1) resting at 0.25. Was max 5.0, where 69-74% of PV/SOM/VIP substeps sat pinned on the ceiling carrying zero gradient.
    "l_gain_bias": 0.541,  # [RESTORED 2026-09-17] was swallowed by the comment above; unused on the sigmoid path but still the softplus fallback.
    "fr_target_gate_aligned": True, "dale_md_add": True, "dale_full": True,
    "n_rnn": 1024, "n_md": 256,
    "ou_boost_E": 0.2, "ou_boost_PV": 0.1, "ou_boost_SOM": 0.1, "ou_boost_VIP": 0.5,
    "md_input_gain": 5.0, "md_ou_boost": 1.0, "pv_tau_mem": 6.0, "tbptt_window": 0,
    # band recipe (ruling 4, 2026-09-15; matrix 33.430 / 33.440): short loop + fast E synapse. 165/9 = 18.3 Hz.
    "md_loop_delay": 9, "ex_tau_scale": 0.30,
    # volatile two-context task parameters, pinned so an argparse edit cannot move the canonical task
    "volatile_hazard_rate": 0.1, "volatile_cue_noise": 0.3, "volatile_stable_epochs": 10,
    "volatile_train_block_min": 20, "volatile_train_block_max": 40,
    # training schedule the canonical runs actually used (RT3 hp.json args), pinned against default drift
    "lr": 0.002,  # [FIX S2b 2026-09-17] the SWEPT value (CODE_CHANGES_LOG:5678; 8-point sweep :4330). The profile previously STATED 3e-4 while 2e-3 actually ran.
    "batches_per_epoch": 50, "grad_clip": 1.5,  # [RESTORED 2026-09-17] swallowed by the comment above.
    "fr_target_weight": 0.002, "fr_ceil_weight": 0.001, "pfc_e_fr_floor": 4.0, "md_fr_floor": 5.0,
    "md_fr_weight": 0.001, "pv_gaba_tau": 0.02, "e_to_pv_scale": 1.0, "g_ii_scale": 1.0, "md_drive_norm": 0.0,
    "md_pv_gain": 1.0, "cue_timing": "early", "cue_uncertainty": 0.5, "rho_max": 2.0, "rho_penalty_weight": 0.1,
    "no_i_to_md": False, "mask_md_arms": False, "md_binary_mask": False, "functional_hh_mask": False,
    "no_autapse": False,
    "pfc_private_noise": 0.012, "md_refrac_substeps": 3.0, "add_arm_scale": 1.0,
    "epochs": 50, "batch_size": 128, "val_every": 5, "save_every": 5,
    # ---- Checklist Section M: mechanisms that must be on (_CANONICAL_REQUIREMENTS_CHECKLIST.md, 2026-09-11) ----
    # M1: MD1->PV depressing (U 0.5, tau 100 ms; Lee 2020) and MD2->VIP facilitating (U 0.15, tau_f 200 ms;
    #     Anastasiades 2021). Switching it on changes the trained s456 (healthy acc 0.780 -> 0.818, p 0.0007; 33.342d).
    "use_md_stp": True,
    # M2: E->E short-term depression (tau_rec 50 ms, U 0.3) is built in and already on; no flag.
    # M3: spike-frequency adaptation matched per cell type to mouse slice data (paper_workspace/_SFA_REALISTIC_TARGETS_20260911.md)
    #     through the model's own single-cell equations (tmp/tcs_lag_20260908/sfa_single_cell_calibration.csv: deterministic
    #     1 s current step = the slice protocol; slow adaptation tau 500 ms, the measured slow component). Matrix 33.346.
    #       PFC-E  ~100% adapt, steady/initial rate 0.45 at 15 Hz -> beta x 8.3  (L2/3 IT 0.4, S1; L5 IT late 0.72)
    #       SOM    ~100% adapt, steady/initial 0.50 at 15 Hz      -> beta x 5.9  (mouse IL L2 first/last ISI 0.55; S1 0.5)
    #       VIP    90-95% adapt, steady/initial 0.60 at 15 Hz     -> beta x 3.9  (irregular-spiking cells lose ~40%)
    #       MD     typical relay cell adapts weakly, Allen AI 0.03 at 22.7 Hz -> beta x 6.5
    #       PV     non-adapting (last/first ISI ~1.0)             -> none
    #     beta_sfa carries the E strength; the other populations are gains relative to it.
    "sfa_tau_ms": 500.0,
    "sfa_ratio": 1.0, "beta_sfa": 0.2075,
    "md_sfa_ratio": 1.0, "md_sfa_gain": 0.783,
    "som_sfa_ratio": 1.0, "som_sfa_gain": 0.711,
    "vip_sfa_ratio": 0.9, "vip_sfa_gain": 0.470,
    "pv_sfa_ratio": 0.0,
}

# The keys every launch prints (fresh and resume): the task, the band recipe, the seed, and the M1/M3 mechanism set.
REQUIRED_PRINT = ("mode", "seed", "n_rnn", "n_md", "md_loop_delay", "ex_tau_scale", "cue_uncertainty", "use_md_stp",
                  "sfa_ratio", "beta_sfa", "md_sfa_ratio", "md_sfa_gain", "som_sfa_ratio", "som_sfa_gain",
                  "vip_sfa_ratio", "vip_sfa_gain", "pv_sfa_ratio", "md_refrac_substeps", "no_i_to_md", "dale_full",
                  "pfc_private_noise", "epochs", "batch_size", "lr")

# Never inherited from a checkpoint on --resume: they describe the experiment being run now, where output goes, or the
# training schedule (continuing a run must restate it). Same spirit as train.py's drift-check _IGNORE_KEYS.
_NOT_INHERITED = {"resume", "run_name", "eval_only", "output_dir", "device", "epochs", "batch_size", "lr",
                  "val_every", "save_every", "freeze_base",
                  "warm_start"}  # [V2 2026-10-01] a warm-started run is evaluated by --resume, never re-warm-started
_NOT_INHERITED_PREFIX = ("audit_", "dbs_", "disease_perturbation", "perturbation_strength", "store_", "save_",
                         "plot", "log_", "eval_",
                         # [2026-09-11 fault audit C4] eval-only lesion/perturbation keys: a checkpoint must never
                         # hand its evaluation perturbation to the next run (train.py:521-531, 728).
                         "perturb_", "spike_lesion", "celltype_ablation", "ablate_", "transient_ablation", "tvf_",
                         "m_phase_scramble", "hybrid_add_off", "hybrid_mult_off", "hybrid_both_off", "rescue_", "delta_fault")

_STATE = {"mode": None, "source": None, "inherited": {}, "argv": []}


def _actions(parser):
    return {a.dest: a for a in parser._actions if a.dest not in ("help",)}


def _coerce(action, value):
    t = getattr(action, "type", None)
    if value is not None and t in (int, float) and isinstance(value, (int, float)) and not isinstance(value, bool):
        return t(value)
    return value


def _ensure_off_switch(parser, action):
    """store_true flags defaulted to True need a way back off: add --no-<dest> when the parser has none."""
    if isinstance(action, argparse._StoreTrueAction):
        off = "--no-" + action.dest
        if off not in parser._option_string_actions:
            parser.add_argument(off, dest=action.dest, action="store_false",
                                help="[canonical_profile] turn off --%s (canonical default: on)" % action.dest)


def _checkpoint_args(path):
    """Launch args AND the resolved hp of the run that produced this checkpoint: <ckpt dir>/hp.json.

    Both are needed. `args` is the launch command, but a MODE FUNCTION can set a flag the command line never
    carried (write_provenance says so: args "does NOT capture the mode-function overrides"), and those keys sit
    at None in args while being True in hp. Measured 2026-09-15: 9 local runs have the five Zhang wiring flags
    (no_i_to_md, mask_md_arms, md_binary_mask, functional_hh_mask, no_autapse) None-in-args / True-in-hp, so an
    args-only inheritance silently rebuilds them with LEGACY wiring on --resume.
    """
    if not path:
        return None, None, None
    d = path if os.path.isdir(path) else os.path.dirname(os.path.abspath(path))
    hp_path = os.path.join(d, "hp.json")
    if not os.path.exists(hp_path):
        return None, None, hp_path
    try:
        h = json.load(open(hp_path, encoding="utf-8"))
    except Exception:
        return None, None, hp_path
    a = h.get("args") if isinstance(h, dict) else None
    hp = h.get("hp") if isinstance(h, dict) else None
    return (a if isinstance(a, dict) else None), (hp if isinstance(hp, dict) else None), hp_path


def apply(parser, argv=None):
    """Install canonical defaults (fresh run) or the checkpoint's own launch args (--resume) as argparse defaults."""
    argv = list(sys.argv[1:] if argv is None else argv)
    acts = _actions(parser)
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--resume", default=None)
    known, _ = pre.parse_known_args(argv)
    _STATE["argv"] = argv
    if known.resume:
        ck_args, ck_hp, hp_path = _checkpoint_args(known.resume)
        _STATE["mode"], _STATE["source"] = "resume", hp_path
        if ck_args is None:
            print("[PROFILE] WARNING: --resume given but no readable hp.json['args'] at %s; nothing inherited. "
                  "Model flags now fall back to argparse defaults -- the drift check below will list them." % hp_path)
            return
        inherit, from_hp = {}, []
        for k, v in ck_args.items():
            if k not in acts or k in _NOT_INHERITED or k.startswith(_NOT_INHERITED_PREFIX):
                continue
            inherit[k] = _coerce(acts[k], v)
            # MODE-SUPPLIED KEYS: args says None, the resolved hp says what the model was actually built with.
            if inherit[k] is None and ck_hp is not None and ck_hp.get(k) is not None:
                inherit[k] = _coerce(acts[k], ck_hp[k])
                from_hp.append("%s=%r" % (k, inherit[k]))
            # A store_true flag inherited as True needs its --no-<flag> switch, exactly as on a fresh run.
            if inherit[k] is True:
                _ensure_off_switch(parser, acts[k])
        if from_hp:
            print("[PROFILE] resume: %d key(s) taken from hp.json['hp'] because the launch args left them unset "
                  "(mode-supplied): %s" % (len(from_hp), ", ".join(sorted(from_hp))))
        parser.set_defaults(**inherit)
        _STATE["inherited"] = inherit
    else:
        unknown = [k for k in CANONICAL if k not in acts]
        if unknown:
            raise SystemExit("[PROFILE] canonical_profile.CANONICAL names flags train.py does not define: %s" % unknown)
        for k in CANONICAL:
            if CANONICAL[k] is True:
                _ensure_off_switch(parser, acts[k])
        parser.set_defaults(**{k: _coerce(acts[k], v) for k, v in CANONICAL.items()})
        _STATE["mode"], _STATE["source"] = "fresh", PROFILE


def report(args):
    """One-line provenance after parse_args (+ explicit overrides); exits here when CANON_PROFILE_DRYRUN=1."""
    a = vars(args)
    if _STATE["mode"] == "resume":
        over = {k: (v, a.get(k)) for k, v in _STATE["inherited"].items() if a.get(k) != v}
        print("[PROFILE] resume: %d model/config args inherited from %s; explicit overrides: %s" % (
            len(_STATE["inherited"]), _STATE["source"],
            ", ".join("%s %r->%r" % (k, o, n) for k, (o, n) in sorted(over.items())) or "none"))
    elif _STATE["mode"] == "fresh":
        # [CANON4 2026-09-15] the two things a launcher CAN forget, and did (matrix 33.443: three seeds with one seed is
        # indistinguishable from three seeds by directory name). A fresh training run must name both explicitly.
        # Scope (review 2026-09-15): only a run that will TRAIN and write a checkpoint must identify itself. A
        # preflight, a dry-run and a 2-epoch smoke build nothing worth naming, and refusing them also suppressed
        # the resolved-config print they exist to produce. A caller-supplied --save_dir names the run as well as
        # --run_name does (train.py uses --run_name only as a directory override).
        _exempt = (a.get("eval_only") or a.get("preflight") or a.get("mode") == "smoke"
                   or os.environ.get("CANON_PROFILE_DRYRUN"))
        if not _exempt:
            _given = set(t for t in _STATE["argv"] if t.startswith("--"))
            _missing = [f for f in ("--seed", "--run_name") if f not in _given and not any(t.startswith(f + "=") for t in _given)]
            if "--run_name" in _missing and a.get("save_dir"):
                _missing.remove("--run_name")
            if _missing:
                raise SystemExit("[PROFILE] REFUSING a fresh training run without explicit %s. The canonical profile supplies every"
                                 " model setting; the seed and the run name are the only things that identify THIS run."
                                 " Example: python scripts/CODE/train.py --seed 456 --run_name RT3_canon3_band_n1024_s456" % _missing)
        over = {k: (v, a.get(k)) for k, v in CANONICAL.items() if a.get(k) != v}
        print("[PROFILE] fresh run: canonical defaults %s (%d keys); explicit overrides: %s" % (
            PROFILE, len(CANONICAL),
            ", ".join("%s %r->%r" % (k, o, n) for k, (o, n) in sorted(over.items())) or "none"))
    # Always print the resolved REQUIRED block, fresh or resume, so the log alone says which model trained (33.107 was
    # invisible without reading hp.json). Same keys the E25 preflight prints.
    print("[PROFILE] resolved: " + ", ".join("%s=%r" % (k, a.get(k)) for k in REQUIRED_PRINT))
    if os.environ.get("CANON_PROFILE_DRYRUN"):
        print(json.dumps({k: a[k] for k in sorted(a)}, default=str))
        raise SystemExit(0)
