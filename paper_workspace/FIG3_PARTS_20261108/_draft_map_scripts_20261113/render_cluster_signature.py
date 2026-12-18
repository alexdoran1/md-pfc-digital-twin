# Paper 1 recording-signature figure, extracted from the registered mode.
import json
import os
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PARTS = os.path.join(HERE, "..")

if len(sys.argv) > 1 and sys.argv[1] == "paper_signatures":
    import csv, hashlib
    from pathlib import Path as _P
    from matplotlib import font_manager as _fm
    from matplotlib.lines import Line2D as _L2
    REPO_ = _P(HERE).resolve().parents[2]
    out = REPO_ / "paper_workspace/KEY_FIGURES_20261116/CURRENT/62_FIG_recording_signatures_v02"
    if any(out.with_suffix(e).exists() for e in (".png", ".pdf", ".json")): raise SystemExit("exists, will not overwrite: %s" % out)
    fdir = _P(os.environ.get("PAPER1_FONT_DIR", "C:/Windows/Fonts"))
    for nm in ("arial.ttf", "arialbd.ttf"): _fm.fontManager.addfont(str(fdir / nm))
    _fm.findfont("Arial", fallback_to_default=False)
    plt.rcParams.update({"font.family": ["Arial", "DejaVu Sans"], "font.size": 7, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
                         "legend.fontsize": 7, "axes.linewidth": .7, "xtick.major.width": .7, "ytick.major.width": .7, "pdf.fonttype": 42,
                         "axes.spines.top": False, "axes.spines.right": False})
    INK, G5, P5, R5 = "#111111", "#2e7d32", "#1f5aa6", "#c99700"
    src = {n: os.path.join(PARTS, n) for n in ("EXPORT_READ_PANELD_MEASURE_VALUES_20261118.csv", "EXPORT_HEALTHY_SIGNATURE_PER_NETWORK_20261118.npz",
           "EXPORT_READ_NOKURT_COHONLY_20261117.csv", "EXPORT_READ_EMBEDDED_20261118.csv", "EXPORT_READ_TIMECOURSE_TOP5_20261118.csv",
           "EXPORT_READ_EMBEDDED_TOP_20261118.csv", "EXPORT_DEFICIT_SPECTRA_DELAY_20261118.csv")}
    W, H = 7.4, 5.3
    fig = plt.figure(figsize=(W, H))
    at = lambda l, b, w, h: fig.add_axes([l / W, b / H, w / W, h / H])
    def letter(x, y, s, title=None):
        fig.text(x / W, y / H, s, fontsize=10, fontweight="bold", va="top")
        if title: fig.text((x + .17) / W, y / H, title, fontsize=9, fontweight="bold", va="top")
    # A: the four measures per circuit-state type (slide 31 a), change from the same network's healthy value in healthy network-to-network SDs
    VD = list(csv.DictReader(open(src["EXPORT_READ_PANELD_MEASURE_VALUES_20261118.csv"], encoding="utf-8")))
    M4 = [("P_lr_alpha/theta", "log P$_{8–13}$ / P$_{4–8}$", "#c2185b"), ("P_lr_slow/hgamma", "log P$_{<8}$ / P$_{60–100}$", "#1976d2"),
          ("P_lr_gamma/alpha", "log P$_{30–60}$ / P$_{8–13}$", "#f57c00"), ("P_share_theta", "P$_{4–8}$ / total", "#388e3c")]
    TYPES = ["PV-loss-like", "gain-loss-like", "recurrent-loss-like"]
    ax = at(.62, 3.4, 1.6, 1.45); GX_ = np.arange(3) * 1.6; bw_ = .2; values_a = {}
    for c in range(3): ax.axvspan(GX_[c] - .55, GX_[c] + .55, color="#ececec", lw=0, zorder=0)
    for mi, (mk, ml, mc) in enumerate(M4):
        hv = np.array([float(v["value"]) for v in VD if v["fault"] == "healthy" and v["measure"] == mk]); sd_ = hv.std(ddof=1); mu_, se_ = [], []
        for c in range(3):
            z = np.array([(float(v["value"]) - float(v["healthy_value_same_network"])) / sd_ for v in VD if v["type_cluster"] == str(c) and v["measure"] == mk])
            mu_.append(z.mean()); se_.append(z.std(ddof=1)); values_a["%s|%s" % (mk, TYPES[c])] = [round(z.mean(), 3), round(z.std(ddof=1), 3), len(z)]
        ax.bar(GX_ + (mi - 1.5) * bw_ * 1.1, mu_, bw_ * .9, yerr=se_, color=mc, error_kw=dict(ecolor=INK, lw=.7, capsize=1.5), label=ml)
    n_states = len({v["state"] for v in VD if v["fault"] != "healthy"})
    ax.axhline(0, color=INK, lw=.7); ax.set_xticks(GX_); ax.set_xticklabels(["PV-loss-\nlike", "gain-loss-\nlike", "recurrent-\nloss-like"])
    ax.set_xlim(GX_[0] - .75, GX_[-1] + .75); ax.set_ylabel("change from own healthy\n(healthy SDs)")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(.45, -.3), ncol=2, handlelength=1, columnspacing=.8, handletextpad=.3, borderaxespad=0)
    letter(.02, 5.27, "A", "Four PFC measures")
    # B: device read with 200 ms windows, no task timing, circuit-state type plus healthy (slide 31 c), and how often each measure is chosen
    RD = list(csv.DictReader(open(src["EXPORT_READ_NOKURT_COHONLY_20261117.csv"], encoding="utf-8"))) + list(csv.DictReader(open(src["EXPORT_READ_EMBEDDED_20261118.csv"], encoding="utf-8")))
    ax = at(2.92, 3.4, 1.4, 1.45); values_b = {}
    for pool, lab, col, lw in (("full_pool_89", "all measures", "#9a9a9a", 1.0), ("embedded_40", "band power", INK, 1.5), ("coherence_only_13", "MD–PFC coupling", "#7b1fa2", 1.1)):
        rr = sorted([r for r in RD if r["pool"] == pool and r["noise"] == "clean"], key=lambda r: float(r["recording_s"]))
        t = np.array([float(r["recording_s"]) for r in rr]); y = np.array([float(r["balanced_median"]) for r in rr])
        if pool == "embedded_40": ax.fill_between(t, [float(r["p05"]) for r in rr], [float(r["p95"]) for r in rr], color=INK, alpha=.12, lw=0)
        ax.plot(t, y, color=col, lw=lw, marker="o", ms=1.6, ls="--" if pool == "full_pool_89" else "-", label="%s %d%%" % (lab, round(100 * y[-1])))
        values_b[pool] = [round(float(t[-1]), 2), round(float(y[-1]), 4)]
    TC = list(csv.DictReader(open(src["EXPORT_READ_TIMECOURSE_TOP5_20261118.csv"], encoding="utf-8")))
    for ln, col in (("top1 alone: P_lr_alpha/theta", "#c2185b"), ("top2 alone: P_lr_slow/hgamma", "#1976d2"), ("top3 alone: P_lr_gamma/alpha", "#f57c00"), ("top4 alone: P_share_theta", "#388e3c")):
        rr = sorted([r for r in TC if r["line"] == ln], key=lambda r: float(r["recording_s"]))
        ax.plot([float(r["recording_s"]) for r in rr], [float(r["balanced_acc_mean"]) for r in rr], color=col, lw=.9, ls=(0, (3, 1.5)))
    ax.axhline(.25, color=INK, ls=":", lw=.7); ax.set_xscale("log"); ax.set_xlim(.45, t[-1] * 1.3); ax.set_ylim(.2, 1.17)   # headroom above 100% holds the key
    ax.set_yticks([.2, .4, .6, .8, 1.0]); ax.set_yticklabels(["20", "40", "60", "80", "100"])
    ax.set_xlabel("recording length (s)"); ax.set_ylabel("balanced accuracy (%)")
    hh, ll = ax.get_legend_handles_labels(); hh.append(_L2([], [], color="#888888", lw=.9, ls=(0, (3, 1.5)))); ll.append("one measure (colour as A)")
    ax.legend(hh, ll, frameon=False, loc="upper left", handlelength=1.4, labelspacing=.1, borderaxespad=0, ncol=1)
    TM = [r for r in csv.DictReader(open(src["EXPORT_READ_EMBEDDED_TOP_20261118.csv"], encoding="utf-8")) if r["pool"] == "embedded_40" and r["noise"] == "clean"][:5]
    TM = [r for r in TM if r["measure"] != "P_share_slow"]
    SCOL = {"P_lr_alpha/theta": "#c2185b", "P_lr_slow/hgamma": "#1976d2", "P_lr_gamma/alpha": "#f57c00", "P_share_theta": "#388e3c"}
    bx = at(4.62, 3.4, .5, 1.45); fr = [float(r["fraction_of_folds_chosen_at_longest_recording"]) for r in TM]
    bx.barh(range(len(TM))[::-1], fr, color=[SCOL.get(r["measure"], INK) for r in TM], height=.6); bx.set_yticks([])
    bx.set_xlim(0, 1); bx.set_xticks([0, .5, 1]); bx.set_xticklabels(["0", "50", "100"]); bx.set_xlabel("folds using\nmeasure (%)")
    letter(2.45, 5.27, "B", "Device read")
    # C: delay-period read of the injected fault with timing known (slide 31 b), held-out networks
    HZ = np.load(src["EXPORT_HEALTHY_SIGNATURE_PER_NETWORK_20261118.npz"], allow_pickle=True); C = np.array(HZ["confusion4_fault"]).astype(int)
    bal = np.mean([C[k, k] / C[k].sum() for k in range(4)])
    ax = at(6.06, 3.6, 1.2, 1.2); ax.imshow(C / C.sum(1, keepdims=True), cmap="Greys", vmin=0, vmax=1.15)
    for t in range(4):
        for q in range(4): ax.text(q, t, str(C[t, q]), ha="center", va="center", fontsize=7, fontweight="bold", color="white" if C[t, q] / C[t].sum() > .6 else INK)
    DB_ = ["PV loss", "MD gain loss", "recurrent loss", "healthy"]
    ax.set_xticks(range(4)); ax.set_xticklabels(DB_, rotation=30, ha="right"); ax.set_yticks(range(4)); ax.set_yticklabels(DB_)
    ax.tick_params(length=0); [s.set_visible(False) for s in ax.spines.values()]
    ax.set_xlabel("state read from PFC LFP"); ax.set_ylabel("injected state")
    letter(5.19, 5.27, "C", "Delay read, %d/%d states" % (int(np.trace(C)), int(C.sum())))
    # D: delay-period spectra, healthy and each lesion, median and IQR over networks (slide 33)
    R = list(csv.DictReader(open(src["EXPORT_DEFICIT_SPECTRA_DELAY_20261118.csv"], encoding="utf-8")))
    SK = {"healthy": ("healthy", INK), "MD gain loss": ("MD gain loss", G5), "PV loss": ("PV output loss", P5), "recurrent E loss": ("recurrent excitation loss", R5)}
    panels = (("pfc", "PFC power", "PFC LFP power\n(model units)"), ("md", "MD power", "MD LFP power\n(model units)"),
              ("coh", "MD–PFC coherence", "MD–PFC magnitude-\nsquared coherence"))
    for i, (meas, title, ylab) in enumerate(panels):
        ax = at(.62 + i * 2.35, .55, 1.7, 1.4)
        if meas != "coh": ax.set_yscale("log")
        for st, (lab, col) in SK.items():
            rr = sorted([r for r in R if r["measure"] == meas and r["state"] == st], key=lambda r: float(r["freq_hz"]))
            f = np.array([float(r["freq_hz"]) for r in rr]); m = np.array([float(r["median"]) for r in rr])
            ax.fill_between(f, [float(r["q25"]) for r in rr], [float(r["q75"]) for r in rr], color=col, alpha=.18, lw=0)
            ax.plot(f, m, color=col, lw=1.2, label="%s (n = %s)" % (lab, rr[0]["n_networks"]))
        ax.set_xlim(0, 62); ax.set_xlabel("frequency (Hz)"); ax.set_ylabel(ylab)
        if meas == "coh": ax.set_ylim(0, .8)
        yl = ax.get_ylim()
        for (nm, a, b), sh in zip((("θ", 4, 8), ("α", 8, 13), ("β", 13, 30), ("γ", 30, 60)), (0.0, .06, 0.0, .06)):
            ax.axvspan(a, b, color="#000000", alpha=sh, lw=0, zorder=0); ax.text((a + b) / 2, yl[1], nm, ha="center", va="bottom", fontsize=7, clip_on=False)
        ax.set_ylim(yl)
        fig.text((.62 + i * 2.35 + .85) / W, 2.16 / H, title, ha="center", fontsize=8)
        if i == 0: handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, loc="lower center", bbox_to_anchor=(.5, -.01), ncol=4, handlelength=1.4, columnspacing=1.2)
    letter(.02, 2.5, "D", "Delay-period spectra")
    fig.savefig(out.with_suffix(".pdf")); fig.savefig(out.with_suffix(".png"), dpi=600)
    out.with_suffix(".json").write_text(json.dumps({
        "mode": "render_cluster_signature.py paper_signatures", "forms": {"A-C": "slide 31 (summary, SUM_A=bars, v08)", "D": "slide 33 (signature v15)"},
        "sources_sha256": {n: hashlib.sha256(open(pth, "rb").read()).hexdigest() for n, pth in src.items()},
        "recount": "CODEX_RECOUNT_DECK_SLIDES_20261126", "confusion4_fault": C.tolist(), "balanced_C": bal, "damaged_states_A": n_states,
        "A_mean_sd_n": values_a, "B_endpoint_s_balanced": values_b, "type_pt": {"letters": 10, "titles": 9, "axis labels": 8, "ticks, legends": 7}}, indent=1), encoding="utf-8")
    print("wrote", out, "balanced", round(bal, 4), values_b); raise SystemExit


raise SystemExit("expected paper_signatures mode")
