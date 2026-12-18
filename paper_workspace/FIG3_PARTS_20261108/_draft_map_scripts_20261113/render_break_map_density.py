# Fig 3 draft: break map (dimension 1 against dimension 3), stimulation-form regions. Panels live in fig3_panels_20261113.py.
import sys, os, json
from pathlib import Path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(1, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "_ARCHIVE", "figure_look_defaults_removed_20261113"))   # 2026-11-16: the archived look file, so this draft keeps the v08 look
from fig3_panels_20261113 import *
VER = "v51"
VER_ = "v43"
PCT = os.environ.get("BM_METRIC", "d") == "pct"
VERP = "v02"   # v02: fill formula split over two lines (v01 ran into panel b's axis label)
p = OUT + ("FIG_03_break_map_density_pct_%s.png" % VERP if PCT else "FIG_03_break_map_density_%s.png" % VER)
SIMPLE = os.environ.get("BM_SIMPLE") == "1"; VERS = "v06"
if SIMPLE: assert PCT, "BM_SIMPLE needs BM_METRIC=pct"; p = OUT + "FIG_03_break_map_simple_%s.png" % VERS
paper_panels = Path(sys.argv[sys.argv.index("--paper-panels") + 1]) if "--paper-panels" in sys.argv else None
if paper_panels:
    assert PCT and not SIMPLE
elif os.path.exists(p):
    raise SystemExit("exists, will not overwrite: " + p)
M = breakmap_compute(); ST = list(open_data().ST)
if paper_panels:
    M.MK = PAPER_FAULT_MARKERS
print("lost d min/median", float(np.nanmin(M.lost)), float(np.median(M.lost)), "| per level (best fixed):", [int((M.lvl == j).sum()) for j in range(4)])
print("clusters against the imposed fault:", M.tab, "| states in the majority fault of their cluster: %d of %d" % (M.agree, len(M.x)))
# tuned benefit per network (v55 panel B: own-network calibration among 12 settings or withhold on trials 0-127, scored on 128-255)
B = {s["state"]: s for s in json.load(open(os.path.join(OUT, "review_20261115", "FIG_03_integrated_v55.json"), encoding="utf-8"))["panels"]["B"]["states"]}
tuned = np.array([max(float(B[s]["scoring_delta_d"]), 0.0) for s in ST]); fam = np.array([B[s]["family"] for s in ST])
M.share = np.clip(tuned / M.lost, 0, 1); M.lvl = np.digitize(M.share, [0.25, 0.5, 0.75])
print("tuned: median share of lost d returned %.2f; levels" % float(np.median(M.share)), [int((M.lvl == j).sum()) for j in range(4)], "| model-only inhibitory choice in", int((fam == "pv").sum()), "states")
if PCT:   # same calibration as the d′ version, scored in percent correct: best of the 12 common-menu settings chosen on trials 0-127 by percent correct (withhold if none gains), scored on 128-255
    import csv as _csv
    _R = {}
    for r in _csv.DictReader(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "EXPORT_COMMONMENU_ACC_SPLITHALF_20261118.csv"))):
        _R[(r["state"], r["setting"], int(r["half"]))] = 0.5 * (float(r["acc_look"]) + float(r["acc_listen"]))
    _S = sorted({k[1] for k in _R if k[1] != "untreated"}); tuned = np.zeros(len(ST)); fam = np.array(["withhold"] * len(ST), dtype=object); lostp = np.zeros(len(ST))
    for i, st in enumerate(ST):
        g0 = {c: _R[(st, c, 0)] - _R[(st, "untreated", 0)] for c in _S}; ch = max(_S, key=lambda c: g0[c])
        if g0[ch] > 0: tuned[i] = max(_R[(st, ch, 1)] - _R[(st, "untreated", 1)], 0.0); fam[i] = ch.split("_")[1]
        hn = st.split("|")[0] + "|healthy"; lostp[i] = 0.5 * (_R[(hn, "untreated", 0)] + _R[(hn, "untreated", 1)]) - 0.5 * (_R[(st, "untreated", 0)] + _R[(st, "untreated", 1)])
    M.share = np.clip(np.where(lostp > 1, tuned / np.maximum(lostp, 1e-9), 0.0), 0, 1); M.lvl = np.digitize(M.share, [0.25, 0.5, 0.75])
    _o = open_data(); _ia = [_o.QN.index("behaviour: accuracy | look"), _o.QN.index("behaviour: accuracy | listen")]
    M.best = np.argmax(np.stack([_o.TR[:, _o.CUR.index(c), :][:, _ia].mean(1) - _o.U[:, _ia].mean(1) for c in M.CN], 1), 1)   # background: best a100 current by percent correct
    print("PCT: lost percent correct median %.1f; median share returned %.2f; levels" % (float(np.median(lostp)), float(np.median(M.share))), [int((M.lvl == j).sum()) for j in range(4)], "| under 10%%: %d | inhibitory chosen %d | withhold %d" % (int((M.share < 0.10).sum()), int((fam == "pv").sum()), int((fam == "withhold").sum())))
bx = 0.07 * (M.x.max() - M.x.min()); by = 0.09 * (M.y.max() - M.y.min())
Wg = np.exp(-((M.gx[..., None] - M.x) ** 2 / (2 * bx ** 2) + (M.gy[..., None] - M.y) ** 2 / (2 * by ** 2)))
topo = np.where(M.sup, (Wg * M.share).sum(2) / np.maximum(Wg.sum(2), 1e-12), np.nan)
Wn = np.exp(-((M.gx[..., None] - M.x) ** 2 / (2 * (0.45 * bx) ** 2) + (M.gy[..., None] - M.y) ** 2 / (2 * (0.45 * by) ** 2)))
fwhite = (Wn * (M.share < 0.10)).sum(2) / np.maximum(Wn.sum(2), 1e-12)
M.nohelp = M.sup & (Wn.sum(2) > 0.05) & (fwhite > 0.75)
print("v46 hatch: share of supported map hatched %.2f; white networks inside hatch %d of %d; non-white inside hatch %d" % (M.nohelp.sum() / M.sup.sum(), sum(M.nohelp[np.abs(M.gy[:, 0] - y).argmin(), np.abs(M.gx[0] - x).argmin()] for x, y, s_ in zip(M.x, M.y, M.share) if s_ < 0.10), int((M.share < 0.10).sum()), sum(M.nohelp[np.abs(M.gy[:, 0] - y).argmin(), np.abs(M.gx[0] - x).argmin()] for x, y, s_ in zip(M.x, M.y, M.share) if s_ >= 0.10)))
dom = np.stack([(Wg * (M.best == k)).sum(2) for k in range(3)], 2) / np.maximum(Wg.sum(2), 1e-12)[..., None]
win = dom.argmax(2); top = dom.max(2); STEP_A = np.array([0.10, 0.30, 0.48, 0.66, 0.85]); stp = np.digitize(top, [0.5, 0.65, 0.8, 0.95])
im = np.zeros(M.gx.shape + (4,))
for k in range(3): im[win == k, :3] = to_rgb(M.CCOL[M.CN[k]])
im[..., 3] = np.where(M.sup, STEP_A[stp], 0.0); M.im = im
if SIMPLE:
    from matplotlib.patches import Ellipse
    FSS = 17; apply_figure_standard(); plt.rcParams.update({"font.size": FSS, "font.family": "Arial"})
    FC = {"pv_output_hypo": "#0b3d91", "gain_half": "#0a7a32", "pyr_synaptic_gain_loss": "#d48c00"}
    FNM = {"pv_output_hypo": "PV interneuron loss", "gain_half": "MD gain loss", "pyr_synaptic_gain_loss": "Recurrent excitatory loss"}
    CUR_TXT = {"pv": "Inhibit MD*", "gain": "Excite MD, cue", "ee": "Excite MD, answer", "withhold": "none"}
    fig = plt.figure(figsize=(17.0, 7.2)); ax = fig.add_axes([0.07, 0.14, 0.44, 0.80]); standard_axes(ax)
    for sp_ in ("left", "bottom"): ax.spines[sp_].set_linewidth(1.6)
    ax.tick_params(width=1.6, length=6, labelsize=FSS - 2)
    CARD = {}
    for f in M.FA:
        k = np.flatnonzero(M.fa == f); xs, ys = M.x[k], M.y[k]; C_ = np.cov(xs, ys); ev, evec = np.linalg.eigh(C_); ang = np.degrees(np.arctan2(evec[1, 1], evec[0, 1]))
        ax.add_patch(Ellipse((xs.mean(), ys.mean()), 2 * 1.6 * np.sqrt(ev[1]), 2 * 1.6 * np.sqrt(ev[0]), angle=ang, facecolor="none", edgecolor=FC[f], lw=2.0, ls=(0, (5, 3)), zorder=1))
        ok = M.share[k] >= 0.25
        ax.scatter(xs[ok], ys[ok], s=110, color=FC[f], edgecolor="none", zorder=3)
        ax.scatter(xs[~ok], ys[~ok], s=110, facecolor="white", edgecolor=FC[f], lw=2.4, zorder=3)
        fams = [str(v) for v in fam[k]]; top_ = max(set(fams), key=fams.count)
        CARD[f] = dict(n=len(k), helped=int(ok.sum()), med=float(np.median(M.share[k])), top=top_, ntop=fams.count(top_))
        print("SIMPLE", f, CARD[f])
    ax.scatter([35], [28], marker="*", s=520, color="#111111", zorder=7); ax.text(41, 28, "healthy", ha="left", va="center", fontsize=FSS, zorder=7)
    for f, (lx, ly, ha_) in {"pv_output_hypo": (112, 42, "center"), "gain_half": (-48, -64, "center"), "pyr_synaptic_gain_loss": (-38, 90, "center")}.items():
        ax.text(lx, ly, FNM[f], ha=ha_, va="center", fontsize=FSS + 1, fontweight="bold", color=FC[f], zorder=6)
    ax.text(-8, -8, "overlap", fontsize=FSS - 2, style="italic", color="#444444", ha="left", va="center")
    ax.set_ylim(-72, 97); ax.set_xlim(-95, 160)
    ax.set_xlabel("Circuit change 1 (48% of variance)", fontsize=FSS); ax.set_ylabel("Circuit change 2 (10% of variance)", fontsize=FSS)
    ax.text(0.0, -0.13, "SOM silenced", transform=ax.transAxes, ha="left", va="top", fontsize=FSS - 2, color="#444444"); ax.text(1.0, -0.13, "SOM and Exc overdriven", transform=ax.transAxes, ha="right", va="top", fontsize=FSS - 2, color="#444444")
    ax.text(-0.13, 0.0, "MD gain low", transform=ax.transAxes, ha="right", va="bottom", rotation=90, fontsize=FSS - 2, color="#444444"); ax.text(-0.13, 1.0, "recurrent loss", transform=ax.transAxes, ha="right", va="top", rotation=90, fontsize=FSS - 2, color="#444444")
    from matplotlib.lines import Line2D as _L2
    ax.legend(handles=[_L2([], [], marker="o", ls="none", markerfacecolor="#333333", markeredgecolor="none", markersize=11, label="≥ 25% of lost accuracy returned"), _L2([], [], marker="o", ls="none", markerfacecolor="white", markeredgecolor="#333333", markeredgewidth=2.2, markersize=11, label="< 25%")], frameon=False, fontsize=FSS - 2, loc="upper right", handletextpad=0.3)
    # ruled table
    X0, X1, X2, X3, X4 = 0.565, 0.565, 0.745, 0.875, 1.0
    def hl(y, w=1.6): fig.add_artist(plt.Line2D([X0, X4], [y, y], transform=fig.transFigure, color="#111111", lw=w))
    hl(0.86, 2.0)
    fig.text(X1, 0.84, "Deficit", fontsize=FSS, fontweight="bold", va="top"); fig.text(X2, 0.84, "Best MD current", fontsize=FSS, fontweight="bold", va="top")
    fig.text(X3, 0.84, "Returned", fontsize=FSS, fontweight="bold", va="top"); fig.text(X4, 0.84, "Helped", fontsize=FSS, fontweight="bold", va="top", ha="right")
    hl(0.785, 1.2)
    yy = 0.75
    for f in ["pv_output_hypo", "gain_half", "pyr_synaptic_gain_loss"]:
        c = CARD[f]
        fig.text(X1, yy, FNM[f].replace("Recurrent excitatory", "Recurrent exc.") + " (%d)" % c["n"], fontsize=FSS, fontweight="bold", color=FC[f], va="top")
        fig.text(X2, yy, CUR_TXT[c["top"]], fontsize=FSS, va="top"); fig.text(X3, yy, "%d%%" % round(100 * c["med"]), fontsize=FSS, va="top")
        fig.text(X4, yy, "%d/%d" % (c["helped"], c["n"]), fontsize=FSS, va="top", ha="right")
        yy -= 0.09
    hl(yy + 0.035, 2.0)
    fig.text(X1, yy - 0.0, "Returned = median share of lost accuracy given back\n* model only: an electrode cannot inhibit MD", fontsize=FSS - 3, va="top", style="italic", color="#444444")
    fig.savefig(p, bbox_inches="tight"); print("wrote", p); raise SystemExit
FS = 14
import figure_helpers as FH; FH.STD["FONT_TICK"] = FS; FH.STD["FONT_AXLABEL"] = FS
apply_figure_standard(); plt.rcParams.update({"font.size": FS, "axes.labelsize": FS, "xtick.labelsize": FS, "ytick.labelsize": FS, "legend.fontsize": FS})
M.FN = {"gain_half": "MD gain loss", "pv_output_hypo": "PV interneuron loss", "pyr_synaptic_gain_loss": "recurrent excitatory loss"}
fig, ax = plt.subplots(figsize=(7.2, 7.0)); panel_break_map(ax)
for i in np.flatnonzero(fam == "pv"):   # v38 (audit 17 Nov): every network whose chosen current is inhibitory (18), not only those it helped (was 14)
    ax.scatter(M.x[i], M.y[i], s=28, marker="o", facecolor="white", edgecolor=PAL["ink"], linewidth=0.8, zorder=9)
ax.set_xlabel("circuit-change axis 1 (48% of the differences)\n← SOM silenced     SOM, excitatory cells overdriven →", fontsize=FS)
ax.yaxis.set_label_coords(-0.16, 0.5); ax.set_ylabel("circuit-change axis 3 (10% of the differences)\n← MD gain wrong        recurrent excitation lost →", fontsize=FS)
ax.set_title("a   One symbol = one damaged network, placed by how its circuit changed", fontsize=FS, loc="left", pad=10)
h = [Line2D([], [], marker=M.MK[f], linestyle="none", markerfacecolor="white", markeredgecolor=PAL["ink"], markersize=13, label=M.FN[f]) for f in M.FA]
h += [Line2D([], [], marker="o", linestyle="none", markerfacecolor=M.LC[j], markeredgecolor=PAL["ink"], markersize=13, label=["under 25% returned", "25 to 50%", "50 to 75%", "75% or more"][j]) for j in range(4)]
h += [Line2D([], [], marker="o", linestyle="none", markerfacecolor="white", markeredgecolor=PAL["ink"], markersize=7, label="inhibitory current chosen")]
h += [Patch(facecolor=M.CCOL[c], alpha=0.75, edgecolor="none", label=lab) for c, lab in zip(M.CN, ["best: inhibitory current", "best: excitatory current\nin the cue", "best: excitatory current\nat the answer"])]
h += [Patch(facecolor="white", edgecolor=mix(PAL["ink"], 0.55), hatch="//", label="hatched: most nearby networks\nget back under 10%")]
leg = ax.legend(handles=h, frameon=False, loc="upper left", bbox_to_anchor=(1.01, 1.0), handletextpad=0.5, labelspacing=0.5, fontsize=FS,
                title=("Fill: share of lost % correct returned\nby the network's best MD current\n= (treated − untreated)\n   / (healthy − untreated)" if PCT else "Fill: share of lost d′ returned\nby the network's best MD current\nd′ = z(H) − z(F);  z = inverse normal CDF\nH, F = share of listen, look trials\n            answered by the listen rule"), title_fontsize=FS)
leg._legend_box.align = "left"
for tx in ax.texts:
    if tx.get_text() == "healthy": tx.set_text("healthy\n(no change)"); tx.set_position((35, 22)); tx.set_ha("center"); tx.set_va("top")
    if tx.get_text().startswith("no whole-MD"): tx.set_visible(False)   # v45: the hatch is now explained in the key
import csv
PE = list(csv.DictReader(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "EXPORT_PV_VS_EE_TREATMENT_CONTRAST_20261116.csv"), encoding="utf-8")))
XS = [-3, -2, -1, -0.5, 0, 0.5, 1, 2, 3]
COLS = ["pc_inh_whole_trial_x3", "pc_inh_whole_trial_x2", "pc_inh_whole_trial_x1", "pc_inh_whole_trial_x0.5", "pc_untreated",
        "pc_exc_cue_weighted_x0.5", "pc_exc_cue_weighted_x1", "pc_exc_cue_weighted_x2", "pc_exc_cue_weighted_x3"]
dax = ax.inset_axes([2.08, 0.10, 1.04, 0.80])
dax.axvspan(-3.3, 0, color="#e8eef5", lw=0, zorder=0); dax.text(-1.0, 26, "inhibitory", ha="center", va="bottom", fontsize=FS, color="#4a6a8f")
dax.text(1.65, 26, "excitatory", ha="center", va="bottom", fontsize=FS, color=PAL["ink"])
MED = {}
for f, col, nm in (("PV loss", M.CCOL["w_pv"], "PV interneuron loss"), ("E-to-E loss", M.CCOL["w_ee"], "recurrent excitatory (E-to-E) loss" if False else "recurrent excitatory loss")):
    Y = np.array([[float(r[c]) for c in COLS] for r in PE if r["failure"] == f]); Y = Y - Y[:, 4:5]
    for y in Y: dax.plot(XS, y, color=col, lw=0.6, alpha=0.25)
    med = np.median(Y, 0); MED[f] = (med, Y)
    marker = PAPER_FAULT_MARKERS["pyr_synaptic_gain_loss" if f == "E-to-E loss" else "pv_output_hypo"] if paper_panels else "o"
    dax.plot(XS, med, color=col, lw=3.2, marker=marker, ms=6 if paper_panels else 5, label="%s (%d networks)" % (nm, len(Y)))
    print(nm, "median % correct by current", [round(float(v), 1) for v in med])
    if f == "E-to-E loss":   # v38 (audit 17 Nov): recurrent loss's own best family (left key) is the excitatory current at the answer; draw it too, dashed
        YL = np.array([[float(r[c]) for c in ["pc_untreated"] + ["pc_exc_late_weighted_x%s" % a for a in ("0.5", "1", "2", "3")]] for r in PE if r["failure"] == f]); YL = YL - YL[:, :1]
        dax.plot(XS[4:], np.median(YL, 0), color=col, lw=2.4, ls="--", marker=marker, ms=5 if paper_panels else 4, label="recurrent excitatory loss, current at the answer")
        print("E-to-E late-weighted median", [round(float(v), 1) for v in np.median(YL, 0)])
hm = float(np.median([float(r["pc_healthy"]) - float(r["pc_untreated"]) for r in PE])); dax.axhline(hm, color=PAL["ink"], ls=":", lw=1); dax.text(3.2, hm - 0.6, "back to healthy", ha="right", va="top", fontsize=FS)
dax.axhline(0, color=PAL["ink"], lw=0.8)
dax.axvline(0, color=PAL["ink"], lw=0.8); dax.set_xlim(-3.3, 3.3); dax.set_ylim(-48, 32); dax.set_yticks(range(-40, 21, 10)); dax.set_yticklabels(["%+d" % v if v else "0" for v in range(-40, 21, 10)])
dax.set_xticks(XS); dax.set_xticklabels(["−3", "−2", "−1", "−½", "0", "+½", "+1", "+2", "+3"], fontsize=FS)
dax.set_xlabel("MD current amplitude, I / I$_0$\nI$_0$ = 0.017 model units per 2 ms step\nI < 0 inhibitory, whole trial\nI > 0 excitatory, cue (dashed: answer)", fontsize=FS, labelpad=8)
dax.set_ylabel("change in % correct from untreated\n(median over networks)", fontsize=FS)
dax.legend(frameon=False, loc="upper left", bbox_to_anchor=(-0.88, -0.14), fontsize=FS)   # v42: under the key column, no empty band
dax.yaxis.set_label_coords(-0.12, 0.55); dax.set_title("b   One MD current given to every network with the deficit", fontsize=FS, loc="left")
# verified numbers for the added line, from the CSV
med_ee, Y_ee = MED["E-to-E loss"]; med_pv, Y_pv = MED["PV loss"]; U_ee = med_ee[4]
best_ee = float(med_ee[[0, 1, 2, 3, 5, 6, 7, 8]].max()); best_ee_net = float(Y_ee.max())
print("VERIFY E-to-E: best median %.1f (at index %d) untreated %.1f healthy %.1f best single network %.1f | PV: best median %.1f" % (best_ee, int(np.argmax(np.where(np.arange(9) == 4, -1, med_ee))), U_ee, hm, best_ee_net, float(med_pv.max())))
U_pv = med_pv[4]; best_pv = float(med_pv.max())
for f, med, col in (("PV loss", med_pv, M.CCOL["w_pv"]), ("E-to-E loss", med_ee, M.CCOL["w_ee"])):
    kb = int(np.argmax(np.where(np.arange(9) == 4, -1, med))); xb, yb = XS[kb], float(med[kb])
    dax.scatter([xb], [yb], s=260, facecolor="none", edgecolor=col, lw=2.5, zorder=12)
    u = float(med[4]); dx = -0.22 if xb < 0 else 0.22
    dax.text(xb, yb + 3.5, "%+d" % round(yb), fontsize=FS + 2, color=col, fontweight="bold", ha="center", va="bottom")
if False: dax.text(0.0, -0.47, "Median accuracy (healthy networks: %d%% correct)\nPV interneuron loss: %d%% untreated, %d%% with inhibitory current from DBS\nRecurrent excitatory loss: %d%% untreated, %d%% at best; no MD current restores accuracy" % (round(hm), round(U_pv), round(best_pv), round(U_ee), round(best_ee)),
         transform=dax.transAxes, va="top", ha="left", fontsize=FS, fontweight="bold", color=M.CCOL["w_ee"] if False else PAL["ink"])
if paper_panels:
    # Keep the original slide labels and axes. Only the two data rectangles are
    # exported here, from the same plotted artists, to change the fault symbols.
    fig.canvas.draw()
    for axis, name in ((ax, "C"), (dax, "D")):
        bounds = axis.get_window_extent().transformed(fig.dpi_scale_trans.inverted())
        fig.savefig(paper_panels / (name + ".png"), bbox_inches=bounds, pad_inches=0, dpi=360)
    scores = {r["state"]: r for r in csv.DictReader(open(Path(FP) / "BREAKMAP_PC_SCORES_20261118.csv"))}
    assert len(scores) == len(ST) == 62
    for i, st in enumerate(ST):
        row = scores[st]
        assert M.fa[i] == row["fault"] and np.allclose([M.x[i], M.y[i]], [float(row["pc1"]), float(row["pc3"])], atol=1e-6)
    evidence = dict(states=ST, faults=list(M.fa), x=M.x.tolist(), y=M.y.tolist(), fill=M.lvl.tolist(),
                    inhibitory=(fam == "pv").tolist(), currents=XS,
                    sweep={k:v[0].tolist() for k,v in MED.items()}, choice_timed=np.median(YL,axis=0).tolist())
    (paper_panels / "plotted.json").write_text(json.dumps(evidence))
else:
    fig.savefig(p, bbox_inches="tight"); print("wrote", p)
