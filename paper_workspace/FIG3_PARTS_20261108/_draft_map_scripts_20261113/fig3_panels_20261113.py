# Fig 3 shared panel functions (hub 5333d02c, 13 Nov 2026, task FIG3_CONSOLIDATED_20261113). DRAFT, not buddy-checked.
# One implementation per panel. Called by render_fig3_consolidated.py and by the five earlier 13 Nov draft scripts.
# Data: FIG3_OPEN_DESCRIPTION_20261113_TABLE.npz, TARGET_break_cluster_20261113.json, FIG3_CLUSTER_SIGNATURE_PER_STATE_20261113.npz, FIG3_S456_STORY_DATA_20261113.npz (all in FIG3_PARTS_20261108).
import sys, json, io, os
from pathlib import Path
from types import SimpleNamespace
import numpy as np
REPO = str(Path(__file__).resolve().parents[3])
sys.path.insert(0, str(Path(REPO) / "spiking-model-pfc-md-nov-2025/scripts/+++m_l_gating_reference/figures/code"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.colors import to_rgb
from figure_helpers import apply_figure_standard, standard_axes, panel_label, PAL
FP = str(Path(REPO) / "paper_workspace/FIG3_PARTS_20261108") + os.sep
OUT = str(Path(REPO) / "spiking-model-pfc-md-nov-2025/scripts/+++m_l_gating_reference/figures/figure_3_panel_collection") + os.sep
PAPER_FAULT_MARKERS = {"gain_half": "s", "pv_output_hypo": "o", "pyr_synaptic_gain_loss": "^"}
CN = ["PV-loss cluster", "Gain-loss cluster", "E-to-E-loss cluster"]
CC = [PAL["MD1"], PAL["pass"], PAL["SOM"]]
_C = {}


def draw_mechanism_circuit(ax, gone=None, faded=(), hot=(), hot_md=(), cold_md=(), badges=(), stim=None, keep_dashed=True, gain_up=False, loop_x=False, num=None, path=(), call=None, fcall=None, font_size=16, md1_color=None, lesion_markers=(), text_pt=None, show_input=True):
    from matplotlib.patches import Circle, FancyBboxPatch, Polygon

    ZE, ZI, ZM2, ZM1, ZBOX, ZDK = "#e20914", "#153f6c", "#7d4f27", "#0a8e37", "#ecebec", "#b0101a"
    EXC_C, INH_C = "#ff8a00", "#1f4fd8"
    FS_ = font_size
    # text_pt (26 Nov 2026, paper-1 polish): one printed size for every word in the circuit; None keeps the font_size offsets
    def T_(offset): return FS_ + offset if text_pt is None else text_pt
    # geometry copied from the slide-19 SVG (y grows downward, as in the SVG)
    ax.set_xlim(-150, 840); ax.set_ylim(760, -75); ax.set_aspect("equal"); ax.axis("off")
    scol = EXC_C if stim == "+" else INH_C
    ax.add_patch(FancyBboxPatch((30, 130), 180, 470, boxstyle="round,pad=0,rounding_size=18", facecolor=ZBOX, edgecolor="none", zorder=0))
    ax.add_patch(FancyBboxPatch((260, 130), 460, 470, boxstyle="round,pad=0,rounding_size=18", facecolor=ZBOX, edgecolor="none", zorder=0))
    ax.text(46, 580, "MD", fontsize=T_(-2), color="#333333", va="center"); ax.text(276, 580, "PFC", fontsize=T_(-2), color="#333333", va="center")
    BR = dict(ls=(0, (1.4, 1.0)))
    def wire(pts, col, lw=2.6, end="ex", ls="-", z=2, a=1.0):
        ax.plot([q[0] for q in pts], [q[1] for q in pts], color=col, lw=lw, ls=ls, solid_capstyle="butt", solid_joinstyle="miter", zorder=z, alpha=a)
        if end == "ex":
            (x1, y1), (x2, y2) = pts[-2], pts[-1]; dx, dy = x2 - x1, y2 - y1; L = (dx * dx + dy * dy) ** 0.5; ux, uy = dx / L, dy / L; h, w = 20, 10
            ax.add_patch(Polygon([(x2, y2), (x2 - h * ux - w * uy, y2 - h * uy + w * ux), (x2 - h * ux + w * uy, y2 - h * uy - w * ux)], closed=True, facecolor=col, edgecolor=col, zorder=z + 1))
        elif end == "inh": ax.add_patch(Circle(pts[-1], 8, facecolor=col, edgecolor=col, zorder=z + 1))
    def glow(pts): ax.plot([q[0] for q in pts], [q[1] for q in pts], color=scol, lw=15, alpha=0.45, solid_capstyle="butt", solid_joinstyle="miter", zorder=1)
    W = {"gain": [(120, 176), (120, 90), (640, 90), (640, 144)],
         "vip": [(166, 220), (318, 220)], "pv": [(166, 470), (318, 470)]}
    for q in path: glow(W[q])
    # Exc recurrent loop (deficit 3)
    lc, ll = (ZDK, BR) if gone == "ee" else (ZE, {})
    wire([(600, 200), (600, 150), (680, 150), (680, 352), (646, 352)], lc, lw=3.4, **ll)
    # MD2 multiplicative gain onto the loop (deficit 1)
    gc, gl = (ZDK, BR) if gone == "gain" else (ZE, {})
    wire(W["gain"], gc, lw=4.6 if gain_up else 3.4, **gl)
    KEY = True   # only the connections the three stories use
    if not KEY: wire([(660, 520), (660, 650), (60, 650), (60, 220), (74, 220)], ZE, lw=2.2); wire([(60, 470), (74, 470)], ZE, lw=2.2)
    wire(W["vip"], ZE, lw=2.8); wire(W["pv"], ZE, lw=2.8)
    wire([(562, 334), (404, 334)], ZE, lw=2.2)
    if not KEY: wire([(586, 238), (404, 238)], ZE, lw=2.2); wire([(534, 452), (404, 452)], ZE, lw=2.2)
    wire([(404, 366), (552, 366)], "#141414", lw=2.4, end="inh")
    pc, pl = (ZDK, BR) if gone == "pv" else ("#141414", {})
    wire([(404, 488), (520, 488)], pc, lw=3.4, end="inh", **pl)
    wire([(360, 262), (360, 306)], "#141414", lw=2.4, end="inh")
    if not KEY: wire([(375, 308), (375, 264)], "#141414", lw=2.2, end="inh"); wire([(360, 394), (360, 426)], "#141414", lw=2.2, end="inh"); wire([(340, 507), (340, 540), (380, 540), (380, 516)], "#141414", lw=2.2, end="inh")
    # inputs and output
    for xa, xb, yy_, cc in (() if KEY else ((100, 400, 740, "#ae7cb5"), (140, 440, 760, "#f39851"))):
        wire([(xa, yy_), (xb, yy_)], cc, lw=2.4, end=None); wire([(xa, yy_), (xa, 612)], cc, lw=2.4); wire([(xb, yy_), (xb, 612)], cc, lw=2.4)
    if not KEY: ax.text(-145, 742, "cue", fontsize=FS_ - 3, color="#ae7cb5", fontweight="bold", va="center"); ax.text(-145, 772, "sensory", fontsize=FS_ - 3, color="#f39851", fontweight="bold", va="center")
    if not KEY: wire([(662, 430), (760, 430)], "#555555", lw=2.2); ax.text(770, 462, "choice", fontsize=FS_ - 3, color="#444444", ha="right", va="center")
    # operation symbols
    ax.add_patch(Circle((380, 90), 17, facecolor="white", edgecolor=gc, lw=2.2, zorder=4))
    ax.text(380, 91, "×", ha="center", va="center", fontsize=FS_, fontweight="bold", color=gc, zorder=5)
    ax.text(404, 68 if text_pt is None else 62, "gain", fontsize=T_(-2), color="#333333", ha="left", va="center")
    # cells
    a_ = 0.30 if "Exc" in faded else 1.0
    ax.add_patch(Polygon([(600, 200), (520, 520), (680, 520)], closed=True, facecolor=ZE, edgecolor="none", alpha=a_, zorder=4)); ax.text(600, 450, "Exc", ha="center", va="center", fontsize=T_(0), color="white", fontweight="bold", zorder=5)
    if "Exc" in hot: ax.add_patch(Polygon([(600, 168), (500, 536), (700, 536)], closed=True, facecolor="none", edgecolor=ZE, lw=3.5, zorder=3))
    for nm_, (x_, y_, col) in {"MD2": (120, 220, ZM2), "MD1": (120, 470, md1_color or ZM1), "VIP": (360, 220, ZI), "SOM": (360, 350, ZI), "PV": (360, 470, ZI)}.items():
        r_ = 44 if nm_.startswith("MD") else 42; a_ = 0.30 if (nm_ in faded or nm_ in cold_md) else 1.0
        if nm_ in hot or nm_ in hot_md: ax.add_patch(Circle((x_, y_), r_ + 12, facecolor="none", edgecolor=EXC_C if nm_ in hot_md else ZE, lw=3.5, zorder=3))
        ax.add_patch(Circle((x_, y_), r_, facecolor=col, edgecolor="white", lw=1.2, alpha=a_, zorder=4)); ax.text(x_, y_, nm_, ha="center", va="center", fontsize=T_(-5), color="white", fontweight="bold", zorder=5)
    # electrode: probe from the left, crossing the Exc-to-MD line, splitting up to MD2 and down to MD1
    if stim and show_input:
        ax.plot([-140, 120], [345, 345], color="#555555", lw=6, solid_capstyle="butt", zorder=6)
        pass
        wire([(120, 345), (120, 272)], scol, lw=4, z=7); wire([(120, 345), (120, 418)], scol, lw=4, z=7)
        ax.add_patch(Circle((120, 345), 9, facecolor=scol, edgecolor="none", zorder=8))
        ax.text(-80, 300, stim, ha="center", va="center", fontsize=FS_ + 10, fontweight="bold", color=scol)
        ax.text(-140, 385, "model only" if stim == "−" else "electrode", fontsize=FS_ - 4, color="#333333", va="center")
    # deficit marker + FAULT label; CURRENT label
    markers = ((gone, num, ZDK),) if num is not None else lesion_markers
    for connection, number, color in markers:
        mx, my = {"gain": (250, 90), "pv": (460, 488), "ee": (680, 262)}[connection]
        ax.add_patch(Circle((mx, my), 23, facecolor=color, edgecolor="white", lw=2, zorder=8))
        ax.text(mx, my + 1, str(number), ha="center", va="center", fontsize=T_(-3),
                color="white", fontweight="bold", zorder=9)
    if num is not None and fcall is not None:
        fx, fy, lx, l0, l1, ftxt = fcall
        ax.plot([lx, lx], [l0, l1], color=ZDK, lw=1.8, zorder=7)
        ax.text(fx, fy, ftxt, ha="center", va="center", fontsize=FS_ - 2, color="white", fontweight="bold", linespacing=1.1, zorder=9, bbox=dict(boxstyle="round,pad=0.3", facecolor=ZDK, edgecolor="none"))
    if call is not None:
        cx, cy, lx, l0, l1, ctxt = call
        ax.plot([lx, lx], [l0, l1], color=scol, lw=1.8, zorder=7)
        ax.text(cx, cy, ctxt, ha="center", va="center", fontsize=FS_ - 2, color="white", fontweight="bold", linespacing=1.1, zorder=9, bbox=dict(boxstyle="round,pad=0.3", facecolor=scol, edgecolor="none"))


def mix(c, a): return tuple(a * np.array(to_rgb(c)) + (1 - a) * np.ones(3))


# ---------------------------------------------------------------- shared data
def open_data():
    if "od" in _C: return _C["od"]
    o = SimpleNamespace()
    Z = np.load(FP + "FIG3_OPEN_DESCRIPTION_20261113_TABLE.npz", allow_pickle=True)
    o.QN = [str(x) for x in Z["quantities"]]; o.ST = [str(x) for x in Z["states"]]; o.CUR = [str(x) for x in Z["currents"]]
    o.H = Z["healthy"]; o.U = Z["damaged"]; o.TR = Z["treated"]; o.ZB = np.nan_to_num(Z["break_noise_units"])
    T = json.load(io.open(FP + "TARGET_break_cluster_20261113.json", encoding="utf-8"))["target"]; o.cl = np.array([int(T[s]) for s in o.ST])
    G = np.load(FP + "FIG3_CLUSTER_SIGNATURE_PER_STATE_20261113.npz", allow_pickle=True); o.G = G
    gst = [str(s) for s in G["states"]]; o.gk = [str(k) for k in G["noinstruction_keys"]]; GX = np.array(G["noinstruction_values"], float)
    o.GXs = GX[[gst.index(s) for s in o.ST]]; o.GZ = (o.GXs - o.GXs.mean(0)) / o.GXs.std(0)
    o.rd = np.array(G["read_global_noinstruction"]).astype(int)[[gst.index(s) for s in o.ST]]
    o.net = np.array([s.split("|")[0] for s in o.ST]); o.fa = np.array([s.split("|")[1] for s in o.ST])
    o.idd = o.QN.index("behaviour: d"); o.lost = o.H[:, o.idd] - o.U[:, o.idd]
    _C["od"] = o; return o


CIRC = [("PV inhibition onto E", "current onto E from PV, delay"), ("E-to-E excitation", "current onto E from E, delay"), ("E activity", "activity of E, delay window"),
        ("VIP activity", "activity of VIP, delay window"), ("SOM activity", "activity of SOM, delay window"), ("SOM inhibition onto E", "current onto E from SOM, delay")]
SIG = [("slow power share", "P_slow"), ("beta power share", "P_beta"), ("gamma power share", "P_gamma"), ("signal fluctuation", "P_cv")]


def circuit_pct():
    o = open_data()
    def pct(base):
        h = np.mean([np.abs(o.H[:, o.QN.index(base + " | " + i)]) for i in ("look", "listen")], 0); d = np.mean([np.abs(o.U[:, o.QN.index(base + " | " + i)]) for i in ("look", "listen")], 0); return 100 * d / h
    return np.array([pct(b) for _, b in CIRC])


# ---------------------------------------------------------------- s456 story
S456_ROWS = [("MD gain halved", "gain_half", "p_gain", "w_gain", "p_pv", PAL["pass"]), ("PV output weakened", "pv_output_hypo", "p_pv", "w_pv", "p_gain", PAL["MD1"])]
S456_COLS = [("MD group 2 (gain cells)", "MD2"), ("MD group 1 (projects to PV)", "MD1"), ("VIP", "VIP"), ("SOM", "SOM"), ("E", "E")]
SPLIT_NAME = "matched split-MD current (mechanism)"


def s456_data():
    if "s456" in _C: return _C["s456"]
    Z = np.load(FP + "FIG3_S456_STORY_DATA_20261113.npz", allow_pickle=True)
    s = SimpleNamespace(arms=[str(a) for a in Z["arm_labels"]], pops=[str(p) for p in Z["pop_labels"]], HZ=Z["cnt_hz_cell"], ACC=Z["acc_by_instr"], D=Z["d"])
    _C["s456"] = s; return s


def s456_lines(row):
    title, f, right, whole, wrong, col = S456_ROWS[row]
    return [("healthy", "healthy", PAL["mute"], "--", 2.0), ("untreated", f + "_untreated", PAL["ink"], "-", 3.0), ("matched whole-MD current", f + "_" + whole, PAL["mute"], "-", 3.0),
            (SPLIT_NAME, f + "_" + right, col, "-", 3.4), ("the other break's current", f + "_" + wrong, PAL["accent"], "-", 3.0)]


def sm(v, w=15): return np.convolve(v, np.ones(w) / w, mode="same")


def panel_s456_rate(ax, row, pop, lines=None, xlabel=True, ylabel=None, title=None):
    s = s456_data(); t = 2 * (420 + np.arange(300)); standard_axes(ax)
    for nm, arm, cc, ls, lw in (lines or s456_lines(row)):
        ax.plot(t[8:-8], sm(s.HZ[s.arms.index(arm), 1, :, s.pops.index(pop)])[8:-8], color=cc, ls=ls, lw=lw)
    ax.set_ylim(bottom=0)
    if title: ax.set_title(title)
    if xlabel: ax.set_xlabel("Time in trial (ms), delay")
    if ylabel: ax.set_ylabel(ylabel)


def panel_s456_acc(ax, row, lines=None, title=None):
    s = s456_data(); standard_axes(ax)
    for nm, arm, cc, ls, lw in (lines or s456_lines(row)):
        a = s.ACC[s.arms.index(arm)]
        ax.plot([0, 1], 100 * a if a.max() <= 1.0 else a, color=cc, ls=ls, lw=lw, marker="o", markersize=9)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["look", "listen"]); ax.set_xlim(-0.3, 1.3); ax.set_ylim(0, 102); ax.set_ylabel("Percent correct")
    if title: ax.set_title(title)


def s456_legend_handles(split_label=None):
    return [Line2D([], [], color=cc if nm != SPLIT_NAME else PAL["ink"], ls=ls, lw=lw, label=nm if nm != SPLIT_NAME else (split_label or "matched split-MD current (mechanism; row colour)")) for nm, arm, cc, ls, lw in s456_lines(0)]


# ---------------------------------------------------------------- B: what breaks, per cluster
def panel_circuit(ax, k, g, ylabels=True, title=True):
    o = open_data(); C = circuit_pct(); m = o.cl == k; standard_axes(ax)
    for r in range(len(CIRC)):
        y = len(CIRC) - 1 - r; v = np.clip(C[r, m], 12.5, 800)
        ax.scatter(v, y + g.uniform(-0.16, 0.16, m.sum()), s=40, color=CC[k], alpha=0.85, edgecolor="none", zorder=3); ax.plot([np.median(v)] * 2, [y - 0.28, y + 0.28], color=PAL["ink"], lw=3, zorder=4)
    ax.axvline(100, color=PAL["mute"], lw=1.4, ls="--", zorder=1); ax.set_xscale("log", base=2); ax.set_xlim(12.5, 800); ax.set_xticks([25, 50, 100, 200, 400]); ax.set_xticklabels(["25", "50", "100\nhealthy", "200", "400"])
    ax.set_yticks(range(len(CIRC))); ax.set_yticklabels([n for n, _ in CIRC][::-1] if ylabels else []); ax.set_ylim(-0.6, len(CIRC) - 0.4)
    SUB = ["inhibition onto E lost: E and SOM run high", "VIP up, SOM silenced: inhibition onto E lost", "recurrent excitation lost: whole circuit underpowered"]
    if title is True: ax.set_title("%s (%d networks)\nWhat breaks: %s" % (CN[k], int(m.sum()), SUB[k]), loc="left", color=CC[k])
    elif title: ax.set_title(title, loc="left", color=CC[k])
    ax.set_xlabel("Circuit value, percent of the network's own healthy value")


# ---------------------------------------------------------------- D: PFC contact signature
def panel_signature_small(ax, k, g, ylabels=True):
    """Per-cluster signature panel (grey: other clusters), the bottom row of the mechanism-and-signature draft."""
    o = open_data(); m = o.cl == k; S = np.array([o.GZ[:, o.gk.index(kk)] for _, kk in SIG]); standard_axes(ax)
    for r in range(len(SIG)):
        y = len(SIG) - 1 - r
        ax.scatter(S[r, ~m], y + g.uniform(-0.16, 0.16, (~m).sum()), s=22, color=PAL["rule"], edgecolor="none", zorder=2)
        ax.scatter(S[r, m], y + g.uniform(-0.16, 0.16, m.sum()), s=40, color=CC[k], alpha=0.9, edgecolor="none", zorder=3); ax.plot([np.median(S[r, m])] * 2, [y - 0.28, y + 0.28], color=PAL["ink"], lw=3, zorder=4)
    ax.axvline(0, color=PAL["mute"], lw=1.4, ls="--", zorder=1); ax.set_xlim(-3.2, 3.2); ax.set_yticks(range(len(SIG))); ax.set_yticklabels([n for n, _ in SIG][::-1] if ylabels else []); ax.set_ylim(-0.6, len(SIG) - 0.4)
    SUB2 = ["slow, strongly fluctuating field", "fast (beta, gamma) field, flat", "like gain loss but less gamma (the weakly read cluster)"]
    ax.set_title("PFC contact signature: %s" % SUB2[k], loc="left", color=CC[k]); ax.set_xlabel("PFC field measure, standard units (grey: other clusters)")


def panel_signature_dodged(ax, measures=None, legend=True, ylabel_fs=None):
    """All clusters in one panel, three colours. measures: list of (label, key); None = every key, ordered by PV-loss minus gain-loss."""
    o = open_data(); G = o.G; keys = o.gk; X = np.array(G["noinstruction_values"], float); cl = np.array(G["cluster"]).astype(int)
    Zs = (X - np.nanmean(X, 0)) / np.nanstd(X, 0); standard_axes(ax); g = np.random.RandomState(0)
    if measures is None:
        sep = np.array([np.nanmean(Zs[cl == 0, j]) - np.nanmean(Zs[cl == 1, j]) for j in range(len(keys))]); idx = list(np.argsort(sep)); labs = [keys[j].replace("_", " ") for j in idx]
    else:
        idx = [keys.index(kk) for _, kk in measures][::-1]; labs = [n for n, _ in measures][::-1]
    for r, j in enumerate(idx):
        for k in range(3):
            v = Zs[cl == k, j]; yy = r + (k - 1) * 0.24
            ax.scatter(v, yy + g.uniform(-0.07, 0.07, len(v)), s=34, color=CC[k], alpha=0.75, edgecolor="none", zorder=3)
            ax.plot([np.nanmedian(v)] * 2, [yy - 0.11, yy + 0.11], color=PAL["ink"], lw=2.4, zorder=4)
    ax.axvline(0, color=PAL["rule"], lw=1, zorder=1); ax.set_yticks(range(len(idx))); ax.set_yticklabels(labs); ax.set_ylim(-0.6, len(idx) - 0.4)
    ax.set_xlabel("Measure from the PFC contact (standard units across networks)"); ax.set_xlim(-3.5, 3.5)
    if legend:
        ax.legend(handles=[Line2D([], [], marker="o", linestyle="none", color=CC[k], markersize=10, label=CN[k]) for k in range(3)] + [Line2D([], [], color=PAL["ink"], lw=2.4, label="cluster median")], frameon=False, loc="lower right")


def panel_read_scatter(ax):
    G = open_data().G; cl = np.array(G["cluster"]).astype(int); rd = np.array(G["read_global_noinstruction"]).astype(int); S = np.array(G["scores_global_noinstruction"], float); standard_axes(ax)
    xs = S[:, 0] - S[:, 1]; ys = S[:, 2] - 0.5 * (S[:, 0] + S[:, 1])
    for k in range(3):
        m = cl == k; ok = rd == cl
        ax.scatter(xs[m & ok], ys[m & ok], s=70, color=CC[k], edgecolor=PAL["ink"], linewidth=1.0, zorder=3); ax.scatter(xs[m & ~ok], ys[m & ~ok], s=70, facecolor="white", edgecolor=CC[k], linewidth=2.4, zorder=4)
    ax.set_xlabel("Read score: PV-loss minus gain-loss"); ax.set_ylabel("Read score: E-to-E-loss minus the other two")
    ax.legend(handles=[Line2D([], [], marker="o", linestyle="none", markerfacecolor=PAL["mute"], markeredgecolor=PAL["ink"], markersize=10, label="read = assigned cluster (%d)" % int((rd == cl).sum())),
                       Line2D([], [], marker="o", linestyle="none", markerfacecolor="white", markeredgecolor=PAL["mute"], markeredgewidth=2.4, markersize=10, label="read differs (%d)" % int((rd != cl).sum()))], frameon=False, loc="best")


def panel_read_budget(ax):
    G = open_data().G; bt = np.array(G["budget_trials"], float); bm = np.array(G["budget_median"], float); b5 = np.array(G["budget_p05"], float); b95 = np.array(G["budget_p95"], float); standard_axes(ax)
    ax.fill_between(bt, b5, b95, color=PAL["soft"], zorder=1); ax.plot(bt, bm, color=PAL["ink"], lw=2.6, marker="o", markersize=8, zorder=3); ax.axhline(1 / 3, color=PAL["mute"], lw=1.4, ls="--", zorder=2); ax.text(bt[-1], 1 / 3 + 0.015, "chance", color=PAL["mute"], ha="right")
    ax.set_xscale("log", base=2); ax.set_xticks(bt); ax.set_xticklabels([str(int(b)) for b in bt]); ax.set_xticks([], minor=True); ax.set_ylim(0.25, 1.0); ax.set_xlabel("Trials recorded"); ax.set_ylabel("Balanced accuracy on networks left out")


# ---------------------------------------------------------------- C: break map
def breakmap_compute():
    if "bm" in _C: return _C["bm"]
    o = open_data(); M = SimpleNamespace(); QN, ST, CUR, H, U, TR, ZB = o.QN, o.ST, o.CUR, o.H, o.U, o.TR, o.ZB
    idd = o.idd; beh = np.array([n.startswith("behaviour") for n in QN]); live = (np.abs(ZB).max(0) > 0) & np.isfinite(H).all(0) & ~beh
    X = np.clip(ZB[:, live], -12, 12); X = X - X.mean(0); Uu, Sv, Vt = np.linalg.svd(X, full_matrices=False); SC = Uu * Sv
    fa = o.fa; W = [CUR.index(c) for c in ("w_gain", "w_pv", "w_ee")]; D = TR[:, W, idd] - U[:, [idd]]; rep = np.nanmax(D, 1); lost = H[:, idd] - U[:, idd]
    frac = rep / np.where(lost > 0.2, lost, np.nan); lvl = np.digitize(np.nan_to_num(frac, nan=0.0), [0.25, 0.5, 0.75])
    M.lost, M.lvl, M.SC, M.fa, M.frac = lost, lvl, SC, fa, frac
    M.LC = ["white", mix(PAL["ink"], 0.30), mix(PAL["ink"], 0.62), PAL["ink"]]; M.LN = ["under 25% of lost d returned", "25 to 50%", "50 to 75%", "75% or more"]
    P3 = SC[:, :3] / SC[:, :3].std(0); c0 = [int(np.argmax(P3[:, 0])), int(np.argmin(P3[:, 2])), int(np.argmax(P3[:, 2]))]; cen = P3[c0].copy()
    for _ in range(100):
        lab = np.argmin(((P3[:, None, :] - cen[None]) ** 2).sum(2), 1); new = np.array([P3[lab == k].mean(0) if (lab == k).any() else cen[k] for k in range(3)])
        if np.allclose(new, cen): break
        cen = new
    M.lab = lab; M.FA = ["gain_half", "pv_output_hypo", "pyr_synaptic_gain_loss"]; M.FN = {"gain_half": "MD gain loss", "pv_output_hypo": "PV loss", "pyr_synaptic_gain_loss": "E-to-E loss"}
    M.tab = {k: {M.FN[f]: int(((lab == k) & (fa == f)).sum()) for f in M.FA} for k in range(3)}; M.agree = sum(max(M.tab[k].values()) for k in range(3))
    M.MK = {"gain_half": "o", "pv_output_hypo": "s", "pyr_synaptic_gain_loss": "^"}
    M.CN = ["w_pv", "w_gain", "w_ee"]; M.CCOL = {"w_pv": PAL["MD1"], "w_gain": PAL["pass"], "w_ee": PAL["SOM"]}
    M.CLAB = {"w_pv": "only INHIBITING all of MD (negative current into every MD cell,\nwhole trial; lowers MD2 gain). Model only: an electrode cannot do this",
              "w_gain": "EXCITING all of MD, mostly during the cue\n(raises MD2 firing and so its multiplicative gain on PFC)",
              "w_ee": "EXCITING all of MD, mostly after the cue"}
    Dc = np.stack([TR[:, CUR.index(c), idd] - U[:, idd] for c in M.CN], 1); M.best = np.argmax(Dc, 1)
    M.share = np.clip(np.nan_to_num(frac, nan=0.0), 0, 1); M.okv = np.isfinite(frac)
    x = SC[:, 0]; y = SC[:, 2]; M.x, M.y = x, y; M.gx, M.gy = np.meshgrid(np.linspace(x.min() - 25, x.max() + 25, 300), np.linspace(y.min() - 20, y.max() + 20, 300))
    bx = 0.07 * (x.max() - x.min()); by = 0.09 * (y.max() - y.min())
    Wg = np.exp(-((M.gx[..., None] - x) ** 2 / (2 * bx ** 2) + (M.gy[..., None] - y) ** 2 / (2 * by ** 2))) * M.okv
    M.dens = Wg.sum(2); M.sup = M.dens > 0.12 * M.dens.max()
    votes = np.stack([(Wg * (M.best == k)).sum(2) for k in range(3)], 2); M.winner = votes.argmax(2)
    M.msh = (Wg * M.share).sum(2) / np.maximum(M.dens, 1e-12); M.nohelp = M.sup & (M.msh < 0.10)
    im = np.zeros(M.gx.shape + (4,)); fv = votes ** 3 / np.maximum((votes ** 3).sum(2, keepdims=True), 1e-12)
    for k in range(3): im[..., :3] += fv[..., [k]] * np.array(to_rgb(M.CCOL[M.CN[k]]))
    im[..., 3] = 0.75 * np.clip(M.dens / (0.5 * M.dens.max()), 0, 1) ** 0.8; M.im = im
    _C["bm"] = M; return M


def panel_break_map(ax, marker_s=230):
    from scipy.ndimage import label as cclabel
    M = breakmap_compute(); gx, gy = M.gx, M.gy; standard_axes(ax); ext = (gx.min(), gx.max(), gy.min(), gy.max())
    ax.imshow(M.im, extent=ext, origin="lower", aspect="auto", zorder=0)
    ax.contour(gx, gy, M.winner + 0.0, levels=[0.5, 1.5], colors=[PAL["ink"]], linewidths=1.2, linestyles="--", zorder=1)
    ax.contour(gx, gy, M.sup.astype(float), levels=[0.5], colors=[PAL["ink"]], linewidths=1.0, zorder=1)
    ax.contourf(gx, gy, M.nohelp.astype(float), levels=[0.5, 1.5], colors="none", hatches=["//"], zorder=2)
    for c in ax.collections:
        try: c.set_edgecolor(mix(PAL["ink"], 0.55)); c.set_linewidth(0)
        except Exception: pass
    for i in range(len(M.x)):
        ax.scatter(M.x[i], M.y[i], s=marker_s, marker=M.MK[M.fa[i]], facecolor=M.LC[M.lvl[i]], edgecolor=PAL["ink"], linewidth=1.6, zorder=3 + M.lvl[i])
    ax.plot([35], [28], marker="+", color=PAL["ink"], markersize=22, markeredgewidth=3, zorder=7); ax.text(39, 31, "healthy", color=PAL["ink"], zorder=7)
    cl, ncl = cclabel(M.nohelp); big = int(np.argmax([(cl == j).sum() for j in range(1, ncl + 1)])) + 1; hy, hx = np.nonzero(cl == big)
    ax.text(gx[hy, hx].mean(), 94, "no whole-MD current helps", color=PAL["ink"], ha="center", va="center", zorder=8)
    ax.set_xlim(gx.min(), gx.max()); ax.set_ylim(M.gy.min() - 4, M.gy.max() + 4)
    ax.set_xlabel("Dimension 1: SOM silenced (left)  <  healthy near +35  <  SOM and E overdriven (right)"); ax.set_ylabel("Dimension 3: MD gain wrong (down)  <  healthy near +28  <  recurrent excitation lost (up)")


def breakmap_handles(plain=False):
    M = breakmap_compute(); rep_ = (lambda s: s.replace("lost d", "lost performance")) if plain else (lambda s: s)
    h = [Line2D([], [], marker=M.MK[f], linestyle="none", markerfacecolor="white", markeredgecolor=PAL["ink"], markersize=13, label="imposed fault: " + M.FN[f]) for f in M.FA]
    h += [Line2D([], [], marker="o", linestyle="none", markerfacecolor=M.LC[j], markeredgecolor=PAL["ink"], markersize=13, label=rep_("best whole-MD current returns " + M.LN[j].replace(" of lost d returned", " of lost d"))) for j in range(4)]
    h += [Patch(facecolor=M.CCOL[c], alpha=0.75, edgecolor="none", label="region helped by " + M.CLAB[c]) for c in M.CN]
    h += [Patch(facecolor="white", edgecolor=mix(PAL["ink"], 0.55), hatch="//", label="mean share returned under 10%")]
    return h


# ---------------------------------------------------------------- treatment story pieces and E: choice rules
def treatment_setup():
    if "ts" in _C: return _C["ts"]
    o = open_data(); t = SimpleNamespace(); CUR, ST = o.CUR, o.ST; cl = o.cl
    t.FA = ["pv_output_hypo", "gain_half", "pyr_synaptic_gain_loss"]; t.fl = np.array([t.FA.index(f) for f in o.fa]); t.D = o.TR[:, :, o.idd] - o.U[:, [o.idd]]
    beh = np.array([n.startswith("behaviour") for n in o.QN]); live = (np.abs(o.ZB).max(0) > 0) & np.isfinite(o.H).all(0) & ~beh; t.X = np.clip(o.ZB[:, live], -12, 12)
    t.W = [CUR.index(c) for c in ("w_gain", "w_pv", "w_ee")]; t.A6 = list(range(6))
    t.PL = {"p_gain": "gain-cell current", "p_pv": "PV-route current", "p_ee": "E-to-E-route current", "w_gain": "gain current", "w_pv": "PV current", "w_ee": "E-to-E current"}
    t.matched_split = [CUR[int(np.nanargmax(np.nanmean(t.D[cl == k][:, :3], 0)))] for k in range(3)]; t.matched_whole = [CUR[t.W[int(np.nanargmax(np.nanmean(t.D[cl == k][:, t.W], 0)))]] for k in range(3)]
    t.mism = ["p_gain", "p_pv", "p_pv"]; t.ex = []
    for k in range(3):
        m = np.flatnonzero(cl == k); med = np.median(t.X[m], 0); t.ex.append(int(m[np.argmin(((t.X[m] - med) ** 2).sum(1))]))
    def choose(groups, cols):
        a = np.full(len(ST), np.nan)
        for u in np.unique(o.net):
            te = o.net == u; tr = ~te
            for s in np.flatnonzero(te):
                mm = tr & (groups == groups[s]) if groups is not None else tr
                a[s] = t.D[s, cols[int(np.nanargmax(np.nanmean(t.D[mm][:, cols], 0)))]]
        return a
    t.R = {nm: dict(one=choose(None, cols), label=choose(t.fl, cols), read=choose(o.rd, cols)) for nm, cols in (("whole-MD", t.W), ("all six", t.A6))}
    _C["ts"] = t; return t


def boot(d):
    o = open_data(); g = np.random.RandomState(0); nets = np.unique(o.net); bs = []
    for _ in range(2000):
        ii = np.concatenate([np.flatnonzero(o.net == n) for n in g.choice(nets, len(nets))]); bs.append(np.nanmean(d[ii]))
    return np.nanmean(d), np.percentile(bs, 2.5), np.percentile(bs, 97.5)


def panel_example(a, k, ylabels=True):
    o = open_data(); t = treatment_setup(); s = t.ex[k]; standard_axes(a); CUR, QN, H, U, TR = o.CUR, o.QN, o.H, o.U, o.TR
    MK = treatment_markers()
    def pct(row_h, row_x, base): return 100 * np.mean([abs(row_x[QN.index(base + " | " + i)]) for i in ("look", "listen")]) / np.mean([abs(row_h[QN.index(base + " | " + i)]) for i in ("look", "listen")])
    acc = lambda row, q: row[QN.index("behaviour: accuracy | " + q)]
    rows = CIRC + [("look accuracy", None), ("listen accuracy", None)]
    for r, (lab, base) in enumerate(rows):
        y = len(rows) - 1 - r
        if base is None:
            q = lab.split()[0]; vals = dict(untreated=100 * acc(U[s], q) / acc(H[s], q), whole=100 * acc(TR[s, CUR.index(t.matched_whole[k])], q) / acc(H[s], q), split=100 * acc(TR[s, CUR.index(t.matched_split[k])], q) / acc(H[s], q), wrong=100 * acc(TR[s, CUR.index(t.mism[k])], q) / acc(H[s], q))
        else:
            vals = dict(untreated=pct(H[s], U[s], base), whole=pct(H[s], TR[s, CUR.index(t.matched_whole[k])], base), split=pct(H[s], TR[s, CUR.index(t.matched_split[k])], base), wrong=pct(H[s], TR[s, CUR.index(t.mism[k])], base))
        a.plot([min(vals.values()), max(vals.values())], [y, y], color=PAL["rule"], lw=1.2, zorder=1)
        for j, (kk, v) in enumerate(vals.items()): a.scatter(np.clip(v, 12.5, 800), y + (j - 1.5) * 0.09, s=110, linewidth=1.6, zorder=3, **MK[kk])
    a.axhline(1.5, color=PAL["rule"], lw=1); a.axvline(100, color=PAL["mute"], lw=1.4, ls="--", zorder=0); a.set_xscale("log", base=2); a.set_xlim(12.5, 800); a.set_xticks([25, 50, 100, 200, 400]); a.set_xticklabels(["25", "50", "100\nhealthy", "200", "400"])
    a.set_yticks(range(len(rows))); a.set_yticklabels([n for n, _ in rows][::-1] if ylabels else []); a.set_ylim(-0.6, len(rows) - 0.4); a.set_xlabel("Percent of this network's healthy value")


def treatment_markers():
    return dict(untreated=dict(marker="o", facecolor="white", edgecolor=PAL["ink"]), whole=dict(marker="s", facecolor=PAL["mute"], edgecolor=PAL["ink"]), split=dict(marker="D", facecolor=PAL["ink"], edgecolor=PAL["ink"]), wrong=dict(marker="X", facecolor=PAL["accent"], edgecolor=PAL["accent"]))


def panel_cluster_repair(b, k, ylabels=True):
    o = open_data(); t = treatment_setup(); standard_axes(b); m = o.cl == k; g = np.random.RandomState(k); order = ["p_pv", "p_gain", "p_ee", "w_pv", "w_gain", "w_ee"]
    for r, c in enumerate(order):
        v = t.D[m, o.CUR.index(c)] / o.lost[m]; y = len(order) - 1 - r
        b.scatter(np.clip(v, -1.5, 1.2), y + g.uniform(-0.15, 0.15, m.sum()), s=30, color=CC[k] if c in (t.matched_split[k], t.matched_whole[k]) else PAL["rule"], edgecolor="none", zorder=3); b.plot([np.nanmedian(v)] * 2, [y - 0.3, y + 0.3], color=PAL["ink"], lw=3, zorder=4)
    b.axvline(0, color=PAL["mute"], lw=1.4, ls="--"); b.set_xlim(-1.55, 1.25); b.set_yticks(range(len(order))); b.set_yticklabels([("whole MD: " if c.startswith("w") else "split MD: ") + t.PL[c] for c in order][::-1] if ylabels else []); b.set_ylim(-0.6, len(order) - 0.4)
    b.set_xlabel("Share of lost d returned, all %d networks (colour: the cluster's best currents)" % int(m.sum()))


def panel_choice(ax, final=False, legend=False):
    """Rules on networks left out. Rows: whole-MD currents (device) then all six (split-MD included: mechanism only)."""
    o = open_data(); t = treatment_setup(); g = np.random.RandomState(9); rows = []; standard_axes(ax)
    for nm in ("whole-MD", "all six"):
        for key, lab in (("one", "one current for everyone"), ("label", "chosen from the fault label"), ("read", "chosen from the PFC contact read")):
            if final: txt = ("whole-MD currents: " if nm == "whole-MD" else "all six currents (mechanism only): ") + lab
            else: txt = "%s, %s" % (nm, lab)
            rows.append((txt, t.R[nm][key] / o.lost))
    for r, (lab, v) in enumerate(rows):
        y = len(rows) - 1 - r
        ax.scatter(np.clip(v, -1.5, 1.2), y + g.uniform(-0.17, 0.17, len(v)), s=28, color=[CC[i] for i in o.cl], alpha=0.85, edgecolor="none", zorder=3); ax.plot([np.nanmean(v)] * 2, [y - 0.32, y + 0.32], color=PAL["ink"], lw=3.2, zorder=4)
    ax.axhline(2.5, color=PAL["rule"], lw=1); ax.axvline(0, color=PAL["mute"], lw=1.4, ls="--"); ax.set_xlim(-1.55, 1.25); ax.set_yticks(range(len(rows))); ax.set_yticklabels([r_[0] for r_ in rows][::-1]); ax.set_ylim(-0.6, len(rows) - 0.4)
    if final: ax.set_xlabel("Share of lost performance returned, networks left out (black line: mean; points beyond the axis are drawn at its edge)")
    else: ax.set_xlabel("Share of lost d returned on networks left out (black line: mean; colour: cluster)")
    if legend:
        ax.legend(handles=[Line2D([], [], marker="o", linestyle="none", color=CC[k], markersize=10, label=CN[k]) for k in range(3)] + [Line2D([], [], color=PAL["ink"], lw=3.2, label="mean")], frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=4)
