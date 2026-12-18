# Fig 3 consolidated draft (hub 5333d02c, task FIG3_CONSOLIDATED_20261113). All panel drawing lives in fig3_panels_20261113.py (shared with the five earlier 13 Nov drafts).
# A one network two breaks (s456) | B what breaks per cluster | C break map | D PFC-contact signature + read accuracy | E choosing the stimulation on networks left out
# F RESERVED (triangle mixture, not scored): the empty cell to the right of D (row 4, column 3) is left free; add it there in the next version. Nothing is drawn for it.
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
PAPER = os.path.join(REPO, "paper_workspace")
COLLECTION = os.path.join(REPO, "spiking-model-pfc-md-nov-2025", "scripts", "+++m_l_gating_reference",
                          "figures", "figure_3_panel_collection", "")
DENSE_VERSION = "v33"
INSET_PT = 8.5  # The montage scales both plots down when they share one column.

def _to_all_versions(png):
    import shutil
    dst = os.path.join(os.path.dirname(png), "FIG_03_consolidated_ALL_VERSIONS"); os.makedirs(dst, exist_ok=True)
    for e in (".png", ".pdf", ".json"):
        if os.path.exists(png[:-4] + e): shutil.copy2(png[:-4] + e, dst)

K_, G_, P_, R_, S_ = "#111111", "#2e7d32", "#1f5aa6", "#c99700", "#e66100"   # intact, MD gain, PV, recurrent, stimulation

def set_panel_type(plt):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7, "axes.titlesize": 7.5, "axes.titleweight": "bold", "axes.labelsize": 7,
                         "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.5, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.linewidth": 0.7, "xtick.major.width": 0.7, "ytick.major.width": 0.7, "pdf.fonttype": 42})


def pulse_levels(source, seeds, faults):
    """Matched off/on levels during the 600-ms delay, in the recorded units."""
    import numpy as np
    measures = ("md2_hz", "gain", "recurrence")
    return np.asarray([[[[source[f"{s}|{f}|{arm}"]["values"][k] for k in measures]
                        for arm in ("off", "q50")] for f in faults] for s in seeds])


def pulse_dumbbells(ax, pairs, marks, colors, fmt, size, label_size, pad):
    for y, (values, mark, color) in enumerate(zip(pairs[::-1], marks[::-1], colors[::-1])):
        off, on = values
        ax.plot([off, on], [y, y], color=color, lw=max(1.0, size/3.4), solid_capstyle="butt")
        for value, face, offset, side in ((off,"white",-pad,"right"), (on,color,pad,"left")):
            ax.plot(value,y,marker=mark,ms=size,mfc=face,mec=color,mew=.9)
            ax.annotate(format(value,fmt),(value,y),xytext=(offset,0),textcoords="offset points",
                        ha=side,va="center",fontsize=label_size,color=color,weight="bold")


def paired_dose_panel(plt, receipt, size):
    """Plot both scores from the same fixed-dose trials."""
    from io import BytesIO
    import numpy as np
    from PIL import Image

    dpi = 240
    fig, axes = plt.subplots(2, 1, sharex=True, figsize=tuple(pixels / dpi for pixels in size))
    fig.subplots_adjust(left=.19, right=.985, top=.79, bottom=.17, hspace=.2)
    dose = [.5, 1, 2, 3]
    negative = [f"inh_x{x}" for x in reversed(dose)]
    cue = [f"exc_cue_x{x}" for x in dose]
    common_x = [-3, -2, -1, -.5, 0, *dose]
    common_arms = [*negative, "untreated", *cue]
    curves = [
        ("PV", common_x, common_arms, P_, "-", "PV loss (18)"),
        ("EE", common_x, common_arms, R_, "-", "Recurrent loss (21)"),
        ("EE", [0, *dose], ["untreated", *[f"exc_late_x{x}" for x in dose]], R_, "--", "Recurrent, response"),
    ]
    for ax, metric, label in zip(axes, ("delta_accuracy_pp", "delta_d"), ("Δ accuracy (pp)", "Δ rule d′")):
        ax.axhline(0, color="#666666", lw=1)
        ax.axvspan(-3.2, 0, color="#eef2f8", zorder=0)
        for fault, x, arms, color, linestyle, name in curves:
            values = [[row[metric] for row in receipt["rows"]
                       if row["fault"] == fault and row["display_label"] == arm] for arm in arms]
            quartiles = np.quantile(values, [.25, .5, .75], axis=1)
            ax.fill_between(x, quartiles[0], quartiles[2], color=color, alpha=.14, linewidth=0)
            ax.plot(x, quartiles[1], marker="o", ms=8, lw=3, color=color, ls=linestyle, label=name)
        ax.set_xlim(-3.2, 3.2)
        ax.set_ylabel(label, fontsize=23)
        ax.tick_params(labelsize=23, length=5)
    axes[0].legend(loc="lower left", bbox_to_anchor=(0, 1.01), frameon=False, fontsize=22, handlelength=2.2)
    axes[1].set_xticks(common_x, ["−3", "−2", "−1", "−½", "0", "½", "1", "2", "3"])
    axes[1].set_xlabel("MD current (× reference)\n− model-only inhibition     + cue excitation", fontsize=24)
    buf = BytesIO()
    fig.savefig(buf, dpi=dpi, facecolor="white")
    plt.close(fig)
    return Image.open(buf).convert("RGB")

def fine_cue_panel(pf, pth, gain_only=False, intact_dprime=None, standard=False, lean=False, dense=False):
    # standard (26 Nov 2026, paper-1 polish): fixed 515 pt width so the assembled figure prints these sizes exactly
    TP = dict(tick=7, label=8, legend=7, name=8) if standard else dict(tick=8.5, label=8.5, legend=8.3, name=8.5)
    import json
    import matplotlib.pyplot as plt
    cohs = list(pf["coherences"]); xs4 = [100 * float(c) for c in cohs]
    PANS = [("gain_half", "MD gain \u2193", G_), ("pv_output_hypo", "PV inhib. \u2193", P_),
            ("pyr_synaptic_gain_loss", "Recurrent exc. \u2193", R_), ("intact", "Intact", K_)]
    if gain_only:
        f4, (accuracy_axis, discrimination_axis) = plt.subplots(1, 2, figsize=(515 / 72, {"balanced": 1.6}.get(dense, 2.0) if dense else 2.76) if standard else (7.6, 2.65), sharex=True)
        f4.subplots_adjust(**(dict(left=.09, right=.984, bottom=.27, top=.96, wspace=.27) if dense == "balanced" else
                              dict(left=.09, right=.984, bottom=.22, top=.97, wspace=.27) if dense else
                              dict(left=.09, right=.984, bottom=.16, top=.963, wspace=.27) if standard else dict(wspace=0.27)))
        A4, D4, PANS = (accuracy_axis,), (discrimination_axis,), PANS[:1]
    else:
        f4, (A4, D4) = plt.subplots(2, 4, figsize=(10.0, 3.0), sharex=True, sharey="row",
                                   gridspec_kw={"height_ratios": [2.0, 1.08]})
        f4.subplots_adjust(wspace=0.15, hspace=0.12)

    def band(ax_, rows_, col_, ls_, lab_, measure="pct_correct"):
        md_, lo_, hi_ = ([row[measure][key] for row in rows_] for key in ("median", "q25", "q75"))
        ax_.fill_between(xs4, lo_, hi_, color=col_, alpha=0.13, lw=0); ax_.plot(xs4, md_, color=col_, ls=ls_, marker="o", ms=2.2, lw=1.2, label=lab_)
    measurements = {}
    for ax_, dx, (fk, lab, col) in zip(A4, D4, PANS):
        if fk == "intact":
            ia = pf["intact_all25"]; tk = [k_ for k_ in ia[cohs[0]] if k_.startswith("treated")][0]
            untreated, treated = [ia[c]["untreated"] for c in cohs], [ia[c][tk] for c in cohs]
            n = ia[cohs[0]]["untreated"]["n"]
            measurements["intact"] = {"untreated": [ia[c]["untreated"]["pct_correct"]["median"] for c in cohs], "treated": [ia[c][tk]["pct_correct"]["median"] for c in cohs]}
        else:
            fd = pf["per_fault"][fk]; pc_ = fd["per_coherence"]
            n = fd["n_networks"]
            ax_.plot(xs4, [pc_[c]["intact_untreated_same_networks"]["median"] for c in cohs], color=K_, ls="--", lw=1.0, label="Intact" if lean else "Intact, no current")
            untreated, treated = [pc_[c]["untreated"] for c in cohs], [pc_[c]["treated"] for c in cohs]
            mv = fd["moves_toward_intact"]
            measurements[fk] = {"untreated": [pc_[c]["untreated"]["pct_correct"]["median"] for c in cohs], "treated": [pc_[c]["treated"]["pct_correct"]["median"] for c in cohs], "toward_intact": [mv["n_curves_move_toward_intact"], mv["of"]]}
        untreated_label = "Intact" if fk == "intact" else "Lesion"
        for plot, measure in ((ax_, "pct_correct"), (dx, "d")):
            band(plot, untreated, col, "--" if fk == "intact" else "-", untreated_label, measure)
            band(plot, treated, S_, "-", "Lesion + 130 Hz MD input" if lean else "130 Hz, cue-weighted\nDirect MD input (model)" if gain_only else "MD pulses*", measure)
            plot.tick_params(labelsize=TP["tick"])
        dx.axhline(0, color="#aaaaaa", lw=0.6, zorder=0)
        measurements[fk]["d_untreated"] = [row["d"]["median"] for row in untreated]
        measurements[fk]["d_treated"] = [row["d"]["median"] for row in treated]
        if gain_only:
            dx.plot(xs4, intact_dprime, color=K_, ls="--", lw=1.0)
            measurements[fk]["d_intact"] = intact_dprime
        ax_.text(0.03, 0.985, f"{'MD gain loss' if lean else lab} (n = {n})", transform=ax_.transAxes,
                 va="top", fontsize=TP["name"], color=col, fontweight="bold")
        ax_.set_xticks([50, 60, 70, 80, 90]); ax_.set_ylim(43, 120); ax_.set_yticks([50, 60, 70, 80, 90, 100])
        dx.set_xlabel("Cue congruence (%)" if gain_only else "Cue coherence (%)", fontsize=TP["label"])
    A4[0].set_ylabel("Accuracy (%)", fontsize=TP["label"])
    D4[0].set_ylabel("Rule d′", fontsize=TP["label"])
    if gain_only:
        A4[0].set_xlabel("Cue congruence (%)", fontsize=TP["label"])
        A4[0].set_ylim(45, 105)
    for ax_ in ((A4[0],) if gain_only else (A4[0], A4[3])):
        ax_.legend(frameon=False, loc="lower right", fontsize=TP["legend"], handlelength=1.1, labelspacing=0.2)
    f4.savefig(pth, dpi=600, **({} if standard else {"bbox_inches": "tight"})); print("panel", pth)
    plt.close(f4)
    with open(pth[:-4] + ".json", "w", encoding="utf-8") as sidecar:
        json.dump(measurements, sidecar, indent=1)

def draw_recurrent_pathway_panel(Image, ImageDraw, ImageFont, evidence, clamp, width, margin, regular_font, bold_font, repair=False, text_px=None):
    import json

    with open(evidence("FIG3_MATCHED_RECURRENT_EI_20261123.json"), encoding="utf-8") as handle:
        cue = {row["fault"]: row for row in json.load(handle)["postfilter_summary"]
               if row["family"] == "full_seq1" and row["epoch"] == "cue"}
    states = (
        ("G", "gain_half", "MD gain loss", G_, "Weaker recurrent excitation", "Excite MD → gain rises"),
        ("PV", "pv_output_hypo", "PV output loss", P_, "Excess pyramidal excitation", "Inhibit MD → excitation falls*"),
        ("EE", "pyr_synaptic_gain_loss", "Recurrent excitation loss", R_, "Weak recurrence; gain preserved", "Shared current → small change"),
    )
    with open(evidence("PV10_RESPONDER_HOLDS_RAW_INDEPENDENT_C1_20261115.json"), encoding="utf-8") as handle:
        pv_hold = json.load(handle)["A"]
    gain_responders = clamp[clamp["clear_benefit"]]
    recurrent_swap = {
        "source": "21_HUB_CLAUDE_CHANNEL.md#codex_recurrent_exact_waveform_swap_20261124",
        "source_block_sha256": "2d474073edc62b40978be93078fdf1588cd846f39f1aa4906ec53f6aef85321c",
        "networks": 16,
        "fitted_minus_swapped_dprime": 1.764,
        "paired_95ci": [0.807, 2.875],
        "both_held_dprime_gap": 0.0,
        "networks_with_zero_gap": 16,
    }
    pathway = {
        "G": (int(gain_responders["freeze_removes_benefit"].sum()), len(gain_responders)),
        "PV": (pv_hold["removes"], pv_hold["n"]),
        "EE": recurrent_swap,
    }
    note = Image.new("RGB", (width - 2 * margin, 875), "white")
    pen = ImageDraw.Draw(note)
    regular = ImageFont.truetype(regular_font, text_px["regular"] if text_px else (78 if repair else 72))
    bold = ImageFont.truetype(bold_font, text_px["bold"] if text_px else 78)
    name_font = ImageFont.truetype(bold_font, text_px["name"]) if text_px else bold   # text_px: 26 Nov 2026 paper-1 polish
    for i, (fault, key, label, color, deficit, effect) in enumerate(states):
        x = 18 + i * (note.width // 3)
        before, after = cue[fault]["median_within_network_normalised"][1:]
        pen.text((x, 12), label, fill=color, font=name_font)
        pen.text((x, 102), deficit, fill=K_, font=regular)
        if repair and fault == "EE":
            pen.text((x, 192), "Trial-clocked MD1 / MD2 current*", fill=K_, font=regular)
            pen.text((x, 397), "Same input, different allocation", fill=K_, font=regular)
            continue
        pen.text((x, 192), effect, fill=K_, font=regular)
        start_x = x + 35
        span = note.width // 3 - 160
        y = 339
        point_x = lambda value: round(start_x + value * span / 1.4)
        healthy_x = point_x(1.0)
        pen.line((start_x, y, start_x + span, y), fill="#dddddd", width=5)
        pen.line((healthy_x, y - 38, healthy_x, y + 38), fill="#777777", width=6)
        for value, fill, offset in ((before, "white", -11), (after, color, 11)):
            center = point_x(value)
            pen.ellipse((center - 13, y + offset - 13, center + 13, y + offset + 13),
                        fill=fill, outline=color, width=5)
        pen.text((x, 397), f"{before:.2f} → {after:.2f}", fill=color, font=bold)
    key = "Cue recurrent excitation ÷ inhibition" if repair else "Cue excitation ÷ inhibition"
    model_key = "*Direct model input" if repair else "*Model-only input"
    pen.text((18, 491), key + "  ·  Intact = 1  ·  ○ Off   ● On  ·  " + model_key, fill=K_, font=regular)
    pen.line((18, 594, note.width - 18, 594), fill="#d5d5d5", width=4)
    for i, (fault, _, _, color, _, _) in enumerate(states):
        x = 18 + i * (note.width // 3)
        if fault == "EE":
            route = "Fitted vs. swapped MD1 / MD2 inputs*" if repair else "Swap fitted MD1 / MD2 inputs*"
            result = f"Fitted advantage: +{recurrent_swap['fitted_minus_swapped_dprime']:.2f} d′"
            scope = f"Hold gain + MD input: gap 0 ({recurrent_swap['networks_with_zero_gap']}/{recurrent_swap['networks']})"
        else:
            removed, responders = pathway[fault]
            route = "Hold gain at untreated level" if repair else "Hold MD gain at untreated level*"
            result = "≥½ of d′ benefit lost"
            scope = f"{removed}/{responders} selected responders" if repair else f"{removed}/{responders} treatment responders"
        for y, text, font, ink in ((615, route, regular, K_), (695, result, bold, color),
                                   (786, scope, regular, K_)):
            width = note.width // 3 - 65
            if pen.textlength(text, font=font) > width:
                raise ValueError(f"Panel F label exceeds its column: {text}")
            pen.text((x, y), text, fill=ink, font=font)
    return note, states, cue, pathway


def compensation_plot(Image, values, width, mode):
    """Existing paired treatment estimates, with one owner for points and zero-based bars."""
    import matplotlib.pyplot as plt
    from io import BytesIO
    from matplotlib.patches import Patch
    number = lambda t: float(t.replace("−", "-"))
    names = {"Reduced MD gain": "MD gain loss", "Reduced PV output": "PV output loss",
             "Reduced recurrent excitation": "Recurrent excitation loss"}
    px_per_pt = 10.135
    if mode == "absolute":
        fig, axes = plt.subplots(1, 4, figsize=(width / px_per_pt / 72, 1.75), sharey=True)
        fig.subplots_adjust(left=.065, right=.995, top=.74, bottom=.27, wspace=.22)
        titles = ("Gain loss\nWhole MD excitation", "PV loss\nModel-only MD inhibition",
                  "Recurrent loss\nWhole MD, timed", "Recurrent loss\nMD1 inhibition")
        for i, (ax, row, title) in enumerate(zip(axes, values, titles)):
            for x, state in enumerate(("lesion", "intact")):
                for offset, arm, face in ((-.18, "off", "#dddddd"), (.18, "on", row["color"])):
                    med, low, high = row["absolute"][f"{state}_{arm}"]
                    if not 0 <= low <= med <= high <= 100:
                        raise ValueError(f"Invalid accuracy interval: {row['fault']}, {state}, {arm}")
                    ax.bar(x + offset, med, width=.32, color=face, edgecolor="#444444", linewidth=.45,
                           yerr=[[med-low], [high-med]], error_kw=dict(ecolor="#222222", lw=.65, capsize=1.5))
            ax.set_title(title, fontsize=7, weight="bold", pad=6)
            ax.plot(.04, 1.30, marker=("s", "o", "^", "^")[i], ms=4, color=row["color"],
                    transform=ax.transAxes, clip_on=False)
            ax.set_xticks((0, 1), ("Lesion", "Intact"), fontsize=7)
            ax.set_ylim(0, 105); ax.set_yticks((0, 25, 50, 75, 100))
            ax.set_xlim(-.6, 1.6); ax.tick_params(labelsize=7, length=2)
            ax.spines[["top", "right"]].set_visible(False)
        axes[0].set_ylabel("Correct choices (%)", fontsize=8)
        fig.legend(handles=[Patch(facecolor="#dddddd", edgecolor="#444444", label="No input"),
                            Patch(facecolor="none", edgecolor="none", label="Fault color = with input")],
                   loc="lower center", bbox_to_anchor=(.53, -.015), ncol=2, frameon=False, fontsize=7)
        buffer = BytesIO(); fig.savefig(buffer, format="png", dpi=72 * px_per_pt); plt.close(fig)
        return Image.open(buffer).convert("RGB")
    tall = mode == "balanced"
    compact = mode in ("compact", "bars")
    fig, ax = plt.subplots(figsize=(width / px_per_pt / 72, 1.25 if compact else 2.3 if tall else 2.05))
    fig.subplots_adjust(**(dict(left=.33, right=.985, top=.97, bottom=.33) if compact else
                           dict(left=.40, right=.89, top=.97, bottom=.21 if tall else .24)))
    for i, row in enumerate(values):
        y = len(values) - 1 - i
        for state, off, face in (("lesion", .13, row["color"]), ("intact", -.13, "white")):
            med, low, high = (number(t) for t in row[state])
            if not low <= med <= high:
                raise ValueError(f"Invalid interval for {row['fault']}, {state}")
            if mode == "bars":
                ax.barh(y + off, med, height=.23, left=0, color=face, edgecolor=row["color"], linewidth=.8)
            marker = ("s", "o", "^", "^")[i] if mode == "bars" else "o"
            ax.errorbar(med, y + off, xerr=[[med - low], [high - med]], fmt=marker,
                        ms=3 if mode == "bars" else 4.4, mfc=face, mec=row["color"],
                        color=row["color"], elinewidth=.85 if mode == "bars" else 1.1,
                        capsize=1.5 if mode == "bars" else 0)
        if not compact:
            ax.text(1.01, y, f"n = {row['n_lesion']}, {row['n_intact']}", va="center", fontsize=7, color="#555555",
                    transform=ax.get_yaxis_transform())
    ax.axvline(0, color="#7f7f7f", lw=.65, ls="--", zorder=0)
    ax.set_yticks(range(len(values)))
    if compact:   # one line per row: lesion, where the input goes, networks (lesion, intact); the input form goes to the caption
        ax.set_yticklabels([f"{names[r['fault']]}, {'whole MD' if r['input'].startswith('Whole MD') else 'MD1'} "
                            f"(n = {r['n_lesion']}, {r['n_intact']})" for r in reversed(values)], fontsize=7)
    else:
        ax.set_yticklabels([f"{names[r['fault']]}\n{r['input']}" for r in reversed(values)], fontsize=7)
    for tick, r in zip(ax.get_yticklabels(), reversed(values)):
        tick.set_color(r["color"])
    ax.set_ylim(-.6, len(values) - .4)
    ax.set_xlabel("Δ rule d′ against no input" if compact else "Δ rule d′ against no input (median, 95% interval)", fontsize=8)
    ax.tick_params(axis="x", labelsize=7)
    ax.tick_params(axis="y", length=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    handles = ([Patch(facecolor="#555555", edgecolor="#555555", label="Lesion"),
                Patch(facecolor="white", edgecolor="#555555", label="Intact")] if mode == "bars" else
               [plt.Line2D([], [], ls="", marker="o", ms=4.4, mfc="#444444", mec="#444444", label="Lesion"),
                plt.Line2D([], [], ls="", marker="o", ms=4.4, mfc="white", mec="#444444", label="Intact")])
    ax.legend(handles=handles,
              frameon=False, fontsize=7, loc="upper right" if compact else "lower right", handletextpad=.2,
              ncol=2 if compact else 1, columnspacing=.8)
    buffer = BytesIO(); fig.savefig(buffer, format="png", dpi=72 * px_per_pt); plt.close(fig)
    plot = Image.open(buffer).convert("RGB")
    if abs(plot.width - width) > 2:
        raise ValueError(f"Plot width {plot.width} differs from the panel width {width}")
    return plot


def append_compensation_estimates(pathway, claims, Image, ImageDraw, ImageFont, regular_font, bold_font, text_px=None, as_plot=False, plot_only=False,
                                  md1_full=None):
    """Append the four recounted comparisons to the existing pathway panel."""
    import re

    leading, section = claims.split('<a id="sage-md-access-predictions"></a>', 1)
    table = section.split("| Fault | Whole MD |", 1)[1].splitlines()[2:5]
    rows = {parts[1].strip(): parts[2:5]
            for line in table
            for parts in [line.split("|")]}
    comparisons = (
        ("Reduced MD gain", 0, "Whole MD: fixed cue-weighted excitation", G_),
        ("Reduced PV output", 0, "Whole MD: calibrated inhibitory conductance", P_),
        ("Reduced recurrent excitation", 0, "Whole MD: transferred timing, own fitted dose", R_),
        ("Reduced recurrent excitation", 1, "MD1: steady model-only lowering", R_),
    )
    estimate = r"([+−]?\d+\.\d+) \[([+−]?\d+\.\d+), ([+−]?\d+\.\d+)\]"
    values = []
    for fault, access, form, color in comparisons:
        cell = rows[fault][access].strip()
        effects = re.findall(estimate, cell)
        cohorts = re.findall(r"n=(\d+)", cell)
        source = re.search(r"\((21_HUB_CLAUDE_CHANNEL\.md#codex_inbox_ack_[a-z0-9_]+)\)", cell)
        if len(effects) != 2 or len(cohorts) not in (1, 2) or source is None:
            raise ValueError(f"Unrecognized recounted comparison in {fault}: {cell}")
        if len(cohorts) == 1:
            if "each" not in cell:
                raise ValueError(f"Unclear sample sizes in {fault}: {cell}")
            cohorts *= 2
        values.append({"fault": fault, "input": form, "color": color, "source": source[1],
                       "lesion": effects[0], "intact": effects[1],
                       "n_lesion": int(cohorts[0]), "n_intact": int(cohorts[1])})

    if md1_full is not None:
        # 26 Nov 2026 (CODEX_L4_D5_FULL_COHORT_RESULT_20261126, recount CODEX_RECOUNT_D5_C31_EXTENSION_20261126): the MD1 row for recurrent loss
        # is drawn from all 21 eligible networks. The file's 16-network block must equal the snapshot row first, so only the cohort changes.
        fmt = lambda v: ("%+.3f" % v).replace("-", "−")
        row = values[3]
        assert row["fault"] == "Reduced recurrent excitation" and row["input"].startswith("MD1"), row
        old = md1_full["original_16"]["median_and_percentile95"]
        for state, key in (("lesion", "lesion_treated_minus_untreated"), ("intact", "intact_treated_minus_untreated")):
            printed = [float(t.replace("−", "-")) for t in row[state]]
            if not all(abs(a - b) < 6e-4 for a, b in zip(printed, old[key]["d"])) or row["n_" + state] != md1_full["original_16"]["n"]:
                raise ValueError(f"16-network MD1 values differ from the printed row: {printed} vs {old[key]['d']}")
        new = md1_full["primary_matched_21"]
        row.update(lesion=tuple(fmt(v) for v in new["median_and_percentile95"]["lesion_treated_minus_untreated"]["d"]),
                   intact=tuple(fmt(v) for v in new["median_and_percentile95"]["intact_treated_minus_untreated"]["d"]),
                   n_lesion=new["n"], n_intact=new["n"], source="D5_RESULTS.json primary_matched_21")
    pv_decision = leading.rsplit("**Weak PV output.**", 1)[1].split("**Weak recurrent", 1)[0]
    accuracy = re.findall(
        r"([+−]\d+\.\d+) (?:balanced )?points \[([+−]?\d+\.\d+), ([+−]?\d+\.\d+)\]",
        pv_decision,
    )
    if len(accuracy) != 2 or not accuracy[0][0].startswith("+") or not accuracy[1][0].startswith("−"):
        raise ValueError("Missing the paired C40 balanced accuracy estimates in the claim register")

    if as_plot:
        plot = compensation_plot(Image, values, pathway.width, plot_only)
        if plot_only:   # dense form: the E/I and hold-test text above the plot moves to the Results text
            return plot, values, dict(zip(("lesion", "intact"), accuracy))
        gap = 40
        panel = Image.new("RGB", (pathway.width, pathway.height + gap + plot.height), "white")
        panel.paste(pathway, (0, 0))
        ImageDraw.Draw(panel).line((18, pathway.height + 20, panel.width - 20, pathway.height + 20), fill="#d5d5d5", width=5)
        panel.paste(plot, (0, pathway.height + gap))
        return panel, values, dict(zip(("lesion", "intact"), accuracy))

    height = pathway.height
    panel = Image.new("RGB", (pathway.width, height + 975), "white")
    panel.paste(pathway, (0, 0))
    pen = ImageDraw.Draw(panel)
    regular = ImageFont.truetype(regular_font, text_px["regular"] if text_px else 76)
    bold = ImageFont.truetype(bold_font, text_px["bold"] if text_px else 80)
    columns = (18, 2715, 3990, panel.width - 20)

    def label(col, y, text, font=regular, ink=K_):
        if pen.textlength(text, font=font) > columns[col + 1] - columns[col] - 28:
            raise ValueError(f"Behavioral comparison label exceeds its column: {text}")
        pen.text((columns[col], height + y), text, fill=ink, font=font)

    pen.line((18, height + 42, panel.width - 20, height + 42), fill="#d5d5d5", width=5)
    label(0, 67, "Change in rule discrimination (d′) vs. no input", bold)
    label(1, 67, "Lesion", bold)
    label(2, 67, "Intact", bold)
    for i, row in enumerate(values):
        y = 183 + i * 170
        label(0, y, row["fault"], bold, row["color"])
        label(0, y + 79, row["input"])
        for col, state in enumerate(("lesion", "intact"), start=1):
            median, low, high = row[state]
            label(col, y, f"{median} (n={row['n_' + state]})", bold)
            label(col, y + 79, f"[{low}, {high}]")
    label(0, 887, "PV balanced accuracy (percentage points)")
    for column, (median, low, high) in enumerate(accuracy, start=1):
        label(column, 887, f"{median} [{low}, {high}]")
    return panel, values, dict(zip(("lesion", "intact"), accuracy))


def cue_accuracy_row(axes, curves, cues, labels, styles, titles, fault_markers=None, open_arms=(0, 1)):
    """The existing S7 accuracy curves, shared with the accuracy-only main panel."""
    for col, (ax, title) in enumerate(zip(axes, titles)):
        ax.set_title(title, pad=6)
        for arm, (color, line, marker) in enumerate(styles):
            if fault_markers and arm:
                marker = fault_markers[col]
            ax.plot(cues, [curves[c][col][0][arm] for c in cues], color=color, ls=line, marker=marker,
                    ms=3, lw=1.3, markerfacecolor="white" if arm in open_arms else color, label=labels[arm])
        ax.set(ylim=(48, 102), yticks=[50, 75, 100])


if "--supplement-slides" in sys.argv and "--cue-curves" in sys.argv:
    import argparse, csv, hashlib, json
    from pathlib import Path
    import matplotlib.pyplot as plt

    parser = argparse.ArgumentParser()
    parser.add_argument("--supplement-slides", action="store_true")
    parser.add_argument("--cue-curves", nargs=4, metavar=("GAIN_JSON", "PV_CSV", "RECURRENT_JSON", "OUT"), type=Path)
    gain_file, pv_file, recurrent_file, out = parser.parse_args().cue_curves
    hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (gain_file, pv_file, recurrent_file)}
    if list(hashes.values()) != [
        "88b2ad05083c162c63f4a83c612704e29f1bf5a74b8f0991c5c066e5d5782d0e",
        "fc545d6ed1bfbc62cdfc7a78025460e7aa4cfd09a9883e3db1ef5097e4bbef85",
        "2d01385ec48bc3328f2a8e68f68f247246baf2b0fdd3202d52016eafc4900a69"]:
        raise ValueError("Cue-curve input differs from its recounted source")
    gain = json.loads(gain_file.read_bytes())["summary"]
    recurrent = json.loads(recurrent_file.read_bytes())
    with pv_file.open(encoding="utf-8-sig", newline="") as handle:
        pv = {(int(round(100*float(r["cue_congruence"]))), r["state_or_comparison"]):
              [float(r[key]) for key in ("paired_network_median", "lower95", "upper95")]
              for r in csv.DictReader(handle) if r["metric"] == "balanced"}
    cues = [55, 65, 80]
    labels = ["Intact", "Lesion", "Lesion + stimulation", "Intact + stimulation"]
    styles = [("#3d4249", "--", "s"), ("#a64b22", "-", "o"), ("#175796", "-", "o"), ("#6e829c", ":", "s")]
    gain_arms = ["intact_off", "gain_off", "gain_full", "intact_full"]
    pv_arms = ["intact", "untreated_pv", "treated_pv", "treated_intact"]
    rec_arms = ["intact_off", "off", "md1const", "intact_md1const"]
    curves = {}
    for cue in cues:
        g = gain[str(cue)]
        key = f"{cue / 100:.2f}"
        rec_absolute = recurrent["absolute_arm_medians"][key]
        curves[cue] = [
            ([g["state_medians"][arm]["balanced"][0] for arm in gain_arms], g["paired_benefit"]["balanced"]),
            ([pv[cue, arm][0] for arm in pv_arms], pv[cue, "benefit"]),
            ([rec_absolute[arm]["balanced"] for arm in rec_arms], recurrent["score"]["strengths"][key]["summary"]["benefit"]["balanced"]),
        ]
    set_panel_type(plt)
    fig, axes = plt.subplots(2, 3, sharex=True, sharey="row", figsize=(7.0, 3.7), gridspec_kw={"height_ratios": [1.7, 1]})
    fig.subplots_adjust(left=.092, right=.985, bottom=.17, top=.80, wspace=.15, hspace=.23)
    cue_accuracy_row(axes[0], curves, cues, labels, styles,
                     ("Reduced MD gain (23)", "Weak PV output (18)", "Weak recurrence (21)"))
    for col in range(3):
        top, bottom = axes[:, col]
        mid, lo, hi = zip(*(curves[c][col][1] for c in cues))
        bottom.axhline(0, color="#7b7e80", lw=.65)
        bottom.errorbar(cues, mid, yerr=[[m-l for m,l in zip(mid,lo)], [h-m for h,m in zip(hi,mid)]],
                        fmt="o", ms=3.5, color=styles[2][0], capsize=2.5, lw=1)
        bottom.set(xlim=(52, 83), xticks=cues, ylim=(-3, 18), yticks=[0, 8, 16])
    axes[0,0].set_ylabel("Balanced accuracy (%)")
    axes[1,0].set_ylabel("Treatment gain\n(percentage points)")
    fig.text(.54, .04, "Cue samples supporting the instruction (%)", ha="center", fontsize=8)
    fig.legend(*axes[0,0].get_legend_handles_labels(), loc="upper center", ncol=4, frameon=False)
    target = out / "S07_treatment_cue_curves_v01"
    if any(target.with_suffix(ext).exists() for ext in (".png", ".pdf", ".json")):
        raise FileExistsError(target)
    fig.savefig(target.with_suffix(".png"), dpi=320)
    fig.savefig(target.with_suffix(".pdf"))
    target.with_suffix(".json").write_text(json.dumps(dict(mode="--supplement-slides --cue-curves", inputs=hashes,
        condition_order=labels, fault_order=["gain", "PV", "recurrent"], networks=[23,18,21],
        data=curves, units="Condition medians (%), paired benefit [median, lower95, upper95] (points)"), indent=2))
    plt.close(fig)
    sys.exit(0)

if "--supplement-slides" in sys.argv:
    import hashlib, io, json
    from pathlib import Path
    import fitz
    from PIL import Image, ImageDraw, ImageFont
    from matplotlib import font_manager
    dose_mode = "--s4-dose" in sys.argv
    if dose_mode:
        dose_arg = sys.argv.index("--s4-dose") + 1
        if dose_arg >= len(sys.argv): raise ValueError("--s4-dose requires the recounted JSON")
        dose_path = Path(sys.argv[dose_arg])
        dose_sha = hashlib.sha256(dose_path.read_bytes()).hexdigest()
        if dose_sha != "f453d3d3a8364ed2672c3be5919b548a8a6ba3536cadee30d331c57d73b032e7":
            raise ValueError("S4D source differs from the independently recounted archive")
        dose = json.loads(dose_path.read_text(encoding="utf-8"))["results"]
        if [len(dose[k]["networks"]) for k in ("gain", "pv")] != [23, 18]:
            raise ValueError("S4D cohort changed")
    slides = Path(REPO) / "spiking-model-pfc-md-nov-2025/scripts/+++m_l_gating_reference/figures/FIG_01_substrate/pi_slides_20261113"
    expect = {"slide26_image23.png": "39bb651a2308", "slide27_image24.png": "5877661e6af6", "slide35_image32.png": "c2bb9f02791b",
              "slide37_image34.png": "1fb1c9ff4a06", "slide54_image47.png": "b458ee3edadb"}
    if dose_mode: expect = {"slide37_image34.png": expect["slide37_image34.png"]}
    digests = {}
    for name, prefix in expect.items():
        digests[name] = hashlib.sha256((slides / name).read_bytes()).hexdigest()
        if not digests[name].startswith(prefix):
            raise ValueError(f"{name} differs from the deck image")
    current = Path(REPO) / "paper_workspace/KEY_FIGURES_20261116/CURRENT"
    pages = {"S02_model_in_published_ranges_v01": ["slide26_image23.png", "slide27_image24.png"],
             "S03_pfc_spectral_slope_v01": ["slide35_image32.png"],
             "S04_stimulation_tuning_v01": ["slide37_image34.png"],
             "S05_relative_change_table_v01": ["slide54_image47.png"]}
    if dose_mode: pages = {"S04_stimulation_tuning_v02": ["slide37_image34.png"]}
    for stem in pages:
        if any((current / stem).with_suffix(e).exists() for e in (".png", ".pdf", ".json")):
            raise SystemExit(f"exists, will not overwrite: {stem}")
    bold = font_manager.findfont(font_manager.FontProperties(family="DejaVu Sans", weight="bold"))
    regular = font_manager.findfont(font_manager.FontProperties(family="DejaVu Sans"))

    def fixed54(im):
        pen = ImageDraw.Draw(im)
        blue, ink, grey = (198, 220, 240), (17, 17, 17), (102, 102, 102)
        # fault-column network counts: the archives behind the rows use different networks (CODEX_RECOUNT: rate, beta, coupling 22 / 17 / 20;
        # correlations and decoding 2; PV gamma 24; conflict accuracy 5), so the header gives the range and the legend lists them
        for cx, text in ((770, "2–22 nets"), (1129, "2–24 nets"), (1488, "2–20 nets")):
            pen.rectangle((cx - 110, 216, cx + 110, 260), fill="white")
            f = ImageFont.truetype(regular, 34); w = pen.textlength(text, font=f)
            pen.text((cx - w / 2, 219), text, font=f, fill=grey)
        # MD delay silenced, rule decoding: -2 pp was one network's late read; the cited estimate is the median, -0.6 pp
        pen.rectangle((2106, 1040, 2290, 1098), fill=blue)
        f = ImageFont.truetype(bold, 44); pen.text((2110, 1046), "-0.6 pp", font=f, fill=ink)
        # kick interactions: jointly evoked activity minus the summed single responses, as a percent of the cortical pulse response
        for (x0, y0, x1, y1), text in (((1050, 1494, 1690, 1556), "response -8% of cortex"), ((1195, 1619, 1545, 1672), "-5% of cortex")):
            pen.rectangle((x0, y0, x1, y1), fill="white")
            f = ImageFont.truetype(bold, 52); w = pen.textlength(text, font=f)
            pen.text(((x0 + x1) / 2 - w / 2, y0 + 2), text, font=f, fill=ink)
        # the key's first label is cut at the image edge in the deck ("ange vs own baseline"): set it again in full
        pen.rectangle((0, 1868, 600, 1925), fill="white")
        f = ImageFont.truetype(regular, 34); w = pen.textlength("change vs own baseline", font=f)
        pen.text((600 - 12 - w, 1876), "change vs own baseline", font=f, fill=grey)
        return im

    for stem, names in pages.items():
        images = [Image.open(slides / n).convert("RGB") for n in names]
        if stem.startswith("S05"):
            images = [fixed54(images[0])]
        if stem.startswith("S02"):   # the same key closes both slides: keep it once, under B
            images[0] = images[0].crop((0, 0, images[0].width, 790))
        slot, gap, top = 516.0, 10.0, 14.0
        heights = [slot * im.height / im.width for im in images]
        strip_top = top + sum(heights) + 10
        doc = fitz.open(); page = doc.new_page(width=530, height=(strip_top + 123 if dose_mode else top + sum(heights) + gap * (len(images) - 1) + 6))
        y = top
        for i, (im, h) in enumerate(zip(images, heights)):
            stream = io.BytesIO(); im.save(stream, format="PNG")
            page.insert_image(fitz.Rect(7, y, 7 + slot, y + h), stream=stream.getvalue())
            if len(images) > 1:
                page.insert_text((1, y + 2), "AB"[i], fontsize=10, fontname="suppLetter", fontfile=bold)
            y += h + gap
        dose_rows = {}
        if dose_mode:
            page.insert_font(fontname="DV", fontfile=regular)
            page.insert_font(fontname="DVB", fontfile=bold)
            ink, faint = (0.09, 0.09, 0.09), (0.73, 0.73, 0.73)
            page.insert_text((7, strip_top + 9), "D", fontsize=10, fontname="DVB", color=ink)
            page.insert_text((20, strip_top + 9), "Later-trial effect of chosen dose", fontsize=8, fontname="DVB", color=ink)
            page.draw_circle((399, strip_top + 6), 2.2, color=ink, fill=ink)
            page.insert_text((405, strip_top + 9), "lesion", fontsize=7, fontname="DV", color=ink)
            page.draw_circle((454, strip_top + 6), 2.2, color=ink, fill=(1, 1, 1))
            page.insert_text((460, strip_top + 9), "intact", fontsize=7, fontname="DV", color=ink)
            left, right, low, high = 177, 515, -2.1, 1.7
            xpos = lambda v: left + (v - low) * (right - left) / (high - low)
            page.draw_line((xpos(0), strip_top + 19), (xpos(0), strip_top + 91), color=faint, width=.7)
            for fault, label, count, color, yy in (("gain", "MD gain loss", 23, (0.13, .47, .24), (strip_top + 30, strip_top + 45)),
                                                   ("pv", "PV output loss", 18, (.12, .35, .65), (strip_top + 65, strip_top + 80))):
                page.insert_text((7, yy[0] + 2), f"{label}  n={count}", fontsize=7, fontname="DVB", color=color)
                dose_rows[fault] = {}
                for pick, yrow in zip(("neural_minus_off", "behavior_minus_off"), yy):
                    page.insert_text((106, yrow + 2), "field" if pick.startswith("neural") else "choices", fontsize=7, fontname="DV", color=ink)
                    dose_rows[fault][pick] = {}
                    for arm, offset, filled in (("lesion", -2.4, True), ("intact", 2.4, False)):
                        median, lo, hi = dose[fault]["summary"][arm][pick]["intervals"]["dprime"]
                        if not lo <= median <= hi: raise ValueError("S4D interval excludes its median")
                        dose_rows[fault][pick][arm] = [median, lo, hi]
                        ym = yrow + offset
                        page.draw_line((xpos(lo), ym), (xpos(hi), ym), color=color, width=.9)
                        for xx in (xpos(lo), xpos(hi)):
                            page.draw_line((xx, ym - 1.6), (xx, ym + 1.6), color=color, width=.7)
                        page.draw_circle((xpos(median), ym), 2.1, color=color, fill=(color if filled else (1, 1, 1)))
            page.draw_line((7, strip_top + 54), (523, strip_top + 54), color=(.85, .85, .85), width=.5)
            page.draw_line((left, strip_top + 92), (right, strip_top + 92), color=ink, width=.7)
            for tick in (-2, -1, 0, 1):
                xx = xpos(tick)
                page.draw_line((xx, strip_top + 92), (xx, strip_top + 95), color=ink, width=.7)
                page.insert_text((xx - 3, strip_top + 103), str(tick), fontsize=7, fontname="DV", color=ink)
            page.insert_text((270, strip_top + 116), "Change in d-prime vs no current", fontsize=7, fontname="DV", color=ink)
        target = current / stem
        doc.save(target.with_suffix(".pdf"), garbage=4, deflate=True)
        doc[0].get_pixmap(dpi=300).save(target.with_suffix(".png"))
        doc.close()
        target.with_suffix(".json").write_text(json.dumps({"mode": "render_fig3_consolidated.py --supplement-slides" + (" --s4-dose" if dose_mode else ""), "slides": names,
            "slide_sha256": {n: digests[n] for n in names}, "recount": "CODEX_RECOUNT_DECK_SLIDES_20261126",
            **({"dose_source_sha256": dose_sha, "dose_recount": "CODEX_L2_RECOUNT_L3_NEURAL_DOSE_20261126; CODEX_RUN_C3_FIELD_DOSE_EQUIVALENCE_20261201", "dose_rows_dprime_median_low95_high95": dose_rows, "trials": "129-256; lesion and intact; known fault and timing; clean simulated fields"} if dose_mode else {}),
            "changes": ("slide 54: fault-column network counts, delay-suppressed decoding cell (-0.6 pp), kick interaction denominators (cortical response)"
                        if stem.startswith("S05") else "S4D paired dose-choice effects; A-C slide artwork unchanged" if dose_mode else "none; artwork as in the deck")}, indent=1), encoding="utf-8")
        print("wrote", target)
    raise SystemExit(0)


if "--lesion-panel-proofs" in sys.argv:
    import hashlib, json
    from pathlib import Path
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    from matplotlib.patches import Rectangle, FancyArrowPatch
    from matplotlib import font_manager

    root = Path(sys.argv[sys.argv.index("--lesion-panel-proofs") + 1])
    inputs = root / "inputs"
    for name in ("arial.ttf", "arialbd.ttf"):
        font_manager.fontManager.addfont(str(Path(os.environ["PAPER1_FONT_DIR"]) / name))
    plt.rcParams.update({"font.family": "Arial", "font.size": 9, "pdf.fonttype": 42,
                         "axes.spines.top": False, "axes.spines.right": False})
    def source(name, prefix):
        data = (inputs / name).read_bytes()
        if not hashlib.sha256(data).hexdigest().startswith(prefix):
            raise ValueError("Unexpected figure input: " + name)
        return json.loads(data)
    if "--matched-mechanisms" in sys.argv:
        from matplotlib.lines import Line2D
        from fig3_panels_20261113 import PAPER_FAULT_MARKERS

        # Review-only excerpt: reuse the registered fault key and four signed data exports.
        pins = {"C58": "25665661eac9", "C68": "72bc186f3b51", "C47": "ef7c6836cf70", "C88": "99398a06bcee"}
        same_input, replay, md1, pulse = [source(key + ".json", pin) for key, pin in pins.items()]
        conditions = ("U-F", "P-F", "G-F")
        md1_rows = np.array([[net["arms_and_contrasts"][k]["dprime"] for k in conditions]
                             for net in md1["per_network"].values()])
        def md1_estimate(key):
            stat = md1["summary"][key]["dprime"]
            return [stat["median"], *stat["ci95"]]
        md1_stats = np.array([md1_estimate(k) for k in conditions])
        same = same_input["policies"]["C42_PV_dose"]
        state_stats = [same["pv"]["metrics"]["balanced"], same["ee"]["metrics"]["balanced"],
                       replay["summary"]["balanced"]["B-W"]["median_ci95"]]
        ratios = pulse["per_network_finite_difference_ratios"]
        faults = ("gain_half", "pyr_synaptic_gain_loss")
        seeds = sorted(key.split("|")[0] for key in ratios if key.endswith("|gain_half|q50")
                       and key.replace("|gain_half|", "|pyr_synaptic_gain_loss|") in ratios)
        paired = np.array([[ratios[f"{seed}|{fault}|q50"] for fault in faults] for seed in seeds])
        if (len(same_input["per_network"]) != 16 or set(same_input["per_network"]) != set(replay["networks"])
                or md1_rows.shape != (16, 3) or paired.shape != (15, 2, 2)
                or not np.allclose(np.median(md1_rows, axis=0), md1_stats[:, 0])
                or not (np.all(paired[:, 0, 0] < paired[:, 1, 0]) and np.all(paired[:, 0, 1] > paired[:, 1, 1]))):
            raise ValueError("Matched-network panel values disagree with the signed comparisons.")

        # One column per network, aligned across all three interventions.
        effects = []
        for seed in sorted(replay["networks"], key=lambda name: int(name[1:])):
            network = same_input["per_network"][seed]
            dose = network["selected"]["pv"]
            measures = network["measurements"]
            pv, ee = (measures[k][dose]["held"]["balanced"] - measures[k]["W"]["held"]["balanced"]
                      for k in ("pv", "ee"))
            arms = replay["networks"][seed]["arms"]
            assert np.isclose(ee, arms["U"]["balanced"] - arms["W"]["balanced"])
            effects.append([pv, ee, arms["B"]["balanced"] - arms["W"]["balanced"]])
        effects = np.array(effects).T
        assert np.allclose(np.median(effects, axis=1), np.asarray(state_stats)[:,0])

        pins.update({"C86": "92bd75603ea9", "C58_C68_gain": "81bdc22accd6", "C47_native_PV": "dd3278d05a33"})
        absolute = source("C86.json", pins["C86"])["source"]
        gains = source("C58_C68_gain.json", pins["C58_C68_gain"])["networks"]
        native = source("C47_native_PV.json", pins["C47_native_PV"])["per_network"]
        variables = ("md2_hz", "gain", "recurrence")
        levels = pulse_levels(absolute, seeds, faults)
        changes = levels[:, :, 1] - levels[:, :, 0]
        measured_ratios = changes[:, :, 1:] / changes[:, :, :-1]
        if not np.allclose(measured_ratios, paired):
            raise ValueError("Absolute pulse measurements do not reproduce the signed paired response ratios.")
        if set(gains) != set(replay["networks"]) or set(native) != set(md1["per_network"]):
            raise ValueError("Absolute pathway measurements use a different roster.")
        arms_3d = {"pv": ["W", "U"], "recurrent": ["W", "U", "B"]}
        by_fault = {fault: [] for fault in arms_3d}
        for seed, network in same_input["per_network"].items():
            dose = network["selected"]["pv"]
            for fault, arms in arms_3d.items():
                if fault == "pv":
                    acc = [network["measurements"]["pv"][k]["held"]["balanced"] for k in ("W", dose)]
                else:
                    acc = [replay["networks"][seed]["arms"][k]["balanced"] for k in arms]
                by_fault[fault].append([[gains[seed][fault][k]["gain"], a] for k, a in zip(arms, acc)])
        by_fault = {f: np.asarray(x) for f, x in by_fault.items()}
        rec = by_fault["recurrent"]
        assert np.array_equal(rec[:, 0, 0], rec[:, 2, 0])
        assert np.isclose(np.median(rec[:, 2, 1] - rec[:, 1, 1]),
                          replay["summary"]["balanced"]["B-U"]["median_ci95"][0])
        route_arms = ("F", "U", "P", "G")
        errors = np.array([[md1["summary"][k]["wrong_modality_all_pct"]["median"],
                            *md1["summary"][k]["wrong_modality_all_pct"]["ci95"]] for k in route_arms])
        route = np.array([[[md1["per_network"][s]["arms_and_contrasts"][k]["MD1_Hz"], -native[s][k]]
                           for k in ("F", "U")] for s in sorted(native)])
        if np.min(route) <= 0:
            raise ValueError("Native PV inhibitory magnitude or firing rate has an unexpected sign.")
        route_mid = np.median(route, axis=0)
        med = np.median(levels, axis=0)
        fig = plt.figure(figsize=(8.7, 7.15), facecolor="white")
        ink, muted, rule = "#182f38", "#536a73", "#c8d4d7"
        gold, jade = "#976100", "#127959"
        square, circle, triangle = (PAPER_FAULT_MARKERS[k] for k in (faults[0], "pv_output_hypo", faults[1]))

        def label(x, y, value, size=9, weight="normal", color=ink, ha="left"):
            fig.text(x, y, value, size=size, weight=weight, color=color, ha=ha, va="center")

        def axes_style(ax):
            ax.spines[["top", "right"]].set_visible(False)
            ax.spines[["bottom", "left"]].set_color(rule)
            ax.tick_params(colors=muted, labelsize=8, length=2.5, pad=3)
            ax.set_axisbelow(True)

        def key(x, y, mark, color, name, filled=True):
            fig.add_artist(Line2D([x], [y], transform=fig.transFigure, linestyle="none", marker=mark,
                                  ms=6.7, mfc=color if filled else "white", mec=color, mew=1.15))
            label(x + .015, y, name, 8.6, color=color)

        def header(y, panel_id, title, count):
            label(.028, y, panel_id, 14, "bold")
            label(.098, y, title, 11.2, "bold")
            label(.969, y, f"n = {count}", 8.6, color=muted, ha="right")

        for y in (.712, .368):
            fig.add_artist(Line2D([.027,.969],[y,y],transform=fig.transFigure,color=rule,lw=.7))
        header(.964, "3B", "Whole-MD stimulation · 130 Hz", len(seeds))
        key(.649, .964, "o", muted, "Pulses off", filled=False)
        key(.795, .964, "o", muted, "Pulses on")
        starts = (.227, .476, .733)
        labels = (("MD2 firing (Hz)", (6.6, 12.2), [7, 9, 11], ".1f"),
                  ("Cortical gain (×)", (.54, .87), [.55, .70, .85], ".2f"),
                  ("Recurrent current (model units)", (.60, 2.05), [.7, 1.3, 1.9], ".2f"))
        key(.042, .848, square, jade, "Gain loss")
        key(.042, .785, triangle, gold, "Weak recurrence")
        for i, (left, (title, limits, ticks, fmt)) in enumerate(zip(starts, labels)):
            label(left+.105, .907, title, 9.25, "bold", ha="center")
            ax = fig.add_axes([left,.765,.207,.102])
            axes_style(ax)
            ax.spines["left"].set_visible(False)
            ax.set(xlim=limits, ylim=(-.32, 1.32), yticks=[], xticks=ticks)
            pulse_dumbbells(ax, med[:,:,i], (square,triangle), (jade,gold), fmt, 6.5, 8.1, 5)
            if i<2: label(left+.229,.907,"→",12,color=muted,ha="center")

        header(.675, "3D", "Whole-MD inhibition", len(rec))
        key(.544, .675, circle, P_, "Weak PV output")
        key(.748, .675, triangle, gold, "Weak recurrence")
        for k, (left, title, limits, ticks, fmt) in enumerate((
                (.12, "Cortical gain (×)", (.535,.83), [.55,.65,.75], ".2f"),
                (.601, "Correct choices (rule-balanced %)", (53,96), [55,65,75,85,95], ".1f"))):
            label(left+.148, .627, title, 9.7, "bold", ha="center")
            ax=fig.add_axes([left,.443,.305,.145])
            axes_style(ax)
            ax.spines["bottom"].set_visible(False)
            ax.set(xlim=(-.35,2.38),ylim=limits,yticks=ticks)
            ax.grid(axis="y",color="#e9efef",lw=.65)
            for f, mark, color in (("pv",circle,P_),("recurrent",triangle,gold)):
                m=np.median(by_fault[f][:,:,k],axis=0)
                ax.plot(range(len(m)),m,marker=mark,ms=6.5,mfc=color,mec="white",mew=.55,
                        color=color,lw=2.05,solid_capstyle="round")
                for x, v in enumerate(m):
                    # Keep near-coincident untreated values on opposite sides of the point.
                    dy = -10 if f=="recurrent" and x<2 else 8
                    ax.annotate(format(v,fmt),(x,v),xytext=(0,dy),textcoords="offset points",
                                va="center",ha="center",color=color,fontsize=8.0,weight="bold")
            ax.set_xticks([0,1,2],["Untreated","MD inhibited","MD inhibited\n+ gain held"])
            ax.tick_params(axis="x",length=0,pad=5,labelsize=8.0)

        header(.333, "5B", "Selective MD1 inhibition · weak recurrence", len(native))
        label(.252,.275,"Untreated  →  MD1 inhibited",8.7, color=muted,ha="center")
        # Use the identities, synaptic signs and colors of the MD1–PV–pyramidal branch of Fig. 3A.
        branch=fig.add_axes([.045,.124,.421,.135])
        branch.set(xlim=(0,1),ylim=(0,1))
        branch.axis("off")
        branch.annotate("",xy=(.43,.60),xytext=(.17,.60),
                        arrowprops=dict(arrowstyle="-|>",color="#a72d32",lw=1.8,mutation_scale=12))
        branch.plot([.55,.799],[.60,.60],color=ink,lw=1.8)
        branch.plot(.799,.60,"o",ms=4.6,color=ink)
        for x,mark,color,name in ((.115,"o","#167b46","MD1"),(.49,"o","#204d75","PV"),
                                  (.872,"^","#b54040","")):
            branch.scatter(x,.60,s=480 if name else 605,marker=mark,color=color,edgecolor="white",lw=.9,zorder=3)
            if name: branch.text(x,.60,name,ha="center",va="center",fontsize=8.4,weight="bold",color="white")
        branch.text(.872,.15,"Pyramidal cell",ha="center",va="center",fontsize=8.0,color=ink)
        label(.097,.127,"MD1 firing",8.5,ha="center")
        label(.332,.127,"PV inhibitory current",8.5,ha="center")
        label(.097,.092,f"{route_mid[0,0]:.1f} → {route_mid[1,0]:.1f} Hz",9.8,"bold",ha="center")
        label(.332,.092,f"{route_mid[0,1]:.2f} → {route_mid[1,1]:.2f} model units",9.6,"bold",ha="center")

        ax=fig.add_axes([.574,.09,.376,.157])
        axes_style(ax)
        ax.grid(axis="y",color="#edf1f1",lw=.65)
        ax.set(xlim=(-.53,3.57),ylim=(0,34),yticks=[0,10,20,30])
        ax.axhline(errors[0,0],color="#94a7ab",ls=(0,(3,3)),lw=.7)
        label(.764,.274,"Choices from the ignored modality (%)",9.3,"bold",ha="center")
        for x,(v,lo,hi) in enumerate(errors):
            color=muted if x==0 else "#23695e"
            ax.bar(x,v,width=.4,facecolor="#d9e5e4" if x else "#e0e5e6",edgecolor="none",zorder=2)
            ax.errorbar(x,v,yerr=[[v-lo],[hi-v]],color=color,marker="o",ms=4.1,capsize=3.2,lw=1.1,zorder=3)
            ax.annotate(f"{v:.1f}",(x,v),xytext=(5,-2),textcoords="offset points",va="center",
                        ha="left",fontsize=8.15,weight="bold",color=ink)
        ax.set_xticks(range(4),["Untreated","Input alone","PV input\nheld","Cortical gain\nheld"])
        ax.tick_params(axis="x",length=0,pad=5,labelsize=8)
        out = root / "paper1_matched_mechanisms_v04"
        fig.savefig(out.with_suffix(".png"), dpi=190, facecolor="white")
        fig.savefig(out.with_suffix(".pdf"), facecolor="white", metadata={"Title":"One choice error, different stimulation responses"})
        plt.close(fig)
        out.with_suffix(".json").write_text(json.dumps(dict(
            review_only=True, source_sha256={key:hashlib.sha256((inputs/(key+".json")).read_bytes()).hexdigest() for key in pins},
            figure3D_balanced_points=state_stats, figure5_dprime=md1_stats.tolist(), figure3B_networks=seeds,
            figure3B_ratio_medians=np.median(paired,axis=0).tolist(),
            displayed_statistic="median across networks per arm; behavioral bars in 5B have 95% network-bootstrap intervals",
            figure3B_absolute=dict(faults=list(faults), arms=["off","q50"], variables=list(variables),
                                   median=med.tolist(), window="600 ms delay"),
            figure3D_gain_sources=gains, figure5B_native_current_sources=native,
            figure3D_absolute={f: dict(arms=arms_3d[f], variables=["mean applied gain","rule-balanced accuracy (%)"],
                                       median=np.median(values,axis=0).tolist()) for f,values in by_fault.items()},
            figure5B_absolute=dict(native_arms=["F","U"],native_variables=["whole-trial MD1 Hz","delay PV inhibition magnitude (model units per pyramidal cell)"],
                                   native_median=route_mid.tolist(), error_arms=list(route_arms), ignored_modality_pct=errors.tolist(),
                                   paired_error_stats={k:md1["summary"][k]["wrong_modality_all_pct"] for k in ("U-F","P-F","G-F")})), indent=2) + "\n", encoding="utf-8")
        sys.exit(0)
    changes = source("C86.json", "92bd75603ea9")["changes"]
    baseline = json.loads((inputs / "v43.json").read_bytes())["panel_B_matched_delay_ratios"]
    colors = [G_, P_, "#986500"]
    faults = ["MD gain loss", "Weak PV output", "Weak recurrence"]
    def board(title, sub):
        fig = plt.figure(figsize=(9.6, 4.4))
        fig.text(.035,.926,title,fontsize=16,weight="bold")
        fig.text(.035,.872,sub,fontsize=9.5,color="#424850")
        return fig
    def ink(fig,x,y,t,**kwargs):
        fig.text(x,y,t,va="center",**kwargs)
    def finish(fig, name):
        pdf.savefig(fig)
        fig.savefig(root / (name+".png"), dpi=155)
        plt.close(fig)

    if "--linked-circuit" in sys.argv:
        from PIL import Image, ImageDraw
        from matplotlib.lines import Line2D
        from matplotlib.patches import Circle
        from matplotlib.ticker import MaxNLocator
        slide = Path(REPO) / "spiking-model-pfc-md-nov-2025/scripts/+++m_l_gating_reference/figures/FIG_01_substrate/pi_slides_20261113/slide19_image18.png"
        assert hashlib.sha256(slide.read_bytes()).hexdigest().startswith("ce8f707cf0ea")
        art = Image.open(slide).convert("RGB").crop((0, 0, 1420, 1400))
        ImageDraw.Draw(art).rectangle((528, 995, 643, 1044), fill=art.getpixel((523, 1010)))
        traces = source("s1001_delay_traces.json", "582b4a0728de")
        pairs = sorted(k.split("|")[0] for k in changes if k.endswith("|gain_half|q50")
                       and k.replace("|gain_half|", "|pyr_synaptic_gain_loss|") in changes)
        assert len(pairs) == 15
        def circuit(fig, bounds, spot=None):
            ax = fig.add_axes(bounds)
            ax.imshow(art, interpolation="none")
            ax.text(529, 1037, "drive = 0", fontsize=bounds[2]*18, color=K_)
            if spot:
                ax.add_patch(Circle(spot, 85, fill=False, ec="#00768a", lw=2.3))
            ax.axis("off")
        def tag(fig, x, y, n, title):
            ink(fig,x,y,str(n),ha="center",color="white",weight="bold",fontsize=9,
                bbox=dict(boxstyle="circle,pad=.20",fc="#ae0029",ec="none"))
            ink(fig,x+.022,y,title,weight="bold",fontsize=12)
        def section(fig, x, y, text):
            ink(fig,x,y,text,fontsize=9,color="#465159")
        def stem(fig,x1,x2,y):
            fig.add_artist(Line2D([x1,x2],[y,y],transform=fig.transFigure,lw=.8,color="#bec9cc"))
        def header(fig, title, deck):
            ink(fig,.032,.955,title,fontsize=18,weight="bold")
            section(fig,.033,.905,deck)
        with PdfPages(root/"Figure_4_numbered_circuit_sketches.pdf") as pdf:
            fig=plt.figure(figsize=(12,7.6))
            header(fig,"Where does the pulse response weaken?",
                   "Same half-strength 130 Hz MD train. Paired recordings inside the model locate two distinct changes in the path from thalamic spikes to recurrent current.")
            circuit(fig,[.304,.318,.386,.536])
            for x,site,metric,title,units,ref in (
                (.040,1,"gain_per_md2_hz","From MD2 firing to gain","Change in gain per additional MD2 Hz","MD and PFC connectivity · Schmitt et al., 2017"),
                (.716,3,"recurrence_per_gain","From gain to recurrent current","Change in recurrent current per unit gain","Pyramidal spines · Glantz & Lewis, 2000")):
                tag(fig,x+.003,.829,site,title)
                section(fig,x,.795,units)
                ax=fig.add_axes([x+.042,.596,.17,.154])
                vals=np.array([[changes[f"{n}|{f}|q50"][metric] for f in ("gain_half","pyr_synaptic_gain_loss")] for n in pairs])
                ax.plot([0,1],vals.T,lw=.8,color="#9daab2")
                med=np.median(vals,axis=0)
                for col,c in enumerate((colors[0],colors[2])):
                    ax.scatter(np.full(len(pairs),col),vals[:,col],s=10,color=c)
                    ax.scatter(col,med[col],marker="D",s=45,edgecolor="white",lw=.55,color=c,zorder=4)
                ax.set(xlim=(-.15,1.15),xticks=[0,1],xticklabels=["Gain loss","Weak recurrence"])
                ax.yaxis.set_major_locator(MaxNLocator(4)); ax.tick_params(labelsize=8,length=2.4)
                ink(fig,x,.531,"Less gain per spike" if site==1 else "Less current per unit gain",fontsize=11,weight="bold")
                section(fig,x,.498,("after gain loss · 15/15 pairs" if site==1 else "after weak recurrence · 15/15 pairs"))
                section(fig,x,.458,ref)
            tag(fig,.043,.393,2,"Inputs after weak PV output")
            ax=fig.add_axes([.135,.281,.125,.073])
            for j,(m,lab) in enumerate((("pv_inhibition","PV inhibition"),("effective_recurrence","Recurrence"))):
                lo,med,hi=baseline["pv"][m]
                ax.plot([1,med],[1-j]*2,lw=3.3,color="#9cb5ce")
                ax.errorbar(med,1-j,xerr=[[med-lo],[hi-med]],color=colors[1],fmt="o",ms=5,lw=1.3)
            ax.axvline(1,ls=":",lw=.9,color="#465159"); ax.set(yticks=[1,0],yticklabels=["PV inhibition","Recurrence"],ylim=(-.5,1.5),xlim=(.22,1.48),xticks=[.5,1,1.4])
            ax.tick_params(labelsize=8,length=2);ax.set_xlabel("Relative to intact · median and IQR, n=18",fontsize=8)
            section(fig,.040,.221,"PV synaptic output · Lazarus et al., 2015")
            ink(fig,.716,.386,"Restore recurrent current during the cue",weight="bold",fontsize=11)
            section(fig,.716,.347,"Weak synapses remain during the later choice.")
            ink(fig,.716,.301,"+1.37 d′",fontsize=18,color=colors[2],weight="bold")
            section(fig,.716,.263,"Discrimination improved in all 21 networks.")
            section(fig,.323,.243,"Markers match Panel A. Each gray line is one network.")
            stem(fig,.032,.968,.192)
            ink(fig,.034,.153,"Same MD inhibition",weight="bold",fontsize=11)
            section(fig,.034,.109,"16 matched networks")
            ax=fig.add_axes([.239,.060,.269,.10])
            for i,(v,lo,hi,cl) in enumerate(((11.62,2.80,15.73,colors[1]),(-10.03,-13.56,-7.31,colors[2]),(-7.61,-13.44,-2.42,"#515d65"))):
                ax.errorbar(v,2-i,xerr=[[v-lo],[hi-v]],fmt="o",ms=4,color=cl,lw=1.4)
            ax.axvline(0,lw=.8,ls=":",color="#49535c"); ax.set(yticks=[2,1,0],yticklabels=["Weak PV","Weak recurrence","Intact"],ylim=(-.5,2.5),xlim=(-17,19),xticks=[-15,0,15])
            ax.tick_params(labelsize=8,length=2); ax.set_xlabel("Change in balanced accuracy (points, 95% CI)",fontsize=8)
            ink(fig,.575,.148,"Hold gain during that same input",fontsize=11,weight="bold")
            ink(fig,.575,.101,"+19.1 points",fontsize=15,color=colors[2],weight="bold")
            section(fig,.575,.060,"Held versus free in weak recurrence (95% CI 6.4–28.5). MD firing still fell.")
            finish(fig,"Sketch_1_numbered_circuit")

            fig=plt.figure(figsize=(12,6.5))
            header(fig,"Follow one MD pulse train through two lesions",
                   "Two views of network s1001. The colored and gray traces are pulse-on and pulse-off averages over 256 matched trials; both rows use the same axes.")
            for x,t in ((.031,"Lesion in Panel A"),(.213,"MD2 firing"),(.412,"Cortical gain"),(.611,"Recurrent current"),(.826,"Later choice")):
                ink(fig,x,.802,t,weight="bold",fontsize=12)
            section(fig,.213,.766,"Population rate (Hz)"); section(fig,.412,.766,"Applied multiplier"); section(fig,.611,.766,"Input to pyramidal cells (a.u.)"); section(fig,.826,.766,"Cohort change in d′")
            order=("md2_count_hz","gain","recurrence")
            states=("gain_half","pyr_synaptic_gain_loss")
            for i,(state,spot,label,c) in enumerate(zip(states,[(435,155),(1210,467)],["①  Gain loss","③  Weak recurrence"],[colors[0],colors[2]])):
                y=.511-i*.325
                circuit(fig,[.031,y-.006,.135,.195],spot)
                ink(fig,.029,y-.035,label.replace("①  ","1   ").replace("③  ","3   "),color=c,weight="bold",fontsize=11)
                for k,metric in enumerate(order):
                    ax=fig.add_axes([.213+.199*k,y,.146,.175])
                    pool=np.array([traces[f"s1001|{s}|{arm}"][metric] for s in states for arm in ("off","q50")])
                    bottom,top=pool.min(),pool.max(); pad=.12*(top-bottom)
                    ax.set(xlim=(0,600),ylim=(bottom-pad,top+pad),xticks=[0,300,600]); ax.yaxis.set_major_locator(MaxNLocator(3))
                    for arm,col in (("off","#75818b"),("q50",c)):
                        ax.plot(np.arange(10,600,20),traces[f"s1001|{state}|{arm}"][metric],color=col,lw=1.6,ls="--" if arm=="off" else "-")
                    ax.tick_params(labelsize=8,length=2)
                    if i==0: ax.tick_params(labelbottom=False)
                    else: ax.set_xlabel("Delay time (ms)",fontsize=8)
                yy=y+.095; v,lo,hi,nn=(.242,.082,.403,23) if i==0 else (.030,-.019,.121,16)
                ink(fig,.824,yy+.041,f"{v:+.3f} d′",fontsize=16,color=c,weight="bold")
                ink(fig,.825,yy-.011,f"95% CI [{lo:+.3f}, {hi:+.3f}]",fontsize=9)
                section(fig,.825,yy-.055,f"{nn} networks")
            stem(fig,.032,.968,.431)
            stem(fig,.032,.968,.105)
            ink(fig,.032,.061,"Traces",weight="bold",fontsize=9)
            section(fig,.079,.061,"20 ms bins over the saved delay. Dashed = no stimulation. Solid = half-strength 130 Hz excitation of all MD, running across trials.")
            section(fig,.032,.022,"Choice is measured on separate behavioral cohorts. Pulse timing is clock-free; the delay is selected only for the analysis.")
            finish(fig,"Sketch_2_aligned_frames")
        raise SystemExit(0)

    with PdfPages(root / "Figure_4_panel_proofs.pdf") as pdf:
        fig = board("Three lesions change the input to pyramidal cells",
                    "Delay measurements relative to the same network when intact. Each lesion increased choices from the ignored stimulus.")
        for x,t in ((.035,"Lesion"),(.215,"Affected connection"),(.458,"Measured consequence"),(.71,"Input and pathway test")):
            ink(fig,x,.773,t,weight="bold",fontsize=10)
        rows = [("gain","gain","effective_recurrence","Gain","Recurrent excitation",
                 "130 Hz excitation of all MD","Gain held","+.53","−.56",23),
                ("pv","pv_inhibition","effective_recurrence","PV inhibition","Recurrent excitation",
                 "Inhibit all MD¹","Gain held","+.80","−.21",18),
                ("recurrent","gain","effective_recurrence","Gain","Recurrent excitation",
                 "Suppress PV-projecting MD²","PV input held","+.29","0.00",16)]
        for i,(key,first,second,f1,f2,stim,hold,free,held,n) in enumerate(rows):
            y=.654-i*.205
            ink(fig,.035,y+.022,faults[i],color=colors[i],weight="bold",fontsize=12)
            ink(fig,.035,y-.033,["23 networks","18 networks","21 networks"][i],fontsize=9)
            ax=fig.add_axes([.201,y-.082,.232,.158],xlim=(0,1),ylim=(0,1)); ax.axis("off")
            for (x,yy,label) in ((.12,.27,"E"),(.84,.27,"E"),(.42,.78,["MD","PV","MD"][i])):
                ax.text(x,yy,label,ha="center",va="center",fontsize=9,weight="bold",
                        bbox=dict(boxstyle="round,pad=.22",fc="white",ec="#454e58",lw=.8))
            weakened = colors[i]
            ax.add_patch(FancyArrowPatch((.19,.27),(.775,.27),arrowstyle="-|>",mutation_scale=12,
                         lw=1.8,color=weakened if i==2 else "#454e58",linestyle="--" if i==2 else "-"))
            if i==1:
                ax.plot([.49,.73],[.72,.39],"--",lw=1.7,color=weakened)
                ax.plot([.70,.76],[.34,.44],lw=2.3,color=weakened)
            else:
                ax.plot([.42,.42],[.65,.40],ls="--" if i==0 else "-",lw=1.6,color=weakened if i==0 else "#454e58")
                ax.text(.42,.27,"×",ha="center",va="center",bbox=dict(fc="white",ec="none",pad=.2),weight="bold")
            for dy,label,metric in ((.026,f1,first),(-.037,f2,second)):
                value=baseline[key][metric][1]
                ink(fig,.458,y+dy,label,fontsize=9.7)
                ink(fig,.676,y+dy,f"{value:.2f}×",fontsize=11,weight="bold",ha="right",color=colors[i])
            ink(fig,.71,y+.045,stim,fontsize=10.5,weight="bold")
            ink(fig,.71,y-.012,f"Free   {free} d′",fontsize=10)
            ink(fig,.71,y-.067,f"{hold}   {held} d′   (n={n})",fontsize=10)
            fig.add_artist(plt.Line2D([.035,.962],[y-.11]*2,transform=fig.transFigure,color="#cdd2d6",lw=.65))
        ink(fig,.035,.116,"Dashed edge = weakened connection. E = pyramidal cell. × = gain on recurrent input. Free and held use identical stimulation.",fontsize=9)
        ink(fig,.035,.060,"d′ = change in rule discrimination versus untreated lesion. ¹ Finite-release inhibitory conductance. ² Selective access in the model.",fontsize=9)
        finish(fig,"B1_pathways")

        fig=board("The same MD pulses expose two different circuit breaks",
                  "Half-strength 130 Hz train. Each gray line joins two lesions imposed separately in the same network (15 pairs).")
        for j,(metric,title,unit) in enumerate((("gain_per_md2_hz","MD spikes → cortical gain","Gain change per additional MD2 Hz"),
                                               ("recurrence_per_gain","Gain → recurrent excitation","Current change per unit of gain"))):
            ax=fig.add_axes([.078+j*.31,.29,.23,.40])
            nets=sorted({k.split("|")[0] for k in changes if k.endswith("|gain_half|q50") and k.split("|")[0]+"|pyr_synaptic_gain_loss|q50" in changes})
            values=np.array([[changes[f"{n}|{f}|q50"][metric] for f in ("gain_half","pyr_synaptic_gain_loss")] for n in nets])
            assert len(nets)==15 and np.all((values[:,0]<values[:,1]) if j==0 else (values[:,0]>values[:,1]))
            ax.plot([0,1],values.T,color="#b7bdc3",lw=.8,alpha=.85)
            for x,c in enumerate((colors[0],colors[2])):
                ax.scatter(np.full(15,x),values[:,x],s=13,color=c)
                med=np.median(values[:,x])
                ax.scatter(x,med,s=66,color=c,marker="D",edgecolor="white",zorder=4)
            ax.set(xlim=(-.26,1.26),xticks=[0,1],xticklabels=["Gain loss","Weak E–E"])
            ax.set_title(title,weight="bold",fontsize=11,loc="left",pad=14)
            ax.set_ylabel(unit,fontsize=8.5); ax.tick_params(labelsize=8)
            med=np.median(values,axis=0)
            ink(fig,.194+j*.31,.207,f"Medians   {med[0]:.{4 if j==0 else 2}f}   /   {med[1]:.{4 if j==0 else 2}f}",ha="center",fontsize=9)
        ax=fig.add_axes([.724,.29,.229,.40]); ax.set_title("Did choice improve?",fontsize=11,weight="bold",loc="left",pad=14)
        # C78 gain train; C122 recurrent train safety result. Independent behavioral cohorts.
        for i,(v,lo,hi,label,c) in enumerate(((.242,.082,.403,"Gain · ½",colors[0]),(.030,-.019,.121,"E–E · ½",colors[2]),(.528,.186,.666,"Gain · full",colors[0]),(-.071,-.388,.105,"E–E · full",colors[2]))):
            ax.errorbar(v,3-i,xerr=[[v-lo],[hi-v]],fmt="o",ms=5,color=c,lw=1.7)
        ax.axvline(0,lw=.8,color="#565c62",ls=":"); ax.set(ylim=(-.55,3.55),xlim=(-.44,.74),yticks=[3,2,1,0],yticklabels=["Gain · ½","E–E · ½","Gain · full","E–E · full"])
        ax.tick_params(labelsize=8);ax.set_xlabel("Change in rule discrimination (d′)",fontsize=8.5)
        ink(fig,.035,.106,"Internal delay measurements: gain loss weakens the first step. Weak recurrent synapses weaken the second step.",fontsize=10,weight="bold")
        ink(fig,.035,.048,"Right: median and 95% interval versus no train, within each cohort (gain n=23, E–E n=16). Clock-free pooled-field probe: 0.52 balanced accuracy.",fontsize=8.9)
        finish(fig,"B2_pulse_response")

        fig=board("Map key","Figure 4C")
        ax=fig.add_axes([.04,.16,.92,.61],xlim=(0,10),ylim=(0,4)); ax.axis("off")
        for j,(mark,label) in enumerate(zip(("o","s","^"),faults)):
            x=.2+3.1*j
            ax.scatter(x,3.65,marker=mark,s=90,edgecolor="#272d33",facecolor="white"); ax.text(x+.26,3.65,label,va="center")
        ax.text(0,2.75,"Accuracy loss recovered",weight="bold",va="center")
        for j,(shade,label) in enumerate(zip(("white","#bcbcbc","#747474","#202020"),("<25%","25–50%","50–75%","≥75%"))):
            x=2.65+1.6*j; ax.scatter(x,2.75,s=90,edgecolor="#242424",facecolor=shade);ax.text(x+.19,2.75,label,va="center")
        ax.text(0,1.85,"Best tested input",weight="bold",va="center")
        for j,(shade,label) in enumerate(zip(("#5f829f","#5f9660","#e5b747"),("Inhibit MD","Excite at cue","Excite at choice"))):
            x=2.52+2.32*j;ax.add_patch(Rectangle((x,1.72),.29,.25,color=shade));ax.text(x+.41,1.85,label,va="center")
        ax.scatter(.18,.78,s=120,fc="white",ec="#333");ax.scatter(.18,.78,s=13,fc="#333")
        ax.text(.46,.78,"Inhibition won here",va="center")
        ax.add_patch(Rectangle((4.02,.65),.49,.28,hatch="///",fc="white",ec="#555"))
        ax.text(4.69,.78,"<10% recovered locally",va="center",weight="bold")
        finish(fig,"C_map_key")
    raise SystemExit(0)


if "--lesions" in sys.argv:
    import hashlib, json
    from pathlib import Path
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    import numpy as np
    import pandas as pd

    sys.path.insert(0, str(Path(REPO) / "_ARCHIVE" / "figure_look_defaults_removed_20261113"))
    from fig3_panels_20261113 import draw_mechanism_circuit, PAPER_FAULT_MARKERS, PAL

    parts = Path(PAPER) / "FIG3_PARTS_20261108"
    physiology = parts / "FIG3_MATCHED_RECURRENT_EI_20261123.json"
    behavior = parts / "EXPORT_FIG3_PSYCHOMETRIC_FINE_ALLFAULTS_20261121.csv"
    # --standard (26 Nov 2026, paper-1 figure polish, hub CLAUDE_FIGPOLISH_FIG4_PLAN_20261126): same data, panels and layout;
    # type set to registry block PAPER1_ORIGINAL_FORM_TYPE_20261126 at the 7.4 in printed size, Arial, one marker and bar size.
    SLIDE19 = "--slide19" in sys.argv
    shape_key = "--fault-symbols" in sys.argv
    pulse_strip = "--pulse-strip" in sys.argv
    if pulse_strip and not shape_key:
        raise ValueError("The compact pulse strip uses the numbered fault-symbol version.")
    if shape_key and not SLIDE19:
        raise ValueError("The fault-symbol key uses the slide 19 circuit.")
    DENSE = "--dense" in sys.argv or SLIDE19
    SLIDE28 = "--with-slide28" in sys.argv or DENSE
    LEAN = "--lean" in sys.argv or SLIDE28
    STD = "--standard" in sys.argv or LEAN
    T = dict(letter=12, letter_y=.424, ptitle=8.5, pweight="normal", key=9.5, keydef=8.5, keyline=8, tick_x=8, tick_y=7.8,
             xlabel=8.4, legend=7.7, legend_ms=4.2, shared=7.8, ms_b=4, ms_c=4.6, el_b=1.05, el_c=1.1, circuit=None, keygap=.046)
    if STD:
        T.update(letter=10, letter_y=.428, ptitle=9, pweight="bold", key=8, keydef=7, keyline=7, tick_x=7, tick_y=7,
                 xlabel=8, legend=7, legend_ms=4.4, shared=8, ms_b=4.4, ms_c=4.4, el_b=1.1, el_c=1.1, circuit=7, keygap=.036)
    out = Path(COLLECTION) / ("FIG_03_consolidated_v54" if pulse_strip else "FIG_03_consolidated_v51" if shape_key else "FIG_03_consolidated_v50" if SLIDE19 else "FIG_03_consolidated_v41" if DENSE else "FIG_03_consolidated_v40" if SLIDE28 else "FIG_03_consolidated_v39" if LEAN else "FIG_03_consolidated_v38" if STD else "FIG_03_consolidated_v37")
    if any(out.with_suffix(ext).exists() for ext in (".png", ".pdf", ".json")):
        raise SystemExit(f"exists, will not overwrite: {out}")

    groups = (("G", "gain_half", "gain", "MD gain loss", "MD gain", G_, 23),
              ("PV", "pv_output_hypo", "pv", "PV output loss", "PV output", P_, 18),
              ("EE", "pyr_synaptic_gain_loss", "ee", "Recurrent excitation loss", "Recurrent", R_, 21))
    evidence = json.loads(physiology.read_text(encoding="utf-8"))
    recorded = {row["fault"]: row["median_within_network_normalised"][1]
                for row in evidence["postfilter_summary"] if row["family"] == "full_seq1" and row["epoch"] == "cue"}
    data = pd.read_csv(behavior)
    data = data[(data.arm == "untreated") & data.coherence.eq(.65)].copy()
    data["balanced"] = (data.look + data.listen) / 2
    if data.duplicated(["state", "net"]).any():
        raise ValueError("duplicate untreated 65% network condition")
    intact = data[data.state == "intact"].set_index("net")
    summary = {}
    for code, task, _, name, _, _, n in groups:
        rows = [row for row in evidence["rows"] if row["family"] == "full_seq1" and row["fault"] == code]
        effects = []
        for row in rows:
            a, b = (row["arms"][k] for k in ("healthy", "untreated"))
            if a["trial_identity"] != b["trial_identity"]:
                raise ValueError(f"{row['network']}: mismatched physiology trials")
            healthy = np.asarray(a["filtered_recurrent"]["cue"])
            lesion = np.asarray(b["filtered_recurrent"]["cue"])
            if np.any(healthy <= 0) or not np.isfinite(lesion).all():
                raise ValueError(f"{row['network']}: invalid normalized physiology")
            effects.append(lesion / healthy)
        fault = data[data.state == task].set_index("net")
        ref = intact.loc[fault.index]
        if (len(fault) != n or len({row["network"] for row in rows}) != n or len(rows) != n
                or not fault.machine_of_point.eq(ref.machine_of_point).all()):
            raise ValueError(f"{name}: cohort or within-network host mismatch")
        qphys = np.quantile(effects, [.25, .5, .75], axis=0).T
        if not np.isclose(qphys[2, 1], recorded[code], atol=1e-12, rtol=0):
            raise ValueError(f"{name}: filtered E/I median differs from checked summary")
        qbeh = np.quantile(fault[["balanced", "d"]] - ref[["balanced", "d"]], [.25, .5, .75], axis=0).T
        summary[code] = dict(physiology=qphys.tolist(), behavior=qbeh.tolist(), n=n)

    set_panel_type(plt)
    if STD:
        from matplotlib import font_manager
        font_dir = Path(os.environ.get("PAPER1_FONT_DIR", "C:/Windows/Fonts"))
        fonts_used = {}
        for name in ("arial.ttf", "arialbd.ttf"):
            font_manager.fontManager.addfont(str(font_dir / name))
            fonts_used[name] = hashlib.sha256((font_dir / name).read_bytes()).hexdigest()
        font_manager.findfont("Arial", fallback_to_default=False)
        plt.rcParams["font.family"] = ["Arial", "DejaVu Sans"]   # DejaVu only for glyphs Arial lacks (the circled times sign)
    fault_badge = "#bd0025"  # Slide 19's numbered red lesion markers
    if DENSE:
        W, H = 7.4, 2.80 if SLIDE19 else 2.25
        fig = plt.figure(figsize=(W, H))
        at = lambda left, bottom, w, h: fig.add_axes([left / W, bottom / H, w / W, h / H])
        if SLIDE19:
            from PIL import Image as PILImage, ImageDraw as PILDraw
            slide19 = Path(REPO) / "spiking-model-pfc-md-nov-2025/scripts/+++m_l_gating_reference/figures/FIG_01_substrate/pi_slides_20261113/slide19_image18.png"
            if hashlib.sha256(slide19.read_bytes()).hexdigest() != "ce8f707cf0eab57f2f5c9a7aa35bd6c13b1975d7feb580fd1ffbc88ecc86e9d9":
                raise ValueError("slide 19 image differs from the deck (ppt/media/image18.png)")
            art = PILImage.open(slide19).convert("RGB").crop((0, 0, 1420, 1400))
            PILDraw.Draw(art).rectangle((528, 995, 643, 1044), fill=art.getpixel((523, 1010)))
            if shape_key:
                # Slide 19 has a red numbered circle at each lesion. The first
                # sits on white; the third sits on the gray cortical background.
                brush = PILDraw.Draw(art)
                for cx, cy in ((448, 167), (1188, 463)):
                    brush.ellipse((cx-42,cy-42,cx+42,cy+42), fill=art.getpixel((cx+27,cy+43)))
                brush.line((404,167,492,167), fill=art.getpixel((390,167)), width=7)
                brush.line((1188,419,1188,508), fill=art.getpixel((1188,412)), width=7)
            circuit = at(.02, .22, 2.39, 2.36)
            circuit.imshow(np.asarray(art), interpolation="none")
            circuit.text(530, 1035, "drive = 0", color=K_, fontsize=6)
            if shape_key:
                for number, (x, y) in enumerate(((448,167), (809,853), (1188,463)), 1):
                    marker = PAPER_FAULT_MARKERS[groups[number-1][1]]
                    circuit.scatter(x,y,s=146 if number==3 else 110,marker=marker,facecolor=fault_badge,
                                    edgecolor="white",linewidth=.7,zorder=4)
                    circuit.text(x,y + (12 if number==3 else 0),str(number),fontsize=7.2,weight="bold",
                                 ha="center",va="center",color="white",zorder=5)
            circuit.axis("off")
        else:
            circuit = at(.05, .45, 2.3, 1.75)   # large enough that every 7 pt cell name fits inside its circle
            markers = [(group[2], i, group[5]) for i, group in enumerate(groups, 1)]
            draw_mechanism_circuit(circuit, font_size=12.5, md1_color="#545454", lesion_markers=markers, text_pt=7)
            circuit.set_xlim(10, 733)
            circuit.set_ylim(605, 50)
            for i, group in enumerate(groups):
                fig.text(.16 / W, (.31 - .13 * i) / H, f"{i + 1}  {group[3]}", fontsize=7, color=group[5], weight="bold")
        top = (H - .06) / H
        b_title = None if SLIDE19 else "Recurrent input to pyramidal cells during cue"
        for x_in, letter, title in ((.03, "A", None), (2.45, "B", b_title)):
            fig.text(x_in / W, top, letter, weight="bold", fontsize=10, va="top")
            if title:
                fig.text((x_in + .2) / W, top, title, weight="bold", fontsize=9, va="top")
        b = at(3.45, .5, 3.85, 1.4)
        if SLIDE19:
            b.set_visible(False)
            mechanisms = parts / "FIG3_L1_MECHANISM_VALUES_20261126.csv"
            cohorts = ("gain", "pv", "recurrent")
            measures = ("effective_recurrence", "pv_inhibition", "gain", "md2_rate", "pv_rate")
            df = pd.read_csv(mechanisms)
            ratios = df[df.arm.isin(["F", "H"]) & df.cohort.isin(cohorts)
                        & df.metric.isin(measures)].pivot(index=["cohort", "net"], columns=["metric", "arm"], values="mean")
            panel_b = {}
            for cohort, group in zip(cohorts, groups):
                panel_b[cohort] = {}
                for metric in measures:
                    values = ratios.loc[cohort, metric]
                    relative = values.F / values.H
                    if len(relative) != group[-1] or not np.isfinite(relative).all() or (relative <= 0).any():
                        raise ValueError(f"{cohort}: invalid matched {metric} ratios")
                    panel_b[cohort][metric] = np.quantile(relative, [.25, .5, .75]).tolist()

            # Numbered rows match the lesion sites in A; every mark uses its own network's intact denominator.
            fig.text(2.69/W, top, "Circuit changes during the delay", weight="bold", fontsize=9, va="top")
            fig.text(7.31/W, top, "No stimulation", ha="right", va="top", fontsize=7, color="#52565a")
            ax = at(5.28, 1.26, 2.0, 1.32) if pulse_strip else at(5.28, .40, 2.0, H-.83)
            ax.set(xlim=(-74,41), ylim=(-.55,9.2), yticks=[], xticks=[-60,-40,-20,0,20,40],
                   xlabel="Change from intact (%)")
            ax.spines["left"].set_visible(False)
            ax.axvline(0, color="#6a7074", lw=.8, ls=":", zorder=1)
            ax.tick_params(axis="x", length=2, pad=2, labelsize=7)
            if pulse_strip:
                ax.set_xlabel("Change from intact (%)", fontsize=7, labelpad=1)
            from matplotlib.transforms import blended_transform_factory
            labels = blended_transform_factory(fig.transFigure, ax.transData)
            rows = (
                ("gain", "MD gain loss", 23, 8.7,
                 (("MD2 firing", "md2_rate"), ("MD2-dependent gain", "gain"), ("Recurrent E→E current", "effective_recurrence"))),
                ("pv", "Weak PV output", 18, 5.0,
                 (("PV firing", "pv_rate"), ("PV→E inhibition", "pv_inhibition"), ("Recurrent E→E current", "effective_recurrence"))),
                ("recurrent", "Weak recurrence", 21, 1.3,
                 (("MD2-dependent gain", "gain"), ("Recurrent E→E current", "effective_recurrence"))),
            )
            for number, (cohort, title, count, y0, metrics) in enumerate(rows, 1):
                middle = y0 - (len(metrics) - 1) * .47
                if shape_key:
                    marker = PAPER_FAULT_MARKERS[groups[number-1][1]]
                    ax.scatter(2.61/W, middle+.15, transform=labels, clip_on=False, marker=marker,
                               s=151 if number==3 else 102, c=fault_badge, linewidth=0)
                fig.text(2.61/W, middle+.15 - (.09 if shape_key and number==3 else 0), str(number),
                         transform=labels, ha="center", va="center", fontsize=7, weight="bold", color="white",
                         bbox=None if shape_key else dict(boxstyle="circle,pad=.23", facecolor=fault_badge, edgecolor="none"))
                fig.text(2.76/W, middle+.15, title, transform=labels, va="center", fontsize=8, weight="bold")
                fig.text(2.76/W, middle-(.78 if pulse_strip else .50), f"n = {count}", transform=labels, va="center", fontsize=7, color="#575c60")
                for i, (name, metric) in enumerate(metrics):
                    y = y0 - i * .94
                    low, median, high = (np.asarray(panel_b[cohort][metric]) - 1) * 100
                    fig.text(5.12/W, y, name, transform=labels, ha="right", va="center", fontsize=7.5)
                    ax.errorbar(median, y, xerr=[[median-low], [high-median]], fmt="o", markersize=3.6,
                                capsize=2, color=K_, elinewidth=.9, markeredgewidth=.7, zorder=3)
            for y in (5.90,2.20):
                fig.add_artist(Line2D([2.52/W,7.31/W],[y,y],transform=labels,color="#d2d5d6",lw=.5))
            if pulse_strip:
                pulse_file = parts / "CODEX_C86_MECHANISM_20261126.json"
                payload = pulse_file.read_bytes()
                if hashlib.sha256(payload).hexdigest() != "92bd75603ea9f192d97a3923e907e9f825515f90943da5e6bd20dcfe388c4bf6":
                    raise ValueError("Pulse source differs from the recounted C86 export.")
                source_rows = json.loads(payload)["source"]
                lesions = (groups[0][1], groups[2][1])
                rosters = [{key.split("|")[0] for key in source_rows if key.endswith(f"|{f}|q50")} for f in lesions]
                matched = sorted(rosters[0] & rosters[1])
                values = pulse_levels(source_rows, matched, lesions)
                if values.shape != (15,2,2,3) or not np.isfinite(values).all():
                    raise ValueError("Incomplete matched pulse data")
                med = np.median(values, axis=0)
                pulse_data = dict(faults=lesions, arms=["off","q50"], variables=["md2_hz","gain","recurrence"],
                                  networks=matched, median=med.tolist(), delay_ms=600)
                def btext(x,y,t,**kw):
                    fig.text(x/W,y/H,t,va="center",fontsize=kw.pop("fontsize",7),**kw)
                fig.add_artist(Line2D([2.50/W,7.31/W],[.93/H,.93/H],transform=fig.transFigure,color="#abb9bd",lw=.55))
                btext(2.52,.80,"Whole-MD pulses · 130 Hz",weight="bold",fontsize=8)
                btext(4.61,.80,"15 paired networks",color="#4a5458")
                for x, filled, lab in ((6.17,False,"Off"), (6.78,True,"On")):
                    fig.add_artist(Line2D([x/W],[.80/H],transform=fig.transFigure,marker="o",mfc=K_ if filled else "white",
                                          mec=K_,ms=4.2,mew=.8,linestyle="none"))
                    btext(x+.09,.80,lab)
                marks = tuple(PAPER_FAULT_MARKERS[f] for f in lesions)
                cols = ("#127959","#926000")
                for j, (lab,mark,c) in enumerate(zip(("Gain loss","Weak recurrence"),marks,cols)):
                    y=.373-.206*j
                    fig.add_artist(Line2D([2.59/W],[y/H],transform=fig.transFigure,marker=mark,color=c,ms=5.3,linestyle="none"))
                    btext(2.69,y,lab,color=c,fontsize=7)
                for i,(x,title,limits,fmt) in enumerate((
                        (3.73,"MD2 firing (Hz)",(6.4,12.2),".1f"),
                        (4.98,"Cortical gain (×)",(.52,.88),".2f"),
                        (6.24,"E→E current (m.u.)",(.50,2.07),".2f"))):
                    btext(x+.51,.575,title,ha="center",weight="bold")
                    a=at(x,.105,1.04,.33)
                    a.set(xlim=limits,ylim=(-.30,1.30))
                    a.axis("off")
                    pulse_dumbbells(a, med[:,:,i], marks, cols, fmt, 4.0, 6.6, 3.2)

        acc, dprime = at(0, -5, .5, .5), at(0, -5, .5, .5)
        acc.set_visible(False); dprime.set_visible(False)
    else:
        fig = plt.figure(figsize=(7.4, 5.0))
        if not LEAN:
            fig.text(.045, .95, "Three circuit lesions disrupt rule-guided behavior", fontsize=13, weight="bold")
        circuit = fig.add_axes([.025, .495, .47, .404])
        markers = [(group[2], i, group[5]) for i, group in enumerate(groups, 1)]
        draw_mechanism_circuit(circuit, font_size=12.5, md1_color="#545454", lesion_markers=markers,
                               **({"text_pt": T["circuit"]} if STD else {}))
        circuit.set_xlim(10, 733)
        circuit.set_ylim(605, 50)
        definitions = ("MD2-dependent gain on pyramidal recurrence",
                       "PV inhibition onto pyramidal cells",
                       "Excitation between pyramidal cells")
        for i, (group, definition) in enumerate(zip(groups, definitions), 1):
            y = .895 - .121 * (i - 1)
            fig.text(.49, y, f"{i}   {group[3]}", fontsize=T["key"], color=group[5], weight="bold")
            if not LEAN:
                fig.text(.513, y - T["keygap"], definition, fontsize=T["keydef"])
        fig.text(.018, .895, "A", weight="bold", fontsize=T["letter"])
        if not LEAN:
            fig.text(.045, .477, "1–3: connection weakened in each lesion     ⊗: multiplicative gain     Exc: pyramidal cells", fontsize=T["keyline"])
        fig.text(.018, T["letter_y"], "B", weight="bold", fontsize=T["letter"])
        fig.text(.567, T["letter_y"], "C", weight="bold", fontsize=T["letter"])
        fig.text(.048, .428, "Recurrent inputs to pyramidal cells during cue", fontsize=T["ptitle"], weight=T["pweight"])
        fig.text(.597, .428, "Performance at 65% cue congruence", fontsize=T["ptitle"], weight=T["pweight"])

        b = fig.add_axes([.167, .147, .367, .233])
        acc = fig.add_axes([.665, .147, .14, .233])
        dprime = fig.add_axes([.839, .147, .133, .233])
    marks, offsets = ("o", "s", "D"), (.19, 0, -.19)
    for index, (code, _, _, _, label, color, n) in enumerate(groups):
        yy = 2 - index
        for (lo, md, hi), marker, off in zip(summary[code]["physiology"], marks, offsets):
            b.errorbar(md, yy + off, xerr=[[md - lo], [hi - md]], marker=marker,
                       color=color, markersize=T["ms_b"], elinewidth=T["el_b"], linestyle="none")
        for ax, (lo, md, hi) in zip((acc, dprime), summary[code]["behavior"]):
            ax.errorbar(md, yy, xerr=[[md - lo], [hi - md]], marker="o",
                        color=color, markersize=T["ms_c"], elinewidth=T["el_c"], linestyle="none")
    for ax, null, lo, hi in [(b, 1, 0, 1.85), (acc, 0, -48, 2), (dprime, 0, -4.3, .2)]:
        ax.set(xlim=(lo, hi), ylim=(-.53, 2.53))
        ax.axvline(null, color="#7f7f7f", lw=.65, linestyle="--", zorder=0)
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="x", labelsize=T["tick_x"])
        ax.tick_params(axis="y", length=0, pad=4, labelsize=T["tick_y"])
    b.set_yticks([2, 1, 0], [f"{i}  {g[4]} (n = {g[-1]})" if SLIDE19 else f"{g[4]} (n = {g[-1]})" if LEAN else f"{g[4]} ({g[-1]})"
                             for i, g in enumerate(groups, 1)])
    for tick, group in zip(b.get_yticklabels(), groups):
        tick.set_color(group[5])
    acc.set_yticks([])
    dprime.set_yticks([])
    b.set_xticks([0, .5, 1, 1.5])
    acc.set_xticks([-40, -20, 0])
    dprime.set_xticks([-4, -2, 0])
    b.set_xlabel("Relative to intact", fontsize=T["xlabel"])
    acc.set_xlabel("Δ accuracy (pp)" if LEAN else "Accuracy (pp)", fontsize=T["xlabel"])
    dprime.set_xlabel("Δ rule d′" if LEAN else "Rule d′", fontsize=T["xlabel"])
    handles = [Line2D([], [], marker=m, linestyle="none", color=K_, markersize=T["legend_ms"],
                      label=label) for m, label in zip(marks, ("Excitation", "Inhibition", "E/I ratio" if LEAN else "E / I"))]
    if DENSE:   # the upper right of B holds no data; "lesion minus intact" goes to the caption with the delta labels
        b.legend(handles=handles, loc="upper right", frameon=False, fontsize=7, handletextpad=.25, borderaxespad=.1)
    else:
        b.legend(handles=handles, ncol=3, loc="upper left", bbox_to_anchor=(-.07, -.32),
                 frameon=False, fontsize=T["legend"], columnspacing=1.0, handletextpad=.25)
        fig.text(.819, .047, "Lesion − intact" if LEAN else "Lesion minus intact", ha="center", fontsize=T["shared"])

    if LEAN and not DENSE:   # the title band is empty: crop the top 0.38 in, nothing else moves
        from matplotlib.transforms import Bbox
        crop = {"bbox_inches": Bbox.from_bounds(0, 0, 7.4, 4.62)}
    else:
        crop = {}
    fig.savefig(out.with_suffix(".pdf"), **crop)
    if SLIDE28:
        import fitz, io
        from PIL import Image as PILImage, ImageDraw as PILDraw
        slide = Path(REPO) / "spiking-model-pfc-md-nov-2025/scripts/+++m_l_gating_reference/figures/FIG_01_substrate/pi_slides_20261113" / "slide28_image25.png"
        if hashlib.sha256(slide.read_bytes()).hexdigest() != "653b2a16ef0420a43d3dd526528ba85112c8ad03457271c6653fe59394c79dc8":
            raise ValueError("slide 28 image differs from the deck (ppt/media/image25.png)")
        art = PILImage.open(slide).convert("RGB")
        if shape_key:
            import subprocess
            from tempfile import TemporaryDirectory
            lower_owner = Path(__file__).with_name("render_break_map_density.py")
            with TemporaryDirectory(prefix="paper1_fault_symbols_") as scratch:
                env = dict(os.environ, BM_METRIC="pct", BM_SIMPLE="0")
                subprocess.run([sys.executable,str(lower_owner),"--paper-panels",scratch],env=env,check=True)
                for name, box in (("C",(421,115,2097,1734)), ("D",(3903,277,5646,1573))):
                    with PILImage.open(Path(scratch)/(name+".png")) as data_panel:
                        art.paste(data_panel.convert("RGB").resize((box[2]-box[0],box[3]-box[1]),
                                  PILImage.Resampling.LANCZOS), box[:2])
                plotted = json.loads((Path(scratch)/"plotted.json").read_text())
        clear = PILDraw.Draw(art)
        for box in ((380, 0, 2700, 94), (3870, 196, 5640, 272)):
            clear.rectangle(box, fill="white")
        if SLIDE19:
            clear.rectangle((2145, 145, 3480, 1662), fill="white")
        stream = io.BytesIO(); art.save(stream, format="PNG")
        top = fitz.open(out.with_suffix(".pdf"))
        w, h0 = top[0].rect.width, top[0].rect.height
        left, slot = 9.0, w - 18.0
        h1 = slot * art.height / art.width
        doc = fitz.open(); page = doc.new_page(width=w, height=h0 + 8 + h1)
        page.show_pdf_page(fitz.Rect(0, 0, w, h0), top, 0)
        page.insert_image(fitz.Rect(left, h0 + 8, left + slot, h0 + 8 + h1), stream=stream.getvalue())
        bold_file = str(font_dir / "arialbd.ttf")
        if SLIDE19:
            x = left + slot * 2185 / art.width
            y = h0 + 8 + slot * 290 / art.width
            regular_file = str(font_dir / "arial.ttf")
            badge_rgb = tuple(int(fault_badge[i:i+2], 16) / 255 for i in (1, 3, 5))

            def legend_badge(px, py, number):
                if shape_key and number == 1:
                    page.draw_rect(fitz.Rect(px-4,py-4,px+4,py+4),color=None,fill=badge_rgb)
                elif shape_key and number == 3:
                    page.draw_polyline([(px,py-5.2),(px+5.4,py+4.1),(px-5.4,py+4.1),(px,py-5.2)],color=None,fill=badge_rgb)
                else:
                    page.draw_circle((px, py), 4.0, color=None, fill=badge_rgb)
                page.insert_text((px-1.7, py+(3 if shape_key and number==3 else 2.1)), str(number), fontsize=6.2, color=(1, 1, 1),
                                 fontname="slideArialBold", fontfile=bold_file)

            for j, label in enumerate(("Fault", f"MD gain loss (n = {groups[0][-1]})",
                                       f"Weak PV output (n = {groups[1][-1]})", f"Weak recurrence (n = {groups[2][-1]})",
                                       "Fill: lost accuracy recovered", "<25%", "50–75%",
                                       "Dot: MD inhibition best", "Background: best MD input")):
                indent = 22 if j in (1, 2, 3) else 11 if j in (5, 6) else 0
                page.insert_text((x + indent, y + 9.5 * j), label, fontsize=7, fontname="slideArial", fontfile=regular_file)
                if j in (1, 2, 3):
                    legend_badge(x + (3 if shape_key else 15), y + 9.5 * j - 2.3, j)
            if not shape_key:
                yy = y + 9.5 - 2.3
                page.draw_circle((x + 3, yy), 2.8, color=(.12,)*3, width=.65)
                yy += 9.5
                page.draw_rect(fitz.Rect(x + .2, yy - 2.8, x + 5.8, yy + 2.8), color=(.12,)*3, width=.65)
                yy += 9.5
                page.draw_polyline([(x, yy + 2.7), (x + 3, yy - 3), (x + 6, yy + 2.7), (x, yy + 2.7)],
                                   color=(.12,)*3, width=.65)
            for j, (first, second, right) in enumerate(((1., .70, "25–50%"), (.45, .08, "≥75%")), 5):
                yy = y + 9.5 * j
                page.draw_circle((x + 3, yy - 2.3), 2.8, color=(.12,)*3, fill=(first,)*3, width=.65)
                page.draw_circle((x + 44, yy - 2.3), 2.8, color=(.12,)*3, fill=(second,)*3, width=.65)
                page.insert_text((x + 52, yy), right, fontsize=7, fontname="slideArial")
            for j, (color, label) in enumerate((((.38, .52, .64), "MD inhibition"),
                                                ((.38, .61, .39), "Cue excitation"),
                                                ((.91, .72, .27), "Choice excitation"))):
                yy = y + 9.5 * (9 + j)
                page.draw_rect(fitz.Rect(x, yy - 5, x + 9, yy), color=None, fill=color)
                page.insert_text((x + 12, yy), label, fontsize=7, fontname="slideArial")
            page.insert_text((x, y + 114), "Hatch: <10% recovered", fontsize=7, fontname="slideArial")
            # The sweep key uses the same numbered fault badges AND line markers as its data.
            page.draw_rect(fitz.Rect(214, h0 + 153, 382, h0 + 197), color=None, fill=(1, 1, 1))
            page.insert_text((214, h0 + 160), "Line color: imposed fault", fontsize=6.5,
                             fontname="slideArial", fontfile=regular_file)
            sweep_legend = []
            for vertical_offset, number, task, dashed, label in (
                (167., 2, groups[1][1], False, "Weak PV output (18 networks)"),
                (178., 3, groups[2][1], False, "Weak recurrence (21 networks)"),
                (189., 3, groups[2][1], True, "Weak recurrence, choice-timed input"),
            ):
                cy = h0 + vertical_offset
                legend_badge(222, cy, number)
                color = matplotlib.colors.to_rgb(PAL["MD1" if number==2 else "SOM"])
                page.draw_line((229,cy),(240,cy),color=color,width=1.2,dashes="[2 1] 0" if dashed else None)
                if PAPER_FAULT_MARKERS[task] == "o":
                    page.draw_circle((234.5,cy),.9,color=None,fill=color)
                else:
                    page.draw_polyline([(234.5,cy-1.2),(235.7,cy+1),(233.3,cy+1),(234.5,cy-1.2)],color=None,fill=color)
                page.insert_text((244, cy + 2.1), label, fontsize=6.5, fontname="slideArial")
                sweep_legend.append(dict(number=number,fault=task,marker=PAPER_FAULT_MARKERS[task],
                                         networks=groups[number-1][-1],linestyle="dashed" if dashed else "solid"))
        for letter, x_px in ((("C", 0), ("D", 3880)) if DENSE else (("D", 0), ("E", 3880))):
            page.insert_text((left + slot * x_px / art.width - (6 if x_px == 0 else 0), h0 + 8 + 9), letter,
                             fontsize=10, fontname="slideArialBold", fontfile=bold_file)
        top.close()
        doc.save(out.with_suffix(".pdf"), garbage=4, deflate=True)
        doc[0].get_pixmap(dpi=600).save(out.with_suffix(".png"))
        doc.close()
    else:
        fig.savefig(out.with_suffix(".png"), dpi=600, **crop)
    source = (physiology, behavior, Path(__file__), Path(REPO) / "paper_workspace/FIG3_PARTS_20261108/_draft_map_scripts_20261113/fig3_panels_20261113.py")
    if SLIDE28:
        source = source + (Path(REPO) / "spiking-model-pfc-md-nov-2025/scripts/+++m_l_gating_reference/figures/FIG_01_substrate/pi_slides_20261113" / "slide28_image25.png",)
    if SLIDE19:
        source = source + (slide19, mechanisms)
    extra = {"type_standard": "PAPER1_ORIGINAL_FORM_TYPE_20261126", "type_pt": T, "fonts_sha256": fonts_used} if STD else {}
    if shape_key:
        source += (lower_owner, *(parts / n for n in ("BREAKMAP_PC_SCORES_20261118.csv", "EXPORT_COMMONMENU_ACC_SPLITHALF_20261118.csv",
                   "EXPORT_PV_VS_EE_TREATMENT_CONTRAST_20261116.csv", "FIG3_OPEN_DESCRIPTION_20261113_TABLE.npz",
                   "TARGET_break_cluster_20261113.json", "FIG3_CLUSTER_SIGNATURE_PER_STATE_20261113.npz")),
                   Path(COLLECTION)/"review_20261115/FIG_03_integrated_v55.json")
        if any(plotted["faults"].count(g[1]) != g[-1] for g in groups):
            raise ValueError("Figure 3 fault-key counts differ from plotted states")
        extra.update(fault_markers=PAPER_FAULT_MARKERS, plotted_lower_panels=plotted, additional_flag="--fault-symbols",
                     fault_legend=[dict(number=i,fault=g[1],marker=PAPER_FAULT_MARKERS[g[1]],networks=g[-1])
                                   for i,g in enumerate(groups,1)], sweep_legend=sweep_legend)
    if pulse_strip:
        source += (pulse_file,)
        extra.update(additional_flag="--fault-symbols --pulse-strip", panel_B_pulse_absolute=pulse_data)
    with out.with_suffix(".json").open("w", encoding="utf-8") as handle:
        json.dump({"figure": out.name, "mode": "render_fig3_consolidated.py --lesions" + (" --slide19" if SLIDE19 else " --dense" if DENSE else " --with-slide28" if SLIDE28 else " --lean" if LEAN else " --standard" if STD else ""), **extra,
                   "summary_order": "25th percentile, median, 75th percentile of within-network contrasts",
                   "physiology_order": ["excitation", "inhibitory magnitude", "E/I"],
                   "behavior_order": ["balanced accuracy points", "rule d prime"],
                   "panels": {"A": "Imposed lesion locations on a shared circuit, as in reference slide 19",
                              "B": ("Unstimulated delay changes in the three lesion cohorts, median and IQR relative to matched intact. Lower strip: absolute MD2 firing, cortical gain and effective recurrent current, median with pulses off and on in 15 matched gain-loss / weak-recurrence networks." if pulse_strip else "Three fault rows keyed to A. Percent change during the unstimulated 600-ms delay relative to the same intact network. Dots show network medians and whiskers span the central 50% of networks. Recurrent E-to-E current and PV-to-E inhibition are currents delivered to pyramidal cells.") if SLIDE19 else "Paired filtered recurrent synaptic inputs, cue, no current",
                              "C": "Model circuit state and descriptive tested-input map" if SLIDE19 else "Unstimulated fault minus intact, same checkpoint and 65% cue congruence",
                              **({"D": "Fixed whole-MD input comparison from slide 28"} if SLIDE19 else {})},
                   "points_are": "network medians with IQR, n by lesion; calibration used accuracy",
                   "sources_sha256": {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in source},
                   "values": summary, **({"panel_B_matched_delay_ratios": panel_b} if SLIDE19 else {})}, handle, indent=1)
    raise SystemExit(0)


# Paper 1 Fig. 4 uses the existing Fig. 3 compensation panels and common palette.
if "--repair" in sys.argv:
    import hashlib, json
    from pathlib import Path
    import fitz
    from matplotlib import font_manager
    from PIL import Image, ImageDraw, ImageFont
    import pandas as pd

    width, margin, letter_height, gap = 5400, 90, 110, 42
    if "--bars" in sys.argv or "--absolute" in sys.argv:
        # Both forms use the same registered C drawing and preserve the existing A/B artwork.
        absolute = "--absolute" in sys.argv
        mode = "absolute" if absolute else "bars"
        current = Path(sys.argv[sys.argv.index("--"+mode) + 1])
        source = current / ("60_FIG_04_repair_v20.png" if absolute else "60_FIG_04_repair_v19.png")
        summary = (Path(PAPER) / "FIG3_PARTS_20261108/FIG5_ABSOLUTE_BEHAVIOUR_20261201.json" if absolute
                   else current / "60_FIG_04_repair_v17.json")
        pins = {source.name: "fa70b4a37144e743ad6654e9ff298d35c60b09af02a006057f9bab22c08f3b7e" if absolute
                            else "cec7af1f05996a513f30ea3647a2717176c639fae7338e2671353467bcf18865",
                summary.name: "b308a7cb5cdbc4f0f608efa5573acbff482319b19c1b31b0a9619af587d11e87" if absolute
                             else "907c13d03d335d68c4389c0940ee153cf516dec256975e702e1108caeb11b301"}
        for path in (source, summary):
            if hashlib.sha256(path.read_bytes()).hexdigest() != pins[path.name]:
                raise ValueError(f"Figure 5 source changed: {path}")
        out = current / ("60_FIG_04_repair_v24" if absolute else "60_FIG_04_repair_v20")
        if any(out.with_suffix(e).exists() for e in (".png", ".pdf", ".json")):
            raise FileExistsError(out)
        data = json.loads(summary.read_text(encoding="utf-8"))
        values = data["rows"] if absolute else data["values"]["paired_behavioral_estimates"]
        if [(r["n_lesion"], r["n_intact"]) for r in values] != [(23, 25), (18, 18), (21, 21), (21, 21)]:
            raise ValueError("Figure 5C cohort changed")
        import matplotlib.pyplot as plt
        font_dir = Path(os.environ.get("PAPER1_FONT_DIR", "C:/Windows/Fonts"))
        for name in ("arial.ttf", "arialbd.ttf"):
            font_manager.fontManager.addfont(str(font_dir / name))
        set_panel_type(plt); plt.rcParams["font.family"] = "Arial"
        with Image.open(source) as old:
            assembled = old.convert("RGB")
        plot = compensation_plot(Image, values, width - 2 * margin, mode)
        neural = None
        if absolute:
            from io import BytesIO
            coherence = Path(PAPER) / "FIG3_PARTS_20261108/FIG5_MATCHED_COHERENCE_20261201.json"
            coherence_sha = "af396b2d7d46a2d4dc5744e9a9f4627a0861f19e01122b50f8ce5cf524b0b022"
            if hashlib.sha256(coherence.read_bytes()).hexdigest() != coherence_sha:
                raise ValueError("Figure 5 paired-coherence source changed")
            coh = json.loads(coherence.read_text(encoding="utf-8"))["summary"]
            pairs = (("gain|gain_half", "gain|healthy", 23),
                     ("PV|pv_output_hypo", "PV|healthy", 18),
                     ("C41|pyr_synaptic_gain_loss", "C41|healthy", 21),
                     ("D5|pyr_synaptic_gain_loss", "D5|healthy", 21))
            fig, axes = plt.subplots(1, 4, figsize=((width - 2 * margin) / (10.135 * 72), .92), sharey=True)
            fig.subplots_adjust(left=.065, right=.995, top=.67, bottom=.22, wspace=.22)
            fig.text(.065, .97, "Simulated 4–8 Hz MD–PFC coherence (on − off)", fontsize=8, va="top")
            for i, (ax, (lesion, intact, n), row) in enumerate(zip(axes, pairs, values)):
                for y, key, filled in ((1, lesion, True), (0, intact, False)):
                    record = coh[key]
                    m = record["measures"]["primary"]
                    if record["n"] != n or not (m["lo"] <= m["delta"] <= m["hi"]):
                        raise ValueError(f"Invalid matched coherence estimate: {key}")
                    ax.hlines(y, m["lo"], m["hi"], color=row["color"], lw=.8)
                    ax.vlines((m["lo"], m["hi"]), y-.10, y+.10, color=row["color"], lw=.8)
                    ax.plot(m["delta"], y, "o", ms=3.6, mfc=row["color"] if filled else "white",
                            mec=row["color"], mew=.8)
                ax.axvline(0, color="#777777", lw=.55)
                ax.set(xlim=(-.15, .15), ylim=(-.5, 1.5), xticks=(-.1, 0, .1),
                       xticklabels=("−.1", "0", "+.1"))
                ax.set_title(f"n={n}", fontsize=7, pad=1)
                ax.set_yticks((1, 0), ("Lesion", "Intact"))
                ax.tick_params(axis="x", labelsize=6.5, length=2, pad=1)
                ax.tick_params(axis="y", labelsize=6.5, length=0, labelleft=(i == 0))
                ax.spines[["top", "right", "left"]].set_visible(False)
            stream = BytesIO(); fig.savefig(stream, format="png", dpi=72 * 10.135)
            plt.close(fig); neural = Image.open(stream).convert("RGB")
        if abs(plot.width - (width-2*margin)) > 2:
            raise ValueError("Figure 5C width changed")
        top = assembled.height - margin - 912
        badge_boxes = []
        if absolute:
            preserved = assembled.crop((0,0,width,top))
            assembled = Image.new("RGB", (width,top+plot.height+neural.height+margin), "white")
            assembled.paste(preserved, (0,0))
            draw = ImageDraw.Draw(assembled)
            badge_font = ImageFont.truetype(str(font_dir / "arialbd.ttf"), 61)
            for cx,cy,shape,number in ((792,1940,"square","1"), (4984,2230,"triangle","3")):
                box = (cx-44,cy-44,cx+45,cy+45); badge_boxes.append(box)
                draw.rectangle(box, fill="white")
                if shape == "square":
                    draw.rectangle((cx-35,cy-35,cx+35,cy+35), fill="#bd0025", outline="white", width=3)
                else:
                    draw.polygon(((cx,cy-43),(cx-43,cy+36),(cx+43,cy+36)), fill="#bd0025", outline="white", width=3)
                draw.text((cx,cy+(3 if shape=="square" else 10)), number, font=badge_font, fill="white", anchor="mm")
            # Replace the slide's electrode with the directly imposed model conductance.
            pv_delivery_box = (1868, 2250, 2308, 2492)
            x0, y0, _, y1 = pv_delivery_box
            backdrop = assembled.crop((x0, 2330, 2297, 2331))
            assembled.paste(backdrop.resize((2297 - x0, y1 - y0)), (x0, y0))
            draw.line((x0 + 5, 2369, 2307, 2369), fill="#1f4fd8", width=12)
            input_font = ImageFont.truetype(str(font_dir / "arial.ttf"), 49)
            draw.multiline_text((x0 + 5, 2393), "GABA-A\nconductance", font=input_font,
                                fill="#333333", spacing=1)
        assembled.paste(plot, (margin, top))
        if neural is not None:
            assembled.paste(neural, (margin, top + plot.height))
        assembled.save(out.with_suffix(".png"), dpi=(600, 600))
        with fitz.open() as doc:
            page = doc.new_page(width=7.4 * 72, height=7.4 * 72 * assembled.height / width)
            page.insert_image(page.rect, filename=str(out.with_suffix(".png")))
            doc.save(out.with_suffix(".pdf"), deflate=True)
        meta = dict(mode=f"--repair --{mode} CURRENT", source_sha256=pins,
                    replaced_box=[margin,top,width-margin,top+plot.height],
                    paired_behavioral_estimates=values, baseline=0,
                    fault_markers=["square","circle","triangle","triangle"], new_simulations=False)
        if absolute:
            meta.update(badge_boxes=badge_boxes, metric=data["metric"], estimator=data["estimator"],
                        protocol_scope=data["protocol_scope"],
                        neural_strip=dict(source_sha256=coherence_sha, measure="paired on-minus-off 4–8 Hz coherence",
                                          pairs=pairs, summary={key: coh[key]["measures"]["primary"]
                                                          for lesion, intact, _ in pairs for key in (lesion, intact)}),
                        condition_encoding="Gray no input; fault color with input; lesion and intact on separate x positions",
                        panel_A="pixel-identical to v20", panel_B="PV input uses model GABA-A conductance", pv_delivery_box=pv_delivery_box, data_changed=False)
        else:
            meta.update(interval="Unchanged 95% network-bootstrap intervals",
                        condition_encoding="Filled lesion; white with colored outline intact",
                        panels_A_B="pixel-identical to v19",data_changed=False)
        out.with_suffix(".json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        print(f"Figure 5 {out.name}: C = {mode}; original cohorts and inputs retained")
        raise SystemExit(0)

    if "--accuracy-only" in sys.argv:
        import io
        import matplotlib.pyplot as plt
        current = Path(sys.argv[sys.argv.index("--accuracy-only") + 1])
        source = current / "60_FIG_04_repair_v17.png"
        summary = current / "S07_treatment_cue_curves_v01.json"
        pins = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (source, summary)}
        if list(pins.values()) != ["f5b9e75fe56458c374228de9deb2350dc2bb80e3586a997c84d45c3f39fe2fa8",
                                  "ebda94b7f4e842d0a5d35e862840b1cd2d84627db6fcb31f8936a158fc6877a5"]:
            raise ValueError("Figure 5 or the recounted cue-curve summary changed")
        out = current / "60_FIG_04_repair_v19"
        if "--pathway-holds" in sys.argv or any(out.with_suffix(e).exists() for e in (".png", ".pdf", ".json")):
            raise ValueError("Accuracy-only edit must not replace pathway panels or overwrite a version")
        record = json.loads(summary.read_bytes())
        assert record["fault_order"] == ["gain", "PV", "recurrent"] and record["networks"] == [23, 18, 21]
        curves = {int(c): v for c, v in record["data"].items()}
        cues = sorted(curves)
        assert cues == [55, 65, 80]
        font_dir = Path(os.environ.get("PAPER1_FONT_DIR", "C:/Windows/Fonts"))
        for name in ("arial.ttf", "arialbd.ttf"):
            font_manager.fontManager.addfont(str(font_dir / name))
        set_panel_type(plt)
        plt.rcParams.update({"font.family": "Arial", "font.size": 7, "axes.titlesize": 8,
                             "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7})
        px_per_pt = 10.135
        a_top, a_height = margin + letter_height, int(1.6 * 72 * px_per_pt)
        fig, axes = plt.subplots(1, 3, sharey=True,
                                 figsize=((width - 2 * margin) / px_per_pt / 72, a_height / px_per_pt / 72))
        fig.subplots_adjust(left=.075, right=.985, bottom=.25, top=.78, wspace=.22)
        titles = [f"{name} (n = {n})" for name, n in zip(
            ("MD gain loss", "PV output loss", "Recurrent loss"), record["networks"])]
        cue_accuracy_row(axes, curves, cues, record["condition_order"][:3],
                         [(K_, "--", "None"), (G_, "-", "o"), (S_, "-", "o")],
                         titles, fault_markers=("s", "o", "^"), open_arms=())
        for ax in axes:
            ax.set(xlim=(52, 83), xticks=cues, ylim=(45, 105))
        axes[0].set_ylabel("Balanced accuracy (%)")
        fig.text(.53, .025, "Cue congruence (%)", ha="center", fontsize=8)
        fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=3,
                   frameon=False, fontsize=7, bbox_to_anchor=(.54, 1.035))
        stream = io.BytesIO()
        fig.savefig(stream, format="png", dpi=72 * px_per_pt)
        plt.close(fig)
        with Image.open(source) as old, Image.open(stream) as row:
            assembled = old.convert("RGB")
            assembled.paste(row.convert("RGB").resize((width - 2 * margin, a_height), Image.Resampling.LANCZOS),
                            (margin, a_top))
            assert assembled.crop((0, a_top + a_height, width, assembled.height)).tobytes() == old.convert("RGB").crop(
                (0, a_top + a_height, width, old.height)).tobytes(), "B/C artwork changed"
        assembled.save(out.with_suffix(".png"), dpi=(600, 600))
        with fitz.open() as doc:
            page = doc.new_page(width=7.4 * 72, height=7.4 * 72 * assembled.height / width)
            page.insert_image(page.rect, filename=str(out.with_suffix(".png")))
            doc.save(out.with_suffix(".pdf"), deflate=True)
        out.with_suffix(".json").write_text(json.dumps(dict(
            mode="--repair --accuracy-only CURRENT", source_sha256=pins, replaced_box=[margin, a_top, width-margin, a_top+a_height],
            fault_order=record["fault_order"], networks=record["networks"], cue_congruence=cues,
            condition_order=record["condition_order"][:3], data=record["data"],
            panels_B_C="pixel-identical to v17", uncertainty="Condition medians only; no intervals inferred"), indent=2))
        print("Figure 5 v19: A = three existing accuracy curves; B/C pixel-identical to v17")
        raise SystemExit(0)

    # --standard (26 Nov 2026, paper-1 polish, hub CLAUDE_FIGPOLISH_FIG5_PLAN_20261126): same data and layout as v09; Arial at the
    # PAPER1_ORIGINAL_FORM_TYPE_20261126 sizes. The page prints 5400 px across 532.8 pt, so 1 pt = 10.135 px.
    LEAN = "--lean" in sys.argv
    STD = "--standard" in sys.argv or LEAN
    MD1_21 = "--md1-21" in sys.argv   # 26 Nov 2026: C's MD1 row at all 21 eligible networks (implies --compact); PAPER1_D5 = path of D5_RESULTS.json
    show_holds = "--pathway-holds" in sys.argv
    if show_holds and not MD1_21:
        raise ValueError("--pathway-holds uses the --md1-21 paper layout")
    COMPACT5 = "--compact" in sys.argv or MD1_21
    BALANCED5 = "--balanced" in sys.argv or COMPACT5
    DENSE5 = "--dense" in sys.argv or BALANCED5
    SLIDE38 = "--with-slide38" in sys.argv or DENSE5
    PLOTB = "--plot-b" in sys.argv or SLIDE38
    LEAN = LEAN or PLOTB
    STD = STD or PLOTB
    version = "v18" if show_holds else "v17" if MD1_21 else "v16" if COMPACT5 else "v15" if BALANCED5 else "v14" if DENSE5 else "v13" if SLIDE38 else "v12" if PLOTB else "v11" if LEAN else "v10" if STD else "v09"
    output = Path(COLLECTION).parent / "figure_4_panel_collection" / f"FIG_04_repair_{version}"
    if any(output.with_suffix(ext).exists() for ext in (".png", ".pdf", ".json")):
        raise SystemExit(f"exists, will not overwrite: {output}")

    sources = {}
    evidence_dir = Path(PAPER) / "FIG3_PARTS_20261108"

    def evidence(name):
        path = evidence_dir / name
        sources[name] = hashlib.sha256(path.read_bytes()).hexdigest()
        return path

    font = font_manager.findfont
    regular = font(font_manager.FontProperties(family="DejaVu Sans"))
    bold = font(font_manager.FontProperties(family="DejaVu Sans", weight="bold"))
    text_px, fonts_used, letter_px = None, {}, 102
    if STD:
        import matplotlib.pyplot as plt
        font_dir = Path(os.environ.get("PAPER1_FONT_DIR", "C:/Windows/Fonts"))
        for name in ("arial.ttf", "arialbd.ttf"):
            font_manager.fontManager.addfont(str(font_dir / name))
            fonts_used[name] = hashlib.sha256((font_dir / name).read_bytes()).hexdigest()
        font_manager.findfont("Arial", fallback_to_default=False)
        plt.rcParams["font.family"] = ["Arial", "DejaVu Sans"]
        regular, bold = str(font_dir / "arial.ttf"), str(font_dir / "arialbd.ttf")
        text_px, letter_px = dict(regular=71, bold=71, name=81), 101   # 7 pt, 7 pt bold, 8 pt bold lesion names; 10 pt letters
    from tempfile import TemporaryDirectory

    psycho_data = json.loads(evidence("FIG3_PSYCHOMETRIC_FINE_ALLFAULTS_20261121.json").read_text(encoding="utf-8"))
    intact_networks = psycho_data["per_fault"]["gain_half"]["networks"]
    cue_levels = psycho_data["coherences"]
    intact_rows = pd.read_csv(evidence("EXPORT_FIG3_PSYCHOMETRIC_FINE_ALLFAULTS_20261121.csv"),
                              dtype={"coherence": str})
    intact_rows = intact_rows.loc[(intact_rows["state"] == "intact") & (intact_rows["arm"] == "untreated")
                                  & intact_rows["net"].isin(intact_networks)]
    intact_scores = intact_rows.pivot(index="net", columns="coherence", values="d").reindex(
        index=intact_networks, columns=cue_levels
    )
    if intact_scores.isna().any().any():
        raise ValueError("Missing intact d-prime for a gain-loss network or cue level")
    intact_dprime = intact_scores.median(axis=0).tolist()
    with TemporaryDirectory(prefix="paper1_gain_psy_") as scratch:
        psych_path = Path(scratch) / "gain_psychometric.png"
        fine_cue_panel(psycho_data, os.fspath(psych_path), gain_only=True, intact_dprime=intact_dprime, standard=STD, lean=LEAN, dense="balanced" if BALANCED5 else DENSE5)
        with Image.open(psych_path) as rendered:
            psychometric = rendered.convert("RGB")
        psych_values = json.loads(psych_path.with_suffix(".json").read_text(encoding="utf-8"))
    if show_holds:
        import numpy as np
        sys.path.insert(0, str(Path(REPO) / "_ARCHIVE/figure_look_defaults_removed_20261113"))
        from fig3_panels_20261113 import draw_mechanism_circuit, PAPER_FAULT_MARKERS, PAL
        names = ("S07_treatment_cue_curves_v01.json", "c78_clockfree_gain_hold.json", "D4_SCORE.json",
                 "C47_MD1_GAINHOLD_RESULTS_20261128.json")
        expected = ("ebda94b7f4e842d0a5d35e862840b1cd2d84627db6fcb31f8936a158fc6877a5",
                    "df3f5093f4f00d447b4d644af76fdfe18af1951f0cd8ea6dd34261bad3a94c70",
                    "d2510c18d1fdba06b1d6c7c3f57f5eebf4cd0f5d13385554872336edd2c60507",
                    "ef7c6836cf707a96570a7dc3cff14aad103390bf95901122d5ac9c3399edc8dd")
        records = []
        for name, pin in zip(names, expected):
            raw = (Path(os.environ["PAPER1_HOLD_DATA"])/name).read_bytes()
            if hashlib.sha256(raw).hexdigest() != pin:
                raise ValueError(f"Changed cue or pathway evidence: {name}")
            sources[name] = pin
            records.append(json.loads(raw))
        s7, gain, pv, rec = records
        def estimates(record, keys):
            return [[record[k]["dprime"]["median"], *record[k]["dprime"]["ci95"]] for k in keys]
        holds = [[gain["final128"]["q100"][k]["intervals"]["dprime"] for k in ("stim_minus_off","hold_minus_off")],
                 estimates(pv["primary"], ("U-F","B-F")), estimates(rec["summary"], ("U-F","P-F","G-F"))]
        fig, axes = plt.subplots(3,3,figsize=(7.4,6.1),gridspec_kw={"height_ratios":[1.2,1.1,1]})
        fig.subplots_adjust(left=.115,right=.985,bottom=.08,top=.905,wspace=.21,hspace=.54)
        labels = ("MD gain loss", "Weak PV output", "Weak recurrence")
        treatments = ("Excite both MD populations", "Inhibit both MD populations", "Suppress MD1 only")
        paths = ("Cortical gain rises","Cortical gain falls","PV inhibition falls")
        cues = [55,65,80]
        styles = [("#3d4249","--","s"),("#a64b22","-","o"),("#175796","-","o"),("#6e829c",":","s")]
        # Condition is encoded by line style, throughout the three cue curves.
        for col, (title, marker) in enumerate(zip(labels, PAPER_FAULT_MARKERS.values())):
            a,b,c = axes[:,col]
            a.set_title(f"{title} (n = {s7['networks'][col]})",fontweight="bold",fontsize=8)
            a.scatter(.07,1.08,transform=a.transAxes,marker=marker,s=32,c="#bd0025",clip_on=False)
            for arm,(ink,style,_) in enumerate(styles):
                vals = [s7["data"][str(cue)][col][0][arm] for cue in cues]
                a.plot(cues, vals, color=ink, ls=style, lw=1.4,marker=marker,ms=3.4,
                       mfc="white" if arm in (0,1) else ink,label=s7["condition_order"][arm])
            a.set(xticks=cues, xlim=(52,83), ylim=(48,102), yticks=[50,75,100])
            if col==1: a.set_xlabel("Cue samples supporting the instruction (%)")
            b.set_title(treatments[col],fontsize=8,fontweight="bold",pad=1.5)
            draw_mechanism_circuit(b, gone=("gain","pv","ee")[col], stim="+" if col==0 else "−", show_input=False,
                                   path=("gain",) if col<2 else ("pv",), font_size=6.5,text_pt=6.3)
            b.set_xlim(0,735);b.set_ylim(605,50)
            for yy in ((220,470) if col<2 else (470,)):
                b.annotate("",xy=(71,yy),xytext=(7,yy),arrowprops=dict(arrowstyle="-|>",lw=1.8,
                           color="#b65b00" if col==0 else "#2456af"),zorder=9)
            b.text(.5,-.065,paths[col],ha="center",transform=b.transAxes,fontsize=7.4)
            tick = ("Free","Gain held") if col<2 else ("Free","PV held","Gain held")
            c.axhline(0,color="#777",lw=.65)
            for k,(median,low,high) in enumerate(holds[col]):
                c.errorbar(k,median,yerr=[[median-low],[high-median]],fmt=marker,ms=5,capsize=2.7,lw=1.2,
                           color="#175796" if k==0 else "#424a52",mfc="#175796" if k==0 else "white")
            c.set(xticks=range(len(tick)),xticklabels=tick,xlim=(-.5,len(tick)-.5),ylim=(-1.18,1.48),yticks=[-1,0,1])
            c.set_title(f"Same input, n = {(23,18,16)[col]}",fontsize=7.5,pad=2)
        for row,title in enumerate(("A","B","C")):
            fig.text(.012,axes[row,0].get_position().y1+.01,title,fontsize=10,weight="bold")
        axes[0,0].set_ylabel("Balanced accuracy (%)")
        axes[2,0].set_ylabel("Change in rule d′")
        fig.legend(*axes[0,0].get_legend_handles_labels(),loc="upper center",ncol=4,frameon=False,fontsize=7)
        for ext in (".pdf",".png"):
            fig.savefig(output.with_suffix(ext),dpi=420)
        plt.close(fig)
        meta = dict(mode="--repair --md1-21 --pathway-holds",sources_sha256=sources,across_cues=s7["data"],
                    cue_networks=s7["networks"],hold_networks=[23,18,16],free_then_held_dprime=holds,
                    held_pathways=[["gain"],["gain"],["PV inhibition","gain"]],fault_markers=PAPER_FAULT_MARKERS)
        output.with_suffix(".json").write_text(json.dumps(meta,indent=1))
        # Retain the nine-point cue-weighted comparison and the paired three-point
        # benefits together in S7; the four absolute-condition medians now appear in A.
        sup = output.parent/"S07_treatment_cue_curves_v02"
        if any(sup.with_suffix(ext).exists() for ext in (".png",".pdf",".json")): raise FileExistsError(sup)
        fig = plt.figure(figsize=(7.4,4.6))
        top = fig.add_axes([.035,.47,.95,.52]);top.imshow(psychometric);top.axis("off")
        fig.text(.012,.96,"A",weight="bold",fontsize=10);fig.text(.012,.43,"B",weight="bold",fontsize=10)
        for col,title in enumerate(labels):
            ax=fig.add_axes([.095+.307*col,.12,.255,.25])
            mid,lo,hi=np.asarray([s7["data"][str(v)][col][1] for v in cues]).T
            ax.axhline(0,color="#777",lw=.65)
            ax.errorbar(cues,mid,yerr=[mid-lo,hi-mid],fmt=list(PAPER_FAULT_MARKERS.values())[col],color="#175796",capsize=2.5)
            ax.set(xticks=cues,xlim=(52,83),ylim=(-3,18),yticks=[0,8,16],title=title)
            if col==0:ax.set_ylabel("Treatment gain\n(percentage points)")
        fig.text(.52,.025,"Cue samples supporting the instruction (%)",fontsize=8,ha="center")
        for ext in (".pdf",".png"):
            fig.savefig(sup.with_suffix(ext),dpi=420)
        plt.close(fig)
        sup.with_suffix(".json").write_text(json.dumps(dict(sources_sha256=sources,gain_cue_weighted=psych_values,
                paired_benefit={k:[v[1] for v in rows] for k,rows in s7["data"].items()}),indent=1))
        raise SystemExit(0)
    clamp = pd.read_csv(evidence("EXPORT_MDGAIN_FREEZE_FOR_CODEX_20261115.csv"))
    pathway, _, cue, checks = draw_recurrent_pathway_panel(
        Image, ImageDraw, ImageFont, evidence, clamp, width, margin, regular, bold, repair=True, text_px=text_px
    )
    claims_path = Path(os.environ.get("PAPER1_CLAIMS", Path.home()
                       / "OneDrive/Desktop/SNN/CONNECTED_TEST_MINIMAL_20261105"
                       / "28_PAPER1_MECHANISM_CLAIMS_AND_EVIDENCE.md"))
    claims_bytes = claims_path.read_bytes()
    sources[claims_path.name] = hashlib.sha256(claims_bytes).hexdigest()
    pathway, paired_effects, pv_accuracy = append_compensation_estimates(
        pathway, claims_bytes.decode("utf-8-sig"), Image, ImageDraw, ImageFont, regular, bold, text_px=text_px, as_plot=PLOTB, plot_only="compact" if COMPACT5 else "balanced" if BALANCED5 else DENSE5,
        md1_full=json.loads(Path(os.environ["PAPER1_D5"]).read_text(encoding="utf-8")) if MD1_21 else None
    )
    if MD1_21:
        sources["D5_RESULTS.json"] = hashlib.sha256(Path(os.environ["PAPER1_D5"]).read_bytes()).hexdigest()
    panels = [psychometric, pathway]
    if SLIDE38:
        slide = evidence_slide = Path(REPO) / "spiking-model-pfc-md-nov-2025/scripts/+++m_l_gating_reference/figures/FIG_01_substrate/pi_slides_20261113" / "slide38_image35.png"
        if hashlib.sha256(slide.read_bytes()).hexdigest() != "f8eab7a9cc420f9ebcd166303a3088e990767f8531c9ae85e5c59d15faa9119d":
            raise ValueError("slide 38 image differs from the deck (ppt/media/image35.png)")
        sources["slide38_image35.png"] = hashlib.sha256(slide.read_bytes()).hexdigest()
        art = Image.open(slide).convert("RGB")
        circuits, key = art.crop((0, 500, art.width, 1985)), art.crop((0, 2600, art.width, 2770))
        ImageDraw.Draw(key).rectangle((4300, 0, key.width, key.height), fill="white")
        head = 120
        strip = Image.new("RGB", (art.width, head + circuits.height + key.height), "white")
        strip.paste(circuits, (0, head)); strip.paste(key, (0, head + circuits.height))
        scale = (width - 2 * margin) / art.width
        name_font = ImageFont.truetype(bold, round(81 / scale))
        for x_px, (label_text, ink) in zip((160, 1955, 3750), (("MD gain loss", G_), ("PV output loss", P_),
                                                              ("Recurrent excitation loss", R_))):
            ImageDraw.Draw(strip).text((x_px, 10), label_text, font=name_font, fill=ink)
        panels = [psychometric, strip, pathway]
    contents = [im.resize((width - 2 * margin, round(im.height * (width - 2 * margin) / im.width)),
                          Image.LANCZOS) for im in panels]
    title_band = 0 if LEAN else 145
    height = 2 * margin + title_band + gap * (len(contents) - 1) + sum(im.height + letter_height for im in contents)
    assembled = Image.new("RGB", (width, height), "white")
    pen = ImageDraw.Draw(assembled)
    title_font = ImageFont.truetype(bold, 127)
    label_font = ImageFont.truetype(bold, letter_px)
    title = "Model tests of MD compensation"
    if not LEAN:
        pen.text((margin, margin), title, font=title_font, fill=K_)
    y = margin + title_band
    for label, im in zip("ABC", contents):
        pen.text((margin, y), label, font=label_font, fill=K_)
        assembled.paste(im, (margin, y + letter_height))
        y += im.height + letter_height + gap
    png = output.with_suffix(".png")
    assembled.save(png, dpi=(600, 600))
    with fitz.open() as pdf:
        print_width = 7.4 * 72
        page = pdf.new_page(width=print_width, height=print_width * height / width)
        page.insert_image(page.rect, filename=str(png))
        pdf.save(output.with_suffix(".pdf"), deflate=True)
    with output.with_suffix(".json").open("w", encoding="utf-8") as handle:
        extra = {"type_standard": "PAPER1_ORIGINAL_FORM_TYPE_20261126", "text_px_at_10.135_px_per_pt": text_px,
                 "letter_px": letter_px, "fonts_sha256": fonts_used} if STD else {}
        json.dump({"mode": "render_fig3_consolidated.py --repair" + (" --md1-21" if MD1_21 else " --compact" if COMPACT5 else " --balanced" if BALANCED5 else " --dense" if DENSE5 else " --with-slide38" if SLIDE38 else " --plot-b" if PLOTB else " --lean" if LEAN else " --standard" if STD else ""), "figure": output.name, **extra,
                   "title": title, "size_px": [width, height], "sources_sha256": sources,
                   "panels": {"A": "MD gain-loss accuracy and rule d prime across cue congruence with a whole-MD pulse",
                              "B": "Current E/I, separate causal holds and paired behavioral estimates"},
                   "values": {"gain_psychometric": psych_values,
                              "cue_ei": {key: cue[key]["median_within_network_normalised"] for key in ("G", "PV")},
                              "causal_pathway_checks": checks,
                              "paired_behavioral_estimates": paired_effects,
                              "pv_balanced_accuracy_points": pv_accuracy},
                   "limits": "The direct-MD pulse is simulated. PV hyperpolarization and the timed, fitted "
                             "recurrent assignment are model-only. The full pulse comparison is in Results. "
                             "The hold assays use distinct waveforms from A. E/I uses the named shared current."},
                  handle, indent=1)
    raise SystemExit(0)


if "--clean" in sys.argv:
    import json, hashlib, datetime
    import numpy as np, pandas as pd
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from PIL import Image
    PANELS = "--panels" in sys.argv
    CVER = DENSE_VERSION if PANELS else "v11"
    FP3 = os.path.join(PAPER, "FIG3_PARTS_20261108", "")
    COUT = COLLECTION
    out = COUT + "FIG_03_consolidated_%s.png" % CVER
    AX = {}   # --clean --panels: save single panels without letters for the montage
    if os.path.exists(out) and not PANELS: raise SystemExit("exists, will not overwrite: " + out)
    SRC = {"circuit": os.path.join(PAPER, "KEY_FIGURES_20261116", "CURRENT", "23_fault_deficits_zhang_circuit_v10.png"),
           "sweep": FP3 + "EXPORT_FREQ_AMP_TUNING_SWEEP_20261118.csv",
           "clamp": FP3 + "EXPORT_MDGAIN_FREEZE_FOR_CODEX_20261115.csv",
           "clamp_healthy": FP3 + "EXPORT_MDGAIN_SHUTOFF_HOLD_FOR_CODEX_20261115.csv",
           "som": FP3 + "FIG3_S456_STORY_DATA_20261113.npz",
           "psych": FP3 + "FIG3_PSYCHOMETRIC_CLASS_SETTING_20261119.json",
           "gate": os.path.join(PAPER, "FIG4_PARTS_20261115", "FIG4_FIG3_MIXTURE_EQUAL_EXPOSURE_20261119.json"),
           "mix": FP3 + "FIG3_TRIANGLE_PANEL_DATA_20261113.npz",
           "psyfine": FP3 + "FIG3_PSYCHOMETRIC_FINE_ALLFAULTS_20261121.json"}
    SHA = {k: hashlib.sha256(open(v, "rb").read()).hexdigest()[:8] for k, v in SRC.items()}
    set_panel_type(plt)
    LES = ["MD gain \u2193", "PV inhib. \u2193", "Recurrent\nexc. \u2193"]
    fig = plt.figure(figsize=(7.4, 8.8))
    gs = fig.add_gridspec(3, 1, height_ratios=[1.05, 1.0, 1.05], hspace=0.75)
    r0 = gs[0].subgridspec(1, 2, width_ratios=[1.0, 1.05], wspace=0.28)
    r1 = gs[1].subgridspec(1, 3, wspace=0.62)
    r2 = gs[2].subgridspec(1, 3, width_ratios=[1.0, 1.0, 1.0], wspace=0.62)
    def letter(ax, s, x=-0.3, y=1.16):
        AX[s] = ax
        if not PANELS: ax.text(x, y, s, transform=ax.transAxes, fontsize=11, fontweight="bold", va="bottom", ha="left")
    meta = {}
    # a: circuit and the three lesions (drawing of 23 v10, left part)
    ax = fig.add_subplot(r0[0]); im0 = Image.open(SRC["circuit"]).convert("RGBA"); bg = Image.new("RGBA", im0.size, "white"); bg.alpha_composite(im0); im = bg.convert("RGB").crop((0, 0, 1465, 1380))
    g_ = np.asarray(im.convert("L")) < 245; ys, xs = np.where(g_); im = im.crop((xs.min(), ys.min(), xs.max() + 1, ys.max() + 1))
    ax.imshow(im); ax.axis("off"); ax.set_title("Model circuit and three lesions", loc="left")
    for i, (t, c) in enumerate(zip(["1  reduced MD\u2192PFC gain", "2  reduced PV\u2192pyramidal inhibition", "3  reduced pyramidal\u2192pyramidal excitation"], [G_, P_, R_])):
        ax.text(0.0, -0.06 - 0.075 * i, t, transform=ax.transAxes, color=c, fontsize=6.8, fontweight="bold", va="top")
    letter(ax, "a", -0.08, 1.06)
    # b: one MD stimulation, four groups
    ax = fig.add_subplot(r0[1]); d = pd.read_csv(SRC["sweep"])
    s = d[(d["shape"] == "w_gain") & (d.form == "p130") & (d.dose_x_of_base == 1)]
    gb = s.groupby(["deficit", "network", "state_label"]).gain_pc_points.mean().reset_index()
    grp = [("healthy", "Intact", K_), ("MD gain loss", LES[0], G_), ("PV loss", LES[1], P_), ("E-to-E loss", LES[2], R_)]
    rng = np.random.RandomState(0); meta["b_median_pp"] = {}
    for i, (k, lab, c) in enumerate(grp):
        v = gb[gb.deficit == k].gain_pc_points.values; m = float(np.median(v)); meta["b_median_pp"][k] = [round(m, 2), int(len(v))]
        ax.scatter(i + rng.uniform(-0.18, 0.18, len(v)), v, s=9, color=c, alpha=0.75, lw=0)
        ax.plot([i - 0.28, i + 0.28], [m, m], color="k", lw=1.6); ax.text(i, 31, "%+.0f" % m, ha="center", fontsize=7, fontweight="bold", color=c)
    ax.axhline(0, color="#999999", lw=0.6); ax.set_xticks(range(4)); ax.set_xticklabels([g[1] for g in grp]); ax.set_xlim(-0.6, 3.6); ax.set_ylim(-42, 36)
    ax.set_ylabel("\u0394 accuracy (pp)"); ax.set_title("One MD stimulation: helps the MD-gain\nlesion, harms intact and PV", loc="left")
    ax.text(0.99, 0.02, "130 Hz, cue period; one dot = one network", transform=ax.transAxes, ha="right", fontsize=5.8, color="#555555")
    letter(ax, "b", -0.2, 1.06)
    # c: gain clamp
    ax = fig.add_subplot(r1[0]); fz = pd.read_csv(SRC["clamp"]); hh = pd.read_csv(SRC["clamp_healthy"])
    Y = fz[["percent_correct_untreated", "percent_correct_current", "percent_correct_current_gain_frozen"]].values
    for y_ in Y: ax.plot([0, 1, 2], y_, color="#bbbbbb", lw=0.6, zorder=1)
    med = np.median(Y, 0); ax.plot([0, 1, 2], med, color="k", lw=1.4, zorder=2)
    if PANELS:
        from scipy.stats import wilcoxon
        bt = np.random.RandomState(0); BS = np.array([np.median(Y[bt.randint(0, len(Y), len(Y))], 0) for _ in range(10000)]); lo_, hi_ = np.percentile(BS, [2.5, 97.5], 0)
        ax.errorbar([0, 1, 2], med, yerr=[med - lo_, hi_ - med], fmt="none", ecolor="k", elinewidth=1.0, capsize=2.5, zorder=4)
        p1, p2 = wilcoxon(Y[:, 1], Y[:, 0]).pvalue, wilcoxon(Y[:, 2], Y[:, 1]).pvalue
        def br_(x0, x1, yb, t):
            ax.plot([x0, x0, x1, x1], [yb - 1.2, yb, yb, yb - 1.2], color="k", lw=0.6)
            ax.text((x0 + x1) / 2, yb + 0.4, t, ha="center", va="bottom", fontsize=INSET_PT)
        br_(0, 1, 99.5, "p = %.0e" % p1)
        br_(1, 2, 105.5, "p = %.0e" % p2)
        meta["c_stats"] = {"median_ci95": [[round(float(a), 1), round(float(b), 1)] for a, b in zip(lo_, hi_)], "wilcoxon_p_stim_vs_lesion": float(p1), "wilcoxon_p_clamp_vs_stim": float(p2), "n": int(len(Y))}
    for i, c in enumerate([G_, S_, "#777777"]): ax.scatter(i, med[i], s=28, color=c, zorder=3, edgecolor="k", lw=0.5)
    hm = float(np.median(hh.percent_correct_healthy)); ax.axhline(hm, color=K_, ls="--", lw=0.8); ax.text(2.7, hm + 1.5, "Intact", ha="right", va="bottom", fontsize=INSET_PT if PANELS else 7)
    ax.set_xticks([0, 1, 2]); ax.set_xticklabels(["Lesion", "+ Stim", "+ Stim,\ngain\nclamped"]); ax.set_xlim(-0.35, 2.75); ax.set_ylim(40, 110 if PANELS else 100)
    ax.set_ylabel("Accuracy (% correct)"); ax.set_title("Benefit requires MD\u2192PFC gain", loc="left")
    nb = int(fz.clear_benefit.sum()); nr = int((fz.clear_benefit & fz.freeze_removes_benefit).sum())
    if not PANELS: ax.text(0.03, 0.04, "clamp removes benefit: %d/%d" % (nr, nb), transform=ax.transAxes, fontsize=6.3)
    meta["c_median_pc"] = [round(float(x), 1) for x in med]; meta["c_counts"] = [nr, nb, int(len(fz))]; meta["c_healthy_median"] = round(hm, 1)
    letter(ax, "c")
    # d: SOM delay activity, example network, listen trials
    ax = fig.add_subplot(r1[1]); z = np.load(SRC["som"], allow_pickle=True); arms = list(z["arm_labels"]); pops = list(z["pop_labels"])
    tt = np.arange(z["cnt_hz_cell"].shape[2]) * 2.0
    for a_, lab, c, ls in [("healthy", "Intact", K_, "--"), ("gain_half_untreated", "Lesion", G_, "-"), ("gain_half_w_gain", "Lesion + stim", S_, "-")]:
        y_ = z["cnt_hz_cell"][arms.index(a_), 1, :, pops.index("SOM")]; y_ = np.convolve(y_, np.ones(10) / 10, mode="same"); ax.plot(tt[5:-5], y_[5:-5], color=c, ls=ls, lw=1.3, label=lab)
    ax.set_xlabel("Time in delay (ms)"); ax.set_ylabel("SOM interneuron rate (Hz)"); ax.set_title("Stimulation partly restores\nSOM delay activity", loc="left")
    ax.legend(frameon=False, loc="upper left", handlelength=1.6); ax.text(0.98, 0.02, "example network", transform=ax.transAxes, ha="right", fontsize=5.8, color="#555555")
    letter(ax, "d")
    # e: psychometric curve
    ax = fig.add_subplot(r1[2]); ps = json.load(open(SRC["psych"], encoding="utf-8"))["psyscore"]; pn = ps["per_network"]
    coh = ["0.55", "0.65", "0.80"]
    if PANELS:
        pf = json.load(open(SRC["psyfine"], encoding="utf-8"))
        gain = pf["per_fault"]["gain_half"]
        coh = ["0.55", "0.61", "0.65", "0.70", "0.75", "0.80"]
    xs_ = [round(100 * float(q)) for q in coh]
    meta["e"] = {}
    for key, lab, c, ls, series in [
        ("H", "Intact", K_, "--", "intact_untreated_same_networks"),
        ("U", "Lesion", G_, "-", "untreated"),
        ("T", "Lesion + stim", S_, "-", "treated"),
    ]:
        if PANELS:
            points = [gain["per_coherence"][q][series] for q in coh]
            if series != "intact_untreated_same_networks":
                points = [p["pct_correct"] for p in points]
            md, lo, hi = ([p[stat] for p in points] for stat in ("median", "q25", "q75"))
        else:
            M = np.array([[pn[n]["by_coherence"][q][key]["pc"] for q in coh] for n in pn])
            md, lo, hi = np.median(M, 0), np.percentile(M, 25, 0), np.percentile(M, 75, 0)
        ax.fill_between(xs_, lo, hi, color=c, alpha=0.13, lw=0)
        ax.plot(xs_, md, color=c, ls=ls, marker="o", ms=3, lw=1.3, label="+ stim" if PANELS and key == "T" else lab)
        meta["e"][lab] = {"median": md, "q25": lo, "q75": hi} if PANELS else [round(float(x), 1) for x in md]
    nm = sum(1 for n in pn if pn[n]["moves_toward_healthy"])
    ax.set_xticks([55, 65, 80]); ax.set_xlabel("Cue coherence (%)"); ax.set_ylabel("Accuracy (% correct)"); ax.set_ylim((48, 103) if PANELS else (50, 100))
    ax.set_title("Psychometric curve shifts toward\nintact in %d/%d networks" % (nm, len(pn)), loc="left")
    ax.legend(frameon=False, loc="lower right", handlelength=1.4, fontsize=INSET_PT if PANELS else None)
    pass; meta["e_moves"] = [nm, len(pn)]
    letter(ax, "e")
    # f: lesion type decoded from PFC + MD LFP, delay period (counts of 16o v08 panel b)
    ax = fig.add_subplot(r2[0]); lab4 = ["Intact", "MD gain \u2193", "PV \u2193", "Recurrent \u2193"]
    CM = np.array([[25, 0, 0, 0], [3, 18, 0, 2], [3, 0, 15, 0], [3, 7, 0, 11]])          # rows true, columns decoded
    ax.imshow(CM / CM.sum(1, keepdims=True), cmap="Greys", vmin=0, vmax=1.15)
    for i in range(4):
        for j in range(4): ax.text(j, i, str(CM[i, j]), ha="center", va="center", fontsize=7, color="white" if CM[i, j] / CM[i].sum() > 0.55 else "black")
    ax.set_xticks(range(4)); ax.set_yticks(range(4)); ax.set_xticklabels(lab4, rotation=35, ha="right"); ax.set_yticklabels(lab4)
    ax.set_xlabel("Decoded from delay-period LFP"); ax.set_ylabel("True state"); ax.spines[:].set_visible(False); ax.tick_params(length=0)
    ok = CM[0, 0] + CM[0, 2] + CM[0, 3] + CM[1, 1] + CM[2, 0] + CM[2, 2] + CM[2, 3] + CM[3, 0] + CM[3, 2] + CM[3, 3]
    ax.set_title("PFC + MD LFP identify the lesion\n%d/%d correct (chance 25%%)" % (int(np.trace(CM)), int(CM.sum())), loc="left")
    ax.text(0.0, -0.52, "Stimulate only if MD gain \u2193 decoded:\nright decision in %d/%d" % (ok, CM.sum()), transform=ax.transAxes, fontsize=6.5, va="top")
    meta["f_correct"] = [int(np.trace(CM)), int(CM.sum())]; meta["f_right_decision"] = [int(ok), int(CM.sum())]
    letter(ax, "f", -0.55)
    # g: when to stimulate, 216 mixed lesions (recounted)
    ax = fig.add_subplot(r2[1]); gm = json.load(open(SRC["gate"], encoding="utf-8"))["groups"]["all_mixtures"]["metrics"]
    acc = gm["balanced_accuracy_change_pp"]; hrm = gm["harmed_share_pp"]
    names = ["None", "Always", "Random*", "LFP-gated"]; vals = [0.0, acc["always_on"], acc["expected_random"], acc["gate"]]
    harm = [0.0, hrm["always_on"], hrm["expected_random"], hrm["gate"]]; cols = ["#bbbbbb", "#bbbbbb", "#bbbbbb", S_]
    ax.bar(range(4), vals, color=cols, width=0.65); ax.axhline(0, color="k", lw=0.6)
    for i, (v, h) in enumerate(zip(vals, harm)): ax.text(i, (v + 0.15) if v >= 0 else (v - 0.15), ("%+.1f" % v) if i else "0", ha="center", va="bottom" if v >= 0 else "top", fontsize=6.3)
    for i, h in enumerate(harm): ax.text(i, -4.6, "%.0f%%" % h, ha="center", fontsize=6.3, color="#b00020")
    ax.text(-0.75, -4.6, "harmed", ha="right", fontsize=6.0, color="#b00020")
    ax.set_xticks(range(4)); ax.set_xticklabels(names, fontsize=6, rotation=30, ha="right"); ax.set_ylim(-5.2, 5.2 if PANELS else 3.0); ax.set_ylabel("\u0394 accuracy (pp)")
    ax.set_title("When to stimulate\n(216 mixed lesions)", loc="left")
    ax.text(0.02, 0.98, "*same number of stimulations\nintact networks stimulated: 0/25\nclosed loop: Fig. 4", transform=ax.transAxes, ha="left", va="top", fontsize=5.8, color="#555555")
    meta["g"] = {"acc_pp": [round(v, 2) for v in vals], "harmed_pct": [round(h, 1) for h in harm], "gate_minus_random_d_ci95": [round(gm["discrimination_dprime_change"]["gate_minus_random"], 3)] + [round(x, 3) for x in gm["discrimination_dprime_change"]["paired_network_bootstrap_95"]]}
    letter(ax, "g", -0.32)
    # h: mixed lesions on a triangle (median over 24 networks; same MD stimulation family, cue period)
    ax = fig.add_subplot(r2[2]); t = np.load(SRC["mix"], allow_pickle=True)
    U = t["acc_untreated"].mean(-1); T = t["acc_treated"][:, :, list(t["currents"]).index("w_gain"), :].mean(-1); H = t["acc_healthy"].mean(-1)
    W = t["weights"]; top, bl, br = np.array([0.5, np.sqrt(3) / 2]), np.array([0.0, 0.0]), np.array([1.0, 0.0])
    XY = W[:, [0]] * top + W[:, [1]] * bl + W[:, [2]] * br
    dS = np.median(T - U[:, :], 0); loss = np.median(H[:, None] - U, 0)
    ax.plot([0, 1, 0.5, 0], [0, 0, np.sqrt(3) / 2, 0], color="k", lw=0.7)
    sc = ax.scatter(XY[:, 0], XY[:, 1], c=dS, cmap="RdBu", vmin=-15, vmax=15, s=25 + 9 * np.clip(loss, 0, 25), edgecolor="k", lw=0.5, zorder=3)
    ax.text(0.5, np.sqrt(3) / 2 + 0.16, "MD gain \u2193", ha="center", color=G_, fontweight="bold", fontsize=6.8)
    ax.text(-0.1, -0.2, "PV \u2193", ha="center", color=P_, fontweight="bold", fontsize=6.8); ax.text(1.08, -0.2, "Recurrent \u2193", ha="center", color=R_, fontweight="bold", fontsize=6.8)
    ax.set_xlim(-0.25, 1.25); ax.set_ylim(-0.62, 1.08); ax.set_aspect("equal"); ax.axis("off")
    cax = ax.inset_axes([0.2, 0.03, 0.6, 0.035]); cb = fig.colorbar(sc, cax=cax, orientation="horizontal"); cb.set_label("\u0394 accuracy with stimulation (pp)", fontsize=6); cb.ax.tick_params(labelsize=5.5)
    ax.set_title("Mixed lesions: helps only where\nMD-gain loss dominates", loc="left")
    ax.text(0.5, -0.3, "position = lesion mix; size = deficit", ha="center", fontsize=5.8, color="#555555")
    meta["h"] = {p: [round(float(a), 1), round(float(b), 1)] for p, a, b in zip(t["positions"], dS, loss)}
    letter(ax, "h", -0.08)
    if PANELS:
        clamp = AX["c"]
        clamp.set_title("", loc="left")
        clamp.set_xticklabels(["No\nstim", "MD\nstim", "MD stim\n+ clamp"])
        cue = AX["e"]
        cue.set_title("", loc="left")
        cue.text(0.02, 0.99, "MD gain loss", transform=cue.transAxes, va="top", fontsize=INSET_PT, color=G_, fontweight="bold")
        for inset in (clamp, cue):
            inset.tick_params(labelsize=INSET_PT)
            inset.set_ylabel("Accuracy (%)", fontsize=INSET_PT)
        cue.xaxis.label.set_size(INSET_PT)
        AX["g"].set_title("", loc="left")
        for annotation in AX["g"].texts:
            if annotation.get_text().startswith("*same number"):
                annotation.set_text("216 mixed lesions\n*same number of stimulations\nintact networks stimulated: 0/25\nclosed loop: Fig. 4")
        fig.canvas.draw(); rr = fig.canvas.get_renderer()
        panel_boxes = {k: AX[k].get_tightbbox(rr).transformed(fig.dpi_scale_trans.inverted()).padded(0.04) for k in "ceg"}
        for k, bbox in panel_boxes.items():
            for a_ in fig.axes: a_.set_visible(a_ is AX[k])
            pth = COUT + "FIG_03_%s_panel_%s.png" % (CVER, k)
            fig.savefig(pth, dpi=600, bbox_inches=bbox)
            print("panel", pth)
        pth = COUT + "FIG_03_%s_panel_c.png" % CVER
        json.dump({k: v for k, v in meta.items() if k.startswith("c_")}, open(pth[:-4] + ".json", "w", encoding="utf-8"), indent=1)
        pth = COUT + "FIG_03_%s_panel_e.json" % CVER
        with open(pth, "w", encoding="utf-8") as evidence:
            json.dump({"coherence_pct": xs_, "networks": gain["networks"], "accuracy_pct": meta["e"]}, evidence, indent=1)
        fine_cue_panel(pf, COUT + "FIG_03_%s_panel_psych4.png" % CVER)
        raise SystemExit(0)
    fig.savefig(out, dpi=600, bbox_inches="tight"); fig.savefig(out[:-4] + ".pdf", bbox_inches="tight")
    json.dump({"figure": os.path.basename(out), "mode": "render_fig3_consolidated.py --clean", "made": datetime.datetime.now().strftime("%Y-%m-%d %H:%M"),
               "sources": {k: [SRC[k], SHA[k]] for k in SRC}, "values": meta,
               "marks": "b sweep R (19 Nov recount); c gain clamp R (recount 07f4f623); d one example network (s456), descriptive; e psychometric R (recount 54cb9289); f counts of 16o v08 panel b (delay-period read, timing known); g equal-exposure R (recount 21 Nov); h triangle table of 13 Nov, w_gain current, medians"},
              open(out[:-4] + ".json", "w", encoding="utf-8"), indent=1)
    _to_all_versions(out); print("wrote", out); raise SystemExit(0)

if "--montage" in sys.argv:
    import json, hashlib, textwrap
    from PIL import Image, ImageDraw, ImageFont
    import fitz
    from matplotlib import font_manager
    MVER = "v06"
    KF = os.path.join(PAPER, "KEY_FIGURES_20261116", "")
    CUR = os.path.join(KF, "CURRENT", "")
    MOUT = COLLECTION
    out_png = MOUT + "FIG_03_consolidated_%s.png" % MVER
    if os.path.exists(out_png) and "--dense" not in sys.argv: raise SystemExit("exists, will not overwrite: " + out_png)
    BOLD = font_manager.findfont(font_manager.FontProperties(family="DejaVu Sans", weight="bold"))
    REG = font_manager.findfont(font_manager.FontProperties(family="DejaVu Sans"))
    W, M, GAP, HEAD, LET = 5400, 90, 70, 74, 120           # canvas width, margin, gap between panels, headline and letter size (px)
    fH, fL, fS = ImageFont.truetype(BOLD, HEAD), ImageFont.truetype(BOLD, LET), ImageFont.truetype(REG, 62)
    src = {}
    def load(name):
        p = CUR + name; src[name] = hashlib.sha256(open(p, "rb").read()).hexdigest(); return Image.open(p).convert("RGB")
    def trim(im, pad=12):
        g = im.convert("L").point(lambda v: 255 if v < 245 else 0); b = g.getbbox()
        return im if b is None else im.crop((max(0, b[0] - pad), max(0, b[1] - pad), min(im.width, b[2] + pad), min(im.height, b[3] + pad)))
    def hstack(ims, gap=40, h=None):
        h = h or max(i.height for i in ims); ims = [i.resize((round(i.width * h / i.height), h), Image.LANCZOS) for i in ims]
        out = Image.new("RGB", (sum(i.width for i in ims) + gap * (len(ims) - 1), h), "white"); x = 0
        for i in ims: out.paste(i, (x, 0)); x += i.width + gap
        return out
    def vstack(ims, gap=30):
        w = max(i.width for i in ims); out = Image.new("RGB", (w, sum(i.height for i in ims) + gap * (len(ims) - 1)), "white"); y = 0
        for i in ims: out.paste(i, ((w - i.width) // 2, y)); y += i.height + gap
        return out
    def label(im, text, font=fS, w=None):
        w = w or im.width; d0 = ImageDraw.Draw(Image.new("RGB", (10, 10))); hh = d0.textbbox((0, 0), "Ag", font=font)[3] + 16
        out = Image.new("RGB", (max(w, im.width), im.height + hh), "white"); ImageDraw.Draw(out).text((0, 4), text, fill="black", font=font); out.paste(im, (0, hh)); return out
    # A: what each fault breaks and what the compensating current does (26 v29, whole)
    A = trim(load("26_stim_mechanism_circuits_v29.png"))
    if "--dense" not in sys.argv:
        # B, C: the current-by-fault crossover and the gain-loss setting (25 v27 panels b and c, titles and letters cropped off)
        s25 = load("25_stim_strategy_v27.png"); B = trim(s25.crop((3139, 131, 7180, 1650))); C = trim(s25.crop((555, 1737, 3241, 3851)))
        # D: one network, two breaks (46 v01): SOM rates and behaviour columns, both rows, with the legend
        s46 = load("46_FIG_03_one_network_two_breaks_s456_v01.png")
        leg = trim(s46.crop((1596, 23, 4309, 87)))
        rows = []
        for (y0, y1), nm in [((274, 1400), "MD gain halved: SOM rate (Hz), percent correct"), ((1400, 2531), "PV output weakened (model-only currents)")]:
            rows.append(label(hstack([trim(s46.crop((2987, y0, 3979, y1))), trim(s46.crop((4959, y0, 5867, y1)))], gap=60), nm, font=ImageFont.truetype(BOLD, 62)))
        D = vstack([leg, hstack(rows, gap=110)], gap=30)
        # E: gain hold (v55 panel c scatter), rasterised from the vector PDF
        pg = fitz.open(CUR + "07_FIG_03_integrated_v55.pdf")[0]; src["07_FIG_03_integrated_v55.pdf"] = hashlib.sha256(open(CUR + "07_FIG_03_integrated_v55.pdf", "rb").read()).hexdigest()
        pix = pg.get_pixmap(dpi=1100); v55 = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
        E = trim(v55.crop((int(0.04 * v55.width), int(0.555 * v55.height), int(0.40 * v55.width), int(0.785 * v55.height))))
        # F: fault-mixture triangle (08f v14)
        F = trim(load("08f_fig3_fault_mixture_triangle_v14_slide.png"))
        # G: the fault read (16o v08 panels b and c without their titles)
        s16 = load("16o_fig3_read_summary_bars_v08_slide.png")
        Gb = trim(s16.crop((2344, 900, 3627, 2120))); Gc = trim(s16.crop((3892, 265, 5720, 2650)))
        G = hstack([Gb, Gc], gap=60, h=Gc.height)
        HL = {
         "a": "Each fault breaks a different link, and the current that compensates acts on that link: gain loss leaves SOM at 24% of healthy firing, PV loss drives it to 214%, E-to-E loss leaves the recurrent loop at 45% (medians; PV current is inhibitory, model only)",
         "b": "The same current helps one fault and harms another: cue excitation gives +9 to +11% in gain loss and -7 to -27% in PV loss",
         "c": "Gain loss has one best setting: 130 Hz cue pulses at the standard dose, +12%",
         "d": "One network, two breaks: each break's own MD current lifts listening (43 to 85% correct; 52 to 75%), the other break's current wrecks it (8%; 1%); SOM firing over the delay moves with accuracy",
         "e": "The benefit runs through MD gain: holding gain at its untreated course removes at least half of it (17 of 17)",
         "f": "Mixed damage, 24 networks x 12 mixtures: the type of break follows the dominant fault (rim colour); black = share of the loss MD stimulation undoes",
         "g": "Two contacts identify the fault: 69 of 87 held-out states correct (78%, chance 25%); the PFC field alone reaches 77% after about 30 s (model only)"}
    def block(letter, im, width):
        im = im.resize((width, round(im.height * width / im.width)), Image.LANCZOS)
        d0 = ImageDraw.Draw(Image.new("RGB", (10, 10))); cw = d0.textlength("n", font=fH); lines = textwrap.wrap(HL[letter], max(20, int((width - LET - 30) / cw)))
        lh = d0.textbbox((0, 0), "Ag", font=fH)[3] + 10; hh = max(LET + 10, lh * len(lines) + 20)
        out = Image.new("RGB", (width, hh + im.height), "white"); dr = ImageDraw.Draw(out)
        dr.text((0, -8), letter, fill="black", font=fL)
        for i, t in enumerate(lines): dr.text((LET + 30, 6 + i * lh), t, fill="black", font=fH)
        out.paste(im, (0, hh)); return out
    def row(items, fr):
        inner = W - 2 * M - GAP * (len(items) - 1)
        bl = [block(l, im, int(round(f * inner))) for (l, im), f in zip(items, fr)]; H = max(b.height for b in bl)
        out = Image.new("RGB", (W - 2 * M, H), "white"); x = 0
        for b in bl: out.paste(b, (x, 0)); x += b.width + GAP
        return out
    if "--dense" in sys.argv:
        DVER = os.environ.get("FIG3_DENSE_VER", DENSE_VERSION); out_png = MOUT + "FIG_03_consolidated_%s.png" % DVER
        if os.path.exists(out_png) and not (DVER == DENSE_VERSION and "--refresh-current" in sys.argv):
            raise SystemExit("exists, will not overwrite: " + out_png)
        def pcl(name):
            pth = MOUT + name; src[name] = hashlib.sha256(open(pth, "rb").read()).hexdigest(); return trim(Image.open(pth).convert("RGB"), pad=6)
        Pc = pcl("FIG_03_v24_panel_c.png")
        Pe = pcl("FIG_03_v24_panel_e.png")
        from matplotlib import pyplot as plt
        set_panel_type(plt)
        psy_name = f"FIG_03_{DVER}_panel_psych4.png"
        psy_summary = "FIG3_PSYCHOMETRIC_FINE_ALLFAULTS_20261121.json"
        with open(os.path.join(PAPER, "FIG3_PARTS_20261108", psy_summary), "rb") as handle:
            psy_raw = handle.read()
        src[psy_summary] = hashlib.sha256(psy_raw).hexdigest()
        fine_cue_panel(json.loads(psy_raw), os.path.join(MOUT, psy_name))
        P4 = pcl(psy_name)
        def white(im, boxes):
            im = im.copy(); d_ = ImageDraw.Draw(im)
            for b_ in boxes: d_.rectangle(b_, fill="white")
            return im
        def same_w(ims, w):
            return [i.resize((w, int(round(i.height * w / i.width))), Image.LANCZOS) for i in ims]
        # Preserve the triangle marks and replace only their key.
        # Keep the original circuit artwork. Remove its older accuracy-only tables and dose summaries.
        diagram = A.crop((0, 487, A.width, 2000))
        circuit_key = A.crop((0, 2590, A.width, A.height))
        circuit_key.paste("white", (4280, 0, circuit_key.width, circuit_key.height))
        circuit_labels = Image.new("RGB", (A.width, 154), "white")
        label_draw = ImageDraw.Draw(circuit_labels)
        circuit_font = ImageFont.truetype(BOLD, 111)
        for i, (label_text, color) in enumerate((("MD gain loss", G_), ("PV output loss", P_),
                                                 ("Recurrent excitation loss", R_))):
            label_draw.text((42 + i * A.width / 3, 16), label_text, font=circuit_font, fill=color)
        A = vstack([circuit_labels, diagram, circuit_key], gap=28)
        tri_source = load("08f_fig3_fault_mixture_triangle_v15_slide.png")
        F = white(tri_source.crop((0, 0, tri_source.width, 2180)), [(0, 0, 2362, 74), (0, 1785, 2362, 2180)])
        tri_draw = ImageDraw.Draw(F)
        tri_font = ImageFont.truetype(REG, 79)
        tri_draw.text((1181, 1825), "Position = imposed mixture",
                      font=tri_font, fill="#1a1a1a", anchor="mm")
        rim_keys = [(166, "Excess excitation"), (812, "Weak SOM inhib."), (1533, "Weak recurrence")]
        x = (F.width - sum(58 + tri_draw.textlength(label, font=tri_font) for _, label in rim_keys) - 2 * 48) / 2
        assert x >= 0
        for rim_x, label in rim_keys:
            glyph = tri_source.crop((rim_x - 24, 1975, rim_x + 24, 2023))
            F.paste(glyph, (round(x), 1896))
            tri_draw.text((round(x + 58), 1920), label, font=tri_font, fill="#1a1a1a", anchor="lm")
            x += 58 + tri_draw.textlength(label, font=tri_font) + 48
        tri_draw.text((1181, 2015), "Size: accuracy lost   ·   Wedge: lost d′ recovered",
                      font=tri_font, fill="#1a1a1a", anchor="mm")
        tri_draw.text((1181, 2110), "× >5-point cost on one rule   ·   – Small d′ deficit",
                      font=tri_font, fill="#1a1a1a", anchor="mm")
        F = trim(F)
        # Preserve the map and its key. Replace the dose chart with plots of both scores.
        map_source = load("17j_fig3_break_map_pct_v02_slide.png")
        J17 = white(map_source, [(400, 0, 2700, 110), (2150, 150, 3420, 1655),
                                (2370, 1788, 3990, 2087), (3490, 0, map_source.width, map_source.height)])
        pen = ImageDraw.Draw(J17)
        key_font = ImageFont.truetype(REG, 79)

        def map_key(y, caption, glyph=None, x=2150, glyph_width=145):
            if glyph:
                lo, hi = glyph
                im = map_source.crop((2150, lo, 2150 + glyph_width, hi))
                J17.paste(im, (x, y-im.height//2))
            pen.text((x+(glyph_width if glyph else 12), y), caption, fill="#1a1a1a", font=key_font, anchor="lm")

        for y, caption, glyph in [(245,"MD gain loss",(450,507)), (350,"PV loss",(536,592)),
                                  (455,"Recurrent excitation loss",(622,678))]:
            map_key(y, caption, glyph)
        map_key(595, "Accuracy loss recovered (%)")
        for j, (caption, glyph) in enumerate(zip(("<25","25-50","50-75","≥75"),
                                                ((708,765),(794,851),(881,938),(967,1024)))):
            map_key(695 + 91 * (j // 2), caption, glyph, x=2150 + 590 * (j % 2))
        map_key(915, "Best MD current")
        for y, caption, glyph in [
            (1015,"Inhibit MD (model only)",(1147,1187)),
            (1115,"Excite MD at cue",(1272,1313)),
            (1215,"Excite MD at response",(1424,1465)),
            (1355,"Inhibition selected",(1066,1097)),
            (1455,"Most nearby <10%",(1574,1619)),
        ]:
            map_key(y, caption, glyph)
        DG, LB = 50, 105                                   # gap between panels, letter band height (px)
        fL2 = ImageFont.truetype(BOLD, 101)
        def drow(items):
            inner = W - 2 * M - DG * (len(items) - 1); asp = [im.width / im.height for _, im in items]; h = int(inner / sum(asp))
            out = Image.new("RGB", (W - 2 * M, h + LB), "white"); dr_ = ImageDraw.Draw(out); x = 0
            for (l, im), a in zip(items, asp):
                w_ = int(round(a * h)); out.paste(im.resize((w_, h), Image.LANCZOS), (x, LB)); dr_.text((x, 0), l.upper(), fill="black", font=fL2); x += w_ + DG
            return out
        evidence_dir = os.path.join(PAPER, "FIG3_PARTS_20261108")

        def evidence(name):
            path = os.path.join(evidence_dir, name)
            with open(path, "rb") as handle:
                src[name] = hashlib.sha256(handle.read()).hexdigest()
            return path

        with open(evidence("FIG3C_PAIRED_DOSE_20261123.json"), encoding="utf-8") as handle:
            fixed_dose = json.load(handle)
        J17.paste(paired_dose_panel(plt, fixed_dose, (J17.width - 3500, J17.height - 40)), (3490, 20))
        J17 = trim(J17)

        import pandas as pd
        clamp = pd.read_csv(evidence("EXPORT_MDGAIN_FREEZE_FOR_CODEX_20261115.csv"))
        clamp_d = clamp[["d_untreated", "d_current", "d_current_gain_frozen"]].median().tolist()
        d_label = Image.new("RGB", (Pc.width, int(Pc.width * .11)), "white")
        f_text = ImageFont.truetype(REG, round(Pc.width * .053))
        ImageDraw.Draw(d_label).text((Pc.width / 2, d_label.height / 2),
                                    f"d′   {clamp_d[0]:.2f} → {clamp_d[1]:.2f} → {clamp_d[2]:.2f}",
                                    font=f_text, fill=K_, anchor="mm")
        clamp_and_cue = vstack(same_w([Pc, d_label, Pe], 1500), gap=25)

        menu = pd.read_csv(evidence("EXPORT_COMMONMENU_ACC_SPLITHALF_20261118.csv"))
        menu["accuracy"] = menu[["acc_look", "acc_listen"]].mean(axis=1)
        paired = []
        for state, rows in menu.groupby("state"):
            initial = rows[rows.half == 0].set_index("setting")
            held = rows[rows.half == 1].set_index("setting")
            baseline = initial.loc["untreated", "accuracy"]
            choices = initial.drop(index=["healthy", "untreated"], errors="ignore").sort_index()
            best = choices["accuracy"].idxmax()
            setting = best if choices.loc[best, "accuracy"] > baseline else "untreated"
            delta = held.loc[setting, ["accuracy", "d"]] - held.loc["untreated", ["accuracy", "d"]]
            paired.append((state.split("|", 1)[1], delta["accuracy"], delta["d"]))
        paired = pd.DataFrame(paired, columns=["lesion", "accuracy_pp", "dprime"]).groupby("lesion").median()

        note, states, cue, pathway = draw_recurrent_pathway_panel(Image, ImageDraw, ImageFont, evidence, clamp, W, M, REG, BOLD)
        checks = Image.new("RGB", (J17.width, 190), "white")
        draw = ImageDraw.Draw(checks)
        f_check = ImageFont.truetype(REG, 72)
        draw.text((18, 8), "Accuracy / d′ on held-out trials", fill=K_, font=f_check)
        for i, (_, key, label, color, _, _) in enumerate(states):
            row_values = paired.loc[key]
            draw.text((18 + i * checks.width // 3, 98),
                      f"{label}: {row_values.accuracy_pp:+.1f} pp / {row_values.dprime:+.2f}",
                      fill=color, font=f_check)
        J17 = vstack([J17, checks], gap=18)
        ORDER = [[("a", A), ("b", F)], [("c", J17), ("d", clamp_and_cue)], [("e", P4)], [("f", note)]]
        RR = [drow(row_panels) for row_panels in ORDER]
        Ht = M + sum(r_.height for r_ in RR) + 40 * (len(RR) - 1) + M
        figD = Image.new("RGB", (W, Ht), "white"); y = M
        for r_ in RR: figD.paste(r_, (M, y)); y += r_.height + 40
        figD.save(out_png, dpi=(600, 600))
        pdfD = fitz.open(); pg_ = pdfD.new_page(width=W * 72 / 600, height=Ht * 72 / 600); pg_.insert_image(pg_.rect, filename=out_png); pdfD.save(out_png[:-4] + ".pdf", deflate=True)
        json.dump({"figure": os.path.basename(out_png), "mode": "render_fig3_consolidated.py --montage --dense", "made": __import__("datetime").datetime.now().strftime("%Y-%m-%d %H:%M"),
                   "request": "Paper 1: measured lesion and compensation, paired accuracy and d′, preserve stacked D and four psychometric axes",
                   "panels": {"a": "26_stim_mechanism_circuits_v29 circuit artwork, with MD1–PV, MD2–VIP and MD2 recurrent gain", "b": "08f_fig3_fault_mixture_triangle_v15_slide. Exact ratios in the caption.",
                              "c": "17j source circuit map, same-trial paired fixed-dose medians and IQRs, and a separate held-out current-selection comparison", "d": "gain clamp above, six measured cue strengths in the MD gain-loss cohort below, --clean --panels",
                              "e": "finer psychometric curves at 9 cue coherences, one panel each for MD gain loss, PV loss, recurrent loss and intact, paired accuracy and d′ for one cue-weighted whole-MD direct membrane current w_gain p130 x1, model-only pulse route, recounted",
                              "f": "Cue recurrent excitation/inhibition by lesion and separate matched causal pathway tests"},
                   "sources_sha256": src, "size_px": [W, Ht],
                   "values": {"clamp_dprime_medians": clamp_d, "selected_current_heldout_medians": paired.to_dict("index"),
                              "fixed_dose_medians": fixed_dose["summary"],
                              "cue_ei_medians": {key: value["median_within_network_normalised"] for key, value in cue.items()},
                              "causal_pathway_checks": pathway},
                   "caption_notes": {"b": "Three single lesions and nine mixtures in 24 networks. Rim color is the circuit phenotype. Marker area scales with untreated accuracy loss. The black wedge shows lost rule d′ recovered by the best of three same-trial currents including model-only inhibition. A dash marks a small d′ deficit.",
                                     "c": "Map shading shows the fraction of lost accuracy recovered. Curves show the median and interquartile range across networks of paired balanced accuracy and d′ changes versus no current on the same 256 trials. Negative doses inhibit MD for the full trial (model only). Positive doses excite at the cue (solid) or response (dashed); reference current 0.017 model units per 2 ms step.",
                                     "d": "Top: percent correct with and without the gain clamp (median and 95% bootstrap interval, paired Wilcoxon). Clamping MD-to-PFC gain removed at least half the improvement in discrimination (d′) in all 17 clear responders. Bottom: median and interquartile range of accuracy across six measured cue strengths (55, 61, 65, 70, 75 and 80 percent). This separate comparison uses the MD gain-loss cohort also shown in E (23 networks).",
                                     "e": "Median with interquartile bands where shown. Sample counts are 23 gain loss, 18 PV loss, 21 recurrent loss, and 25 intact. Stimulation brought curves closer to intact in 22/23, 3/18 and 7/21 fault networks, respectively.",
                                     "f": "Top: cue-period recurrent excitation divided by inhibition after synaptic filtering, normalized within network to intact. Bottom: separate model-only interventions. Holding gain at its untreated trajectory removed at least half the estimated d′ benefit in 17 of 17 gain-loss responders under steady excitation and 9 of 10 selected PV-loss responders under hyperpolarization. In recurrent loss, the fitted versus exchanged inputs matched signed and absolute input at each time sample. The fitted d′ advantage was 1.76 (95% CI 0.81–2.87) and disappeared in all 16 networks when both cortical gain and MD spike-driven recurrence were held at untreated values. Realized MD firing was free to change."},
                   "limits": "The triangle selects the best current in hindsight. The C inset selects settings on the first trial half and reports signed paired medians on the second. The fixed-dose curves in C use the full paired trials. F uses class-specific currents, while E compares the same cue-weighted pulse train in all groups."},
                  open(out_png[:-4] + ".json", "w", encoding="utf-8"), indent=1)
        _to_all_versions(out_png); print("wrote", out_png, W, Ht); raise SystemExit(0)
    R = [row([("a", A)], [1.0]), row([("b", B), ("c", C), ("e", E)], [0.46, 0.25, 0.29]), row([("d", D)], [1.0]), row([("f", F), ("g", G)], [0.42, 0.58])]
    foot = ("Spiking PFC-MD model. Percent changes are relative to untreated accuracy on held-out trials. 'Model only' marks currents an electrode cannot deliver. "
            "Panels are the checked versions in KEY_FIGURES_20261116/CURRENT (a: 26 v29; b, c: 25 v27; d: 46 v01; e: 07 v55 panel c; f: 08f v14; g: 16o v08). "
            "Not shown: a read choosing the setting better than the fault label (six reads tested, none does).")
    fl = textwrap.wrap(foot, 150); fh_ = 70 * len(fl) + 40
    Ht = M + sum(r.height for r in R) + 110 * (len(R) - 1) + 60 + fh_ + M
    fig = Image.new("RGB", (W, Ht), "white"); y = M
    for r in R: fig.paste(r, (M, y)); y += r.height + 110
    dr = ImageDraw.Draw(fig)
    for i, t in enumerate(fl): dr.text((M, y - 50 + i * 70), t, fill="#222222", font=fS)
    fig.save(out_png, dpi=(600, 600))
    pdf = fitz.open(); pp_ = pdf.new_page(width=W * 72 / 600, height=Ht * 72 / 600); pp_.insert_image(pp_.rect, filename=out_png); pdf.save(out_png[:-4] + ".pdf")
    side = {"figure": os.path.basename(out_png), "mode": "render_fig3_consolidated.py --montage", "made": __import__("datetime").datetime.now().strftime("%Y-%m-%d %H:%M"),
            "request": "the author 19 Nov 2026: put together the best figure 3 based on all of the panels ... dense, high contrast ... a key point with every panel ... definitive",
            "sources_sha256": src, "headlines": HL, "footer": foot, "size_px": [W, Ht],
            "status_of_sources": "see KEY_FIGURES_20261116/00_INDEX.md section 'Fig 3 panels, consolidated 19 Nov (hub)'; 26 and 25 come from the common menu and 19 Nov sweep, 46 PV row and e/a PV parts use the inhibitory model-only current"}
    json.dump(side, open(out_png[:-4] + ".json", "w", encoding="utf-8"), indent=1)
    _to_all_versions(out_png); print("wrote", out_png, W, Ht); raise SystemExit(0)

from fig3_panels_20261113 import *
import figure_helpers as fh
VER = "v02"
p = OUT + "FIG_03_consolidated_%s.png" % VER
if os.path.exists(p): raise SystemExit("exists, will not overwrite: " + p)
fh.STD.update(FONT_TICK=15, FONT_AXLABEL=16); apply_figure_standard(); plt.rcParams.update({"axes.titlesize": 16, "legend.fontsize": 15, "font.size": 15})
o = open_data(); L = 38
fig = plt.figure(figsize=(26, 40)); gs = fig.add_gridspec(5, 3, height_ratios=[3.6, 4.6, 7.2, 4.6, 5.0], hspace=0.62, wspace=0.42)
def letter(ax, s, x=-0.1, y=1.12): ax.text(x, y, s, transform=ax.transAxes, fontsize=L, fontweight="bold", va="bottom", ha="right")
# ---- A
ga = gs[0, :].subgridspec(1, 4, wspace=0.42); S_ = s456_data(); axA = []
TT = ["MD gain halved", "PV output weakened"]
for r in range(2):
    Ls = s456_lines(r)
    a1 = fig.add_subplot(ga[0, 2 * r]); panel_s456_rate(a1, r, "SOM", Ls, ylabel="SOM cells, rate per cell (Hz)", title="%s\nSOM cells over the delay" % TT[r]); a2 = fig.add_subplot(ga[0, 2 * r + 1]); panel_s456_acc(a2, r, Ls, title="%s\npercent correct by instruction" % TT[r]); axA += [a1, a2]
    a1.yaxis.set_label_coords(-0.2, 0.5); a2.yaxis.set_label_coords(-0.2, 0.5)
axA[0].legend(handles=s456_legend_handles("matched split-MD current (mechanism only; line colour = break)"), loc="lower left", bbox_to_anchor=(0.0, 1.38), ncol=5, frameon=False, columnspacing=1.6, handlelength=2.2)
letter(axA[0], "A", -0.25, 1.62)
# ---- B
g = np.random.RandomState(0); axB = []
for k in range(3):
    a = fig.add_subplot(gs[1, k]); panel_circuit(a, k, g, ylabels=(k == 0), title="%s (%d networks)" % (CN[k], int((o.cl == k).sum()))); axB.append(a)
letter(axB[0], "B", -0.55, 1.14)
# ---- C
aC = fig.add_subplot(gs[2, :2]); panel_break_map(aC, marker_s=300); aC.set_xlabel("Dimension 1: SOM silenced (left)  <  healthy near +35  <  SOM and E overdriven (right)"); aC.set_ylabel("Dimension 3: MD gain wrong (down) < healthy near +28 < recurrent excitation lost (up)", fontsize=14)
aC.yaxis.set_label_coords(-0.075, 0.5)
aC.legend(handles=breakmap_handles(plain=True), frameon=False, loc="upper left", bbox_to_anchor=(1.03, 1.0), handletextpad=0.6, labelspacing=1.0, fontsize=15)
letter(aC, "C", -0.11, 1.02)
# ---- D
aD = fig.add_subplot(gs[3, 0]); panel_signature_dodged(aD, measures=SIG, legend=False); aD.set_xlabel("PFC contact measure, standard units across networks")
aD.legend(handles=[Line2D([], [], marker="o", linestyle="none", color=CC[k], markersize=11, label=CN[k]) for k in range(3)] + [Line2D([], [], color=PAL["ink"], lw=2.4, label="cluster median")], frameon=False, loc="lower left", bbox_to_anchor=(-0.05, 1.02), ncol=2, columnspacing=1.0)
aD2 = fig.add_subplot(gs[3, 1]); panel_read_budget(aD2); aD2.yaxis.set_label_coords(-0.17, 0.5); aD2.set_title("Cluster read from one PFC contact", loc="left")
letter(aD, "D", -0.55, 1.3)
# ---- E
aE = fig.add_subplot(gs[4, :2]); panel_choice(aE, final=True, legend=True); aE.set_xlabel("Share of lost performance returned on networks left out (black line: mean; points beyond the axis drawn at its edge)", fontsize=15)
letter(aE, "E", -0.3, 1.14)
# F: reserved, gs[3, 2] stays empty
fig.savefig(p, bbox_inches="tight"); print("wrote", p)
