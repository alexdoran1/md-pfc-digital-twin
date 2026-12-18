# Paper 1 release modes extracted from the registered renderer.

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
    from fig3_panels_20261113 import draw_mechanism_circuit, PAPER_FAULT_MARKERS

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
    out = Path(COLLECTION) / ("FIG_03_consolidated_v52" if pulse_strip else "FIG_03_consolidated_v51" if shape_key else "FIG_03_consolidated_v50" if SLIDE19 else "FIG_03_consolidated_v41" if DENSE else "FIG_03_consolidated_v40" if SLIDE28 else "FIG_03_consolidated_v39" if LEAN else "FIG_03_consolidated_v38" if STD else "FIG_03_consolidated_v37")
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

            for j, label in enumerate(("Fault", "MD gain loss", "Weak PV output", "Weak recurrence",
                                       "Fill: deficit returned", "<25%", "50–75%",
                                       "Dot: inhibition best", "Best tested input")):
                indent = 22 if j in (1, 2, 3) else 11 if j in (5, 6) else 0
                page.insert_text((x + indent, y + 9.5 * j), label, fontsize=7, fontname="slideArial", fontfile=regular_file)
                if j in (1, 2, 3):
                    if not shape_key:
                        legend_badge(x + 15, y + 9.5 * j - 2.3, j)
            yy = y + 9.5 - 2.3
            if shape_key:
                page.draw_rect(fitz.Rect(x+.2,yy-2.8,x+5.8,yy+2.8),color=(.12,)*3,width=.65)
            else:
                page.draw_circle((x + 3, yy), 2.8, color=(.12,)*3, width=.65)
            yy += 9.5
            if shape_key:
                page.draw_circle((x+3,yy),2.8,color=(.12,)*3,width=.65)
            else:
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
            # Use A's fault IDs and B's names in the slide's sweep legend.
            page.draw_rect(fitz.Rect(243, h0 + 170, 382, h0 + 195), color=None, fill=(1, 1, 1))
            for vertical_offset, number, label in (
                (174.6, 2, "Weak PV output (18 networks)"),
                (182.2, 3, "Weak recurrence (21 networks)"),
                (189.9, 3, "Weak recurrence, choice-timed input"),
            ):
                legend_badge(222, h0 + vertical_offset, number)
                page.insert_text((244, h0 + vertical_offset + 2.1), label, fontsize=6.5, fontname="slideArial")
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
        extra.update(fault_markers=PAPER_FAULT_MARKERS, plotted_lower_panels=plotted, additional_flag="--fault-symbols")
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


# Paper 1 Fig. 4 uses the existing Fig. 3 compensation panels and common palette.
if "--repair" in sys.argv:
    import hashlib, json
    from pathlib import Path
    import fitz
    from matplotlib import font_manager
    from PIL import Image, ImageDraw, ImageFont
    import pandas as pd

    width, margin, letter_height, gap = 5400, 90, 110, 42
    if "--bars" in sys.argv:
        current = Path(sys.argv[sys.argv.index("--bars") + 1])
        source, summary = current / "60_FIG_04_repair_v19.png", current / "60_FIG_04_repair_v17.json"
        pins = {source.name: "cec7af1f05996a513f30ea3647a2717176c639fae7338e2671353467bcf18865",
                summary.name: "907c13d03d335d68c4389c0940ee153cf516dec256975e702e1108caeb11b301"}
        for path in (source, summary):
            if hashlib.sha256(path.read_bytes()).hexdigest() != pins[path.name]:
                raise ValueError(f"Figure 5 source changed: {path}")
        out = current / "60_FIG_04_repair_v20"
        if any(out.with_suffix(e).exists() for e in (".png", ".pdf", ".json")):
            raise FileExistsError(out)
        values = json.loads(summary.read_text(encoding="utf-8"))["values"]["paired_behavioral_estimates"]
        if [(r["n_lesion"], r["n_intact"]) for r in values] != [(23, 25), (18, 18), (21, 21), (21, 21)]:
            raise ValueError("Figure 5C cohort changed")
        import matplotlib.pyplot as plt
        font_dir = Path(os.environ.get("PAPER1_FONT_DIR", "C:/Windows/Fonts"))
        for name in ("arial.ttf", "arialbd.ttf"):
            font_manager.fontManager.addfont(str(font_dir / name))
        set_panel_type(plt); plt.rcParams["font.family"] = "Arial"
        with Image.open(source) as old:
            assembled = old.convert("RGB")
        plot = compensation_plot(Image, values, width - 2 * margin, "bars")
        top = assembled.height - margin - plot.height
        assembled.paste(plot, (margin, top))
        assembled.save(out.with_suffix(".png"), dpi=(600, 600))
        with fitz.open() as doc:
            page = doc.new_page(width=7.4 * 72, height=7.4 * 72 * assembled.height / width)
            page.insert_image(page.rect, filename=str(out.with_suffix(".png")))
            doc.save(out.with_suffix(".pdf"), deflate=True)
        out.with_suffix(".json").write_text(json.dumps(dict(
            mode="--repair --bars CURRENT", source_sha256=pins,
            replaced_box=[margin, top, width-margin, top+plot.height],
            paired_behavioral_estimates=values, baseline=0,
            interval="Unchanged 95% network-bootstrap intervals",
            condition_encoding="Filled lesion; white with colored outline intact",
            fault_markers=["square", "circle", "triangle", "triangle"],
            panels_A_B="pixel-identical to v19", data_changed=False), indent=2), encoding="utf-8")
        print("Figure 5 v20: C = paired bars with unchanged estimates and intervals; A/B unchanged")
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
    COMPACT5 = "--compact" in sys.argv or MD1_21
    BALANCED5 = "--balanced" in sys.argv or COMPACT5
    DENSE5 = "--dense" in sys.argv or BALANCED5
    SLIDE38 = "--with-slide38" in sys.argv or DENSE5
    PLOTB = "--plot-b" in sys.argv or SLIDE38
    LEAN = LEAN or PLOTB
    STD = STD or PLOTB
    version = "v17" if MD1_21 else "v16" if COMPACT5 else "v15" if BALANCED5 else "v14" if DENSE5 else "v13" if SLIDE38 else "v12" if PLOTB else "v11" if LEAN else "v10" if STD else "v09"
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
    width, margin, letter_height, gap = 5400, 90, 110, 42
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
    clamp = pd.read_csv(evidence("EXPORT_MDGAIN_FREEZE_FOR_CODEX_20261115.csv"))
    pathway, _, cue, checks = draw_recurrent_pathway_panel(
        Image, ImageDraw, ImageFont, evidence, clamp, width, margin, regular, bold, repair=True, text_px=text_px
    )
    claims_path = Path(os.environ.get("PAPER1_CLAIMS", Path.home()
                       / "OneDrive/Desktop/SNN/CONNECTED_TEST_MINIMAL_20261105"
                       / "28_PAPER1_MECHANISM_CLAIMS_AND_EVIDENCE.md"))
    claims_bytes = claims_path.read_bytes()
    sources[claims_path.name] = hashlib.sha256(claims_bytes).hexdigest()
    if COMPACT5 and sources[claims_path.name] != "dd85324223d3859bdfc69cb1ac80b7298ee242b13675e3eac22921f9e93de2f5":
        raise ValueError("Figure 5 requires the archived claims snapshot for v16")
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
                              "B": "Mechanism circuits from reference slide 38" if SLIDE38 else "Separate pathway checks",
                              **({"C": "Paired d′ contrasts for four MD inputs"} if PLOTB else {})},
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
    slides = Path(REPO) / "spiking-model-pfc-md-nov-2025/scripts/+++m_l_gating_reference/figures/FIG_01_substrate/pi_slides_20261113"
    expect = {"slide26_image23.png": "39bb651a2308", "slide27_image24.png": "5877661e6af6", "slide35_image32.png": "c2bb9f02791b",
              "slide37_image34.png": "1fb1c9ff4a06", "slide54_image47.png": "b458ee3edadb"}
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
        doc = fitz.open(); page = doc.new_page(width=530, height=top + sum(heights) + gap * (len(images) - 1) + 6)
        y = top
        for i, (im, h) in enumerate(zip(images, heights)):
            stream = io.BytesIO(); im.save(stream, format="PNG")
            page.insert_image(fitz.Rect(7, y, 7 + slot, y + h), stream=stream.getvalue())
            if len(images) > 1:
                page.insert_text((1, y + 2), "AB"[i], fontsize=10, fontname="suppLetter", fontfile=bold)
            y += h + gap
        target = current / stem
        doc.save(target.with_suffix(".pdf"), garbage=4, deflate=True)
        doc[0].get_pixmap(dpi=300).save(target.with_suffix(".png"))
        doc.close()
        target.with_suffix(".json").write_text(json.dumps({"mode": "render_fig3_consolidated.py --supplement-slides", "slides": names,
            "slide_sha256": {n: digests[n] for n in names}, "recount": "CODEX_RECOUNT_DECK_SLIDES_20261126",
            "changes": ("slide 54: fault-column network counts, delay-suppressed decoding cell (-0.6 pp), kick interaction denominators (cortical response)"
                        if stem.startswith("S05") else "none; artwork as in the deck")}, indent=1), encoding="utf-8")
        print("wrote", target)
    raise SystemExit(0)

raise SystemExit("Use reproduce-figure.sh with a registered Paper 1 figure.")
