# Paper 1 release modes extracted from the registered renderer.

import os, sys, json, glob, re

from pathlib import Path as FPath

def _ci95(A):
    from scipy.stats import t as _t
    n = A.shape[0]
    return _t.ppf(0.975, n - 1) * A.std(0, ddof=1) / np.sqrt(n)

def _rest_task_coherence(repo, size=(218, 122), axes=(.245, .47, .73, .48), label_size=7.5, legend_inside=False):
    """Rest against task-delay MD-PFC amplitude coherence (the slide 8 series) as a one-page PDF. Returns (pdf bytes, receipt)."""
    import hashlib
    import io
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    data_dir = repo / 'paper_workspace/FIG1_PI_REWORK_20261111/RESTNOISE_20261117'
    controls = [data_dir / f'RVT_RNZ0p2_T0p1_E{epoch}.json' for epoch in (13, 1)]
    trained, untrained = [json.loads(path.read_bytes())['nets'] for path in controls]
    rest = trained['s1023']['rest']['coh_mdk_pfk']
    frequency = np.asarray(rest['freq'])

    def spectra(nets, condition):
        return np.array([row[condition]['coh_mdk_pfk']['amp']['msc'] for row in nets.values()])

    figure = plt.figure(figsize=(size[0] / 72, size[1] / 72))
    ax = figure.add_axes(list(axes))
    for (left, right), fill in zip(((4, 8), (8, 13), (13, 30), (30, 80)), ('#eee', '#e5e5e5') * 2):
        ax.axvspan(left, right, color=fill, lw=0)
    difference = spectra(trained, 'task') - spectra(trained, 'rest')
    significant = np.abs(difference.mean(axis=0)) > _ci95(difference)
    for hz in frequency[significant]:
        ax.axvspan(hz - .98, hz + .98, color='#f5c542', alpha=.35, lw=0)
    for condition, color, label in (('task', '#111111', 'Task (delay)'), ('rest', '#af3026', 'Rest (2× noise)')):
        values = spectra(trained, condition)
        mean, interval = values.mean(axis=0), _ci95(values)
        ax.fill_between(frequency, mean - interval, mean + interval, color=color, alpha=.20, lw=0)
        ax.plot(frequency, mean, color=color, lw=1.1, label=label)
    for condition, style in (('task', '-'), ('rest', '--')):
        ax.plot(frequency, spectra(untrained, condition).mean(axis=0), style, color='.53', lw=.8,
                label=f'Untrained {condition}')
    ax.plot(frequency, rest['amp']['null95'], ':', color='.35', lw=.9, label='Shuffled, 95th pct.')
    ax.set(xlim=(4, 80), ylim=(0, .33), xticks=(10, 30, 50, 70), yticks=(0, .15, .30))
    ax.set_xlabel('Frequency (Hz)', fontsize=label_size, labelpad=1)
    ax.set_ylabel('MD–PFC amplitude\ncoherence', fontsize=label_size, labelpad=2)
    ax.tick_params(labelsize=7, width=.65, length=2, pad=2)
    ax.spines[['right', 'top']].set_visible(False)
    handles, labels = ax.get_legend_handles_labels()
    handles.append(Patch(facecolor='#f5c542', alpha=.35))
    labels.append('Task–rest, 95% CI')
    if legend_inside:      # the curves are near zero above 35 Hz, so the key sits in that empty corner
        ax.legend(handles, labels, loc='upper right', frameon=True, framealpha=.92, facecolor='white', edgecolor='none', fontsize=7,
                  handlelength=1.4, handletextpad=.4, labelspacing=.12, borderpad=.25, borderaxespad=.15)
    else:
        figure.legend(handles, labels, loc='lower center', ncol=2, frameon=False,
                      fontsize=7, handlelength=1.6, handletextpad=.4, columnspacing=.8, borderaxespad=.2)
    plot = io.BytesIO()
    with plt.rc_context({'pdf.fonttype': 42}):
        figure.savefig(plot, format='pdf')
    plt.close(figure)
    return plot.getvalue(), {
        'networks': len(trained), 'inputs': {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in controls},
        'paired_interval_excludes_zero_hz': frequency[significant].tolist()}

if len(sys.argv) in (3, 4) and sys.argv[1] == '--paper-fig1-noD':
    import hashlib
    import pymupdf as pdf
    import matplotlib.font_manager as _fm
    current = FPath(sys.argv[2])
    dense_a = sys.argv[3:] == ['denseA']
    coh8 = sys.argv[3:] in (['coh8'], ['denseA'])
    import numpy as np                     # module-level name used by _ci95
    target = current / ('01_fig1_model_task_v57' if dense_a else '01_fig1_model_task_v56' if coh8 else '01_fig1_model_task_v55')
    supplement = current / 'S01_rest_task_rates_v01'
    for path in ((target,) if coh8 else (target, supplement)):
        if any(path.with_suffix(ext).exists() for ext in ('.pdf', '.png', '.json')):
            raise FileExistsError(path)
    v53, v54 = current / '01_fig1_model_task_v53.pdf', current / '01_fig1_model_task_v54.pdf'
    digests = {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in (v53, v54)}
    if not (digests[v53.name].startswith('2de4fac3c934') and digests[v54.name].startswith('1c4f765dbb55')):
        raise ValueError(f'Fig 1 inputs differ from the checked versions: {digests}')
    bold = _fm.findfont(_fm.FontProperties(family='DejaVu Sans', weight='bold'))
    left, right, gap = 12.0, 528.0, 6.0
    # content bands of v53 in points (measured from its PNG): A 3.5 to 203, B 207.5 to 387.2, C 397.5 to 601.2; letters sit left of x = 14
    a_clip, b_clip, c_clip = pdf.Rect(14, 0, 466, 205), pdf.Rect(18, 205, 495, 390), pdf.Rect(0, 392, 530, 605)
    a_h = a_clip.height * (right - left) / a_clip.width
    if dense_a:
        parts = (pdf.Rect(36, 28, 189, 164), pdf.Rect(189, 7, 312, 205), pdf.Rect(380, 6, 463, 205))
        part_gap = 6.0
        a_scale = (right - left - 2 * part_gap) / sum(r.width for r in parts)
        a_h = max(r.height for r in parts) * a_scale
    b_h = b_clip.height * (right - left) / b_clip.width
    a_top, b_top = 0.0, a_h + gap
    c_top = b_top + b_h + gap
    height = c_top + c_clip.height
    with pdf.open(v53) as source, pdf.open(v54) as with_d:
        doc = pdf.open()
        page = doc.new_page(width=530, height=height)
        if dense_a:
            x = left
            for part in parts:
                w, h = part.width * a_scale, part.height * a_scale
                y = a_top + (a_h - h) / 2                                        # each part centred in the row
                page.show_pdf_page(pdf.Rect(x, y, x + w, y + h), source, 0, clip=part)
                x += w + part_gap
        else:
            page.show_pdf_page(pdf.Rect(left, a_top, right, a_top + a_h), source, 0, clip=a_clip)
        page.show_pdf_page(pdf.Rect(left, b_top, right, b_top + b_h), source, 0, clip=b_clip)
        page.show_pdf_page(pdf.Rect(0, c_top, 530, c_top + c_clip.height), source, 0, clip=c_clip)
        if coh8:
            repo = next(p_ for p_ in FPath(__file__).resolve().parents if (p_ / 'paper_workspace').is_dir())
            slot = pdf.Rect(290, c_top, 530, c_top + c_clip.height)              # the right part of C, beside the slide-4 raster
            plot, coherence8 = _rest_task_coherence(repo, size=(slot.width, slot.height), axes=(.22, .17, .75, .79),
                                                    label_size=8, legend_inside=True)
            page.draw_rect(slot, color=None, fill=(1, 1, 1))
            with pdf.open(stream=plot, filetype='pdf') as spectrum:
                page.show_pdf_page(slot, spectrum, 0)
        for letter, y in (('A', a_top + 12), ('B', b_top + 12)):
            page.insert_text((1, y), letter, fontfile=bold, fontname='Fig1Letter55', fontsize=10)
        doc.save(target.with_suffix('.pdf'), garbage=4, deflate=True)
        doc[0].get_pixmap(matrix=pdf.Matrix(4, 4), alpha=False).save(target.with_suffix('.png'))
        doc.close()
        if coh8:
            target.with_suffix('.json').write_text(json.dumps({'what': 'Fig 1 v57 with compact A and 18-network rest/task coherence in C' if dense_a else 'Fig 1 v56 with 18-network rest/task coherence in C',
                                                               'source_sha256': digests, 'data_changed': False, 'coherence': coherence8,
                                                               'page_pt': [530, round(height, 1)]}, indent=2, default=str), encoding='utf-8')
            raise SystemExit(0)
        d_clip = pdf.Rect(14, 605, 530, with_d[0].rect.height)
        sup = pdf.open()
        sp = sup.new_page(width=d_clip.width + 4, height=d_clip.height + 4)
        sp.show_pdf_page(pdf.Rect(2, 2, d_clip.width + 2, d_clip.height + 2), with_d, 0, clip=d_clip)
        sup.save(supplement.with_suffix('.pdf'), garbage=4, deflate=True)
        sup[0].get_pixmap(matrix=pdf.Matrix(4, 4), alpha=False).save(supplement.with_suffix('.png'))
        sup.close()
    for path, what in ((target, 'Fig 1 without panel D; A and B widened to 516 pt, C as v53'),
                       (supplement, 'former Fig 1 D (slide 6, rest against task firing, words at the registered sizes), for the supplement')):
        path.with_suffix('.json').write_text(json.dumps({'what': what, 'source_sha256': digests, 'data_changed': False,
                                                         'page_pt': [530, round(height, 1)] if path == target else None}, indent=2), encoding='utf-8')
    raise SystemExit(0)

if len(sys.argv) == 4 and sys.argv[1:2] == ['--paper-fig2-standard'] and sys.argv[3] in ('noC', 'fillB'):
    import hashlib
    import io
    import numpy as np
    import pymupdf as pdf
    import matplotlib.font_manager as _fm
    from PIL import Image, ImageDraw

    current = FPath(sys.argv[2])
    if sys.argv[3:] == ['fillB']:
        # Recompose the signed Panel B artwork without rescoring.
        source = current / '02_fig2_behaviour_validation_v58.pdf'
        digest = hashlib.sha256(source.read_bytes()).hexdigest()
        if digest != 'b6d2bd88463a41cc7054aef66ba937b203997f9dbb3ba4b73e2dfdc67ff7060e':
            raise ValueError('Figure 2 v58 differs from the registered artwork')
        target = current / '02_fig2_behaviour_validation_v60'
        if any(target.with_suffix(ext).exists() for ext in ('.pdf', '.png', '.json')):
            raise FileExistsError(target)
        wide = 530.0
        with pdf.open(source) as original, pdf.open() as doc:
            spans = [s for b in original[0].get_text('dict')['blocks'] if 'lines' in b
                     for line in b['lines'] for s in line['spans']]
            height = original[0].rect.height
            page = doc.new_page(width=wide, height=height)

            def place(clip, dest, src=original):
                page.show_pdf_page(pdf.Rect(dest), src, 0, clip=pdf.Rect(clip), keep_proportion=False)

            def bands(x0, x1, old, new):
                def mapped(y):
                    return float(np.interp(y, old, new))
                for a, b, c, d in zip(old, old[1:], new, new[1:]):
                    place((x0, a, x1, b), (x0, c, x1, d))
                labels = []
                for span in spans:
                    r = pdf.Rect(span['bbox'])
                    if x0 <= (r.x0 + r.x1) / 2 < x1 and old[0] <= (r.y0 + r.y1) / 2 < old[-1]:
                        page.draw_rect((r.x0, mapped(r.y0), r.x1, mapped(r.y1)),
                                       color=None, fill=(1, 1, 1))
                        if span['text'] not in ('A', 'B', 'C', 'D', 'E', 'F'):
                            labels.append(r)
                # Clear all old glyphs before placing labels to avoid erasing neighboring ticks.
                for r in labels:
                    cy = mapped((r.y0 + r.y1) / 2)
                    place(r, (r.x0, cy - r.height / 2, r.x1, cy + r.height / 2))
                return mapped

            place(original[0].rect, page.rect)
            page.draw_rect((350, 0, wide, 274), color=None, fill=(1, 1, 1))
            # Expand only the trial raster; keep rate traces and glyph sizes unchanged.
            bands(350, wide, [0, 25, 98, 124, 140, 156],
                  [0, 25, 204, 230, 246, 264])
            font = _fm.findfont(_fm.FontProperties(family='DejaVu Sans', weight='bold'))
            page.insert_text((365, 11), 'B', fontfile=font, fontname='EqualRowLetter', fontsize=10)
            doc.save(target.with_suffix('.pdf'), garbage=4, deflate=True)
            page.get_pixmap(matrix=pdf.Matrix(4, 4), alpha=False).save(target.with_suffix('.png'))
        target.with_suffix('.json').write_text(json.dumps({
            'what': 'Figure 2: B rasters fill the original A/B row; A and C-E unchanged',
            'data_changed': False, 'source_sha256': {source.name: digest},
            'page_pt': [wide, height],
            'layout': {'changed_region_pt': [350, 0, wide, 274],
                       'B_raster_height_pt': [73, 179], 'A_C_D_E_unchanged': True},
            'panels': {'A': 'psychometric and reversal, with paired rule d-prime',
                       'B': 'two example pyramidal cells', 'C': 'rule and context coding',
                       'D': 'state space', 'E': 'Schmitt comparison'},
        }, indent=2), encoding='utf-8')
        print(f'{target.name}: {wide:g} x {height:g} pt; data unchanged')
        raise SystemExit(0)
    target = current / '02_fig2_behaviour_validation_v58'
    if any(target.with_suffix(ext).exists() for ext in ('.pdf', '.png', '.json')):
        raise FileExistsError(target)
    figures = FPath(__file__).resolve().parent.parent / 'FIG_01_substrate'
    source = figures / 'FIG_02_behaviour_validation_v52.pdf'
    slide = figures / 'pi_slides_20261113' / 'f1g_statespace_slide12_fromdeck_v01.png'
    digests = {}
    for path, prefix in ((source, 'e96d2e8f095d'), (slide, 'ffa71412c6da')):
        digests[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        if not digests[path.name].startswith(prefix):
            raise ValueError(f'Figure 2 input differs from the checked version: {path}')
    space = Image.open(slide).convert('RGB')
    trim = Image.eval(space.convert('L'), lambda v: 255 if v < 245 else 0).getbbox()    # the white-margin trim of the slide swap
    space = space.crop((max(0, trim[0] - 12), max(0, trim[1] - 12), min(space.size[0], trim[2] + 12), min(space.size[1], trim[3] + 12)))
    # v53 moved the attend vision / attend audition key from this panel to B: clear the same two rows, in image coordinates.
    sx, sy = space.width / 290, space.height / 104.4
    ImageDraw.Draw(space).rectangle((207 * sx, 76 * sy, 282 * sx, 92.5 * sy), fill='white')
    font = _fm.findfont(_fm.FontProperties(family='DejaVu Sans', weight='bold'))
    wide, state_w = 530, 470
    state_h = state_w * space.height / space.width
    lower = 478 + state_h + 3                                # top of the Schmitt comparison block
    with pdf.open(source) as previous:
        doc = pdf.open()
        page = doc.new_page(width=wide, height=lower + 147.5)
        page.show_pdf_page(pdf.Rect(0, 0, wide, 462), previous, 0, clip=pdf.Rect(0, 0, wide, 462))                # A, B, paired d′, coding
        page.show_pdf_page(pdf.Rect(0, lower, wide, lower + 147.5), previous, 0, clip=pdf.Rect(0, 582.5, wide, 730))   # Schmitt comparison
        page.draw_rect((32, 23.8, 203, 30.5), color=None, fill=(1, 1, 1))
        page.insert_text((34.3, 29.0), 'Model-only negative current to all MD cells during the cue', fontsize=6.35)
        page.insert_text((55, 129), '50% reference', fontsize=6, color=(.28, .28, .28))
        for x, color, label in ((384, (.54, .22, .80), 'Attend vision'), (447, (1, .55, 0), 'Attend audition')):
            page.draw_line((x, 148), (x + 10, 148), color=color, width=1.4)
            page.insert_text((x + 13, 150), label, fontsize=6.2)
        stream = io.BytesIO()
        space.save(stream, format='PNG')
        page.insert_image(pdf.Rect(9, 478, 9 + state_w, 478 + state_h), stream=stream.getvalue())
        page.draw_rect((0, 274, 9.5, 287), color=None, fill=(1, 1, 1))     # the coding panel's former letter C
        # A new font name: reusing 'PaperBold' would write this machine's glyph numbers against the font embedded in the v52 page.
        # Replace the Schmitt block's embedded F with the paper's E.
        page.draw_rect((0, lower + 1, 10.5, lower + 22), color=None, fill=(1, 1, 1))
        for x, y, mark in ((1, 284, 'C'), (1, 473, 'D'), (1, lower + 18.1, 'E')):
            page.insert_text((x, y), mark, fontfile=font, fontname='PanelLetter55', fontsize=10)
        doc.save(target.with_suffix('.pdf'), garbage=4, deflate=True)
        doc[0].get_pixmap(matrix=pdf.Matrix(4, 4), alpha=False).save(target.with_suffix('.png'))
    target.with_suffix('.json').write_text(json.dumps({
        'what': 'Fig 2 v58, original behaviour validation with coherence in Fig 1', 'data_changed': False,
        'source_sha256': digests, 'page_pt': [wide, round(lower + 147.5, 1)],
        'panels': {'A': 'Psychometric and reversal with paired rule d′', 'B': 'Two example pyramidal cells',
                   'C': 'Rule and context coding', 'D': 'State space from slide 12 (470 pt wide)',
                   'E': 'Schmitt comparison'}, 'panel_letter_pt': 10,
    }, indent=2), encoding='utf-8')
    raise SystemExit(0)

raise SystemExit("Use reproduce-figure.sh with a registered Paper 1 figure.")
