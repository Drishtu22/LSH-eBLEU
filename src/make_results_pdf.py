"""Builds results/LSH-eBLEU_results.pdf from the files in results/ and plots/."""

import json
import re

import numpy as np
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate,
                                Spacer, Table, TableStyle)


OUTPUT = "results/LSH-eBLEU_results.pdf"
SHORT_OUTPUT = "results/LSH-eBLEU_results_summary.pdf"
FONTS = "C:/Windows/Fonts/"
pdfmetrics.registerFont(TTFont("Body", FONTS + "segoeui.ttf"))
pdfmetrics.registerFont(TTFont("Body-Bold", FONTS + "segoeuib.ttf"))
pdfmetrics.registerFont(TTFont("Body-Italic", FONTS + "segoeuii.ttf"))
pdfmetrics.registerFont(TTFont("Serif-Bold", FONTS + "georgiab.ttf"))
pdfmetrics.registerFont(TTFont("Serif-Italic", FONTS + "georgiai.ttf"))
pdfmetrics.registerFontFamily("Body", normal="Body", bold="Body-Bold", italic="Body-Italic")

INK = colors.HexColor("#1F2430")
MUTED = colors.HexColor("#5A5F6C")
ACCENT = colors.HexColor("#A6431E")
RULE = colors.HexColor("#CDC8BC")
HEAD_BG = colors.HexColor("#EEEBE4")
HIGHLIGHT = colors.HexColor("#F6E7DF")

STYLES = {
    "title": ParagraphStyle("title", fontName="Serif-Bold", fontSize=24, leading=29, textColor=INK),
    "subtitle": ParagraphStyle("subtitle", fontName="Serif-Italic", fontSize=13, leading=17, textColor=MUTED),
    "eyebrow": ParagraphStyle("eyebrow", fontName="Body-Bold", fontSize=8, leading=11, textColor=ACCENT),
    "h1": ParagraphStyle("h1", fontName="Serif-Bold", fontSize=15, leading=19, textColor=INK,
                         spaceBefore=10, spaceAfter=6),
    "h2": ParagraphStyle("h2", fontName="Body-Bold", fontSize=10.5, leading=14, textColor=INK,
                         spaceBefore=8, spaceAfter=4),
    "body": ParagraphStyle("body", fontName="Body", fontSize=9.5, leading=13.5, textColor=INK,
                           alignment=TA_LEFT, spaceAfter=5),
    "caption": ParagraphStyle("caption", fontName="Body", fontSize=8.5, leading=11.5, textColor=MUTED,
                              spaceBefore=3, spaceAfter=10),
    "cell": ParagraphStyle("cell", fontName="Body", fontSize=8.5, leading=11, textColor=INK),
    "cell_bold": ParagraphStyle("cell_bold", fontName="Body-Bold", fontSize=8.5, leading=11, textColor=INK),
    "bullet": ParagraphStyle("bullet", fontName="Body", fontSize=9.5, leading=13.5, textColor=INK,
                             leftIndent=12, bulletIndent=2, spaceAfter=4),
}

LABELS = {"bleu": "Sentence BLEU", "chrf": "chrF", "soft_exact": "Soft matching, no LSH",
          "lsh_ebleu": "LSH-eBLEU (ours)"}
METRICS = ["bleu", "chrf", "soft_exact", "lsh_ebleu"]
PAIRS = ["de-en", "en-cs", "en-de", "en-ru", "en-zh", "ru-en", "zh-en"]


def p(text, style="body"):
    return Paragraph(text, STYLES[style])


def table(rows, widths, highlight_rows=(), number_cols=None, bold_first_col=False):
    """rows[0] is the header. number_cols are right-aligned."""
    number_cols = number_cols if number_cols is not None else range(1, len(rows[0]))
    data = []
    for i, row in enumerate(rows):
        cells = []
        for j, value in enumerate(row):
            style = "cell_bold" if i == 0 or (bold_first_col and j == 0) or i in highlight_rows else "cell"
            cells.append(Paragraph(str(value), STYLES[style]))
        data.append(cells)
    t = Table(data, colWidths=widths, hAlign="LEFT", repeatRows=1)
    style = [
        ("BACKGROUND", (0, 0), (-1, 0), HEAD_BG),
        ("LINEBELOW", (0, 0), (-1, 0), 0.8, INK),
        ("LINEBELOW", (0, 1), (-1, -1), 0.4, RULE),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]
    for j in number_cols:
        style.append(("ALIGN", (j, 0), (j, -1), "RIGHT"))
    for i in highlight_rows:
        style.append(("BACKGROUND", (0, i), (-1, i), HIGHLIGHT))
    t.setStyle(TableStyle(style))
    # Paragraph cells ignore ALIGN, so right-align numeric paragraphs directly
    for i, row in enumerate(data):
        for j in number_cols:
            row[j].style = ParagraphStyle(f"r{i}{j}", parent=row[j].style, alignment=2)
    return t


def figure(path, width_mm=165):
    img = Image(path)
    ratio = img.imageHeight / img.imageWidth
    img.drawWidth = width_mm * mm
    img.drawHeight = width_mm * mm * ratio
    return img


def f3(x):
    return f"{x:.3f}"


def fmt_int(x):
    return f"{int(round(x)):,}"


def corr_lookup(frame):
    return {(r.lp, r.metric): (r.pearson, r.kendall) for r in frame.itertuples()}


def crossover_words(scaling):
    """Reference length where LSH and exact cost cross, interpolated on log-log axes (as in Figure 6)."""
    ratio = scaling["lsh_cost_ratio"].to_numpy()
    words = scaling["reference_words"].to_numpy()
    for i in range(len(ratio) - 1):
        if ratio[i] >= 1 > ratio[i + 1]:
            t = np.log(ratio[i]) / (np.log(ratio[i]) - np.log(ratio[i + 1]))
            return float(np.exp(np.log(words[i]) + t * (np.log(words[i + 1]) - np.log(words[i]))))
    return None


def footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Body", 7.5)
    canvas.setFillColor(MUTED)
    canvas.drawString(18 * mm, 10 * mm, "LSH-eBLEU · Group 49 · Results")
    canvas.drawRightString(A4[0] - 18 * mm, 10 * mm, f"{doc.page}")
    canvas.restoreState()


def build():
    params = json.load(open("results/selected_params.json"))
    dev = corr_lookup(pd.concat([
        pd.read_csv("results/baseline_correlations_dev.csv"),
        pd.read_csv("results/dev_soft_exact_correlations.csv"),
        pd.read_csv("results/dev_lsh_ebleu_correlations.csv"),
    ]))
    test = corr_lookup(pd.read_csv("results/test_correlations.csv"))
    boot = pd.read_csv("results/test_bootstrap.csv").set_index("comparison")
    seeds = pd.read_csv("results/test_lsh_seeds.csv")
    eff = json.load(open("results/test_efficiency.json"))
    scaling = pd.read_csv("results/scaling.csv")
    delta_sweep = pd.read_csv("results/dev_delta_sweep.csv")
    grid = pd.read_csv("results/dev_lsh_grid.csv")
    collision = pd.read_csv("results/collision_check.csv")
    en_zh = pd.read_csv("results/en_zh_diagnosis.csv").set_index("split")
    sanity = open("results/sanity_log.txt", encoding="utf-8").read()

    delta, k, L = params["delta"], params["k"], params["L"]
    story = []

    # Title
    story += [
        p("GROUP 49 · PROJECT RESULTS · 27 NOVEMBER 2026", "eyebrow"),
        Spacer(1, 4),
        p("Locality Sensitive Hashing–eBLEU", "title"),
        p("Approximate Semantic n-gram Matching Pipeline: results", "subtitle"),
        Spacer(1, 8),
        table([["Name", "Roll number"], ["Disha Lakhanpal", "1024150295"], ["Diksha Julka", "1024150294"]],
              [60 * mm, 40 * mm], number_cols=[]),
        Spacer(1, 12),
    ]

    lsh_t, bleu_t, chrf_t = test[("avg", "lsh_ebleu")], test[("avg", "bleu")], test[("avg", "chrf")]
    story += [
        p("Headline numbers (WMT20 held-out test set, average over 7 language pairs)", "h2"),
        table([
            ["", "Pearson ρ", "Kendall τ", "Similarity computations"],
            ["Sentence BLEU", f3(bleu_t[0]), f3(bleu_t[1]), "–"],
            ["chrF", f3(chrf_t[0]), f3(chrf_t[1]), "–"],
            ["Soft matching, no LSH", f3(test[("avg", "soft_exact")][0]), f3(test[("avg", "soft_exact")][1]),
             f"{fmt_int(eff['exact']['similarity_computations'])} (100%)"],
            ["LSH-eBLEU (ours)", f3(lsh_t[0]), f3(lsh_t[1]),
             f"{fmt_int(eff['lsh']['similarity_computations'])} ({eff['similarity_fraction']:.1%})"],
        ], [55 * mm, 25 * mm, 25 * mm, 55 * mm], highlight_rows=[4]),
        Spacer(1, 10),
    ]

    # 1. Setup
    story += [
        p("1  Experimental setup", "h1"),
        table([
            ["Item", "Value"],
            ["Data", "WMT Direct Assessment human judgements (Hugging Face: RicardoRei/wmt-da-human-evaluation)"],
            ["Development set", "WMT19: 3,920 segments, 560 per language pair (used for all tuning)"],
            ["Test set", "WMT20: 3,920 segments, 560 per language pair (scored once, settings frozen)"],
            ["Language pairs", "de-en, ru-en, zh-en (into English); en-cs, en-de, en-ru, en-zh (out of English)"],
            ["Sampling", "Random sample per pair with seed 42"],
            ["Human label", "Standardised Direct Assessment score (z-score per annotator)"],
            ["Word vectors", "fastText cc.<lang>.300 for en, cs, de, ru, zh; 400k most frequent words; "
                             "SIF weights α = a ⁄ (a + P(w)), a = 10⁻³"],
            ["Tokenisation", "sacrebleu 13a; Chinese: jieba word segmentation for the soft metrics, "
                             "sacrebleu character tokenizer for BLEU"],
            ["Settings (from WMT19)", f"δ = {delta}, k = {k} bits, L = {L} tables, hyperplane seed {params['seed']}"],
            ["Agreement measure", "Pearson ρ and Kendall τ with the human score, per language pair, "
                                  "then the unweighted average over the 7 pairs"],
        ], [38 * mm, 127 * mm], number_cols=[], bold_first_col=True),
    ]

    # 2. Tuning
    best_delta_row = delta_sweep.loc[delta_sweep["delta"] == delta].iloc[0]
    bleu_delta_row = delta_sweep.loc[delta_sweep["delta"] == 1.0].iloc[0]
    chosen = grid[(grid["k"] == k) & (grid["L"] == L)].iloc[0]
    eligible = ((grid["pearson"] >= params["dev_exact_soft"]["pearson"] - params["tolerance"])
                & (grid["kendall"] >= params["dev_exact_soft"]["kendall"] - params["tolerance"])).sum()
    story += [
        PageBreak(),
        p("2  Tuning on the WMT19 development set", "h1"),
        p("2.1  Similarity threshold δ", "h2"),
        figure("plots/fig1_delta_sweep.png", 150),
        p(f"Figure 1. Exact soft matching (no LSH) for δ from 0.50 to 1.00. The best average Pearson is at "
          f"δ = {delta} (ρ = {f3(best_delta_row.pearson)}, τ = {f3(best_delta_row.kendall)}); "
          f"δ = 1 accepts exact matches only and equals sentence BLEU (ρ = {f3(bleu_delta_row.pearson)}).",
          "caption"),
        p("2.2  Hash settings k and L", "h2"),
        figure("plots/fig2_k_L_tradeoff.png", 150),
        p(f"Figure 2. All 42 combinations of k ∈ {{4, 6, …, 16}} and L ∈ {{1, 2, 4, 8, 16, 32}} at δ = {delta}. "
          f"{eligible} combinations stay within {params['tolerance']} of exact soft matching on both ρ and τ; "
          f"of these, k = {k}, L = {L} needs the fewest similarity computations "
          f"({chosen.sim_fraction:.1%} of all pairs, ρ = {f3(chosen.pearson)}).", "caption"),
    ]

    dev_rows = [["Pair"] + [LABELS[m] for m in METRICS]]
    for lp in PAIRS + ["avg"]:
        dev_rows.append([lp if lp != "avg" else "Average"] + [f3(dev[(lp, m)][0]) for m in METRICS])
    dev_rows.append(["Average Kendall τ"] + [f3(dev[("avg", m)][1]) for m in METRICS])
    story += [KeepTogether([
        p("2.3  All metrics on WMT19 (Pearson ρ)", "h2"),
        table(dev_rows, [33 * mm, 33 * mm, 33 * mm, 33 * mm, 33 * mm], highlight_rows=[8], bold_first_col=True),
        p("Table 1. Development-set correlations. LSH-eBLEU uses the settings chosen above; these numbers "
          "were used for tuning and are therefore optimistic.", "caption"),
    ])]

    # 3. Test results
    rows = [["Metric", "Pearson ρ", "95% interval", "Kendall τ"]]
    for m in METRICS:
        r = boot.loc[m]
        rows.append([LABELS[m], f3(test[("avg", m)][0]), f"{r.ci_low:.3f} – {r.ci_high:.3f}", f3(test[("avg", m)][1])])
    diff_rows = [["Comparison", "Difference in ρ", "95% interval", "Share of resamples ≤ 0"]]
    names = {"bleu": "BLEU", "chrf": "chrF", "soft_exact": "soft matching, no LSH"}
    for other in ["bleu", "chrf", "soft_exact"]:
        r = boot.loc[f"lsh_ebleu - {other}"]
        diff_rows.append([f"LSH-eBLEU − {names[other]}", f"{r['mean']:+.3f}",
                          f"{r.ci_low:+.3f} to {r.ci_high:+.3f}", f"{r.share_at_or_below_zero:.1%}"])
    story += [
        PageBreak(),
        p("3  Final results on the WMT20 test set", "h1"),
        p(f"All settings were frozen before WMT20 was scored (δ = {delta}, k = {k}, L = {L}). "
          "The test set was scored once.", "body"),
        p("3.1  Average over the 7 language pairs", "h2"),
        table(rows, [55 * mm, 28 * mm, 40 * mm, 28 * mm], highlight_rows=[4]),
        Spacer(1, 6),
        figure("plots/fig5_bootstrap.png", 150),
        p("Figure 3 and Table 2. Average Pearson ρ with 95% intervals from 1,000 paired bootstrap resamples "
          "of the segments within each language pair.", "caption"),
        p("3.2  Paired differences", "h2"),
        table(diff_rows, [55 * mm, 30 * mm, 40 * mm, 40 * mm]),
        p("Table 3. Differences in average Pearson ρ, computed on the same bootstrap resamples for both "
          "metrics. An interval that excludes zero indicates a reliable difference.", "caption"),
    ]

    pearson_rows = [["Pair"] + [LABELS[m] for m in METRICS]]
    kendall_rows = [["Pair"] + [LABELS[m] for m in METRICS]]
    for lp in PAIRS + ["avg"]:
        name = lp if lp != "avg" else "Average"
        pearson_rows.append([name] + [f3(test[(lp, m)][0]) for m in METRICS])
        kendall_rows.append([name] + [f3(test[(lp, m)][1]) for m in METRICS])
    widths = [33 * mm] * 5
    story += [
        PageBreak(),
        p("3.3  Per language pair", "h2"),
        figure("plots/fig4_test_per_pair.png", 160),
        p("Figure 4. Pearson ρ with human scores on WMT20 for each language pair.", "caption"),
        table(pearson_rows, widths, highlight_rows=[8], bold_first_col=True),
        p("Table 4. Pearson ρ on WMT20.", "caption"),
        table(kendall_rows, widths, highlight_rows=[8], bold_first_col=True),
        p("Table 5. Kendall τ on WMT20.", "caption"),
    ]

    dev_zh, test_zh = en_zh.loc["wmt19_dev"], en_zh.loc["wmt20_test"]
    story += [KeepTogether([
        p("3.4  The en-zh result", "h2"),
        p(f"en-zh is the only pair where the soft metrics fall well below BLEU and chrF on WMT20 "
          f"(ρ = {f3(test[('en-zh', 'lsh_ebleu')][0])} vs {f3(test[('en-zh', 'bleu')][0])} and "
          f"{f3(test[('en-zh', 'chrf')][0])}). The diagnosis below separates word segmentation from soft matching. "
          "This analysis is reported only; the frozen settings were not changed.", "body"),
        table([
            ["", "WMT19 en-zh", "WMT20 en-zh"],
            ["Word-level BLEU on jieba tokens (δ = 1)", f3(dev_zh["pearson_word_bleu_delta_1.0"]),
             f3(test_zh["pearson_word_bleu_delta_1.0"])],
            ["Soft matching, δ = 0.8", f3(dev_zh["pearson_soft_delta_0.8"]), f3(test_zh["pearson_soft_delta_0.8"])],
            ["Soft matching, δ = 0.6 (chosen)", f3(dev_zh["pearson_soft_delta_0.6"]),
             f3(test_zh["pearson_soft_delta_0.6"])],
            ["Character-level sentence BLEU", f3(dev[("en-zh", "bleu")][0]), f3(test[("en-zh", "bleu")][0])],
            ["Human score standard deviation", f"{dev_zh['human_score_sd']:.2f}", f"{test_zh['human_score_sd']:.2f}"],
            ["Reference words per segment", f"{dev_zh['ref_words_per_segment']:.1f}",
             f"{test_zh['ref_words_per_segment']:.1f}"],
        ], [80 * mm, 35 * mm, 35 * mm]),
        p("Table 6. Pearson ρ for en-zh. Even with exact matching only, word-level matching on segmented Chinese "
          f"reaches just {f3(test_zh['pearson_word_bleu_delta_1.0'])} on WMT20 against "
          f"{f3(test[('en-zh', 'bleu')][0])} for character-level BLEU, so most of the drop comes from word "
          "segmentation rather than from soft matching. WMT20 en-zh human scores also vary less than "
          "WMT19's, which makes that pair harder for every metric.", "caption"),
    ])]

    seed_rows = [["Hyperplane seed", "Pearson ρ", "Kendall τ", "Similarity computations"]]
    for r in seeds.itertuples():
        seed_rows.append([str(r.seed), f"{r.pearson:.4f}", f"{r.kendall:.4f}", fmt_int(r.similarity_computations)])
    seed_rows.append(["Mean ± sd", f"{seeds.pearson.mean():.4f} ± {seeds.pearson.std():.4f}",
                      f"{seeds.kendall.mean():.4f} ± {seeds.kendall.std():.4f}",
                      f"{fmt_int(seeds.similarity_computations.mean())}"])
    story += [KeepTogether([
        p("3.5  Sensitivity to the random hyperplanes", "h2"),
        table(seed_rows, [40 * mm, 35 * mm, 35 * mm, 45 * mm], highlight_rows=[len(seed_rows) - 1]),
        p("Table 7. LSH-eBLEU on WMT20 with five independent draws of the random hyperplanes "
          "(k, L and δ unchanged).", "caption"),
    ])]

    # 4. Efficiency
    ex, ls = eff["exact"], eff["lsh"]
    story += [
        PageBreak(),
        p("4  Efficiency", "h1"),
        p("4.1  Cost on WMT20 sentences", "h2"),
        table([
            ["", "Soft matching, no LSH", "LSH-eBLEU"],
            ["Similarity computations", fmt_int(ex["similarity_computations"]), fmt_int(ls["similarity_computations"])],
            ["Share of all-pairs comparisons", "100%", f"{eff['similarity_fraction']:.1%}"],
            ["Hash projections (k · L per n-gram)", "0", fmt_int(ls["hash_projections"])],
            ["Total 300-dimensional dot products", fmt_int(ex["total_dot_products"]), fmt_int(ls["total_dot_products"])],
            ["Wall-clock time, 3,920 segments", f"{ex['seconds']:.1f} s", f"{ls['seconds']:.1f} s"],
        ], [70 * mm, 45 * mm, 45 * mm], bold_first_col=True),
        p(f"Table 8. Counts and time for the full WMT20 set (tokenisation and embedding included in both times; "
          f"BLEU and chrF together took {eff['baselines_seconds']:.1f} s). LSH removes "
          f"{1 - eff['similarity_fraction']:.0%} of the similarity computations, but each n-gram also needs "
          f"k · L = {k * L} hash projections, so on sentences of about 25 words the total work is "
          f"{ls['total_dot_products'] / ex['total_dot_products']:.1f}× that of all-pairs matching.", "caption"),
    ]

    words = scaling["reference_words"]
    ratio = scaling["lsh_cost_ratio"]
    scale_rows = [["Segments joined", "Reference words", "Exact dot products", "LSH dot products",
                   "LSH / exact", "Exact time", "LSH time", "|Δ score|"]]
    for r in scaling.itertuples():
        scale_rows.append([str(r.segments), fmt_int(r.reference_words), fmt_int(r.exact_dot_products),
                           fmt_int(r.lsh_dot_products), f"{r.lsh_cost_ratio:.2f}",
                           f"{r.exact_seconds:.2f} s", f"{r.lsh_seconds:.2f} s", f"{r.score_difference:.2f}"])
    cross = crossover_words(scaling)
    if cross is not None:
        scale_note = (f"LSH needs fewer dot products than all-pairs matching beyond about "
                      f"{fmt_int(cross)} reference words, and {ratio.iloc[-1]:.2f}× the exact cost "
                      f"at {fmt_int(words.iloc[-1])} words.")
    else:
        scale_note = "Within the tested lengths LSH did not become cheaper than all-pairs matching."
    story += [
        p("4.2  Cost as texts get longer", "h2"),
        figure("plots/fig6_scaling.png", 150),
        p("Figure 5. Consecutive WMT20 de-en segments joined into longer documents (4 documents per length). "
          "All-pairs matching grows with the product of the two lengths; hashing grows linearly.", "caption"),
        table(scale_rows, [20 * mm, 20 * mm, 24 * mm, 24 * mm, 17 * mm, 19 * mm, 19 * mm, 17 * mm]),
        p(f"Table 9. Averages per document. {scale_note} Times are for our Python implementation; "
          "the bucket search runs in interpreted Python while all-pairs matching is one vectorised matrix "
          "product, so dot-product counts are the implementation-independent measure. "
          "|Δ score| is the absolute difference between the LSH and exact scores (0–100 scale).", "caption"),
    ]

    # 5. Verification
    def grab(pattern):
        m = re.search(pattern, sanity)
        return m.group(1) if m else "n/a"
    coll_rows = [["Mean cosine of word pair", "Pairs", "Measured share compared", "Theory, eq. (10)"]]
    for r in collision.itertuples():
        coll_rows.append([f"{r.mean_cosine:.2f}", fmt_int(r.pairs), f"{r.measured_rate:.3f}", f"{r.theory_rate:.3f}"])
    story += [
        PageBreak(),
        p("5  Verification of the implementation", "h1"),
        table([
            ["Check", "Result"],
            ["With δ = 1, our score equals sacrebleu sentence BLEU (500 WMT19 segments, en-zh excluded "
             "because of different Chinese tokenisation)",
             f"max difference {grab(r'exact ([0-9.e+-]+), LSH')} (exact) and {grab(r'LSH ([0-9.e+-]+)')} (LSH)"],
            ["Fast tuning code gives the same scores as the metric itself (300 segments, 4 settings)",
             f"max difference {grab(r'precomputed path, max abs diff: ([0-9.e+-]+)')}"],
            ["Slide example: “the car was parked outside the house” vs “the automobile stood outside the home”",
             f"BLEU {grab(r'BLEU ([0-9.]+) \|')} → soft {grab(r'soft \(delta=0.5\) ([0-9.]+)')}"],
            ["Exact matches are never lost by LSH (identical n-grams share all hash keys)", "by construction; "
             "confirmed by the δ = 1 check with LSH"],
        ], [115 * mm, 50 * mm], number_cols=[]),
        p("Table 10. Correctness checks (src/sanity_checks.py, output in results/sanity_log.txt).", "caption"),
        figure("plots/fig3_collision_curve.png", 150),
        p(f"Figure 6. Share of word pairs that LSH compares, as a function of their cosine similarity "
          f"(k = {k}, L = {L}; 400 WMT19 segments; identical words excluded).", "caption"),
        table(coll_rows, [45 * mm, 30 * mm, 45 * mm, 40 * mm]),
        p("Table 11. The measured collision rates follow the theoretical curve of eq. (10).", "caption"),
    ]

    # 6. Summary
    b_bleu = boot.loc["lsh_ebleu - bleu"]
    b_chrf = boot.loc["lsh_ebleu - chrf"]
    b_exact = boot.loc["lsh_ebleu - soft_exact"]
    wins_bleu = sum(test[(lp, "lsh_ebleu")][0] > test[(lp, "bleu")][0] for lp in PAIRS)
    story += [KeepTogether([
        p("6  Summary of results", "h1"),
        Paragraph(f"<bullet>•</bullet><b>Better than BLEU.</b> On WMT20, LSH-eBLEU reaches ρ = {f3(lsh_t[0])} "
                  f"against {f3(bleu_t[0])} for sentence BLEU (difference {b_bleu['mean']:+.3f}, 95% interval "
                  f"{b_bleu.ci_low:+.3f} to {b_bleu.ci_high:+.3f}). It is higher on {wins_bleu} of the 7 pairs.",
                  STYLES["bullet"]),
        Paragraph(f"<bullet>•</bullet><b>LSH keeps the accuracy of exact soft matching.</b> The difference is "
                  f"{b_exact['mean']:+.4f} (95% interval {b_exact.ci_low:+.4f} to {b_exact.ci_high:+.4f}) while "
                  f"computing {eff['similarity_fraction']:.1%} of the similarities. Five different hyperplane "
                  f"draws give ρ between {seeds.pearson.min():.3f} and {seeds.pearson.max():.3f}.", STYLES["bullet"]),
        Paragraph(f"<bullet>•</bullet><b>Below chrF on WMT20.</b> chrF reaches ρ = {f3(chrf_t[0])} "
                  f"(difference {b_chrf['mean']:+.3f}, 95% interval {b_chrf.ci_low:+.3f} to "
                  f"{b_chrf.ci_high:+.3f}). On WMT19 the two were level ({f3(dev[('avg', 'lsh_ebleu')][0])} vs "
                  f"{f3(dev[('avg', 'chrf')][0])}). The largest gap is en-zh, where word segmentation of Chinese "
                  "rather than soft matching accounts for most of the loss (Section 3.4).", STYLES["bullet"]),
        Paragraph(f"<bullet>•</bullet><b>Hashing pays off only for long texts.</b> At sentence length the "
                  f"k · L = {k * L} projections per n-gram outweigh the saved comparisons "
                  f"({ls['total_dot_products'] / ex['total_dot_products']:.1f}× the dot products). "
                  f"{scale_note}", STYLES["bullet"]),
        Paragraph("<bullet>•</bullet><b>The hashing behaves as the theory predicts.</b> Measured collision "
                  "rates follow eq. (10), and exact matches are never lost.", STYLES["bullet"]),
    ])]

    doc = SimpleDocTemplate(OUTPUT, pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm,
                            topMargin=16 * mm, bottomMargin=18 * mm,
                            title="LSH-eBLEU Results", author="Disha Lakhanpal, Diksha Julka")
    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    print(f"Wrote {OUTPUT}")


def build_short():
    """Two-page version: headline table, two figures, key findings."""
    params = json.load(open("results/selected_params.json"))
    test = corr_lookup(pd.read_csv("results/test_correlations.csv"))
    dev = corr_lookup(pd.read_csv("results/baseline_correlations_dev.csv"))
    boot = pd.read_csv("results/test_bootstrap.csv").set_index("comparison")
    seeds = pd.read_csv("results/test_lsh_seeds.csv")
    eff = json.load(open("results/test_efficiency.json"))
    scaling = pd.read_csv("results/scaling.csv")
    delta, k, L = params["delta"], params["k"], params["L"]
    ex, ls = eff["exact"], eff["lsh"]

    rows = [["Metric", "Pearson ρ", "95% interval", "Kendall τ", "Similarity computations"]]
    for m in METRICS:
        r = boot.loc[m]
        sims = {"soft_exact": f"{fmt_int(ex['similarity_computations'])} (100%)",
                "lsh_ebleu": f"{fmt_int(ls['similarity_computations'])} ({eff['similarity_fraction']:.1%})"}.get(m, "–")
        rows.append([LABELS[m], f3(test[("avg", m)][0]), f"{r.ci_low:.3f} – {r.ci_high:.3f}",
                     f3(test[("avg", m)][1]), sims])

    b_bleu = boot.loc["lsh_ebleu - bleu"]
    b_chrf = boot.loc["lsh_ebleu - chrf"]
    b_exact = boot.loc["lsh_ebleu - soft_exact"]
    wins_bleu = sum(test[(lp, "lsh_ebleu")][0] > test[(lp, "bleu")][0] for lp in PAIRS)
    longest = scaling.iloc[-1]

    def bullet(text):
        return Paragraph(f"<bullet>•</bullet>{text}", STYLES["bullet"])

    story = [
        p("GROUP 49 · PROJECT RESULTS · 27 NOVEMBER 2026", "eyebrow"),
        Spacer(1, 4),
        p("Locality Sensitive Hashing–eBLEU: Results", "title"),
        Spacer(1, 4),
        p("Disha Lakhanpal (1024150295) · Diksha Julka (1024150294)", "subtitle"),
        Spacer(1, 10),
        p("<b>Setup.</b> Human-scored translations from WMT (Direct Assessment), 7 language pairs, "
          "560 segments each. Settings tuned on WMT19 only "
          f"(δ = {delta}, k = {k} bits, L = {L} tables) and frozen; the WMT20 test set (3,920 segments) was "
          "scored once. Agreement with humans is the Pearson ρ and Kendall τ per language pair, averaged over "
          "the 7 pairs; intervals are 95% paired bootstrap intervals.", "body"),

        p("1  Main result on WMT20", "h1"),
        table(rows, [44 * mm, 22 * mm, 30 * mm, 22 * mm, 46 * mm], highlight_rows=[4]),
        p("Table 1. Average over the 7 language pairs of the held-out WMT20 test set.", "caption"),
        figure("plots/fig4_test_per_pair.png", 160),
        p("Figure 1. Pearson ρ with human scores for each language pair (WMT20).", "caption"),

        PageBreak(),
        p("2  Efficiency", "h1"),
        table([
            ["WMT20, 3,920 sentences", "Soft matching, no LSH", "LSH-eBLEU"],
            ["Similarity computations", fmt_int(ex["similarity_computations"]), fmt_int(ls["similarity_computations"])],
            ["Hash projections", "0", fmt_int(ls["hash_projections"])],
            ["Total dot products", fmt_int(ex["total_dot_products"]), fmt_int(ls["total_dot_products"])],
        ], [60 * mm, 45 * mm, 45 * mm], bold_first_col=True),
        p("Table 2. LSH removes most similarity computations, but at sentence length the hashing itself "
          f"(k · L = {k * L} projections per n-gram) costs more than it saves.", "caption"),
        figure("plots/fig6_scaling.png", 150),
        p("Figure 2. Work per document as consecutive WMT20 de-en segments are joined into longer texts. "
          "All-pairs matching grows with the product of the two lengths, hashing only linearly.", "caption"),

        p("3  Key findings", "h1"),
        bullet(f"<b>Better than BLEU.</b> ρ = {f3(test[('avg', 'lsh_ebleu')][0])} vs {f3(test[('avg', 'bleu')][0])} "
               f"(difference {b_bleu['mean']:+.3f}, 95% interval {b_bleu.ci_low:+.3f} to {b_bleu.ci_high:+.3f}); "
               f"higher on {wins_bleu} of the 7 pairs."),
        bullet(f"<b>LSH keeps the accuracy of exact soft matching</b> (difference {b_exact['mean']:+.4f}) with "
               f"{eff['similarity_fraction']:.1%} of the similarity computations. Five random hyperplane draws give "
               f"ρ = {seeds.pearson.min():.3f}–{seeds.pearson.max():.3f}."),
        bullet(f"<b>Below chrF on WMT20</b> ({f3(test[('avg', 'chrf')][0])}; difference {b_chrf['mean']:+.3f}, "
               f"95% interval {b_chrf.ci_low:+.3f} to {b_chrf.ci_high:+.3f}). The gap comes mostly from en-zh "
               f"(ρ = {f3(test[('en-zh', 'lsh_ebleu')][0])}), where matching segmented Chinese words works worse than "
               "chrF's character matching."),
        bullet(f"<b>Hashing pays off for long texts.</b> LSH needs fewer dot products than all-pairs matching "
               f"beyond about {fmt_int(crossover_words(scaling))} reference words, and "
               f"{longest.lsh_cost_ratio:.2f}× the work at {fmt_int(longest.reference_words)} words."),
        Spacer(1, 6),
        p("Full results (tuning, per-pair Kendall τ, seeds, verification) are in the detailed results document.",
          "caption"),
    ]

    doc = SimpleDocTemplate(SHORT_OUTPUT, pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm,
                            topMargin=16 * mm, bottomMargin=18 * mm,
                            title="LSH-eBLEU Results Summary", author="Disha Lakhanpal, Diksha Julka")
    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    print(f"Wrote {SHORT_OUTPUT}")


if __name__ == "__main__":
    build()
    build_short()
