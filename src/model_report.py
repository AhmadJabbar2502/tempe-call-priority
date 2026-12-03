"""Build a detailed PDF comparing the baseline and plain logistic regression.

Trains both on 2022-2023, scores on 2024 (2025 is not used), and writes
reports/model_report/baseline_vs_logreg.pdf plus the charts and a stats.json.

Usage: python src/model_report.py
"""

import json
import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from reportlab.lib import colors  # noqa: E402
from reportlab.lib.enums import TA_LEFT  # noqa: E402
from reportlab.lib.pagesizes import letter  # noqa: E402
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet  # noqa: E402
from reportlab.lib.units import inch  # noqa: E402
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate,  # noqa: E402
                                Spacer, Table, TableStyle)
from sklearn.exceptions import ConvergenceWarning  # noqa: E402
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix,  # noqa: E402
                             f1_score, precision_score, recall_score)

sys.path.insert(0, str(Path(__file__).parent))
from train import CLASSES, FEATURES, TARGET, build  # noqa: E402

OUT = Path("reports/model_report")
BLUE, ORANGE = "#257de0", "#f47230"          # validated 2-slot categorical pair
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
NAMES = {"baseline": "Baseline", "logreg_plain": "Logistic regression"}


# ----------------------------------------------------------------------------- stats
def per_model_stats(y, p):
    cm = confusion_matrix(y, p, labels=CLASSES)
    step = np.searchsorted(CLASSES, p) - np.searchsorted(CLASSES, y)  # + = less urgent than truth
    return {
        "accuracy": accuracy_score(y, p),
        "balanced_accuracy": balanced_accuracy_score(y, p),
        "macro_f1": f1_score(y, p, average="macro", zero_division=0),
        "wrong": int((p != y).sum()),
        "too_low": int((step > 0).sum()),
        "too_low_1step": int((step == 1).sum()),
        "too_low_2plus": int((step >= 2).sum()),
        "too_high": int((step < 0).sum()),
        "p1_missed": int(((y == 1) & (p != 1)).sum()),
        "p1_or_2_called_3plus": int(((y <= 2) & (p >= 3)).sum()),
        "cm": cm.tolist(),
        "recall": recall_score(y, p, labels=CLASSES, average=None, zero_division=0).tolist(),
        "precision": precision_score(y, p, labels=CLASSES, average=None, zero_division=0).tolist(),
        "too_low_by_true": [int(((y == c) & (step > 0)).sum()) for c in CLASSES],
        "too_high_by_true": [int(((y == c) & (step < 0)).sum()) for c in CLASSES],
    }


def compute():
    tr = pd.read_parquet("data/processed/train.parquet")
    va = pd.read_parquet("data/processed/val.parquet")
    y, yv = tr[TARGET].to_numpy(), va[TARGET].to_numpy()

    base, _, _ = build("baseline")
    base.fit(tr[FEATURES], y)
    preds = {"baseline": base.predict(va[FEATURES])}

    runs = []
    for _ in range(2):  # train twice to confirm the result is repeatable
        lr, params, _ = build("logreg_plain")
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            lr.fit(tr[FEATURES], y)
        converged = not any(issubclass(x.category, ConvergenceWarning) for x in w)
        runs.append(lr.predict(va[FEATURES]))
    preds["logreg_plain"] = runs[1]

    s = {"n_train": len(tr), "n_val": len(va),
         "val_counts": [int((yv == c).sum()) for c in CLASSES],
         "check": {"repeat_identical": bool((runs[0] == runs[1]).all()),
                   "converged": converged,
                   "iterations": int(lr.named_steps["model"].n_iter_[0]),
                   "max_iter": params["max_iter"],
                   "train_accuracy": accuracy_score(y, lr.predict(tr[FEATURES])),
                   "val_accuracy": accuracy_score(yv, preds["logreg_plain"])}}
    for name, p in preds.items():
        s[name] = per_model_stats(yv, p)

    # where the two models disagree
    v = va.assign(b=preds["baseline"], l=preds["logreg_plain"])
    fixed = v[(v.b != v.Priority) & (v.l == v.Priority)]
    broke = v[(v.b == v.Priority) & (v.l != v.Priority)]
    s["differ"] = int((v.b != v.l).sum())
    s["fixed"], s["broke"] = len(fixed), len(broke)
    s["fixed_by_true"] = {int(k): int(n) for k, n in fixed.Priority.value_counts().sort_index().items()}
    s["broke_by_true"] = {int(k): int(n) for k, n in broke.Priority.value_counts().sort_index().items()}
    ft = fixed.groupby("InitialCaseTypeTrans").size()
    bt = broke.groupby("InitialCaseTypeTrans").size()
    both = pd.DataFrame({"fixed": ft, "broke": bt}).fillna(0).astype(int)
    both["net"] = both.fixed - both.broke
    s["by_type"] = both.sort_values("fixed", ascending=False).head(8).reset_index() \
        .rename(columns={"InitialCaseTypeTrans": "type"}).to_dict("records")

    aa = v[v.InitialCaseTypeTrans == "Agency Assist Call"]
    g = aa.groupby("CallReceivedType").agg(
        calls=("Priority", "size"), true3=("Priority", lambda x: (x == 3).mean()),
        base3=("b", lambda x: (x == 3).mean()), lr3=("l", lambda x: (x == 3).mean()))
    s["agency_assist"] = g[g.calls >= 10].sort_values("calls", ascending=False).reset_index().to_dict("records")

    comp = Path("reports/model_comparison.json")
    s["all_models"] = json.loads(comp.read_text()) if comp.exists() else {}
    return s


# ----------------------------------------------------------------------------- charts
def style_axes(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9, length=0)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def grouped_bars(ax, cats, a, b, fmt, ylim=None):
    x = np.arange(len(cats))
    w = 0.38
    for off, vals, col, lab in [(-w / 2 - 0.01, a, BLUE, "Baseline"),
                                (w / 2 + 0.01, b, ORANGE, "Logistic regression")]:
        bars = ax.bar(x + off, vals, w, color=col, label=lab, edgecolor="white", linewidth=1)
        for r, v in zip(bars, vals):
            ax.text(r.get_x() + r.get_width() / 2, r.get_height(), fmt(v),
                    ha="center", va="bottom", fontsize=7.5, color=INK)
    ax.set_xticks(x, cats)
    if ylim:
        ax.set_ylim(*ylim)
    style_axes(ax)
    ax.legend(frameon=False, fontsize=9, loc="upper left", bbox_to_anchor=(0, 1.13), ncol=2,
              labelcolor=INK)


def charts(s):
    plt.rcParams["font.family"] = "DejaVu Sans"
    cats = [f"P{c}" for c in CLASSES]

    fig, ax = plt.subplots(figsize=(7.2, 3.0), dpi=200)
    grouped_bars(ax, cats, np.array(s["baseline"]["recall"]) * 100,
                 np.array(s["logreg_plain"]["recall"]) * 100, lambda v: f"{v:.0f}%", (0, 112))
    ax.set_ylabel("% of calls predicted right", color=INK2, fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "recall_by_priority.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.2, 2.8), dpi=200)
    grouped_bars(ax, cats, s["baseline"]["too_low_by_true"], s["logreg_plain"]["too_low_by_true"],
                 lambda v: f"{v:,}", (0, max(s["logreg_plain"]["too_low_by_true"]) * 1.2))
    ax.set_ylabel("calls downgraded", color=INK2, fontsize=9)
    ax.set_xlabel("true priority of the call", color=INK2, fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "downgrades_by_priority.png")
    plt.close(fig)


# ----------------------------------------------------------------------------- pdf
def pdf(s):
    st = getSampleStyleSheet()
    H1 = ParagraphStyle("H1", parent=st["Heading1"], fontSize=17, spaceAfter=6, textColor=INK)
    H2 = ParagraphStyle("H2", parent=st["Heading2"], fontSize=13, spaceBefore=12, spaceAfter=5,
                        textColor=INK)
    H3 = ParagraphStyle("H3", parent=st["Heading3"], fontSize=11, spaceBefore=8, spaceAfter=3,
                        textColor=INK)
    P = ParagraphStyle("P", parent=st["BodyText"], fontSize=9.5, leading=13.5, alignment=TA_LEFT,
                       textColor=INK, spaceAfter=5)
    SMALL = ParagraphStyle("S", parent=P, fontSize=8.5, leading=11.5, textColor=INK2)
    CELL = ParagraphStyle("C", parent=P, fontSize=8.5, leading=10.5, spaceAfter=0)
    BOX = ParagraphStyle("B", parent=P, backColor="#eef4fc", borderColor="#cfe0f6", borderWidth=0.6,
                         borderPadding=7, spaceBefore=4, spaceAfter=10)

    def tbl(rows, widths, header_rows=1, bold_cols=(), align_right_from=1, zebra=True):
        data = [[Paragraph(str(c), CELL) if isinstance(c, str) and len(c) > 28 else c for c in r]
                for r in rows]
        t = Table(data, colWidths=widths, repeatRows=header_rows)
        cmds = [
            ("FONT", (0, 0), (-1, header_rows - 1), "Helvetica-Bold", 8.5),
            ("FONT", (0, header_rows), (-1, -1), "Helvetica", 8.5),
            ("TEXTCOLOR", (0, 0), (-1, -1), colors.HexColor(INK)),
            ("LINEBELOW", (0, header_rows - 1), (-1, header_rows - 1), 0.8, colors.HexColor("#999999")),
            ("LINEBELOW", (0, -1), (-1, -1), 0.5, colors.HexColor("#cccccc")),
            ("ALIGN", (align_right_from, 0), (-1, -1), "RIGHT"),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
        ]
        if zebra:
            for i in range(header_rows, len(rows)):
                if (i - header_rows) % 2:
                    cmds.append(("BACKGROUND", (0, i), (-1, i), colors.HexColor("#f6f6f6")))
        for c in bold_cols:
            cmds.append(("FONT", (c, header_rows), (c, -1), "Helvetica-Bold", 8.5))
        t.setStyle(TableStyle(cmds))
        return t

    B, L = s["baseline"], s["logreg_plain"]
    pct = lambda v: f"{v * 100:.1f}%"  # noqa: E731
    n = lambda v: f"{v:,}"  # noqa: E731
    story = []

    # ---- title + summary
    story += [Paragraph("Baseline vs. Logistic Regression", H1),
              Paragraph("Tempe police call priority  |  trained on 2022-2023, scored on 2024 "
                        f"({n(s['n_val'])} calls)  |  2025 not used", SMALL), Spacer(1, 6)]
    story.append(Paragraph(
        f"<b>Bottom line.</b> Plain logistic regression beats the baseline on accuracy "
        f"({pct(L['accuracy'])} vs {pct(B['accuracy'])}), balanced accuracy "
        f"({L['balanced_accuracy']:.3f} vs {B['balanced_accuracy']:.3f}), total mistakes "
        f"({n(L['wrong'])} vs {n(B['wrong'])}) and missed priority-1 calls "
        f"({L['p1_missed']} vs {B['p1_missed']}). Its one weakness: it makes "
        f"{n(L['too_low'] - B['too_low'])} more dangerous downgrades ({n(L['too_low'])} vs "
        f"{n(B['too_low'])}). The gain is small and real; the call type already sets priority "
        f"for about 95% of calls.", BOX))

    story.append(Paragraph("Headline numbers (2024)", H2))
    rows = [["Measure", "Baseline", "Logistic regression", "Better"],
            ["Accuracy (% of all calls right)", pct(B["accuracy"]), pct(L["accuracy"]), "LR"],
            ["Balanced accuracy (avg of per-priority %)", f"{B['balanced_accuracy']:.3f}",
             f"{L['balanced_accuracy']:.3f}", "LR"],
            ["Macro F1", f"{B['macro_f1']:.3f}", f"{L['macro_f1']:.3f}",
             "LR" if L["macro_f1"] > B["macro_f1"] else "Baseline"],
            ["Total calls wrong", n(B["wrong"]), n(L["wrong"]), "LR"],
            ["Priority-1 calls missed", n(B["p1_missed"]), n(L["p1_missed"]), "LR"],
            ["Dangerous downgrades (too low urgency)", n(B["too_low"]), n(L["too_low"]), "Baseline"],
            ["   ...of which 1 step too low", n(B["too_low_1step"]), n(L["too_low_1step"]), ""],
            ["   ...of which 2+ steps too low", n(B["too_low_2plus"]), n(L["too_low_2plus"]), ""],
            ["Over-cautious (too high urgency)", n(B["too_high"]), n(L["too_high"]), "LR"],
            ["Priority 1-2 calls labeled 3 or lower", n(B["p1_or_2_called_3plus"]),
             n(L["p1_or_2_called_3plus"]), "Baseline"]]
    story.append(tbl(rows, [2.9 * inch, 1.05 * inch, 1.35 * inch, 0.8 * inch]))

    # ---- the two models
    story.append(Paragraph("What the two models are", H2))
    story.append(Paragraph("Baseline: a lookup table, no machine learning", H3))
    story.append(Paragraph(
        "For every call type, count which priority it was given most often in 2022-2023, and always "
        "predict that. Example: Trespassing Call was priority 2 in 76% of training calls and priority 3 "
        "in 23%, so the baseline always says 2. Time, place and how the call came in are ignored. A call "
        "type never seen in training gets priority 2, the most common overall.", P))
    story.append(Paragraph("Logistic regression (plain, unweighted)", H3))
    story.append(Paragraph(
        "A standard machine-learning classifier. It sees the call type <i>plus</i> call-type group, how "
        "the call was received, zone, beat, district, area, ZIP code, place name, weekday, part of day, "
        "hour and month. Each input value gets a learned score per priority; the scores are added up and "
        "the priority with the highest total wins. Categories are one-hot encoded (one yes/no column per "
        "value; values seen fewer than 20 times are pooled). Every training call counts equally "
        "(no class weighting). Trained on 2022-2023 only, so 2024 is a fair test.", P))

    story.append(Paragraph("Inputs (14)", H3))
    story.append(Paragraph(", ".join(FEATURES) + ". All are known when the call comes in; every "
                           "after-the-call column (final case type, units sent, case status, etc.) was removed "
                           "during cleaning.", SMALL))

    # ---- per priority
    story.append(PageBreak())
    story.append(Paragraph("Results by priority", H2))
    story.append(Paragraph(
        "<b>Recall</b> = of the calls that truly had this priority, the % the model got right. "
        "<b>Precision</b> = of the calls the model gave this priority, the % that were really it.", P))
    rows = [["True priority", "Calls", "Baseline\nwrong", "Baseline\nrecall", "Baseline\nprecision",
             "LR\nwrong", "LR\nrecall", "LR\nprecision"]]
    for i, c in enumerate(CLASSES):
        tot = s["val_counts"][i]
        bw = tot - B["cm"][i][i]
        lw = tot - L["cm"][i][i]
        rows.append([str(c), n(tot), n(bw), pct(B["recall"][i]), pct(B["precision"][i]),
                     n(lw), pct(L["recall"][i]), pct(L["precision"][i])])
    rows.append(["All", n(s["n_val"]), n(B["wrong"]), pct(B["accuracy"]), "", n(L["wrong"]),
                 pct(L["accuracy"]), ""])
    t = tbl(rows, [0.85 * inch, 0.75 * inch] + [0.8 * inch] * 6)
    t.setStyle(TableStyle([("FONT", (0, -1), (-1, -1), "Helvetica-Bold", 8.5)]))
    story.append(t)
    story.append(Spacer(1, 8))
    story.append(Paragraph("% of calls predicted right, by true priority", H3))
    story.append(Image(str(OUT / "recall_by_priority.png"), width=7.0 * inch, height=2.92 * inch))
    story.append(Paragraph(
        "Neither model gets a single priority-6 call right (the baseline never predicts 6; logistic "
        "regression predicts it 3 times, all wrong). Priority 6 is never the usual priority of any call type, "
        "and its 309 calls are spread over call types that are normally 2 or 4. That single 0% costs both models "
        "about 14 points of balanced accuracy (1 of 7 priorities). Logistic regression's main gain is on "
        f"priority 3 ({pct(B['recall'][2])} to {pct(L['recall'][2])}); its main loss is on priority 2 "
        f"({pct(B['recall'][1])} to {pct(L['recall'][1])}).", P))

    # ---- direction
    story.append(PageBreak())
    story.append(Paragraph("Direction of mistakes: what counts as a dangerous downgrade", H2))
    story.append(Paragraph(
        "Priority 1 is the most urgent and 9 the least, so a higher number means a slower response. "
        "A <b>dangerous downgrade</b> is any call predicted <b>less urgent than its true priority</b> "
        "(predicted number higher than the true number), e.g. a true priority-2 call labeled 3, or a "
        "true priority-1 call labeled 2. In real use that call would wait longer than it should. The "
        "opposite mistake, <b>over-cautious</b> (a true 3 labeled 2), sends officers faster than needed: "
        "wasteful but safe. Steps are counted along the priority list 1, 2, 3, 4, 5, 6, 9.", P))
    rows = [["True priority", "Calls", "Baseline\ndowngraded", "LR\ndowngraded",
             "Baseline\nover-cautious", "LR\nover-cautious"]]
    for i, c in enumerate(CLASSES):
        rows.append([str(c), n(s["val_counts"][i]), n(B["too_low_by_true"][i]), n(L["too_low_by_true"][i]),
                     n(B["too_high_by_true"][i]), n(L["too_high_by_true"][i])])
    rows.append(["All", n(s["n_val"]), n(B["too_low"]), n(L["too_low"]), n(B["too_high"]), n(L["too_high"])])
    t = tbl(rows, [1.0 * inch, 0.9 * inch] + [1.1 * inch] * 4)
    t.setStyle(TableStyle([("FONT", (0, -1), (-1, -1), "Helvetica-Bold", 8.5)]))
    story.append(t)
    story.append(Spacer(1, 6))
    story.append(Paragraph("Dangerous downgrades, by true priority", H3))
    story.append(Image(str(OUT / "downgrades_by_priority.png"), width=7.0 * inch, height=2.72 * inch))
    story.append(Paragraph(
        f"Logistic regression downgrades fewer priority-1 calls ({L['too_low_by_true'][0]} vs "
        f"{B['too_low_by_true'][0]}) but more priority-2 calls ({n(L['too_low_by_true'][1])} vs "
        f"{n(B['too_low_by_true'][1])}). Most downgrades are a single step "
        f"(LR {n(L['too_low_1step'])} of {n(L['too_low'])}; baseline {n(B['too_low_1step'])} of "
        f"{n(B['too_low'])}); two-step-or-more downgrades are about equal "
        f"({n(L['too_low_2plus'])} vs {n(B['too_low_2plus'])}).", P))

    # ---- confusion matrices
    story.append(PageBreak())
    story.append(Paragraph("Confusion matrices", H2))
    story.append(Paragraph(
        "Rows are the true priority, columns the predicted priority. The diagonal (bold) is correct. "
        "Cells right of the diagonal are downgrades (too low urgency); cells left of it are over-cautious.",
        P))
    for name in ["baseline", "logreg_plain"]:
        cm = s[name]["cm"]
        rows = [["true \\ predicted"] + [str(c) for c in CLASSES] + ["total"]]
        for i, c in enumerate(CLASSES):
            rows.append([str(c)] + [n(v) for v in cm[i]] + [n(sum(cm[i]))])
        t = tbl(rows, [1.05 * inch] + [0.72 * inch] * 7 + [0.8 * inch], zebra=False)
        cmds = [("FONT", (i + 1, i + 1), (i + 1, i + 1), "Helvetica-Bold", 8.5) for i in range(len(CLASSES))]
        for i in range(len(CLASSES)):
            for j in range(len(CLASSES)):
                if j > i and cm[i][j]:
                    cmds.append(("BACKGROUND", (j + 1, i + 1), (j + 1, i + 1), colors.HexColor("#fde8dc")))
                elif j == i:
                    cmds.append(("BACKGROUND", (j + 1, i + 1), (j + 1, i + 1), colors.HexColor("#e3eefb")))
        t.setStyle(TableStyle(cmds))
        story.append(KeepTogether([Paragraph(NAMES[name], H3), t, Spacer(1, 8)]))
    story.append(Paragraph("Shading: blue = correct, peach = downgrade (non-zero cells only).", SMALL))

    # ---- where they differ
    story.append(Paragraph("Where the two models disagree", H2))
    story.append(Paragraph(
        f"The models give a different answer on only {n(s['differ'])} of {n(s['n_val'])} calls "
        f"({s['differ'] / s['n_val'] * 100:.1f}%). On those, logistic regression <b>fixes</b> "
        f"{n(s['fixed'])} calls the baseline got wrong and <b>breaks</b> {n(s['broke'])} calls the "
        f"baseline got right (net {n(s['fixed'] - s['broke'])} better). Fixed by true priority: "
        + ", ".join(f"P{k}: {v}" for k, v in s["fixed_by_true"].items())
        + ". Broken by true priority: " + ", ".join(f"P{k}: {v}" for k, v in s["broke_by_true"].items())
        + ".", P))
    rows = [["Call type", "LR fixes", "LR breaks", "Net"]]
    for r in s["by_type"]:
        rows.append([r["type"], n(r["fixed"]), n(r["broke"]), f"{r['net']:+,}"])
    story.append(tbl(rows, [3.2 * inch, 0.9 * inch, 0.9 * inch, 0.8 * inch]))
    story.append(Spacer(1, 6))
    story.append(Paragraph(
        "Almost all of the difference is one call type, <b>Agency Assist</b>, which is split almost evenly "
        "between priority 2 and 3. The baseline always says 2. Logistic regression uses the other inputs "
        "to say 3 for some of them: on non-emergency-line calls it says 3 about as often as the truth, "
        "though not always on the right calls. It still misses most officer-initiated Agency Assists, "
        "which are nearly all priority 3:", P))
    rows = [["Agency Assist, by how received", "Calls", "Truly P3", "Baseline says 3", "LR says 3"]]
    for r in s["agency_assist"]:
        rows.append([r["CallReceivedType"], n(int(r["calls"])), pct(r["true3"]), pct(r["base3"]), pct(r["lr3"])])
    story.append(tbl(rows, [2.6 * inch, 0.7 * inch, 0.8 * inch, 1.1 * inch, 0.8 * inch]))

    # ---- checks
    c = s["check"]
    story.append(Paragraph("Checks on the logistic regression result", H2))
    rows = [["Check", "Result"],
            ["Trained twice from scratch: identical predictions?", "Yes" if c["repeat_identical"] else "No"],
            ["Training converged (finished optimizing)?",
             f"{'Yes' if c['converged'] else 'No'} ({c['iterations']} of max {c['max_iter']} steps)"],
            ["Accuracy on training data (2022-2023)", pct(c["train_accuracy"])],
            ["Accuracy on validation data (2024)", pct(c["val_accuracy"])],
            ["2025 data used anywhere?", "No (held back for one final check)"]]
    story.append(tbl(rows, [3.6 * inch, 2.6 * inch], align_right_from=99))
    story.append(Spacer(1, 4))
    story.append(Paragraph(
        "An earlier run stopped at its 300-step limit before fully converging; with the limit raised to "
        "1,000 it converges and the results are essentially unchanged (6,725 vs 6,729 calls wrong). "
        "Training accuracy is <i>lower</i> than validation accuracy, so the model is not overfitting "
        "(memorizing the training years). The 2022-2023 calls are apparently harder to predict than the "
        "2024 calls.",
        P))

    if s["all_models"]:
        story.append(Paragraph("All models tried (same split)", H2))
        label = {"baseline": "Baseline", "logreg_plain": "Logistic regression, plain (chosen)",
                 "logreg": "Logistic regression, full class weights", "rf": "Random forest",
                 "xgb": "XGBoost, class weights", "xgb_unweighted": "XGBoost, plain"}
        am = s["all_models"]
        order = sorted(am, key=lambda k: -am[k]["accuracy"])
        rows = [["Model", "Accuracy", "Balanced\naccuracy", "P1 recall", "P2 recall", "P3 recall", "P6 recall"]]
        for k in order:
            m = am[k]
            rows.append([label.get(k, k), pct(m["accuracy"]), f"{m['balanced_accuracy']:.3f}",
                         pct(m["recall_p1"]), pct(m["recall_p2"]), pct(m["recall_p3"]), pct(m["recall_p6"])])
        story.append(tbl(rows, [2.3 * inch] + [0.78 * inch] * 6))
        story.append(Paragraph(
            "Weighted models score higher on balanced accuracy by predicting rare priorities more often, "
            "but they do it by downgrading many priority-2 calls (full-weight logistic regression labeled "
            "about 8,300 true priority-2 calls as priority 6). Balanced accuracy ignores the direction of a "
            "mistake, so it is a misleading way to choose a model here.", P))

    story.append(Paragraph("Limitations", H2))
    for b in [
        "Call type explains almost all of the priority. The extra inputs help mainly for Agency Assist calls.",
        "Priority 2 vs 3 within the same call type (Trespassing, Agency Assist, Unwanted Guest) depends on "
        "details like 'is it happening now?' that are not in the public data.",
        "Priority 6 (0.2% of calls) is never predicted correctly by either model.",
        "We assume InitialCaseType is recorded at intake and not edited later; the data has no edit history.",
        "Scores are on 2024. The final model should be retrained on 2022-2024 and scored once on 2025.",
    ]:
        story.append(Paragraph("- " + b, P))

    def footer(canvas, doc):
        canvas.saveState()
        canvas.setFont("Helvetica", 7.5)
        canvas.setFillColor(colors.HexColor(INK2))
        canvas.drawString(0.7 * inch, 0.45 * inch, "Tempe call priority  |  baseline vs logistic regression")
        canvas.drawRightString(7.8 * inch, 0.45 * inch, f"Page {doc.page}")
        canvas.restoreState()

    doc = SimpleDocTemplate(str(OUT / "baseline_vs_logreg.pdf"), pagesize=letter,
                            leftMargin=0.7 * inch, rightMargin=0.7 * inch,
                            topMargin=0.65 * inch, bottomMargin=0.7 * inch,
                            title="Baseline vs Logistic Regression", author="")
    doc.build(story, onFirstPage=footer, onLaterPages=footer)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    s = compute()
    (OUT / "stats.json").write_text(json.dumps(s, indent=1, default=float))
    charts(s)
    pdf(s)
    print(f"Wrote {OUT / 'baseline_vs_logreg.pdf'}")


if __name__ == "__main__":
    main()
