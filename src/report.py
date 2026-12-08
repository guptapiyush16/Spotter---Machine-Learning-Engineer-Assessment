"""Build the submission PDF report.

Usage: python src/report.py
Output: reports/Freight_Rate_Report.pdf
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (
    Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle,
)

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "reports/figures"
TEAL = colors.HexColor("#064A56")
ACCENT = colors.HexColor("#D9822B")
LIGHT = colors.HexColor("#EEF4F5")

styles = getSampleStyleSheet()
H1 = ParagraphStyle("H1", parent=styles["Heading1"], fontName="Helvetica-Bold", fontSize=17,
                    textColor=TEAL, spaceBefore=10, spaceAfter=8, leading=21)
H2 = ParagraphStyle("H2", parent=styles["Heading2"], fontName="Helvetica-Bold", fontSize=11.5,
                    textColor=TEAL, spaceBefore=10, spaceAfter=4, leading=15)
BODY = ParagraphStyle("BODY", parent=styles["BodyText"], fontName="Helvetica", fontSize=9.4,
                      leading=14, alignment=TA_LEFT, spaceAfter=5)
SMALL = ParagraphStyle("SMALL", parent=BODY, fontSize=8.2, leading=11, textColor=colors.HexColor("#455A60"))
TITLE = ParagraphStyle("TITLE", parent=styles["Title"], fontName="Helvetica-Bold", fontSize=25,
                       textColor=TEAL, leading=29, spaceAfter=6)
SUB = ParagraphStyle("SUB", parent=BODY, fontSize=11, textColor=colors.HexColor("#455A60"), spaceAfter=2)
NAME = ParagraphStyle("NAME", parent=BODY, fontName="Helvetica-Bold", fontSize=15,
                      textColor=colors.HexColor("#1F3A40"), spaceBefore=6, spaceAfter=2, leading=19)
CONTACT = ParagraphStyle("CONTACT", parent=BODY, fontSize=9, leading=12.5,
                         textColor=colors.HexColor("#455A60"), spaceAfter=0)


def P(text, style=BODY):
    return Paragraph(text, style)


def table(data, widths=None, header=True, font=8.3):
    head_style = ParagraphStyle("headcell", parent=BODY, fontSize=font, leading=font + 3,
                                textColor=colors.white, fontName="Helvetica-Bold")
    body_style = ParagraphStyle("cell", parent=BODY, fontSize=font, leading=font + 3)
    rows = []
    for r_i, row in enumerate(data):
        cell_style = head_style if (header and r_i == 0) else body_style
        rows.append([P(str(c), cell_style) for c in row])
    t = Table(rows, colWidths=widths, hAlign="LEFT")
    style = [
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD8DA")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 3.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
    ]
    if header:
        style += [("BACKGROUND", (0, 0), (-1, 0), TEAL), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white)]
    else:
        style += [("ROWBACKGROUNDS", (0, 0), (-1, -1), [colors.white, LIGHT])]
    t.setStyle(TableStyle(style))
    return t


def fig(name, width=16.5 * cm, caption=None):
    path = FIG / name
    img = Image(str(path))
    ratio = img.imageHeight / img.imageWidth
    img.drawWidth = width
    img.drawHeight = width * ratio
    items = [img]
    if caption:
        items += [Spacer(1, 2), P(caption, SMALL)]
    return KeepTogether(items)


def main():
    eda = json.loads((ROOT / "reports/eda_summary.json").read_text())
    summary = json.loads((ROOT / "reports/train_summary.json").read_text())
    backtest = pd.read_csv(ROOT / "reports/backtest.csv")
    comparison = pd.read_csv(ROOT / "reports/model_comparison.csv")

    doc = SimpleDocTemplate(
        str(ROOT / "reports/Freight_Rate_Report.pdf"), pagesize=A4,
        leftMargin=2.0 * cm, rightMargin=2.0 * cm, topMargin=1.7 * cm, bottomMargin=1.7 * cm,
        title="Freight Rate Prediction - Assessment Report", author="Piyush Gupta",
    )
    story = []

    # ---------------- cover ----------------
    story += [
        Spacer(1, 3.2 * cm),
        P("Freight Rate Prediction", TITLE),
        P("Machine Learning Engineer Assessment", SUB),
        P("Piyush Gupta", NAME),
        P('Email: <link href="mailto:piyushji16@gmail.com" color="#064A56">piyushji16@gmail.com</link>'
          '&nbsp;&nbsp;|&nbsp;&nbsp;Phone: <link href="tel:+916207931550" color="#064A56">6207931550</link>', CONTACT),
        P('LinkedIn: <link href="https://www.linkedin.com/in/guptapiyush16/" color="#064A56">'
          'linkedin.com/in/guptapiyush16</link>&nbsp;&nbsp;|&nbsp;&nbsp;GitHub: '
          '<link href="https://github.com/guptapiyush16/Spotter---Machine-Learning-Engineer-Assessment/tree/main" '
          'color="#064A56">Spotter ML Engineer Assessment</link>', CONTACT),
        Spacer(1, 0.5 * cm),
        Table([[""]], colWidths=[4.5 * cm], rowHeights=[0.14 * cm],
              style=[("BACKGROUND", (0, 0), (-1, -1), ACCENT)]),
        Spacer(1, 0.9 * cm),
        P("<b>Deliverables covered by this report</b>", H2),
        P("1. Validation / train-test split approach and model rationale.<br/>"
          "2. Results on a strict time-based backtest.<br/>"
          "3. The fixed December 2025 prediction chart produced by <font face='Courier'>score.py</font>.", BODY),
        Spacer(1, 0.6 * cm),
        P(f"Development data: {eda['train_rows']:,} loads ({eda['train_date_range'][0]} to "
          f"{eda['train_date_range'][1]})<br/>"
          f"Validation set: {eda['validation_rows']:,} loads ({eda['validation_date_range'][0]} to "
          f"{eda['validation_date_range'][1]}), no labels", SMALL),
        PageBreak(),
    ]

    # ---------------- executive summary ----------------
    story += [P("1. Executive summary", H1)]
    story += [
        P(
            "The target is the posted linehaul rate for a load. The development data covers January to "
            "October 2025 while the 12,000 loads to predict are dated November and December 2025. "
            "I therefore treated this as a <b>forward-in-time regression</b> problem and validated only on "
            "future months, never with a random split.", BODY),
        P(
            f"The final model is a LightGBM gradient-boosted tree regressor trained with an "
            f"<b>L1 (median) objective</b> on distance, weight, equipment, pickup/delivery city and "
            f"weekday. On a rolling-origin backtest over August, September and October it achieves "
            f"<b>MAE ${summary['backtest_mean']['MAE']:.2f}</b>, <b>WAPE "
            f"{summary['backtest_mean']['WAPE']:.2f}%</b>, <b>MAPE "
            f"{summary['backtest_mean']['MAPE']:.2f}%</b> and <b>R&sup2; "
            f"{summary['backtest_mean']['R2']:.3f}</b>. A median $/mile baseline has a WAPE of about "
            f"10.7%, so the model removes roughly 60% of the baseline error.", BODY),
        P(
            "Key conclusions from the analysis: distance explains almost all of the rate level; rate per "
            "mile falls sharply for short hauls; equipment adds a clear premium (Reefer &gt; Flatbed &gt; "
            "Dry Van); a small weekday effect is real and repeatable; and the apparent monthly trend is "
            "not stable enough to extrapolate. Data quality fixes were required for negative weights, "
            "missing values and eight cities that only appear in the validation file.", BODY),
        table([
            ["Metric", "Rolling-origin mean (Aug / Sep / Oct 2025)"],
            ["MAE", f"${summary['backtest_mean']['MAE']:.2f}"],
            ["RMSE", f"${summary['backtest_mean']['RMSE']:.2f}"],
            ["MAPE", f"{summary['backtest_mean']['MAPE']:.2f}%"],
            ["WAPE", f"{summary['backtest_mean']['WAPE']:.2f}%"],
            ["R\u00b2", f"{summary['backtest_mean']['R2']:.3f}"],
            ["Rows used for the final fit", f"{summary['train_rows']:,}"],
        ], widths=[9 * cm, 7.5 * cm], font=9),
    ]

    # ---------------- data exploration ----------------
    story += [P("2. What the data shows", H1)]
    story += [
        P(
            f"The development file has {eda['train_rows']:,} labelled loads, {eda['cities_train']} pickup "
            f"cities, 3 equipment types and daily coverage. The validation file has "
            f"{eda['validation_rows']:,} loads over two future months. Rate is heavy-tailed "
            f"(mean ${eda['target']['mean']:,.0f}, median ${eda['target']['50%']:,.0f}, max "
            f"${eda['target']['max']:,.0f}), so the model is fit on a robust objective and evaluated with "
            f"MAE/MAPE as well as RMSE.", BODY),
        P("2.1 Distance is the dominant driver", H2),
        fig("rate_vs_distance.png",
            caption="Left: rate against distance for a 6,000-load sample. Right: median rate per mile by "
                    "distance bucket. The short-haul premium is large and monotonic."),
        P(
            "Correlation between distance and rate is 0.91. Median rate per mile is about $2.82 below 250 "
            "miles and $1.90 above 3,000 miles. Any model that ignores the non-linear rate-per-mile "
            "curve leaves money on the table, which is why the model sees both raw and log distance.", BODY),
        P("2.2 Equipment and time effects", H2),
    ]
    story += [fig("equipment_rpm.png", width=9.5 * cm,
                  caption="Equipment premium measured as median $/mile.")]
    story += [fig("monthly_rpm.png", width=13.5 * cm,
                  caption="Median rate per mile by month. There is a mild seasonal hump but month-to-month "
                          "movement is small and direction changes, so a time-trend extrapolation is not "
                          "justified.")]
    story += [
        P(
            "Equipment medians are $2.05/mile (Dry Van), $2.22/mile (Flatbed) and $2.31/mile (Reefer). "
            "Tuesdays and Wednesdays price about 1-2% above weekends, a stable pattern across all "
            "backtest folds. <font face='Courier'>market_index</font> and "
            "<font face='Courier'>quote_signal</font> were examined but excluded: the first is unavailable "
            "for the December chart inputs, and neither improved holdout accuracy (Section 6).", BODY),
        fig("rate_distribution.png", width=10.5 * cm,
            caption="Log rate distribution. The long right tail is genuine premium pricing, not a "
                    "placeholder value."),
    ]

    # ---------------- data quality ----------------
    story += [P("3. Data-quality issues and treatment", H1)]
    story += [table([
        ["Issue", "Where", "Size", "Treatment"],
        ["Missing weight", "train / validation", f"{eda['train_missing'].get('weight', 0)} / "
         f"{eda['validation_missing'].get('weight', 0)}", "Left NaN; LightGBM routes missing values natively."],
        ["Negative weight (sign-flipped entry error)", "train / validation",
         f"{eda['negative_weight_train']} / {eda['negative_weight_validation']}", "Absolute value, e.g. -36,485 lb becomes 36,485 lb."],
        ["Missing market_index", "train / validation",
         f"{eda['train_missing'].get('market_index', 0)} / {eda['validation_missing'].get('market_index', 0)}",
         "Feature excluded; not needed and absent from December inputs."],
        ["Cities only seen in validation", "validation", f"{len(eda['unseen_validation_cities'])} "
         f"({', '.join(eda['unseen_validation_cities'][:5])}, ...)",
         "Unseen categories become missing; model falls back to global effects learned from distance, "
         "equipment and weight."],
        ["Lanes not present in development data", "validation", "17.5% of loads",
         "Same fallback as above; lane is not used as a hard key."],
        ["Premium / extreme rates", "train", f"{eda['rpm_p999']:.1f} $/mi at the 99.9th percentile",
         "Kept as real labels; L1 objective prevents them from pulling the fit."],
        ["Duplicate load IDs / rows", "both", "none", "No action required."],
    ], widths=[4.3 * cm, 2.3 * cm, 3.6 * cm, 6.3 * cm], font=7.8)]
    story += [Spacer(1, 4), P(
        "Coordinate columns are not used as features. The supplied latitude/longitude values are "
        "synthetic (e.g. Baltimore is offset from its real position) but internally consistent with the "
        "given distance, and December inputs carry no coordinates, so distance is the single reliable "
        "spatial signal.", SMALL)]

    # ---------------- feature engineering ----------------
    story += [P("4. Feature engineering", H1)]
    story += [table([
        ["Feature", "Reason"],
        ["distance, log(distance)", "Primary driver, including the short-haul rate-per-mile premium."],
        ["equipment (categorical)", "Reefer / Flatbed / Dry Van pricing differences."],
        ["pickup, delivery (categorical)", "Lane-level supply and demand effects."],
        ["weight (abs, NaN kept)", "Heavier loads price differently; negative values repaired."],
        ["dow, is_weekend", "Repeatable weekday pricing pattern (also gives the December curve its shape)."],
    ], widths=[5.5 * cm, 11 * cm], font=8.6)]

    # ---------------- validation ----------------
    story += [P("5. Validation strategy", H1)]
    story += [
        P(
            "A random train/test split would leak the future into the past: the same lane, week and "
            "market conditions would appear on both sides. The test period is strictly later than the "
            "development period, so I used an <b>expanding-window rolling-origin backtest</b>:", BODY),
        P("&bull; Fit on all data before 1 Aug 2025, predict August.<br/>"
          "&bull; Fit on all data before 1 Sep 2025, predict September.<br/>"
          "&bull; Fit on all data before 1 Oct 2025, predict October.<br/>"
          "&bull; Final model: fit on all 48,000 development rows, predict November-December.", BODY),
        P(
            "Each fold trains only on the past and scores the immediately following month, which is the "
            "closest available proxy for the real forecast horizon. Features are deterministic and target "
            "encoding is not used, so there is no information flow from validation to training. "
            "Hyperparameters were selected on the same three folds; the final numbers below are therefore "
            "slightly optimistic but consistent across folds.", BODY),
        table([["Fold", "MAE", "RMSE", "MAPE", "WAPE", "R\u00b2"]] + [
            [r.fold, f"${r.MAE:.2f}", f"${r.RMSE:.2f}", f"{r.MAPE:.2f}%", f"{r.WAPE:.2f}%", f"{r.R2:.3f}"]
            for r in backtest.itertuples()
        ], widths=[6.2 * cm, 2.2 * cm, 2.2 * cm, 2.2 * cm, 2.2 * cm, 1.7 * cm], font=8.4),
    ]

    # ---------------- model selection ----------------
    story += [P("6. Model choice and ablation", H1)]
    story += [
        P(
            "I compared naive rules and gradient-boosted trees. The final model is LightGBM with an "
            "<b>L1 objective on the raw rate</b>. Two decisions matter most:", BODY),
        P(
            "<b>L1 instead of L2.</b> The label distribution contains genuine premium loads up to about "
            "14 $/mile. Under squared error the model chases those points and holdout MAE rose from about "
            "$105 to $135 in the same experiment; L1 predicts the conditional median and is far more stable.",
            BODY),
        P(
            "<b>No market_index / quote_signal.</b> Neither is present in the December chart inputs, and "
            "adding them made the October holdout worse (table below). One feature set is used for both "
            "output files, which avoids training-serving skew.", BODY),
    ]
    story += [table([["Model", "MAE", "RMSE", "MAPE", "WAPE"]] + [
        [r.model, f"${r.MAE:.2f}", f"${r.RMSE:.2f}", f"{r.MAPE:.2f}%", f"{r.WAPE:.2f}%"]
        for r in comparison.itertuples()
    ], widths=[7.6 * cm, 2.2 * cm, 2.2 * cm, 2.0 * cm, 2.0 * cm], font=8.2)]
    story += [
        Spacer(1, 4),
        P("Holdout = October 2025. Rows A-D use the same hyperparameters.", SMALL),
        Spacer(1, 4),
        P("Final hyperparameters: 1,150 trees, learning rate 0.02, 23 leaves, min child 32, "
          "row/column subsampling 0.9/0.8, L2 5.0, L1 0.5. Training takes a few seconds on a laptop CPU.",
          BODY),
    ]

    # ---------------- results ----------------
    story += [P("7. Final model diagnostics", H1)]
    story += [
        fig("holdout_predicted_vs_actual.png", width=11 * cm,
            caption="October 2025 holdout. Predictions track the 45-degree line; the few misses are the "
                    "unpredictable premium loads."),
        fig("residual_hist.png", width=13 * cm,
            caption="Relative error centred on zero. Median absolute error is about 1.6% and 90% of loads "
                    "are within roughly 3.8% on the October holdout."),
        fig("feature_importance.png", width=13 * cm,
            caption="Gain-based importance: distance dominates, then equipment, cities and weight."),
    ]

    # ---------------- december ----------------
    story += [PageBreak(), P("8. December 2025 prediction chart", H1)]
    story += [
        P(
            "The chart below is the output of the supplied <font face='Courier'>score.py</font>. All inputs "
            "except the date are fixed (Lexington to Fort Wayne, 360 miles, Dry Van, 32,000 lb). The model "
            "produces a small within-week pattern from the weekday feature; the level stays essentially "
            "flat because the data does not support extrapolating the 2025 monthly wiggle into December. "
            "That is an intentional, evidence-based choice rather than a missing time model: adding month, "
            "day-of-year or a linear trend lowered holdout accuracy and a fitted annual cycle "
            "overcorrected September-October.", BODY),
        Spacer(1, 3),
        Image(str(ROOT / "scorer_results/candidate_december.png"), width=16.5 * cm,
              height=16.5 * cm * (4.8 / 10.8)),
        Spacer(1, 2),
        P("Fixed-lane December predictions range from about $812 to $829 per load; weekday peaks fall on "
          "Tuesday-Thursday.", SMALL),
    ]

    # ---------------- reproducibility ----------------
    story += [P("9. Reproducibility", H1)]
    story += [
        P("Repository layout", H2),
        table([
            ["Path", "Purpose"],
            ["data/", "Provided inputs: train-test.csv, validation.csv, template, December inputs."],
            ["src/features.py", "Cleaning and feature construction shared by all steps."],
            ["src/train.py", "Rolling-origin backtest and final model fit (models/model.pkl)."],
            ["src/predict.py", "Writes validation_predictions.csv and december_predictions.csv."],
            ["src/evaluate.py", "Ablation table and holdout diagnostics."],
            ["src/eda.py", "Exploration statistics and report figures."],
            ["src/report.py", "Builds this PDF."],
            ["score.py", "Provided scorer; validates both files and draws the chart."],
        ], widths=[6.2 * cm, 10.3 * cm], font=8.4),
        Spacer(1, 6),
        P("Run instructions", H2),
        P("<font face='Courier' size='8'>python -m venv .venv &amp;&amp; source .venv/bin/activate<br/>"
          "pip install -r requirements.txt<br/>"
          "python src/train.py<br/>"
          "python src/predict.py<br/>"
          "python score.py --predictions validation_predictions.csv "
          "--december-predictions december_predictions.csv</font>", BODY),
        P("Environment: Python 3.12, LightGBM 4.7, pandas 3.1, scikit-learn 1.9, matplotlib. "
          "End-to-end runtime is under a minute on a laptop CPU.", SMALL),
    ]

    # ---------------- decision log ----------------
    story += [PageBreak(), P("10. Decision log", H1)]
    story += [table([
        ["Decision", "Alternative considered", "Why"],
        ["Expanding-window time validation", "Random K-fold",
         "Random splits leak future prices and lanes into training."],
        ["LightGBM, L1 objective", "L2 / squared error",
         "Squared error is dominated by genuine premium-rate loads; L1 cut holdout MAE by about 20%."],
        ["Exclude market_index, quote_signal", "Include all columns",
         "Absent from December inputs and slightly worse on the October holdout."],
        ["Abs() on weight", "Drop negative rows / impute",
         "Keeps ~0.6% of rows and recovers a plausible value; sign is clearly a typo."],
        ["No trend or annual-seasonality extrapolation", "Fit a time trend / Fourier term",
         "Rolling-origin tests and a fitted annual cycle both worsened future-month error."],
        ["One feature set for validation and December", "Two specialised models",
         "Guarantees the December chart is produced by the same logic as the submission."],
    ], widths=[4.4 * cm, 4.0 * cm, 8.1 * cm], font=8.0)]

    # ---------------- limitations ----------------
    story += [Spacer(1, 8), P("11. Limitations and next steps", H1)]
    story += [
        P(
            "&bull; The evaluation window is only three months; a longer history would make trend and "
            "seasonality estimation safer.<br/>"
            "&bull; Premium-rate loads are structurally unpredictable from these features and dominate "
            "RMSE. A separate classifier for premium loads, or a quantile forecast, would express that "
            "uncertainty honestly.<br/>"
            "&bull; Eight validation cities and 17.5% of validation lanes never appear in development "
            "data. A real deployment would enrich city metadata (state, region, market) to generalise "
            "better.<br/>"
            "&bull; If market_index and quote_signal were guaranteed available at inference, they could "
            "be revisited once their meaning and lag are documented.", BODY),
    ]

    doc.build(story)
    print("wrote reports/Freight_Rate_Report.pdf")


if __name__ == "__main__":
    main()
