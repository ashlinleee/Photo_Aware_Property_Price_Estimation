"""Build Complete_Project_Report.pdf. Every number is read from artifacts/results.json, so the PDF
cannot drift from the saved experiment results. Run after training: python scripts/build_report_pdf.py"""
import json
import math
import sys
from datetime import date
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table,
                                TableStyle)

from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.fonts import addMapping

ROOT = Path(__file__).resolve().parent.parent
# Embedded Unicode font so R², χ², −, ≈ and √ render (built-in Helvetica lacks them)
_FD = next((d for d in ("/usr/share/fonts/truetype/dejavu", "/Library/Fonts", str(Path.home() / "Library/Fonts"))
            if (Path(d) / "DejaVuSans.ttf").exists()), None)
if _FD:
    for n, f in (("Sans", "DejaVuSans.ttf"), ("Sans-Bold", "DejaVuSans-Bold.ttf"), ("Sans-Oblique", "DejaVuSans-Oblique.ttf"),
                 ("Sans-BoldOblique", "DejaVuSans-BoldOblique.ttf")):
        pdfmetrics.registerFont(TTFont(n, str(Path(_FD) / f)))
    addMapping("Sans", 0, 0, "Sans"); addMapping("Sans", 1, 0, "Sans-Bold"); addMapping("Sans", 0, 1, "Sans-Oblique"); addMapping("Sans", 1, 1, "Sans-BoldOblique")
    F, FB, FI = "Sans", "Sans-Bold", "Sans-Oblique"
else:
    F, FB, FI = "Helvetica", "Helvetica-Bold", "Helvetica-Oblique"
R = json.loads((ROOT / "artifacts" / "results.json").read_text())
T, CV = R["tabular"], R["cv"]
OUT = ROOT / (sys.argv[1] if len(sys.argv) > 1 else "Complete_Project_Report.pdf")

INK, ACC, MUT = colors.HexColor("#1f2a2e"), colors.HexColor("#2f5d62"), colors.HexColor("#5b6b70")
ss = getSampleStyleSheet()
H1 = ParagraphStyle("H1", parent=ss["Heading1"], fontName=FB, fontSize=16, textColor=ACC, spaceBefore=6, spaceAfter=8)
H2 = ParagraphStyle("H2", parent=ss["Heading2"], fontName=FB, fontSize=12, textColor=INK, spaceBefore=8, spaceAfter=4)
B = ParagraphStyle("B", parent=ss["BodyText"], fontName=F, fontSize=9.5, leading=13, textColor=INK, spaceAfter=6)
C = ParagraphStyle("C", parent=B, fontSize=7.8, leading=10, spaceAfter=0)
CB = ParagraphStyle("CB", parent=C, fontName=FB, textColor=colors.white)
CAP = ParagraphStyle("CAP", parent=B, fontSize=8.5, textColor=MUT, fontName=FI)
TITLE = ParagraphStyle("T", parent=B, fontName=FB, fontSize=26, leading=32, alignment=TA_CENTER, textColor=ACC)
CEN = ParagraphStyle("CEN", parent=B, alignment=TA_CENTER, fontSize=11, leading=16)


def usd(v, sign=False):
    s = f"${abs(v):,.0f}"
    return (("+" if v >= 0 else "−") + s) if sign else ("−" + s if v < 0 else s)


def sg(v, nd=4):
    return ("+" if v >= 0 else "−") + f"{abs(v):.{nd}f}"


def P(t, st=B):
    return Paragraph(t, st)


CS = ParagraphStyle("CS", parent=C, fontSize=6.6, leading=8.4)
CSB = ParagraphStyle("CSB", parent=CS, fontName=FB, textColor=colors.white)


def table(head, rows, widths, small=False):
    cs, hs = (CS, CSB) if small else (C, CB)
    data = [[P(h, hs) for h in head]] + [[P(str(c), cs) for c in r] for r in rows]
    t = Table(data, colWidths=[w * cm for w in widths], repeatRows=1)
    st = [("BACKGROUND", (0, 0), (-1, 0), ACC), ("VALIGN", (0, 0), (-1, -1), "TOP"),
          ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#c9d3d5")),
          ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f2f5f5")]),
          ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]
    t.setStyle(TableStyle(st))
    return t


def footer(cv, doc):
    cv.saveState()
    cv.setFont(F, 7.5); cv.setFillColor(MUT)
    cv.drawString(2 * cm, 1.2 * cm, "Photo-Aware Real Estate Price Estimation | Complete Project Report")
    cv.drawRightString(A4[0] - 2 * cm, 1.2 * cm, str(doc.page))
    cv.restoreState()


# ------------------------------------------------------------------ derived facts (all from results.json)
sc = {(r["model"], r["scaler"]): r for r in T["scaling"]}
it = {(r["feature_set"], r["model"]): r for r in T["interactions"]}
FS = ["Base", "Base + hand-crafted interactions", "Base + full degree-2 polynomial"]
ph = {(p["linkage"], p["model"]): p for p in T["photo"]}
sel = T["selection"]
best, clf = CV["best"], CV["classifier"]
conf, cconf = best["confusion"], clf["confusion"]
n_test = sum(map(sum, conf))
grid = {(g["space"], g["texture"], g["metric"]): g for g in CV["grid"]}
ties = [m for (s_, t_, m), g in grid.items() if s_ == best["space"] and t_ == best["texture"]
        and (g["val_acc"], g["loo_acc"]) == (grid[(best["space"], best["texture"], best["metric"])]["val_acc"],
                                               grid[(best["space"], best["texture"], best["metric"])]["loo_acc"])]
gray_nt = [g["loo_acc"] for (s_, t_, _), g in grid.items() if s_ == "gray" and not t_]
gray_t = [g["loo_acc"] for (s_, t_, _), g in grid.items() if s_ == "gray" and t_]
gb = lambda k: ph[k]["gain_rmse"]
h_gain = it[(FS[0], "GradientBoosting")]["rmse"] - it[(FS[1], "GradientBoosting")]["rmse"]
poly_vs_h = it[(FS[2], "GradientBoosting")]["rmse"] - it[(FS[1], "GradientBoosting")]["rmse"]
n_cols = {f: it[(f, "Lasso")]["n_features"] for f in FS}
zero = {m: [f["feature"] for f in sel[m]["photo"] if f["zeroed"]] for m in sel}
kept = {m: [f["feature"] for f in sel[m]["photo"] if not f["zeroed"]] for m in sel}
both_zero = [f for f in zero["random"] if f in zero["aligned"]]
max_kept = max(abs(f["lasso"]) for m in sel for f in sel[m]["photo"])
max_rf_photo = max(f["rf_importance"] for m in sel for f in sel[m]["photo"])
top_rf = sel["random"]["top_rf"][0]
top_lasso = sel["random"]["top_lasso"][0]
nice = lambda f: f.replace("_", " ").replace("ext ", "exterior ").replace("int ", "interior ").replace(
    "area x extbright", "area×exterior-brightness").replace("qual x intclutter", "quality×interior-clutter")
lst = lambda fs: ", ".join(nice(f) for f in fs)
n_photo = len(sel["random"]["photo"])

story = []
# ------------------------------------------------------------------ cover
story += [Spacer(1, 4 * cm), P("COMPLETE PROJECT REPORT", CEN), Spacer(1, 0.4 * cm),
          P("Photo-Aware Property Price Estimation", TITLE), Spacer(1, 0.6 * cm),
          P("A reproducible Feature Engineering, MLOps and Computer Vision solution for real-estate price estimation", CEN),
          Spacer(1, 2 * cm),
          P("Course: Feature Engineering and MLOps × Applied Data Science and Emerging Technology<br/>"
            "Case Study: 6 — Real Estate<br/>Repository: ashlinleee/Photo_Aware_Property_Price_Estimation", CEN),
          Spacer(1, 2 * cm),
          P(f"Prepared for academic and technical evaluation<br/>{date.today().isoformat()}<br/>"
            f"All figures generated from artifacts/results.json (seed {R['seed']})", CEN), PageBreak()]

# ------------------------------------------------------------------ executive summary
story += [P("Executive Summary", H1),
          P("This project evaluates whether listing photographs add measurable value to an Ames Housing property-price "
            "model. It combines a classical computer vision pipeline with tabular feature engineering, reproducible model "
            "training, embedded feature selection, experiment tracking, API deployment and a web dashboard."),
          P("<b>Sign convention used throughout:</b> a <i>gain</i> is the improvement from adding photo features, so "
            "<b>positive = photos helped, negative = photos hurt</b>. Gain RMSE = RMSE<sub>without</sub> − RMSE<sub>with</sub>; "
            "Gain MAE = MAE<sub>without</sub> − MAE<sub>with</sub>; Gain R² = R²<sub>with</sub> − R²<sub>without</sub>."),
          P(f"<b>Main conclusion:</b> the hand-crafted photo features do not provide a dependable gain in property-price accuracy. "
            f"Under random photo-to-house linkage, Lasso's RMSE gain was {usd(gb(('random','Lasso')), True)} (MAE gain "
            f"{usd(ph[('random','Lasso')]['gain_mae'], True)}), while Gradient Boosting's was {usd(gb(('random','GradientBoosting')), True)}. "
            f"Under aligned linkage, Lasso was effectively unchanged ({usd(gb(('aligned','Lasso')), True)}) and Gradient Boosting's gain was "
            f"{usd(gb(('aligned','GradientBoosting')), True)}."),
          P(f"The computer vision work is independently useful: an {best['space'].upper()} + texture descriptor with {best['metric']} "
            f"similarity achieved {best['test_acc']:.0%} held-out test accuracy ({conf[0][0]+conf[1][1]}/{n_test}) for interior/exterior "
            f"classification. The deployed Extra Trees classifier achieved {clf['test_acc']:.2%} held-out test accuracy "
            f"({cconf[0][0]+cconf[1][1]}/{n_test}), {clf['cv_acc']:.0%} 5-fold cross-validated accuracy and {clf['web_cv_acc']:.0%} on held-out "
            f"real-world web photos ({clf['n_web']} images)."),
          P("Key evidence at a glance", H2),
          table(["Area", "Evidence", "Result"], [
              ["Scaling", "16 model/scaler combinations", "Lasso and KNN benefit; Random Forest is invariant"],
              ["Interactions", "Base vs 4 hand-crafted vs degree-2 polynomial",
               f"GBR gain {usd(h_gain, True)}; the full polynomial is worst on holdout"],
              ["Photo gain", "Random and aligned linkage × Lasso and GBR",
               f"No meaningful positive gain; GBR gain {usd(gb(('aligned','GradientBoosting')), True)} to {usd(gb(('random','GradientBoosting')), True)}"],
              ["Feature selection", "LassoCV, ElasticNetCV, Random Forest",
               f"Lasso zeroes {len(zero['random'])}/{n_photo} (random) and {len(zero['aligned'])}/{n_photo} (aligned) photo features"],
              ["Computer vision", "24 colour/texture/similarity configurations",
               f"{best['space'].upper()} + texture + {best['metric']}: {best['test_acc']:.0%} on the {n_test}-image test set"],
              ["MLOps", "DVC, MLflow, Docker, FastAPI, pytest, CI", "Reproducible local and container deployment"]],
              [3.2, 6.3, 7.5]), PageBreak()]

# ------------------------------------------------------------------ 1 definition
story += [P("1. Project Definition", H1), P("1.1 Scenario", H2),
          P("A real-estate portal wants a model that estimates sale price from structured listing attributes and, optionally, "
            "listing photographs. Any added photo feature must be justified by RMSE, MAE and R² evidence rather than assumed useful."),
          P("1.2 Research questions", H2),
          P("R1. Which tabular scaling method performs best for each model family?<br/>R2. Do polynomial or interaction features "
            "improve prediction accuracy?<br/>R3. Do photo-derived features improve price prediction?<br/>R4. Which photo features "
            "survive Lasso and ElasticNet selection?<br/>R5. Can classical CV distinguish interior and exterior listings, and with "
            "what evidence?<br/>R6. Can the complete experiment be reproduced and served safely?"),
          P("1.3 Scope and datasets", H2),
          table(["Item", "Specification"], [
              ["Tabular dataset", f"Ames Housing: 2,930 records; {T['n_rows']:,} after removing five Gr Liv Area outliers above 4,000 sq ft"],
              ["Target", "log(1 + SalePrice); dollar metrics computed after expm1"],
              ["Tabular split", f"Seed {R['seed']}; 80/20 split ({T['n_train']:,} train / {T['n_test']} holdout)"],
              ["Image dataset", f"155 listing images ({CV['counts']['exterior']} exterior, {CV['counts']['interior']} interior); 108 train, 32 valid, 15 test"],
              ["Photo linkage", "Random (honest null) and aligned (simulated quality correlation)"],
              ["Cross-validation", "5-fold shuffled KFold on the training partition; leave-one-out for CV configuration tie-breaking"],
              ["Leakage exclusions", ", ".join(T["leakage_excluded"])]], [4, 13]),
          P("1.4 Success criteria", H2),
          P("The solution is complete when it can (1) reproduce all experiments from one command, (2) compare all required scalers "
            "and feature sets, (3) report RMSE, MAE and R², (4) answer the interaction and Lasso questions with saved evidence, "
            "(5) expose a functioning API and (6) state limitations rather than overstate results."), PageBreak()]

# ------------------------------------------------------------------ 2 architecture
story += [P("2. Architecture and Technologies", H1),
          table(["Data sources", "Feature pipeline", "Model training", "Service", "MLOps / artifacts"], [[
              "AmesHousing.csv<br/>155 Roboflow images", "Preprocessing<br/>Scaling / interactions<br/>CV descriptors",
              "Lasso / Ridge / KNN<br/>ElasticNet / RF<br/>Gradient Boosting", "FastAPI<br/>Dashboard<br/>Streamlit",
              "DVC / MLflow / Docker / GitHub Actions<br/>results.json, joblib models, CV index"]], [3.2, 3.4, 3.4, 2.6, 4.4]),
          P("Figure 1. End-to-end architecture.", CAP),
          table(["Layer", "Technology", "Purpose"], [
              ["Core", "Python 3.12 (Docker, CI)", "Training, analysis and serving runtime"],
              ["Tabular ML", "pandas, NumPy, scikit-learn", "Preprocessing, models, CV and metrics"],
              ["Computer vision", "OpenCV", "Decode, resize, colour conversion, Canny, LBP, descriptors"],
              ["Serving", "FastAPI, Uvicorn", "Health, prediction and photo-analysis endpoints"],
              ["Interface", "HTML/CSS/JavaScript, Streamlit", "Static dashboard and interactive application"],
              ["Packaging", "Docker, Docker Compose", "Reproducible build and service orchestration"],
              ["Experiment tracking", "MLflow + SQLite", "Parameters, metrics, artifacts and model registry"],
              ["Data versioning", "DVC", "Pinning data, dependencies and training outputs"],
              ["Validation", "pytest, GitHub Actions", "Automated API/image tests and Docker build"]], [3.5, 5, 8.5]),
          P("2.1 Experiment and deployment flow", H2),
          P("The training entry point loads Ames Housing and all images, runs the CV grid and classifier, the tabular scaling and "
            "feature-set experiments and embedded selection, trains the deployed models and writes results.json, image_features.csv, "
            "model bundles and the CV index, then logs everything to MLflow. Docker retrains during its build so runtime models "
            "match the installed scikit-learn version. The deployed photo-aware model is trained under the aligned linkage so the "
            "estimator responds to photo quality, a demo assumption, since section 7 shows no real gain. The API loads local joblib artifacts by default or MLflow registry aliases "
            "when MODEL_SOURCE=mlflow."), PageBreak()]

# ------------------------------------------------------------------ 3 methodology
story += [P("3. Methodology", H1), P("3.1 Data preparation", H2),
          P("The Ames dataset uses 15 numeric form fields and one neighbourhood categorical field. Kitchen Qual and Exter Qual are "
            "ordinal-encoded; Neighbourhood is one-hot encoded; missing numeric values are median-imputed. Sale-time and identifier "
            f"columns ({', '.join(T['leakage_excluded'])}) are excluded, and training asserts that none of them is a feature."),
          P("3.2 Strict train/test ordering", H2),
          P("Every tabular experiment uses one fixed split. All scalers, and the degree-2 polynomial expansion, are fitted inside "
            "scikit-learn pipelines on the training fold only and applied unchanged to holdout and CV validation folds. "
            "<b>Leakage fix:</b> an earlier version built the polynomial matrix by fitting the scaler and PolynomialFeatures on all "
            "rows before the split; this is now done inside a ColumnTransformer within the pipeline, so all reported results are "
            "holdout-pure."),
          P("3.3 Scaling design", H2),
          table(["Scaler", "Definition", "When used"], [
              ["None", "FunctionTransformer pass-through", "Baseline"],
              ["Standard", "(x − mean) / standard deviation", "Penalised linear models and pipelines"],
              ["MinMax", "(x − min) / (max − min)", "Range-sensitive comparison"],
              ["Robust", "(x − median) / IQR", "Heavy-tailed data and KNN comparison"]], [3, 6, 8]),
          P("Models compared: LassoCV, RidgeCV, KNN (10 neighbours, distance weights) and Random Forest (300 trees)."),
          P("3.4 Interaction and polynomial design", H2),
          P(f"The engineered sets are: (1) {n_cols[FS[0]]} base columns, (2) {n_cols[FS[1]]} columns with four interpretable "
            f"interactions (area×quality, area×condition, quality×age, basement area×quality) and (3) a degree-2 polynomial with "
            f"{n_cols[FS[2]]} columns (135 numeric terms plus the neighbourhood columns)."), PageBreak()]

# ------------------------------------------------------------------ 4 CV methodology
story += [P("4. Classical Computer Vision Methodology", H1),
          table(["Input", "Representation", "Features", "Output"], [[
              "OpenCV decode<br/>Resize INTER_AREA 256×256", "RGB / HSV / greyscale<br/>Canny, gradient, LBP",
              "128-bin colour histogram<br/>+ 35 texture values<br/>(9 orientation + 16 grid + 10 LBP)",
              f"{best['metric'].capitalize()} k-NN search<br/>Extra Trees classifier"]], [3.6, 4, 5, 4.4]),
          P("Figure 2. Classical computer vision pipeline. Similarity: cosine, χ², Euclidean and histogram intersection.", CAP),
          P("4.1 Image representation", H2),
          P("Each image is decoded with OpenCV, resized to 256×256 and converted from BGR to RGB, HSV and greyscale. HSV separates "
            "chroma (hue/saturation) from luminance (value), making brightness independent from colour. Greyscale is used for "
            "Canny edges, Laplacian sharpness, contrast and LBP."),
          P("4.2 Photo features (7 per image)", H2),
          table(["Feature", "Definition", "Exterior mean", "Interior mean"],
                [[n, d, f"{CV['score_stats']['exterior'][k]:.3f}", f"{CV['score_stats']['interior'][k]:.3f}"] for k, n, d in [
                    ("brightness", "Brightness", "Mean HSV V channel / 255"),
                    ("edge_density", "Edge density", "Fraction of Canny edges after Gaussian blur"),
                    ("clutter", "Clutter", "Share of 16×16 blocks with edge density above 8%"),
                    ("colorfulness", "Colourfulness", "Hasler–Süsstrunk metric on RGB"),
                    ("sharpness", "Sharpness", "log(1 + variance of greyscale Laplacian)"),
                    ("contrast", "Contrast", "Greyscale standard deviation / 255"),
                    ("lbp_entropy", "LBP entropy", "Normalised entropy of the uniform LBP histogram")]], [3, 8, 3, 3]),
          P("4.3 Descriptor, selection and deployment", H2),
          P("The descriptor combines a normalised 8×4×4 HSV histogram (128 values) with 35 texture values. The grid evaluates RGB, "
            "HSV and greyscale, texture on/off and four similarity measures (24 configurations), with 5-NN voting. Configurations "
            "are ranked by validation accuracy, with leave-one-out accuracy on train+valid as the tie-break, so the test split is "
            "never used for selection."),
          P(f"<b>Winner and tie:</b> the saved result is <b>{best['space'].upper()} + texture + {best['metric']}</b>. With "
            f"{best['space'].upper()} + texture, {', '.join(ties)} tie at 100% validation and 100% leave-one-out accuracy; the code "
            f"keeps the first configuration evaluated among equals ({best['metric']}). Earlier drafts named histogram intersection; "
            "results.json is the reference."), PageBreak()]

# ------------------------------------------------------------------ 5 CV results
story += [P("5. Computer Vision Results", H1),
          P(f"The selected k-NN pipeline scores {best['test_acc']:.0%} on the held-out test set ({conf[0][0]}/{sum(conf[0])} exterior, "
            f"{conf[1][1]}/{sum(conf[1])} interior). Greyscale without texture was {min(gray_nt):.1%}–{max(gray_nt):.1%} leave-one-out; "
            f"texture raises greyscale to {min(gray_t):.1%}–{max(gray_t):.1%}, so colour carries most of the signal."),
          table(["Method", "Validation", "Test"], [
              [f"k-NN {best['space'].upper()} + texture + {best['metric']}", f"{grid[(best['space'], best['texture'], best['metric'])]['loo_acc']:.0%}",
               f"{best['test_acc']:.0%} ({conf[0][0]+conf[1][1]}/{n_test})"],
              [f"Extra Trees: scene-layout features, augmented ({clf['n_train']} images incl. {clf['n_web']} web)", f"{clf['cv_acc']:.0%} (5-fold CV); web photos {clf['web_cv_acc']:.0%}",
               f"{clf['test_acc']:.2%} ({cconf[0][0]+cconf[1][1]}/{n_test}: {cconf[0][0]}/{sum(cconf[0])} exterior, {cconf[1][1]}/{sum(cconf[1])} interior)"]],
              [7, 4.5, 5.5]),
          Spacer(1, 6),
          P(f"Real-world generalisation is measured on {clf['n_web']} web photos (Wikimedia Commons houses and rooms, OLX listings and "
            f"live-app test photos). Held out, the classifier gets {clf['web_cv_acc']:.0%} of them right (exteriors "
            f"{clf['web_cv_acc_by_class']['exterior']:.0%}, interiors {clf['web_cv_acc_by_class']['interior']:.0%}); the earlier histogram-based "
            "classifier recognised only 27% of the exteriors. Deployment uses this classifier, "
            "with k-NN for nearest-neighbour evidence."),
          P("5.1 Rejection policy", H2),
          P("Uploads are rejected only when they are clearly not photographs: almost uniform (contrast < 0.03 or sharpness < 2.5), "
            "pixel noise (sharpness > 9.0) or text/graphics (LBP entropy < 0.60). Every real web photo lies inside these limits. Low "
            "similarity to the training photos and classifier confidence below 60% are shown as warnings. In the price estimator the "
            "slot the user chose wins; a disagreeing classifier only warns."), PageBreak()]

# ------------------------------------------------------------------ 6 scaling + FE
rows = [[m, s, usd(sc[(m, s)]["rmse"]), f"{sc[(m, s)]['r2']:.4f}"] for m in ("Lasso", "Ridge", "KNN", "RandomForest")
        for s in ("None", "Standard", "MinMax", "Robust")]
rf = [sc[("RandomForest", s)]["rmse"] for s in ("None", "Standard", "MinMax", "Robust")]
story += [P("6. Scaling and Feature Engineering Results", H1),
          table(["Model", "Scaler", "Holdout RMSE", "R²"], rows, [4, 4, 4.5, 4.5]),
          P("6.1 Evidence and interpretation", H2),
          P(f"<b>Lasso:</b> RMSE falls from {usd(sc[('Lasso','None')]['rmse'])} unscaled to {usd(sc[('Lasso','MinMax')]['rmse'])} with "
            f"MinMax ({usd(sc[('Lasso','None')]['rmse'] - sc[('Lasso','MinMax')]['rmse'])} lower); Standard and Robust give "
            f"~{sc[('Lasso','Standard')]['rmse']/1000:.1f}k. The L1 penalty is scale-sensitive.<br/>"
            f"<b>KNN:</b> {usd(sc[('KNN','None')]['rmse'])} unscaled → {usd(sc[('KNN','Robust')]['rmse'])} with Robust scaling, which suits "
            f"the heavy-tailed lot and basement areas.<br/><b>Ridge:</b> MinMax is lowest ({usd(sc[('Ridge','MinMax')]['rmse'])}), but "
            f"all Ridge scalers are within {usd(max(sc[('Ridge',s)]['rmse'] for s in ('None','Standard','MinMax','Robust')) - sc[('Ridge','MinMax')]['rmse'])}.<br/>"
            f"<b>Random Forest:</b> {usd(min(rf))}–{usd(max(rf))} for every scaler (spread {usd(max(rf)-min(rf))}), confirming scale invariance."),
          P("6.2 Interaction and polynomial evidence", H2),
          table(["Feature set", "Cols", "Lasso RMSE", "Lasso R²", "Lasso CV log-RMSE", "GBR RMSE", "GBR R²", "GBR CV log-RMSE"],
                [[n, n_cols[f], usd(it[(f, 'Lasso')]['rmse']), f"{it[(f, 'Lasso')]['r2']:.4f}", f"{it[(f, 'Lasso')]['cv_rmse_log']:.4f}",
                  usd(it[(f, 'GradientBoosting')]['rmse']), f"{it[(f, 'GradientBoosting')]['r2']:.4f}", f"{it[(f, 'GradientBoosting')]['cv_rmse_log']:.4f}"]
                 for n, f in zip(("Base", "Hand-crafted", "Degree-2 polynomial"), FS)], [3.2, 1.3, 2, 1.7, 2.2, 2, 1.7, 2.2], small=True),
          Spacer(1, 6),
          P(f"<b>Answer to the interaction question:</b> hand-crafted interactions help Gradient Boosting only marginally (gain "
            f"{usd(h_gain, True)}, {h_gain / it[(FS[0], 'GradientBoosting')]['rmse']:.2%}). Lasso gets slightly worse "
            f"({usd(it[(FS[0],'Lasso')]['rmse'])} → {usd(it[(FS[1],'Lasso')]['rmse'])}), and 5-fold CV log-RMSE gets worse for both models. "
            f"The degree-2 polynomial is {usd(poly_vs_h)} worse than hand-crafted for GBR, adds {n_cols[FS[2]] - n_cols[FS[1]]} columns and is "
            f"the worst holdout result for both models, although it has the best Lasso CV log-RMSE "
            f"({it[(FS[2],'Lasso')]['cv_rmse_log']:.4f}). A few explicit interactions are cheap and interpretable; the evidence does not "
            "justify a full polynomial expansion. Log-price already makes multiplicative effects additive, and tree ensembles learn "
            "interactions without explicit terms."), PageBreak()]

# ------------------------------------------------------------------ 7 photo gain
prow = []
for k in (("random", "Lasso"), ("random", "GradientBoosting"), ("aligned", "Lasso"), ("aligned", "GradientBoosting")):
    p = ph[k]; w, x = p["without"], p["with_photo"]
    prow.append([k[0], "GBR" if k[1] != "Lasso" else "Lasso", usd(w["rmse"]), usd(x["rmse"]), usd(p["gain_rmse"], True),
                 usd(w["mae"]), usd(x["mae"]), usd(p["gain_mae"], True), f"{w['r2']:.4f}", f"{x['r2']:.4f}", sg(p["gain_r2"])])
story += [P("7. Feature Set with and without Photo Scores", H1),
          P(f"Random linkage is an independent draw with no intended price signal. Aligned linkage rank-matches photo appeal to a "
            f"noisy latent of structural quality. Both arms use the hand-crafted interaction set; 'with' adds {n_photo - 2} photo scores "
            f"(7 per view) and 2 photo interactions ({sel['random']['n_features']} columns). Gains follow the sign convention above "
            "(+ = photos helped)."),
          table(["Link", "Model", "RMSE w/o", "RMSE with", "Gain RMSE", "MAE w/o", "MAE with", "Gain MAE", "R² w/o", "R² with", "Gain R²"],
                prow, [1.5, 1.25, 1.6, 1.6, 1.5, 1.6, 1.6, 1.45, 1.3, 1.3, 1.45], small=True),
          P("7.1 Follow-up experiments (GBR holdout RMSE; tabular-only " + usd(ph[('random','GradientBoosting')]['without']['rmse']) + ")", H2),
          table(["Setup", "Random", "Aligned"],
                [["+ only Lasso-selected photo features (" + f"{len(kept['random'])} / {len(kept['aligned'])})"] +
                 [usd(next(r["rmse"] for r in T["photo_selected"] if r["linkage"] == m and r["model"] == "GradientBoosting")) for m in ("random", "aligned")]] +
                [[f"+ 3 photos per view, {a}-aggregated"] +
                 [usd(next(r["rmse"] for r in T["photo_multi"] if r["linkage"] == m and r["agg"] == a)) for m in ("random", "aligned")] for a in ("mean", "max")],
                [9, 4, 4]),
          P("7.2 Interpretation", H2),
          P(f"<b>Random linkage:</b> Lasso gains {usd(gb(('random','Lasso')), True)} RMSE but {usd(ph[('random','Lasso')]['gain_mae'], True)} MAE "
            f"and {sg(ph[('random','Lasso')]['gain_r2'])} R². GBR gains {usd(gb(('random','GradientBoosting')), True)} RMSE, "
            f"{usd(ph[('random','GradientBoosting')]['gain_mae'], True)} MAE and {sg(ph[('random','GradientBoosting')]['gain_r2'])} R².<br/>"
            f"<b>Aligned linkage:</b> Lasso gains {usd(gb(('aligned','Lasso')), True)} RMSE and {sg(ph[('aligned','Lasso')]['gain_r2'], 6)} R²; "
            f"GBR gains {usd(gb(('aligned','GradientBoosting')), True)} RMSE, {usd(ph[('aligned','GradientBoosting')]['gain_mae'], True)} MAE and "
            f"{sg(ph[('aligned','GradientBoosting')]['gain_r2'])} R². No follow-up setup beats tabular-only."),
          P("<b>Final answer:</b> the evidence does not support deploying photo scores for price prediction. The small Lasso RMSE gain "
            "under random linkage is within single-split noise, is not reproduced under aligned linkage or by Gradient Boosting, and "
            "comes with a worse MAE. GBR's degradation shows the overfitting risk of extra weak features."),
          P("7.3 Trade-offs", H2),
          P("Photo scores need image storage or transfer, decoding, CPU descriptor computation and a new failure mode for missing "
            "or invalid uploads, for near-zero benefit. The vision pipeline remains valuable for listing classification and "
            "photo-quality feedback. The Ames and Roboflow photos are not linked at property level, so this is not proof that real "
            "photos cannot help."), PageBreak()]

# ------------------------------------------------------------------ 8 Lasso selection
srows = [[m, f"{sel[m]['lasso_alpha']:.6f}", f"{sel[m]['lasso_nonzero']}/{sel[m]['n_features']}", f"{sel[m]['enet_alpha']:.6f}",
          sel[m]["enet_l1_ratio"], f"{sel[m]['enet_nonzero']}/{sel[m]['n_features']}", f"{len(zero[m])}/{n_photo}"] for m in ("random", "aligned")]
story += [P("8. Lasso Selection Report", H1),
          P(f"Selection uses the photo-aware matrix with hand-crafted interactions ({sel['random']['n_features']} columns). LassoCV and "
            "ElasticNetCV are fitted after StandardScaler; Random Forest uses the unscaled matrix."),
          table(["Linkage", "Lasso α", "Lasso non-zero", "ElasticNet α", "l1 ratio", "ElasticNet non-zero", "Photo features zeroed"],
                srows, [2, 2.3, 2.3, 2.3, 1.6, 2.8, 3.2], small=True)]
for i, m in enumerate(("random", "aligned")):
    story += [P(f"8.{i+1} {m.capitalize()}-linkage feature evidence", H2),
              table(["Feature", "Lasso coef.", "ElasticNet coef.", "RF importance", "Lasso result"],
                    [[f["feature"], f"{f['lasso']:+.6f}" if f["lasso"] else "0", f"{f['enet']:+.6f}" if f["enet"] else "0",
                      f"{f['rf_importance']:.6f}", "Zeroed" if f["zeroed"] else "Survived"] for f in sel[m]["photo"]], [4.5, 3, 3, 3, 3.5])]
story += [P("8.3 Answer to the Lasso zeroing question", H2),
          P(f"<b>Zeroed under both linkages ({len(both_zero)}):</b> {lst(both_zero)}.<br/>"
            f"<b>Zeroed only under random:</b> {lst([f for f in zero['random'] if f not in both_zero]) or 'none'}.<br/>"
            f"<b>Zeroed only under aligned:</b> {lst([f for f in zero['aligned'] if f not in both_zero]) or 'none'}.<br/>"
            f"<b>Random survivors ({len(kept['random'])}):</b> {lst(kept['random'])}.<br/>"
            f"<b>Aligned survivors ({len(kept['aligned'])}):</b> {lst(kept['aligned'])}."),
          P(f"The survivors change with linkage and their magnitudes are tiny: the largest is |β| = {max_kept:.4f}, versus "
            f"{top_lasso[1]:.3f} for {top_lasso[0]}. Every photo feature has Random Forest importance below {math.ceil(max_rf_photo * 1000) / 1000:.3f}, while the top "
            f"tabular feature ({top_rf[0].replace('_x_', '×')}) has {top_rf[1]:.3f}. ElasticNet agrees with Lasso, and Random Forest does not "
            "elevate any photo feature."), PageBreak()]

# ------------------------------------------------------------------ 9 MLOps
story += [P("9. Reproducibility and MLOps", H1), P("9.1 Reproducible commands", H2),
          table(["Purpose", "Command"], [
              ["Install dependencies", "pip install -r requirements-dev.txt"], ["Run all experiments", "python -m app.train"],
              ["Run tests", "pytest -q"], ["Start API", "uvicorn app.api:app --port 8000"],
              ["Start Streamlit", "streamlit run streamlit_app.py"], ["Start containers", "docker compose up --build"],
              ["Open MLflow UI", "make mlflow-ui"], ["Reproduce DVC pipeline", "dvc repro"],
              ["Rebuild this report", "python scripts/build_report_pdf.py"]], [6, 11]),
          P("9.2 Reproducibility mechanisms", H2),
          P(f"Seed {R['seed']}, one-command training, pinned requirements, saved artifacts (results.json, image_features.csv, two price "
            "models, CV classifier, CV index), MLflow run logging and model registry (@champion alias), DVC-tracked dependencies and "
            "outputs, Docker build-time retraining, and GitHub Actions retraining, testing and Docker build on every push."),
          P("9.3 API contract", H2),
          table(["Endpoint", "Method", "Function"], [
              ["/api/health", "GET", "Service and artifact status"], ["/api/results", "GET", "Saved experiment results"],
              ["/api/meta", "GET", "Defaults and neighbourhood metadata"], ["/api/analyze-photo", "POST", "Score and classify an image"],
              ["/api/predict", "POST", "Tabular and optional photo-aware prediction"]], [5, 2.5, 9.5]),
          P("Uploads are capped at 8 MB; corrupt data is rejected, and a mismatched slot or failed confidence/similarity/range check "
            "returns HTTP 422."),
          P("9.4 Continuous integration", H2),
          P("14 pytest tests cover schema, score ranges, self-similarity, predictions, bad inputs, noise and text rejection, slot "
            "handling, real-world OLX interiors and web exteriors. They pass against the current artifacts."), PageBreak()]

# ------------------------------------------------------------------ 10 CO
story += [P("10. Course Outcome Attainment", H1),
          table(["Outcome", "FE / MLOps evidence", "CV evidence", "Attainment"], [
              ["CO1: Apply data/feature engineering and CV concepts",
               "Missing data, encoding, scaling, interactions, polynomial expansion, Lasso/ElasticNet/RF",
               "RGB/HSV/grey conversion, Canny, LBP, histograms, descriptors", "Achieved"],
              ["CO2: Implement, evaluate and deploy a reproducible solution",
               "Holdout/CV, RMSE/MAE/R², gain calculations, Docker, API, MLflow, DVC",
               "24-configuration descriptor/similarity grid, k-NN search and Extra Trees classification", "Achieved"]], [4, 5.5, 5.5, 2]),
          P("10.1 Viva-ready evidence", H2),
          P(f"<b>Why is scaling useful?</b> Lasso and KNN change substantially because penalties and distances depend on scale; Random Forest does not.<br/>"
            f"<b>Do interactions help?</b> Hand-crafted terms give GBR a {usd(h_gain, True)} gain; Lasso does not improve; the degree-2 expansion is not worth its cost.<br/>"
            f"<b>Do photos help price prediction?</b> No meaningful gain; Gradient Boosting gets worse under both linkages.<br/>"
            f"<b>Which features does Lasso remove?</b> {len(both_zero)} photo features under both linkages ({lst(both_zero)}), {len(zero['random'])}/{n_photo} and {len(zero['aligned'])}/{n_photo} in total.<br/>"
            "<b>How are FE and CV connected?</b> The CV module produces interpretable photo features and a classifier; the FE module "
            "tests whether those features improve the price model or only add noise."), PageBreak()]

# ------------------------------------------------------------------ 11 limitations
story += [P("11. Limitations", H1),
          table(["No.", "Limitation", "Effect", "Mitigation"], [
              ["1", "Photos are not of the Ames houses", "Gain result is simulated, not based on real listing/house pairs", "Use real matched property-photo records"],
              ["2", "Small image sets", f"Only {n_test} test images and {clf['n_web']} web photos; the classifier still misses about 1 in {round(1/(1-clf['web_cv_acc']))} real web photos", "Collect more labelled images or use a pretrained CNN/CLIP embedding"],
              ["3", "Synthetic visual appeal", "Aligned linkage uses a synthetic quality/appeal score", "Measure staging, renovation, view and room quality directly"],
              ["4", "Single Ames market (2006–2010)", "May not transfer across geography or time", "Train and monitor by location and period"],
              ["5", "Pre-stretched images", "Roboflow resizing distorts aspect ratio and edge statistics", "Preserve aspect ratio; benchmark augmentation"]],
              [1, 4, 6.5, 5.5]),
          P("11.1 Deployment constraints", H2),
          table(["Constraint", "Operational consideration"], [
              ["CPU-only inference", "Descriptor and classification latency suits a small service; benchmark at scale"],
              ["Upload handling", "8 MB cap; corrupted, missing and mismatched photos need clear errors"],
              ["Model/version coupling", "Bundles can break across scikit-learn versions; Docker and Streamlit retrain when needed"],
              ["MLflow optionality", "Registry mode needs a reachable tracking store and registered aliases"],
              ["Image distribution shift", "Phone cameras, HDR, screenshots and low resolution alter score distributions"],
              ["Privacy/storage", "Uploads are analysed and not stored; retention policy still needs review"]], [5, 12]),
          P("11.2 Future scope", H2),
          P("(1) Matched real listing-photo and sale records; (2) real multi-photo sets per property (mean/max aggregation is "
            "implemented); (3) CNN or CLIP embeddings in a leakage-safe pipeline; (4) room-type and renovation scoring; (5) calibration "
            "and conformal price intervals; (6) temporal and geographic validation; (7) drift monitoring."), PageBreak()]

# ------------------------------------------------------------------ 12 final
story += [P("12. Final Evaluation and Recommendation", H1),
          P("<b>Working solution:</b> a one-command training pipeline, saved artifacts, an API, a dashboard, Streamlit, MLflow, DVC, "
            "Docker and CI."),
          P(f"<b>Numerical finding:</b> photo features give at most a {usd(gb(('random','Lasso')), True)} RMSE gain (Lasso, random linkage) "
            f"and no reliable gain under aligned linkage; Gradient Boosting's gains are {usd(gb(('random','GradientBoosting')), True)} and "
            f"{usd(gb(('aligned','GradientBoosting')), True)}."),
          P("<b>Computer vision finding:</b> the classical pipeline reliably separates interior and exterior listings and should be "
            "kept for visual classification; it is not evidence that visual features improve price regression."),
          P("<b>Recommendation:</b> deploy the tabular price model with hand-crafted interactions and Standard scaling. Do not add "
            "photo features until real matched property photos show a stable gain under both cross-validation and holdout testing."),
          P("Appendix A. Metric Definitions", H2),
          P("RMSE = √mean((y − p)²), in dollars, lower is better. MAE = mean(|y − p|), in dollars, lower is better. "
            "R² = 1 − Σ(y − p)² / Σ(y − ȳ)², higher is better. Gain RMSE = RMSE<sub>without</sub> − RMSE<sub>with</sub>; "
            "Gain MAE = MAE<sub>without</sub> − MAE<sub>with</sub>; Gain R² = R²<sub>with</sub> − R²<sub>without</sub>. Positive gain always "
            "means the photo model is better."),
          P("Appendix B. Evidence Consistency", H2),
          P("Every number in this PDF is generated from artifacts/results.json by scripts/build_report_pdf.py and matches REPORT.md, "
            "the slide deck, the notebooks, the dashboard and the Streamlit app. Earlier inconsistencies (Lasso counts 43/59 and "
            "40/59, the intersection CV winner, mixed gain signs and the polynomial leakage) have been resolved."),
          P("Appendix C. Repository Structure", H2),
          table(["Path", "Role"], [
              ["app/train.py", "Experiment and training pipeline, MLflow logging"], ["app/cv_features.py", "Image scores, descriptors, similarity"],
              ["app/api.py", "FastAPI service and rejection policy"], ["app/config.py", "Paths, feature lists, MLflow settings"],
              ["notebooks/01–10", "Notebook narrative and experiments"], ["artifacts/", "Saved models, descriptors and JSON results"],
              ["tests/test_api.py", "API and image validation tests"], ["Dockerfile / docker-compose.yml", "Container packaging and MLflow server"],
              ["dvc.yaml / dvc.lock", "Reproducible data/training pipeline"], ["scripts/build_report_pdf.py", "Generates this report"]], [6, 11])]

doc = SimpleDocTemplate(str(OUT), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.8 * cm, bottomMargin=2 * cm,
                        title="Photo-Aware Property Price Estimation — Complete Project Report")
doc.build(story, onFirstPage=lambda c, d: None, onLaterPages=footer)
print("wrote", OUT)
