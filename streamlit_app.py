"""Streamlit front-end for Photo-Aware Property Price Estimation. Run: streamlit run streamlit_app.py"""
import numpy as np
import pandas as pd
import streamlit as st
from fastapi import HTTPException

from app import api, config as C
from app.train import add_interactions

st.set_page_config(page_title="PhotoValue · Photo-Aware Price Estimation", page_icon="🏠", layout="wide")


@st.cache_resource(show_spinner=False)
def ensure_artifacts():
    """Load artifacts; retrain once if missing or saved with an incompatible scikit-learn version."""
    try:
        api.results(); api.models(); api.cv_index()
        api.analyse((C.ROOT / "tests" / "fixtures" / "olx_bedroom.jpg").read_bytes())
        return "loaded"
    except Exception:
        if not C.CSV_PATH.exists() or not (C.IMG_DIR / "valid").is_dir():
            st.error("Saved models could not be loaded and the dataset/ folder is missing, so they cannot be retrained. "
                     "Push dataset/ to GitHub (or retrain locally and push artifacts/).")
            st.stop()
        from app import train
        with st.spinner("First start: training models for this environment (about 3 minutes)…"):
            train.main()
        for f in (api.results, api.models, api.cv_index):
            f.cache_clear()
        return "retrained"


ensure_artifacts()
R = api.results()
M = R["meta"]
usd = lambda v: f"${v:,.0f}"


def analyse(data):
    try:
        return api.analyse(data)
    except HTTPException as e:
        st.error(e.detail)
        return None


def predict(row, nb, photos):
    out = {}
    for name, b in api.models().items():
        X = pd.DataFrame([{**row, **(photos if b["photo"] else {})}])
        X = add_interactions(X)
        for n in M["neighborhoods"]:
            X[f"nb_{n}"] = 1.0 if n == nb else 0.0
        out[name] = float(np.expm1(b["model"].predict(X[b["columns"]])[0]))
    return out


def show_photo_result(a):
    if not a["accepted"]:
        st.error("Photo rejected: this does not look like a photograph")
        for r in a["reasons"]:
            st.write("•", r)
        return
    st.success(f"Predicted view: **{a['label']}** ({a['confidence']:.0%} confidence)")
    for w in a.get("warnings", []):
        st.warning(w)
    st.dataframe(pd.DataFrame([a["scores"]]).T.rename(columns={0: "score"}).round(3), width="stretch")


st.title("Do listing photos make price models better?")
st.caption("Case Study 6 · Feature Engineering & MLOps — Ames Housing + listing photos")
tabs = st.tabs(["Overview", "Price estimator", "Photo lab", "Feature engineering", "Lasso selection", "Computer vision"])
T = R["tabular"]

with tabs[0]:
    best = min(T["interactions"], key=lambda r: r["rmse"])
    rnd = next(p for p in T["photo"] if p["linkage"] == "random" and p["model"] == "GradientBoosting")
    c = st.columns(4)
    c[0].metric("Best holdout RMSE", usd(best["rmse"]), best["model"])
    c[1].metric("Best holdout R²", f"{best['r2']:.3f}")
    c[2].metric("Photo gain (random, GBR)", usd(rnd["gain_rmse"]))
    c[3].metric("Interior/exterior test acc.", f"{R['cv']['classifier']['test_acc']:.0%}")
    st.subheader("Holdout RMSE with vs without photo scores")
    st.bar_chart(pd.DataFrame({"Without photos": [p["without"]["rmse"] for p in T["photo"]],
                               "With photos": [p["with_photo"]["rmse"] for p in T["photo"]]},
                              index=[f"{p['model']} · {p['linkage']}" for p in T["photo"]]), stack=False)
    sd = lambda v: ("+" if v >= 0 else "−") + f"${abs(v):,.0f}"
    lg = [p["gain_rmse"] for p in T["photo"] if p["model"] == "Lasso"]
    gg = [p["gain_rmse"] for p in T["photo"] if p["model"] != "Lasso"]
    nz = [sum(f["zeroed"] for f in T["selection"][m]["photo"]) for m in ("random", "aligned")]
    st.info(f"Photo scores add no measurable value (gain = RMSE without − with; + means photos helped): "
            f"Lasso {sd(min(lg))} to {sd(max(lg))}, gradient boosting {sd(min(gg))} to {sd(max(gg))}. "
            f"Lasso zeroes {min(nz)}–{max(nz)} of {len(T['selection']['random']['photo'])} photo features.")

with tabs[1]:
    st.write("Two gradient-boosting models: tabular-only and tabular + photo scores.")
    with st.form("est"):
        cols = st.columns(3)
        row = {f: cols[i % 3].number_input(f, value=float(round(M["defaults"][f])), step=1.0)
               for i, f in enumerate(C.NUM_FEATURES)}
        nb = st.selectbox("Neighbourhood", M["neighborhoods"])
        c1, c2 = st.columns(2)
        ext = c1.file_uploader("Exterior photo (optional)", type=["jpg", "jpeg", "png"])
        intr = c2.file_uploader("Interior photo (optional)", type=["jpg", "jpeg", "png"])
        go = st.form_submit_button("Estimate", type="primary")
    if go:
        photos, ok = dict(M["photo_defaults"]), True
        for pre, f, view in (("ext", ext, "exterior"), ("int", intr, "interior")):
            if f is None:
                continue
            a = analyse(f.getvalue())
            if a is None or not a["accepted"]:
                ok = False
                st.error(f"{view.title()} photo rejected: " + ("; ".join(a["reasons"]) if a else "invalid image"))
                continue
            # The slot you chose wins; a disagreeing classifier only warns (it is ~87% accurate on real web photos)
            if a["label"] != view:
                st.warning(f"{view.title()} photo: the classifier thinks this looks like an {a['label']} "
                           f"({a['confidence']:.0%}); it is used as the {view} photo as you chose.")
            for w in a["warnings"]:
                st.info(f"{view.title()} photo: {w}")
            photos.update({f"{pre}_{s}": a["scores"][s] for s in C.PHOTO_SCORES})
            st.success(f"{view.title()} photo added (brightness {a['scores']['brightness']:.2f}, "
                       f"clutter {a['scores']['clutter']:.2f}, sharpness {a['scores']['sharpness']:.2f})")
        if ok:
            p = predict(row, nb, photos)
            p0 = predict(row, nb, dict(M["photo_defaults"]))["photo"]  # photo model with typical (median) photos
            c1, c2, c3 = st.columns(3)
            c1.metric("Tabular model", usd(p["base"]))
            c2.metric("Photo-aware model", usd(p["photo"]), f"{p['photo'] - p0:+,.0f} $ from your photos" if (ext or intr) else None)
            c3.metric("Photo-aware, typical photos", usd(p0))
            st.caption("The photo-aware model is trained on a simulated portal where better-looking photos go with better "
                       "homes (aligned linkage), so brighter, sharper, less cluttered photos raise the estimate. The "
                       "evaluation shows photos add no real accuracy on this data; treat the photo effect as a demo.")
            st.caption(f"Holdout RMSE ≈ {usd(rnd['without']['rmse'])}; treat the estimate as a range.")

with tabs[2]:
    up = st.file_uploader("Upload a listing photo", type=["jpg", "jpeg", "png"], key="lab")
    if up:
        c1, c2 = st.columns(2)
        c1.image(up, width="stretch")
        with c2:
            a = analyse(up.getvalue())
            if a:
                show_photo_result(a)
        if a and a["accepted"]:
            st.subheader("Most similar photos in the index")
            cols = st.columns(5)
            for col, n in zip(cols, a["neighbours"]):
                if C.image_path(n["path"]).exists():
                    col.image(str(C.image_path(n["path"])), caption=f"{n['label']} · {n['similarity']:.3f}", width="stretch")

with tabs[3]:
    st.subheader("Scaling: holdout RMSE by model and scaler")
    sc = pd.DataFrame(T["scaling"]).pivot(index="model", columns="scaler", values="rmse")
    st.bar_chart(sc, stack=False)
    st.subheader("Interactions & polynomial terms")
    st.dataframe(pd.DataFrame(T["interactions"])[["feature_set", "model", "n_features", "rmse", "mae", "r2", "cv_rmse_log"]].round(4),
                 width="stretch", hide_index=True)
    st.subheader("With vs without photo scores")
    st.dataframe(pd.DataFrame([{"linkage": p["linkage"], "model": p["model"], "RMSE w/o": p["without"]["rmse"],
                                "RMSE with": p["with_photo"]["rmse"], "Δ RMSE": p["gain_rmse"], "Δ MAE": p["gain_mae"],
                                "Δ R²": p["gain_r2"]} for p in T["photo"]]).round(4), width="stretch", hide_index=True)

with tabs[4]:
    mode = st.radio("Linkage", ["random", "aligned"], horizontal=True)
    s = T["selection"][mode]
    st.write(f"α = {s['lasso_alpha']:.2e} · Lasso keeps {s['lasso_nonzero']}/{s['n_features']} · ElasticNet keeps {s['enet_nonzero']}")
    c1, c2 = st.columns(2)
    c1.dataframe(pd.DataFrame(s["photo"]).round(4), width="stretch", hide_index=True)
    c2.bar_chart(pd.DataFrame(s["top_lasso"], columns=["feature", "coef"]).set_index("feature"), horizontal=True)

with tabs[5]:
    k, b = R["cv"]["classifier"], R["cv"]["best"]
    c = st.columns(3)
    c[0].metric("Classifier test accuracy", f"{k['test_acc']:.0%}", f"real web photos {k['web_cv_acc']:.0%} (held out)")
    c[1].metric("k-NN test accuracy", f"{b['test_acc']:.0%}")
    c[2].metric("Similarity search", f"{b['space'].upper()} · {b['metric']}")
    g = pd.DataFrame([r for r in R["cv"]["grid"] if r["texture"]]).pivot(index="space", columns="metric", values="loo_acc")
    st.subheader("Leave-one-out accuracy by colour space & metric (with texture)")
    st.bar_chart(g, stack=False)
    st.subheader("Test confusion matrix (classifier)")
    st.dataframe(pd.DataFrame(k["confusion"], index=["true exterior", "true interior"], columns=["pred exterior", "pred interior"]))
