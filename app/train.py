"""Reproducible training + experiment pipeline. Run: python -m app.train"""
import json
import time
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesClassifier, GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import ElasticNetCV, LassoCV, LogisticRegression, RidgeCV
from sklearn.metrics import confusion_matrix, mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, MinMaxScaler, PolynomialFeatures, RobustScaler, StandardScaler

from . import config as C
from .cv_features import aggregate_photos, augment, classifier_features, descriptor, knn_label, load_image, photo_scores

# Deprecation notices from newer scikit-learn (e.g. LogisticRegression C -> alpha) don't change results
warnings.filterwarnings("ignore", category=FutureWarning)
rng = np.random.default_rng(C.SEED)
KF = KFold(5, shuffle=True, random_state=C.SEED)


# ----------------------------------------------------------------- Computer vision
def load_images():
    rows = []
    for split in ("train", "valid", "test"):
        for cls in ("exterior", "interior"):
            for p in sorted((C.split_dir(split) / cls).glob("*.jpg")):
                bgr = load_image(p)
                rows.append(dict(path=f"{split}/{cls}/{p.name}", split=split, label=cls, bgr=bgr,
                                 **photo_scores(bgr)))
    return rows


def load_web_photos():
    """Real-world listing-style photos from the web (dataset/web_photos, see CREDITS.csv). Used only to train and
    cross-validate the interior/exterior classifier, never for the similarity index or the price models."""
    rows = []
    for cls in ("exterior", "interior"):
        for p in sorted((C.DATA_DIR / "web_photos" / cls).glob("*.jpg")):
            rows.append(dict(path=f"web/{cls}/{p.name}", split="web", label=cls, bgr=load_image(p)))
    return rows


def cv_experiments(imgs):
    tr = [r for r in imgs if r["split"] == "train"]
    va = [r for r in imgs if r["split"] == "valid"]
    out = {"grid": []}
    best = None
    for space in ("rgb", "hsv", "gray"):
        for texture in (False, True):
            dtr = np.array([descriptor(r["bgr"], space, texture) for r in tr])
            for metric in ("cosine", "chi2", "euclidean", "intersection"):
                def acc(rows):
                    return float(np.mean([knn_label(descriptor(r["bgr"], space, texture), dtr,
                                                    [t["label"] for t in tr], metric)[0] == r["label"] for r in rows]))
                a_val = acc(va)
                # leave-one-out on train+valid: finer-grained tie-break that never touches test
                pool = tr + va
                dp = np.array([descriptor(r["bgr"], space, texture) for r in pool])
                lab = np.array([r["label"] for r in pool])
                loo = float(np.mean([knn_label(dp[i], np.delete(dp, i, 0), list(np.delete(lab, i)), metric)[0] == lab[i]
                                     for i in range(len(pool))]))
                out["grid"].append(dict(space=space, texture=texture, metric=metric, val_acc=a_val, loo_acc=loo))
                key = (a_val, loo)
                if best is None or key > best[0]:
                    best = (key, space, texture, metric)
    _, space, texture, metric = best
    # Final index = train+valid, reported on held-out test
    idx_rows = [r for r in imgs if r["split"] != "test"]
    te = [r for r in imgs if r["split"] == "test"]
    db = np.array([descriptor(r["bgr"], space, texture) for r in idx_rows])
    labels = [r["label"] for r in idx_rows]
    preds = [knn_label(descriptor(r["bgr"], space, texture), db, labels, metric)[0] for r in te]
    y = [r["label"] for r in te]
    out["best"] = dict(space=space, texture=texture, metric=metric,
                       test_acc=float(np.mean(np.array(preds) == np.array(y))),
                       confusion=confusion_matrix(y, preds, labels=["exterior", "interior"]).tolist(),
                       labels=["exterior", "interior"])
    # Final label model: Extra Trees on scene-layout features (classifier_features), trained with
    # augmentation on train+valid plus the real-world web photos in dataset/web_photos. k-NN scores 100% in-domain
    # but labelled most real web exteriors "interior"; it is kept for similarity search only.
    make_clf = lambda: ExtraTreesClassifier(300, min_samples_leaf=2, class_weight="balanced", random_state=C.SEED, n_jobs=-1)
    web = load_web_photos()
    pool = idx_rows + web
    arng = np.random.default_rng(C.SEED)
    feats = [np.array([classifier_features(a) for a in augment(r["bgr"], arng)]) for r in pool]  # [orig, aug...]
    yp = np.array([r["label"] for r in pool])
    is_web = np.array([r["split"] == "web" for r in pool])
    oof = np.empty(len(pool), dtype=object)
    for tr, va in StratifiedKFold(5, shuffle=True, random_state=C.SEED).split(np.zeros(len(pool)), yp):
        m = make_clf().fit(np.vstack([feats[i] for i in tr]), np.repeat(yp[tr], [len(feats[i]) for i in tr]))
        oof[va] = m.predict(np.array([feats[i][0] for i in va]))
    clf = make_clf().fit(np.vstack(feats), np.repeat(yp, [len(f) for f in feats]))
    pc = clf.predict(np.array([classifier_features(r["bgr"]) for r in te]))
    web_oof = oof[is_web] == yp[is_web]
    out["classifier"] = dict(
        model="ExtraTrees (scene-layout grid features, augmented)", cv_acc=float(np.mean(oof == yp)),
        web_cv_acc=float(web_oof.mean()) if len(web) else None,
        web_cv_acc_by_class={c: float(np.mean(oof[is_web & (yp == c)] == c)) for c in ("exterior", "interior")} if len(web) else None,
        n_train=int(len(pool)), n_web=int(len(web)), test_acc=float(np.mean(pc == np.array(y))),
        confusion=confusion_matrix(y, pc, labels=["exterior", "interior"]).tolist(),
        knn_test_acc=float(np.mean(np.array(preds) == np.array(y))))
    joblib.dump(clf, C.ART_DIR / "cv_classifier.joblib", compress=3)
    np.savez(C.ART_DIR / "cv_index.npz", db=db, labels=np.array(labels),
             paths=np.array([r["path"] for r in idx_rows]))
    # Score distributions per class (for the report / UI)
    df = pd.DataFrame([{k: r[k] for k in ["label", *C.PHOTO_SCORES]} for r in imgs])
    out["score_stats"] = df.groupby("label")[C.PHOTO_SCORES].mean().round(4).to_dict(orient="index")
    out["counts"] = df["label"].value_counts().to_dict()
    pd.DataFrame([{k: r[k] for k in ["path", "split", "label", *C.PHOTO_SCORES]} for r in imgs]).to_csv(
        C.ART_DIR / "image_features.csv", index=False)  # image feature dataset
    ref = df[[r["split"] != "test" for r in imgs]][C.PHOTO_SCORES]  # train+valid only
    out["score_range"] = {s: [float(ref[s].min()), float(ref[s].max())] for s in C.PHOTO_SCORES}
    out["config"] = dict(space=space, texture=texture, metric=metric)
    return out


# ----------------------------------------------------------------- Tabular
def load_ames():
    df = pd.read_csv(C.CSV_PATH)
    df = df[df["Gr Liv Area"] < 4000].reset_index(drop=True)  # De Cock's recommended outlier removal
    for q in ("Kitchen Qual", "Exter Qual"):
        df[q] = df[q].map(C.QUAL_MAP).fillna(3)
    return df


# Columns known only at/after sale (or derived from the target) - never used as features
LEAKY = ["SalePrice", "Mo Sold", "Yr Sold", "Sale Type", "Sale Condition", "Order", "PID"]


def link_photos(df, imgs, mode, n_photos=1, how="mean"):
    """Assign one exterior + one interior photo per house.
    random  : uniform seeded draw -> honest test (photos carry no price signal by construction)
    aligned : simulated portal where better homes get better-looking photos (rank-matched on a
              photo appeal score with noise) -> tests whether photo scores add value *beyond* tabular quality.
    n_photos > 1: each house gets n photos per view (neighbours in the drawn rank) aggregated with `how`."""
    r = np.random.default_rng(C.SEED + (0 if mode == "random" else 1))
    out = {}
    for view in ("exterior", "interior"):
        pool = pd.DataFrame([{k: i[k] for k in C.PHOTO_SCORES} for i in imgs if i["label"] == view])
        if mode == "random":
            pick = r.integers(0, len(pool), len(df))
        else:
            z = (pool - pool.mean()) / pool.std()
            appeal = z["brightness"] + z["colorfulness"] + z["sharpness"] - z["clutter"]
            order = np.argsort(appeal.values)
            latent = df["Overall Qual"].values + df["Overall Cond"].values * 0.3 + r.normal(0, 1.5, len(df))
            q = pd.Series(latent).rank(pct=True).values
            pick = order[np.clip((q * len(pool) + r.normal(0, len(pool) * 0.1, len(df))).astype(int), 0, len(pool) - 1)]
        pre = "ext" if view == "exterior" else "int"
        if n_photos == 1:
            for s in C.PHOTO_SCORES:
                out[f"{pre}_{s}"] = pool[s].values[pick]
        else:
            recs = pool.to_dict("records")
            picks = [np.clip(pick + j if mode == "aligned" else r.integers(0, len(pool), len(df)), 0, len(pool) - 1)
                     for j in range(n_photos)]
            agg = [aggregate_photos([recs[o[i]] for o in picks], how) for i in range(len(df))]
            for s in C.PHOTO_SCORES:
                out[f"{pre}_{s}"] = np.array([a[s] for a in agg])
    return df.assign(**out)


def add_interactions(X):
    X = X.copy()
    X["area_x_qual"] = X["Gr Liv Area"] * X["Overall Qual"]
    X["area_x_cond"] = X["Gr Liv Area"] * X["Overall Cond"]
    X["qual_x_age"] = X["Overall Qual"] * (2010 - X["Year Built"])
    X["bsmt_x_qual"] = X["Total Bsmt SF"] * X["Overall Qual"]
    if "ext_brightness" in X:
        X["area_x_extbright"] = X["Gr Liv Area"] * X["ext_brightness"]
        X["qual_x_intclutter"] = X["Overall Qual"] * X["int_clutter"]
    return X


def matrix(df, photo=False, inter=False, neighborhoods=None):
    cols = C.NUM_FEATURES + (C.PHOTO_FEATURES if photo else [])
    X = df[cols].astype(float).copy()
    X = X.fillna(X.median())
    if inter:
        X = add_interactions(X)
    nb = pd.Categorical(df["Neighborhood"], categories=neighborhoods)
    return pd.concat([X, pd.get_dummies(nb, prefix="nb").astype(float).set_axis(X.index)], axis=1)


def metrics(y_log, p_log):
    y, p = np.expm1(y_log), np.expm1(p_log)
    return dict(rmse=float(np.sqrt(mean_squared_error(y, p))), mae=float(mean_absolute_error(y, p)),
                r2=float(r2_score(y, p)), rmse_log=float(np.sqrt(mean_squared_error(y_log, p_log))))


def fit_eval(model, Xtr, ytr, Xte, yte):
    t = time.time()
    model.fit(Xtr, ytr)
    m = metrics(yte, model.predict(Xte))
    m["cv_rmse_log"] = float(-cross_val_score(model, Xtr, ytr, cv=KF, scoring="neg_root_mean_squared_error", n_jobs=-1).mean())
    m["fit_s"] = round(time.time() - t, 2)
    return m


def lasso():
    return LassoCV(cv=KF, random_state=C.SEED, max_iter=20000, alphas=60)


def gbr():
    return GradientBoostingRegressor(n_estimators=400, learning_rate=0.05, max_depth=3, subsample=0.8,
                                     random_state=C.SEED)


def tabular_experiments(base_df, imgs):
    nbs = sorted(base_df["Neighborhood"].unique())
    assert not set(LEAKY) & set(C.NUM_FEATURES + C.CAT_FEATURES), "leaky column in feature set"
    y = np.log1p(base_df["SalePrice"].values)
    idx_tr, idx_te = train_test_split(np.arange(len(base_df)), test_size=0.2, random_state=C.SEED)
    res = {"leakage_excluded": LEAKY, "n_rows": int(len(base_df)), "n_train": int(len(idx_tr)), "n_test": int(len(idx_te))}

    def split(X):
        return X.iloc[idx_tr], y[idx_tr], X.iloc[idx_te], y[idx_te]

    # 1) Scaling comparison (base features)
    Xb = matrix(base_df, neighborhoods=nbs)
    scalers = {"None": FunctionTransformer(), "Standard": StandardScaler(), "MinMax": MinMaxScaler(),
               "Robust": RobustScaler()}
    models = {"Lasso": lasso, "Ridge": lambda: RidgeCV(alphas=np.logspace(-3, 3, 30)),
              "KNN": lambda: KNeighborsRegressor(10, weights="distance"),
              "RandomForest": lambda: RandomForestRegressor(300, n_jobs=-1, random_state=C.SEED)}
    res["scaling"] = []
    for mn, mk in models.items():
        for sn, sc in scalers.items():
            m = fit_eval(make_pipeline(sc, mk()), *split(Xb))
            res["scaling"].append(dict(model=mn, scaler=sn, **m))
            print("scaling", mn, sn, round(m["rmse"]))

    # 2) Interactions / polynomial (Lasso + Standard; GBR as non-linear reference)
    res["interactions"] = []
    # Polynomial expansion lives *inside* the pipeline so scaler + PolynomialFeatures are fitted on the training
    # fold only (no preprocessing leakage into the holdout or CV validation folds).
    def poly():
        return ColumnTransformer([("poly", make_pipeline(StandardScaler(), PolynomialFeatures(2, include_bias=False)),
                                   C.NUM_FEATURES)], remainder="passthrough")
    sets = {"Base": (Xb, None), "Base + hand-crafted interactions": (matrix(base_df, inter=True, neighborhoods=nbs), None),
            "Base + full degree-2 polynomial": (Xb, poly)}
    for name, (X, pre) in sets.items():
        n_feat = int(poly().fit(X.iloc[idx_tr]).transform(X.iloc[:1]).shape[1]) if pre else int(X.shape[1])
        for mn, mk in (("Lasso", lasso), ("GradientBoosting", gbr)):
            steps = ([pre()] if pre else []) + [StandardScaler(), mk()]
            m = fit_eval(make_pipeline(*steps), *split(X))
            res["interactions"].append(dict(feature_set=name, model=mn, n_features=n_feat, **m))
            print("inter", name, mn, round(m["rmse"]))

    # 3) Photo gain under both linkage modes + 4) embedded selection
    res["photo"], res["selection"] = [], {}
    for mode in ("random", "aligned"):
        d = link_photos(base_df, imgs, mode)
        Xw = matrix(d, photo=True, inter=True, neighborhoods=nbs)
        Xo = matrix(d, photo=False, inter=True, neighborhoods=nbs)
        for mn, mk in (("Lasso", lasso), ("GradientBoosting", gbr)):
            mo = fit_eval(make_pipeline(StandardScaler(), mk()), *split(Xo))
            mw = fit_eval(make_pipeline(StandardScaler(), mk()), *split(Xw))
            res["photo"].append(dict(linkage=mode, model=mn, without=mo, with_photo=mw,
                                     gain_rmse=mo["rmse"] - mw["rmse"], gain_r2=mw["r2"] - mo["r2"],
                                     gain_mae=mo["mae"] - mw["mae"]))
            print("photo", mode, mn, round(mo["rmse"]), round(mw["rmse"]))
        Xtr, ytr, _, _ = split(Xw)
        sc = StandardScaler().fit(Xtr)
        Z = sc.transform(Xtr)
        las = lasso().fit(Z, ytr)
        en = ElasticNetCV(l1_ratio=[0.2, 0.5, 0.8], cv=KF, max_iter=20000, alphas=40).fit(Z, ytr)
        rf = RandomForestRegressor(300, n_jobs=-1, random_state=C.SEED).fit(Xtr, ytr)
        cols = list(Xw.columns)
        photo_cols = [c for c in cols if c in C.PHOTO_FEATURES or c in ("area_x_extbright", "qual_x_intclutter")]
        coef = dict(zip(cols, las.coef_))
        encoef = dict(zip(cols, en.coef_))
        imp = dict(zip(cols, rf.feature_importances_))
        res["selection"][mode] = dict(
            lasso_alpha=float(las.alpha_), enet_alpha=float(en.alpha_), enet_l1_ratio=float(en.l1_ratio_),
            n_features=len(cols), lasso_nonzero=int(np.sum(las.coef_ != 0)), enet_nonzero=int(np.sum(en.coef_ != 0)),
            photo=[dict(feature=c, lasso=float(coef[c]), enet=float(encoef[c]), rf_importance=float(imp[c]),
                        zeroed=bool(coef[c] == 0)) for c in photo_cols],
            top_lasso=sorted(([c, float(v)] for c, v in coef.items() if v != 0), key=lambda t: -abs(t[1]))[:15],
            top_rf=sorted(([c, float(v)] for c, v in imp.items()), key=lambda t: -t[1])[:15],
        )
        # 5) Tabular + only the photo features Lasso kept (non-zero coefficient)
        kept = [c for c in photo_cols if coef[c] != 0]
        Xs = Xw[[c for c in cols if c not in photo_cols or c in kept]]
        for mn, mk in (("Lasso", lasso), ("GradientBoosting", gbr)):
            ms = fit_eval(make_pipeline(StandardScaler(), mk()), *split(Xs))
            res.setdefault("photo_selected", []).append(dict(linkage=mode, model=mn, kept=kept, n_features=int(Xs.shape[1]), **ms))
            print("photo-selected", mode, mn, len(kept), round(ms["rmse"]))
        # 6) Multi-photo aggregation: 3 photos per view per house, mean vs max
        for how in ("mean", "max"):
            Xm = matrix(link_photos(base_df, imgs, mode, n_photos=3, how=how), photo=True, inter=True, neighborhoods=nbs)
            mm = fit_eval(make_pipeline(StandardScaler(), gbr()), *split(Xm))
            res.setdefault("photo_multi", []).append(dict(linkage=mode, model="GradientBoosting", n_photos=3, agg=how, **mm))
            print("photo-multi", mode, how, round(mm["rmse"]))
    return res, nbs


def train_deploy(base_df, imgs, nbs):
    """Deployed models: tabular-only and tabular+photo. The photo model is trained under the *aligned* linkage
    (simulated portal where better homes have better-looking photos) so the estimator responds to photo quality.
    This is a demo assumption: the evaluation (tabular_experiments) shows photos add no real accuracy."""
    y = np.log1p(base_df["SalePrice"].values)
    d = link_photos(base_df, imgs, "aligned")
    out = {}
    for name, photo in (("base", False), ("photo", True)):
        X = matrix(d, photo=photo, inter=True, neighborhoods=nbs)
        model = make_pipeline(StandardScaler(), gbr()).fit(X, y)
        joblib.dump({"model": model, "columns": list(X.columns), "photo": photo}, C.ART_DIR / f"model_{name}.joblib")
        out[name] = list(X.columns)
    defaults = base_df[C.NUM_FEATURES].median().to_dict()
    return dict(defaults=defaults, neighborhoods=nbs,
                photo_defaults=d[C.PHOTO_FEATURES].median().to_dict(), photo_linkage="aligned")


def log_mlflow(results):
    """Track every experiment as an MLflow run (skipped if mlflow is not installed). View: mlflow ui"""
    try:
        import mlflow
    except ImportError:
        print("mlflow not installed - skipping experiment tracking"); return
    mlflow.set_tracking_uri(C.MLFLOW_URI)
    mlflow.set_experiment("photo-aware-price")
    tab = results["tabular"]
    runs = [(f"scaling/{r['model']}/{r['scaler']}", dict(model=r["model"], scaler=r["scaler"]), r) for r in tab["scaling"]]
    runs += [(f"interactions/{r['feature_set']}/{r['model']}", dict(feature_set=r["feature_set"], model=r["model"]), r)
             for r in tab["interactions"]]
    for r in tab["photo"]:
        for k in ("without", "with_photo"):
            runs.append((f"photo/{r['linkage']}/{r['model']}/{k}", dict(linkage=r["linkage"], model=r["model"], photo=k), r[k]))
    runs += [(f"photo_selected/{r['linkage']}/{r['model']}", dict(linkage=r["linkage"], model=r["model"], kept=",".join(r["kept"])), r)
             for r in tab["photo_selected"]]
    runs += [(f"photo_multi/{r['linkage']}/{r['agg']}", dict(linkage=r["linkage"], agg=r["agg"], n_photos=3), r)
             for r in tab["photo_multi"]]
    with mlflow.start_run(run_name=f"train-{time.strftime('%Y%m%d-%H%M%S')}"):
        mlflow.log_params(dict(seed=C.SEED, **{f"cv_{k}": v for k, v in results["cv"]["config"].items()}))
        mlflow.log_metrics(dict(cv_knn_test_acc=results["cv"]["best"]["test_acc"],
                                cv_clf_test_acc=results["cv"]["classifier"]["test_acc"],
                                cv_clf_web_cv_acc=results["cv"]["classifier"]["web_cv_acc"] or 0.0))
        for name, params, m in runs:
            with mlflow.start_run(run_name=name, nested=True):
                mlflow.log_params(params)
                mlflow.log_metrics({k: m[k] for k in ("rmse", "mae", "r2", "rmse_log", "cv_rmse_log")})
        for f in ("results.json", "image_features.csv", "model_base.joblib", "model_photo.joblib", "cv_classifier.joblib"):
            mlflow.log_artifact(str(C.ART_DIR / f))
        register_models(mlflow)


def register_models(mlflow):
    """Log the deployed pipelines to the MLflow Model Registry and point the 'champion' alias at the new version."""
    import mlflow.sklearn
    from mlflow.models import infer_signature
    client = mlflow.MlflowClient()
    for k in ("base", "photo"):
        b = joblib.load(C.ART_DIR / f"model_{k}.joblib")
        X = pd.DataFrame([np.zeros(len(b["columns"]))], columns=b["columns"])
        kw = dict(registered_model_name=f"{C.MLFLOW_MODEL}-{k}", signature=infer_signature(X, b["model"].predict(X)),
                  input_example=X)
        import inspect
        if "skops_trusted_types" in inspect.signature(mlflow.sklearn.log_model).parameters:
            kw["skops_trusted_types"] = ["sklearn.tree._tree.Tree"]  # our own GradientBoosting trees
        try:
            info = mlflow.sklearn.log_model(b["model"], name=f"model_{k}", **kw)
        except TypeError:  # mlflow < 2.20 uses artifact_path
            info = mlflow.sklearn.log_model(b["model"], artifact_path=f"model_{k}", **kw)
        except Exception as exc:
            if "serialization" not in str(exc).lower() and "skops" not in str(exc).lower():
                raise
            kw["serialization_format"] = "cloudpickle"
            kw.pop("skops_trusted_types", None)
            try:
                info = mlflow.sklearn.log_model(b["model"], name=f"model_{k}", **kw)
            except TypeError:  # MLflow versions that predate the name parameter
                info = mlflow.sklearn.log_model(b["model"], artifact_path=f"model_{k}", **kw)
        client.set_registered_model_alias(f"{C.MLFLOW_MODEL}-{k}", "champion", info.registered_model_version)
        print("registered", f"{C.MLFLOW_MODEL}-{k}", "v" + str(info.registered_model_version))


def main():
    import sys
    C.ART_DIR.mkdir(exist_ok=True)
    t = time.time()
    imgs = load_images()
    cv = cv_experiments(imgs)
    print("CV best", cv["best"], "classifier", cv["classifier"])
    res_path = C.ART_DIR / "results.json"
    if "--cv-only" in sys.argv and res_path.exists():  # refresh only the vision artifacts
        results = json.loads(res_path.read_text())
        results["cv"] = cv
        res_path.write_text(json.dumps(results, indent=2, default=float))
        print("cv-only done in", round(time.time() - t, 1), "s")
        return
    df = load_ames()
    tab, nbs = tabular_experiments(df, imgs)
    meta = train_deploy(df, imgs, nbs)
    results = dict(cv=cv, tabular=tab, meta=meta, runtime_s=round(time.time() - t, 1), seed=C.SEED)
    (C.ART_DIR / "results.json").write_text(json.dumps(results, indent=2, default=float))
    try:
        log_mlflow(results)
    except Exception as e:  # tracking must never break training/deploy
        print("mlflow logging failed:", e)
    print("done in", results["runtime_s"], "s")


if __name__ == "__main__":
    main()
