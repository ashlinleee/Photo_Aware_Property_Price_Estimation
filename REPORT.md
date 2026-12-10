# Photo-Aware Property Price Estimation — Integrated Report
*Feature Engineering & MLOps × Applied Data Science & Emerging Technologies, Case Study 6*

## 1. Problem and approach
A property portal wants to know whether photo-derived scores add measurable value to a tabular price model, or only add cost and noise. We test this with Ames Housing (2,930 sales; 2,925 after removing the five houses over 4,000 sq ft, as De Cock recommends) and 155 listing photos labelled interior/exterior (108 train / 32 valid / 15 test). The target is log(SalePrice). All metrics are reported in dollars on an 80/20 holdout (585 houses), plus 5-fold CV RMSE on log-price. Everything uses seed 42, and `python -m app.train` reproduces every number in about 3 minutes.

**Data constraint, stated up front.** The photos are not photos of the Ames houses. To test the question honestly, each house gets one exterior and one interior photo under two seeded linkages:
- **Random:** each photo is drawn independently of the house. Any "gain" here is spurious, so this measures how well the pipeline resists noise.
- **Aligned:** photos are rank-matched on an appeal score (brightness + colourfulness + sharpness − clutter) to a noisy latent of Overall Qual/Cond. This simulates a portal where better homes are photographed better.

## 2. Computer vision pipeline (CO: image representation)
**Representation.** Each image is resized to 256×256 and converted to RGB, HSV and greyscale. HSV is the main space because it separates luminance (V) from chroma (H, S). Brightness is therefore just mean V and is not mixed up with colour. Greyscale is used for the edge-based scores.

**Photo scores (7 per image).**
- Brightness: mean V
- Contrast: RMS contrast (greyscale standard deviation / 255)
- Edge density: Canny edge fraction after a Gaussian blur
- Clutter: share of 16×16 blocks whose edge density is above 8%, which captures spread-out visual busyness
- Colourfulness: Hasler–Süsstrunk metric
- Sharpness: log variance of the Laplacian
- LBP entropy: normalised entropy of the rotation-invariant uniform LBP histogram (8 neighbours, radius 1)

Interiors are brighter (0.64 vs 0.50) and much less cluttered (0.28 vs 0.45) than exteriors, which is plausible. Contrast (0.16 vs 0.17) and LBP entropy (0.93 vs 0.93) barely separate the classes.

**Descriptor → similarity → label.** The descriptor is a 128-bin colour histogram plus an optional 35-dimensional texture vector (a 9-bin gradient-orientation histogram, a 4×4 spatial magnitude grid and a 10-bin LBP histogram). Images are compared with cosine, χ², Euclidean or histogram-intersection similarity and labelled by 5-NN voting. We searched 24 configurations (3 spaces × texture on/off × 4 metrics). Each was ranked by validation accuracy, with leave-one-out (LOO) accuracy on train+valid as the tie-break, so the test split was never touched.

**Winner: HSV + texture + cosine** (as saved in `artifacts/results.json`): 100% validation, 100% LOO and **100% test accuracy** (5/5 exterior, 10/10 interior). This is a genuine three-way tie: HSV + texture with χ² or histogram intersection scores the same 100%/100%. The code keeps the first configuration evaluated among equals, which is cosine. Earlier drafts named intersection; the metrics are interchangeable on this data, and the saved result is the reference.

**Generalisation and rejection.** k-NN is perfect in-domain but generalises badly: on 71 real-world web photos (dataset/web_photos: Wikimedia Commons houses and rooms, two OLX listings and two exteriors from live-app testing) the earlier logistic classifier recognised only 27% of exteriors. The final label model is an **Extra Trees classifier on scene-layout features**: for each cell of a 3×3 grid, hue × saturation, saturation, brightness mean and spread, edge density, and blue-sky, white and vegetation shares; sky connected to the top edge of the frame; gradient-orientation histograms of the top and bottom halves; and a 10-bin LBP histogram. It is trained on train + valid + web photos (211 images) with flip, crop and colour-jitter augmentation. It scores 96% in 5-fold cross-validation, **87% on held-out web photos** (exteriors 84%, interiors 93%) and 100% on the Roboflow test split (5/5 exterior, 10/10 interior). k-NN is kept for similarity search. Uploads are rejected only when they are clearly not photographs: almost uniform (contrast < 0.03 or sharpness < 2.5), pixel noise (sharpness > 9.0) or text/graphics (LBP entropy < 0.60); these cut-offs sit outside the range of every real web photo. Low similarity to the training photos and low classifier confidence are reported as warnings, not rejections, and in the price estimator the slot the user chose (exterior/interior) always wins; a disagreeing classifier only warns. Greyscale alone was clearly worst for k-NN (81–86% LOO). Colour carries most of the interior/exterior signal (sky, foliage versus warm indoor tones), and texture recovers most of what greyscale loses (96–99% LOO). That evidence supports choosing HSV.

## 3. Feature engineering
**Base features.** 15 numeric features (living area, quality, condition, years, basement, garage, baths, rooms, fireplaces, lot, and ordinal-encoded kitchen and exterior quality) plus one-hot neighbourhood: 43 columns in total.

**Scaling (holdout RMSE).**
| Model | None | Standard | MinMax | Robust |
|---|---|---|---|---|
| Lasso | 32,578 | 22,916 | 22,781 | 22,911 |
| KNN | 41,454 | 28,404 | 28,747 | 25,753 |
| Ridge | 22,950 | 22,929 | 22,845 | 22,950 |
| Random Forest | 23,509 | 23,513 | 23,537 | 23,489 |

Scaling matters a great deal for penalised and distance-based models. Unscaled Lasso penalises coefficients on wildly different scales. Unscaled KNN distance is dominated by Lot Area. Robust scaling suits KNN best because Lot Area and basement areas are heavy-tailed. Trees are scale-invariant, as theory predicts (all four within $49). Random Forest and KNN results move by a few dollars between scikit-learn versions, so `requirements.txt` pins scikit-learn 1.10; the figures here are from the committed `artifacts/results.json`. StandardScaler is used everywhere else because it is the natural space for L1/L2 penalties, and the scaled options are within 1% of each other for linear models. Every scaler is fitted inside the model pipeline, on training data only.

**Interactions and polynomials.**
| Feature set | Columns | Lasso RMSE | GBR RMSE | GBR R² |
|---|---|---|---|---|
| Base | 43 | **22,916** | 21,166 | 0.9370 |
| + hand-crafted (area×qual, area×cond, qual×age, bsmt×qual) | 47 | 22,942 | **21,121** | **0.9373** |
| + full degree-2 polynomial (135 numeric terms) | 163 | 23,090 | 21,616 | 0.9343 |

**Leakage fix.** The polynomial set was previously built by fitting `StandardScaler` and `PolynomialFeatures` on all 2,925 rows before the split, which leaked holdout statistics into training. Both are now fitted inside the pipeline (a `ColumnTransformer`) on the training fold only. Holdout RMSE moved from 23,072 to 23,090 for Lasso and from 21,436 to 21,616 for GBR. The base and hand-crafted rows were unaffected.

**Do interaction terms like area × condition help?** Only marginally and inconsistently. The hand-crafted terms give GBR a holdout RMSE gain of +$45 (0.2%), but Lasso RMSE got slightly worse (+$26), and 5-fold CV log-RMSE got slightly worse for both models (Lasso 0.1345 → 0.1351; GBR 0.1357 → 0.1372). The full polynomial was the best Lasso model on CV (0.1334), but it was the worst on holdout for both models and nearly quadrupled the feature count. Log-price already turns multiplicative effects (area × quality) into additive ones, so a linear model in log space gets most of the interaction for free. The deployed model keeps the hand-crafted terms because they are cheap, interpretable and give the best GBR holdout result.

## 4. Feature set with vs without photo scores (evaluation)
**Sign convention (used throughout this report and the slides):** every *gain* is the improvement from adding photo features, so **positive = photos helped, negative = photos hurt**, for every metric:
Gain RMSE = RMSE_without − RMSE_with · Gain MAE = MAE_without − MAE_with · Gain R² = R²_with − R²_without.

| Linkage | Model | RMSE w/o | RMSE with | Gain RMSE | Gain MAE | Gain R² |
|---|---|---|---|---|---|---|
| Random | Lasso | 22,942 | 22,865 | +$77 | −$30 | +0.0005 |
| Random | GBR | 21,121 | 21,831 | −$711 | −$506 | −0.0043 |
| Aligned | Lasso | 22,942 | 22,941 | +$1 | −$6 | +0.0000 |
| Aligned | GBR | 21,121 | 21,753 | −$632 | −$292 | −0.0038 |

Both arms use the hand-crafted interaction set; "with" adds 14 photo scores (7 per view) and 2 photo interactions (63 columns in total).

**Photo scores give no meaningful gain under either linkage.** Lasso's +$77 under random linkage is about 0.3%, well within split noise (CV log-RMSE 0.1351 → 0.1352), and MAE got worse. Gradient boosting got clearly *worse* (−$632 to −$711). It has the flexibility to fit noise in 16 extra columns, while L1 shrinkage protects Lasso.

**Follow-up experiments (GBR holdout RMSE; tabular-only = 21,121).**
| Setup | Random | Aligned |
|---|---|---|
| + only Lasso-selected photo features (6 random / 5 aligned) | 21,578 | 21,757 |
| + 3 photos per view, mean-aggregated | 22,335 | 21,277 |
| + 3 photos per view, max-aggregated | 22,391 | 21,425 |

Keeping only the features Lasso selected, or averaging several photos, reduces the damage, but no setup beats tabular-only.

The aligned result is the more interesting one. Even when photo appeal is correlated with quality, the photos add nothing, because the signal they carry is already in *Overall Qual*. Photos would only pay for themselves if they captured information that the tabular record misses (staging, renovation finish, views), and this dataset cannot show that.

**Trade-off.** Computing photo scores costs about 20 ms of CPU per image and adds an upload/storage dependency and a new failure mode (bad or missing photos), all for no accuracy gain. Recommendation: do not put photo scores into the production price model yet. Keep them for photo-quality feedback and listing classification, where the CV pipeline is clearly useful.

## 5. Lasso selection report
LassoCV (5-fold, α = 1.54×10⁻³) kept **42 of 63** features under random linkage and **41 of 63** under aligned linkage. ElasticNetCV (α = 6.95×10⁻³, l1_ratio = 0.2) kept the same counts (42 and 41).

| | Zeroed by Lasso | Survived (coefficient β) |
|---|---|---|
| Random (10 zeroed, 6 kept) | ext_brightness, ext_edge_density, ext_clutter, ext_contrast, int_edge_density, int_clutter, int_colorfulness, int_sharpness, int_contrast, int_lbp_entropy | qual×int_clutter (+0.0026), ext_sharpness (+0.0021), ext_lbp_entropy (−0.0014), area×ext_brightness (+0.0008), ext_colorfulness (−0.0002), int_brightness (−0.0001) |
| Aligned (11 zeroed, 5 kept) | ext_brightness, ext_edge_density, ext_clutter, ext_contrast, ext_lbp_entropy, int_brightness, int_edge_density, int_clutter, int_sharpness, area×ext_brightness, qual×int_clutter | ext_sharpness (+0.0031), int_lbp_entropy (−0.0019), int_colorfulness (−0.0017), int_contrast (+0.0001), ext_colorfulness (−0.00003) |

**Which photo features does Lasso zero out?** Under both linkages it zeroes exterior brightness, edge density, clutter and contrast, plus interior edge density, clutter and sharpness. The largest surviving photo coefficient (|β| = 0.0031) is about 35× smaller than the top tabular terms (Gr Liv Area 0.108, Overall Qual 0.092, Year Built 0.091). ElasticNet gives the same picture. In Random Forest importances every photo feature is below 0.01, far behind the structural features. The survivors change between linkages, which marks them as noise-fitting rather than stable signal. Three independent embedded methods agree.

## 6. MLOps and deployment
- **Reproducibility:** fixed seed; one command (`python -m app.train`) writes `results.json`, `image_features.csv`, two model bundles, the CV classifier and the CV index. DVC (`dvc.yaml`, `dvc.lock`) pins the hashes of the dataset, code and outputs.
- **Experiment tracking:** every run logs its experiments as nested MLflow runs and registers the deployed pipelines in the MLflow Model Registry (`@champion` alias).
- **Serving:** FastAPI with `/api/predict` (JSON features plus optional photos, returning both the tabular and photo-model price and the delta), `/api/analyze-photo` (scores, label, nearest neighbours) and `/api/results`, behind a static dashboard and a Streamlit front end. `MODEL_SOURCE=mlflow` serves the registry models instead of the local files. The deployed photo-aware model is trained under the aligned linkage so the estimator responds to photo quality (it reports the change against typical photos). This is a demo assumption: section 4 shows photos add no real accuracy.
- **Packaging:** a slim Python 3.11 Dockerfile that retrains at build time, runs as a non-root user and has a health check; docker-compose adds an MLflow server.
- **Quality:** 14 pytest tests cover schema, score ranges, similarity, both endpoints, bad input, noise and text rejection, slot handling, and real-world OLX interiors and web exteriors. GitHub Actions retrains, runs the tests, then builds and smoke-tests the Docker image on every push. Uploads are capped at 8 MB.

## 7. Limitations, deployment constraints, future scope
**Limitations**
1. The photos are not of the Ames houses. The linkage is simulated, so the photo-gain conclusion is about *this setup*, not proof that real photos never help.
2. There are only 155 images and a 15-image test set. 100% test accuracy has a wide confidence interval (the 95% lower bound is about 78%).
3. Images were pre-stretched to 640×640 by Roboflow, which distorts aspect ratio and edge statistics.
4. Ames is a single US city from 2006–2010, so price levels and neighbourhood effects do not transfer.

**Deployment constraints**
- CPU-only inference; uvicorn runs with 2 workers.
- Uploaded images are not stored.
- Retraining is a batch job, not online.
- The models should be monitored for drift in photo-score distributions; phone cameras and HDR shift brightness.

**Future scope**
- Use real per-listing photo sets; the max/mean aggregation code is already in place.
- Replace hand-crafted scores with CNN/CLIP embeddings reduced by PCA and test them under the same Lasso protocol.
- Use room-type classification for kitchen/bath quality signals.
- Add conformal prediction intervals.

## 8. Viva link between subjects
The CV module turns pixels into scores (representation, colour space, descriptor, similarity). The FE/MLOps module then *judges* those scores with scaling, interactions and embedded selection, and ships the result as a reproducible, containerised service. The main finding is that a feature that is cheap to compute is still not worth deploying unless it adds information the existing features lack, and Lasso, ElasticNet, RF importances and holdout gains all show the photo scores do not.
