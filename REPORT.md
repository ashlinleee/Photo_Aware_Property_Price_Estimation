# Photo-Aware Property Price Estimation — Integrated Report
*Feature Engineering & MLOps × Applied Data Science & Emerging Technologies, Case Study 6*

## 1. Problem and approach
A property portal wants to know whether photo-derived scores add measurable value to a tabular price model, or only add cost and noise. We test this with Ames Housing (2,930 sales; 2,925 after removing the five houses over 4,000 sq ft, as De Cock recommends) and 155 listing photos labelled interior/exterior (108 train / 32 valid / 15 test). The target is log(SalePrice). All metrics are reported in dollars on an 80/20 holdout (585 houses), plus 5-fold CV RMSE on log-price. Everything uses seed 42, and `python -m app.train` reproduces every number in about 3 minutes.

**Data constraint, stated up front.** The photos are not photos of the Ames houses. To test the question honestly, each house gets one exterior and one interior photo under two seeded linkages:
- **Random:** each photo is drawn independently of the house. Any "gain" here is spurious, so this measures how well the pipeline resists noise.
- **Aligned:** photos are rank-matched on an appeal score (brightness + colourfulness + sharpness − clutter) to a noisy latent of Overall Qual/Cond. This simulates a portal where better homes are photographed better.

## 2. Computer vision pipeline (CO: image representation)
**Representation.** Each image is resized to 256×256 and converted to RGB, HSV and greyscale. HSV is the main space because it separates luminance (V) from chroma (H, S). Brightness is therefore just mean V and is not mixed up with colour. Greyscale is used for the edge-based scores.

**Photo scores.**
- Brightness: mean V
- Edge density: Canny edge fraction after a Gaussian blur
- Clutter: share of 16×16 blocks whose edge density is above 8%, which captures spread-out visual busyness
- Colourfulness: Hasler–Süsstrunk metric
- Sharpness: log variance of the Laplacian

Interiors are brighter (0.64 vs 0.50) and much less cluttered (0.28 vs 0.45) than exteriors, which is plausible.

**Descriptor → similarity → label.** The descriptor is a 128-bin colour histogram plus an optional 25-dimensional gradient-texture vector (a 9-bin orientation histogram and a 4×4 spatial magnitude grid). Images are compared with cosine, χ², Euclidean or histogram-intersection similarity and labelled by 5-NN voting. We searched 24 configurations (3 spaces × texture on/off × 4 metrics). Each was selected by validation accuracy, with leave-one-out accuracy on train+valid as the tie-break, so the test split was never touched. The winner was **HSV + texture + intersection**: 100% LOO accuracy and **100% test accuracy** (5/5 exterior, 10/10 interior). **Generalisation and rejection.** k-NN is perfect in-domain but failed on two real Indian OLX listing photos (a bathroom and a bedroom), labelling one of them "exterior". The final label model is therefore a logistic regression on descriptor + photo scores + scene cues (sky share in the top third, vegetation share). It scores 99.3% LOO and 93% test (14/15), and it labels both OLX photos correctly as interior, though with modest confidence (73%, 61%). k-NN is kept for similarity search. Uploads are rejected when they fail any of three checks: the best-match similarity is lower than any index photo's best match; a photo score falls outside the training range ±10%; or classifier confidence is below 60%. This rejects noise, text screenshots and blank images, and accepts all 17 real photos tested. Greyscale alone was clearly worst (81–86% LOO). Colour carries most of the interior/exterior signal (sky, foliage versus warm indoor tones), and texture recovers part of what greyscale loses (93–94%). That evidence supports choosing HSV.

## 3. Feature engineering
**Base features.** 15 numeric features (living area, quality, condition, years, basement, garage, baths, rooms, fireplaces, lot, and ordinal-encoded kitchen and exterior quality) plus one-hot neighbourhood: 43 columns in total.

**Scaling (holdout RMSE).**
| Model | None | Standard | MinMax | Robust |
|---|---|---|---|---|
| Lasso | 32,578 | 22,916 | 22,781 | 22,911 |
| KNN | 41,454 | 28,404 | 28,748 | 25,752 |
| Ridge | 22,956 | 22,929 | 22,845 | 22,950 |
| Random Forest | 23,433 | 23,446 | 23,445 | 23,419 |

Scaling matters a great deal for penalised and distance-based models. Unscaled Lasso penalises coefficients on wildly different scales. Unscaled KNN distance is dominated by Lot Area. Robust scaling suits KNN best because Lot Area and basement areas are heavy-tailed. Trees are scale-invariant, as theory predicts. StandardScaler is used everywhere else because it is the natural space for L1/L2 penalties, and the scaled options are within 1% of each other for linear models.

**Interactions and polynomials.**
| Feature set | Lasso RMSE | GBR RMSE | GBR R² |
|---|---|---|---|
| Base | 22,916 | 21,335 | 0.936 |
| + hand-crafted (area×qual, area×cond, qual×age, bsmt×qual) | 22,942 | **21,121** | **0.937** |
| + full degree-2 polynomial (135 numeric terms) | 23,072 | 21,470 | 0.935 |

**Do interaction terms like area × condition help?** Only marginally and inconsistently. The hand-crafted terms cut GBR holdout RMSE by about $210 (1%), but Lasso RMSE did not move, and 5-fold CV log-RMSE got slightly worse for both models. The full polynomial was the best Lasso model on CV (0.1334 vs 0.1345), but it was worse on holdout and tripled the feature count. Log-price already turns multiplicative effects (area × quality) into additive ones, so a linear model in log space gets most of the interaction for free. The deployed model keeps the hand-crafted terms because they are cheap and interpretable and are the best holdout configuration.

## 4. Feature set with vs without photo scores (evaluation)
| Linkage | Model | RMSE w/o | RMSE with | Δ RMSE (gain) | Δ MAE | Δ R² |
|---|---|---|---|---|---|---|
| Random | Lasso | 22,942 | 22,882 | +59 | −11 | +0.0004 |
| Random | GBR | 21,121 | 21,811 | −690 | −638 | −0.0042 |
| Aligned | Lasso | 22,942 | 23,003 | −61 | −18 | −0.0004 |
| Aligned | GBR | 21,121 | 22,247 | −1,126 | −446 | −0.0069 |

Positive Δ RMSE means the photo features helped. **Photo scores give no meaningful gain under either linkage.** Lasso's +$59 under random linkage is about 0.3%, well within split noise (CV log-RMSE 0.1351 → 0.1350), and MAE actually got worse. Gradient boosting got clearly *worse* ($690–$1,126). It has the flexibility to fit noise in 12 extra columns, while L1 shrinkage protects Lasso.

The aligned result is the more interesting one. Even when photo appeal is correlated with quality, the photos add nothing, because the signal they carry is already in *Overall Qual*. Photos would only pay for themselves if they captured information that the tabular record misses (staging, renovation finish, views), and this dataset cannot show that.

**Trade-off.** Computing photo scores costs about 20 ms of CPU per image and adds an upload/storage dependency and a new failure mode (bad or missing photos), all for no accuracy gain. Recommendation: do not put photo scores into the production price model yet. Keep them for photo-quality feedback and listing classification, where the CV pipeline is clearly useful.

## 5. Lasso selection report
LassoCV (5-fold, α = 1.37×10⁻³) kept 43 of 59 features under random linkage and 40 of 59 under aligned linkage.

| | Zeroed by Lasso | Survived (tiny coefficients, |β| ≤ 0.003) |
|---|---|---|
| Random | ext_brightness, ext_edge_density, ext_clutter, int_edge_density, int_clutter, int_colorfulness, int_sharpness | ext_colorfulness, ext_sharpness, int_brightness, area×ext_brightness, qual×int_clutter |
| Aligned | ext_brightness, ext_edge_density, ext_clutter, int_brightness, int_edge_density, int_clutter, int_sharpness, area×ext_brightness, qual×int_clutter | ext_colorfulness, ext_sharpness, int_colorfulness |

**Which photo features does Lasso zero out?** Under both linkages it consistently zeroes brightness, edge density and clutter, for both views. Survivors have coefficients 30–40× smaller than the top tabular terms (Gr Liv Area 0.11, Overall Qual 0.09, Year Built 0.09). ElasticNet (l1_ratio chosen by CV) gives the same picture. In Random Forest importances, every photo feature is below 0.01, compared with the leading structural features. The few survivors change between linkages, which marks them as noise-fitting rather than stable signal. Three independent embedded methods agree, so the evidence is consistent.

## 6. MLOps and deployment
- **Reproducibility:** fixed seed; one command (`python -m app.train`) writes `results.json`, two model bundles and the CV index; versions are pinned in `requirements.txt`.
- **Serving:** FastAPI with `/api/predict` (JSON features plus optional photos, returning both the tabular and photo-model price and the delta), `/api/analyze-photo` (scores, label, nearest neighbours) and `/api/results`, behind a static dashboard.
- **Packaging:** a slim Python 3.11 Dockerfile running as a non-root user, with a health check; it trains inside the image if artifacts are missing. docker-compose is included, as is `render.yaml` for one-click cloud deploy.
- **Quality:** 12 pytest tests cover schema, score ranges, similarity, both endpoints, bad input, out-of-domain rejection and real-world OLX photos; GitHub Actions runs them on every push. Uploads are capped at 8 MB.

## 7. Limitations, deployment constraints, future scope
**Limitations**
1. The photos are not of the Ames houses. The linkage is simulated, so the photo-gain conclusion is about *this setup*, not proof that real photos never help.
2. There are only 155 images and a 15-image test set. 100% CV accuracy has a wide confidence interval (the 95% lower bound is about 78%).
3. Images were pre-stretched to 640×640 by Roboflow, which distorts aspect ratio and edge statistics.
4. Ames is a single US city from 2006–2010, so price levels and neighbourhood effects do not transfer.

**Deployment constraints**
- CPU-only inference; uvicorn runs with 2 workers.
- Uploaded images are not stored.
- Retraining is a batch job, not online.
- The models should be monitored for drift in photo-score distributions; phone cameras and HDR shift brightness.

**Future scope**
- Use real per-listing photo sets with several images per home, aggregated (max/mean).
- Replace hand-crafted scores with CNN/CLIP embeddings reduced by PCA and test them under the same Lasso protocol.
- Use room-type classification for kitchen/bath quality signals.
- Add conformal prediction intervals.
- Track experiments with MLflow and add CI that retrains and runs the tests.

## 8. Viva link between subjects
The CV module turns pixels into scores (representation, colour space, descriptor, similarity). The FE/MLOps module then *judges* those scores with scaling, interactions and embedded selection, and ships the result as a reproducible, containerised service. The main finding is that a feature that is cheap to compute is still not worth deploying unless it adds information the existing features lack, and Lasso, ElasticNet, RF importances and holdout gains all show the photo scores do not.
