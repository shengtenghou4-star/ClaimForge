# Submission Notes

## Final positioning

The paper is an evaluation-methodology and empirical-audit contribution, not a new fraud-detection architecture. Its strongest claim is that prediction-time feature boundaries and benchmark-generation artifacts can change apparent fraud-ranking performance far more than the choice among competitive tabular models.

## Recommended submission sequence

1. Release a timestamped preprint with the public code branch and immutable experiment artifacts.
2. Submit to a reputable applied machine learning, financial AI, insurance analytics, or model-risk venue whose scope welcomes empirical evaluation and negative benchmark results.
3. Treat a general-methodology venue such as TMLR as a stretch submission unless the final cover letter foregrounds the transferable validation protocol rather than the insurance application alone.

The exact journal template, page limit, author declaration, data statement, and cover-letter language should be adapted only after a venue is selected. No scientific experiment is currently missing for a defensible first submission; access to real carrier data would strengthen a later revision but is not required to release the present work.

## Editorial emphasis

- Lead with the paired `Fault` effect and the sentinel-collapse result.
- Describe the roughly 0.64 AUC results as moderate and reproducible, not weak and not high-performing.
- Emphasize fixed-capacity yield and worst-window instability.
- Keep probability calibration separate from ranking.
- Present economic results as objective trade-offs under assumptions.
- Preserve all evidence-boundary language during shortening.

## Claims that must remain prohibited

- state of the art;
- production-ready carrier model;
- real financial savings or ROI;
- causal effect of investigation;
- formal fairness or legal compliance;
- definitive proof that `Fault` is post-referral leakage;
- external carrier validation from Minitab;
- positive domain transfer from Vehicle Claims after the sentinel audit.

## Venue adaptation

Use `paper/manuscript/main.tex` as the authoritative manuscript and `paper/manuscript/supplement.tex` as online supplementary material. Adapt the document class, bibliography style, declarations, and page limit only after selecting a venue; do not manually retype numerical results.
