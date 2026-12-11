# Screening pipeline (the paper's method)

Protocol of the screening pipeline described in Sections 3.1 and 3.2 of the
paper, whose results are reported in Table 3. The scripts that implement this
protocol are added to this folder together with the ten-seed run.

## Protocol

- **Features.** 24 attributes computed from the URL string alone: length, character counts (digits, letters, special characters), dot, hyphen, slash and underscore counts, host length, path length, subdomain depth, presence of an IPv4 host, HTTPS scheme, and `www` prefix. No page content, no external lookup and no similarity index is used, so the detector can score a URL before it is opened.
- **Feature selection.** A LightGBM model is trained on the training partition, SHAP values are computed on a random sample of 800 training URLs, and the 20 features with the highest mean absolute SHAP value are kept. The test partition is never used for selection.
- **Classifier.** LightGBM with fixed hyperparameters: 31 leaves, 160 trees, learning rate 0.07.
- **Split.** Stratified 70/15/15 over the 235,795 PhiUSIIL URLs, repeated over ten random seeds, with every model evaluated on the same split for a given seed.
- **Metrics.** Accuracy, precision, recall and F1 on the test partition, reported as mean ± standard deviation across the ten seeds.

## Inputs

`PhiUSIIL_Phishing_URL_Dataset.csv` from the repository root, fetched by
`python get_data.py`. The dependencies are pinned in
`requirements-pipeline.txt`.
