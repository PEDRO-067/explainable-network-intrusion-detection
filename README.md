# Explainable Network Intrusion Detection with UNSW-NB15

This study was developed as part of an undergraduate research project. It compares two scikit-learn histogram gradient boosting classifiers (HGBC) for binary intrusion detection on UNSW-NB15. The first uses all 57 features. The second uses 15 features selected by combining explainable AI (XAI) methods. We use SHAP to examine which features drive the reduced model's predictions.

## Dataset

Nour Moustafa and Jill Slay introduced UNSW-NB15 in 2015. [Original dataset paper](https://doi.org/10.1109/MilCIS.2015.7348942)

The four CSV files used in this study contain 49 columns, including `Label`, the binary target for normal and attack traffic. The notebooks load 2,540,047 rows. [Data preparation notebook](notebooks/01_eda_unsw_nb15.ipynb) · [UNSW dataset page](https://research.unsw.edu.au/projects/unsw-nb15-dataset)

## Experimental workflow

| Step | Notebook | What it does |
| --- | --- | --- |
| 1 | [Data preparation and exploration](notebooks/01_eda_unsw_nb15.ipynb) | Handles missing values, creates derived features, and prepares a stratified train/test split. |
| 2 | [Full-feature model](notebooks/02_model_training.ipynb) | Tunes the 57-feature HGBC with a randomized search, applies five-fold stratified cross-validation, and evaluates it on the test set. |
| 3 | [Feature selection](notebooks/03_feature_selection_xai.ipynb) | Ranks features with SHAP, Leave-One-Covariate-Out (LOCO), and permutation feature importance (PFI). Positional voting combines the rankings to select 15 features. |
| 4 | [Reduced model and explanations](notebooks/04_final_model.ipynb) | Evaluates the 15-feature HGBC and computes global and local SHAP explanations. |

## Methodological contributions

### Ensemble XAI feature selection

We adapted the ensemble approach of Bibers and Abdallah to combine feature rankings from SHAP, LOCO, and PFI. All three rankings use data drawn from the training set. LOCO and PFI measure changes in macro F1 so that the minority attack class carries the same weight as the normal class. Each method awards 57 points to its top-ranked feature, down to one point for last place. We add the points across rankings and retrain the HGBC using the 15 features with the highest totals. [Bibers and Abdallah (2025)](https://doi.org/10.1109/ICMI65310.2025.11141068) · [Ranking implementation](src/feature_selection.py)

### SHAP explanations on the original feature scale

We compute SHAP values on the same preprocessed inputs the model uses. For the waterfall plot, we undo standardization with the fitted `StandardScaler` and reverse the log transform where it was applied. This lets the reader see how much each feature moved the model's score alongside the feature value in its original units. [Do et al. (2025)](https://doi.org/10.1109/RIVF68649.2025.11365034) · [Waterfall implementation](src/xai.py)

## How to run

Place `UNSW-NB15_1.csv` through `UNSW-NB15_4.csv` and `UNSW-NB15_features.csv` in `data/UNSW_NB15/raw/`. [UNSW-NB15 dataset download](https://research.unsw.edu.au/projects/unsw-nb15-dataset)

From the repository root, run these commands in a Python 3.11 virtual environment.

```sh
python -m pip install -r requirements.txt
cd notebooks
python -m jupyterlab
```

In JupyterLab, select the Python kernel from that environment and run notebooks 01 through 04 in order.

## Results

### Model performance

We evaluated both models on the same held-out test set of 508,010 flows, including 443,753 normal flows and 64,257 attacks. The tables use the values saved in the notebooks. [57-feature model](notebooks/02_model_training.ipynb) · [15-feature model](notebooks/04_final_model.ipynb)

| Test metric | HGBC with 57 features | HGBC with 15 features |
| --- | ---: | ---: |
| Accuracy | 99.0358% | 98.9837% |
| Weighted precision | 99.0976% | 99.0535% |
| Macro precision | 96.5392% | 96.3485% |
| Weighted recall | 99.0358% | 98.9837% |
| Macro recall | 99.3430% | 99.3291% |
| Weighted F1 | 99.0499% | 98.9995% |
| Macro F1 | 97.8826% | 97.7725% |
| Attack precision | 93.1144% | 92.7276% |
| Attack recall | 99.7541% | 99.7915% |

| Test set outcome | HGBC with 57 features | HGBC with 15 features |
| --- | ---: | ---: |
| True negatives | 439,013 | 438,724 |
| False positives | 4,740 | 5,029 |
| False negatives | 158 | 134 |
| True positives | 64,099 | 64,123 |

The 15-feature model missed 24 fewer attacks and raised 289 more false alarms, a 6.1% increase in false positives. Macro F1 fell by 0.11 percentage points. In this comparison, we give more weight to missed attacks and still take the additional false alarms into account.

### Feature importance and explanations

#### Global feature ranking

For the 57-feature model, each method put a different feature first. SHAP chose `sttl`, LOCO chose `dsport`, and PFI chose `ct_state_ttl`. After voting, the top three were `ct_state_ttl`, `dsport`, and `sttl`, in that order. LOCO placed `ct_flw_http_mthd` third. It ranked lower with SHAP and PFI and fell outside the final selection. [Feature selection notebook](notebooks/03_feature_selection_xai.ipynb)

The selected features describe several aspects of network traffic. They include routing and service indicators such as `sttl` and `dsport`, counts of recent connections such as `ct_dst_sport_ltm` and `ct_dst_src_ltm`, and derived features that describe how a flow behaves. This suggests the model may use both the properties of a flow and patterns of repeated connections.

#### Global SHAP for the reduced model

For the 15-feature model, `sttl` had the highest mean absolute SHAP value on the held-out test set, followed by `ct_state_ttl`. Both stood out from `dsport`, which ranked third. [Global SHAP results in notebook 04](notebooks/04_final_model.ipynb)

![Global SHAP importance for the 15-feature HGBC, with sttl and ct_state_ttl ranked highest](docs/shap-global-reduced.png)

#### Distribution of `sttl` by traffic class

The table shows source Time to Live (`sttl`) values in the full UNSW-NB15 dataset before the train/test split. Percentages are calculated within each traffic class. [TTL distributions in notebook 01](notebooks/01_eda_unsw_nb15.ipynb)

| `sttl` | Normal flows | Share of normal flows | Attack flows | Share of attack flows |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 10,073 | 0.45% | 375 | 0.12% |
| 1 | 4,520 | 0.20% | 0 | 0.00% |
| 29 | 2,736 | 0.12% | 0 | 0.00% |
| 30 | 225 | 0.01% | 0 | 0.00% |
| 31 | 1,940,700 | 87.47% | 0 | 0.00% |
| 32 | 1,602 | 0.07% | 0 | 0.00% |
| 60 | 214,255 | 9.66% | 0 | 0.00% |
| 62 | 7,260 | 0.33% | 22,703 | 7.07% |
| 63 | 525 | 0.02% | 1 | &lt;0.01% |
| 64 | 3,625 | 0.16% | 0 | 0.00% |
| 252 | 84 | &lt;0.01% | 0 | 0.00% |
| 254 | 33,120 | 1.49% | 298,168 | 92.81% |
| 255 | 39 | &lt;0.01% | 36 | 0.01% |

Most normal flows had `sttl = 31` (87.47%), a value seen only in normal traffic in these files. The most common value among attacks was `254`, which appeared in 92.81% of attack flows and 1.49% of normal flows. The second most common values were `60` for normal traffic (9.66%) and `62` for attacks (7.07%).

#### Local SHAP explanation

The 15-feature model correctly identified test flow `409987` as an attack. Its `sttl` value of `254` made the largest contribution to the attack score (+10.65), followed by `ct_state_ttl` (+5.41). [Local explanation in notebook 04](notebooks/04_final_model.ipynb)

![SHAP waterfall for test flow 409987, showing sttl and ct_state_ttl as the largest contributions toward the attack prediction](docs/shap-waterfall.png)

#### `sttl` and network topology

The influence of `sttl` may be related to how UNSW-NB15 was generated in the lab. One possibility is that IXIA generated attack traffic with standardized initial Time to Live (TTL) values and that packets followed similar routes to the capture point. Since TTL decreases at each router hop, packets that crossed roughly the same number of routers would tend to have similar `sttl` values when captured. This could explain why so many attack flows had `sttl = 254`.

On other networks, packets can take different routes and pass through different numbers of routers, producing a wider range of TTL values. The influence of `sttl` may therefore reflect a shortcut tied to the lab setup.

![UNSW-NB15 testbed topology showing the IXIA traffic generator and packet capture at router 1](docs/unsw-nb15-topology.png)

*UNSW-NB15 laboratory testbed.* [Adapted from Moustafa and Slay (2015)](https://doi.org/10.1109/MilCIS.2015.7348942)

## Conclusions

The HGBC retained similar test performance after feature selection reduced the input from 57 to 15 features. The aggregate metrics fell by less than 0.2 percentage points. We focused on macro F1 and macro recall because both give equal weight to normal traffic and attacks. Class weights and stratification helped account for the class imbalance during training and evaluation.

The SHAP analyses helped us see what drove the classifier's decisions. In particular, the influence of `sttl` raised the possibility of a shortcut tied to the capture environment. That is why explainability matters in intrusion detection. Strong test scores are easier to interpret when we can also examine how the model reached them.

Our evaluation used a held-out split of UNSW-NB15. Cross-dataset validation would help establish how well the model transfers to other network topologies and whether the same pattern appears there. Another direction is to use HGBC's native categorical support to include protocols, connection states, and services without expanding the feature space through one-hot encoding.
