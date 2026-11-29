# Reproducible Vehicular Contact-Graph Experiments

Code for processing the accompanying **synthetic vehicular contact-graph dataset** and running:
1. causal link-survival feature extraction,
2. a supervised link-survival predictor,
3. held-out calibration and classification evaluation,
4. bounded contact-aware route-search and hop-count proxy comparisons,
5. ablation runs, summary tables, and figures.

## Important provenance and scope

The accompanying dataset is a **synthetic reconstruction** aligned with the configuration described in the manuscript. It is **not the original unpublished dataset** used to generate the manuscript's previously reported numerical tables. The original trajectory files and full experiment implementation were not supplied. Therefore, this repository is a reproducible re-evaluation on the newly generated dataset; it must not be represented as an exact reproduction of the manuscript's earlier results.

The data model is geometric and kinematic. It does not simulate radio propagation, packet reception, MAC contention, interference, retransmissions, 802.11p/5G, or packet-level delivery. Route outcomes are explicitly reported as **contact-slot route-survival proxies**, not network packet-delivery ratios.

The feature extractor uses information available at the current snapshot only: endpoint positions/velocities and current graph degrees. Future distances are used only to construct the target label and are never predictors. The implemented predictor is a scikit-learn histogram gradient-boosting classifier, not the manuscript's conceptual spatial-attention TGNN or an undocumented recurrent implementation. This is an executable baseline suitable for transparent validation; update the manuscript's method description to match whichever implementation you ultimately retain.

## Dataset

Expected directory:
```
data/
  vehicle_trajectories.csv
  train_link_survival_examples.csv
  test_link_survival_examples.csv
  run_manifest.csv
```
Extract `synthetic_vehicular_contact_graph_dataset.zip` into `data/`. The program also accepts `--data-dir`.

## Quick start

Python 3.10+ recommended.

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
python run_experiments.py --data-dir data --output-dir results
```

The full route proxy experiment can take longer than link prediction alone. To run the small algorithm tests, install `pytest` and run `python -m pytest -q`.

For a fast smoke test:
```bash
python run_experiments.py --data-dir data --output-dir smoke_results --max-route-snapshots 8
```

## Outputs

- `link_prediction_metrics.csv`: ROC-AUC, PR-AUC, Brier score, log loss, accuracy, precision, recall, F1, and baseline scores, overall and by scenario.
- `link_predictions_test.csv`: held-out labels and predicted survival probabilities.
- `route_proxy_metrics.csv`: route-search metrics by scenario and method.
- `route_proxy_details.csv`: individual source/destination route trials.
- `ablation_metrics.csv`: causal-feature group ablations.
- `figures/roc_by_scenario.png`, `figures/calibration_by_scenario.png`, `figures/brier_by_scenario.png`.
- `run_config.json`: parameters and data provenance note.

## Interpretation and manuscript alignment

The dataset's target is 1 when a contact edge at time `t` remains within the 175 m geometric radius at all of `t+1`, `t+2`, and `t+3`. The evaluation split is by disjoint run seeds (train 101–106; test 201–210). All reported model metrics are computed on the held-out test file.

The route-search module builds a snapshot contact graph from the held-out edge examples. It selects deterministic source/destination pairs, compares:
- `hop_count`: breadth-first shortest-hop path,
- `bounded_survival`: bounded simple-path search minimizing accumulated `-log(p_survival)` with a hop limit and expansion budget.

For route proxy scoring, a selected route is considered contact-slot-surviving only when every selected edge has a positive three-slot ground-truth label. This is a geometric contact persistence proxy, not packet delivery. The source/destination sampling and search-budget settings are configurable and must be disclosed in a paper.

Ablations remove feature groups from the predictor. They are not assumed to reproduce the paper's prior ablation values.

## Reproducibility

- Fixed model random state and deterministic route-pair sampling.
- Test seeds are never used for fitting or threshold selection.
- Input schema and label checks fail early if unexpected data are supplied.
- `SHA256SUMS.json` in the dataset archive can be used to verify source data files.

## GitHub publication

Create a **public** GitHub repository, for example `vehicular-contact-graph-link-survival`, upload the contents of this code folder, and include the dataset DOI or a stable dataset repository link separately if you make the data public. Do not upload a large dataset to GitHub if it exceeds practical repository limits; use GitHub Releases, Zenodo, or an institutional repository for the data and cite its persistent DOI. After publishing, replace the placeholder repository URL in the manuscript with the actual URL and tag/commit.

Suggested Data/Code Availability wording (revise after public release):
> The experiment code is available at [REPOSITORY URL]. The synthetic contact-graph dataset used for the reproducibility experiments is available at [DATASET URL/DOI]. The data are synthetic and represent geometric contact persistence rather than packet-level wireless delivery.
