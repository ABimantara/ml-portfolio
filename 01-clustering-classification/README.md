# Clustering & Classification (BMLP Final Submission)

Final project for the Belajar Machine Learning Pemula (BMLP) course, covering both unsupervised
and supervised learning on the same dataset.

## Contents
- `01_clustering.ipynb` — clustering pipeline (feature scaling, PCA, clustering model, cluster
  profiling)
- `02_classification.ipynb` — classification pipeline using the clustering results as labels
  (Decision Tree and Random Forest, including hyperparameter tuning)
- `data_clustering.csv` / `data_clustering_inverse.csv` — processed datasets used for clustering
  and classification
- `model_clustering.h5`, `PCA_model_clustering.h5` — saved clustering and PCA models
- `decision_tree_model.h5`, `explore_RandomForest_classification.h5`, `tuning_classification.h5`
  — saved classification models (baseline and tuned)

## How to run
Open the notebooks in Jupyter / Google Colab. Run `01_clustering.ipynb` first to generate the
cluster labels, then run `02_classification.ipynb` to train and evaluate the classification
models.
