# Machine Learning Examples

A large collection of notebooks covering classical ML algorithms and data analysis patterns. Content drawn from multiple authors and courses.

## Setup
```bash
conda env create -f environment.yml
conda activate ml
```

## Content Organization

Files are named `ml_<topic>_<source>.ipynb`. Key contributor suffixes:
- `_SusanLi`: data exploration, Airbnb/ad-demand forecasting, visualization
- `_mlcourseai`: structured assignments (pandas, then decision trees, regression, time series and a Kaggle task)
- `_TirthajyotiSarkar`: classification comparisons, loan/financial data
- `_Vanderplas`: scikit-learn patterns (from the PyCon 2015 scikit-learn tutorial, `jakevdp/sklearn_pycon2015`)

Many `_SusanLi` file names lose their last letter (`Noteboo`, `Regressio`): that is how they were saved, and the
names stay as they are so the credit stays visible.

## Learning Path (recommended order)

1. **Foundations**: `ml_03_Numpy_Noteboo_SusanLi.ipynb`, `ml_05a_Matplotlib_Noteboo_SusanLi.ipynb`
2. **Classification**: `ml_assignment03_decision_trees_mlcourseai.ipynb`, `ml_classification_svm_Vanderplas.ipynb`
3. **Regression**: `ml_assignment04_linreg_optimization_mlcourseai.ipynb`, `ml_assignment06_regression_wine_mlcourseai.ipynb`
4. **Unsupervised**: `ml_assignment07_unsupervised_learning_mlcourseai.ipynb`
5. **Time Series**: `ml_assignment09_time_series_mlcourseai.ipynb`
6. **End-to-end projects**: Airbnb, Ad Demand, Credit Scoring notebooks

## Attribution

Almost every notebook here is another author's teaching material, kept for study. The author is taken from the file
name. No LICENSE file from any of these sources is present in this folder; the table gives the licence stated by each
upstream repository, and "to verify" where the source could not be found.

| Author or source (from the file name) | Notebooks | Licence |
|---|---|---|
| Susan Li (`SusanLi`) | `*_SusanLi.ipynb`: EDA, regression, classification, recommenders, time series, text classification, PySpark | **no licence stated, so not kept in this public repo; get it from the source**: [susanli2016/Machine-Learning-with-Python](https://github.com/susanli2016/Machine-Learning-with-Python) and her other repositories carry no licence |
| Google Cloud training material, collected under Susan Li's name | `ml_a_tfstar_*`, `ml_b_estimato_*`, `ml_c_batche_*`, `ml_d_traineva_*`, `ml_create_dataset_*`, `ml_mlapi_*` (all `_SusanLi`) | Apache 2.0 (Google copyright notice in each notebook) |
| mlcourse.ai (Yury Kashnitsky and co-authors) | `*_mlcourseai.ipynb`: assignments, linear models, trees, ensembles, PCA, visualisation | **CC BY-NC-SA 4.0, non-commercial, share-alike** (stated in each notebook and in [Yorko/mlcourse.ai LICENSE.md](https://github.com/Yorko/mlcourse.ai/blob/main/LICENSE.md)) |
| Tirthajyoti Sarkar | `*_TirthajyotiSarkar.ipynb`: regression, classification, clustering, naive Bayes, a forest-fire prediction example | BSD 2-Clause ([tirthajyoti/Machine-Learning-with-Python](https://github.com/tirthajyoti/Machine-Learning-with-Python/blob/master/LICENSE)) |
| Jake VanderPlas | `*_Vanderplas.ipynb`: scikit-learn intro, validation, SVM, PCA, k-means, random forest | BSD 3-Clause ([jakevdp/sklearn_pycon2015](https://github.com/jakevdp/sklearn_pycon2015/blob/master/LICENSE)) |
| Leon van Bokhorst | `*_Leon van Bokhorst.ipynb`: decision trees, entropy, naive Bayes, SVM | **no licence stated, so not kept in this public repo; get it from the source**: [leonvanbokhorst/NoteBooks-Statistics-and-MachineLearning](https://github.com/leonvanbokhorst/NoteBooks-Statistics-and-MachineLearning) |
| laxmimerit (KGP Talkie) | `ml_laxmimerit_*.ipynb`: crash courses on regression, trees, ensembles, k-means, KNN, PCA, SVM | **no licence stated, so not kept in this public repo; get it from the source**: [laxmimerit on GitHub](https://github.com/laxmimerit), for example [K-Mean-Clustering-in-Python-KGP-Talkie-Crash-Course](https://github.com/laxmimerit/K-Mean-Clustering-in-Python-KGP-Talkie-Crash-Course) |
| Sebastian Raschka | `ml_intro_fibonacci_SebastianRaschka.ipynb` | **GPL 3.0, copyleft** ([rasbt/algorithms_in_ipython_notebooks](https://github.com/rasbt/algorithms_in_ipython_notebooks/blob/master/LICENSE), `fibonacci-tree.ipynb`) |
| Randal Olson | `ml_overview_iris_RandalOlson.ipynb` | CC BY 4.0 for the instructional material, MIT for the code ([rhiever/Data-Analysis-and-Machine-Learning-Projects](https://github.com/rhiever/Data-Analysis-and-Machine-Learning-Projects), licence section of its README) |
| Donne Martin | `ml_regression_churn_DonneMartin.ipynb` | **no licence found, so not kept in this public repo**: upstream [donnemartin/data-science-ipython-notebooks](https://github.com/donnemartin/data-science-ipython-notebooks) (`analyses/churn.ipynb`) is Apache 2.0 for Donne Martin's own content only and leaves third-party content under its owners' terms; this notebook credits Eric Chiang, whose `EricChiang/churn` repository is no longer online |
| Radim Rehurek | `ml_spam_filter_radimrehurek.ipynb` | **no licence stated, so not kept in this public repo; get it from the source**: [piskvorky/data_science_python](https://github.com/piskvorky/data_science_python) |
| dinol | `ml_pca_dinol.ipynb` | to verify (upstream not found) |
| Kevin Markham, Data School (`justmarkham/DAT8`) | `ml_decisiontree_bikeshare_exercise.ipynb` (upstream `notebooks/17_bikeshare_exercise.ipynb`) | **no licence stated, so not kept in this public repo; get it from the source**: [justmarkham/DAT8](https://github.com/justmarkham/DAT8) |
| Kaggle Titanic starter scripts | `data/titanic/*.py` | to verify (upstream page not found) |
| Not named in the file | `ml_knn`, `ml_svm`, `ml_naive_bayes`, `ml_linear_regression`, `ml_logistic_regression`, `ml_multiple_linear_regression`, `ml_gaussian_mixture_models`, `ml_*_sklearn`, `ml_classification_decisiontree_DigitsNumerically`, `data/resume_ner-using-spacy` | source to identify |

Licences were checked against the upstream repositories on 2026-11-30. "No licence stated" means the author keeps
all rights by default: the notebooks may be read and linked to, but copying or adapting them needs the author's
permission. The mlcourse.ai notebooks are non-commercial share-alike: keep them out of any paid material. The GPL 3.0
notebook requires any adapted version to be shared under the same licence.

## Upgrade notes

- TensorFlow 1: `ml_a_tfstar_SusanLi.ipynb` was ported to TensorFlow 2 (eager execution and `tf.function`; the ported
  cells start with `# TF2:` and have not been run yet). `ml_b_estimato_*`, `ml_c_batche_*` and `ml_d_traineva_*` are
  built on `tf.estimator`, which TensorFlow 2 removed; each now opens with a note saying it needs TensorFlow 1 and is
  kept for reference.
- Import lines that fail on current libraries were updated in place (`sklearn.cross_validation`, `grid_search` and
  `learning_curve` to `sklearn.model_selection`, `pandas.tools.plotting` to `pandas.plotting`,
  `IPython.html.widgets` to `ipywidgets`, `fbprophet` to `prophet`, `sklearn.externals.six` to `io`, and similar).
  Imports with no drop-in replacement (`load_boston`, `keras.preprocessing.text`, `np_utils`,
  `keras.wrappers.scikit_learn`, `sklearn.metrics.scorer`) carry a `# NOTE:` comment instead. Only import lines were
  touched; other old API calls in the notebooks may still fail when run.
- `ml_decisiontree_bikeshare_exercise.ipynb` was once a saved GitHub web page; on 2026-11-30 it was replaced by the
  raw `notebooks/17_bikeshare_exercise.ipynb` from `justmarkham/DAT8`.
- Python 2: `ml_spam_filter_radimrehurek.ipynb` and the Titanic scripts `data/titanic/*.py` were ported to Python 3 on
  2026-11-30 (print calls, `next()`, text-mode CSV files, `unicode` dropped). Other old API calls (`np.float`,
  `grid_scores_`, `get_feature_names`) were left as they are and may still fail when run.

## Tests

`test_notebooks_syntax.py` checks, without running anything, that every code cell of every notebook compiles (after
IPython magics and shell lines are removed) and that every `.py` script byte-compiles. Files known to fail (broken cells
in the original) are listed in its `XFAIL` dictionary with a reason. From the
repo's `Code/` folder:

```bash
conda run -n genai python -m pytest ml -q
```

## Data
Raw datasets live in the `data/` subdirectory.
