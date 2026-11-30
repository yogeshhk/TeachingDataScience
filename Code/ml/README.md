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
name. No LICENSE file from any of these sources is present in this folder; where a notebook states its own licence,
the table says so, and everything else is "to verify" before any reuse beyond study.

| Author or source (from the file name) | Notebooks | Licence |
|---|---|---|
| Susan Li (`SusanLi`) | `*_SusanLi.ipynb`: EDA, regression, classification, recommenders, time series, text classification, PySpark | to verify |
| Google Cloud training material, collected under Susan Li's name | `ml_a_tfstar_*`, `ml_b_estimato_*`, `ml_c_batche_*`, `ml_d_traineva_*`, `ml_create_dataset_*`, `ml_mlapi_*` (all `_SusanLi`) | Apache 2.0 (Google copyright notice in each notebook) |
| mlcourse.ai (Yury Kashnitsky and co-authors) | `*_mlcourseai.ipynb`: assignments, linear models, trees, ensembles, PCA, visualisation | CC BY-NC-SA 4.0 (stated in each notebook): non-commercial, share-alike |
| Tirthajyoti Sarkar | `*_TirthajyotiSarkar.ipynb`: regression, classification, clustering, naive Bayes, a forest-fire prediction example | to verify |
| Jake VanderPlas | `*_Vanderplas.ipynb`: scikit-learn intro, validation, SVM, PCA, k-means, random forest | to verify (the notebooks point to `jakevdp/sklearn_pycon2015`) |
| Leon van Bokhorst | `*_Leon van Bokhorst.ipynb`: decision trees, entropy, naive Bayes, SVM | to verify |
| laxmimerit (KGP Talkie) | `ml_laxmimerit_*.ipynb`: crash courses on regression, trees, ensembles, k-means, KNN, PCA, SVM | to verify |
| Sebastian Raschka | `ml_intro_fibonacci_SebastianRaschka.ipynb` | to verify |
| Randal Olson | `ml_overview_iris_RandalOlson.ipynb` | to verify |
| Donne Martin | `ml_regression_churn_DonneMartin.ipynb` | to verify |
| Radim Rehurek | `ml_spam_filter_radimrehurek.ipynb` | to verify |
| dinol | `ml_pca_dinol.ipynb` | to verify |
| Kevin Markham, Data School (`justmarkham/DAT8`) | `ml_decisiontree_bikeshare_exercise.ipynb` (a saved web page, see below) | to verify |
| Kaggle Titanic starter scripts | `data/titanic/*.py` | to verify |
| Not named in the file | `ml_knn`, `ml_svm`, `ml_naive_bayes`, `ml_linear_regression`, `ml_logistic_regression`, `ml_multiple_linear_regression`, `ml_gaussian_mixture_models`, `ml_*_sklearn`, `ml_classification_decisiontree_DigitsNumerically`, `data/resume_ner-using-spacy` | source to identify |

The mlcourse.ai notebooks are non-commercial share-alike: keep them out of any paid material.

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
- `ml_decisiontree_bikeshare_exercise.ipynb` is a saved GitHub web page, not a notebook; re-download the raw file
  from `justmarkham/DAT8` to use it.

## Tests

`test_notebooks_syntax.py` checks, without running anything, that every code cell of every notebook compiles (after
IPython magics and shell lines are removed) and that every `.py` script byte-compiles. Files known to fail (Python 2
code, broken cells in the original, the saved web page) are listed in its `XFAIL` dictionary with a reason. From the
repo's `Code/` folder:

```bash
conda run -n genai python -m pytest ml -q
```

## Data
Raw datasets live in the `data/` subdirectory.
