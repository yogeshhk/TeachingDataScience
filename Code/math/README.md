# Mathematics and Statistics Notebooks

Notebooks on probability, statistics and a little linear algebra and calculus, for the maths background of the data
science material: Bayes' theorem, distributions, the central limit theorem, confidence intervals, hypothesis tests
(t-tests, ANOVA, Shapiro-Wilk), set algebra, permutations and combinations, solving linear systems with NumPy, and
gradient descent for linear regression.

There is no environment file for this folder. The notebooks need NumPy, pandas, SciPy, matplotlib and seaborn, all
in the `genai` conda environment.

## Attribution

All notebooks are other authors' teaching material, kept for study. The author is taken from the file name. No LICENSE
file from either source is present in this folder; the table gives the licence stated by each upstream repository.

| Author or source (from the file name) | Notebooks | Licence |
|---|---|---|
| Leon van Bokhorst | `math_*_Leon van Bokhorst.ipynb`: probability, distributions, t-tests, ANOVA, confidence intervals, matrix algebra, gradient descent | **no licence stated, so not kept in this public repo; get it from the source**: [leonvanbokhorst/NoteBooks-Statistics-and-MachineLearning](https://github.com/leonvanbokhorst/NoteBooks-Statistics-and-MachineLearning) |
| Tirthajyoti Sarkar (`tirthajyoti/Stats-Maths-with-Python`) | `maths_tirthajyoti_*.ipynb`: Bayes' rule, ANOVA, hypothesis testing, probability distributions, permutations and combinations, set algebra | MIT ([tirthajyoti/Stats-Maths-with-Python](https://github.com/tirthajyoti/Stats-Maths-with-Python/blob/master/LICENSE)) |

Licences were checked against the upstream repositories on 2026-11-30. "No licence stated" means the author keeps all
rights by default: the notebooks may be read and linked to, but copying or adapting them needs the author's permission.

Four of the Tirthajyoti Sarkar files (`Intro_Hypothesis_Testing`, `Permutations_and_Combinations`,
`Prob_Distributions_Discrete`, `Set_Algebra_with_Python`) were once saved GitHub web pages; on 2026-11-30 they were
replaced by the raw `.ipynb` files from the `master` branch of `tirthajyoti/Stats-Maths-with-Python`.

## Tests

`test_notebooks_syntax.py` checks, without running anything, that every code cell of every notebook compiles (after
IPython magics and shell lines are removed). Its `XFAIL` dictionary is empty: every notebook compiles. From the
repo's `Code/` folder:

```bash
conda run -n genai python -m pytest math -q
```
