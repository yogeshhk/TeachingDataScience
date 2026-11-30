# Mathematics and Statistics Notebooks

Notebooks on probability, statistics and a little linear algebra and calculus, for the maths background of the data
science material: Bayes' theorem, distributions, the central limit theorem, confidence intervals, hypothesis tests
(t-tests, ANOVA, Shapiro-Wilk), set algebra, permutations and combinations, solving linear systems with NumPy, and
gradient descent for linear regression.

There is no environment file for this folder. The notebooks need NumPy, pandas, SciPy, matplotlib and seaborn, all
in the `genai` conda environment.

## Attribution

All notebooks are other authors' teaching material, kept for study. The author is taken from the file name. No LICENSE
file from either source is present in this folder, so the licence of each is to verify before any reuse beyond study.

| Author or source (from the file name) | Notebooks | Licence |
|---|---|---|
| Leon van Bokhorst | `math_*_Leon van Bokhorst.ipynb`: probability, distributions, t-tests, ANOVA, confidence intervals, matrix algebra, gradient descent | to verify |
| Tirthajyoti Sarkar (`tirthajyoti/Stats-Maths-with-Python`) | `maths_tirthajyoti_*.ipynb`: Bayes' rule, ANOVA, hypothesis testing, probability distributions, permutations and combinations, set algebra | to verify |

Four of the Tirthajyoti Sarkar files (`Intro_Hypothesis_Testing`, `Permutations_and_Combinations`,
`Prob_Distributions_Discrete`, `Set_Algebra_with_Python`) are saved GitHub web pages, not notebooks; they do not open in
Jupyter. Re-download the raw `.ipynb` files from `tirthajyoti/Stats-Maths-with-Python` to use them.

## Tests

`test_notebooks_syntax.py` checks, without running anything, that every code cell of every notebook compiles (after
IPython magics and shell lines are removed). The four saved web pages are listed in its `XFAIL` dictionary. From the
repo's `Code/` folder:

```bash
conda run -n genai python -m pytest math -q
```
