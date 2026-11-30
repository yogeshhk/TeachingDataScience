# Interview Prep: Code

LeetCode/GeeksforGeeks practice solutions, a PyTorch basics walkthrough
(`1_Introduction.ipynb`, `pytorch_0{1,2,3}_*.py`), and general DSA reference scripts
(`recursion.py`, `search.py`, `sorting.py`).

Written-up interview prep notes (topics, company-specific guides) live in
`Admin/Interview/` at the repo root, not here; this folder is code only.

```bash
conda env create -f environment.yml
conda activate interview
```

## Tests

`test_notebooks_syntax.py` byte-compiles every script and checks that every code cell of the notebook compiles,
without running anything. From the repo's `Code/` folder:

```bash
conda run -n genai python -m pytest interview -q
```
