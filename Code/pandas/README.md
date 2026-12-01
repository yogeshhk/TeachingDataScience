# pandas Notebooks

Notebooks on data handling with pandas: everyday DataFrame tricks, a practice walk-through of Series and DataFrames,
reading data from many text and binary sources (CSV, text tables, Excel, JSON, HTML, Stata, chunked reads), and pulling tables out of
a PDF report with `tabula-py`.

There is no environment file for this folder. The notebooks need pandas and NumPy (in the `genai` conda environment);
the PDF notebook also needs `tabula-py`, which needs Java.

## Attribution

All notebooks are other authors' teaching material, kept for study. The author is taken from the file name. No LICENSE
file from either source is present in this folder; the table gives the licence stated by each upstream repository.

| Author or source (from the file name) | Notebooks | Licence |
|---|---|---|
| Sebastian Raschka | `data_pandas_SebastianRaschka.ipynb` ("Things in Pandas I Wish I'd Known Earlier") | **no licence stated, so not kept in this public repo; get it from the source**: [rasbt/python_reference](https://github.com/rasbt/python_reference) (`tutorials/things_in_pandas.ipynb`) |
| Tirthajyoti Sarkar | `data_pandas_*_TirthajyotiSarkar.ipynb`: pandas practice, reading data from many sources, tables from a PDF | BSD 2-Clause ([tirthajyoti/Machine-Learning-with-Python](https://github.com/tirthajyoti/Machine-Learning-with-Python/blob/master/LICENSE), folder `Pandas and Numpy`) |

Licences were checked against the upstream repositories on 2026-11-30. "No licence stated" means the author keeps all
rights by default: the notebooks may be read and linked to, but copying or adapting them needs the author's permission.

## Tests

`test_notebooks_syntax.py` checks, without running anything, that every code cell of every notebook compiles (after
IPython magics and shell lines are removed). From the repo's `Code/` folder:

```bash
conda run -n genai python -m pytest pandas -q
```
