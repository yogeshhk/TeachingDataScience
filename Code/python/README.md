# Python: Index

Notebooks on Python basics and the scientific stack, and loose scripts: most are short code snippets for slides on
data structures and algorithms, or scripts that draw figures for slides. This page groups the files by topic. The
files stay where they are; nothing here needs to be run in order.

## Setup

```bash
conda env create -f environment.yml
conda activate python-ds
```

`environment.yml` covers NumPy, matplotlib and PyX (the figure scripts). The notebooks also need pandas, SciPy and
seaborn; the game scripts need `gymnasium` and PyTorch; `build_kb_from_texts.py` needs `transformers`. The `genai`
environment has most of these. `requirements.txt` is an old pinned list kept for reference.

## Notebooks

| Topic | Files | Source |
|---|---|---|
| Jupyter and Python basics | `py_intro_jupyter_DataSchool`, `py_basics_DataSchool`, `py_basics_overview_DataSchool` | Data School (Kevin Markham) |
| Python basics by theme | `py_basics_datastructs`, `py_basics_datastructs_ops`, `py_basics_datetime`, `py_basics_files`, `py_basics_regex` | not named |
| Advanced Python | `py_advanced_functions`, `py_advanced_overview` (some cells are Python 2), `py_advanced_pdb` (debugger commands) | not named |
| NumPy | `py_numpy-DataSchool`, `py_laxmimerit_Numpy Crash Course Part1`, `py_laxmimerit_Numpy Crash Course Part2` | Data School; laxmimerit (KGP Talkie) |
| SciPy | `py_scipy-DataSchool` | Data School |
| matplotlib | `py_matplotlib_DataSchool`, `py_laxmimerit_Matplotlib Crash Course ` | Data School; laxmimerit |
| pandas | `py_laxmimerit_Pandas Crash Course`, `py_pandas_laxmimerit_Pandas DataFrame` | laxmimerit |
| Text to speech | `py_laxmimerit_Text to Speech in Python` | laxmimerit |

The licence of these sources has not been checked (to verify before any reuse beyond study).

## Scripts: algorithms and Big-O

Short functions used as examples when counting steps and comparing growth rates.

| Topic | Files |
|---|---|
| Counting loop steps | `for-loop.py`, `for-loop-wc.py` (worst case), `nested-for-loop.py`, `big-oh-example.py`, `big-oh-example-v2.py`, `big-oh-example-v3.py` |
| Cost of built-ins | `comprehension-complexity.py`, `in-complexity.py`, `range-complexity.py` |
| Same task, different cost | `cumsum.py`, `cumsum_typed.py`, `cumsum_comprehension.py`; `summing_range.py`, `summing_range_typing.py`, `summing_range_comprehension.py`, `summing_range_nofor.py`; `string_terrible.py`, `string_linear.py`, `string_linear_gen.py` |
| Recursion | `fib.py`, `mc-time-rec.py` |
| Searching and sorting | `binary-search.py`, `bs.py` (bubble sort) |
| Measuring run time | `runtimes.py`, `hashexp.py` (timing with a timeout, from a Stack Overflow answer by cdhagmann) |

## Scripts: data structures

| Topic | Files |
|---|---|
| Arrays and lists | `array.py`, `array2.py`, `array3.py` |
| Linked lists | `ll_append.py`, `ll_prepend.py`, `ll_insert.py`, `ll_get.py`, `ll_search.py`, `ll_remove_first.py`, `ll_remove_last.py` |
| Stacks and queues | `queuestack1.py` (exercise stub), `queuestack2.py`, `queuestack3.py`: a queue built from two stacks |
| Priority queues | `pq_array.py` (unsorted list), `pq_sortedarray.py` (sorted list) |
| Hash maps | `hashmap.py`, `sepchain.py` (separate chaining), `probing.py` (open addressing) |
| Trees | `treenode.py`, `tree.py`, `tree_alt.py`, `tree_alt_depth.py`, `tree_alt_height.py`, `treeheight.py`, `treeleaves.py`, `nodedepth.py`, `parsemath.py` (parse tree) |
| Binary search trees | `search_btree.py`, `minmax_btree.py` |
| Graphs | `graph.py`, `vertex.py` |
| Classes | `point.py`, `point2.py`, `python-point-in.py`, `python-point-in-fixed.py` (adds `__eq__` so `in` compares values), `simple_classes.py` |

Most of these are fragments: a single method of a class defined in another file, so they compile but do not run on
their own.

## Scripts: NumPy arrays and figures

Scripts that draw the array diagrams for slides with [PyX](https://pyx-project.org/) (they need LaTeX for the labels),
and small NumPy demonstrations.

| Topic | Files |
|---|---|
| Array diagrams | `arraygraphics.py`, `array3d.py`, `axes.py`, `rgbarray.py`, `strides.py`, `listindexing1.py`, `listindexing2.py` |
| Broadcasting and matrix products | `broadcast.py`, `matrixmult.py` |
| Worked examples drawn with PyX | `eratosthenes.py` (sieve of Eratosthenes), `fibonacci.py` (Fibonacci squares), `diffusion.py`, `random_pi.py` (Monte Carlo estimate of pi) |
| NumPy and matplotlib | `mandelbrot.py`, `mandelbrot_detail.py`, `polyfit.py`, `faces.py` (image as an array) |
| Blender | `yourturn.py` (needs Blender's `bpy`) |

## Scripts: games, reinforcement learning, NLP

| Topic | Files |
|---|---|
| Reinforcement learning with gymnasium | `game_frozenlake.py` (Q-table), `game_cartpole.py` (DQN in PyTorch) |
| Tic-tac-toe and Monte Carlo tree search | `cloudmonkeyking_tictactoe.py`, `cloudmonkeyking_mcts.py` (references in the file headers) |
| Knowledge base from text | `build_kb_from_texts.py` (from an NLPlanet article, linked in the header) |
| Other | `scraper.py`: a fragment that probes URLs by brute force; the URL is redacted and it does not run |

## Tests

`test_notebooks_syntax.py` checks, without running anything, that every code cell of every notebook compiles (after
IPython magics and shell lines are removed) and that every script byte-compiles. Three notebooks are listed in its
`XFAIL` dictionary with a reason (Python 2 cells, debugger keystrokes in a code cell, a deliberate indentation error).
From the repo's `Code/` folder:

```bash
conda run -n genai python -m pytest python -q
```
