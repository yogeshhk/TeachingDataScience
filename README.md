# Teaching Data Science

<p align="center">
<b>Free, open-source Beamer slide decks and code for Machine Learning, Deep Learning, NLP, Generative AI, Maths for ML, and Python, from 1-hour seminars to full courses.</b>
</p>

<p align="center">
<img alt="License" src="https://img.shields.io/github/license/yogeshhk/TeachingDataScience">
<img alt="Last Commit" src="https://img.shields.io/github/last-commit/yogeshhk/TeachingDataScience">
<img alt="Contributors" src="https://img.shields.io/github/contributors/yogeshhk/TeachingDataScience">
<img alt="GitHub Repo stars" src="https://img.shields.io/github/stars/yogeshhk/TeachingDataScience?style=social">
</p>

Everything here, including slides, code, and notes, has been built by learning from, and citing, the best public material available, and is given back under an open license so anyone can teach, learn, or build on it.

## See It In Action

A few sample slides, actual output from the `.tex` sources in this repo, no editing:

<table>
<tr>
<td><img src="LaTeX/images/screenshots/ml-ensemble.png" alt="Ensemble Methods seminar slide" width="280"></td>
<td><img src="LaTeX/images/screenshots/llm-embeddings.png" alt="LLM Intro seminar slide on tokenisation and embeddings" width="280"></td>
<td><img src="LaTeX/images/screenshots/python-basics.png" alt="Python Basics seminar slide" width="280"></td>
</tr>
</table>

## Start here

| You want | Open |
|---|---|
| Everything, by subject | [`CATALOG.md`](CATALOG.md) |
| AI without the jargon | [AI for all (non-technical)](LaTeX/Main_Seminar_AI_For_All_NonTech_Presentation.tex) |
| Python from the beginning | [Python introduction](LaTeX/Main_Seminar_Python_Basic_Intro_Presentation.tex) and [`Code/python/`](Code/python/) |
| Machine learning | [ML introduction](LaTeX/Main_Seminar_ML_Intro_Presentation.tex) and [`Code/ml/`](Code/ml/) |
| Large language models | [LLM introduction](LaTeX/Main_Seminar_LLM_Intro_Presentation.tex) |
| Retrieval augmented generation | [RAG seminar](LaTeX/Main_Seminar_LLM_RAG_Presentation.tex) and [`Code/rag/`](Code/rag/) |

## What's in here

Content comes in three tiers, so you can pick exactly the depth you need:

- **Courses** (full curriculum, ~1-2 weeks / ~40 hrs): Machine Learning, Deep Learning, Generative AI, Maths for ML, Python
- **Workshops**: one topic in depth, ~1-2 days (8-16 hrs)
- **Seminars**: a focused session, ~1-2 hrs

Workshops and seminars span far more ground than the courses above: classical ML, linear algebra, LLMs, RAG, LangGraph, GNNs, career advice, and more. There are also runnable code projects in [`Code/`](Code/): LangChain, LangGraph, RAG pipelines, fine-tuning, classical ML, NLP, graph neural networks, and more.

Every seminar/workshop compiles to **both** Beamer slides and two-column printable "cheat sheet" notes from the same source `.tex` files.

## Course Catalog

Full courses: Machine Learning, Maths for ML, Python, Deep Learning and Generative AI, each assembled from standalone workshops and seminars you can also take independently. Beyond them sit many more standalone workshops and seminars (NLP, LLMs and GenAI, Graph ML, Reinforcement Learning, Software Engineering, Data Analytics, career prep, and more), and two bespoke CoEP courses for mechanical engineers (MLCoEP and DLCoEP, session by session), and the hour-long decks of a third-year Data Science course (DSCoEP). [`CATALOG.md`](CATALOG.md) lists every course, workshop and seminar with its length, decks and code folder; regenerate it with `python LaTeX/make_catalog.py`.

**Generative AI course:** its combined driver (`Main_Course_GenerativeAI_*`) has never compiled end to end. The deck is too large for pdfLaTeX/Beamer and the run keeps looping on an overfull box. Compile the individual workshops and seminars instead.

## Code Projects

`Code/` has runnable Python/notebook projects: GenAI and agents, RAG applications, fine-tuning, document parsing, deep learning, classical ML, NLP, GNN, Indic-language work, and the MLCoEP and DLCoEP course code. [`Code/README.md`](Code/README.md) lists every directory by area.

Each project has its own `environment.yml` (conda) and, for most, a `test_*.py` suite runnable with `pytest`. [`Code/environment.yml`](Code/environment.yml) defines one large shared `genai` environment for running the tests across folders.

## Mission

- **Mission**: Spread knowledge of Data Science to a wider audience.
- **Vision**: Let many participate in the industry moving "From Automation to Autonomy."
- **Values**: Give back, pay it forward.

## Getting Started

This is a LaTeX repository. Slides compile to PDF; they aren't checked in pre-built. The history and images make it large, so unless you need the history, take a shallow clone:

```
git clone --depth 1 https://github.com/yogeshhk/TeachingDataScience.git
```

Then compile a deck from the `LaTeX/` folder. With MikTeX:

```
cd LaTeX
texify -cp --pdf Main_Seminar_ML_Intro_Presentation.tex
```

With TeX Live:

```
cd LaTeX
latexmk -pdf Main_Seminar_ML_Intro_Presentation.tex
```

Requirements: a LaTeX distribution (MikTeX or TeX Live); install packages as prompted. Every seminar and workshop has both a `_Presentation.tex` (slides) and a `_CheatSheet.tex` (two-column notes) driver. Compile either.

### Code Arrangement

- **`LaTeX/`**: `.tex` sources and images. Naming: `subject_maintopic_subtopic.tex` (e.g. `maths_linearalgebra_matrices.tex`). Driver files: `Main_[Seminar|Workshop|Course]_<Subject>_[Presentation|CheatSheet].tex`. Content hierarchy: **Course** (40hr) → **Workshop** (4-16hr) → **Seminar** (1hr) → raw topic files.
- **`Code/`**: runnable Python/notebook files with necessary images and data, named to match their corresponding `.tex` file where applicable.

## How to Contribute

See [`CONTRIBUTING.md`](CONTRIBUTING.md): corrections, new topics, code examples, and citation fixes are all welcome.

## Disclaimer

Notes have been built from lots of publicly available material; care has been taken to cite sources, but some may be missing. Point them out and they'll be fixed. Don't depend on this fully; there's always more to improve.

Connect: [LinkedIn](https://www.linkedin.com/in/yogeshkulkarni/)

Copyright (C) 2019 Yogesh H Kulkarni · [MIT License](LICENSE)
