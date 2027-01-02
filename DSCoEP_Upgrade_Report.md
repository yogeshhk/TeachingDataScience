# DSCoEP lectures: assessment and upgrade plan

Status: approved (decisions in section 10). Stage A is done; the next step is Stage B, the NumPy and SciPy pilot.
Scope: the lectures with drivers `Main_Seminar_DSCoEP_01` to `12` in `LaTeX/`. Time series is out of scope.
Delete this report once the work is done and the open items are in `TODO.md`.

## 1. Short answer

1. **White space:** the main cause is one setting in the CheatSheet drivers, not the content. It reserves too much room before every heading. The Python Overview driver already has the smaller setting and wastes only 3 percent. NumPy SciPy wastes 17 percent.
2. **Odd diagrams:** most are old screenshots, scans or animation steps printed twice. They should be redrawn by script, not resized.
3. **Size is not the real problem.** The lectures have 44 to 81 content slides. What is missing is code with its meaning, and questions. Seven of the twelve have at most one real exercise.
4. **Code:** I ran the slide listings. Most run. NumPy has only three listings. The Pandas outputs cannot be reproduced, because the data is random with no seed.
5. **Plan:** rebuild each lecture to about 60 slides with one common pattern: about 20 snippets, 10 questions with answers, and a marked core path that fits one hour.
6. **Protect other courses:** almost every topic file is shared. Give DSCoEP its own topic files and leave the shared ones alone.

**One conflict to settle first:** 60 slides at 1 to 2 minutes is 60 to 120 minutes. The course plan gives one hour per lecture (decision 1).

## 2. Syllabus and hours

Found in `D:/Yogesh/GDrive/ToPrint/DSCoEP2027/ds3.jpg` and `Admin/Course_DS_CoEP_plan.csv`. Class: third year BTech, Robotics and AI.

| Unit | Hours | Syllabus text (shortened) | Lectures |
|---|---|---|---|
| Data Science Using Python | 6 | NumPy, SciPy, Jupyter, Statsmodels, Pandas; data munging; data pipeline and machine learning in Python; Matplotlib; interactive visualization | NumPy SciPy, Pandas, Data Munging, Machine Learning, Model Evaluation, Plots |
| Natural Language Processing | 6 | human language models, ambiguity, processing paradigms; phases and applications; text representation, encoding schemes; lexical, syntactic, semantic ambiguity; rule-based systems; sentiment, classification, clustering, NER, machine translation | NLP Introduction, Language Ambiguity, Text Processing, Text Representation, Classification Clustering, Tagging NER |

One lecture is one hour, so six lectures fill each unit.

**Syllabus items that are thin today**

- Jupyter: no slides; the plan says "show live".
- Statsmodels: only in the time series Forecasting deck.
- Encoding schemes: three slides.
- Ambiguity types: about five slides.
- Rule-based systems: one example, no running code.
- Machine translation: one slide.
- Interactive visualization: Bokeh code with no output shown.

**Two earlier notes to update:**

- `TODO.md` says "Deck lengths stay" and "No material is added for the other syllabus gaps". Your new request replaces this.
- The plan CSV says to check overlap with the co-teacher, who covers statistics, modelling and data mining. This affects Machine Learning and Model Evaluation.

## 3. Assessment

### 3.1 Counts

"Content slides" are live frames in the topic files. The Presentation adds title, outline, about me and thanks, plus extra pages for step-by-step overlays. "Real exercises" counts question or task frames, not question and answer pairs. "Minutes now" is my estimate (section 5), for full teaching of every slide.

| Lecture | Content slides | Listings | Pictures | Real exercises | Presentation pages | CheatSheet pages | Empty share of CheatSheet columns | Minutes now |
|---|---|---|---|---|---|---|---|---|
| NumPy SciPy | 66 | 21 | 45 | 2, plus "Your turn" pictures | 81 | 10 | 17% | 75 |
| Pandas | 65 | 52 | 0 | 6 | 70 | 6 | 15% | 90 |
| Data Munging | 57 | 10 | 12 | 0 | 62 | 5 | 11% | 60 |
| Machine Learning | 54 | 29 | 2 | 6 | 59 | 5 | 8% | 70 |
| Model Evaluation | 44 | 10 | 18 | 6 | 49 | 7 | 24% | 50 |
| Plots | 48 | 36 | 13 | 2 | 55 | 7 | 25% | 65 |
| NLP Introduction | 80 | 0 | 50 | 0 | 85 | 9 | 11% | 75 |
| Language Ambiguity | 53 | 0 | 15 | 0 | 58 | 5 | 13% | 50 |
| Text Processing | 60 | 29 | 17 | 1 | 65 | 6 | 17% | 70 |
| Text Representation | 74 | 6 | 27 | 0 | 79 | 7 | 11% | 70 |
| Classification Clustering | 60 | 11 | 22 | 0 | 65 | 6 | 12% | 65 |
| Tagging NER | 81 | 22 | 13 | 1 | 86 | 8 | 12% | 90 |
| Python Overview (for comparison) | 67 | 28 | 2 | 5 | 72 | 5 | 3% | not estimated |

Checks that passed: no broken `\input`, no missing image files.

### 3.2 Did the code run?

I ran the live listings of every topic file in the `genai` environment, with printed output compared for the `>>>` style ones. Nothing was downloaded into the repo.

| Lecture | Result |
|---|---|
| NumPy | Runs, except the 3D array box, which needs `from numpy import *` |
| SciPy | All run, but they depend on `from pylab import *` typed on an earlier slide |
| Pandas | Random data has no seed, so about 20 printed tables can never be reproduced. `data` and `stats` are used but never defined. Some boxes run two prints together, which makes the output hard to match to its line |
| Data Munging | The scaling code runs. Five boxes use `pd` or `df` before they are defined. One dataset is read from a web address |
| Machine Learning | All run. Steel Plates needs `Faults.NNA`, which exists at `Code/mlcoep/datasets/session08_featureselection/` |
| Model Evaluation | All run and give the printed values. Pima and California Housing are downloaded |
| Plots | Matplotlib and Bokeh all run (Bokeh with its display call switched off) |
| Text Processing | Most run. Two boxes need `raw` or the Metamorphosis file, neither supplied |
| Text Representation | The tweet sentiment case cannot run: `tweets_tokens` and the labels do not exist |
| Classification Clustering | The NLTK steps are fragments (`my_classifier`, `labeled_docs` undefined). Name-gender ratios differ from the slide, because the shuffle is not fixed |
| Tagging NER | Runs when spaCy is loaded in a fresh process. It failed once with a Windows DLL error after other libraries were loaded in the same process, so test this lecture separately |

### 3.3 Findings by lecture

**NumPy SciPy**
- Gaps: `dtype`, `shape`, `reshape`, creating arrays with output shown, loops versus vectorised code, view versus copy, axis sums with numbers, broadcasting worked by hand, missing values, seeded random numbers, curve fitting, filtering.
- Wrong: the slicing slide gives the default `stop` as "N-1 (last element)". The default is N, and `stop` is not included.
- Outdated: `from numpy import *`, `rand`, `odeint`, `interp1d`, `jn`. Use `np.`, `default_rng`, `solve_ivp`, `make_interp_spline`, `jv`.
- Weak: functions are listed by name, without examples. Six slides go to a double pendulum. Mandelbrot, Fibonacci and Brownian motion have no code.
- Redundant: repeated bullets on the Bessel and integration slides.

**Pandas**
- The strongest deck, but it reads like the library manual: columns A, B, C, D and dates from 2013.
- Gaps: a clear `loc` versus `iloc` contrast, pivot and melt, date and text columns, copy warnings, any diagram.
- Wrong: the index is described as "0 to N, where N is the length minus one". Say 0 to N minus 1.
- Doubtful: a vibration of 0.021 mm/s is not realistic, and `vibration_in` is unclear about its unit.

**Data Munging**
- Mostly preprocessing theory for machine learning. Very little actual cleaning.
- Gaps: wrong types, mixed units, duplicates, messy text, dates, outlier code, join checks, data leakage.
- Overstated: "standardization assumes normal data". It does not; it is only easier to interpret then.
- Redundant: missing values repeat Pandas. Scaling and encoding repeat Machine Learning.

**Machine Learning**
- Good gripper example. Keep and extend it.
- Redundant: two full pipelines, plus installation slides.
- Hard-typed "Step N" titles must go.
- Gaps: no picture of any result (regression line, clusters, decision boundary).

**Model Evaluation**
- The shortest deck. About 15 slides are nearly the same ROC picture.
- Gaps: why cross validation, overfitting, learning curves, precision-recall curve, choosing a threshold by cost, residual plots.
- Wrong picture: the log loss table uses log base 10, but the slide and scikit-learn use the natural log. So 0.94 should give -0.062, not -0.027.
- Overstated: the intuition box says AUC stays meaningful even when classes are wildly imbalanced. Under heavy imbalance it can look too good; show the precision-recall curve too.
- Stale: "the Same Pima Dataset" points to a slide from another course.

**Plots**
- Matplotlib has only 17 slides. Bokeh has 31 slides of code and no output picture.
- Gaps: which chart for which question, scatter, bar, box, heatmap, error bars, misleading charts, colour-blind safe design, seaborn.
- Outdated: history of the removed `bokeh.charts`.

**NLP Introduction**
- 80 slides, no code, no exercise. It previews almost every later lecture, so students see each topic twice.
- Wrong or weak: semantic ambiguity is not named as a type; "36% reduction" from stemming has no source.
- Gaps: a small rule-based chatbot, machine translation beyond one slide.

**Language Ambiguity**
- Only about five slides are about ambiguity, which is the syllabus topic.
- Each topic is told twice: overview, then "in detail".
- Wrong: "fast, slow" given simply as adverbs; stem, lemma and root treated as the same thing.
- Gaps: code of any kind, two parse trees for one sentence, WordNet senses, Marathi and Hindi examples.

**Text Processing**
- Encoding has three slides, with no bytes shown and no Devanagari.
- Overstated: 128 characters are enough for English. Not for quotes, currency signs or words such as "café".
- Redundant: every stage is shown twice. OLAC, VerbNet and FrameNet are filler here.
- Missing warning: the NLTK stop word list removes "not" and "no", which flips the meaning of a complaint.

**Text Representation**
- Gaps: no runnable bag of words, TF-IDF or cosine similarity code.
- Wrong or loose: one-hot and bag of words are treated as one; GloVe sits under "prediction based" although it fits counts; "embedding is text converted to numbers" is too broad.
- Too advanced: ELMo, BERT and LLM lists, before any neural network is taught.
- Filler: a "semantic code search" box that contains no real code. TensorFlow Text is mentioned.

**Classification Clustering**
- Naive Bayes is only a picture. It needs one example worked by hand.
- Wrong: clusters "depend only on the natural division in the data". They also depend on features, distance, K and the start.
- Gaps: clustering is thin: no hierarchical code, no way to choose K.
- Redundant: metrics repeat Model Evaluation.

**Tagging NER**
- The largest deck. Regex and unigram taggers are each taught twice.
- Wrong: the phone pattern uses `[ -.]`, which is a character range by accident. `(.[0-9]+)` has a dot that should be escaped.
- Stale: "(J+M, p304)".
- Training NER on three sentences teaches the steps, but the result is useless. In my run it tagged "Alto" as a place. Say so clearly.

**Python Overview**
- Not in the rebuild. The CheatSheet is healthy. Optional small polish: clearer titles than "Not so basic". I read its titles only, not its full text.

### 3.4 Shared topic files

Only `ml_sklearn_workflow.tex` belongs to DSCoEP alone. Editing the others changes other courses.

| File | Also used by |
|---|---|
| `python_intro_numpy`, `python_intro_scipy` | Course_Python, Seminar_Python_Advanced_DataLibs, Workshop_Python_Advanced |
| `python_intro_pandas` | Course_MLCoEP, Course_MachineLearning, Course_Python and five seminars or workshops |
| `data_preparation_short` | Course_MLCoEP; sibling `data_preparation` |
| `ml_intro_sklearn`, `ml_evaluation_sklearn` | Course_MLCoEP, Course_MachineLearning and several seminars or workshops |
| `ml_pipelineexercise` | Course_MLCoEP |
| `python_plotting` | Course_MachineLearning, Course_Python and two Python Basic decks |
| `python_intro_bokeh` | Course_Python, Advanced Visualization seminar, Workshop_Python_Advanced |
| `nlp_intro` | Course_GenerativeAI, Seminar_NLP, Workshop_AI, Workshop_NLP, Workshop_RAGToRiches |
| `nlp_linguistics`, `nlp_processing`, `nlp_processing_nltk`, `nlp_clustering`, `nlp_pos`, `nlp_pos_nltk`, `nlp_ner` | Course_GenerativeAI, Workshop_NLP |
| `nlp_embedding_overview` | Word embeddings seminar, Workshop_AI, Workshop_RAGToRiches |
| `nlp_classification`, `nlp_classification_nltk` | Course_GenerativeAI, Seminar_NLP_ML, Workshop_NLP |
| `nlp_ner_spacy` | Course_GenerativeAI, Workshop_NLP, Workshop_NLP_SpaCy |
| `template_presentation`, `template_cheatsheet`, `about_me`, `thanks` | more than 120 drivers |

**Protection:** write new DSCoEP topic files, as was done for time series. The originals stay as they are, so nothing is deleted and nothing else changes.

## 4. White space and diagrams

### 4.1 Why the CheatSheets have white space

| Cause | Where | Fix |
|---|---|---|
| **Main cause.** A heading moves to the next column unless 13 lines are free (20 lines for a section) | `\needspace` block in each DSCoEP CheatSheet driver. Time series uses it too. No other CheatSheet has it | Use 4 lines for a frame and 6 for a section, as the Python Overview driver already does |
| Tall pictures cannot split across columns | Drivers, all picture frames | Limit picture height to about 3.5 cm in the CheatSheet |
| Side-by-side columns become stacked | Frames using Beamer `columns` | Use the repo's `adjustbox` and `minipage` pattern |
| Step-by-step overlays print every step | NumPy slicing grids | Question on one frame, answer on the next |
| Hand-made vertical gaps, large divider titles, "Your turn" picture | Topic files | Leave them out of the new files |
| Long code boxes break across columns | Machine Learning, Plots, Tagging NER | At most 14 lines per listing |
| An empty last line in code boxes | `\end{lstlisting}` is indented | Put it at the start of the line |
| `\codefit` prints larger than normal code | The driver uses `\scriptsize`, `\codefit` is `\footnotesize` | Set `\codefit` to `\scriptsize` for DSCoEP |
| Wide page margins and column gap | **Shared** `template_cheatsheet.tex`: bottom 2 cm against top 1 cm, gap 30pt | Override for DSCoEP only. Do not edit the shared file |

**How to apply:** make one new file, `LaTeX/dscoep_cheatsheet_settings.tex`, beside the existing templates, and input it from every DSCoEP CheatSheet driver. One place to change later.

The last page is often half empty because the columns are balanced. This is harmless.

**Target:** mean empty share below 6 percent, and no column more than 20 percent empty, except on the last page.

### 4.2 Odd diagrams and the fix

None of these fixes needs a shared template. New pictures get new names, so that other decks keep theirs.

**NumPy SciPy**

| Picture | Problem | Fix |
|---|---|---|
| `NumpyManual`, `SciPyEco` | 2017 screenshot; the heading touches the picture | One small diagram: NumPy at the base, others above it |
| `strides_0`, `strides_2`, `strides_3` | Tiny boxes far from the text | One memory strip: shape, strides, one jump shown |
| `arraygraphics_*` | Each grid appears twice; labels change position | Script draws a grid: question plain, answer hatched |
| `axes`, `array3d` | Rotated text; back numbers hide behind front ones | Two flat layers side by side, axis arrows labelled |
| `matrixmult` | Arrows strike through the numbers | Box one row and one column, show one sum |
| `broadcast` | A large cross with no reason given | Shapes written one above the other, aligned right, with "match" or "fail" |
| `rgbarray` | Meaning depends on colour | Three labelled layers R, G, B |
| `face0` to `face4` | Five raccoons, no captions | One labelled "before and after" pair |
| `fft` | The axis runs to 50, but the slide's code gives at most 12.4. The picture is not from this code | Redraw from the code; positive frequencies only; mark the peak |
| `double_pendulum_line_styles` | Mirrored, very small | Replace by a single joint response |
| `poiss`, `norm` | Labels clipped and overlapping | Redraw with labels |
| `yourturn`, `mandelbrot_detail` | Decoration | Drop |

**Other lectures**

| Lecture | Pictures | Problem | Fix |
|---|---|---|---|
| Data Munging | `stdex`, `covex`, `corr`, `covcorr`, `covcorrmat`, `corrcause`, `insurance` | Unreadable scans, apparently from a textbook | Small own example, real scatter plots |
| Data Munging | `pdf9`, `dfcity1`, `dfcity2`, `eda10` | Tables as screenshots | LaTeX tables or printed output |
| Machine Learning | `SKLsite` | Website screenshot | Drop; add real result plots |
| Model Evaluation | `binclass1` to `binclass9` | Blurred animation captures, with a mouse pointer and overlapping text | One script, three panels: threshold low, middle, high |
| Model Evaluation | `roc1` to `roc7` family | Handwritten, colour only | One clean ROC, one precision-recall plot |
| Model Evaluation | `logreg19`, `logreg20`, `logreg21` | Red pen marks; log base 10 | Recompute with natural log, typeset |
| Plots | `46`, `46_1`, `46_2`, `47`, `51` | Three tall plots; colour only | One figure with line styles and markers |
| Plots | `bk1`, and all Bokeh code | No output visible | Add still pictures of each result |
| NLP Introduction | `nlpxkcd`, `nlp_basics`, `not_all`, comics | Licence risk | Own line drawing or a text joke |
| NLP Introduction | `nlphist1` to `nlphist12` | Slides photographed inside slides | One timeline |
| NLP Introduction | `postag`, `parse`, `tree`, `ner`, `secsplit`, `textcat`, `trans`, `start` | Unreadable screenshots | One pipeline diagram; real text output |
| Language Ambiguity | `pos`, `vibhakti`, `nlproth3` to `nlproth10` | Poster and blurred captures | Typeset table; one TikZ parse tree |
| Language Ambiguity | `phase2`, `phase3`, `hyp` | Broken branches, labels overlap | Redraw in TikZ |
| Text Processing | `dataweb2`, `re1` to `re7`, `re10`, `re11`, `sent1`, `nltkstem1` | Code as pictures | Real listings |
| Text Processing | `corp1`, `corp2`, `word7`, regex table `re3` | Unreadable | Short typeset tables |
| Text Representation | `cbow1`, `skipgram1`, `word47`, `word41`, `word24` | Labels unreadable, handwritten | One TikZ "window" diagram |
| Text Representation | `word15`, `word48`, `emb4` to `emb10` | Black console; captures of another course | Real output; own drawing |
| Classification Clustering | `classify1`, `class18` | Russian text; an old Google News page | Own diagram |
| Classification Clustering | `class20_dark`, `class21_dark`, `imdb1`, `imdb4` | Tiny formulas; results without code | Typeset formulas; own results |
| Tagging NER | Penn Treebank tables | The top row is cut in the CheatSheet | One table with only the tags used |
| Tagging NER | `ner14`, `ner15`, `ner16` | CRF code cannot be read | Drop; explain features in a small table |
| Tagging NER | `pos1`, `ner3`, `ner5`, `ner9`, `ner17`, `ner18`, `spacy6`, `spacy18` | Colour-only or too small | Text with bracketed labels, such as [Pune: GPE] |

### 4.3 Presentation pages

I looked at thumbnails of six decks (NumPy SciPy, Model Evaluation, NLP Introduction, Text Processing, Text Representation, Tagging NER).

- Many slides have two or three short lines at the top, and the lower half is empty.
- Divider slides hold only a title.
- Pictures are small, with text that cannot be read from the back of a class.
- In NumPy, seven slides in a row show the same grid and the same title.
- The layout itself is fine. No change to the presentation template is needed.

## 5. Load balance

**How I estimated minutes:** concept or diagram slide 1.5, snippet 1.5, question with its answer 2.5, section opener 0.5. For the present decks I used about 1 minute for a text slide and 1.5 for a code slide. Test these in the pilot.

**Now:** 50 to 90 minutes per lecture, for a slot of 60. Pandas and Tagging NER are too heavy. Model Evaluation and Language Ambiguity are light.

**After:** every lecture has about 60 slides.

| Path | Slides | Minutes |
|---|---|---|
| Full lecture | 60 | about 80 |
| Core path, marked on the slides | about 38 | about 50, leaving 10 for questions |

Slides outside the core path are for self-study, revision or a second hour.

**Moves between lectures**

| Topic | Home | Elsewhere |
|---|---|---|
| Missing values | Data Munging | Pandas: two slides only |
| Scaling and encoding, meaning | Data Munging | Machine Learning only uses them in a pipeline |
| Metrics, ROC, cross validation | Model Evaluation | Machine Learning and Classification only use them |
| Tokens, stems, lemmas | Text Processing | One slide each in NLP Introduction and Language Ambiguity |
| Parsing and ambiguity | Language Ambiguity | One slide in NLP Introduction |
| Parts of speech | Tagging NER | Language Ambiguity uses them in examples |
| Word vectors | Text Representation | One slide in NLP Introduction |
| Encoding schemes | Text Processing | None |
| Machine translation, rule-based chatbot | NLP Introduction | None |
| Jupyter | NumPy SciPy: one slide and a live demo | None |
| Statsmodels | Model Evaluation: one regression summary | Time series keeps its own |

No lecture needs to be split or merged, so the numbering and the course plan stay. NumPy and SciPy stay together, with SciPy about a quarter of the lecture.

## 6. Common standard for every lecture

### 6.1 Slide mix

Five sections, then a close.

| Kind | Typical number | Rule |
|---|---|---|
| Section opener | 5 | One question that the section answers. Not a bare title |
| Concept or diagram (C) | 12 to 21 | One idea. At most five short bullets |
| Snippet (S) | 11 to 20 | Code, output, meaning |
| Question and answer pair (Q) | 10 pairs, 20 slides | Two separate slides, answer on the second |
| Close | 3 | "Which tool when" table, question bank, short answers |

The tables in section 7 add up as: openers + C + S + 2 x Q + 3 = 60.

### 6.2 Snippet slide

1. Above the code: one line that says what we want to know.
2. Meaning: two or three bullets, also above the code, because `\end{lstlisting}` must come last in the frame.
3. Code in `>>>` style with its output, at most 14 lines.
4. Each listing runs alone, or names the ready-made variable in a comment at the top.
5. Standard names: `np`, `pd`, `plt`. No `import *`.
6. Random numbers always use a seed. No download in class.

### 6.3 Question types

Use at least four types in each lecture. No lab work.

| Type | Example, with the answer I checked |
|---|---|
| Predict the output | `a = np.arange(6); b = a[1:4]; b[0] = 99`. What is `a[1]`? 99, because a slice is a view |
| Explain why | Why does `np.std` give 1.118 and Pandas `std` give 1.291 for 1, 2, 3, 4? They divide by n and by n minus 1 |
| Find the bug | Shapes (3,4) and (3,) do not add. Why? Shapes are matched from the right |
| Choose the tool | Complaints must keep "not". Use the standard stop word list? No, it removes "not" |
| Estimate first | How many bytes is the Devanagari word "namaste" in UTF-8? 18, for 6 code points |
| Which is safer | Scale before or after the split? After, or test data leaks into training |

Each answer gives the result, the reason in one or two sentences, and the common wrong answer. Do not label the answer by colour.

### 6.4 Rigor

- State shapes, units and assumptions.
- Every formula has one plain sentence and one worked number.
- Every topic says when the tool fails. Real failures make good slides: NLTK's Lesk method picks "savings bank" as a container for coins, not the institution; the small spaCy model marks "Time" in "Time flies like an arrow" as an organisation.
- Facts and numbers need a source or a run.

### 6.5 Diagrams

- 6 to 10 per lecture, in TikZ or from a Python script. Vector PDF where possible.
- Text in the picture must be readable at CheatSheet column width.
- Use line style, hatching, markers and direct labels. Never colour alone.
- Every picture has a caption that states the point.
- No screenshots of code, tables or other people's slides.
- Plots must come from the code shown.

### 6.6 One running story

A small robot cell: a gripper, a motor and a maintenance log. The same data returns in each lecture.

| Data file | Content | Used in |
|---|---|---|
| `gripper_runs.csv` | mass, width, force, surface, success (from `ml_sklearn_workflow.py`) | NumPy, Machine Learning, Model Evaluation, Plots |
| `cell_log_messy.csv` | wrong types, mixed units, gaps, duplicates | Pandas, Data Munging |
| `maintenance_notes.csv` | about 200 short synthetic notes: category, sentiment, and a few in Marathi | All NLP lectures |

Label the data as synthetic on the first slide that uses it. Keep a few well-known examples where they teach better, such as Pima for imbalance.

### 6.7 Checks before a lecture is called done

1. Every listing passes a test like `Code/dscoep/timeseries/test_slide_listings.py`.
2. Both PDFs compile. Every page is looked at, in grey for the CheatSheet.
3. White space target met. No text below 6 pt.
4. `latex-audit` modes `inputs`, `headings` and `selfcontained` are clean.
5. No em dash, no typed numbering, no typed counts.
6. 55 to 65 content slides, at least 10 question pairs, core path marked.

**Marking the core path:** a small "Core" text tag in the frame title area, from one macro in the DSCoEP settings. It must survive black and white printing.

## 7. Plan for each lecture

C = concept or diagram slides, S = snippets, Q = question pairs. "Slides" includes the opener. Every table plus the 3 closing slides gives 60. New file names are proposals: one file per section, topic names only, none of these prefixes is in use today.

### 7.1 NumPy and SciPy (files `numpy_*`, `scipy_*`)

| Section | C | S | Q | Slides | Content |
|---|---|---|---|---|---|
| Why arrays | 3 | 3 | 2 | 11 | Jupyter in one slide; list versus array; `shape`, `dtype`; creating arrays; loop versus vectorised timing |
| Indexing and views | 2 | 4 | 2 | 11 | 1D and 2D slices, masks, integer lists, view versus copy, strides |
| Axes and broadcasting | 3 | 5 | 3 | 15 | `axis=0` and `axis=1` with numbers, `reshape`, matrix product, broadcasting by hand |
| Random, NaN, linear algebra | 1 | 3 | 1 | 7 | `default_rng`, `nanmean`, `solve` instead of `inv` |
| SciPy for engineers | 3 | 5 | 2 | 13 | `quad`, `solve_ivp` for one joint, `curve_fit` for a sensor, `minimize`, filter and FFT of vibration |

- **Keep:** slicing grids (redrawn), intuition on strides, pi from random numbers.
- **Drop:** double pendulum, Mandelbrot, Bessel, polynomial name lists, raccoon set.
- **Questions:** the view example; `i[0] = 7.9` in an integer array gives 7; `uint8` wraps round (2 + 254 gives 0); (3,1) plus (4,) gives (3,4); `nan == nan`; which axis gives one mean per sensor.
- **Diagrams:** memory strip, slice grid, axis arrows, broadcasting, matrix product, curve fit, FFT peak.

### 7.2 Pandas (files `pandas_*`)

| Section | C | S | Q | Slides | Content |
|---|---|---|---|---|---|
| Series and DataFrame | 2 | 3 | 1 | 8 | A column with labels; read CSV; `info`, `head`, `describe` |
| Selecting | 2 | 5 | 3 | 14 | `[]`, `loc`, `iloc`, masks with `&`, setting values safely |
| Alignment and missing | 2 | 3 | 2 | 10 | Labels align, not positions; `isna`; two-slide view of `fillna` and `dropna` |
| Group, join, reshape | 4 | 6 | 3 | 17 | Split-apply-combine, `agg`, `merge`, `concat`, `pivot_table`, `melt` |
| Dates, text, files | 2 | 3 | 1 | 8 | `to_datetime`, `resample` once, `.str`, write CSV; short note on the new text type in Pandas 3 |

- **Keep:** the machine log part and its exercises.
- **Drop:** A B C D data, US cities, Heisenberg.
- **Questions:** two Series with labels a,b and b,c add to NaN, 21, NaN; index 2,0,1 makes `loc[0]` and `iloc[0]` differ; repeated keys make a merge grow from 3 to 4 rows; why `and` fails with masks.
- **Diagrams:** anatomy of a DataFrame, `loc` versus `iloc`, split-apply-combine, join types, wide versus long.

### 7.3 Data Munging (files `munging_*`)

| Section | C | S | Q | Slides | Content |
|---|---|---|---|---|---|
| Look first | 2 | 3 | 1 | 8 | The data pipeline; a checklist; value counts; first plot |
| Types, text, units, duplicates | 2 | 6 | 3 | 15 | `to_numeric(errors="coerce")`, mixed dates, Celsius and Fahrenheit, spelling variants, repeated rows |
| Missing and outliers | 3 | 5 | 3 | 15 | Why data is missing; median by group; flag column; IQR rule; fault or real event |
| Reshape, join, validate | 2 | 3 | 1 | 8 | `melt`, `merge(validate=...)`, range checks with `assert` |
| Ready for a model | 3 | 3 | 2 | 11 | Min-max and standard scaling by hand, one-hot, leakage, correlation is not cause |

- **Keep:** scaling numbers, the covariance and correlation idea.
- **Drop:** textbook scans, flights from the web, feature selection theory (one slide stays).
- **Questions:** text numbers sort as 10, 2, 9; which fill value for a stuck sensor; delete or keep a spike; spot the leak; what one outlier does to min-max scaling.
- **Diagrams:** pipeline, before and after table, box plot with limits, scaling effect, leakage flow.

### 7.4 Machine Learning in Python (files `mlpython_*`)

| Section | C | S | Q | Slides | Content |
|---|---|---|---|---|---|
| What learning means | 4 | 1 | 2 | 10 | Rules versus learning; supervised and unsupervised; X and y; when not to use it |
| The scikit-learn pattern | 2 | 4 | 2 | 11 | `fit`, `predict`, `transform`, `score`; split; baseline first |
| First models | 3 | 5 | 2 | 13 | Line, logistic, nearest neighbours, tree, K-means, each with a result plot |
| Pipelines | 2 | 6 | 2 | 13 | The gripper case: `ColumnTransformer`, `Pipeline`, compare models |
| Tune, explain, save | 1 | 4 | 2 | 10 | `GridSearchCV`, permutation importance, `joblib`, new data |

- **Keep:** the whole gripper workflow.
- **Move out:** Steel Plates as a second full pipeline. It remains in MLCoEP.
- **Questions:** 78 percent of grips succeed, so what does "always success" score; why nearest neighbours needs scaling; where the scaler is fitted; K of 1 versus K of 50.
- **Diagrams:** pattern flow, decision boundaries, clusters, pipeline boxes, grid search curve.

### 7.5 Model Evaluation (files `evaluation_*`)

| Section | C | S | Q | Slides | Content |
|---|---|---|---|---|---|
| Honest testing | 3 | 3 | 2 | 11 | Train, validation, test; K-fold drawn; mean and spread; groups and time order |
| Confusion matrix | 3 | 4 | 3 | 14 | Counts first; accuracy, precision, recall, F1 by hand; imbalance |
| Thresholds and curves | 4 | 5 | 2 | 14 | One three-panel picture; ROC, AUC, precision-recall; cost-based threshold; log loss |
| Regression | 2 | 4 | 2 | 11 | MAE, RMSE, R squared, residual plot, one Statsmodels summary |
| Overfitting | 2 | 2 | 1 | 7 | Training versus validation curve, learning curve |

- **Keep:** Pima results, which all reproduced, and all current question pairs.
- **Drop:** the nine histogram slides, handwritten ROC.
- **Questions:** 99 percent accuracy with 1 percent faults; missed fault versus false alarm; which model do squares prefer; negative R squared; why scikit-learn prints a negative MAE.
- **Diagrams:** folds, confusion matrix, three thresholds, two curves, residuals, overfitting.

### 7.6 Plots (files `plots_*`)

| Section | C | S | Q | Slides | Content |
|---|---|---|---|---|---|
| Which chart | 4 | 2 | 2 | 11 | Question to chart map; same statistics, different shape |
| Matplotlib basics | 2 | 6 | 2 | 13 | Figure and axes, labels with units, styles, legend, subplots, save |
| Distributions and comparison | 2 | 5 | 2 | 12 | Scatter, histogram and bins, box, bar with error bars, heatmap; seaborn once |
| Honest and readable | 3 | 1 | 2 | 9 | Cut axes, double axes, colour-blind and grey-safe style |
| Interactive | 2 | 5 | 2 | 12 | Bokeh: hover, zoom, `ColumnDataSource`, linked plots, slider, save as HTML; still picture for each |

- **Drop:** Mandelbrot, `bokeh.charts` history, IQ histogram.
- **Questions:** choose a chart for four tasks; why a bar axis must start at zero; 5 bins versus 50; what is missing from this plot; when is hover useful.
- **Diagrams:** every snippet shows its output, made by the same code.

### 7.7 NLP Introduction (files `nlpintro_*`)

| Section | C | S | Q | Slides | Content |
|---|---|---|---|---|---|
| Language for machines | 4 | 1 | 2 | 10 | Text is symbols; formal versus natural language; a robot command as input |
| Why it is hard | 3 | 2 | 2 | 10 | Paraphrase, ambiguity, context; one slide names lexical, syntactic, semantic |
| Phases of NLP | 4 | 3 | 2 | 12 | One sentence through the whole pipeline with spaCy, one slide per phase |
| Paradigms | 5 | 4 | 2 | 14 | Rules, statistics, neural, LLM; a short ELIZA-style bot; the same task by rule and by model |
| Applications | 5 | 1 | 2 | 11 | Sentiment, classification, clustering, NER; translation by word lookup and why it fails |

- **Keep:** star example, the flight booking slots, timeline facts.
- **Drop:** comics, logo slides, history captures, product lists.
- **Questions:** why word-by-word translation fails for Marathi word order; break the rule-based bot with one sentence; which paradigm for a safety command; sort tasks into phases.
- **Diagrams:** pipeline, timeline, paradigm comparison, translation word order.
- **Translation model:** no download. Show the idea only.

### 7.8 Language Ambiguity (files `ambiguity_*`)

| Section | C | S | Q | Slides | Content |
|---|---|---|---|---|---|
| Levels of language | 3 | 2 | 1 | 8 | Sound, word, sentence, meaning, use; stem, lemma and root told apart |
| Lexical | 3 | 4 | 2 | 12 | Part of speech and sense; WordNet senses; Lesk, with its mistake shown |
| Syntactic | 4 | 5 | 3 | 16 | "I saw the robot with a camera"; grammar gives two trees in NLTK; dependency view in spaCy |
| Semantic and pragmatic | 3 | 2 | 2 | 10 | Scope, pronouns, "Can you move the arm?" |
| Resolving with rules | 3 | 3 | 2 | 11 | Context rules, preference, asking back; limits of rules |

- **Add:** Marathi and Hindi examples, checked by the author.
- **Keep:** the phases overview, one slide each on phonology and morphology.
- **Drop:** parse traces, long case tables, the "(Adv)" second telling.
- **Questions:** name the type for eight sentences; draw both readings; "The old man the boats"; write the question that a robot should ask back.
- **Diagrams:** levels, two parse trees, sense tree, attachment arrows.

### 7.9 Text Processing (files `textproc_*`)

| Section | C | S | Q | Slides | Content |
|---|---|---|---|---|---|
| Encoding | 4 | 5 | 3 | 16 | Bits to characters; ASCII, Latin-1, Unicode, UTF-8; Devanagari bytes; wrong decoding; normal forms |
| Regular expressions | 2 | 5 | 2 | 12 | Classes, repeats, groups, greedy versus lazy; pull error codes from a log |
| Tokens and sentences | 2 | 3 | 2 | 10 | `split` versus NLTK versus spaCy; "3.5 mm", "Dr.", "don't" |
| Normalising | 3 | 4 | 2 | 12 | Case, stop words with the "not" warning, stem versus lemma |
| Corpora and one pipeline | 2 | 2 | 1 | 7 | What a corpus is; clean the maintenance notes end to end |

- **Drop:** OLAC, VerbNet, FrameNet, Metamorphosis, second telling of each stage. WordNet moves to Language Ambiguity.
- **Questions:** 6 code points and 18 bytes; two forms of "é" are not equal; `<.*>` versus `<.*?>`; "university" and "universe" share the stem "univers"; which step should not be done before sentiment.
- **Diagrams:** UTF-8 byte layout, code point to glyph, greedy match, pipeline.

### 7.10 Text Representation (files `textrep_*`)

| Section | C | S | Q | Slides | Content |
|---|---|---|---|---|---|
| Text to numbers | 3 | 3 | 2 | 11 | One-hot for a word, bag of words for a document; `CountVectorizer`; n-grams |
| TF-IDF | 3 | 4 | 2 | 12 | By hand for three notes; then `TfidfVectorizer`, with its smoothed formula explained |
| Similarity and search | 2 | 4 | 2 | 11 | Cosine by hand and in code; search the maintenance notes |
| Word vectors | 5 | 5 | 3 | 17 | Company of words; co-occurrence; Word2Vec idea; GloVe and FastText told correctly; a small gensim run; bias |
| Outlook | 2 | 1 | 1 | 6 | Context vectors: why "bank" needs two vectors. No model lists |

- **Keep:** the "bardiwac" puzzle and the motel, hotel example.
- **Drop:** code search stub, RAG product names, TensorFlow Text, leaderboards.
- **Move:** the sentiment case to Classification Clustering, with real data.
- **Questions:** "robot stopped the arm" and "arm stopped the robot" give the same vector; a word in every document; cosine when a note is repeated twice; a word never seen in training.
- **Diagrams:** count matrix, TF-IDF bars, angle between notes, context window, 2D word map.
- **Note:** a small run gives weak vectors. Say so. The installed spaCy medium model can show good ones, with no download.

### 7.11 Classification and Clustering (files `textclass_*`)

| Section | C | S | Q | Slides | Content |
|---|---|---|---|---|---|
| The task | 3 | 2 | 1 | 8 | Labels, features, split; a keyword rule as the baseline |
| Naive Bayes | 3 | 3 | 2 | 11 | One note worked by hand with smoothing, then in code |
| Linear model and sentiment | 2 | 5 | 2 | 12 | TF-IDF with logistic regression in a pipeline; top words; keep "not" |
| Reading the errors | 1 | 3 | 2 | 9 | Confusion matrix on notes; the wrong ones read aloud; sarcasm, negation |
| Clustering | 4 | 6 | 3 | 17 | K-means by hand, on notes, top words; hierarchical tree; choosing K; clusters are not classes |

- **Keep:** the name-gender example as one snippet with a fixed seed, and the K-means text code.
- **Drop:** metric theory, IMDb result pictures, old web pages.
- **Questions:** an unseen word without smoothing; why log probabilities; K-means with a different start; can we measure accuracy of clusters.
- **Diagrams:** pipeline, probability bars, K-means steps, tree, silhouette plot.

### 7.12 Tagging and NER (files `tagging_*`)

| Section | C | S | Q | Slides | Content |
|---|---|---|---|---|---|
| Parts of speech | 3 | 2 | 2 | 10 | Why tags help; only the tags used; open and closed classes |
| How taggers work | 4 | 5 | 3 | 16 | Default, regex, unigram, bigram with fallback; probability of "race" by hand |
| Named entities | 3 | 2 | 1 | 8 | Spans and types; BIO labels; why a word list is not enough |
| Rules and spaCy | 2 | 6 | 2 | 13 | Corrected regex, `EntityRuler` for part numbers, default model, its mistakes on Indian names |
| Evaluate and train | 3 | 2 | 2 | 10 | Exact span scoring; what a CRF looks at; training steps and how much data is needed |

- **Drop:** second telling of regex and unigram taggers, CRF screenshots, full tag set.
- **Questions:** tag "book" in two sentences; write BIO labels; "First Bank of Chicago" half found, what is the score; rule or model for serial numbers.
- **Diagrams:** tagged sentence, backoff chain, BIO strip, span overlap.

## 8. Changes to the `upgrade-deck` skill

File: `C:/Users/yoges/.claude/commands/upgrade-deck.md`. Today it is made for small, careful edits. It forbids new topics, allows one quiz per section, and never runs code. Keep that as the default. **Add a mode, `--teach`, for academic lectures.**

| Where | Change in `--teach` mode |
|---|---|
| Initialization | Accept `--teach` with a plan file and a lecture name. The approved plan sets topics and slide targets |
| New step: sharing | List every driver that uses each topic file. If others use it, write new files and leave the shared one unchanged |
| Scope discipline | New topics are allowed when the plan names them |
| Code consolidation task | Meaning goes above the code. Add the 14-line limit |
| New task: run the code | Run every listing, compare the output, fix the seed, report failures. No output is typed by hand |
| Quiz task | At least 10 pairs, at least four question types, not only multiple choice |
| New task: pictures | Check size, text readability, grey print, licence and match with the code. Replace screenshots |
| New task: CheatSheet space | Measure empty columns, target below 6 percent. This belongs in `verify-pdf` as a new check |
| New task: load | Count slides by kind, estimate minutes, mark the core path |
| Output | Report changed files and a short summary. Do not print whole files |

The removal policy stays. In new files it means a short list of what was not carried over.

My scratch scripts for running listings and measuring white space can be rewritten as proper tools by the preparation agent.

## 9. Execution

Each stage waits for your yes.

**Stage A: preparation: done.** Lecture agents use these files and do not change them:

| What | File | How to use it |
|---|---|---|
| CheatSheet layout | `LaTeX/dscoep_cheatsheet_settings.tex` | Loaded by every DSCoEP CheatSheet driver. It limits picture height to 3.5 cm, so draw for that size |
| Core path tag | `LaTeX/dscoep_core_tag.tex` | Loaded by both drivers of each lecture. Write `\frametitle{Title\coretag}`, and put `\providecommand{\coretag}{}` at the top of the topic file, or other courses stop compiling |
| Datasets | `Code/dscoep/slide_data.py` | Lists the classic datasets available offline, and finds the files. It replaces the three data files of section 6.6 |
| Figure style | `Code/dscoep/slide_style.py` | `save(fig, "numpy_fft_peak")` writes a vector PDF to `LaTeX/images/` |
| Listing test | `Code/dscoep/test_slide_listings.py` | Add the line `% listings: tested` to a rebuilt topic file, then run with `-k <topic file>`. The rules for ready-made variables are at its top |
| Skill | `/upgrade-deck <driver> --teach <this report> <lecture name>` | Teach mode, section 7 of the skill |
| White space check | `verify_pdf.py <pdf> --columns 3` | In the `verify-pdf` skill |

White space now, before any content change: NumPy SciPy 17 to 7 percent, Model Evaluation 24 to 4, Plots 23 to 5. The
twelve lectures are at 3 to 8 percent. NumPy SciPy, Pandas and Text Representation are still above the 6 percent target,
because of tall pictures and unsplittable frames that the rebuild replaces.

No offline dataset has mixed units or mixed date formats: for those, Data Munging needs a small table typed on the
slide and labelled as made up.

Saving a Plotly figure as a still picture needs `kaleido`, which is not installed in `genai`. The Plots agent should ask
the author, or draw the still picture in Matplotlib and say so.

**Stage B: pilot, one agent**
- NumPy and SciPy, complete. You review the PDF, the level and the timing. Then the standard is frozen.

**Pilot progress** (remove when the pilot is accepted)

- [x] Sharing checked: `python_intro_numpy.tex` and `python_intro_scipy.tex` also feed Course_Python,
  Workshop_Python_Advanced and Seminar_Python_Advanced_DataLibs. Their decks are 11pt and were not compiled.
- [x] `LaTeX/python_intro_numpy.tex`: new slides written (parts: arrays, indexing, axes, random and NaN)
- [x] `LaTeX/python_intro_scipy.tex`: new slides (SciPy, revision)
- [x] `Code/dscoep/numpyscipy/figures.py`: plots `numpy_*`, `scipy_*` in `LaTeX/images/`
- [x] `LaTeX/seminar_dscoep_python_numpyscipy_content.tex`: defines `\lecturepart`, so each part is in the outline
- [x] Listing test passes: `test_slide_listings.py`
- [x] Old slides appended as `%` comments to both topic files (removal policy); the `_backup` copies are deleted
- [x] Both drivers compiled, every page looked at, white space measured (mean 4.5 percent, worst column 19.7), no build
  litter
- [x] PDFs copied to ToPrint/DSCoEP2027, size and time confirmed

**Stage C: the other eleven lectures, one agent each, in parallel**

Each agent owns only:
- its topic files with its own prefix
- its `seminar_dscoep_*_content.tex`
- its two drivers
- `Code/dscoep/<lecture>/` with figure and example scripts
- images with its own prefix

Each agent may read but not change: templates, `about_me`, `thanks`, settings file, data files, shared topic files and other lectures. A needed change there goes to the coordinator.

If you prefer batches: first the five Python lectures, then the six NLP lectures.

**Stage D: closing, one agent**
- Check repeated topics and links across lectures. Time each core path.
- Update `Admin/Course_DS_CoEP_plan.csv`, `TODO.md`, `Code/README.md`, and `CATALOG.md` through `make_catalog.py`.
- Copy both PDFs of each lecture to `D:/Yogesh/GDrive/ToPrint/DSCoEP2027/`, then check size and time.
- Remove build leftovers.

**Rules to paste into every agent prompt:** no git; no em dashes; no typed numbering; no TensorFlow; no installs, downloads or new environments; use `genai`; no edits to shared files; compile once per batch; synthetic data is labelled; facts need a source or a run.

Before Stage B, please run your git sync, so that there is a clean point to return to.

## 10. Decisions (settled by the author)

These override anything different in the sections above.

- **Time per lecture:** about 60 slides, with a marked core path for one hour.
- **Shared files:** edit the shared topic files in place; all courses that use them change. So:
  - do not create DSCoEP copies of shared topic files, and ignore the "write new files" rule and the DSCoEP-only prefix for them;
  - before editing, list every driver that uses the file; report the other courses affected;
  - each shared file has exactly one owner agent; no two agents edit it;
  - ask the author before compiling another course's deck.
- **Third-party pictures:** redraw the useful ones, drop the rest.
- **Answers:** on the next slide.
- **Interactive plots:** Plotly (replaces Bokeh).
- **Examples:** classic public datasets, not the robot cell story.
- **Co-teacher overlap:** build the full plan now; the author adjusts the core path later.
- **Order:** preparation, then the NumPy and SciPy pilot, then the author's review, then the rest in parallel.
- **Skill:** add the `--teach` mode to `upgrade-deck`; its "sharing" step follows the shared-files rule above.
- **Time series CheatSheets:** apply the spacing setting only, no content changes.

## 11. What I did not check

- Textbook and comic sources are my recognition of the pictures, not a licence search.
- Minutes are estimates, not timed.
- CheatSheets other than NumPy SciPy were viewed mostly as small page images. I viewed Presentation thumbnails for six decks only.
- Code shown as screenshots was not run.
- For plain listings, I checked that they run. I compared their printed values only where noted.
