# DSCoEP lecture agents: common brief

Delete this file and `_progress/` when the closing step is done.

## Read first
`D:\Yogesh\GitHub\CLAUDE.md`, `CLAUDE.md`, `AUTHORING.md`, and `DSCoEP_Upgrade_Report.md` (sections 4 to 7 for your lecture,
9, and above all 10 "Decisions", which override the rest). The teach mode of `C:\Users\yoges\.claude\commands\upgrade-deck.md`.

**The accepted pilot is the standard for level, layout and timing:** `LaTeX/python_intro_numpy.tex`,
`LaTeX/python_intro_scipy.tex`, `LaTeX/seminar_dscoep_python_numpyscipy_content.tex`, `LaTeX/topic_helpers.tex`,
`Code/dscoep/numpyscipy/figures.py` and the `Main_Seminar_DSCoEP_01_*` drivers.

## Resume
Keep `_progress/<your lecture key>.md`: a short checklist, updated after **each** step (a run may be cut off at any moment).
If the file already exists, continue from its first open item and check the files on disk before redoing anything.

Steps: sharing list; new slides per topic file; figure script and pictures; content file with `\lecturepart`; listing test;
old slides kept as `%` comments; both drivers built and every page looked at; PDFs copied to ToPrint; final report.

**Never lose the old slides:** before rewriting a topic file, copy it to `_progress/old_<file name>`; append it as `%` comments,
then delete the copy.

## Your files
Your topic files, your `seminar_dscoep_*_content.tex`, your two drivers, `Code/dscoep/<your lecture key>/`, images with your own
prefix, your two PDFs in ToPrint and your progress file. Read only: templates, `about_me`, `thanks`, settings files,
`topic_helpers.tex`, `slide_data.py`, `slide_style.py`, the listing test, the report and other lectures. Report a change you
need in one of these; do not make it.

## Rules
- Never run any git command. No em dashes. No typed chapter, section, lecture, figure or exercise numbers, no typed counts.
- No TensorFlow. No installs, downloads (model downloads too) or new environments. Use the conda env `genai`, through
  `conda run -n genai python ...`. `kaleido` is not installed: draw still pictures in Matplotlib and say so.
- Edit with Edit or Write, never heredocs or sed.
- Shared topic files are edited in place. Report the other courses affected; never compile another course's deck.
- Facts and printed outputs come from a source or a run. Synthetic data is labelled.
- Compile once per batch with `texify -cp --pdf`; leave no build litter.
- The scratchpad is shared by all agents: work in a subfolder named after your lecture key.
- Put `% listings: tested` in each rebuilt topic file; run `test_slide_listings.py -k <topic file>` and check that the number of
  tests equals the number of live listings.
- CheatSheet: white space mean below 6 percent and worst column 20 (`verify_pdf.py <pdf> --columns 3`), no text below 6 pt,
  readable in grey.
- Copy both PDFs to `D:\Yogesh\GDrive\ToPrint\DSCoEP2027\` and confirm size and time.

## Final report
What changed, test result, white space, slide and question pair counts, minutes for the full and core paths, other courses
affected, open or doubtful points.
