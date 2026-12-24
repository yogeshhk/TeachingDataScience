# LaTeX

Beamer decks and two-column cheat sheets. How to build, name and arrange them is in [`../AUTHORING.md`](../AUTHORING.md).

- `Main_Course_*`, `Main_Workshop_*` and `Main_Seminar_*`: driver files, each with a `_Presentation` and a
  `_CheatSheet` version. The course drivers are the catalogue: each lists what it chains.
- `subject_maintopic_subtopic.tex`: topic files, pulled in by the drivers.
- `images/`: pictures used by the slides.

Compile one driver from this folder:

```bash
texify -cp --pdf Main_Seminar_<Subject>_Presentation.tex
```
