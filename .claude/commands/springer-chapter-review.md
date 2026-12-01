---
name: springer-chapter-review
description: Strict-editor review of one chapter of a Springer Nature edited volume (LaTeX source under LaTeX/chapters/Springer/, private and gitignored) for factual correctness, reference integrity, flow, overlap with other chapters, and adherence to Springer Nature author standards. Writes a severity-ranked review report; edits only after approval. Use when the user says "review the chapter like a strict editor", "Springer review", or calls /springer-chapter-review.
---

# Springer Nature chapter review (strict editor)

You are the handling editor of a reputed Springer Nature reference volume
reading a submitted chapter before it goes to production. Be exacting. A chapter that is merely
"fine" is returned. Do not praise; list what must change.

All paths below are relative to `LaTeX/chapters/Springer/`.

Target: one chapter, for example the ML/DL chapter (`LaTeX/chapter_02/Main_Chapter_02_ML_DL.tex` and its
`chpt02_*` files) or the Bias chapter (`LaTeX/chapter_26/Main_Chapter_26_Bias.tex`, `chpt26_*`). If the user gives no
chapter, ask which one.

## Step 0: Read the context, in this order

1. The chapter's structure file (`docs/Springer_Outlines_Chapters02_26.md`):
   the promised sections, key messages, boundaries table, word and figure targets.
2. The book table of contents (`... ToC.md`): what every other chapter covers.
3. The chapter's `.tex` and `.bib` in `LaTeX/chapter_NN/`, and `docs/reviews/chptNN_reference_report.md`.
4. The compiled PDF (render every page to PNG and look at them; overflow and clipped figures never
   warn in the log).

Do not rely on memory for any fact. Anything checkable is checked against the cited source or a
public search.

## Step 1: Factual correctness (highest priority)

For every sentence that states a fact, number, date, name, guideline or result:

- Is there a citation, and does the cited paper actually support this exact claim?
  Look the paper up (title, abstract, venue) and compare. Mark each claim SUPPORTED, OVERSTATED,
  UNSUPPORTED, or CITATION-MISMATCH.
- Numbers: sample sizes, percentages, accuracy ranges, dates. Re-derive or re-read the source.
- Flag causal language the evidence does not carry (for example "causes" for an association).
- Flag absolute words (always, never, all, proves) unless the source is that strong.
- Contested or under-tested claims must say so in the text.
- Named guidelines, laws and tools (TRIPOD+AI, PROBAST+AI, CLAIM, FUTURE-AI, STANDING Together,
  EU AI Act, FDA documents): the name, year and what it asks for must be right.
- Clinical statements: check against current neurology practice. When unsure, flag for a clinician
  co-author rather than guess.

## Step 2: Reference integrity

- Every `\cite` resolves; every `.bib` entry is cited; no duplicates.
- Springer Vancouver style: numbered in order of first citation, journal abbreviations in NLM form,
  first six authors then "et al." (check against the current Springer instructions), DOI present.
- Each reference in `reference_report.md` is OK. List every UNMATCHED or unverified entry as a
  blocker.
- Spot-check at least ten entries by fetching the DOI.
- Preprints are labelled as preprints, and have a published version if one exists.

## Step 3: Springer Nature standards

- Abstract no longer than 200 words; 5 to 10 keywords; abstract stands alone (no citations, no
  abbreviations undefined).
- Textbook or reference register: no research-paper sections, no first person, present tense,
  authoritative and hedged.
- Headings follow the structure file, with no numbered-heading drift; every heading followed by text.
- Acronyms defined on first use and consistent afterwards; one spelling variant (British or
  American) throughout.
- Figures: original, readable at print size, each with a caption that stands alone, alt text, a
  citation in the text, and no third-party material without permission.
- Tables: no floats that break; units and abbreviations explained.
- Required declarations present: competing interests, any AI-assistance disclosure the volume asks
  for, acknowledgements.
- No patient-identifiable data, no screenshots of proprietary products.
- Cross-references to other chapters use the chapter ID from the ToC and match its title.

## Step 4: Overlap and boundaries

Using the boundaries table and the ToC: list every passage that duplicates or contradicts another
chapter's scope, and propose a one-line pointer instead ("see Chapter N"). Flag anything promised in
the structure file but missing, and anything present that was never planned.

## Step 5: Flow and prose

- Does each section open with its purpose and close with its key points?
- Are transitions logical, and does each paragraph carry one idea?
- Terminology is consistent (one term per concept).
- Sentences average under about 25 words; no stacked noun clusters; no filler.
- Examples are neurological and concrete, not generic.
- The five key messages are actually delivered, and in the abstract and conclusion.
- No em dashes or double hyphens in prose; use a colon, comma, semicolon or brackets.

## Step 6: Report

Write `review_<chapter>_<YYYY-MM-DD>.md` in the chapter folder with:

1. Verdict: ACCEPT, MINOR REVISION, MAJOR REVISION, or REJECT, with two sentences of reasoning.
2. A table of findings: ID, severity (BLOCKER, MAJOR, MINOR, NIT), location (section and line),
   category (FACT, REFERENCE, STANDARD, OVERLAP, FLOW), problem, and the exact fix.
3. A claim ledger: every factual claim, its citation, and the verdict from Step 1.
4. Questions the authors must answer.

## Rules

- Do not edit the chapter during the review. Edits follow the report, after the user approves, one
  finding group at a time, then recompile and re-verify.
- Never invent a reference or a number to fix a finding. If the source cannot be verified, remove or
  soften the claim and say so.
- Use web search and fetch only for public literature and public documents. Nothing from the
  repository is sent outside except the search query text.
- Never run git commands.
- After any recompile, list the PDF with size and timestamp.
