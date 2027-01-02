"""
Pictures of the Text Processing slides: LaTeX/images/textproc_*.pdf.

The plots are Matplotlib, from the same code as the listings beside them. The Devanagari pictures are typeset by LuaLaTeX
with HarfBuzz shaping (Matplotlib and pdflatex do not shape Devanagari) and the installed font Noto Serif Devanagari. Nothing is downloaded.

Run: conda run -n genai python figures.py
"""
import shutil
import subprocess
import sys
import tempfile
import unicodedata
from pathlib import Path

import nltk
from nltk.corpus import brown, stopwords
from nltk.stem import PorterStemmer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import slide_data
from slide_style import IMAGE_DIR, plt, save

WORD = "\u0928\u092e\u0938\u094d\u0924\u0947"          # namaste
MARKS = ("Mn", "Mc")                                  # vowel signs and virama: shown on a dotted circle
PREAMBLE = r"""\documentclass[border=2pt]{standalone}
\usepackage{fontspec}
\usepackage{tikz}
\newfontfamily\deva[Script=Devanagari,Renderer=HarfBuzz]{Noto Serif Devanagari}
\tikzset{box/.style={draw, minimum height=7mm, inner sep=2pt}}
\begin{document}
\begin{tikzpicture}[font=\small]
"""


def typeset(name, body):
    """Compile one TikZ picture with LuaLaTeX in a temporary folder and keep only the PDF."""
    with tempfile.TemporaryDirectory() as folder:
        source = Path(folder) / f"{name}.tex"
        source.write_text(PREAMBLE + body + "\\end{tikzpicture}\n\\end{document}\n", encoding="utf-8")
        run = subprocess.run(["lualatex", "--disable-installer", "-interaction=nonstopmode", "-halt-on-error",
                              source.name], cwd=folder, capture_output=True, text=True, errors="replace")
        log = (Path(folder) / f"{name}.log").read_text(encoding="utf-8", errors="replace")
        if run.returncode or "Missing character" in log:
            raise RuntimeError(log[-3000:])
        shutil.copy(source.with_suffix(".pdf"), IMAGE_DIR / f"{name}.pdf")


def shown(char):
    """The character as it is drawn alone."""
    return ("\u25cc" if unicodedata.category(char) in MARKS else "") + char


def codepoints():
    body = [r"\node[anchor=west] at (-2.6,1.35) {On screen:};", r"\node at (3.1,1.35) {\deva\LARGE " + WORD + "};",
            r"\node[anchor=west] at (-2.6,0) {Code points:};", r"\node[anchor=west] at (-2.6,-1) {UTF-8 bytes:};"]
    for i, char in enumerate(WORD):
        x = 0.55 + 1.15 * i
        body.append(rf"\node[box, minimum width=1.1cm, minimum height=9mm] at ({x},0) {{\deva\Large {shown(char)}}};")
        body.append(rf"\node[font=\scriptsize\ttfamily] at ({x},-0.7) {{U+{ord(char):04X}}};")
        body.append(rf"\node[font=\scriptsize] at ({x},-1.1) {{{len(char.encode())}}};")
        body.append(rf"\draw[->] (3.1,0.95) -- ({x},0.48);")
    typeset("textproc_codepoints", "\n".join(body) + "\n")


def word_pattern():
    """Which code points of the word does the pattern \\w+ keep?"""
    import re
    kept = set()
    for match in re.finditer(r"\w+", WORD):
        kept.update(range(*match.span()))
    body = [r"\node[anchor=west] at (-2.6,0) {Text:};", r"\node[anchor=west] at (-2.6,-1.2) {Tokens:};"]
    for i, char in enumerate(WORD):
        x = 0.55 + 1.15 * i
        style = "box" if i in kept else "box, dashed"
        label = "letter" if i in kept else "mark"
        body.append(rf"\node[{style}, minimum width=1.1cm, minimum height=9mm] at ({x},0) {{\deva\Large {shown(char)}}};")
        body.append(rf"\node[font=\scriptsize] at ({x},-0.65) {{{label}}};")
    for match in re.finditer(r"\w+", WORD):
        a, b = match.span()
        x, width = 0.55 + 1.15 * (a + b - 1) / 2, 1.15 * (b - a) - 0.1
        body.append(rf"\node[box, minimum width={width:.2f}cm] at ({x},-1.2) {{\deva\large {match.group()}}};")
    typeset("textproc_word_pattern", "\n".join(body) + "\n")


def messages():
    return [line.split("\t", 1)[1] for line in slide_data.path("sms.tsv").read_text(encoding="utf-8").splitlines()]


def vocabulary():
    words = [w for text in messages() for w in nltk.wordpunct_tokenize(text)]
    lower = [w.lower() for w in words]
    alpha = [w for w in lower if w.isalpha()]
    stop = set(stopwords.words("english"))
    content = [w for w in alpha if w not in stop]
    porter = PorterStemmer()
    steps = [("raw tokens", words), ("lower case", lower), ("letters only", alpha), ("no stop words", content),
             ("stemmed", [porter.stem(w) for w in content])]
    sizes = [len(set(tokens)) for _, tokens in steps]
    fig, ax = plt.subplots(figsize=(3.2, 1.35))
    ax.barh(range(len(steps)), sizes, color="0.75", edgecolor="0.0", linewidth=0.6)
    for i, size in enumerate(sizes):
        ax.text(size + 120, i, f"{size:,}", va="center", fontsize=7)
    ax.set_yticks(range(len(steps)), [name for name, _ in steps])
    ax.invert_yaxis()
    ax.set(xlim=(0, max(sizes) * 1.18), xlabel="different words (vocabulary size)")
    save(fig, "textproc_vocabulary")
    print(dict(zip([name for name, _ in steps], sizes)), [len(tokens) for _, tokens in steps])


def modals():
    verbs = ["can", "could", "may", "might", "will", "would"]
    fig, ax = plt.subplots(figsize=(3.2, 1.35))
    for shift, genre, hatch, shade in [(-0.2, "news", "", "0.25"), (0.2, "romance", "////", "white")]:
        words = [w.lower() for w in brown.words(categories=genre)]
        counts = nltk.FreqDist(words)
        ax.bar([i + shift for i in range(len(verbs))], [10000 * counts[v] / len(words) for v in verbs], width=0.38,
               color=shade, edgecolor="0.0", hatch=hatch, linewidth=0.6, label=genre)
    ax.set_xticks(range(len(verbs)), verbs)
    ax.set_ylabel("per 10,000 tokens")
    ax.legend()
    save(fig, "textproc_modals")


if __name__ == "__main__":
    codepoints()
    word_pattern()
    vocabulary()
    modals()
