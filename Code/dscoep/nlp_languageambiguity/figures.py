"""
Pictures of the Language Ambiguity slides (LaTeX/nlp_linguistics.tex).

1. Devanagari words and sentences. The decks are built with pdfLaTeX, which cannot shape Devanagari, so each Marathi or
   Hindi string is typeset once by XeLaTeX (font Nirmala UI) into a small vector PDF, ambiguity_dev_<key>.pdf.
   To change a word, edit TEXTS and run this script again.
2. Two plots, from WordNet and from the grammar shown on the slides.

Run: conda run -n genai python figures.py
"""
import subprocess
import sys
import tempfile
from pathlib import Path

import fitz
import nltk
from nltk.corpus import wordnet as wn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from slide_style import IMAGE_DIR, plt, save

TEXTS = {
    "sona": "सोना", "kar": "कर", "paan": "पान", "kal": "कल",
    "sona_gold": "उसने सोना खरीदा।", "sona_sleep": "उसे सोना है।",
    "kar_work": "काम कर.", "kar_tax": "कर भरला.",
    "paan_tree": "झाडाचे पान", "paan_book": "पुस्तकाचे पान",
    "kal_past": "मैं कल आया था।", "kal_future": "मैं कल आऊँगा।",
    "ghar": "घर", "gharat": "घरात", "gharatun": "घरातून", "mulansathi": "मुलांसाठी",
    "roko_a": "रोको मत, जाने दो।", "roko_b": "रोको, मत जाने दो।",
    "peti": "रोबोटने पेटी उचलली कारण ती हलकी होती.", "ti": "ती", "to": "तो", "petiword": "पेटी", "robotword": "रोबोट",
    "pen": "तुमच्याकडे पेन आहे का?", "door": "क्या आप दरवाज़ा बंद कर सकते हैं?",
    "durbin_a": "मैंने दूरबीन से आदमी को देखा।", "durbin_b": "मैंने दूरबीन वाले आदमी को देखा।",
}

# One page per string, all of the same height and depth, so that LaTeX can align the baselines.
TEMPLATE = r"""\documentclass[multi=devline,border=0pt]{standalone}
\usepackage{fontspec}
\newfontfamily\deva[Script=Devanagari]{Nirmala UI}
\newenvironment{devline}{}{}
\begin{document}
%s
\end{document}
"""
GRAMMAR = """
S -> NP VP
NP -> 'I' | Det N | NP PP
VP -> V NP | VP PP
PP -> P NP
Det -> 'the' | 'a'
N -> 'robot' | 'camera' | 'table' | 'box'
V -> 'saw'
P -> 'with' | 'on' | 'near'
"""


def devanagari():
    pages = "\n".join(rf"\begin{{devline}}\deva\vrule width 0pt height 11pt depth 5pt\relax {text}\end{{devline}}"
                      for text in TEXTS.values())
    with tempfile.TemporaryDirectory() as work:
        Path(work, "dev.tex").write_text(TEMPLATE % pages, encoding="utf-8")
        run = subprocess.run(["xelatex", "-interaction=nonstopmode", "-halt-on-error", "dev.tex"], cwd=work,
                             capture_output=True)
        if run.returncode:
            sys.exit(run.stdout.decode(errors="replace")[-2000:])
        with fitz.open(Path(work, "dev.pdf")) as all_pages:
            assert len(all_pages) == len(TEXTS)
            for number, key in enumerate(TEXTS):
                with fitz.open() as one:
                    one.insert_pdf(all_pages, from_page=number, to_page=number)
                    one.save(IMAGE_DIR / f"ambiguity_dev_{key}.pdf", no_new_id=True, garbage=3, deflate=True)


def sense_counts():
    words = ["robot", "motor", "arm", "grip", "part", "light", "run"]
    counts = [len(wn.synsets(word)) for word in words]
    fig, ax = plt.subplots(figsize=(2.2, 1.36))
    ax.barh(words, counts, color="0.75", edgecolor="0.0", linewidth=0.5)
    for row, count in enumerate(counts):
        ax.text(count + 1, row, count, va="center", fontsize=6.5)
    ax.invert_yaxis()
    ax.set(xlim=(0, 68), xlabel="senses in WordNet")
    save(fig, "ambiguity_sense_counts")


def parse_counts():
    parser = nltk.ChartParser(nltk.CFG.fromstring(GRAMMAR))
    sentence = "I saw the robot".split()
    phrases = ["with a camera", "on the table", "near the box", "with the robot", "on a box"]
    counts = []
    for phrase in phrases:
        sentence += phrase.split()
        counts.append(len(list(parser.parse(sentence))))
    print("parse counts:", counts)
    fig, ax = plt.subplots(figsize=(2.2, 1.36))
    x = range(1, len(counts) + 1)
    ax.plot(x, counts, "o-", color="0.0")
    for at, count in zip(x, counts):
        ax.annotate(count, (at, count), textcoords="offset points", xytext=(-3, 4), ha="right", fontsize=6.5)
    ax.set(xticks=list(x), xlim=(0.4, 5.3), ylim=(0, 150), xlabel="prepositional phrases", ylabel="parse trees")
    save(fig, "ambiguity_parse_counts")


if __name__ == "__main__":
    devanagari()
    sense_counts()
    parse_counts()
