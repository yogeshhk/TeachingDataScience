# The Nature of Code Examples in Python (natureofcode)


## Background

Daniel Shiffman's *[The Nature of Code](http://natureofcode.com/)* teaches how to
simulate natural systems, motion, forces, oscillation, particle systems,
autonomous agents, cellular automata, fractals, and more, through code. The
book's original examples are written in [Processing](http://processing.org)
(Java-flavored), and Shiffman later recorded a companion
[YouTube playlist](https://www.youtube.com/watch?v=6vX8wT1G798&list=PLRqwX-V7Uu6aFlwukCmDf0-1-uSR7mklK)
walking through them step by step.

This project folder inside TeachingDataScience is a **Python port of that playlist**, built on top of
[py5](https://py5coding.org/), a Python library that wraps Processing itself
(via a JVM bridge), rather than reimplementing its drawing/physics primitives
from scratch. That means the ported sketches stay close to the original
Processing API (`translate()`, `rotate()`, `push_matrix()`, vectors, noise,
etc.) while being written and run as ordinary Python scripts.

If you're looking for the book's raw content (text, illustrations, images,
CSS, etc.) rather than code, see the
[official Nature of Code repo](https://github.com/shiffman/The-Nature-of-Code).
The original Processing examples this port is based on
[live here](https://github.com/shiffman/The-Nature-of-Code-Examples), alongside
a [list of ports to other languages/frameworks](https://github.com/shiffman/The-Nature-of-Code-Examples/blob/master/README.md).

## Goals

- **Learn by porting.** Translating each Processing sketch to Python/py5 forces
  a closer read of the underlying physics and math than copy-pasting would.
- **Follow the book/playlist chapter by chapter**, keeping each example small,
  self-contained, and runnable on its own, mirroring how the original
  playlist presents them.
- **Stay a readable reference** for anyone who wants to see vectors, forces,
  oscillation, and (eventually) particle systems, agents, cellular automata,
  fractals, and neuroevolution expressed in idiomatic Python rather than Java.

This is a work in progress, not a finished port: coverage currently runs through Oscillation (up to Springs).

## Coverage by book chapter

Each file in `src/` names its playlist video in the header comment (`Reference Youtube Video: ...&index=N`).

| Book chapter | Status | Files |
|---|---|---|
| Introduction: Randomness | Implemented | `src/noc_I_*.py` |
| Vectors | Implemented | `src/noc_1_*.py` |
| Forces | Implemented | `src/noc_2_*.py` |
| Oscillation | Implemented through Springs | `src/noc_3_*.py` |
| Particle Systems | Not started (start here) | none |
| Autonomous Agents | Not started | none |
| Physics Libraries | Not started | none |
| Cellular Automata | Not started | none |
| Fractals | Not started | none |
| Evolutionary Computing | Not started | none |
| Neural Networks | Not started | none |
| Neuroevolution | Not started | none |

To add an example: follow the sketch structure and naming in [src/README.md](src/README.md), put the video's
`index=N` in the header comment, add a row to [FILE_GUIDE.md](FILE_GUIDE.md), and update this table when a chapter
is complete. Check the code compiles with `conda run -n natureofcode python -m py_compile src/*.py`.

## Installation and Running

Each sketch runs directly with Python; py5 also needs Java. The conda environment in `environment.yml` brings both.
See [SETUP_AND_RUN.md](SETUP_AND_RUN.md) for the steps, or
[py5coding.org/content/install.html](https://py5coding.org/content/install.html)
for the upstream py5 installation guide.

## Available Examples
See [FILE_GUIDE.md](FILE_GUIDE.md) for a complete list of examples and what they demonstrate.

## Tests
`test_scripts_compile.py` checks offline that every sketch in `src/` byte-compiles (nothing is run, since the sketches
open py5 windows): `conda run -n genai python -m pytest test_scripts_compile.py -q`.

## Credit and licence
Python ports of Daniel Shiffman's *The Nature of Code* examples; the original examples and the book remain his work.
The port itself is covered by the TeachingDataScience MIT licence (repository root).

## Disclaimer
The author gives no guarantee of the results of the program. It is just a fun script. Lot of improvements are still to be made. So, don’t depend on it at all.

