# Setup and Running Guide

This repository's examples run on `py5` (https://py5coding.org/), which wraps
Processing and requires a Java Virtual Machine in addition to Python.

## Prerequisites

- Python 3.10 or newer (tested with Python 3.13)
- Java 17 or newer (a non-headless JDK; Java 21+ preferred)

## Installation Instructions

Run every command from this folder, `TeachingDataScience/Code/natureofcode`. The environment is conda only
(TeachingDataScience rule): `environment.yml` brings Python, a Java 17 JDK (`openjdk`), `line_profiler` and `py5`.

```powershell
cd TeachingDataScience/Code/natureofcode
conda env create -f environment.yml
```

## Running the Examples

**Bouncing ball with vectors**

```powershell
conda run -n natureofcode python src/noc_1_1_vectors.py
```

If you see `ModuleNotFoundError: No module named 'py5'`, the command ran outside the `natureofcode` environment.

Quick sanity check without opening any windows (useful to confirm the codebase
compiles before running individual sketches, which open a GUI):

```powershell
python -m py_compile src/*.py
```
