# TODO

- [ ] Screenshots or GIFs of a few sketches for the README (py5 opens a real window, so this is a manual step):
      for example `noc_2_6_gravitationalattraction.py`, `noc_3_5_b_springs.py`, `noc_3_4_b_pendulumsimulation.py`.
- [ ] Runs in the author's `genai` env instead of a separate one (author's choice, 2026-11-30): py5 0.10.11a0 and its
      new dependencies were installed with `pip --no-deps` (numpy and Pillow left as conda installed them) and a JDK 17
      sits in `~/.jdk`. `noc_1_1_vectors.py` ran and saved a frame. `noc_I_1_randomwalker`, `noc_2_2_applyingaforce`
      and `noc_3_4_b_pendulumsimulation` raised an error in `setup()` where they create their object, then hung
      until killed; find out whether the cause is the scripted runner or a py5 API change by running one directly.
      A harmless `ImportError ... _multiarray_umath` is also printed while sketches run.
- [ ] LinkedIn post: draft and banners are in `docs/`; review, export the chosen SVG to PNG, publish only on the
      author's go-ahead.
