# Graph Neural Networks (GNN)

Python scripts and notebooks covering Graph Neural Networks using PyTorch Geometric (PyG), with applications to molecular property prediction and knowledge graphs.

## Sub-projects

| Directory | Description |
|-----------|-------------|
| `pyg/` | PyTorch Geometric tutorials: GCN, GAT, GraphSAGE, message passing |
| `odsc2021-sujitpal/` | ODSC 2021 workshop by Sujit Pal: link prediction and node classification |
| `gnn-project-deepfindr/` | End-to-end GNN project from the Deepfindr series |
| `molecule-deepfindr/` | Molecular property prediction on graph-structured chemical data |

## Setup

`pyg/` has no `environment.yml`; its `README.md` describes the `genai` conda environment and the
PyG install steps (PyG needs torch and CUDA versions that match; see pyg.org/install).
`molecule-deepfindr/` has its own `environment.yml`:

```bash
conda env create -f molecule-deepfindr/environment.yml
conda activate genai
```

## Key Concepts

- Graph representation: nodes, edges, node features, edge attributes
- Message passing: aggregate neighbour features → update node embedding
- GCN / GAT / GraphSAGE for node classification and link prediction
- Global pooling for graph-level property prediction (molecular graphs)
- Captum for GNN explainability

## Attribution

Most of this folder is adapted from other authors' tutorials, kept for study. Only the ODSC folder carries its own
LICENSE file; the table gives the licence stated upstream for the other sources.

| Author or source | Folder | Files | Licence |
|---|---|---|---|
| Sujit Pal, ODSC West 2021 tutorial "Deep Learning with Graphs" | `odsc2021-sujitpal/` | `gnn_*.py` (scripts derived from the tutorial notebooks), `01-gnn-basics.md`, `05-gnn-extensions.md`, `figures/` | Apache 2.0 (`odsc2021-sujitpal/LICENSE`) |
| DeepFindr (YouTube series on GNNs for molecules) | `gnn-project-deepfindr/` | the whole project: `dataset*.py`, `model.py`, `train.py`, `oversample_data.py`, `dashboard.py`, `predict.py` | **no licence stated (all rights reserved by default)**: [deepfindr/gnn-project](https://github.com/deepfindr/gnn-project) |
| DeepFindr ("Hands on with Graph Neural Networks" Colab) | `molecule-deepfindr/` | `deepfindr_graphneuralnets.py`, `deepfindr_knowledge_graphs_gnn.py` | to verify: the Colab notebook linked in `molecule-deepfindr/README.md` could not be checked, and no code repository of [deepfindr on GitHub](https://github.com/deepfindr) states a licence |
| Not named in the files (they follow the examples in the PyG documentation) | `pyg/` | `gnn_*.py`, `pytorch_*.py` | source to identify |
| MoleculeNet (HIV, ESOL), Planetoid (Cora), OGB (ogbg-molhiv) | `*/data/`, `molecule-deepfindr/esol/` | downloaded datasets | each dataset's own terms |

Licences were checked against the upstream repositories on 2026-11-30. "No licence stated" means the author keeps all
rights by default: the code may be read and linked to, but copying or adapting it needs the author's permission.

## Generated files

Almost every `.pt` and `.csv` file here is a dataset download or a cache that a script rebuilds on its first run:

- `.pt` files (all of them) sit in PyG `processed/` folders: the tensor cache that a PyG `Dataset` writes after
  reading `raw/`. Delete a `processed/` folder and the next run rebuilds it.
- `odsc2021-sujitpal/data/random_graphs/raw/*.csv` (node and edge lists for the random graphs) are written by
  `gnn_custom_dataset.py`, which deletes and regenerates them on every run.
- `odsc2021-sujitpal/data/cora/` and `data/ogbg_molhiv/` are downloaded by `Planetoid` and OGB;
  `molecule-deepfindr/esol/` by `MoleculeNet`.
- `gnn-project-deepfindr/data/raw/HIV_train_oversampled.csv` is written by `oversample_data.py`; `HIV_train.csv`
  and `HIV_test.csv` are its MoleculeNet inputs.
- The PNG files under `pyg/plots/`, `odsc2021-sujitpal/plots/` and `molecule-deepfindr/` are script outputs too; the
  sub-folder READMEs show them, so they stay.

## Tests

`test_notebooks_syntax.py` byte-compiles every `.py` script here without running it (there are no notebooks in this
folder at present, so the notebook check reports as skipped). From the repo's `Code/` folder:

```bash
conda run -n genai python -m pytest gnn -q
```

## References

- [PyTorch Geometric Docs](https://pytorch-geometric.readthedocs.io/)
- [CS224W: Machine Learning with Graphs](http://web.stanford.edu/class/cs224w/)
