# DBpedia: Neural Extraction Framework (GSoC 2024)

Material from the Google Summer of Code 2024 project "Towards a Neural Extraction Framework" for
DBpedia, which aims to improve structured-data extraction from Wikipedia with machine learning. The
framework itself lives upstream at
[dbpedia/neural-extraction-framework](https://github.com/dbpedia/neural-extraction-framework); this
folder holds two teaching files only.

| File | Purpose |
|---|---|
| `clustering_with_predicate_suggestion.py` | Clustering with predicate suggestion script |
| `dbpedia_Week_3_2_SPARQL_DBpedia.ipynb` | Notebook on querying DBpedia with SPARQL |

There is no `environment.yml` here; the files are read-and-adapt examples. The script needs
`sentence-transformers`, `scikit-learn` and `pandas`, plus `SPARQLWrapper` (to query DBpedia, network) and `gensim`
(vector search) for a full run; those two are imported only where they are used, so the helpers import and are tested
(in `../test_graphrag.py`) without them. A full run writes `models/dbpedia-ontology.vectors` beside the script.

## Credit

- Student: Abdulsobur Oyewale
- Mentors: tsoru, zoe, yogesh
- Organization: DBpedia, under Google Summer of Code 2024

## Resources

- [Project announcement on the DBpedia forum](https://forum.dbpedia.org/t/towards-a-neural-extraction-framework-gsoc-2024/2735)
- [SPARQL query editor](https://dbpedia.org/sparql)
- [DBpedia Extraction Framework](https://github.com/dbpedia/extraction-framework)
- [Student's GSoC 2024 blog](https://github.com/smilingprogrammer/GSoC-2024-blog/tree/main)
