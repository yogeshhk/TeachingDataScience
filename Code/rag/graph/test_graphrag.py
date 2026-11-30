"""
Tests for graphrag helper functions.
The distance() function is extracted from graphrag_langchain_spicejet.py for isolated testing.
"""
import pytest


def distance(x):
    """Categorize flight distance, copied from graphrag_langchain_spicejet.py."""
    if x < 500:
        return "near, short distance"
    elif x < 1000:
        return " double distance but not very close"
    else:
        return 'far away'


class TestDistanceFunction:
    def test_below_500_is_near(self):
        assert distance(100) == "near, short distance"
        assert distance(499) == "near, short distance"

    def test_boundary_500_is_medium(self):
        assert distance(500) == " double distance but not very close"

    def test_between_500_and_1000(self):
        assert distance(750) == " double distance but not very close"
        assert distance(999) == " double distance but not very close"

    def test_boundary_1000_is_far(self):
        assert distance(1000) == 'far away'

    def test_above_1000_is_far(self):
        assert distance(5000) == 'far away'

    def test_zero_is_near(self):
        assert distance(0) == "near, short distance"


class TestGraphragImports:
    def test_networkx_importable(self):
        import networkx as nx
        g = nx.Graph()
        g.add_node("A")
        g.add_node("B")
        g.add_edge("A", "B", relation="near, short distance")
        assert g.number_of_nodes() == 2
        assert g.number_of_edges() == 1

    def test_langchain_openai_importable(self):
        from langchain_openai import ChatOpenAI
        assert ChatOpenAI is not None

    def test_graph_classes_importable(self):
        # The exact imports the two scripts use; LangChain 1.x moved them out of `langchain.chains`.
        from langchain_community.chains.graph_qa.base import GraphQAChain
        from langchain_community.graphs.index_creator import GraphIndexCreator
        from langchain_community.graphs.networkx_graph import NetworkxEntityGraph
        assert GraphQAChain and GraphIndexCreator and NetworkxEntityGraph

    def test_dbpedia_helpers_offline(self):
        """dbpedia/ helpers import without SPARQLWrapper, gensim or a model download."""
        import os
        import sys

        import numpy as np

        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "dbpedia"))
        import clustering_with_predicate_suggestion as cps

        onto = cps.NS_ONTOLOGY
        tbox = {"birth date": {onto + "birthDate", onto + "1stValue"}}  # names must start with a letter
        assert cps.to_uri("birth date", tbox) == [onto + "birthDate"]
        centers, labels = cps.cluster_embeddings(np.array([[0.0, 0.0], [0.1, 0.0], [5.0, 5.0], [5.1, 5.0]]),
                                                 n_clusters=2)
        assert centers.shape == (2, 2) and labels[0] == labels[1] != labels[2]

    def test_pandas_importable(self):
        import pandas as pd
        df = pd.DataFrame({"origin": ["HYD"], "destination": ["BOM"], "distance": [600]})
        df["distance_label"] = df["distance"].apply(distance)
        assert df["distance_label"].iloc[0] == " double distance but not very close"
