# https://medium.com/data-science-in-your-pocket/graph-analytics-relationship-link-prediction-in-graphs-using-neo4j-79a81716e73a
# https://www.youtube.com/watch?v=3B6VjDtbsbw&t=2s

import os
import pandas as pd
from langchain_openai import ChatOpenAI
from langchain_community.graphs.networkx_graph import NetworkxEntityGraph
from langchain_community.chains.graph_qa.base import GraphQAChain

# Any OpenAI-compatible server. Default: LM Studio on this machine. For Groq, set
# LLM_BASE_URL=https://api.groq.com/openai/v1, LLM_API_KEY and LLM_MODEL (see console.groq.com/docs/models).
llm = ChatOpenAI(
    base_url=os.environ.get("LLM_BASE_URL", "http://localhost:1234/v1"),
    api_key=os.environ.get("LLM_API_KEY", "lm-studio"),
    model=os.environ.get("LLM_MODEL", "qwen/qwen3-1.7b"),
)


df = pd.read_csv("data/flight_network_spicejet.csv")
print(df.head())

def distance(x):
    if x < 500:
            return "near, short distance"
    elif x < 1000:
          return " double distance but not very close"
    else:
          return 'far away'

df['distance'] = df.apply(lambda x: distance(x['distance']),axis=1)

graph = NetworkxEntityGraph()

# Add nodes to the graph
for id, row in df.iterrows():
      graph.add_node(row['origin'])
      graph.add_node(row['destination'])

# Add Edges to the graph
for id, row in df.iterrows():
      graph._graph.add_edge(row['origin'],
                            row['destination'],
                            relation=row['distance'])

chain = GraphQAChain.from_llm(
    llm=llm, 
    graph=graph,
    verbose=True,
    allow_dangerous_requests=True,  # required by langchain_community: the LLM output is used to query the graph
)

question = """Places to visit near Hyderabad?"""
print(chain.invoke(question))

question = """Is Mumbai far away from Varanasi?"""
print(chain.invoke(question))