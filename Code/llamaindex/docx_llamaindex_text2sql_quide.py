"""Text-to-SQL over a small SQLite table (the file name keeps its historical spelling).

Docs: https://docs.llamaindex.ai/en/stable/examples/index_structs/struct_indices/SQLIndexDemo/
Model: local LM Studio server by default, local embeddings (see local_models.py).
"""
from sqlalchemy import Column, Integer, MetaData, String, Table, create_engine, insert, select

from llama_index.core import SQLDatabase

ROWS = [
    {"city_name": "Toronto", "population": 2930000, "country": "Canada"},
    {"city_name": "Tokyo", "population": 13960000, "country": "Japan"},
    {"city_name": "Chicago", "population": 2679000, "country": "United States"},
    {"city_name": "Seoul", "population": 9776000, "country": "South Korea"},
]

CITY_STATS_TEXT = (
    "This table gives information regarding the population and country of a"
    " given city.\nThe user will query with codewords, where 'foo' corresponds"
    " to population and 'bar'corresponds to city."
)


def build_database():
    """In-memory SQLite with a city_stats table, wrapped in LlamaIndex's SQLDatabase."""
    engine = create_engine("sqlite:///:memory:")
    metadata_obj = MetaData()
    city_stats_table = Table(
        "city_stats",
        metadata_obj,
        Column("city_name", String(16), primary_key=True),
        Column("population", Integer),
        Column("country", String(16), nullable=False),
    )
    metadata_obj.create_all(engine)
    with engine.begin() as connection:
        for row in ROWS:
            connection.execute(insert(city_stats_table).values(**row))
    return engine, city_stats_table, SQLDatabase(engine, include_tables=["city_stats"])


def show_table(engine, table):
    with engine.connect() as connection:
        print(connection.execute(select(table.c.city_name, table.c.population, table.c.country)).fetchall())


def query_engine_demo(sql_database, llm):
    """NLSQLTableQueryEngine: name the tables so the schema fits in the context window."""
    from llama_index.core.query_engine import NLSQLTableQueryEngine

    query_engine = NLSQLTableQueryEngine(sql_database=sql_database, tables=["city_stats"], llm=llm)
    print(query_engine.query("Which city has the highest population?"))


def table_retriever_demo(sql_database):
    """When the schemas do not fit, index them and retrieve the right table at query time."""
    from llama_index.core import VectorStoreIndex
    from llama_index.core.indices.struct_store.sql_query import SQLTableRetrieverQueryEngine
    from llama_index.core.objects import ObjectIndex, SQLTableNodeMapping, SQLTableSchema

    table_node_mapping = SQLTableNodeMapping(sql_database)
    table_schema_objs = [SQLTableSchema(table_name="city_stats", context_str=CITY_STATS_TEXT)]
    obj_index = ObjectIndex.from_objects(table_schema_objs, table_node_mapping, VectorStoreIndex)
    query_engine = SQLTableRetrieverQueryEngine(sql_database, obj_index.as_retriever(similarity_top_k=1))
    response = query_engine.query("Which city has the highest population?")
    print(response)
    print(response.metadata["result"])  # the raw result from SQLAlchemy


def retriever_demo(sql_database):
    """The SQL retriever on its own, then composed with a standard RetrieverQueryEngine."""
    from llama_index.core.query_engine import RetrieverQueryEngine
    from llama_index.core.retrievers import NLSQLRetriever

    question = "Return the top 5 cities (along with their populations) with the highest population."
    nl_sql_retriever = NLSQLRetriever(sql_database, tables=["city_stats"], return_raw=True)
    print(nl_sql_retriever.retrieve(question))

    query_engine = RetrieverQueryEngine.from_args(nl_sql_retriever)
    response = query_engine.query(question)
    print(response.metadata)
    print(str(response))


def main():
    from local_models import configure_settings

    llm, _ = configure_settings()
    engine, table, sql_database = build_database()
    show_table(engine, table)
    retriever_demo(sql_database)


if __name__ == "__main__":
    main()
