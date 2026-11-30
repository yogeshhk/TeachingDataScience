"""
Text-to-SQL agent for table chunks, shared by the LangChain and LlamaIndex pipelines.

The agent loads the table into a temporary SQLite file, asks an LLM for a SELECT query, runs it and formats the rows.
`generate` is any callable that takes a prompt string and returns the model's text, so the agent does not care which
framework wraps the LLM. Without it (or when the LLM fails) the agent falls back to `SELECT * ... LIMIT 5`.
"""
import logging
import os
import re
import sqlite3
import tempfile
from typing import Callable, Optional

import pandas as pd

from docling_parsing import TableChunk
from llm_config import clean_reply

logger = logging.getLogger(__name__)

TABLE_NAME = "query_table"
FALLBACK_SQL = f"SELECT * FROM {TABLE_NAME} LIMIT 5;"


def clean_sql(reply: str) -> str:
    """Pull a single SELECT statement out of a model reply; FALLBACK_SQL when there is none."""
    text = clean_reply(reply).replace("```sql", "```")
    fenced = re.search(r"```(.*?)```", text, flags=re.DOTALL)
    if fenced:
        text = fenced.group(1)
    match = re.search(r"(SELECT\b.*?)(;|$)", text, flags=re.IGNORECASE | re.DOTALL)
    if not match:
        return FALLBACK_SQL
    sql = match.group(1).strip()
    # read-only guard: no second statement and no write keywords
    if re.search(r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|ATTACH|PRAGMA)\b", sql, flags=re.IGNORECASE):
        return FALLBACK_SQL
    return sql + ";"


class TableQueryAgent:
    """Answers a natural-language question about one table through SQLite."""

    def __init__(self, generate: Optional[Callable[[str], str]] = None):
        self.generate = generate
        self.temp_db_path = None

    def query_table(self, table_chunk: TableChunk, query: str) -> str:
        try:
            self._create_temp_table(table_chunk)
            return self._execute_sql_query(self._generate_sql_query(table_chunk, query))
        except Exception as e:
            logger.error(f"Table query failed: {e}")
            return self._get_table_summary(table_chunk)
        finally:
            self._cleanup_temp_db()

    def _create_temp_table(self, table_chunk: TableChunk):
        fd, self.temp_db_path = tempfile.mkstemp(suffix=".db")
        os.close(fd)
        conn = sqlite3.connect(self.temp_db_path)
        try:
            df = pd.DataFrame(table_chunk.table_data, columns=table_chunk.headers or None)
            df.to_sql(TABLE_NAME, conn, index=False, if_exists="replace")
            conn.commit()
        finally:
            conn.close()

    def _generate_sql_query(self, table_chunk: TableChunk, query: str) -> str:
        if not self.generate:
            return FALLBACK_SQL
        prompt = (f"Table name: {TABLE_NAME}\n"
                  f"Columns: {', '.join(table_chunk.headers)}\n"
                  f"Sample rows: {table_chunk.table_data[:3]}\n\n"
                  f"Write one SQLite SELECT query that answers: {query}\n"
                  "Return only the SQL, no explanation. /no_think")
        try:
            sql = clean_sql(self.generate(prompt))
        except Exception as e:
            logger.warning(f"SQL generation failed: {e}")
            return FALLBACK_SQL
        logger.info(f"Generated SQL: {sql}")
        return sql

    def _execute_sql_query(self, sql_query: str) -> str:
        conn = sqlite3.connect(self.temp_db_path)
        try:
            cursor = conn.cursor()
            cursor.execute(sql_query)
            results = cursor.fetchall()
            columns = [d[0] for d in cursor.description]
        except Exception as e:
            logger.error(f"SQL execution failed: {e}")
            return f"Query execution failed: {e}"
        finally:
            conn.close()
        if not results:
            return "No results found for the query."
        header = " | ".join(columns)
        lines = [f"Query Results ({len(results)} rows):", header, "-" * len(header)]
        lines += [" | ".join(map(str, row)) for row in results[:10]]
        if len(results) > 10:
            lines.append(f"... and {len(results) - 10} more rows")
        return "\n".join(lines) + "\n"

    def _get_table_summary(self, table_chunk: TableChunk) -> str:
        summary = (f"Table Summary:\n- Rows: {table_chunk.num_rows}\n- Columns: {table_chunk.num_cols}\n"
                   f"- Headers: {', '.join(table_chunk.headers)}\n")
        if table_chunk.table_data:
            summary += f"- Sample data: {table_chunk.table_data[0]}\n"
        return summary

    def _cleanup_temp_db(self):
        if self.temp_db_path and os.path.exists(self.temp_db_path):
            try:
                os.unlink(self.temp_db_path)
            except OSError as e:
                logger.warning(f"Failed to clean up temp db: {e}")
        self.temp_db_path = None
