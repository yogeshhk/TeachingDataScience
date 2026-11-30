"""Offline tests for qa_generator.py: the LLM client is mocked; the sample PDF is read locally."""
import json
import os
import sys
from unittest.mock import MagicMock

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import qa_generator as qg  # noqa: E402


def fake_client(*replies):
    client = MagicMock()
    responses = []
    for text in replies:
        r = MagicMock()
        r.choices[0].message.content = text
        responses.append(r)
    client.chat.completions.create.side_effect = responses
    return client


class TestParsePairs:
    def test_plain_list(self):
        assert qg.parse_pairs('[{"question": "Q?", "answer": "A"}]') == [{"question": "Q?", "answer": "A"}]

    def test_think_and_fence_and_chatter(self):
        reply = '<think>plan</think>Here you go:\n```json\n[{"question": "Q1", "answer": "A1"}]\n```'
        assert qg.parse_pairs(reply) == [{"question": "Q1", "answer": "A1"}]

    def test_dict_wrapper_and_incomplete_items(self):
        reply = '{"pairs": [{"question": "Q", "answer": "A"}, {"question": "no answer"}, "junk"]}'
        assert qg.parse_pairs(reply) == [{"question": "Q", "answer": "A"}]

    def test_garbage(self):
        assert qg.parse_pairs("sorry") == []
        assert qg.parse_pairs(None) == []

    def test_unicode_kept(self):
        reply = json.dumps([{"question": "कोण?", "answer": "गृह विभाग"}],
                           ensure_ascii=False)
        assert qg.parse_pairs(reply)[0]["answer"] == "गृह विभाग"


class TestChunkText:
    def test_short_text_one_chunk(self):
        assert qg.chunk_text("a\n\nb") == ["a\nb"]

    def test_respects_max_chars(self):
        text = "\n\n".join(["x" * 40] * 10)
        chunks = qg.chunk_text(text, max_chars=100)
        assert len(chunks) > 1 and all(len(c) <= 100 for c in chunks)
        assert sum(c.count("x") for c in chunks) == 400

    def test_long_single_line_split(self):
        chunks = qg.chunk_text("y" * 250, max_chars=100)
        assert [len(c) for c in chunks] == [100, 100, 50]

    def test_empty(self):
        assert qg.chunk_text("   ") == []


class TestGenerator:
    def test_lm_studio_defaults(self, monkeypatch):
        for var in ("LLM_BASE_URL", "LLM_API_KEY", "LLM_MODEL"):
            monkeypatch.delenv(var, raising=False)
        assert qg.llm_settings() == ("http://localhost:1234/v1", "lm-studio", "qwen/qwen3-1.7b")
        assert qg.QAPairGenerator(client=MagicMock()).model == "qwen/qwen3-1.7b"

    def test_generate_builds_prompt_and_parses(self):
        client = fake_client('[{"question": "Who issued it?", "answer": "Home Department"}]')
        pairs = qg.QAPairGenerator(client=client, model="m").generate("The Home Department issued this.", n=1)
        assert pairs == [{"question": "Who issued it?", "answer": "Home Department"}]
        kwargs = client.chat.completions.create.call_args.kwargs
        assert kwargs["model"] == "m"
        assert "exactly 1 pairs" in kwargs["messages"][0]["content"]
        assert "The Home Department issued this." in kwargs["messages"][0]["content"]

    def test_llm_error_gives_empty_list(self):
        client = MagicMock()
        client.chat.completions.create.side_effect = ConnectionError("down")
        assert qg.QAPairGenerator(client=client).generate("text") == []

    def test_pairs_tagged_with_chunk(self):
        client = fake_client('[{"question": "Q1", "answer": "A1"}]', '[{"question": "Q2", "answer": "A2"}]')
        gen = qg.QAPairGenerator(client=client, max_chars=50)
        pairs = gen.generate_from_text("a" * 40 + "\n\n" + "b" * 40, n_per_chunk=1)
        assert [(p["question"], p["chunk"]) for p in pairs] == [("Q1", 0), ("Q2", 1)]


class TestSampleAndCli:
    def test_sample_pdf_has_marathi_text(self):
        text = qg.load_text(qg.SAMPLE)
        assert sum(1 for c in text if "ऀ" <= c <= "ॿ") > 500

    def test_txt_file(self, tmp_path):
        p = tmp_path / "doc.txt"
        p.write_text("hello", encoding="utf-8")
        assert qg.load_text(p) == "hello"

    def test_main_writes_json(self, tmp_path):
        client = fake_client('[{"question": "Q", "answer": "A"}]')
        out = tmp_path / "pairs.json"
        doc = tmp_path / "doc.txt"
        doc.write_text("Some document text.", encoding="utf-8")
        pairs = qg.main([str(doc), "-n", "1", "-o", str(out)], generator=qg.QAPairGenerator(client=client))
        assert pairs == [{"question": "Q", "answer": "A", "chunk": 0}]
        assert json.loads(out.read_text(encoding="utf-8")) == pairs

    def test_data_folder_holds_only_the_sample(self):
        assert sorted(os.listdir(os.path.join(HERE, "data"))) == ["202306051714265729.pdf"]
