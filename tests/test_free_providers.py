"""Free-provider base URL + embeddings fallback (Pollinations has no
embeddings endpoint, so failure must degrade to hashing, not crash)."""
from app.answers import openai_chat_url
from app.embeddings import HashingEmbedder, OpenAIEmbedder, ResilientEmbedder


def test_pollinations_bare_host_normalised(monkeypatch):
    monkeypatch.setenv("OPENAI_BASE_URL", "https://text.pollinations.ai")
    assert openai_chat_url() == \
        "https://text.pollinations.ai/openai/chat/completions"
    monkeypatch.delenv("OPENAI_BASE_URL")
    assert openai_chat_url() == "https://api.openai.com/v1/chat/completions"


def test_embeddings_failure_falls_back_to_hashing(monkeypatch):
    def boom(self, texts):
        raise RuntimeError("no embeddings endpoint")
    monkeypatch.setattr(OpenAIEmbedder, "embed_many", boom)
    emb = ResilientEmbedder(OpenAIEmbedder())
    vec = emb.embed("paid annual leave policy")
    assert len(vec) == HashingEmbedder.dim  # hashing dim
    assert "fallback" in emb.name
    # Second call uses hashing directly, no exception.
    assert len(emb.embed_many(["a", "b"])) == 2
