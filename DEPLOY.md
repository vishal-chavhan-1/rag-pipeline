# Deploy — RAG Pipeline with Hybrid Search

Free madhe live karayche 2 options. Donhi madhe Dockerfile toch
chalto — app `$PORT` var bind hoto (Render swata PORT deto,
Hugging Face sathi 7860).

## Option 1: Render (recommended, ~5 min)
1. [render.com](https://render.com) var GitHub ne login kar (free, card nahi)
2. **New → Blueprint** → he repo connect kar → **Apply**
   (`render.yaml` sagla setup karto: free plan, Docker, /health check)
3. Deploy zala ki URL milel: `https://rag-pipeline.onrender.com`
4. Env vars `render.yaml` madhe already ahet — free Pollinations
   provider default ahe, key/card nahi lagat.

**Free tier limit:** 15 min idle nantar instance zopto, pudhcha
request ~50 second cold start gheto. Demo/resume sathi theek ahe.

## Option 2: Hugging Face Space (Docker, free)
1. [huggingface.co/new-space](https://huggingface.co/new-space) →
   SDK: **Docker** → blank template
2. Repo che files Space madhe push kar (Dockerfile sah)
3. Space chya README chya var he frontmatter taka:

```yaml
---
title: RAG Pipeline with Hybrid Search
emoji: 🔎
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
---
```

4. Space Settings → Variables madhe taka:
   `PORT=7860`, `OPENAI_BASE_URL=https://text.pollinations.ai`,
   `OPENAI_API_KEY=free`, model var (khali bagh)
5. URL: `https://huggingface.co/spaces/<username>/rag-pipeline`

Model env var: llm-gateway/multi-agent = `OPENAI_MODEL=openai`,
rag-pipeline = `OPENAI_CHAT_MODEL=openai`.

## Lakshat thev
- Store in-memory ahe: free instance spin-down/restart zala ki
  ingest kelele docs jatat, pan sample docs pratyek start var
  auto-load hotat (`LOAD_SAMPLE_DOCS=1`) — demo nehmi ready.
- Pollinations var embeddings nahit, mhanun `USE_OPENAI_EMBEDDINGS`
  ON karu nako. Hashing embeddings + BM25 hybrid search chalto.
- Free provider rate-limit zala tar answers extractive mode madhe
  yetat (citations sah) — demo tutat nahi.

## Local check
```bash
docker build -t rag-pipeline . && docker run -e PORT=7860 -p 7860:7860 rag-pipeline
curl localhost:7860/health
```
