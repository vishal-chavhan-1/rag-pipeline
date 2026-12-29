"""RAG Pipeline with Hybrid Search — FastAPI app.

Endpoints:
  GET  /health            service + index status
  POST /documents         ingest {name, text} (text / markdown)
  GET  /documents         list indexed documents
  POST /query             {question, top_k} -> grounded answer + citations
  POST /search            {question, top_k} -> raw ranked chunks (debug)

Runs fully offline with zero API keys. Sample documents in
sample_docs/ are auto-ingested on startup (LOAD_SAMPLE_DOCS=0 disables).
Set OPENAI_API_KEY to upgrade embeddings/answers to OpenAI models.

Run:  uvicorn app.main:app --reload
"""
import os
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field, field_validator

from .answers import answer_question, strip_leading_greeting
from .store import InMemoryStore

app = FastAPI(title="RAG Pipeline with Hybrid Search", version="1.0.0")
store = InMemoryStore()

SAMPLE_DIR = Path(__file__).resolve().parent.parent / "sample_docs"


def load_sample_docs() -> int:
    if os.getenv("LOAD_SAMPLE_DOCS", "1") == "0" or not SAMPLE_DIR.exists():
        return 0
    total = 0
    for path in sorted(SAMPLE_DIR.glob("*.md")) + sorted(SAMPLE_DIR.glob("*.txt")):
        if path.name not in store.documents:
            total += store.add_document(path.name, path.read_text(encoding="utf-8"))
    return total


load_sample_docs()


MAX_TEXT_CHARS = 2_000_000  # ~2 MB of text; prevents memory DoS


class IngestRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=200,
                      examples=["handbook.md"])
    text: str = Field(..., min_length=1, max_length=MAX_TEXT_CHARS)
    chunk_chars: int = Field(default=800, ge=50, le=20000)
    overlap_chars: int = Field(default=150, ge=0, le=10000)

    @field_validator("name")
    @classmethod
    def _clean_name(cls, value: str) -> str:
        name = value.strip()
        # Names are labels, never filesystem paths — reject traversal,
        # separators and control characters outright.
        if not name or name in {".", ".."} or "/" in name or "\\" in name \
                or any(ord(ch) < 32 for ch in name):
            raise ValueError("name must be a plain document name, e.g. notes.md")
        return name

    @field_validator("text")
    @classmethod
    def _text_not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("text must not be blank")
        return value


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=4000)
    top_k: int = Field(default=5, ge=1, le=20)

    @field_validator("question")
    @classmethod
    def _question_not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("question must not be blank")
        return value.strip()



LANDING_HTML = '''<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>RAG Pipeline — Hybrid Search Q&amp;A</title>
<meta name="description" content="RAG Pipeline by Vishal Chavhan — hybrid BM25 and embedding search with rank fusion, reranking and cited answers. Live demo, works offline with zero API keys.">
<meta property="og:title" content="RAG Pipeline — Hybrid Search Q&A">
<meta property="og:description" content="RAG Pipeline by Vishal Chavhan — hybrid BM25 and embedding search with rank fusion, reranking and cited answers. Live demo, works offline with zero API keys.">
<meta property="og:type" content="website">
<meta property="og:url" content="https://rag-pipeline.vishalchavhan.info/">
<meta name="twitter:card" content="summary">
<meta name="twitter:title" content="RAG Pipeline — Hybrid Search Q&A">
<meta name="twitter:description" content="RAG Pipeline by Vishal Chavhan — hybrid BM25 and embedding search with rank fusion, reranking and cited answers. Live demo, works offline with zero API keys."><style>
*{box-sizing:border-box}body{margin:0;font-family:Inter,system-ui,-apple-system,Segoe UI,Roboto,sans-serif;background:#0b0f17;color:#e6edf3;line-height:1.6}
.wrap{max-width:880px;margin:0 auto;padding:48px 20px 64px}
.badge{display:inline-block;padding:4px 12px;border:1px solid #2b3a52;border-radius:999px;color:#7ee0c3;font-size:13px;background:#101a2a}
h1{font-size:clamp(32px,6vw,52px);line-height:1.1;margin:18px 0 12px;letter-spacing:-.02em}
.sub{color:#9fb0c3;font-size:18px;max-width:680px}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:14px;margin:28px 0}
.card{background:#111827;border:1px solid #22314a;border-radius:16px;padding:18px}
.card b{color:#fff}.card p{color:#9fb0c3;margin:6px 0 0;font-size:15px}
.demo{background:#0f1726;border:1px solid #22314a;border-radius:20px;padding:22px;margin-top:10px}
label{font-weight:600;display:block;margin-bottom:8px}
.row{display:flex;gap:10px;flex-wrap:wrap}
input{flex:1;min-width:220px;background:#0b1220;border:1px solid #2b3a52;color:#fff;border-radius:12px;padding:14px 16px;font-size:16px;outline:none}
input:focus{border-color:#2dd4bf}
button{background:#14b8a6;color:#04211d;border:0;border-radius:12px;padding:14px 24px;font-size:16px;font-weight:700;cursor:pointer}
button:disabled{opacity:.55;cursor:wait}
.chips{display:flex;gap:8px;flex-wrap:wrap;margin:14px 0 4px}
.chip{background:#16233a;color:#bcd0e8;border:1px solid #2b3a52;padding:8px 14px;border-radius:999px;font-size:14px;font-weight:500}
.chip:hover{border-color:#2dd4bf;color:#fff}
.out{margin-top:18px;display:none}
.answer{background:#0b1220;border:1px solid #22314a;border-left:4px solid #2dd4bf;border-radius:12px;padding:16px 18px;white-space:pre-wrap}
.meta{color:#7d90aa;font-size:13px;margin-top:10px}
.src{background:#0b1220;border:1px solid #1e2c44;border-radius:12px;padding:12px 16px;margin-top:10px}
.src b{color:#7ee0c3}.src p{color:#9fb0c3;margin:4px 0 0;font-size:14px}
.err{border-left-color:#f87171!important}
.links{margin-top:28px;display:flex;gap:18px;flex-wrap:wrap}
a{color:#5eead4;text-decoration:none}a:hover{text-decoration:underline}
footer{color:#64748b;margin-top:36px;font-size:14px}
.spin{display:inline-block;width:16px;height:16px;border:2px solid #2b3a52;border-top-color:#2dd4bf;border-radius:50%;animation:s .7s linear infinite;vertical-align:-3px;margin-right:8px}
@keyframes s{to{transform:rotate(360deg)}}
</style></head><body>
<div class="wrap">
<span class="badge">Live demo &middot; Python &middot; FastAPI</span>
<h1>RAG Pipeline<br>Hybrid Search Q&amp;A</h1>
<p class="sub">LLM answers hallucinate. I built hybrid retrieval — BM25 written from scratch + dense embeddings, fused with Reciprocal Rank Fusion and reranking — so every answer is grounded in your documents, cited, and honest when nothing relevant is found.</p>
<div class="grid">
<div class="card"><b>Hybrid search</b><p>Keyword (BM25) + semantic (embeddings) retrieval, rank-fused.</p></div>
<div class="card"><b>Cited answers</b><p>Every claim traces back to a source chunk, shown below.</p></div>
<div class="card"><b>No hallucination</b><p>Irrelevant question? It says so instead of making things up.</p></div>
</div>
<div class="demo">
<label for="q">Ask the indexed documents</label>
<div class="row"><input id="q" placeholder="e.g. How many days of annual leave do employees get?" onkeydown="if(event.key==='Enter')ask()">
<button id="btn" onclick="ask()">Ask</button></div>
<div class="chips">
<button class="chip" onclick="sample(this)">How many days of annual leave do employees get?</button>
<button class="chip" onclick="sample(this)">What does the Nimbus Notes Pro plan cost?</button>
<button class="chip" onclick="sample(this)">Can we deploy manually on a Friday afternoon?</button>
</div>
<div class="out" id="out"></div>
</div>
<div class="links"><a href="/docs">API docs</a><a href="/health">Health</a>
<a href="https://github.com/vishal-chavhan-1/rag-pipeline">GitHub source</a>
<a href="https://vishalchavhan.info">Portfolio</a></div>
<footer>Built by Vishal Chavhan &middot; Pune, India</footer>
</div>
<script>
const out=document.getElementById('out'),btn=document.getElementById('btn'),q=document.getElementById('q');
function esc(s){const d=document.createElement('div');d.textContent=s;return d.innerHTML}
function sample(el){q.value=el.textContent.trim();ask()}
async function ask(){
 const question=q.value.trim(); if(!question){q.focus();return}
 btn.disabled=true; out.style.display='block';
 out.innerHTML='<div class="answer"><span class="spin"></span>Searching documents…</div>';
 try{
  const r=await fetch('/query',{method:'POST',headers:{'Content-Type':'application/json'},
   body:JSON.stringify({question:question,top_k:5})});
  if(!r.ok) throw new Error('Request failed ('+r.status+'). Please try again.');
  const d=await r.json();
  let h='<div class="answer">'+esc(d.answer||'No answer returned.')+'</div>';
  if(d.sources&&d.sources.length){
   h+='<div class="meta">Sources</div>';
   d.sources.forEach(s=>{h+='<div class="src"><b>['+s.citation+'] '+esc(s.doc_name)+'</b>'+
    ' <span class="meta">score '+Number(s.score).toFixed(3)+'</span><p>'+esc(s.text)+'</p></div>'});
  }
  out.innerHTML=h;
 }catch(e){out.innerHTML='<div class="answer err">'+esc(e.message||'Something went wrong. Please try again.')+'</div>'}
 btn.disabled=false;
}
</script></body></html>'''


@app.get('/', response_class=HTMLResponse, include_in_schema=False)
def landing():
    return LANDING_HTML

@app.get("/health")
def health():
    return {"status": "ok", **store.stats()}


@app.post("/documents", status_code=201)
def ingest(req: IngestRequest):
    chunks = store.add_document(req.name, req.text,
                                req.chunk_chars, req.overlap_chars)
    if chunks == 0:
        raise HTTPException(422, "No chunkable text in document")
    return {"document": req.name, "chunks_indexed": chunks,
            "total_chunks": len(store.chunks)}


@app.get("/documents")
def list_documents():
    with store._lock:
        items = sorted(store.documents.items())
    return {"documents": [{"name": name, "chunks": count}
                          for name, count in items]}


@app.post("/search")
def search(req: QueryRequest):
    hits = store.search(req.question, top_k=req.top_k)
    return {"question": req.question, "hits": [{
        "chunk_id": h.chunk.chunk_id, "doc_name": h.chunk.doc_name,
        "score": h.score, "dense_score": h.dense_score,
        "bm25_score": h.bm25_score, "rrf_score": h.rrf_score,
        "text": h.chunk.text,
    } for h in hits]}


@app.post("/query")
def query(req: QueryRequest):
    question = strip_leading_greeting(req.question)
    hits = store.search(question, top_k=req.top_k)
    result = answer_question(question, hits)
    return {"question": req.question, **result}
