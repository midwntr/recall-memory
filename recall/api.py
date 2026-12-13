from __future__ import annotations

from datetime import datetime, timezone

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from .service import MemoryService
from .store import Store, open_store


def now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class IngestRequest(BaseModel):
    message: str = Field(min_length=1)
    sent_at: str | None = None
    session_id: str = "web"


class ForgetRequest(BaseModel):
    subject: str = Field(min_length=1)
    at_time: str | None = None


def create_app(service: MemoryService | None = None, store: Store | None = None) -> FastAPI:
    app = FastAPI(title="Recall", version="0.1.0")
    app.state.store = store or open_store()
    app.state.service = service or MemoryService(app.state.store)

    def svc() -> MemoryService:
        return app.state.service

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "backend": type(app.state.store).__name__}

    @app.post("/users/{user}/ingest")
    def ingest(user: str, request: IngestRequest) -> dict:
        result = svc().ingest(user, request.message, request.sent_at or now_iso(),
                             request.session_id)
        return {
            "message_id": result.message_id,
            "decisions": [d.__dict__ for d in result.decisions],
            "applied": list(result.applied),
        }

    @app.get("/users/{user}/search")
    def search(
        user: str,
        q: str = Query(min_length=1),
        at: str | None = None,
        mode: str = "hybrid",
    ) -> dict:
        at_time = at or now_iso()
        result = svc().search(user, q, at_time, mode=mode)
        return {
            "query": q,
            "at_time": at_time,
            "tokens": result.tokens,
            "context": result.context,
            "facts": [
                {
                    "fact_id": hit.fact.fact_id,
                    "subject": hit.fact.subject,
                    "value": hit.fact.value,
                    "valid_from": hit.fact.valid_from,
                    "valid_to": hit.fact.valid_to,
                    "temporary": hit.fact.is_temporary,
                    "score": hit.score,
                }
                for hit in result.facts
            ],
        }

    @app.get("/users/{user}/answer")
    def answer(
        user: str,
        q: str = Query(min_length=1),
        at: str | None = None,
        mode: str = "hybrid",
    ) -> dict:
        at_time = at or now_iso()
        result = svc().answer(user, q, at_time, mode=mode)
        return {
            "answer": result.text,
            "unknown": result.unknown,
            "tokens": result.tokens,
            "facts_used": [
                {"subject": f.subject, "value": f.value, "fact_id": f.fact_id}
                for f in result.facts
            ],
        }

    @app.post("/users/{user}/forget")
    def forget(user: str, request: ForgetRequest) -> dict:
        removed = svc().forget(user, request.subject, request.at_time or now_iso())
        return {"removed": removed, "subject": request.subject}

    @app.get("/users/{user}/export")
    def export(user: str) -> dict:
        return svc().export(user)

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        return UI_HTML

    return app


UI_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Recall - assistant memory</title>
<style>
  :root { color-scheme: light dark; }
  body { font-family: ui-sans-serif, system-ui, sans-serif; max-width: 820px;
         margin: 2rem auto; padding: 0 1rem; line-height: 1.45; }
  h1 { font-size: 1.4rem; margin-bottom: .25rem; }
  .sub { opacity: .7; margin-top: 0; }
  .row { display: flex; gap: .5rem; margin: .5rem 0; }
  input, textarea, button { font: inherit; padding: .45rem .6rem; border-radius: 6px;
         border: 1px solid #8884; background: transparent; color: inherit; }
  input, textarea { flex: 1; }
  button { cursor: pointer; }
  #log { border: 1px solid #8884; border-radius: 8px; padding: .75rem; min-height: 220px;
         display: flex; flex-direction: column; gap: .6rem; }
  .msg { padding: .45rem .6rem; border-radius: 6px; white-space: pre-wrap; }
  .user { background: #3b82f622; align-self: flex-end; max-width: 80%; }
  .bot { background: #10b98122; max-width: 85%; }
  .facts { font-size: .85rem; opacity: .8; margin-top: .2rem; }
  .facts li { margin: .1rem 0; }
  .unknown { font-style: italic; opacity: .8; }
  code { background: #8882; padding: 0 .25rem; border-radius: 4px; }
</style>
</head>
<body>
<h1>Recall</h1>
<p class="sub">Assistant memory that updates, expires and forgets. Facts used are listed under each answer.</p>
<div class="row">
  <input id="user" value="demo" aria-label="user">
  <input id="at" aria-label="as of time" placeholder="as of (optional, e.g. 2025-03-01T00:00:00Z)">
</div>
<div class="row">
  <input id="forget" placeholder="forget subject: diet, location, everything ...">
  <button onclick="forgetFact()">Forget</button>
</div>
<div id="log"></div>
<div class="row">
  <textarea id="text" rows="2" placeholder="Tell me something or ask a question. Enter sends."></textarea>
  <button onclick="send()">Send</button>
</div>
<script>
const log = document.getElementById('log');
function el(id) { return document.getElementById(id); }
function add(text, cls, facts, unknown) {
  const div = document.createElement('div');
  div.className = 'msg ' + cls;
  div.textContent = text;
  if (facts && facts.length) {
    const ul = document.createElement('ul');
    ul.className = 'facts';
    facts.forEach(f => {
      const li = document.createElement('li');
      li.textContent = f.subject + ': ' + f.value + (f.temporary ? ' (temporary)' : '');
      ul.appendChild(li);
    });
    div.appendChild(ul);
  }
  if (unknown) { div.classList.add('unknown'); }
  log.appendChild(div);
  log.scrollTop = log.scrollHeight;
}
function atParam() {
  const at = el('at').value.trim();
  return at ? '&at=' + encodeURIComponent(at) : '';
}
async function send() {
  const text = el('text').value.trim();
  if (!text) return;
  const user = el('user').value.trim() || 'demo';
  el('text').value = '';
  add(text, 'user');
  const looksLikeQuestion = /\\?$/.test(text) || /^(where|what|who|when|do|does|is|are|how)\\b/i.test(text);
  if (!looksLikeQuestion) {
    const res = await fetch('/users/' + encodeURIComponent(user) + '/ingest', {
      method: 'POST', headers: {'content-type': 'application/json'},
      body: JSON.stringify({message: text})
    });
    const data = await res.json();
    const summary = (data.decisions || []).map(d => d.action + ' ' + d.subject + (d.value ? ': ' + d.value : '')).join(', ');
    add('Remembered. ' + (summary || 'Nothing to store.'), 'bot');
    return;
  }
  const res = await fetch('/users/' + encodeURIComponent(user) + '/answer?q=' + encodeURIComponent(text) + atParam());
  const data = await res.json();
  add(data.answer, 'bot', data.facts_used, data.unknown);
}
async function forgetFact() {
  const subject = el('forget').value.trim();
  if (!subject) return;
  const user = el('user').value.trim() || 'demo';
  const res = await fetch('/users/' + encodeURIComponent(user) + '/forget', {
    method: 'POST', headers: {'content-type': 'application/json'},
    body: JSON.stringify({subject})
  });
  const data = await res.json();
  el('forget').value = '';
  add('Forgot ' + data.subject + ' (' + data.removed + ' fact(s) removed from text, embeddings and caches).', 'bot');
}
el('text').addEventListener('keydown', e => {
  if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); send(); }
});
</script>
</body>
</html>
"""

