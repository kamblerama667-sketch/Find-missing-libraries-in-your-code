# CodeLens Auditor

A single-file Python code & project auditor. Paste in (or upload) Python
source and an optional README, and it gives you back:

- A **function call-dependency graph** (interactive, pan/zoom, D3.js)
- **Circular dependency detection** via Tarjan's SCC algorithm
- **Cyclomatic complexity** scoring per function, with risk labels
- A **security scan** that's mostly AST-based (walks the real syntax tree,
  not just regex over text) — hardcoded secrets, missing cookie flags,
  unhashed passwords, `eval`/`exec` misuse, missing security middleware —
  plus a small, clearly-labeled textual layer for patterns that can hide
  inside string literals (vendor key prefixes, JWT misconfig)
- **README ↔ code cross-referencing** — flags claims ("has a database",
  "uses JWT") with no corresponding import or pattern in the code
- **Placeholder / AI-hallucination detection** — empty function bodies,
  `NotImplementedError`, TODO markers, dead/disconnected functions, no-op loops
- An optional **GLM-5.2 narrative** layer on top of all of the above

Every finding is tagged `structural` (verified against the real AST) or
`textual` (a pattern match, worth a manual look) — see **Known limitations**
below for what that distinction is protecting you from.

## Quick start

```bash
pip install -r requirements.txt
cp .env.example .env        # optional — only needed for the GLM-5.2 narrative
python app.py
```

Then open `http://localhost:8000`.

**Google Colab:** paste the entire contents of `app.py` into one cell and run
it. It detects Colab automatically, renders inline in the cell's output (no
`localhost` link to click), and auto-recovers if the port is already in use
from a previous run.

**Run the test suite:**
```bash
python app.py --selftest
```

## The GLM-5.2 key

The app is fully functional with **zero configuration** — every finding
above comes from deterministic AST/regex analysis with no API key at all.
If you want the extra narrative layer:

- Set `ZAI_API_KEY` in `.env` (never commit this — `.gitignore` already
  excludes it), **or**
- Paste a key directly into the field in the UI for a single session (it's
  sent to your own local backend for that request only, never written to
  disk, never logged)

The connection indicator in the UI only goes green after a real, verified
call to GLM-5.2 succeeds — not just because a key is present. Click "Test
Connection" any time to check without running a full audit.

**If a key has ever been pasted into a chat, a ticket, or committed to a
repo — even briefly — treat it as compromised and rotate it.**

## Known limitations

Being upfront about what this tool does *not* do well, so you know when to
double-check its output manually:

- **Single file only.** No multi-file or whole-project analysis.
- **README cross-referencing is a fixed keyword→library dictionary.** It has
  no real semantic understanding of what a README claims.
- **Call resolution is heuristic, not full symbol resolution.** `self.foo()`
  is matched to the same class's `foo` when unambiguous; a bare `foo()` call
  that could resolve to multiple unrelated same-named functions is left
  unresolved rather than guessed.
- **JWT misconfiguration checks remain textual**, not AST-based — the
  library API surface varies too much across PyJWT/python-jose/etc. for a
  robust structural check.
- **Textual-confidence findings can still be wrong** — they're pattern
  matches, which is exactly why they're labeled `textual` instead of
  `structural`. Verify before acting on them.

## Project structure

Everything is in `app.py` on purpose — it's built to be pasted into a single
Colab cell as easily as it runs as a normal local file. It embeds:
AST analysis engine → security scanner → README cross-referencer → optional
GLM-5.2 client → FastAPI routes → the frontend (HTML/CSS/JS with D3.js)
as one string, served directly.

```
.
├── app.py            # everything — backend + embedded frontend
├── requirements.txt
├── .env.example
├── .gitignore
└── LICENSE
```

## License

MIT — see `LICENSE`.
