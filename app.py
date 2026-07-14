"""
CodeLens Auditor — single-file AI Code & Project Auditor
==========================================================

Run:
    pip install fastapi uvicorn pydantic openai
    export ZAI_API_KEY="your-key-here"        # optional, enables GLM-5.2 narrative
    python app.py

Then open http://localhost:8000

Upload a .py file (or paste code) and optionally a README, and get back a
dependency graph, complexity scoring, security findings, README-vs-code
cross-referencing, and placeholder/hallucination detection.

SECURITY NOTE
-------------
This file deliberately does NOT contain any hardcoded API key. The GLM-5.2
client reads its key from the ZAI_API_KEY environment variable at runtime.
Never hardcode API keys in source you intend to commit to git — a key baked
into a public repo will be scraped and abused, usually within minutes.
If a key has ever been pasted into a chat, ticket, or committed to a repo
(even briefly), treat it as compromised and rotate it.
"""

from __future__ import annotations

import ast
import os
import re
import textwrap
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Optional

from fastapi import FastAPI
from fastapi.responses import HTMLResponse, JSONResponse, Response
from pydantic import BaseModel, Field

try:
    from openai import OpenAI
    _OPENAI_SDK_AVAILABLE = True
except ImportError:
    _OPENAI_SDK_AVAILABLE = False

try:
    import pandas as pd
    _PANDAS_AVAILABLE = True
except ImportError:
    _PANDAS_AVAILABLE = False  # CSV export endpoint degrades to a clear error if missing; Colab has it by default

ZAI_API_KEY = os.environ.get("ZAI_API_KEY", "").strip()
ZAI_BASE_URL = os.environ.get("ZAI_BASE_URL", "https://integrate.api.nvidia.com/v1")
ZAI_MODEL = os.environ.get("ZAI_MODEL", "z-ai/glm-5.2")

# GLM-5.2 on NVIDIA's NIM endpoint is a reasoning model: it can spend a large
# chunk of its token budget on internal reasoning before emitting any visible
# content. A small max_tokens can make a call come back completely empty —
# with no exception at all — which looks identical to "nothing happened."
# These are generous by default and overridable via env vars.
ZAI_VERIFY_MAX_TOKENS = int(os.environ.get("ZAI_VERIFY_MAX_TOKENS", "512"))
ZAI_NARRATIVE_MAX_TOKENS = int(os.environ.get("ZAI_NARRATIVE_MAX_TOKENS", "2048"))
ZAI_REQUEST_TIMEOUT = float(os.environ.get("ZAI_REQUEST_TIMEOUT", "45"))

_glm_client: Optional["OpenAI"] = None
if _OPENAI_SDK_AVAILABLE and ZAI_API_KEY:
    _glm_client = OpenAI(base_url=ZAI_BASE_URL, api_key=ZAI_API_KEY, timeout=ZAI_REQUEST_TIMEOUT)


def _stream_glm_chat(client: "OpenAI", prompt: str, max_tokens: int) -> str:
    """
    Calls GLM-5.2 with streaming enabled and accumulates only the visible
    `delta.content` chunks — mirroring the exact chunk-safety pattern
    (getattr with None-checks) confirmed to work against NVIDIA's NIM
    endpoint for this model. Reasoning-only deltas (if the API sends them
    under a separate field) are naturally skipped since we only read
    `.content`, matching that reference implementation.

    Non-streaming calls to reasoning models on this endpoint can silently
    return empty content once the token budget is spent on reasoning before
    any answer text — streaming avoids depending on that single final blob
    and lets us accumulate whatever content actually comes through.
    """
    completion = client.chat.completions.create(
        model=ZAI_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=1,
        top_p=1,
        max_tokens=max_tokens,
        seed=42,
        stream=True,
    )
    pieces: list[str] = []
    for chunk in completion:
        if not getattr(chunk, "choices", None):
            continue
        if len(chunk.choices) == 0 or getattr(chunk.choices[0], "delta", None) is None:
            continue
        delta = chunk.choices[0].delta
        content = getattr(delta, "content", None)
        if content is not None:
            pieces.append(content)
    return "".join(pieces)


def verify_glm_connection(override_api_key: str = "") -> dict:
    """
    Make one real request to GLM-5.2 to confirm the key actually works —
    not just that a key string is present, and not just that the HTTP call
    didn't throw. A call that returns zero visible content (token budget
    burned entirely on reasoning) is treated as NOT connected, since that's
    indistinguishable from broken as far as the user is concerned.

    Returns {"connected": bool, "message": str}.
    """
    key = (override_api_key or "").strip() or ZAI_API_KEY

    if not key:
        return {"connected": False, "message": "No API key provided or configured."}
    if not _OPENAI_SDK_AVAILABLE:
        return {"connected": False, "message": "The 'openai' package isn't installed on the server. Run: pip install openai"}

    try:
        client = OpenAI(base_url=ZAI_BASE_URL, api_key=key, timeout=ZAI_REQUEST_TIMEOUT)
        text = _stream_glm_chat(client, "Reply with the single word: pong", ZAI_VERIFY_MAX_TOKENS)
        if not text.strip():
            return {
                "connected": False,
                "message": (
                    f"The API call succeeded but returned no visible text within "
                    f"{ZAI_VERIFY_MAX_TOKENS} tokens — GLM-5.2 may have used the "
                    f"whole budget on internal reasoning. Try raising "
                    f"ZAI_VERIFY_MAX_TOKENS (e.g. to 1500)."
                ),
            }
        return {"connected": True, "message": f"Connected to {ZAI_MODEL}."}
    except Exception as e:
        return {"connected": False, "message": f"{type(e).__name__}: {e}"}


def call_glm_narrative(code_summary: str, readme: str, findings_summary: str,
                        override_api_key: str = "") -> tuple[str, bool]:
    """
    Ask GLM-5.2 to produce a short human-readable audit narrative that
    cross-references the README's claims against what the AST actually found.

    Returns (narrative_text, connected). `connected` is True only if the API
    call genuinely succeeded AND produced visible content — this is the real
    source of truth for whether the UI should show the connection indicator
    as "on". Falls back to a clear status message if no API key is
    configured or the call fails — this app must remain fully functional
    (heuristic-only) without any LLM access.

    `override_api_key`, if provided, is used for this single request instead
    of the ZAI_API_KEY environment variable. It is never written to disk,
    never logged, and never persisted — it lives only for the duration of
    this function call.
    """
    client = _glm_client
    override_api_key = (override_api_key or "").strip()

    if override_api_key:
        if not _OPENAI_SDK_AVAILABLE:
            return "LLM narrative unavailable — the 'openai' package isn't installed. Run: pip install openai", False
        try:
            client = OpenAI(base_url=ZAI_BASE_URL, api_key=override_api_key, timeout=ZAI_REQUEST_TIMEOUT)
        except Exception as e:
            return f"LLM narrative unavailable — could not initialize client with the provided key: {e}", False

    if client is None:
        return (
            "LLM narrative skipped — no API key configured. Set the ZAI_API_KEY "
            "environment variable, or paste a key into the field in the UI. "
            "All findings below come from deterministic AST/regex analysis only."
        ), False

    prompt = textwrap.dedent(f"""
        You are a senior code auditor. Compare the README's claims against the
        actual parsed code structure below. Be concise (max 200 words). Call out
        specific mismatches, don't restate the whole input.

        README:
        {readme[:4000] or "(no README provided)"}

        PARSED CODE STRUCTURE:
        {code_summary[:4000]}

        DETERMINISTIC FINDINGS ALREADY DETECTED:
        {findings_summary[:2000]}

        Give a short auditor's verdict in plain prose.
    """).strip()

    try:
        content = _stream_glm_chat(client, prompt, ZAI_NARRATIVE_MAX_TOKENS)
        if not content.strip():
            return (
                f"GLM-5.2 responded with no visible text within "
                f"{ZAI_NARRATIVE_MAX_TOKENS} tokens — it may have used the whole "
                f"budget on internal reasoning. Try raising ZAI_NARRATIVE_MAX_TOKENS. "
                f"Findings below are still fully valid (they're deterministic, not AI-generated)."
            ), False
        return content, True
    except Exception as e:
        return f"LLM narrative unavailable — request to {ZAI_MODEL} failed: {e}", False




# ──────────────────────────────────────────────────────────────────────────
#  AST ANALYSIS ENGINE
# ──────────────────────────────────────────────────────────────────────────
@dataclass
class FunctionInfo:
    name: str                    # bare name, e.g. "login"
    qualified_name: str          # scope path, e.g. "UserService.login" or just "login"
    class_name: Optional[str]    # enclosing class, or None for module-level
    lineno: int
    end_lineno: int
    args: list = field(default_factory=list)
    complexity: int = 1
    loc: int = 0
    has_docstring: bool = False
    calls: list = field(default_factory=list)   # resolved qualified names
    decorators: list = field(default_factory=list)
    source: str = ""
    is_visitor_method: bool = False   # visit_*/generic_visit — used via ast.NodeVisitor dispatch
    is_placeholder: bool = False
    placeholder_reasons: list = field(default_factory=list)


class _ScopeCollector(ast.NodeVisitor):
    """
    Walks the tree maintaining a scope stack (class and function names), so
    each FunctionDef/AsyncFunctionDef can be recorded under a qualified path
    instead of just its bare name. This is what makes same-named methods in
    different classes distinguishable instead of colliding in a flat dict.
    """
    def __init__(self, source: str):
        self.source = source
        self.stack: list[str] = []
        self.functions: dict[str, FunctionInfo] = {}
        self.nodes: dict[str, ast.AST] = {}
        self.order: list[str] = []  # qualified names in source order

    def _qualify(self, name: str) -> str:
        return ".".join(self.stack + [name]) if self.stack else name

    def visit_ClassDef(self, node: ast.ClassDef):
        self.stack.append(node.name)
        self.generic_visit(node)
        self.stack.pop()

    def _visit_func(self, node):
        qname = self._qualify(node.name)
        class_name = self.stack[-1] if self.stack else None
        seg = ast.get_source_segment(self.source, node) or ""
        info = FunctionInfo(
            name=node.name,
            qualified_name=qname,
            class_name=class_name,
            lineno=node.lineno,
            end_lineno=getattr(node, "end_lineno", node.lineno),
            args=[a.arg for a in node.args.args],
            loc=len(seg.splitlines()),
            has_docstring=ast.get_docstring(node) is not None,
            source=seg,
            is_visitor_method=(node.name.startswith("visit_") or node.name == "generic_visit"),
            decorators=self._decorator_names(node),
        )
        self.functions[qname] = info
        self.nodes[qname] = node
        self.order.append(qname)

        self.stack.append(node.name)
        self.generic_visit(node)
        self.stack.pop()

    @staticmethod
    def _decorator_names(node) -> list:
        names = []
        for dec in node.decorator_list:
            if isinstance(dec, ast.Name):
                names.append(dec.id)
            elif isinstance(dec, ast.Attribute):
                names.append(dec.attr)
            elif isinstance(dec, ast.Call):
                fn = dec.func
                names.append(fn.attr if isinstance(fn, ast.Attribute) else getattr(fn, "id", "call"))
        return names

    visit_FunctionDef = _visit_func
    visit_AsyncFunctionDef = _visit_func


class CodeAnalyzer:
    def __init__(self, source: str):
        self.source = source
        self.tree: Optional[ast.AST] = None
        self.functions: dict[str, FunctionInfo] = {}
        self.nodes: dict[str, ast.AST] = {}
        self.edges: dict[str, set] = defaultdict(set)
        self.imports: set[str] = set()
        self.import_froms: set[str] = set()
        self._by_bare_name: dict[str, list[str]] = defaultdict(list)

    def analyze(self) -> dict:
        try:
            self.tree = ast.parse(self.source)
        except SyntaxError as e:
            return {"ok": False, "error": f"SyntaxError: {e.msg} (line {e.lineno})"}

        self._collect_imports()
        self._collect_functions()
        self._compute_complexity()
        self._build_call_graph()
        self._detect_placeholders()
        sccs = self._tarjan_scc()
        circular = [g for g in sccs if len(g) > 1]

        return {
            "ok": True,
            "summary": self._summary(),
            "functions": [self._fn_payload(f) for f in self.functions.values()],
            "edges": [{"from": s, "to": d} for s, ds in self.edges.items() for d in ds],
            "circular_groups": circular,
            "imports": sorted(self.imports),
        }

    # ------------------------------------------------------------------
    def _collect_imports(self):
        for node in ast.walk(self.tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.imports.add(alias.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom) and node.module:
                self.imports.add(node.module.split(".")[0])
                for alias in node.names:
                    self.import_froms.add(alias.name)

    def _collect_functions(self):
        collector = _ScopeCollector(self.source)
        collector.visit(self.tree)
        self.functions = collector.functions
        self.nodes = collector.nodes
        for qname, info in self.functions.items():
            self._by_bare_name[info.name].append(qname)

    def _compute_complexity(self):
        for qname, info in self.functions.items():
            info.complexity = self._cyclomatic_complexity(self.nodes[qname])

    def _cyclomatic_complexity(self, fnode) -> int:
        score = 1
        for node in ast.walk(fnode):
            if isinstance(node, (ast.If, ast.For, ast.AsyncFor, ast.While,
                                  ast.ExceptHandler, ast.With, ast.AsyncWith)):
                score += 1
            elif isinstance(node, ast.BoolOp):
                score += len(node.values) - 1
            elif isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
                score += len(node.generators)
        return score

    # ------------------------------------------------------------------
    #  Call graph — resolves calls to qualified names using a same-class-
    #  first heuristic. This is NOT full symbol resolution (that needs a
    #  type checker), but it's honest about its limits: genuinely ambiguous
    #  calls (multiple unrelated classes sharing a method name, called in a
    #  way we can't attribute) are left unresolved rather than guessed.
    # ------------------------------------------------------------------
    def _build_call_graph(self):
        for qname, finfo in self.functions.items():
            fnode = self.nodes[qname]
            outer = self
            caller_class = finfo.class_name

            class CallVisitor(ast.NodeVisitor):
                def visit_Call(inner_self, n):
                    resolved = outer._resolve_call_target(n, caller_class)
                    if resolved and resolved != qname:
                        outer.edges[qname].add(resolved)
                        finfo.calls.append(resolved)
                    inner_self.generic_visit(n)

            CallVisitor().visit(fnode)

    def _resolve_call_target(self, call_node: ast.Call, caller_class: Optional[str]) -> Optional[str]:
        func = call_node.func
        bare_name = None
        is_self_call = False

        if isinstance(func, ast.Name):
            bare_name = func.id
        elif isinstance(func, ast.Attribute):
            bare_name = func.attr
            if isinstance(func.value, ast.Name) and func.value.id in ("self", "cls"):
                is_self_call = True

        if not bare_name or bare_name not in self._by_bare_name:
            return None

        candidates = self._by_bare_name[bare_name]

        # self.foo() / cls.foo() inside a class -> prefer that class's own method
        if is_self_call and caller_class:
            same_class = f"{caller_class}.{bare_name}"
            if same_class in candidates:
                return same_class

        # bare foo() -> prefer a module-level function (no class) of that name
        if not is_self_call:
            module_level = [c for c in candidates if "." not in c]
            if module_level:
                return module_level[0]

        # exactly one candidate anywhere -> unambiguous, safe to use
        if len(candidates) == 1:
            return candidates[0]

        # multiple same-named methods across unrelated classes, no way to
        # attribute this call confidently -> don't guess
        return None

    # ------------------------------------------------------------------
    #  Placeholder / AI-hallucination detection
    # ------------------------------------------------------------------
    _PLACEHOLDER_NAME_RE = re.compile(
        r'^(foo|bar|baz|temp\w*|test\d+|dummy\w*|placeholder\w*|example\w*|todo\w*|xxx\w*)$',
        re.IGNORECASE,
    )
    _ENTRY_POINT_DECORATORS = {"route", "get", "post", "put", "delete", "patch", "app", "on_event", "task"}
    _ENTRY_POINT_NAMES = {"main", "run", "__init__", "__main__"}

    def _detect_placeholders(self):
        for qname, finfo in self.functions.items():
            reasons = []
            fnode = self.nodes[qname]
            body = fnode.body

            meaningful = [n for n in body if not (
                isinstance(n, ast.Expr) and isinstance(getattr(n, "value", None), ast.Constant)
                and isinstance(n.value.value, str)
            )]
            if len(meaningful) == 1 and isinstance(meaningful[0], ast.Pass):
                reasons.append("body is empty (only `pass`)")

            for n in ast.walk(fnode):
                if isinstance(n, ast.Raise) and isinstance(n.exc, ast.Call):
                    fn = n.exc.func
                    if (isinstance(fn, ast.Name) and fn.id == "NotImplementedError") or \
                       (isinstance(fn, ast.Attribute) and fn.attr == "NotImplementedError"):
                        reasons.append("raises NotImplementedError")
                        break

            if re.search(r'#\s*(TODO|FIXME|XXX)\b', finfo.source, re.IGNORECASE):
                reasons.append("contains TODO/FIXME marker")

            if self._PLACEHOLDER_NAME_RE.match(finfo.name):
                reasons.append(f"name '{finfo.name}' looks like a placeholder/scratch name")

            # Methods used via ast.NodeVisitor's dynamic dispatch (visit_Call,
            # generic_visit, etc.) are invoked through name-based getattr
            # lookup at runtime, not a literal call expression anywhere in
            # the source — so they'll always look "disconnected" to a static
            # call-graph, even though they fire on every tree walk. Excluding
            # them here fixes exactly the false positive found during
            # self-audit.
            is_entry = (
                finfo.name in self._ENTRY_POINT_NAMES
                or any(d.lower() in self._ENTRY_POINT_DECORATORS for d in finfo.decorators)
                or finfo.name.startswith("test_")
                or finfo.is_visitor_method
            )
            called_by_someone = any(qname in others for others in self.edges.values())
            if not is_entry and not finfo.calls and not called_by_someone and len(self.functions) > 1:
                reasons.append("disconnected — never called and calls nothing else")

            for n in ast.walk(fnode):
                if isinstance(n, (ast.For, ast.While)):
                    has_effect = any(
                        isinstance(sub, (ast.Call, ast.Assign, ast.AugAssign, ast.Return, ast.Yield))
                        for sub in ast.walk(n) if sub is not n
                    )
                    if not has_effect:
                        reasons.append("contains a loop with no observable side effect")
                        break

            if reasons:
                finfo.is_placeholder = True
                finfo.placeholder_reasons = reasons

    # ------------------------------------------------------------------
    def _tarjan_scc(self):
        index_counter = [0]
        stack, lowlink, index, on_stack = [], {}, {}, {}
        result = []

        for start in self.functions:
            if start in index:
                continue
            call_stack = [(start, iter(self.edges.get(start, [])))]
            index[start] = lowlink[start] = index_counter[0]
            index_counter[0] += 1
            stack.append(start)
            on_stack[start] = True

            while call_stack:
                v, children = call_stack[-1]
                try:
                    w = next(children)
                    if w not in index:
                        index[w] = lowlink[w] = index_counter[0]
                        index_counter[0] += 1
                        stack.append(w)
                        on_stack[w] = True
                        call_stack.append((w, iter(self.edges.get(w, []))))
                    elif on_stack.get(w):
                        lowlink[v] = min(lowlink[v], index[w])
                except StopIteration:
                    call_stack.pop()
                    if call_stack:
                        parent = call_stack[-1][0]
                        lowlink[parent] = min(lowlink[parent], lowlink[v])
                    if lowlink[v] == index[v]:
                        scc = []
                        while True:
                            w = stack.pop()
                            on_stack[w] = False
                            scc.append(w)
                            if w == v:
                                break
                        result.append(scc)
        return result

    # ------------------------------------------------------------------
    def _fn_payload(self, f: FunctionInfo) -> dict:
        return {
            "name": f.name,
            "qualified_name": f.qualified_name,
            "class_name": f.class_name,
            "lineno": f.lineno,
            "args": f.args,
            "complexity": f.complexity,
            "risk": self._risk_label(f.complexity),
            "loc": f.loc,
            "has_docstring": f.has_docstring,
            "calls": sorted(set(f.calls)),
            "decorators": f.decorators,
            "is_visitor_method": f.is_visitor_method,
            "is_placeholder": f.is_placeholder,
            "placeholder_reasons": f.placeholder_reasons,
        }

    @staticmethod
    def _risk_label(complexity: int) -> str:
        if complexity <= 5:
            return "low"
        if complexity <= 10:
            return "moderate"
        return "high"

    def _summary(self) -> dict:
        lines = self.source.splitlines()
        n_funcs = len(self.functions)
        documented = sum(1 for f in self.functions.values() if f.has_docstring)
        comment_lines = len([l for l in lines if l.strip().startswith("#")])
        avg_complexity = (
            round(sum(f.complexity for f in self.functions.values()) / n_funcs, 2)
            if n_funcs else 0
        )
        return {
            "total_lines": len(lines),
            "function_count": n_funcs,
            "avg_complexity": avg_complexity,
            "docstring_coverage": round(documented / n_funcs, 2) if n_funcs else 0,
            "comment_ratio": round(comment_lines / max(len(lines), 1), 3),
        }


# ──────────────────────────────────────────────────────────────────────────
#  SECURITY SCANNER
# ──────────────────────────────────────────────────────────────────────────
# ══════════════════════════════════════════════════════════════════════════
#  STRUCTURAL (AST-based) CHECKS
# ══════════════════════════════════════════════════════════════════════════
_SECRET_NAME_RE = re.compile(r'(api[_-]?key|apikey|secret|token|access[_-]?key|password|passwd|pwd)', re.IGNORECASE)
_PLACEHOLDER_VALUE_RE = re.compile(
    r'(your[_-]?|xxx|changeme|<.*>|\{\{.*\}\}|placeholder|example|insert[_-]?|replace[_-]?|'
    r'here$|notreal|isnotareal|fake|dummy|sample|todo)',
    re.IGNORECASE,
)
_PASSWORD_PARAM_RE = re.compile(r'\b(password|passwd|pwd)\b', re.IGNORECASE)


class _SecurityVisitor(ast.NodeVisitor):
    def __init__(self):
        self.findings: list[dict] = []
        self.handles_passwords = False
        self.middleware_registered: set[str] = set()

    def visit_Assign(self, node: ast.Assign):
        for target in node.targets:
            if not isinstance(target, ast.Name):
                continue
            if not _SECRET_NAME_RE.search(target.id):
                continue
            if isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
                value = node.value.value
                if len(value) < 4:
                    continue
                if _PLACEHOLDER_VALUE_RE.search(value) or _PLACEHOLDER_VALUE_RE.search(target.id):
                    self.findings.append({
                        "severity": "low", "confidence": "structural",
                        "category": "hardcoded-secret",
                        "message": f"'{target.id}' is assigned a string on line {node.lineno} that "
                                   f"looks like a placeholder (not a real secret) — verify it isn't live.",
                        "line": node.lineno,
                    })
                else:
                    self.findings.append({
                        "severity": "high", "confidence": "structural",
                        "category": "hardcoded-secret",
                        "message": f"'{target.id}' is hardcoded to a literal string on line {node.lineno}. "
                                   f"Move to an environment variable or secrets manager — never commit credentials.",
                        "line": node.lineno,
                    })
        self.generic_visit(node)

    def visit_FunctionDef(self, node):
        self._check_password_params(node)
        self.generic_visit(node)

    def visit_AsyncFunctionDef(self, node):
        self._check_password_params(node)
        self.generic_visit(node)

    def _check_password_params(self, node):
        for a in node.args.args:
            if _PASSWORD_PARAM_RE.search(a.arg):
                self.handles_passwords = True

    def visit_Call(self, node: ast.Call):
        # eval()/exec() — real calls only, not the word appearing in prose
        if isinstance(node.func, ast.Name) and node.func.id in ("eval", "exec"):
            self.findings.append({
                "severity": "high", "confidence": "structural",
                "category": "dangerous-call",
                "message": f"Real {node.func.id}() call on line {node.lineno} — if any part of the "
                           f"argument comes from user input, this is a code-injection risk.",
                "line": node.lineno,
            })

        # response.set_cookie(...) — inspect the actual keyword values
        if isinstance(node.func, ast.Attribute) and node.func.attr == "set_cookie":
            kwargs = {kw.arg: kw.value for kw in node.keywords if kw.arg}
            self._check_cookie_flag(kwargs, "httponly", node.lineno,
                                     "vulnerable to XSS-based theft")
            self._check_cookie_flag(kwargs, "secure", node.lineno,
                                     "will be sent over plain HTTP")

        # app.add_middleware(SomeMiddleware, ...)
        if isinstance(node.func, ast.Attribute) and node.func.attr == "add_middleware":
            if node.args and isinstance(node.args[0], ast.Name):
                self.middleware_registered.add(node.args[0].id)

        self.generic_visit(node)

    def _check_cookie_flag(self, kwargs, flag_name, lineno, risk_text):
        val = kwargs.get(flag_name)
        is_true = isinstance(val, ast.Constant) and val.value is True
        if not is_true:
            self.findings.append({
                "severity": "moderate", "confidence": "structural",
                "category": "cookie-flags",
                "message": f"set_cookie(...) call on line {lineno} doesn't set "
                           f"'{flag_name}=True' — {risk_text}.",
                "line": lineno,
            })


_MIDDLEWARE_HINTS = {
    "CORSMiddleware": "CORS policy",
    "TrustedHostMiddleware": "trusted host validation",
    "HTTPSRedirectMiddleware": "HTTPS enforcement",
    "SessionMiddleware": "signed session handling",
}
_HASH_LIBS = {"bcrypt", "passlib", "argon2", "hashlib"}


def scan_security_structural(tree: ast.AST, imports: set[str]) -> list[dict]:
    visitor = _SecurityVisitor()
    visitor.visit(tree)
    findings = list(visitor.findings)

    if visitor.handles_passwords and not (_HASH_LIBS & imports):
        findings.append({
            "severity": "high", "confidence": "structural",
            "category": "missing-dependency",
            "message": "A function parameter named like a password was found, but no hashing "
                       "library (bcrypt / passlib / argon2 / hashlib) is imported — "
                       "passwords may be stored or compared in plaintext.",
            "line": None,
        })

    is_web_app = bool({"fastapi", "flask", "django", "starlette"} & imports)
    if is_web_app:
        for mw, desc in _MIDDLEWARE_HINTS.items():
            if mw not in visitor.middleware_registered:
                findings.append({
                    "severity": "low", "confidence": "structural",
                    "category": "missing-middleware",
                    "message": f"No app.add_middleware({mw}, ...) call found — this app has "
                               f"no {desc}. Consider adding it if the service is internet-facing.",
                    "line": None,
                })

    return findings


# ══════════════════════════════════════════════════════════════════════════
#  TEXTUAL (regex) SUPPLEMENTARY CHECKS — kept small and high-signal only
# ══════════════════════════════════════════════════════════════════════════
_TEXTUAL_SECRET_PATTERNS = [
    ("AWS access key",            re.compile(r'''AKIA[0-9A-Z]{16}''')),
    ("Vendor-prefixed key",       re.compile(r'''["'](sk-|nvapi-|ghp_|xox[baprs]-)[A-Za-z0-9_\-]{10,}["']''')),
    ("Private key block",        re.compile(r'''-----BEGIN (RSA |EC )?PRIVATE KEY-----''')),
]


def scan_security_textual(source: str) -> list[dict]:
    """
    Supplementary pass for secrets that can hide inside a string literal an
    AST walk won't recurse into (e.g. a JS template embedded in an HTML
    string). Deliberately narrow: only patterns distinctive enough that
    they're very unlikely to appear in ordinary prose or comments.
    """
    findings = []
    lines = source.splitlines()
    for i, line in enumerate(lines, 1):
        stripped = line.strip()
        if stripped.startswith("#"):
            continue  # skip comments — cuts down on docstring/comment noise
        for label, pattern in _TEXTUAL_SECRET_PATTERNS:
            if pattern.search(line):
                findings.append({
                    "severity": "high", "confidence": "textual",
                    "category": "hardcoded-secret",
                    "message": f"{label} pattern matched on line {i}. This is a text-pattern "
                               f"match (not AST-verified) — could be inside a string literal "
                               f"rather than live code. Verify manually.",
                    "line": i,
                })
    return findings


def scan_security_jwt_textual(source: str) -> list[dict]:
    """
    JWT misconfig checks remain textual (see module docstring), but must
    require the terms to actually appear TOGETHER, not just independently
    anywhere in the whole file — the previous version checked for
    "verify_signature" and "false" as two unrelated whole-file substring
    tests, which trivially matched this scanner's OWN detection code (the
    word "verify_signature" in the condition below, plus "false" appearing
    anywhere else in a multi-thousand-line file). A proximity-bound regex
    fixes that the same way the AST checks fixed the others.
    """
    findings = []
    if re.search(r'verify_signature["\']?\s*[:=]\s*False', source, re.IGNORECASE):
        findings.append({
            "severity": "high", "confidence": "textual",
            "category": "jwt-misconfig",
            "message": "JWT signature verification looks disabled (found the verification flag "
                       "set to Python's falsy boolean near 'verify_signature') — tokens may not be validated.",
            "line": None,
        })
    if re.search(r'algorithms?\s*=\s*[\[\'"]*none[\]\'"]*', source, re.IGNORECASE):
        findings.append({
            "severity": "high", "confidence": "textual",
            "category": "jwt-misconfig",
            "message": "JWT 'none' algorithm pattern matched — this allows forged, unsigned "
                       "tokens to be accepted.",
            "line": None,
        })
    return findings


def scan_security(source: str, tree: ast.AST, imports: set[str]) -> list[dict]:
    """Combined entry point: structural checks + narrow textual supplements."""
    findings = scan_security_structural(tree, imports)
    findings += scan_security_textual(source)
    findings += scan_security_jwt_textual(source)
    return findings



# ──────────────────────────────────────────────────────────────────────────
#  README ↔ CODE CROSS-REFERENCER
# ──────────────────────────────────────────────────────────────────────────
_FEATURE_SIGNALS = {
    "database":       ["sqlite3", "sqlalchemy", "psycopg2", "pymongo", "peewee", "asyncpg", "django"],
    "authentication":  ["jwt", "oauth", "authlib", "flask_login", "passport", "session"],
    "jwt":            ["jwt", "pyjwt", "jose"],
    "caching":        ["redis", "memcache", "diskcache", "cachetools"],
    "encryption":     ["cryptography", "bcrypt", "fernet", "hashlib", "nacl"],
    "rest api":       ["fastapi", "flask", "django", "starlette", "aiohttp"],
    "graphql":        ["graphene", "strawberry", "ariadne"],
    "testing":        ["pytest", "unittest", "nose"],
    "docker":         ["docker"],
    "async":          ["asyncio", "aiohttp", "trio"],
    "websocket":      ["websockets", "socketio"],
    "email":          ["smtplib", "sendgrid", "mailgun"],
    "task queue":     ["celery", "rq", "dramatiq"],
    "logging":        ["logging", "loguru", "structlog"],
}


def cross_reference_readme(readme: str, imports: set[str], source: str) -> list[dict]:
    if not readme.strip():
        return []

    readme_lower = readme.lower()
    results = []
    for feature, signal_libs in _FEATURE_SIGNALS.items():
        if not re.search(r'\b' + re.escape(feature) + r'\b', readme_lower):
            continue
        found = bool(set(signal_libs) & imports) or any(sig in source.lower() for sig in signal_libs)
        results.append({
            "claim": feature,
            "status": "found" if found else "missing",
            "detail": (
                f"README mentions '{feature}' and matching code/imports were found."
                if found else
                f"README claims '{feature}' but no related import or pattern "
                f"({', '.join(signal_libs)}) was found in the source."
            ),
        })
    return results



#  PYDANTIC SCHEMAS
# ──────────────────────────────────────────────────────────────────────────
class AuditRequest(BaseModel):
    code: str = Field(..., description="Python source code to audit")
    readme: str = Field("", description="Project README text to cross-reference")
    api_key: str = Field("", description="Optional per-request GLM-5.2 key, overrides ZAI_API_KEY")


class FunctionReport(BaseModel):
    name: str
    qualified_name: str
    class_name: Optional[str] = None
    lineno: int
    args: list[str]
    complexity: int
    risk: str
    loc: int
    has_docstring: bool
    calls: list[str]
    decorators: list[str]
    is_visitor_method: bool = False
    is_placeholder: bool
    placeholder_reasons: list[str]


class SecurityFinding(BaseModel):
    severity: str
    confidence: str = "structural"  # "structural" (AST-verified) or "textual" (pattern match)
    category: str
    message: str
    line: Optional[int] = None


class ReadmeMismatch(BaseModel):
    claim: str
    status: str
    detail: str


class AuditSummary(BaseModel):
    total_lines: int
    function_count: int
    avg_complexity: float
    docstring_coverage: float
    comment_ratio: float


class AuditResponse(BaseModel):
    ok: bool
    error: Optional[str] = None
    summary: Optional[AuditSummary] = None
    functions: list[FunctionReport] = []
    edges: list[dict] = []
    circular_groups: list[list[str]] = []
    security_findings: list[SecurityFinding] = []
    readme_mismatches: list[ReadmeMismatch] = []
    placeholder_count: int = 0
    ai_narrative: Optional[str] = None
    glm_enabled: bool = False
    glm_connected: bool = False  # True only if the GLM-5.2 call in this audit actually succeeded


class VerifyKeyRequest(BaseModel):
    api_key: str = Field("", description="Key to test; falls back to ZAI_API_KEY if blank")


# ──────────────────────────────────────────────────────────────────────────


# ──────────────────────────────────────────────────────────────────────────
#  FASTAPI APP
# ──────────────────────────────────────────────────────────────────────────
app = FastAPI(title="CodeLens Auditor", version="2.1.0")


@app.get("/", response_class=HTMLResponse)
def root():
    return HTMLResponse(content=FRONTEND_HTML)


@app.get("/api/health")
def health():
    return {"status": "ok", "glm_configured": _glm_client is not None}


@app.post("/api/verify-key")
def verify_key(payload: VerifyKeyRequest):
    """
    Makes one real, minimal call to GLM-5.2 to confirm the given (or
    server-configured) key actually works. This is the only endpoint that
    should ever cause the UI's connection indicator to turn green.
    """
    try:
        result = verify_glm_connection(override_api_key=payload.api_key)
        return JSONResponse(content=result)
    except Exception as e:
        return JSONResponse(
            status_code=500,
            content={"connected": False, "message": f"Unexpected server error: {type(e).__name__}: {e}"},
        )


@app.post("/api/audit", response_model=AuditResponse)
def audit(payload: AuditRequest):
    try:
        code = payload.code
        readme = payload.readme
        api_key = payload.api_key

        if not code.strip():
            return JSONResponse(status_code=400, content={"ok": False, "error": "No code provided."})

        if len(code.encode("utf-8")) > 300_000:
            return JSONResponse(status_code=413, content={"ok": False, "error": "Source too large (300KB limit)."})

        analyzer = CodeAnalyzer(code)
        result = analyzer.analyze()

        if not result["ok"]:
            return JSONResponse(status_code=422, content=result)

        imports = set(analyzer.imports)
        security_findings = scan_security(code, analyzer.tree, imports)
        readme_mismatches = cross_reference_readme(readme, imports, code)
        placeholder_count = sum(1 for f in result["functions"] if f["is_placeholder"])

        findings_summary = (
            f"{len(security_findings)} security finding(s), "
            f"{len(readme_mismatches)} README claim(s) checked "
            f"({sum(1 for m in readme_mismatches if m['status']=='missing')} missing), "
            f"{placeholder_count} placeholder/disconnected function(s), "
            f"{len(result['circular_groups'])} circular dependency group(s)."
        )
        code_summary = (
            f"{result['summary']['function_count']} functions, "
            f"avg complexity {result['summary']['avg_complexity']}, "
            f"imports: {', '.join(sorted(imports)) or 'none'}."
        )

        narrative, connected = call_glm_narrative(code_summary, readme, findings_summary, override_api_key=api_key)

        response = {
            "ok": True,
            "summary": result["summary"],
            "functions": result["functions"],
            "edges": result["edges"],
            "circular_groups": result["circular_groups"],
            "security_findings": security_findings,
            "readme_mismatches": readme_mismatches,
            "placeholder_count": placeholder_count,
            "ai_narrative": narrative,
            "glm_enabled": bool(api_key.strip()) or _glm_client is not None,
            "glm_connected": connected,  # only true if the call above genuinely succeeded
        }
        return JSONResponse(content=response)

    except Exception as e:
        # Never let an unexpected error vanish into a generic 500 — the
        # frontend surfaces this "error" field directly, so it has to say
        # what actually broke, not just "audit failed".
        import traceback
        traceback.print_exc()  # full traceback still lands in the server console/log
        return JSONResponse(
            status_code=500,
            content={"ok": False, "error": f"Unexpected server error: {type(e).__name__}: {e}"},
        )


@app.post("/api/export-csv")
def export_csv(payload: AuditRequest):
    """
    Re-runs the deterministic (non-LLM) analysis and returns the three
    result tables — functions, security findings, README cross-reference —
    as a downloadable zip of CSVs, built with pandas.
    """
    if not _PANDAS_AVAILABLE:
        return JSONResponse(
            status_code=501,
            content={"ok": False, "error": "pandas isn't installed on the server. Run: pip install pandas"},
        )

    code = payload.code
    readme = payload.readme

    if not code.strip():
        return JSONResponse(status_code=400, content={"ok": False, "error": "No code provided."})

    analyzer = CodeAnalyzer(code)
    result = analyzer.analyze()
    if not result["ok"]:
        return JSONResponse(status_code=422, content=result)

    imports = set(analyzer.imports)
    security_findings = scan_security(code, analyzer.tree, imports)
    readme_mismatches = cross_reference_readme(readme, imports, code)

    import io
    import zipfile

    functions_df = pd.DataFrame(result["functions"])
    security_df = pd.DataFrame(security_findings)
    readme_df = pd.DataFrame(readme_mismatches)

    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("functions.csv", functions_df.to_csv(index=False))
        zf.writestr("security_findings.csv", security_df.to_csv(index=False))
        zf.writestr("readme_cross_reference.csv", readme_df.to_csv(index=False))
    buffer.seek(0)

    return Response(
        content=buffer.getvalue(),
        media_type="application/zip",
        headers={"Content-Disposition": "attachment; filename=codelens_audit_export.zip"},
    )




# ──────────────────────────────────────────────────────────────────────────
#  EMBEDDED FRONTEND
# ──────────────────────────────────────────────────────────────────────────
FRONTEND_HTML = r"""
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>CodeLens Auditor</title>
<script src="https://cdnjs.cloudflare.com/ajax/libs/d3/7.9.0/d3.min.js"></script>
<style>
  :root{
    --bg:        #12161A;
    --panel:     #181D22;
    --grid-line: #1E252B;
    --text:      #E7E4DC;
    --text-dim:  #8A9199;
    --accent:    #FFB454;
    --accent-dim:#8A5F2A;
    --low:       #5FB88A;
    --moderate:  #E0A93E;
    --high:      #D9634C;
    --border:    #262D34;
    --mono: 'IBM Plex Mono', 'Consolas', monospace;
    --sans: 'IBM Plex Sans', -apple-system, sans-serif;
  }
  @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600;700&family=IBM+Plex+Sans:wght@400;500;600&display=swap');
  *{box-sizing:border-box; margin:0; padding:0;}
  html,body{
    background:var(--bg); color:var(--text); font-family:var(--sans);
    background-image:
      linear-gradient(var(--grid-line) 1px, transparent 1px),
      linear-gradient(90deg, var(--grid-line) 1px, transparent 1px);
    background-size: 28px 28px; min-height:100vh;
  }
  header{
    padding:28px 40px 18px; border-bottom:1px solid var(--border);
    display:flex; align-items:baseline; gap:16px; flex-wrap:wrap; justify-content:space-between;
  }
  header .brand{ display:flex; align-items:baseline; gap:16px; }
  .logo{ font-family:var(--mono); font-weight:700; font-size:22px; }
  .logo span{ color:var(--accent); }
  .tag{ font-family:var(--mono); font-size:12px; color:var(--text-dim); text-transform:uppercase; letter-spacing:0.5px; }
  .glm-pill{
    font-family:var(--mono); font-size:11px; padding:5px 10px 5px 8px; border-radius:20px;
    border:1px solid var(--border); color:var(--text-dim);
    display:inline-flex; align-items:center; gap:6px; cursor:default;
  }
  .glm-pill .dot{
    width:7px; height:7px; border-radius:50%; background:var(--text-dim); flex-shrink:0;
  }
  .glm-pill.checking .dot{ background:var(--moderate); }
  .glm-pill.connected{ border-color:var(--low); color:var(--low); }
  .glm-pill.connected .dot{ background:var(--low); animation:pill-blink 1.4s ease-in-out infinite; }
  .glm-pill.failed{ border-color:var(--high); color:var(--high); }
  .glm-pill.failed .dot{ background:var(--high); }
  .glm-pill.off .dot{ background:var(--text-dim); }
  @keyframes pill-blink{
    0%, 100% { opacity:1; box-shadow:0 0 0 0 rgba(95,184,138,0.5); }
    50% { opacity:0.55; box-shadow:0 0 0 4px rgba(95,184,138,0); }
  }

  main{ display:grid; grid-template-columns: 420px 1fr; gap:1px; background:var(--border); min-height:calc(100vh - 85px); }
  @media (max-width: 980px){ main{ grid-template-columns:1fr; } }
  .pane{ background:var(--bg); padding:26px; }
  .field-label{ font-family:var(--mono); font-size:11px; text-transform:uppercase; letter-spacing:1px; color:var(--text-dim); margin-bottom:8px; display:block; }
  textarea{
    width:100%; resize:vertical; background:var(--panel); border:1px solid var(--border); border-radius:4px;
    color:var(--text); font-family:var(--mono); font-size:12.5px; line-height:1.6; padding:12px; outline:none;
  }
  textarea:focus{ border-color:var(--accent-dim); }
  #codeInput{ height:300px; }
  #readmeInput{ height:120px; margin-top:18px; }

  .upload-zone{
    display:flex; align-items:center; justify-content:space-between; gap:10px;
    border:1px dashed var(--border); border-radius:4px; padding:10px 12px;
    background:var(--panel); margin-bottom:8px; cursor:pointer;
    transition:border-color .15s, background .15s;
  }
  .upload-zone:hover, .upload-zone.dragover{ border-color:var(--accent-dim); background:#1D242B; }
  .upload-zone input[type=file]{ display:none; }
  .upload-zone .upload-label{ font-family:var(--mono); font-size:11.5px; color:var(--text-dim); }
  .upload-zone .upload-filename{ font-family:var(--mono); font-size:11.5px; color:var(--accent); text-align:right; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; max-width:180px; }
  .upload-zone .upload-clear{ font-family:var(--mono); font-size:14px; color:var(--text-dim); background:none; border:none; padding:0 2px; display:none; }
  .upload-zone .upload-clear:hover{ color:var(--high); }

  .btn-row{ display:flex; gap:10px; margin-top:14px; }
  .key-input-wrap{ position:relative; flex:1; display:flex; }
  #apiKeyInput{
    width:100%; background:var(--panel); border:1px solid var(--border); border-radius:4px;
    color:var(--text); font-family:var(--mono); font-size:12.5px; padding:10px 40px 10px 12px; outline:none;
  }
  #apiKeyInput:focus{ border-color:var(--accent-dim); }
  #toggleKeyVisibility{
    position:absolute; right:4px; top:50%; transform:translateY(-50%);
    background:none; border:none; padding:6px 8px; font-size:14px; opacity:0.6; cursor:pointer;
  }
  #toggleKeyVisibility:hover{ opacity:1; border:none; color:var(--text); }
  .key-preview{
    font-family:var(--mono); font-size:10.5px; color:var(--text-dim); margin-top:6px;
    min-height:14px; word-break:break-all;
  }
  .key-hint{ font-family:var(--mono); font-size:10px; color:var(--text-dim); margin-top:6px; line-height:1.5; }
  .key-status{ font-family:var(--mono); font-size:11.5px; margin-top:8px; line-height:1.5; min-height:16px; }
  .key-status.ok{ color:var(--low); }
  .key-status.bad{ color:var(--high); }
  .key-status.pending{ color:var(--moderate); }
  button{
    font-family:var(--mono); font-size:12px; text-transform:uppercase; letter-spacing:0.5px;
    padding:11px 18px; border-radius:4px; border:1px solid var(--border); background:var(--panel);
    color:var(--text); cursor:pointer; transition:border-color .15s, color .15s;
  }
  button:hover{ border-color:var(--accent-dim); color:var(--accent); }
  button.primary{ background:var(--accent); color:#1a1204; border-color:var(--accent); font-weight:600; }
  button.primary:hover{ background:#ffc574; color:#1a1204; }
  .status{ margin-top:12px; font-family:var(--mono); font-size:12px; color:var(--text-dim); min-height:18px; }
  .status.error{ color:var(--high); }

  .summary-grid{ display:grid; grid-template-columns:repeat(4,1fr); gap:1px; background:var(--border); border:1px solid var(--border); border-radius:4px; overflow:hidden; margin-bottom:24px; }
  .stat{ background:var(--panel); padding:14px; text-align:center; }
  .stat .val{ font-family:var(--mono); font-size:22px; font-weight:700; color:var(--accent); }
  .stat .lab{ font-family:var(--mono); font-size:9.5px; color:var(--text-dim); text-transform:uppercase; letter-spacing:0.5px; margin-top:4px; }

  .banner{ border:1px solid; font-family:var(--mono); font-size:12.5px; padding:12px 16px; border-radius:4px; margin-bottom:16px; line-height:1.6; display:none; }
  .banner.show{ display:block; }
  .banner.circ{ border-color:var(--high); background:rgba(217,99,76,0.08); color:var(--high); }

  .section-title{ font-family:var(--mono); font-size:12px; text-transform:uppercase; letter-spacing:1px; color:var(--text-dim); margin:22px 0 12px; display:flex; align-items:center; gap:10px; }
  .section-title::after{ content:''; flex:1; height:1px; background:var(--border); }

  #graph-wrap{ border:1px solid var(--border); border-radius:4px; background:var(--panel); height:340px; position:relative; overflow:hidden; }
  #graph-wrap .empty-hint{ position:absolute; inset:0; display:flex; align-items:center; justify-content:center; font-family:var(--mono); font-size:12px; color:var(--text-dim); text-align:center; padding:20px; }
  #graph-wrap svg{ cursor:grab; }
  #graph-wrap svg:active{ cursor:grabbing; }
  .graph-legend{
    position:absolute; top:10px; right:10px; background:rgba(18,22,26,0.88);
    border:1px solid var(--border); border-radius:4px; padding:10px 12px;
    backdrop-filter:blur(2px);
  }
  .legend-row{ display:flex; align-items:center; gap:8px; margin-bottom:5px; }
  .legend-row:last-of-type{ margin-bottom:0; }
  .legend-swatch{ width:11px; height:11px; border-radius:50%; background:var(--panel); border:1.8px solid; flex-shrink:0; }
  .legend-text{ font-family:var(--mono); font-size:10px; color:var(--text-dim); white-space:nowrap; }
  .legend-hint{ font-family:var(--mono); font-size:9px; color:var(--text-dim); opacity:0.6; margin-top:8px; padding-top:6px; border-top:1px solid var(--border); white-space:nowrap; }

  table{ width:100%; border-collapse:collapse; }
  th{ text-align:left; font-family:var(--mono); font-size:10px; text-transform:uppercase; letter-spacing:0.5px; color:var(--text-dim); padding:7px 9px; border-bottom:1px solid var(--border); }
  td{ font-family:var(--mono); font-size:12px; padding:9px; border-bottom:1px solid var(--grid-line); vertical-align:top; }
  tr:last-child td{ border-bottom:none; }
  .fn-name{ color:var(--text); font-weight:600; }
  .badge{ display:inline-block; padding:2px 8px; border-radius:20px; font-size:10px; font-family:var(--mono); text-transform:uppercase; }
  .badge.low{ background:rgba(95,184,138,0.15); color:var(--low); }
  .badge.moderate{ background:rgba(224,169,62,0.15); color:var(--moderate); }
  .badge.high{ background:rgba(217,99,76,0.15); color:var(--high); }
  .badge.found{ background:rgba(95,184,138,0.15); color:var(--low); }
  .badge.missing{ background:rgba(217,99,76,0.15); color:var(--high); }
  .conf-badge{ display:inline-block; padding:2px 7px; border-radius:20px; font-size:9.5px; font-family:var(--mono); text-transform:uppercase; border:1px solid var(--border); cursor:help; }
  .conf-badge.structural{ color:var(--low); border-color:var(--low); }
  .conf-badge.textual{ color:var(--moderate); border-color:var(--moderate); }
  .doc-yes{ color:var(--low); } .doc-no{ color:var(--text-dim); }
  .placeholder-flag{ color:var(--high); font-size:11px; }

  .narrative-box{ font-family:var(--sans); font-size:13px; line-height:1.7; color:var(--text); background:var(--panel); border:1px solid var(--border); border-radius:4px; padding:16px; white-space:pre-wrap; }

  footer{ text-align:center; padding:20px; font-family:var(--mono); font-size:11px; color:var(--text-dim); border-top:1px solid var(--border); }
</style>
</head>
<body>

<header>
  <div class="brand">
    <div class="logo">Code<span>Lens</span> Auditor</div>
    <div class="tag">AI Code &amp; Project Auditor</div>
  </div>
  <div class="glm-pill off" id="glmPill"><span class="dot"></span><span id="glmPillText">GLM-5.2: checking…</span></div>
</header>

<main>
  <section class="pane">
    <label class="field-label">Python Source Code</label>
    <label class="upload-zone" id="codeUploadZone" for="codeFileInput">
      <span class="upload-label">📄 Upload a .py file, or paste below</span>
      <span class="upload-filename" id="codeFileName"></span>
      <button type="button" class="upload-clear" id="codeFileClear" title="Remove file">✕</button>
      <input type="file" id="codeFileInput" accept=".py,text/x-python,text/plain">
    </label>
    <textarea id="codeInput" spellcheck="false" placeholder="def example():
    pass"></textarea>

    <label class="field-label" style="margin-top:16px;">README.md</label>
    <label class="upload-zone" id="readmeUploadZone" for="readmeFileInput">
      <span class="upload-label">📄 Upload a README file, or paste below</span>
      <span class="upload-filename" id="readmeFileName"></span>
      <button type="button" class="upload-clear" id="readmeFileClear" title="Remove file">✕</button>
      <input type="file" id="readmeFileInput" accept=".md,.txt,text/markdown,text/plain">
    </label>
    <textarea id="readmeInput" spellcheck="false" placeholder="Paste your README text here (optional, enables claim cross-referencing)"></textarea>

    <label class="field-label" style="margin-top:16px;">GLM-5.2 API Key (optional)</label>
    <div style="display:flex; gap:8px;">
      <div class="key-input-wrap">
        <input type="password" id="apiKeyInput" spellcheck="false" autocomplete="off"
               placeholder="Paste a key here to override the server's ZAI_API_KEY for this request">
        <button type="button" id="toggleKeyVisibility" title="Show/hide key">👁</button>
      </div>
      <button type="button" id="verifyKeyBtn" style="flex-shrink:0;">Test Connection</button>
    </div>
    <div class="key-preview" id="keyPreview"></div>
    <div class="key-hint">Sent directly to this local backend for this request only — never saved to disk, never logged. Leave blank to test the server's ZAI_API_KEY environment variable instead, if one is set. The indicator above only turns green after a real successful call to GLM-5.2 — not just because a key was typed in.</div>
    <div class="key-status" id="keyStatus"></div>

    <div class="btn-row">
      <button class="primary" id="auditBtn">Run Audit</button>
      <button id="sampleBtn">Load Sample</button>
      <button id="exportCsvBtn" title="Downloads a zip of 3 CSVs: functions, security findings, README cross-reference">Export CSV</button>
    </div>
    <div class="status" id="status"></div>
  </section>

  <section class="pane">
    <div class="banner circ" id="circularBanner"></div>

    <div class="summary-grid" id="summaryGrid">
      <div class="stat"><div class="val" id="statLoc">—</div><div class="lab">Lines</div></div>
      <div class="stat"><div class="val" id="statFns">—</div><div class="lab">Functions</div></div>
      <div class="stat"><div class="val" id="statComplexity">—</div><div class="lab">Avg Complexity</div></div>
      <div class="stat"><div class="val" id="statPlaceholders">—</div><div class="lab">Placeholder Fns</div></div>
    </div>

    <div class="section-title">Auditor Verdict</div>
    <div class="narrative-box" id="narrativeBox">Run an audit to see the summary here.</div>

    <div class="section-title">Dependency Graph</div>
    <div id="graph-wrap"><div class="empty-hint">Run an audit to render the call graph.<br>Red loop = circular dependency. Dashed ring = placeholder/disconnected.</div></div>

    <div class="section-title">Security Findings</div>
    <table id="secTable"><thead><tr><th>Severity</th><th>Confidence</th><th>Category</th><th>Message</th><th>Line</th></tr></thead><tbody id="secTableBody"></tbody></table>

    <div class="section-title">README ↔ Code Cross-Reference</div>
    <table id="readmeTable"><thead><tr><th>Claim</th><th>Status</th><th>Detail</th></tr></thead><tbody id="readmeTableBody"></tbody></table>

    <div class="section-title">Function Breakdown</div>
    <table id="fnTable"><thead><tr><th>Function</th><th>Class</th><th>Line</th><th>Complexity</th><th>Doc</th><th>Flags</th></tr></thead><tbody id="fnTableBody"></tbody></table>
  </section>
</main>

<footer>All findings are derived from deterministic AST/regex analysis. GLM-5.2 narrative, when enabled, is enrichment only — never the source of truth.</footer>

<script>
const SAMPLE_README = `# MyApp

A REST API with database storage, JWT authentication, and Redis caching.`;

const SAMPLE_CODE = `import os

API_KEY = "sk-THISISNOTAREALKEYBUTLOOKSLIKEONE123"

def fetch_data(source):
    raw = load(source)
    return clean(raw)

def load(source):
    return [1, 2, 3]

def clean(raw):
    return validate(raw)

def validate(raw):
    if not raw:
        raise ValueError("empty")
    return normalize(raw)

def normalize(raw):
    return fetch_data(raw)  # accidental circular call

def foo_temp():
    pass

def set_session_cookie(response):
    response.set_cookie("session", "abc123")
`;

const MAX_UPLOAD_BYTES = 300000; // matches backend's 300KB source limit

function wireUploadZone({ zoneId, inputId, fileNameId, clearId, textareaId, accept }){
  const zone = document.getElementById(zoneId);
  const input = document.getElementById(inputId);
  const fileNameEl = document.getElementById(fileNameId);
  const clearBtn = document.getElementById(clearId);
  const textarea = document.getElementById(textareaId);

  function loadFile(file){
    if(!file) return;
    if(file.size > MAX_UPLOAD_BYTES){
      alert(`"${file.name}" is too large (limit ${Math.round(MAX_UPLOAD_BYTES/1000)}KB).`);
      return;
    }
    const reader = new FileReader();
    reader.onload = () => {
      textarea.value = reader.result;
      fileNameEl.textContent = file.name;
      clearBtn.style.display = 'inline';
    };
    reader.onerror = () => alert(`Could not read "${file.name}".`);
    reader.readAsText(file);
  }

  input.addEventListener('change', () => loadFile(input.files[0]));

  clearBtn.addEventListener('click', (e) => {
    e.preventDefault();
    input.value = '';
    fileNameEl.textContent = '';
    clearBtn.style.display = 'none';
  });

  zone.addEventListener('dragover', (e) => { e.preventDefault(); zone.classList.add('dragover'); });
  zone.addEventListener('dragleave', () => zone.classList.remove('dragover'));
  zone.addEventListener('drop', (e) => {
    e.preventDefault();
    zone.classList.remove('dragover');
    if(e.dataTransfer.files.length) loadFile(e.dataTransfer.files[0]);
  });
}

wireUploadZone({
  zoneId:'codeUploadZone', inputId:'codeFileInput', fileNameId:'codeFileName',
  clearId:'codeFileClear', textareaId:'codeInput'
});
wireUploadZone({
  zoneId:'readmeUploadZone', inputId:'readmeFileInput', fileNameId:'readmeFileName',
  clearId:'readmeFileClear', textareaId:'readmeInput'
});

document.getElementById('sampleBtn').addEventListener('click', () => {
  document.getElementById('codeInput').value = SAMPLE_CODE;
  document.getElementById('readmeInput').value = SAMPLE_README;
});

document.getElementById('auditBtn').addEventListener('click', runAudit);

document.getElementById('exportCsvBtn').addEventListener('click', async () => {
  const code = document.getElementById('codeInput').value;
  const readme = document.getElementById('readmeInput').value;
  const statusEl = document.getElementById('status');

  if(!code.trim()){
    statusEl.className = 'status error';
    statusEl.textContent = 'Paste some Python source first.';
    return;
  }

  statusEl.className = 'status';
  statusEl.textContent = 'Building CSV export…';

  try{
    const res = await fetch('/api/export-csv', {
      method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({code, readme, api_key: ''})
    });

    if(!res.ok){
      const data = await res.json().catch(() => ({}));
      statusEl.className = 'status error';
      statusEl.textContent = data.error || `Export failed (HTTP ${res.status}).`;
      return;
    }

    const blob = await res.blob();
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = 'codelens_audit_export.zip';
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
    statusEl.textContent = 'Export downloaded — functions.csv, security_findings.csv, readme_cross_reference.csv';
  }catch(err){
    statusEl.className = 'status error';
    statusEl.textContent = `Could not reach the backend: ${err.message}`;
  }
});

// ── Connection indicator: only ever reflects a REAL, verified API call ──
function setPill(state, text){
  // state: 'off' | 'checking' | 'connected' | 'failed'
  const pill = document.getElementById('glmPill');
  const label = document.getElementById('glmPillText');
  pill.className = `glm-pill ${state}`;
  label.textContent = text;
}

function setKeyStatus(kind, msg){
  // kind: 'ok' | 'bad' | 'pending' | '' (clear)
  const el = document.getElementById('keyStatus');
  el.className = `key-status ${kind}`;
  el.textContent = msg;
}

const VERIFY_TIMEOUT_MS = 60000; // generous — GLM-5.2 can spend real time reasoning

async function verifyKey(showBusyState){
  const apiKey = document.getElementById('apiKeyInput').value.trim();
  if(showBusyState){
    setPill('checking', 'GLM-5.2: checking…');
    setKeyStatus('pending', 'Testing connection — this can take a bit longer for reasoning models…');
  }

  const controller = new AbortController();
  const timeoutId = setTimeout(() => controller.abort(), VERIFY_TIMEOUT_MS);

  try{
    const res = await fetch('/api/verify-key', {
      method:'POST', headers:{'Content-Type':'application/json'},
      body: JSON.stringify({api_key: apiKey}),
      signal: controller.signal,
    });
    clearTimeout(timeoutId);
    const data = await res.json();

    if(data.connected){
      setPill('connected', apiKey ? 'GLM-5.2: connected (session key)' : 'GLM-5.2: connected');
      setKeyStatus('ok', `✓ ${data.message || 'Connected.'}`);
    }else{
      setPill('failed', 'GLM-5.2: not connected');
      setKeyStatus('bad', data.message || 'Connection check failed for an unknown reason.');
    }
  }catch(err){
    clearTimeout(timeoutId);
    setPill('failed', 'GLM-5.2: not connected');
    if(err.name === 'AbortError'){
      setKeyStatus('bad', `Request timed out after ${VERIFY_TIMEOUT_MS/1000}s with no response — the model or network may be stuck. Try again, or check the server console for details.`);
    }else{
      setKeyStatus('bad', `Could not reach the backend: ${err.message}`);
    }
  }
}

document.getElementById('verifyKeyBtn').addEventListener('click', () => verifyKey(true));

// Show/hide toggle — password fields hide every character, which makes it
// impossible to spot a bad paste (stray quotes, a trailing newline, a
// truncated key). Letting the user actually see what they typed is the fix.
const apiKeyInputEl = document.getElementById('apiKeyInput');
const toggleBtn = document.getElementById('toggleKeyVisibility');
toggleBtn.addEventListener('click', () => {
  const showing = apiKeyInputEl.type === 'text';
  apiKeyInputEl.type = showing ? 'password' : 'text';
  toggleBtn.textContent = showing ? '👁' : '🙈';
});

function updateKeyPreview(){
  const raw = apiKeyInputEl.value;
  const trimmed = raw.trim();
  const preview = document.getElementById('keyPreview');
  if(!trimmed){
    preview.textContent = '';
    return;
  }
  const flags = [];
  if(raw !== trimmed) flags.push('⚠ had leading/trailing whitespace — auto-trimmed');
  const masked = trimmed.length > 10
    ? `${trimmed.slice(0, 6)}…${trimmed.slice(-4)}`
    : trimmed;
  preview.textContent = `Using: ${masked} (${trimmed.length} chars)${flags.length ? ' — ' + flags.join(', ') : ''}`;
}

// Auto-trim on paste/input so accidental whitespace can never silently
// break the key — this has been the actual cause of "pasted it but it
// doesn't work" more than once.
apiKeyInputEl.addEventListener('input', () => {
  const trimmed = apiKeyInputEl.value.trim();
  if(apiKeyInputEl.value !== trimmed && document.activeElement !== apiKeyInputEl){
    apiKeyInputEl.value = trimmed;
  }
  updateKeyPreview();
});
apiKeyInputEl.addEventListener('paste', () => {
  // Let the paste land, then trim on the next tick.
  setTimeout(() => {
    apiKeyInputEl.value = apiKeyInputEl.value.trim();
    updateKeyPreview();
  }, 0);
});

// Re-check automatically when the user finishes typing/pasting a key and
// clicks away — so they don't have to remember to press the button.
apiKeyInputEl.addEventListener('blur', () => {
  apiKeyInputEl.value = apiKeyInputEl.value.trim();
  updateKeyPreview();
  verifyKey(true);
});

// On page load, test whatever the server has configured via ZAI_API_KEY
// (an empty api_key in the request falls back to that on the backend).
verifyKey(true);

async function runAudit(){
  const code = document.getElementById('codeInput').value;
  const readme = document.getElementById('readmeInput').value;
  const apiKey = document.getElementById('apiKeyInput').value;
  const statusEl = document.getElementById('status');
  statusEl.className = 'status'; statusEl.textContent = 'Auditing…';

  if(!code.trim()){
    statusEl.className = 'status error'; statusEl.textContent = 'Paste some Python source first.';
    return;
  }

  const AUDIT_TIMEOUT_MS = 90000; // narrative generation can run longer than the quick verify ping
  const controller = new AbortController();
  const timeoutId = setTimeout(() => controller.abort(), AUDIT_TIMEOUT_MS);

  try{
    const res = await fetch('/api/audit', {
      method:'POST', headers:{'Content-Type':'application/json'},
      body: JSON.stringify({code, readme, api_key: apiKey}),
      signal: controller.signal,
    });
    clearTimeout(timeoutId);

    let data;
    try{
      data = await res.json();
    }catch(parseErr){
      statusEl.className = 'status error';
      statusEl.textContent = `Server returned an unreadable response (HTTP ${res.status}). Check the Colab/terminal console for a traceback.`;
      return;
    }

    // Surface whatever the server actually said — our own {ok:false, error:...}
    // shape, or FastAPI's default {"detail": "..."} for errors we didn't catch.
    if(!data.ok){
      statusEl.className = 'status error';
      statusEl.textContent = data.error || data.detail || `Audit failed (HTTP ${res.status}) — no error detail returned.`;
      return;
    }

    statusEl.textContent = `Done — ${data.functions.length} function(s) audited.`;
    if(data.glm_connected){
      setPill('connected', apiKey.trim() ? 'GLM-5.2: connected (session key)' : 'GLM-5.2: connected');
      setKeyStatus('ok', '✓ Connected during this audit.');
    }else if(data.glm_enabled){
      // A key was present but the actual call during this audit didn't succeed.
      setPill('failed', 'GLM-5.2: not connected');
      setKeyStatus('bad', data.ai_narrative || 'The GLM-5.2 call during this audit did not succeed.');
    }else{
      setPill('off', 'GLM-5.2: no key');
      setKeyStatus('', '');
    }
    renderSummary(data.summary, data.placeholder_count);
    renderCircular(data.circular_groups);
    renderNarrative(data.ai_narrative);
    renderSecurity(data.security_findings);
    renderReadme(data.readme_mismatches);
    renderFnTable(data.functions);
    try{
      renderGraph(data.functions, data.edges, data.circular_groups);
    }catch(graphErr){
      // Isolated on purpose: a rendering bug here must never be reported as
      // "could not reach the backend" (which it isn't) or block the tables
      // above, which already rendered fine from the same response.
      console.error('Graph rendering failed:', graphErr);
      const wrap = document.getElementById('graph-wrap');
      wrap.innerHTML = `<div class="empty-hint" style="color:var(--high)">Graph rendering failed: ${graphErr.message}<br>The tables above are unaffected — this only affects the visual graph.</div>`;
    }

  }catch(err){
    clearTimeout(timeoutId);
    statusEl.className = 'status error';
    if(err.name === 'AbortError'){
      statusEl.textContent = `Audit timed out after ${AUDIT_TIMEOUT_MS/1000}s with no response. GLM-5.2 may be stuck reasoning — try again, or check the server console.`;
    }else{
      statusEl.textContent = `Could not reach the backend (${err.message}). Is app.py still running?`;
    }
  }
}

function renderSummary(s, placeholderCount){
  document.getElementById('statLoc').textContent = s.total_lines;
  document.getElementById('statFns').textContent = s.function_count;
  document.getElementById('statComplexity').textContent = s.avg_complexity;
  document.getElementById('statPlaceholders').textContent = placeholderCount;
}

function renderCircular(groups){
  const el = document.getElementById('circularBanner');
  if(!groups.length){ el.classList.remove('show'); return; }
  el.classList.add('show');
  el.innerHTML = '⚠ Circular dependency: ' + groups.map(g => g.join(' → ')).join(' | ');
}

function renderNarrative(text){
  document.getElementById('narrativeBox').textContent = text || '(no narrative returned)';
}

function renderSecurity(findings){
  const body = document.getElementById('secTableBody');
  body.innerHTML = '';
  if(!findings.length){
    body.innerHTML = '<tr><td colspan="5" style="color:var(--low)">No security issues detected.</td></tr>';
    return;
  }
  findings.forEach(f=>{
    const tr = document.createElement('tr');
    const conf = f.confidence || 'structural';
    tr.innerHTML = `
      <td><span class="badge ${f.severity==='high'?'high':f.severity==='moderate'?'moderate':'low'}">${f.severity}</span></td>
      <td><span class="conf-badge ${conf}" title="${conf === 'structural' ? 'Verified against the real syntax tree' : 'Text-pattern match — could be inside a string or comment, verify manually'}">${conf}</span></td>
      <td>${f.category}</td>
      <td>${f.message}</td>
      <td>${f.line ?? '—'}</td>
    `;
    body.appendChild(tr);
  });
}

function renderReadme(mismatches){
  const body = document.getElementById('readmeTableBody');
  body.innerHTML = '';
  if(!mismatches.length){
    body.innerHTML = '<tr><td colspan="3" style="color:var(--text-dim)">No README provided, or no known feature keywords found.</td></tr>';
    return;
  }
  mismatches.forEach(m=>{
    const tr = document.createElement('tr');
    tr.innerHTML = `
      <td class="fn-name">${m.claim}</td>
      <td><span class="badge ${m.status}">${m.status}</span></td>
      <td>${m.detail}</td>
    `;
    body.appendChild(tr);
  });
}

function renderFnTable(fns){
  const body = document.getElementById('fnTableBody');
  body.innerHTML = '';
  fns.sort((a,b)=>b.complexity-a.complexity).forEach(f=>{
    const tr = document.createElement('tr');
    const flags = f.is_placeholder ? f.placeholder_reasons.map(r=>`<div class="placeholder-flag">⚑ ${r}</div>`).join('') : '—';
    tr.innerHTML = `
      <td class="fn-name" title="${f.qualified_name}">${f.name}</td>
      <td>${f.class_name ?? '—'}</td>
      <td>${f.lineno}</td>
      <td><span class="badge ${f.risk}">${f.complexity} · ${f.risk}</span></td>
      <td class="${f.has_docstring ? 'doc-yes':'doc-no'}">${f.has_docstring ? 'yes':'no'}</td>
      <td>${flags}</td>
    `;
    body.appendChild(tr);
  });
}

function renderGraph(fns, edges, circularGroups){
  const wrap = document.getElementById('graph-wrap');
  wrap.innerHTML = '';
  if(!fns.length) return;

  const circularSet = new Set(circularGroups.flat());
  const width = wrap.clientWidth, height = wrap.clientHeight;
  const svg = d3.select(wrap).append('svg').attr('width', width).attr('height', height);

  // Everything pannable/zoomable lives inside this group.
  const zoomLayer = svg.append('g').attr('class', 'zoom-layer');
  svg.call(
    d3.zoom()
      .scaleExtent([0.3, 3])
      .on('zoom', (event) => zoomLayer.attr('transform', event.transform))
  );

  // IMPORTANT: node ids must match what edges reference. The backend keys
  // functions by qualified_name (e.g. "ClassName.method") to keep same-named
  // methods in different classes distinct, and edges use that same qualified
  // name — so nodes must too, or d3-force throws "node not found" the moment
  // any edge touches a class method (which is most of them in any real
  // class-heavy file). Bare name is kept separately just for the on-screen label.
  const nodes = fns.map(f => ({
    id: f.qualified_name,
    label: f.name,
    className: f.class_name,
    risk: f.risk,
    circular: circularSet.has(f.qualified_name),
    placeholder: f.is_placeholder,
  }));
  const links = edges.map(e => ({source:e.from, target:e.to, circular: circularSet.has(e.from) && circularSet.has(e.to)}));
  const riskColor = {low:'#5FB88A', moderate:'#E0A93E', high:'#D9634C'};

  const sim = d3.forceSimulation(nodes)
    .force('link', d3.forceLink(links).id(d=>d.id).distance(85))
    .force('charge', d3.forceManyBody().strength(-240))
    .force('center', d3.forceCenter(width/2, height/2))
    .force('collide', d3.forceCollide(32));

  const link = zoomLayer.append('g').selectAll('line').data(links).enter().append('line')
    .attr('stroke', d => d.circular ? '#D9634C' : '#8A5F2A')
    .attr('stroke-width', d => d.circular ? 2.2 : 1.2)
    .attr('opacity', d => d.circular ? 0.9 : 0.5);

  const node = zoomLayer.append('g').selectAll('g').data(nodes).enter().append('g')
    .call(d3.drag().on('start', dragstart).on('drag', dragged).on('end', dragend));

  node.append('circle')
    .attr('r', 15)
    .attr('fill', '#181D22')
    .attr('stroke', d => d.circular ? '#D9634C' : riskColor[d.risk])
    .attr('stroke-width', d => d.circular ? 2.5 : 1.8)
    .attr('stroke-dasharray', d => d.placeholder ? '3,2' : 'none');

  node.append('text').text(d => d.label)
    .attr('text-anchor','middle').attr('dy', 28)
    .attr('font-family', 'IBM Plex Mono, monospace').attr('font-size', 10)
    .attr('fill', '#E7E4DC');

  node.append('title').text(d => {
    const who = d.className ? `${d.className}.${d.label}` : d.label;
    return d.circular ? `${who} — part of a circular dependency`
      : d.placeholder ? `${who} — flagged as placeholder/disconnected`
      : `${who} — risk: ${d.risk}`;
  });

  sim.on('tick', () => {
    link.attr('x1', d=>d.source.x).attr('y1', d=>d.source.y).attr('x2', d=>d.target.x).attr('y2', d=>d.target.y);
    node.attr('transform', d => `translate(${d.x},${d.y})`);
  });

  // Legend overlay (outside the zoom layer, fixed to the corner)
  const legend = d3.select(wrap).append('div').attr('class', 'graph-legend');
  const legendItems = [
    {label:'Low complexity', color: riskColor.low, dash:false},
    {label:'Moderate complexity', color: riskColor.moderate, dash:false},
    {label:'High complexity', color: riskColor.high, dash:false},
    {label:'Circular dependency', color:'#D9634C', dash:false, thick:true},
    {label:'Placeholder / disconnected', color:'#8A9199', dash:true},
  ];
  legendItems.forEach(item => {
    const row = legend.append('div').attr('class', 'legend-row');
    row.append('span')
      .attr('class', 'legend-swatch')
      .style('border-color', item.color)
      .style('border-width', item.thick ? '2.5px' : '1.8px')
      .style('border-style', item.dash ? 'dashed' : 'solid');
    row.append('span').attr('class', 'legend-text').text(item.label);
  });
  legend.append('div').attr('class', 'legend-hint').text('scroll to zoom · drag to pan · drag a node to pin it');

  function dragstart(event, d){ if(!event.active) sim.alphaTarget(0.3).restart(); d.fx = d.x; d.fy = d.y; }
  function dragged(event, d){ d.fx = event.x; d.fy = event.y; }
  function dragend(event, d){ if(!event.active) sim.alphaTarget(0); d.fx = null; d.fy = null; }
}
</script>
</body>
</html>
"""


# ──────────────────────────────────────────────────────────────────────────
#  ENTRYPOINT
# ──────────────────────────────────────────────────────────────────────────
def _port_is_free(port: int, host: str = "0.0.0.0") -> bool:
    import socket
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try:
        s.bind((host, port))
        return True
    except OSError:
        return False
    finally:
        s.close()


def _find_free_port(start_port: int, max_tries: int = 20) -> Optional[int]:
    for offset in range(max_tries):
        candidate = start_port + offset
        if _port_is_free(candidate):
            return candidate
    return None


def _run_selftests() -> bool:
    """
    A small persisted regression suite — run with `python app.py --selftest`.
    Covers the specific bugs found and fixed during a self-audit pass:
    same-named methods in different classes colliding, ast.NodeVisitor
    methods being falsely flagged as disconnected, and security findings
    that should/shouldn't fire on real vs. merely-textual matches.
    Exits 0 on success, 1 on failure — safe to wire into CI.
    """
    failures = []

    def check(label, condition):
        (print(f"  ✔ {label}") if condition else (failures.append(label), print(f"  ✖ {label}")))

    print("Running CodeLens Auditor self-tests…\n")

    # 1. Class-method name collisions must no longer overwrite each other
    r1 = CodeAnalyzer(
        "class A:\n    def __init__(self): pass\n"
        "class B:\n    def __init__(self): pass\n"
    ).analyze()
    qnames = {f["qualified_name"] for f in r1["functions"]}
    check("same-named methods in different classes stay distinct",
          {"A.__init__", "B.__init__"} <= qnames)

    # 2. self.X() call resolution must prefer the SAME class
    r2 = CodeAnalyzer(
        "class P:\n    def run(self): return self.parse()\n    def parse(self): return 1\n"
        "class F:\n    def run(self): return self.parse()\n    def parse(self): return 2\n"
    ).analyze()
    edges2 = {(e["from"], e["to"]) for e in r2["edges"]}
    check("self.X() resolves to the same class, not a same-named method elsewhere",
          ("P.run", "P.parse") in edges2 and ("F.run", "F.parse") in edges2
          and ("P.run", "F.parse") not in edges2)

    # 3. ast.NodeVisitor dispatch methods must not be flagged as disconnected
    r3 = CodeAnalyzer(
        "import ast\n"
        "class V(ast.NodeVisitor):\n    def visit_Call(self, n): self.generic_visit(n)\n"
        "def build(tree):\n    V().visit(tree)\n"
    ).analyze()
    flagged3 = {f["qualified_name"] for f in r3["functions"] if f["is_placeholder"]}
    check("visit_Call is not falsely flagged as disconnected", "V.visit_Call" not in flagged3)

    # 4. Circular dependency detection (Tarjan's SCC) still works
    r4 = CodeAnalyzer("def a():\n    return b()\ndef b():\n    return a()\n").analyze()
    check("circular dependency still detected", bool(r4["circular_groups"]))

    # 5. Docstring example text must not be flagged as a hardcoded secret
    tree5 = ast.parse('"""\nexport ZAI_API_KEY="your-key-here"\n"""\n')
    f5 = scan_security('"""\nexport ZAI_API_KEY="your-key-here"\n"""\n', tree5, set())
    check("docstring example text is not flagged as a hardcoded secret",
          not any(x["category"] == "hardcoded-secret" for x in f5))

    # 6. A real hardcoded secret must still be caught
    src6 = 'API_KEY = "sk-realproductionkeylooksvalid123"\n'
    f6 = scan_security(src6, ast.parse(src6), set())
    check("a genuine hardcoded secret is still caught",
          any(x["category"] == "hardcoded-secret" and x["confidence"] == "structural" for x in f6))

    # 7. eval() merely mentioned in a string must not trigger; a real call must
    src7a = 'msg = "eval() detected in your code"\n'
    f7a = scan_security(src7a, ast.parse(src7a), set())
    src7b = 'def run(x):\n    return eval(x)\n'
    f7b = scan_security(src7b, ast.parse(src7b), set())
    check("eval() mentioned in a string is not flagged, but a real eval() call is",
          not any(x["category"] == "dangerous-call" for x in f7a)
          and any(x["category"] == "dangerous-call" for x in f7b))

    # 8. A correctly-secured cookie produces no findings; an insecure one does
    src8a = 'def h(r):\n    r.set_cookie("s", "v", httponly=True, secure=True)\n'
    f8a = scan_security(src8a, ast.parse(src8a), set())
    src8b = 'def h(r):\n    r.set_cookie("s", "v")\n'
    f8b = scan_security(src8b, ast.parse(src8b), set())
    check("a properly-flagged cookie is clean; an insecure one is caught",
          not any(x["category"] == "cookie-flags" for x in f8a)
          and sum(1 for x in f8b if x["category"] == "cookie-flags") == 2)

    # 9. JWT check must require proximity, not two unrelated whole-file
    #    substring hits — this is the exact self-reference pattern that broke
    #    it (this scanner's own condition mentions "verify_signature", and
    #    "false" appears somewhere else entirely unrelated in a large file)
    src9a = ('def scan(source):\n'
             '    if "verify_signature" in source.lower():\n'
             '        pass\n'
             '    x = False\n')  # "verify_signature" and "false"/"False" both present, but unrelated
    f9a = scan_security_jwt_textual(src9a)
    src9b = 'jwt.decode(token, verify_signature=False)\n'
    f9b = scan_security_jwt_textual(src9b)
    check("JWT check requires proximity (no false positive on unrelated mentions, real misconfig still caught)",
          not any(x["category"] == "jwt-misconfig" for x in f9a)
          and any(x["category"] == "jwt-misconfig" for x in f9b))

    print()
    if failures:
        print(f"{len(failures)} test(s) FAILED: {failures}")
    else:
        print(f"All tests passed.")
    return not failures


if __name__ == "__main__":
    import sys as _sys
    if "--selftest" in _sys.argv:
        _ok = _run_selftests()
        _sys.exit(0 if _ok else 1)

    import threading
    import time
    import uvicorn

    requested_port = int(os.environ.get("PORT", 8000))

    try:
        import google.colab  # noqa: F401
        IN_COLAB = True
    except ImportError:
        IN_COLAB = False

    if IN_COLAB:
        # Colab's kernel already runs an asyncio event loop, and uvicorn.run()
        # tries to start its own with asyncio.run() — that combination always
        # raises "asyncio.run() cannot be called from a running event loop".
        # Running the server in a background thread sidesteps this: a new
        # thread has no event loop of its own, so uvicorn is free to create one.
        #
        # Re-running this cell leaves the *previous* run's daemon thread still
        # serving in the background, still bound to its port. Rather than
        # failing when that port is busy, this always finds a free port
        # automatically — either by reusing this notebook's own already-running
        # server, or by picking the next open port if something else holds it.
        import builtins
        from google.colab.output import eval_js
        from IPython.display import IFrame, display, HTML

        existing_thread = getattr(builtins, "_codelens_server_thread", None)
        existing_port = getattr(builtins, "_codelens_server_port", None)

        thread = None

        if existing_thread is not None and existing_thread.is_alive():
            port = existing_port
            thread = existing_thread
            print(f"CodeLens Auditor is already running on port {port} — reusing it.\n")
        else:
            port = requested_port if _port_is_free(requested_port) else _find_free_port(requested_port)

            if port is None:
                # Genuinely no free port anywhere in the range — extremely
                # unlikely, but fail soft rather than raising into the notebook.
                display(HTML(
                    '<p style="font-family:monospace;color:#D9634C">'
                    'Could not find any free port to run on. Try Runtime → '
                    'Restart session and run this cell again.</p>'
                ))
            else:
                if port != requested_port:
                    print(f"Port {requested_port} was busy, using port {port} instead.\n")

                config = uvicorn.Config(app, host="0.0.0.0", port=port, log_level="warning")
                server = uvicorn.Server(config)
                thread = threading.Thread(target=server.run, daemon=True)
                thread.start()
                time.sleep(2)

                if not thread.is_alive():
                    # The pre-check said the port was free but binding still
                    # failed (rare race). Try one more fresh port rather than
                    # giving up.
                    retry_port = _find_free_port(port + 1)
                    if retry_port is not None:
                        port = retry_port
                        config = uvicorn.Config(app, host="0.0.0.0", port=port, log_level="warning")
                        server = uvicorn.Server(config)
                        thread = threading.Thread(target=server.run, daemon=True)
                        thread.start()
                        time.sleep(2)
                        print(f"First attempt didn't bind cleanly — now running on port {port} instead.\n")

                if thread.is_alive():
                    builtins._codelens_server_thread = thread
                    builtins._codelens_server_port = port

        # A plain link to Colab's proxy URL opens in a NEW browser tab, which
        # is a full page load, not a click on "localhost" — so it works. But
        # inline display is friendlier: this renders the app directly inside
        # the notebook's output cell, the same technique %tensorboard uses.
        if thread is not None and thread.is_alive():
            proxy_url = eval_js(f"google.colab.kernel.proxyPort({port})")

            display(HTML(
                f'<p style="font-family:monospace">CodeLens Auditor is running. '
                f'If the embedded view below looks blank, '
                f'<a href="{proxy_url}" target="_blank">open it in a new tab</a> instead.</p>'
            ))
            display(IFrame(src=proxy_url, width="100%", height=850))

            # Keep the main thread alive so the daemon server thread keeps
            # serving for the rest of the notebook session.
            while thread.is_alive():
                time.sleep(1)
    else:
        port = requested_port if _port_is_free(requested_port) else _find_free_port(requested_port)
        if port is None:
            print("Could not find any free port to run on.")
        else:
            if port != requested_port:
                print(f"Port {requested_port} was busy, using port {port} instead.")
            uvicorn.run(app, host="0.0.0.0", port=port)
