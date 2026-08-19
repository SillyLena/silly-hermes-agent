"""Repo map — stdlib-only port of Aider's repo-map feature.

Builds a compact, token-budgeted map of a Python codebase suitable for
injection into the system prompt. The pipeline has four stages:

  1. **Tag extraction** (:func:`extract_tags`) — parse each ``.py`` file
     with :mod:`ast`, collecting definitions (functions, classes, constants)
     and references (name usages). Results are cached in a local SQLite DB
     keyed on file mtime so repeated calls are cheap.

  2. **Graph construction** — build a directed weighted graph where nodes
     are files and edges represent "file A references a symbol defined in
     file B". Edge weights incorporate mention boosts, naming-convention
     bonuses, privacy penalties, and chat-file amplification.

  3. **PageRank** — power-iteration PageRank with personalization toward
     chat/mentioned files. Yields an importance score per file.

  4. **Budgeted render** — binary-search the largest prefix of the ranked
     tag list that fits within the token budget, rendering it as a compact
     text map grouped by file.

Public API
----------
- :class:`Tag` — a single definition or reference site.
- :func:`extract_tags` — parse one file, return its tags.
- :class:`RepoMap` — the full pipeline with caching.

Design notes
------------
- Pure stdlib: ``ast``, ``os``, ``sqlite3``, ``dataclasses``, ``math``,
  ``pathlib``, ``collections``, ``pickle``, ``re``. No third-party imports.
- Cache is a single SQLite file at ``<root>/.hermes/repo-map/tags.sqlite``
  (overridable via ``cache_dir`` for tests). Corrupt cache degrades to a
  fresh rebuild, never an exception.
- Only ``.py`` files are parsed; non-Python files appear in the map as bare
  path entries (important files like README.md are prepended).
"""

from __future__ import annotations

import ast
import collections
import math
import os
import pickle
import re
import sqlite3
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Optional


# ── Tag ──────────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class Tag:
    """A single definition or reference site in a source file."""

    rel_fname: str   # path relative to repo root, forward slashes
    fname: str       # absolute path
    line: int        # 0-based line number
    name: str
    kind: str        # "def" | "ref"
    signature: str = ""   # full source line of the definition (defs only)


# ── Name-case helpers ────────────────────────────────────────────────────────


def _is_snake_case(name: str) -> bool:
    return bool(re.match(r"^[a-z][a-z0-9_]*$", name))


def _is_kebab_case(name: str) -> bool:
    return bool(re.match(r"^[a-z][a-z0-9]*(?:-[a-z0-9]+)*$", name))


def _is_camel_case(name: str) -> bool:
    if not name or not name[0].islower():
        return False
    if not re.match(r"^[a-zA-Z0-9]+$", name):
        return False
    return any(c.isupper() for c in name)


def _is_cased_name(name: str) -> bool:
    return _is_snake_case(name) or _is_kebab_case(name) or _is_camel_case(name)


# ── Tag extraction ───────────────────────────────────────────────────────────


def extract_tags(fname: str) -> list[Tag]:
    """Parse ONE Python file with ast.parse. Returns defs + refs.

    Faithful to Aider's python-tags.scm (verified against the checked-out
    reference):

    - defs: module-level constant assignments (single Name or Tuple of
      Names on the LHS), ClassDef names, and FunctionDef/AsyncFunctionDef
      names at ANY nesting depth (functions and methods alike).
      Class-body assignments (e.g. dataclass fields) are deliberately NOT
      captured — Aider's query doesn't match them either, and they pollute
      the map. signature = the exact source line text; line = node.lineno - 1.
    - refs: call sites only. `f(...)` references `f`; attribute calls
      `a.b.c(...)` reference `c` (the called name, not the base object).
      Non-call name usages (bare reads, attribute reads) are not captured.
    - File parse errors: return [] (never raise).
    """
    try:
        source = Path(fname).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return []

    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError, RecursionError):
        return []

    lines = source.splitlines()
    rel = os.path.basename(fname)
    tags: list[Tag] = []

    def _sig(node: ast.AST) -> str:
        ln = getattr(node, "lineno", 1)
        if 1 <= ln <= len(lines):
            return lines[ln - 1]
        return ""

    def _add_def(name: str, lineno: int, sig: str) -> None:
        tags.append(Tag(
            rel_fname=rel,
            fname=fname,
            line=lineno - 1,
            name=name,
            kind="def",
            signature=sig,
        ))

    def _add_assign_targets(target: ast.expr, stmt: ast.stmt) -> None:
        sig = _sig(stmt)
        if isinstance(target, ast.Name):
            _add_def(target.id, stmt.lineno, sig)
        elif isinstance(target, ast.Tuple):
            for elt in target.elts:
                if isinstance(elt, ast.Name):
                    _add_def(elt.id, stmt.lineno, sig)

    # Module-level constants
    for stmt in tree.body:
        if isinstance(stmt, ast.Assign):
            for t in stmt.targets:
                _add_assign_targets(t, stmt)
        elif isinstance(stmt, ast.AnnAssign):
            if stmt.target is not None:
                _add_assign_targets(stmt.target, stmt)

    # Classes + functions/methods at any nesting depth
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef):
            _add_def(node.name, node.lineno, _sig(node))
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            _add_def(node.name, node.lineno, _sig(node))

    # References: call sites only — bare-name calls and attribute calls
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Name):
                tags.append(Tag(
                    rel_fname=rel,
                    fname=fname,
                    line=node.lineno - 1,
                    name=func.id,
                    kind="ref",
                ))
            elif isinstance(func, ast.Attribute):
                tags.append(Tag(
                    rel_fname=rel,
                    fname=fname,
                    line=node.lineno - 1,
                    name=func.attr,
                    kind="ref",
                ))

    return tags


# ── Important-file basenames (Aider's filter_important_files equivalent) ────

_IMPORTANT_BASENAMES = frozenset({
    "README.md", "README.rst", "Makefile",
    "pyproject.toml", "setup.py", "Dockerfile",
})


# ── RepoMap ──────────────────────────────────────────────────────────────────


class RepoMap:
    """Full repo-map pipeline: tags → graph → pagerank → budgeted render.

    Parameters
    ----------
    root:
        Absolute path to the repository root.
    map_tokens:
        Token budget for the rendered map text (estimated as ``len(text)//4``).
    cache_dir:
        Override the SQLite cache directory (default: ``<root>/.hermes/repo-map``).
    """

    parse_count: int = 0  # class-level counter for testability

    def __init__(self, root: str, map_tokens: int = 1024,
                 cache_dir: str | None = None) -> None:
        self.root = Path(root).resolve()
        self.map_tokens = map_tokens
        self._cache_dir = Path(cache_dir) if cache_dir else self.root / ".hermes" / "repo-map"
        self._db_path = self._cache_dir / "tags.sqlite"
        self._conn: Optional[sqlite3.Connection] = None
        self._init_db()

    # ── Cache management ───────────────────────────────────────────────────

    def _init_db(self) -> None:
        try:
            self._cache_dir.mkdir(parents=True, exist_ok=True)
            self._conn = sqlite3.connect(str(self._db_path))
            self._conn.execute(
                "CREATE TABLE IF NOT EXISTS tags "
                "(fname TEXT PRIMARY KEY, mtime REAL, data BLOB)"
            )
            self._conn.commit()
        except (sqlite3.DatabaseError, OSError):
            self._recreate_db()

    def _recreate_db(self) -> None:
        if self._conn is not None:
            try:
                self._conn.close()
            except Exception:
                pass
            self._conn = None
        try:
            self._db_path.unlink(missing_ok=True)
        except OSError:
            pass
        try:
            self._cache_dir.mkdir(parents=True, exist_ok=True)
            self._conn = sqlite3.connect(str(self._db_path))
            self._conn.execute(
                "CREATE TABLE IF NOT EXISTS tags "
                "(fname TEXT PRIMARY KEY, mtime REAL, data BLOB)"
            )
            self._conn.commit()
        except (sqlite3.DatabaseError, OSError):
            self._conn = None

    def close(self) -> None:
        if self._conn is not None:
            try:
                self._conn.close()
            except Exception:
                pass
            self._conn = None

    # ── Tag retrieval with caching ─────────────────────────────────────────

    def _get_tags_cached(self, abs_fname: str, rel_fname: str) -> list[Tag]:
        """Return tags for a file, using the SQLite mtime cache."""
        if self._conn is None:
            RepoMap.parse_count += 1
            return [replace(t, rel_fname=rel_fname) for t in extract_tags(abs_fname)]

        try:
            mtime = os.path.getmtime(abs_fname)
        except OSError:
            return []

        row = None
        try:
            row = self._conn.execute(
                "SELECT mtime, data FROM tags WHERE fname = ?", (abs_fname,)
            ).fetchone()
        except (sqlite3.DatabaseError, OSError):
            self._recreate_db()
            if self._conn is None:
                RepoMap.parse_count += 1
                return [replace(t, rel_fname=rel_fname) for t in extract_tags(abs_fname)]
            row = None

        if row is not None and row[0] == mtime:
            try:
                cached: list[Tag] = pickle.loads(row[1])
                return [replace(t, rel_fname=rel_fname) for t in cached]
            except Exception:
                pass  # corrupt blob — fall through to re-extract

        # Cache miss — re-extract
        RepoMap.parse_count += 1
        raw_tags = extract_tags(abs_fname)
        tags = [replace(t, rel_fname=rel_fname) for t in raw_tags]

        if self._conn is not None:
            try:
                self._conn.execute(
                    "INSERT OR REPLACE INTO tags (fname, mtime, data) VALUES (?, ?, ?)",
                    (abs_fname, mtime, pickle.dumps(tags)),
                )
                self._conn.commit()
            except (sqlite3.DatabaseError, OSError):
                self._recreate_db()

        return tags

    # ── Main pipeline ──────────────────────────────────────────────────────

    def get_map(
        self,
        chat_fnames: list[str],
        other_fnames: list[str],
        mentioned_fnames: set[str] | None = None,
        mentioned_idents: set[str] | None = None,
    ) -> str | None:
        """Full pipeline: tags → graph → pagerank → budgeted render.

        Returns the rendered map text, or None when nothing qualifies.
        """
        if self.map_tokens <= 0 or not other_fnames:
            return None

        mentioned_fnames = mentioned_fnames or set()
        mentioned_idents = mentioned_idents or set()

        all_fnames = list(dict.fromkeys(chat_fnames + other_fnames))
        if not all_fnames:
            return None

        # Build tag map: rel_fname → list[Tag] (only .py files are parsed)
        tag_map: dict[str, list[Tag]] = {}
        for fn in all_fnames:
            abs_fn = str(self.root / fn)
            if not fn.endswith(".py"):
                continue
            if not os.path.isfile(abs_fn):
                continue
            tags = self._get_tags_cached(abs_fn, fn)
            if tags:
                tag_map[fn] = tags

        # Build defines and references
        defines: dict[str, set[str]] = collections.defaultdict(set)
        references: dict[str, dict[str, int]] = collections.defaultdict(
            lambda: collections.defaultdict(int)
        )

        for rel_fn, tags in tag_map.items():
            for tag in tags:
                if tag.kind == "def":
                    defines[tag.name].add(rel_fn)
                elif tag.kind == "ref":
                    references[tag.name][rel_fn] += 1

        # Build edges: (src, dst, ident, weight)
        chat_set = set(chat_fnames)
        edges: list[tuple[str, str, str, float]] = []

        for ident in set(defines.keys()) & set(references.keys()):
            ref_counts: dict[str, int] = references[ident]
            definers: set[str] = defines[ident]

            mul = 1.0
            if ident in mentioned_idents:
                mul *= 10
            if len(ident) >= 8 and _is_cased_name(ident):
                mul *= 10
            if ident.startswith("_"):
                mul *= 0.1
            if len(definers) > 5:
                mul *= 0.1

            for referencer, num_refs in ref_counts.items():
                weight = mul * math.sqrt(num_refs)
                if referencer in chat_set:
                    weight *= 50
                for definer in definers:
                    edges.append((referencer, definer, ident, weight))

        # Self-edge (weight 0.1) for every ident that has defs but no refs
        for ident, definers in defines.items():
            if ident not in references:
                for definer in definers:
                    edges.append((definer, definer, ident, 0.1))

        # Build adjacency structures
        nodes: set[str] = set(all_fnames)
        edges_by_source: dict[str, list[tuple[str, str, float]]] = {n: [] for n in nodes}
        for src, dst, ident, w in edges:
            if src in nodes and dst in nodes:
                edges_by_source[src].append((dst, ident, w))

        # out_adj for PageRank: src → list of (dst, weight)
        out_adj: dict[str, list[tuple[str, float]]] = {}
        for src in nodes:
            out_adj[src] = [(dst, w) for dst, _ident, w in edges_by_source[src]]

        # Personalization vector
        personalize: dict[str, float] = {}
        p_val = 100.0 / len(all_fnames)

        for fn in chat_fnames:
            if fn in nodes:
                personalize[fn] = personalize.get(fn, 0.0) + p_val

        for fn in mentioned_fnames:
            if fn in nodes:
                personalize[fn] = max(personalize.get(fn, 0.0), p_val)

        for fn in all_fnames:
            if fn not in nodes:
                continue
            parts = Path(fn).parts
            base = Path(fn).name
            stem = Path(fn).stem
            for comp in list(parts) + [base, stem]:
                if comp in mentioned_idents:
                    personalize[fn] = personalize.get(fn, 0.0) + p_val
                    break

        dangling = personalize if personalize else None

        # PageRank
        pagerank = self._pagerank(nodes, out_adj, dangling)

        # Rank distribution: distribute each source's rank across out-edges
        ranked_definitions: dict[tuple[str, str], float] = collections.defaultdict(float)
        for src in nodes:
            score = pagerank.get(src, 0.0)
            if score <= 0:
                continue
            src_edges = edges_by_source[src]
            total_w = sum(w for _, _, w in src_edges)
            if total_w <= 0:
                continue
            for dst, ident, w in src_edges:
                ranked_definitions[(dst, ident)] += score * (w / total_w)

        # Build lookup: (rel_fname, ident) → list of def Tags
        def_lookup: dict[tuple[str, str], list[Tag]] = collections.defaultdict(list)
        for rel_fn, tags in tag_map.items():
            for tag in tags:
                if tag.kind == "def":
                    def_lookup[(rel_fn, tag.name)].append(tag)

        # Build the ordered items list for rendering
        items: list[Any] = []  # Tag objects or bare path strings

        # 1. Prepend important files
        important_files = sorted(
            fn for fn in other_fnames if Path(fn).name in _IMPORTANT_BASENAMES
        )
        for fn in important_files:
            items.append(fn)

        # 2. Ranked definitions (excluding chat files)
        included_files: set[str] = set(important_files)
        for (fname, ident), score in sorted(
            ranked_definitions.items(), key=lambda x: -x[1]
        ):
            if fname in chat_set:
                continue
            if fname in included_files:
                continue
            tags_for = def_lookup.get((fname, ident))
            if tags_for:
                for t in tags_for:
                    items.append(t)
            else:
                items.append(fname)
            included_files.add(fname)

        # 3. Append remaining other-files as bare paths, ordered by pagerank then alpha
        remaining = [
            fn for fn in other_fnames
            if fn not in included_files and fn not in chat_set
        ]
        remaining.sort(key=lambda fn: (-pagerank.get(fn, 0.0), fn))
        for fn in remaining:
            items.append(fn)
            included_files.add(fn)

        if not items:
            return None

        # Budgeted render
        return self._budgeted_render(items, self.map_tokens)

    # ── PageRank (power iteration) ─────────────────────────────────────────

    @staticmethod
    def _pagerank(
        nodes: set[str],
        out_adj: dict[str, list[tuple[str, float]]],
        personalization: dict[str, float] | None,
    ) -> dict[str, float]:
        """Power-iteration PageRank with optional personalization.

        alpha=0.85, max 100 iterations, stop when L1 delta < 1e-6.
        Returns {} when the graph is empty.
        """
        if not nodes:
            return {}

        alpha = 0.85
        max_iter = 100
        tol = 1e-6
        n = len(nodes)

        # Normalize personalization to sum to 1
        if personalization:
            total_p = sum(personalization.values())
            if total_p > 0:
                personalization = {k: v / total_p for k, v in personalization.items()}
            else:
                personalization = None

        if personalization is None:
            personalization = {node: 1.0 / n for node in nodes}

        rank: dict[str, float] = {node: 1.0 / n for node in nodes}

        for _ in range(max_iter):
            new_rank: dict[str, float] = {node: 0.0 for node in nodes}
            dangling_sum = 0.0

            for node in nodes:
                r = rank[node]
                out = out_adj.get(node, [])
                if not out:
                    dangling_sum += r
                    continue
                total_w = sum(w for _, w in out)
                if total_w <= 0:
                    dangling_sum += r
                    continue
                for target, w in out:
                    if target in new_rank:
                        new_rank[target] += r * (w / total_w)

            # Teleportation + dangling redistribution
            for node in nodes:
                p = personalization.get(node, 0.0)
                new_rank[node] += (1.0 - alpha) * p + alpha * (dangling_sum / n)

            # Convergence check (L1 delta)
            delta = sum(abs(new_rank[n2] - rank[n2]) for n2 in nodes)
            rank = new_rank
            if delta < tol:
                break

        return rank

    # ── Budgeted render ────────────────────────────────────────────────────

    @staticmethod
    def _budgeted_render(items: list[Any], budget_tokens: int) -> str | None:
        """Binary-search the largest prefix of items that fits the token budget.

        Token estimate: ``len(text) // 4``. Accepts when within 15% of budget.
        Returns None if even zero items can't produce output or budget is 0.
        """
        num_items = len(items)
        if num_items == 0 or budget_tokens <= 0:
            return None

        def render_prefix(count: int) -> str:
            lines: list[str] = []
            current_file: str | None = None
            for item in items[:count]:
                if isinstance(item, Tag):
                    fn = item.rel_fname
                    if fn != current_file:
                        current_file = fn
                        lines.append(fn + ":")
                    sig = item.signature if item.signature else item.name
                    lines.append(sig[:100])
                else:
                    lines.append(str(item)[:100])
                    current_file = None
            return "\n".join(lines)

        best_text = ""
        best_count = 0

        lo, hi = 0, num_items
        while lo <= hi:
            mid = (lo + hi) // 2
            text = render_prefix(mid)
            tokens = len(text) // 4

            if tokens > budget_tokens:
                hi = mid - 1
            else:
                if mid > best_count:
                    best_text = text
                    best_count = mid
                if tokens >= budget_tokens * 0.85:
                    break
                lo = mid + 1

        if best_count == 0:
            return None
        return best_text
