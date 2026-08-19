"""Tests for agent/repo_map.py — plain asserts, no pytest dependency."""

from __future__ import annotations

import os
import shutil
import sys
import tempfile
import time

# Ensure repo root is on sys.path so `agent.repo_map` resolves
_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from agent.repo_map import Tag, RepoMap, extract_tags


def test_extract_tags() -> None:
    """extract_tags finds defs and refs correctly; syntax errors yield []."""
    tmpdir = tempfile.mkdtemp(prefix="repo_map_test_")
    try:
        # Write a sample Python file
        src = (
            "CONSTANT = 42\n"
            "A, B = 1, 2\n"
            "\n"
            "def my_function(x):\n"
            "    return x + CONSTANT\n"
            "\n"
            "class MyClass:\n"
            "    CLASS_VAR = 'hello'\n"
            "\n"
            "    def my_method(self):\n"
            "        return self.CLASS_VAR\n"
            "\n"
            "result = my_function(10)\n"
            "obj = MyClass()\n"
            "val = obj.my_method()\n"
        )
        fpath = os.path.join(tmpdir, "sample.py")
        with open(fpath, "w", encoding="utf-8") as f:
            f.write(src)

        tags = extract_tags(fpath)
        assert isinstance(tags, list)
        assert len(tags) > 0

        # Check defs (Aider-faithful: module constants, classes, functions
        # and methods at any depth — but NOT class-body assignments)
        defs = [t for t in tags if t.kind == "def"]
        def_names = {t.name for t in defs}
        assert "my_function" in def_names
        assert "MyClass" in def_names
        assert "my_method" in def_names
        assert "CONSTANT" in def_names
        assert "A" in def_names
        assert "B" in def_names
        assert "result" in def_names
        assert "obj" in def_names
        assert "val" in def_names
        # Class-body assignment is NOT a def (matches Aider's python-tags.scm)
        assert "CLASS_VAR" not in def_names

        # Check signatures are non-empty for function/class defs
        func_tag = next(t for t in defs if t.name == "my_function")
        assert func_tag.signature != ""
        assert "def my_function" in func_tag.signature

        class_tag = next(t for t in defs if t.name == "MyClass")
        assert class_tag.signature != ""
        assert "class MyClass" in class_tag.signature

        # Check lines are 0-based
        assert func_tag.line == 3   # line 4 in 1-based → 3 in 0-based
        assert class_tag.line == 6  # line 7 in 1-based → 6 in 0-based

        # Refs — call sites only (Aider-faithful)
        refs = [t for t in tags if t.kind == "ref"]
        ref_names = {t.name for t in refs}
        # my_function is called on the `result = my_function(10)` line
        assert "my_function" in ref_names
        # MyClass is called via `obj = MyClass()`
        assert "MyClass" in ref_names
        # Attribute call `obj.my_method()` references the CALLED name...
        assert "my_method" in ref_names
        # ...not the base object; bare reads are not refs.
        assert "obj" not in ref_names
        assert "CONSTANT" not in ref_names  # read, not called
        assert "self" not in ref_names

        # Syntax error file yields []
        bad_path = os.path.join(tmpdir, "bad.py")
        with open(bad_path, "w", encoding="utf-8") as f:
            f.write("def broken(:\n    pass\n")
        bad_tags = extract_tags(bad_path)
        assert bad_tags == []

        # Non-existent file yields []
        missing_tags = extract_tags(os.path.join(tmpdir, "nope.py"))
        assert missing_tags == []
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


def test_cache() -> None:
    """Cache hits/misses work correctly; parse_count tracks actual parses."""
    tmpdir = tempfile.mkdtemp(prefix="repo_map_cache_test_")
    try:
        repo_root = os.path.join(tmpdir, "repo")
        os.makedirs(repo_root, exist_ok=True)
        cache_dir = os.path.join(tmpdir, "cache")

        # Write two Python files
        f1 = os.path.join(repo_root, "a.py")
        f2 = os.path.join(repo_root, "b.py")
        with open(f1, "w", encoding="utf-8") as f:
            f.write("def alpha():\n    pass\n")
        with open(f2, "w", encoding="utf-8") as f:
            f.write("def beta():\n    pass\n")

        # First construction — should parse both files
        RepoMap.parse_count = 0
        rm1 = RepoMap(root=repo_root, map_tokens=512, cache_dir=cache_dir)
        rm1.get_map(chat_fnames=["a.py"], other_fnames=["b.py"])
        rm1.close()
        count_after_first = RepoMap.parse_count
        assert count_after_first >= 2, (
            f"Expected at least 2 parses, got {count_after_first}"
        )

        # Verify sqlite file exists
        db_path = os.path.join(cache_dir, "tags.sqlite")
        assert os.path.isfile(db_path), "tags.sqlite should exist after first run"

        # Second construction — should hit cache (no new parses)
        RepoMap.parse_count = 0
        rm2 = RepoMap(root=repo_root, map_tokens=512, cache_dir=cache_dir)
        rm2.get_map(chat_fnames=["a.py"], other_fnames=["b.py"])
        rm2.close()
        count_after_second = RepoMap.parse_count
        assert count_after_second == 0, (
            f"Expected 0 parses on cache hit, got {count_after_second}"
        )

        # Touch one file (advance mtime explicitly) — only that file re-parses
        st = os.stat(f1)
        future_time = st.st_mtime + 10.0
        os.utime(f1, (future_time, future_time))

        RepoMap.parse_count = 0
        rm3 = RepoMap(root=repo_root, map_tokens=512, cache_dir=cache_dir)
        rm3.get_map(chat_fnames=["a.py"], other_fnames=["b.py"])
        rm3.close()
        count_after_touch = RepoMap.parse_count
        assert count_after_touch == 1, (
            f"Expected exactly 1 re-parse after touching a.py, got {count_after_touch}"
        )
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


def test_ranking() -> None:
    """Module A references B's symbol more than C's → B ranks above C."""
    tmpdir = tempfile.mkdtemp(prefix="repo_map_rank_test_")
    try:
        repo_root = os.path.join(tmpdir, "repo")
        os.makedirs(repo_root, exist_ok=True)
        cache_dir = os.path.join(tmpdir, "cache")

        # A.py references func_b 5 times and func_c 1 time
        with open(os.path.join(repo_root, "A.py"), "w", encoding="utf-8") as f:
            f.write(
                "from b import func_b\n"
                "from c import func_c\n"
                "\n"
                "def main():\n"
                "    func_b()\n"
                "    func_b()\n"
                "    func_b()\n"
                "    func_b()\n"
                "    func_b()\n"
                "    func_c()\n"
            )
        # B.py defines func_b
        with open(os.path.join(repo_root, "B.py"), "w", encoding="utf-8") as f:
            f.write("def func_b():\n    return 42\n")
        # C.py defines func_c
        with open(os.path.join(repo_root, "C.py"), "w", encoding="utf-8") as f:
            f.write("def func_c():\n    return 0\n")
        # README.md for important-file presence
        with open(os.path.join(repo_root, "README.md"), "w", encoding="utf-8") as f:
            f.write("# Test Project\n")

        # Basic ranking: B should appear before C in the map
        RepoMap.parse_count = 0
        rm = RepoMap(root=repo_root, map_tokens=2048, cache_dir=cache_dir)
        result = rm.get_map(
            chat_fnames=["A.py"],
            other_fnames=["B.py", "C.py", "README.md"],
        )
        rm.close()

        assert result is not None, "Map should not be None"
        pos_b = result.find("B.py")
        pos_c = result.find("C.py")
        assert pos_b != -1, f"B.py not found in map:\n{result}"
        assert pos_c != -1, f"C.py not found in map:\n{result}"
        assert pos_b < pos_c, (
            f"Expected B.py before C.py in map, but B at {pos_b}, C at {pos_c}\n"
            f"Map:\n{result}"
        )

        # Chat-file boost: putting A in chat_fnames keeps B first
        rm2 = RepoMap(root=repo_root, map_tokens=2048, cache_dir=cache_dir)
        result2 = rm2.get_map(
            chat_fnames=["A.py"],
            other_fnames=["B.py", "C.py", "README.md"],
        )
        rm2.close()
        assert result2 is not None
        pos_b2 = result2.find("B.py")
        pos_c2 = result2.find("C.py")
        assert pos_b2 != -1 and pos_c2 != -1
        assert pos_b2 < pos_c2, (
            f"With chat boost, expected B.py before C.py\nMap:\n{result2}"
        )
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


def test_budget() -> None:
    """Small budget constrains output; large budget includes important files."""
    tmpdir = tempfile.mkdtemp(prefix="repo_map_budget_test_")
    try:
        repo_root = os.path.join(tmpdir, "repo")
        os.makedirs(repo_root, exist_ok=True)
        cache_dir = os.path.join(tmpdir, "cache")

        # Create several files to give the map some content
        for i in range(5):
            with open(os.path.join(repo_root, f"mod{i}.py"), "w", encoding="utf-8") as f:
                f.write(f"def func_{i}():\n    return {i}\n")
        with open(os.path.join(repo_root, "README.md"), "w", encoding="utf-8") as f:
            f.write("# Project README\nSome description here.\n")

        # Small budget: 64 tokens → len(text)//4 <= 64*1.15 + small slack
        rm_small = RepoMap(root=repo_root, map_tokens=64, cache_dir=cache_dir)
        result_small = rm_small.get_map(
            chat_fnames=["mod0.py"],
            other_fnames=[f"mod{i}.py" for i in range(1, 5)] + ["README.md"],
        )
        rm_small.close()

        if result_small is not None:
            estimated_tokens = len(result_small) // 4
            assert estimated_tokens <= 64 * 1.15 + 10, (
                f"Token estimate {estimated_tokens} exceeds budget 64*1.15+10"
            )

        # Huge budget: should include README.md (important file)
        rm_large = RepoMap(root=repo_root, map_tokens=100000, cache_dir=cache_dir)
        result_large = rm_large.get_map(
            chat_fnames=["mod0.py"],
            other_fnames=[f"mod{i}.py" for i in range(1, 5)] + ["README.md"],
        )
        rm_large.close()

        assert result_large is not None, "Map with huge budget should not be None"
        assert "README.md" in result_large, (
            f"Expected README.md in large-budget map:\n{result_large}"
        )
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


def test_corrupt_cache_recovery() -> None:
    """Writing junk into tags.sqlite does not crash get_map."""
    tmpdir = tempfile.mkdtemp(prefix="repo_map_corrupt_test_")
    try:
        repo_root = os.path.join(tmpdir, "repo")
        os.makedirs(repo_root, exist_ok=True)
        cache_dir = os.path.join(tmpdir, "cache")
        os.makedirs(cache_dir, exist_ok=True)

        # Write a valid Python file
        with open(os.path.join(repo_root, "x.py"), "w", encoding="utf-8") as f:
            f.write("def hello():\n    return 'world'\n")

        # Write junk bytes into the sqlite file
        db_path = os.path.join(cache_dir, "tags.sqlite")
        with open(db_path, "wb") as f:
            f.write(b"THIS IS NOT A SQLITE DATABASE \x00\x01\x02\x03")

        # Construct RepoMap and call get_map — must not raise
        rm = RepoMap(root=repo_root, map_tokens=512, cache_dir=cache_dir)
        result = rm.get_map(
            chat_fnames=["x.py"],
            other_fnames=["x.py"],
        )
        rm.close()
        # Result can be None or a string; the key assertion is no exception
        assert result is None or isinstance(result, str)
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


def main() -> None:
    test_extract_tags()
    test_cache()
    test_ranking()
    test_budget()
    test_corrupt_cache_recovery()
    print("PASS")


if __name__ == "__main__":
    main()
