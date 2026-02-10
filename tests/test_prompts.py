"""Tests for prompt loading utilities."""

import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.prompts.loader import load_prompt, list_prompts


def test_load_prompt():
    with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
        f.write("You are a helpful assistant.")
        f.flush()
        result = load_prompt(f.name)
        assert result == "You are a helpful assistant."
    os.unlink(f.name)


def test_load_prompt_strips_whitespace():
    with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
        f.write("  Hello world  \n\n")
        f.flush()
        result = load_prompt(f.name)
        assert result == "Hello world"
    os.unlink(f.name)


def test_load_prompt_file_not_found():
    try:
        load_prompt("/nonexistent/path.txt")
        assert False, "Should have raised FileNotFoundError"
    except FileNotFoundError:
        pass


def test_list_prompts():
    with tempfile.TemporaryDirectory() as tmpdir:
        for name in ["v1.txt", "v2.txt", "notes.md"]:
            with open(os.path.join(tmpdir, name), "w") as f:
                f.write("test")
        files = list_prompts(tmpdir)
        assert len(files) == 2
        assert all(f.suffix == ".txt" for f in files)


def test_list_prompts_empty_dir():
    with tempfile.TemporaryDirectory() as tmpdir:
        files = list_prompts(tmpdir)
        assert len(files) == 0


def test_list_prompts_nonexistent_dir():
    files = list_prompts("/nonexistent/dir")
    assert len(files) == 0
