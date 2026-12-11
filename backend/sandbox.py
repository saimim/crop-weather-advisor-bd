"""Sandboxed execution of LLM-generated pandas code (Task B2).

Security model — three layers, because Python has no true in-process sandbox:

1. Static check (AST allowlist) before anything runs. Rejected:
   * `import` / `from … import`, `global`, `nonlocal`, `class`, `async`, `with`, `try` blocks
   * any name or attribute starting with "_" (blocks `__class__`, `__globals__`, `__builtins__` escapes)
   * dangerous names: eval, exec, compile, open, input, getattr, setattr, delattr, globals, locals, vars,
     help, breakpoint, exit, quit, memoryview, os, sys, subprocess, socket, requests, urllib, shutil, pathlib,
     importlib, pickle, io, builtins
   * file / network I/O methods: every `read_*`, `to_csv`, `to_parquet`, `to_pickle`, `to_excel`, `to_sql`,
     `to_json`, `to_html`, `to_clipboard`, `to_feather`, `to_hdf`, `to_stata`, `to_xml`, `.eval()`, `.pipe()`,
     and `.query()` strings containing "@" or "__"
2. Restricted namespace: only `pd`, `np`, the three filtered DataFrames (`weather`, `yields`, `prices`) and a
   small set of safe built-ins (len, min, max, sum, round, sorted, range, …). There is no `__import__`, so
   even a missed construct cannot load a module.
3. Runtime limits: a trace function stops the code after a time budget or too many executed lines
   (protects against `while True` style loops); results are capped in size.

The code must assign its answer to a variable named `result` (DataFrame, Series or scalar).
"""

from __future__ import annotations

import ast
import builtins
import sys
import time

import numpy as np
import pandas as pd

BANNED_NAMES = {
    "eval", "exec", "compile", "open", "input", "getattr", "setattr", "delattr", "globals", "locals", "vars",
    "help", "breakpoint", "exit", "quit", "memoryview", "os", "sys", "subprocess", "socket", "requests",
    "urllib", "shutil", "pathlib", "importlib", "pickle", "io", "builtins", "type", "object", "super",
    "classmethod", "staticmethod", "property", "dir", "id", "hash", "__import__",
}
BANNED_ATTRS = {
    "to_csv", "to_parquet", "to_pickle", "to_excel", "to_sql", "to_json", "to_html", "to_clipboard",
    "to_feather", "to_hdf", "to_stata", "to_xml", "to_latex", "to_orc", "to_gbq", "eval", "pipe", "system",
    "popen", "remove", "unlink", "rmdir", "mkdir", "write", "save", "savefig", "load", "loads", "fromfile",
    "tofile", "frombuffer",
}
BANNED_NODES = (
    ast.Import, ast.ImportFrom, ast.Global, ast.Nonlocal, ast.ClassDef, ast.AsyncFunctionDef, ast.AsyncFor,
    ast.AsyncWith, ast.With, ast.Try, ast.Await, ast.Yield, ast.YieldFrom,
)
SAFE_BUILTINS = {
    name: getattr(builtins, name)
    for name in (
        "abs", "all", "any", "bool", "dict", "enumerate", "float", "int", "len", "list", "max", "min", "range",
        "round", "set", "sorted", "str", "sum", "tuple", "zip", "map", "filter", "isinstance", "reversed",
        "ValueError", "KeyError", "Exception", "True", "False", "None",
    )
    if hasattr(builtins, name)
}
MAX_LINES_EXECUTED = 200_000
TIME_LIMIT_S = 8.0
MAX_RESULT_ROWS = 2000


class SandboxError(Exception):
    """Raised for code that is rejected by the static check or fails at runtime."""


def validate(code: str) -> ast.Module:
    """Parse and check generated code against the allowlist. Raises SandboxError with a clear reason."""
    try:
        tree = ast.parse(code, mode="exec")
    except SyntaxError as exc:
        raise SandboxError(f"SyntaxError: {exc.msg} (line {exc.lineno})") from exc
    for node in ast.walk(tree):
        if isinstance(node, BANNED_NODES):
            raise SandboxError(f"Not allowed: {type(node).__name__} statements")
        if isinstance(node, ast.Name):
            if node.id.startswith("_") or node.id in BANNED_NAMES:
                raise SandboxError(f"Not allowed: name '{node.id}'")
        if isinstance(node, ast.Attribute):
            if node.attr.startswith("_"):
                raise SandboxError(f"Not allowed: private attribute '{node.attr}'")
            if node.attr in BANNED_ATTRS or node.attr.startswith("read_"):
                raise SandboxError(f"Not allowed: file/network/eval method '.{node.attr}()'")
            if node.attr == "query":
                parent_call = next(
                    (n for n in ast.walk(tree) if isinstance(n, ast.Call) and n.func is node), None
                )
                if parent_call is not None:
                    for arg in parent_call.args:
                        if isinstance(arg, ast.Constant) and isinstance(arg.value, str) and (
                            "@" in arg.value or "__" in arg.value or "import" in arg.value
                        ):
                            raise SandboxError("Not allowed: '@', '__' or 'import' inside .query()")
                    if not all(isinstance(a, ast.Constant) for a in parent_call.args):
                        raise SandboxError("Not allowed: .query() with a computed string")
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and "__" in node.value:
            raise SandboxError("Not allowed: strings containing '__'")
    has_result = any(
        isinstance(n, (ast.Assign, ast.AugAssign, ast.AnnAssign))
        and any(isinstance(t, ast.Name) and t.id == "result" for t in (getattr(n, "targets", None) or [getattr(n, "target", None)]))
        for n in ast.walk(tree)
    )
    if not has_result:
        raise SandboxError("The code must assign the answer to a variable named `result`")
    return tree


def _to_frame(value) -> pd.DataFrame:
    if isinstance(value, pd.DataFrame):
        df = value
    elif isinstance(value, pd.Series):
        df = value.to_frame(name=value.name or "value")
        if not isinstance(df.index, pd.RangeIndex):
            df = df.reset_index()
    elif isinstance(value, (dict,)):
        df = pd.DataFrame([value])
    elif isinstance(value, (list, tuple)):
        df = pd.DataFrame({"value": list(value)})
    else:
        df = pd.DataFrame({"value": [value]})
    if not isinstance(df.index, pd.RangeIndex):
        unnamed = df.index.name is None and not isinstance(df.index, pd.MultiIndex)
        is_int = pd.api.types.is_integer_dtype(df.index)
        df = df.reset_index(drop=unnamed and is_int)  # drop a leftover row-number index, keep real keys
    df.columns = [str(c) if not isinstance(c, tuple) else "_".join(str(x) for x in c if x != "") for c in df.columns]
    return df.head(MAX_RESULT_ROWS)


def run(code: str, frames: dict[str, pd.DataFrame], time_limit: float = TIME_LIMIT_S) -> tuple[pd.DataFrame, dict]:
    """Validate and execute `code`. Returns (result as DataFrame, info with timing)."""
    tree = validate(code)
    namespace = {"__builtins__": SAFE_BUILTINS, "pd": pd, "np": np}
    namespace.update({name: df for name, df in frames.items()})
    compiled = compile(tree, "<llm-code>", "exec")

    start = time.perf_counter()
    counter = {"lines": 0}

    def tracer(frame, event, arg):
        if frame.f_code.co_filename != "<llm-code>":
            return None  # only trace the generated code, not pandas internals
        if event == "line":
            counter["lines"] += 1
            if counter["lines"] > MAX_LINES_EXECUTED:
                raise SandboxError("Stopped: too many steps (possible infinite loop)")
            if time.perf_counter() - start > time_limit:
                raise SandboxError(f"Stopped: exceeded {time_limit:.0f} s time limit")
        return tracer

    old_trace = sys.gettrace()
    sys.settrace(tracer)
    try:
        exec(compiled, namespace)  # noqa: S102 — validated + restricted namespace (see module docstring)
    except SandboxError:
        raise
    except Exception as exc:  # report the error back to the LLM for the auto-retry
        raise SandboxError(f"{type(exc).__name__}: {exc}") from exc
    finally:
        sys.settrace(old_trace)
    if "result" not in namespace:
        raise SandboxError("The code did not create `result`")
    df = _to_frame(namespace["result"])
    return df, {"exec_ms": round((time.perf_counter() - start) * 1000, 1), "rows": len(df), "lines": counter["lines"]}
