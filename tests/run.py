"""Minimal stdlib test runner. Discovers test_*.py in this directory, runs every
test_* function, and reports pass/fail counts. Exits non-zero on any failure."""
import importlib.util
import os
import sys
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))


def load(path):
    spec = importlib.util.spec_from_file_location(os.path.basename(path)[:-3], path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    files = sorted(f for f in os.listdir(HERE)
                   if f.startswith("test_") and f.endswith(".py"))
    passed = failed = 0
    failures = []
    for f in files:
        mod = load(os.path.join(HERE, f))
        for name in sorted(dir(mod)):
            if not name.startswith("test_"):
                continue
            fn = getattr(mod, name)
            if not callable(fn):
                continue
            try:
                fn()
                passed += 1
                print(f"  pass  {f}::{name}")
            except Exception as exc:  # noqa: BLE001
                failed += 1
                failures.append((f, name, exc))
                print(f"  FAIL  {f}::{name}: {exc}")
    print(f"\n{passed} passed, {failed} failed")
    if failures:
        print("\n--- tracebacks ---")
        for f, name, exc in failures:
            print(f"\n{f}::{name}")
            traceback.print_exception(type(exc), exc, exc.__traceback__)
        sys.exit(1)


if __name__ == "__main__":
    main()
