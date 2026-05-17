#!/usr/bin/env python3
"""Simple import test for Ollama LLM integration.

This script tries to import `Ollama` from either `langchain_ollama`
or `langchain.llms` and reports success/failure. It does not attempt
to contact any Ollama runtime — only checks Python-side availability.
"""
import sys
import importlib
import traceback


def try_import():
    # Inspect langchain_ollama if available
    candidates = ["Ollama", "OllamaLLM", "ChatOllama"]

    try:
        mod = importlib.import_module("langchain_ollama")
        print("OK: langchain_ollama imported")
        print("module file:", getattr(mod, "__file__", None))
        names = [n for n in dir(mod) if not n.startswith("__")]
        print("exported names (langchain_ollama):", names)
        for name in candidates:
            if hasattr(mod, name):
                print(f"Found candidate in langchain_ollama: {name}")
                return getattr(mod, name)
    except Exception as e:
        print("langchain_ollama import failed:", str(e))

    # Inspect langchain.llms if available
    try:
        mod2 = importlib.import_module("langchain.llms")
        print("OK: langchain.llms imported")
        print("module file:", getattr(mod2, "__file__", None))
        names2 = [n for n in dir(mod2) if not n.startswith("__")]
        print("exported names (langchain.llms):", names2)
        for name in candidates:
            if hasattr(mod2, name):
                print(f"Found candidate in langchain.llms: {name}")
                return getattr(mod2, name)
    except Exception as e:
        print("langchain.llms import failed:", str(e))

    return None


def main():
    Ollama = try_import()
    if Ollama is None:
        print("ERROR: Ollama class not found after import attempts")
        sys.exit(2)

    print("FOUND Ollama class:", Ollama)
    try:
        import inspect
        sig = inspect.signature(Ollama)
        print("Ollama signature:", sig)
    except Exception as e:
        print("Could not get signature:", e)

    print("IMPORT TEST COMPLETE")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.exit(3)
