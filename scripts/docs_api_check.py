#!/usr/bin/env python3
"""Fail when the manual or a README differs from the sources.

1. A declaration in a code block of the C++, C or FFTW chapter must be in the public header.
2. A function of a C header must be in its chapter, and a CMake option in build-options.md.
3. A C++ or Python code block of a README must be in a program that CI runs.
4. A shell command of a README or of install.md must be in a script or a workflow of CI.

Usage: docs_api_check.py [tree-root]. The default root is the repository of this script.
"""

import re
import sys
from pathlib import Path

root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent
failures = []


def read(*paths):
    return "\n".join((root / path).read_text() for path in paths)


def fences(text, language):
    return re.findall(rf"^```{language}\n(.*?)^```", text, re.S | re.M)


def normalize(code):
    """Leave out comments, macros, attributes, namespaces and the space that C++ ignores."""
    code = re.sub(r"//.*|/\*.*?\*/|^\s*#.*", "", code, flags=re.M)
    code = re.sub(r"\[\[nodiscard\]\]|\b(ADM_API|ADM_C_API|ADM_NODISCARD|FFTW_C_API"
                  r"|ADM_FFTW_NOEXCEPT)\b|\b(std|detail)::|\bpublic:", " ", code)
    code = re.sub(r"\bprecision_void_t<T>", "void", code)
    code = re.sub(r" ?([^\w ]) ?", r"\1", " ".join(code.split()))
    return re.sub(r"\btype_identity_t<(span<const complex<T>>)>", r"\1", code)


def declarations(code):
    """Split a code block at each `;` that is outside braces."""
    parts, depth, start = [], 0, 0
    for i, c in enumerate(code):
        depth += (c == "{") - (c == "}")
        if c == ";" and depth == 0:
            parts.append(code[start:i])
            start = i + 1
    return [part for part in map(normalize, parts) if part]


def report(what, checked, minimum=1):
    if checked < minimum:
        failures.append(f"{what}: found {checked}, expected {minimum} or more")
    print(f"{what}: {checked} checked")


for page, language, headers in (
        ("cpp-api.md", "cpp", ("include/admiral/admiral.hpp", "include/admiral/errors.hpp")),
        ("c-api.md", "c", ("include/admiral/admiral.h",)),
        ("fftw.md", "c", ("include/admiral/fftw3.h",))):
    header = normalize(read(*headers))
    chapter = read(f"docs/{page}")
    found = [d for block in fences(chapter, language) for d in declarations(block)]
    for declaration in found:
        # An inline member ends with a body or an initializer list, a class with its body.
        if not re.search(rf"(?<!\w){re.escape(declaration)}[;{{:]", header):
            failures.append(f"{page}: not in the header: {declaration}")
    report(f"{page} declarations", len(found), 10)

    if language == "c":
        # The FFTW chapter lists the double-precision names and gives the rule for the others.
        names = set(re.findall(r"\b((?:admf?|fftw)_\w+)\(", header))
        for name in sorted(names):
            if not re.search(rf"\b{name}\(", chapter):
                failures.append(f"{page}: function without a description: {name}")
        report(f"{page} functions", len(names), 10)

options = {a or b for a, b in re.findall(r"\boption\((ADM_\w+)|\bset\((ADM_\w+)\s+\S+\s+CACHE",
                         read("CMakeLists.txt", "src/CMakeLists.txt"))}
chapter = read("docs/build-options.md")
for option in sorted(options):
    if f"`{option}`" not in chapter:
        failures.append(f"build-options.md: option without a description: {option}")
report("build-options.md options", len(options), 5)

programs = "\n".join(line.strip() for path in sorted((root / "examples").rglob("*"))
                     if path.suffix in (".cpp", ".c", ".py")
                     for line in path.read_text().splitlines())
snippets = [block for page in ("README.md", "python/README.md")
            for language in ("cpp", "python") for block in fences(read(page), language)]
for block in snippets:
    if "\n".join(line.strip() for line in block.rstrip().splitlines()) not in programs:
        failures.append(f"README: code block that is in no example: {block.splitlines()[0]}")
report("README code blocks", len(snippets), 2)



def commands(text):
    lines = re.sub(r"\\\n\s*", "", text).splitlines()
    return {re.sub(r"^\s*(- )?((run|install): )?", "", line).strip() for line in lines} - {""}


tested = set().union(*(commands(path.read_text()) for path in
                       [*(root / "scripts").glob("*.sh"), *(root / ".github/workflows").glob("*.yml")]))
documented = set().union(*(commands(block) for page in ("README.md", "python/README.md", "docs/install.md")
                           for block in fences(read(page), "bash")))
for command in sorted(documented - tested):
    failures.append(f"command that CI does not run: {command}")
report("shell commands", len(documented), 5)

for failure in failures:
    print("FAIL:", failure)
print("FAIL" if failures else "PASS")
sys.exit(1 if failures else 0)
