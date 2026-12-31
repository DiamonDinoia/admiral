"""Write the signatures and docstrings of a stub file as C++ string constants.

Usage: docstrings.py <stub.pyi> <output.hpp>
"""

import ast
import json
import sys


def constants(body, prefix=""):
    for node in body:
        text = isinstance(node, (ast.ClassDef, ast.FunctionDef)) and ast.get_docstring(node)
        if not text:
            continue
        function = node
        if isinstance(node, ast.ClassDef):
            yield from constants(node.body, node.name + "_")
            function = next(f for f in node.body if getattr(f, "name", "") == "__new__")
        if not (prefix and node.decorator_list):  # a property has no signature
            arguments = function.args
            for a in arguments.args + arguments.kwonlyargs:
                a.annotation = None
            signature = ast.unparse(arguments).removeprefix("cls, ").replace("self", "$self, /")
            text = f"{node.name}({signature})\n--\n\n{text}"
        yield prefix + node.name, text


with open(sys.argv[1], encoding="utf-8") as stub:
    module = ast.parse(stub.read())
with open(sys.argv[2], "w", encoding="utf-8") as header:
    header.write("#pragma once\n\nnamespace doc {\n")
    for name, text in [("module", ast.get_docstring(module)), *constants(module.body)]:
        header.write(f"inline constexpr char {name}[] = {json.dumps(text)};\n")
    header.write("} // namespace doc\n")
