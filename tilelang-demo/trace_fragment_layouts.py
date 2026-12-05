"""Print the Fragment behind each TVMScript metadata reference in Lower Trace."""

import ast
import re
from contextlib import contextmanager
from unittest.mock import patch

import tvm


@contextmanager
def expand_fragment_layouts():
    # Lower Trace snapshots each pass with str(mod). Limit the printer change
    # to this compilation and leave the compiler IR untouched.
    original = tvm.IRModule.__str__
    reference = re.compile(r'metadata\["tl\.Fragment"\]\[(\d+)\]')

    def render(mod):
        text = original(mod)
        if not reference.search(text):
            return text
        # The TVMScript printer owns the numbering, which can vary by pass.
        script = mod.script(show_meta=True)
        start = script.index('"""', script.index("metadata = tvm.ir.load_json("))
        end = script.index('""")', start + 3) + 3
        fragments = tvm.ir.load_json(ast.literal_eval(script[start:end]))["tl.Fragment"]
        return reference.sub(lambda m: str(fragments[int(m[1])]), text)

    with patch.object(tvm.IRModule, "__str__", render):
        yield
