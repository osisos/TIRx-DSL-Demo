"""Start the Python debugger inside the interpreter launched by CodeLLDB."""

import runpy
import sys
from pathlib import Path

import debugpy


script = Path(sys.argv[1]).resolve()
debugpy.configure(subProcess=False)
debugpy.listen(("127.0.0.1", 5678))
print("TileLang Python debugger ready", flush=True)
debugpy.wait_for_client()
sys.argv = sys.argv[1:]
sys.path[0] = str(script.parent)
runpy.run_path(str(script), run_name="__main__")
