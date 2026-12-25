import contextlib
import functools
import json
from pathlib import Path
import sys
import traceback
reqs=json.loads(Path('/tmp/catalog-input.json').read_text())
if reqs[0]['source']=='ToolSandbox':
    import tool_sandbox.scenarios as factories
    factories.named_scenarios=functools.lru_cache(maxsize=1)(factories.named_scenarios)
    from tool_worker import run
elif reqs[0]['source']=='tau2-bench':
    from tau_worker import run
else:
    from office_worker import run
results={}
for req in reqs:
    try:
        with contextlib.redirect_stdout(sys.stderr):
            results[req['sample_id']]=run(req)
    except Exception as exc:
        results[req['sample_id']]={'error':type(exc).__name__+': '+str(exc),'traceback':traceback.format_exc()[-1600:]}
Path('/tmp/catalog-output.json').write_text(json.dumps(results,default=str,ensure_ascii=False))
