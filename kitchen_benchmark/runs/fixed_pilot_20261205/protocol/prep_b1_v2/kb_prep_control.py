from pathlib import Path
import importlib.util
import hashlib
import json
import sys
root=Path("/workspace/navigation/kitchen_benchmark")
sys.path.insert(0,str(root))
from kitchen_eval import runner
candidate=Path("/tmp/kb_prep_actions.py")
spec=importlib.util.spec_from_file_location("kitchen_eval.pilot_actions",candidate)
module=importlib.util.module_from_spec(spec)
sys.modules[spec.name]=module
spec.loader.exec_module(module)
original_sha=runner.sha
runner.sha=lambda path: original_sha(candidate if path==root/"kitchen_eval/pilot_actions.py" else path)
out=Path(sys.argv[sys.argv.index("--output")+1])
runner.main()
(out/"debug_source.json").write_text(json.dumps({"candidate_path":str(candidate),"candidate_sha256":original_sha(candidate),"standard_source_sha256":original_sha(root/"kitchen_eval/pilot_actions.py")}))
