from run import verify
import json
r,h=verify()
print(json.dumps(dict(candidate=r["selected_version"],source_files=len(h),already_frozen=True)))
