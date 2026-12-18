set -eu
out=depth_method/outputs/v5_service_return_20261119
case_dir="$out/trial/runs/kitchen20_12"
while ! test -s "$case_dir/launcher_completion.json"; do
    if test -s "$case_dir/failure.json"; then exit 1; fi
    sleep 8
done
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 our_method/.venv/bin/python depth_method/outputs/v5_memory_return_20261119/build_media.py --case "$case_dir" --output "$out/actual.webm" --label "v5 service-side recall" > "$out/media.log" 2>&1
while ! test -s "$case_dir/native_lease_validation.json"; do sleep 8; done
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 our_method/.venv/bin/python "$out/report.py" > "$out/report.log" 2>&1
