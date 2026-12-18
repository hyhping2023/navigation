"""Query NVIDIA's public asset search API and retain its original responses.

Uses only Python's standard library. Search POSTs do not publish or edit assets.
"""
import concurrent.futures
import json
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
ENDPOINT = "https://nvidia-simready-central.hf.space/search_hybrid"
QUERIES = {
    "mini_refrigerator": "mini refrigerator",
    "classroom": "classroom school room",
    "long_table": "long work table",
    "sink": "freestanding sink",
    "whiteboard": "classroom whiteboard",
}


def search(item):
    key, query = item
    body = {
        "hybrid_text_query": query,
        "vector_queries": [{"field_name": "siglip2-embedding.embedding", "query_type": "text", "query": query}],
        "file_extension_include": "usd*",
        "return_metadata": True,
        "return_images": False,
        "limit": 15,
    }
    record = {"queried_utc": datetime.now(timezone.utc).isoformat(), "endpoint": ENDPOINT, "request": body}
    req = urllib.request.Request(ENDPOINT, data=json.dumps(body).encode(), headers={
        "Content-Type": "application/json", "x-usdsearch-storage-backend": "usdsearch-dev"
    })
    try:
        with urllib.request.urlopen(req, timeout=45) as response:
            raw = response.read(5_000_000)
            record.update({"http_status": response.status, "content_type": response.headers.get("Content-Type")})
            try:
                record["response"] = json.loads(raw)
            except json.JSONDecodeError:
                record["error"] = "Non-JSON response"
                record["response_excerpt"] = raw[:1500].decode(errors="replace")
    except (OSError, urllib.error.HTTPError) as error:
        record["error"] = str(error)
    output = HERE / f"evidence/nvidia_catalog_{key}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return key, record


if __name__ == "__main__":
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
        for key, record in executor.map(search, QUERIES.items()):
            value = record.get("response", {})
            print(key, record.get("http_status"), record.get("error", ""))
            print(json.dumps(value, ensure_ascii=False)[:1800])
