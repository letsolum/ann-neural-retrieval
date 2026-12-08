#!/usr/bin/env python3
"""Download pinned ESCI embeddings and produce row-aligned ANN benchmark inputs.

qrels.json maps query row -> corpus row -> *linear* ESCI gain (not ordinal
relevance). Zero-gain judgments are retained; missing judgments mean gain zero.
Dependencies: numpy, pyarrow, huggingface_hub.
"""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform

import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

REPO = "Qdrant/esci-products-multilingual-e5-small-embeddings"
REVISION = "5bbbfa8bef61f9e3603205bb0ef2916e78ff1aa7"
GAINS = {"E": 1.0, "S": 0.1, "C": 0.01, "I": 0.0}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path, obj):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")


def parse_judgments(row):
    """The root JSONL stores a mapping; tolerate equivalent HF nested rows."""
    judgments = row["judgments"]
    if isinstance(judgments, dict):
        return [(str(pid), label) for pid, label in judgments.items()]
    if isinstance(judgments, list):
        return [(str(j["product_id"]), j["label"]) for j in judgments]
    raise TypeError(f"Unsupported judgments structure: {type(judgments)}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output-dir", type=Path, default=Path("data/esci"))
    ap.add_argument("--cache-dir", type=Path)
    ap.add_argument("--revision", default=REVISION)
    args = ap.parse_args()
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    sources = {}
    paths = {}
    for filename in ("data/train-00000-of-00001.parquet", "queries.jsonl"):
        print(f"Downloading {filename}", flush=True)
        path = Path(hf_hub_download(repo_id=REPO, repo_type="dataset",
                                   filename=filename, revision=args.revision,
                                   cache_dir=str(args.cache_dir) if args.cache_dir else None))
        paths[filename] = path
        sources[filename] = {"sha256": sha256(path), "bytes": path.stat().st_size,
                             "url": f"https://huggingface.co/datasets/{REPO}/resolve/{args.revision}/{filename}"}
    parquet = pq.ParquetFile(paths["data/train-00000-of-00001.parquet"])
    n = parquet.metadata.num_rows
    item_ids, sample_texts = [], []
    sample_indices = set(np.linspace(0, n - 1, min(8, n), dtype=int).tolist())
    vectors = None
    raw_norm_min, raw_norm_max = float("inf"), 0.0
    offset = 0
    for batch in parquet.iter_batches(batch_size=4096, columns=["product_id", "text", "vector"]):
        rows = batch.to_pydict()
        block = np.asarray(rows["vector"], dtype=np.float32)
        if block.ndim != 2 or not np.isfinite(block).all():
            raise ValueError("Invalid embeddings shape or nonfinite vector")
        if vectors is None:
            vectors = np.lib.format.open_memmap(out / "embeddings.npy", mode="w+", dtype=np.float32,
                                                shape=(n, block.shape[1]))
        norms = np.linalg.norm(block, axis=1)
        if np.any(norms <= 0):
            raise ValueError("Zero-norm source embedding")
        raw_norm_min = min(raw_norm_min, float(norms.min()))
        raw_norm_max = max(raw_norm_max, float(norms.max()))
        block /= norms[:, None]
        vectors[offset:offset + len(block)] = block
        for j, (pid, text) in enumerate(zip(rows["product_id"], rows["text"])):
            item_ids.append(str(pid))
            if offset + j in sample_indices:
                sample_texts.append({"index": offset + j, "product_id": str(pid), "text": text})
        offset += len(block)
    if offset != n or len(set(item_ids)) != n:
        raise ValueError("Corpus row count mismatch or duplicate product IDs")
    vectors.flush()
    dimension = int(vectors.shape[1])
    del vectors
    item_to_row = {pid: i for i, pid in enumerate(item_ids)}
    query_ids, query_texts, qrels, qrel_labels = [], [], {}, {}
    counts = Counter()
    missing, total_labels = [], 0
    with open(paths["queries.jsonl"], encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            qi = len(query_ids)
            query_ids.append(str(row["query_id"]))
            query_texts.append(str(row["query"]))
            mapped, mapped_labels = {}, {}
            for pid, label in parse_judgments(row):
                if label not in GAINS:
                    raise ValueError(f"Unexpected ESCI label {label!r}")
                counts[label] += 1
                total_labels += 1
                if pid not in item_to_row:
                    missing.append({"query_id": str(row["query_id"]), "product_id": pid, "label": label})
                    continue
                key = str(item_to_row[pid])
                if key in mapped:
                    raise ValueError(f"Duplicate product judgment for query {row['query_id']}")
                mapped[key] = GAINS[label]
                mapped_labels[key] = label
            qrels[str(qi)] = mapped
            qrel_labels[str(qi)] = mapped_labels
    if len(set(query_ids)) != len(query_ids):
        raise ValueError("Duplicate query IDs")
    write_json(out / "missing_judgments.json", missing)
    if missing:
        raise ValueError(f"{len(missing)} judgments refer to absent products; inspect missing_judgments.json")
    outputs = {"item_ids.json": item_ids, "queries_text.json": query_texts,
               "query_ids.json": query_ids, "qrels.json": qrels,
               "qrel_labels.json": qrel_labels, "sample_product_texts.json": sample_texts}
    for filename, obj in outputs.items():
        write_json(out / filename, obj)
    artifact_names = ["embeddings.npy", *outputs, "missing_judgments.json"]
    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_repo": REPO, "dataset_revision": args.revision, "source_files": sources,
        "source_paper": "https://arxiv.org/abs/2206.06588", "license": "Apache-2.0",
        "corpus_count": n, "query_count": len(query_ids), "dimension": dimension,
        "total_judgments": total_labels, "label_counts": dict(counts), "missing_product_ids": len(missing),
        "zero_positive_gain_queries": sum(not any(v > 0 for v in x.values()) for x in qrels.values()),
        "zero_exact_match_queries": sum(not any(v == 1 for v in x.values()) for x in qrels.values()),
        "gains": GAINS, "gain_transform": "identity; DCG uses these gains directly",
        "qrels_format": "query row index -> corpus row index -> linear gain; JSON keys are strings",
        "row_order": "corpus parquet order; queries root JSONL order",
        "embedding_model": "intfloat/multilingual-e5-small", "corpus_prompt": "passage: ",
        "normalization": "L2; float32", "source_norm_min": raw_norm_min, "source_norm_max": raw_norm_max,
        "limitations": ["Product search, not personalized recommendation",
                        "US small-version test judged-product catalog, not full Amazon catalog",
                        "Sparse pooled judgments: unjudged products treated as zero gain",
                        "Corpus vectors supplied by Qdrant; model revision not stated by publisher"],
        "python": platform.python_version(),
        "package_versions": {p: importlib.metadata.version(p) for p in ("numpy", "pyarrow", "huggingface_hub")},
        "outputs": {name: {"sha256": sha256(out / name), "bytes": (out / name).stat().st_size} for name in artifact_names},
    }
    write_json(out / "manifest.json", manifest)
    print(json.dumps({k: manifest[k] for k in ("corpus_count", "query_count", "dimension", "total_judgments", "label_counts")}, indent=2), flush=True)


if __name__ == "__main__":
    main()
