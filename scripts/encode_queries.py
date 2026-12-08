#!/usr/bin/env python3
"""Encode ESCI queries using E5 and verify compatibility with supplied vectors.

Uses transformers directly: masked mean pooling over all attended tokens,
max_length=512, L2 normalization, float32 inference. No model training.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import time
import warnings

import numpy as np
import torch
import torch.nn.functional as F
from huggingface_hub import HfApi
from transformers import AutoModel, AutoTokenizer


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", type=Path, default=Path("data/esci"))
    ap.add_argument("--model", default="intfloat/multilingual-e5-small")
    ap.add_argument("--revision", default="614241f622f53c4eeff9890bdc4f31cfecc418b3", help="Pinned to the model SHA used in this experiment")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--min-verification-cosine", type=float, default=0.99)
    args = ap.parse_args()
    if args.batch_size < 1:
        raise ValueError("batch size must be positive")
    torch.set_num_threads(args.threads)
    torch.manual_seed(42)
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable; specify --device cpu explicitly if intended")
    # Avoid TF32 differences against the published FP32 embedding model.
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    revision = HfApi().model_info(args.model, revision=args.revision).sha
    print(f"Loading {args.model} revision={revision} on {args.device}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=revision)
    model = AutoModel.from_pretrained(args.model, revision=revision)
    model.eval().to(args.device)
    data = args.data_dir
    query_path = data / "queries_text.json"
    texts = json.loads(query_path.read_text(encoding="utf-8"))
    samples = json.loads((data / "sample_product_texts.json").read_text(encoding="utf-8"))
    corpus = np.load(data / "embeddings.npy", mmap_mode="r")

    @torch.inference_mode()
    def encode(batch_texts, prefix):
        batch = tokenizer([prefix + t for t in batch_texts], max_length=512,
                          padding=True, truncation=True, return_tensors="pt")
        batch = {key: value.to(args.device) for key, value in batch.items()}
        hidden = model(**batch).last_hidden_state
        mask = batch["attention_mask"].bool()
        hidden = hidden.masked_fill(~mask[..., None], 0.0)
        pooled = hidden.sum(dim=1) / mask.sum(dim=1)[..., None]
        return F.normalize(pooled, p=2, dim=1).float().cpu().numpy()

    verification_vectors = encode([s["text"] for s in samples], "passage: ")
    expected = np.asarray(corpus[[s["index"] for s in samples]])
    if expected.shape != verification_vectors.shape:
        raise ValueError(f"Model dimension mismatch {verification_vectors.shape} != {expected.shape}")
    cosine = np.einsum("ij,ij->i", expected, verification_vectors)
    compatible = bool(np.all(cosine >= args.min_verification_cosine))
    verification = {"sample_count": len(samples), "threshold": args.min_verification_cosine,
                    "all_passed": compatible, "minimum_cosine": float(cosine.min()),
                    "mean_cosine": float(cosine.mean()),
                    "rows": [{"index": s["index"], "product_id": s["product_id"], "cosine": float(c)}
                             for s, c in zip(samples, cosine)]}
    print("Corpus re-encoding check: " + json.dumps(verification), flush=True)
    (data / "compatibility_check.json").write_text(json.dumps(verification, indent=2) + "\n")
    if not compatible:
        raise RuntimeError("MODEL/CORPUS EMBEDDING MISMATCH: inspect compatibility_check.json; refusing to encode incompatible queries")
    start = time.perf_counter()
    output = np.lib.format.open_memmap(data / "queries.npy", mode="w+", dtype=np.float32,
                                       shape=(len(texts), corpus.shape[1]))
    for i in range(0, len(texts), args.batch_size):
        encoded = encode(texts[i:i + args.batch_size], "query: ")
        if not np.isfinite(encoded).all():
            raise ValueError("Nonfinite query embeddings")
        output[i:i + len(encoded)] = encoded
        if i % (10 * args.batch_size) == 0:
            print(f"Encoded {i + len(encoded)}/{len(texts)} queries", flush=True)
    output.flush()
    elapsed = time.perf_counter() - start
    norms = np.linalg.norm(output, axis=1)
    if not np.allclose(norms, 1, atol=1e-5):
        raise ValueError("Output vectors are not unit normalized")
    del output
    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "model": args.model, "requested_revision": args.revision, "resolved_revision": revision,
        "pooling": "attention-mask mean pooling including special tokens", "max_length": 512,
        "prefix": "query: ", "normalization": "L2", "dtype": "float32", "tf32": False,
        "device": args.device, "gpu_name": torch.cuda.get_device_name(torch.device(args.device)) if args.device.startswith("cuda") else None,
        "batch_size": args.batch_size, "threads": args.threads,
        "queries": len(texts), "dimension": int(corpus.shape[1]), "encoding_seconds": elapsed,
        "corpus_compatibility_verification": verification,
        "queries_text_sha256": sha256(query_path), "queries_npy_sha256": sha256(data / "queries.npy"),
        "corpus_manifest_sha256": sha256(data / "manifest.json"),
        "python": platform.python_version(),
        "package_versions": {p: importlib.metadata.version(p) for p in ("torch", "transformers", "numpy", "huggingface_hub")},
    }
    (data / "encoding_manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Saved {len(texts)} query vectors in {elapsed:.1f}s; compatibility_passed={compatible}", flush=True)


if __name__ == "__main__":
    main()
