# nlp-project
# NFCorpus | Hybrid Retrieval with Anchored Query Refinement
**Mujahid Aziz · 26i-9005**

Development experiment on standard BEIR NFCorpus (judged dev queries). The test split is not evaluated.

The notebook follows the six modules of the system architecture, top to bottom. Run it on a GPU runtime from the first cell to the last.

![System architecture](attachment:architecture.png)

| Module (diagram) | Components (diagram) | Cells in this notebook |
| --- | --- | --- |
| 1 · Input | User query, Document corpus | Load queries and documents |
| 2 · Indexing (offline) | BM25 index, Document encoder, Document embeddings | One cell per component |
| 3 · Retrieval | Query encoder, BM25 retriever, Dense retriever | One cell per component; BM25 and Dense are the baseline rankings |
| 4 · Feedback & Refinement | Candidate pool, Feedback selector, Query refiner | One cell per component |
| 5 · Search | Restricted search, Full-corpus search | One cell per component |
| 6 · Evaluation | Relevance labels, Evaluator, Output | Labels, metrics, bootstrap, latency, saved output |

Four methods are evaluated: **BM25**, **Dense**, **Restricted refined Dense** and **Full-corpus refined Dense**.

## Run on Google Colab
Select **Runtime → Change runtime type → T4 GPU**, connect, then select **Runtime → Run all**. The first setup cell prints the allocated GPU. Setup and input cells must finish before BM25 can build its index. The final cell exports the calculated results as a ZIP.

## Setup
# Setup 1/2 · Install retrieval packages using Colab's existing CUDA PyTorch.
import os
import subprocess
import sys

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import torch

if not torch.cuda.is_available():
    raise RuntimeError(
        "CUDA is unavailable. In Colab select Runtime > Change runtime type > "
        "T4 GPU, connect, and run this cell again."
    )

gpu_name = torch.cuda.get_device_name(0)
gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1024**3
print(f"GPU: {gpu_name} | VRAM: {gpu_memory:.1f} GiB | CUDA: {torch.version.cuda}", flush=True)
if "T4" not in gpu_name:
    print("For comparable T4 latency measurements, switch the Colab runtime to T4 GPU.")

subprocess.check_call([
    sys.executable, "-m", "pip", "install", "-q",
    "sentence-transformers==3.4.1",
    "transformers==4.51.3",
    "rank-bm25==0.2.2",
])
print("Retrieval packages ready.")

# Setup 2/2 · Imports, fixed configuration and shared helpers.
import csv
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import random
import re
import shutil
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from IPython.display import display
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
from tqdm.auto import tqdm

# Dataset-specific settings
DATASET_NAME = "BEIR NFCorpus"
EVAL_SPLIT = "dev"              # development split; the test split is not evaluated
QRELS_SPLITS = ["train", "dev", "test"]
BASE_DIR = Path("/content/nfcorpus_experiment")
DATA_DIR = BASE_DIR / "data" / "nfcorpus"
BEIR_URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/nfcorpus.zip"
EXPORT_PREFIX = "nfcorpus"
EXPECTED_DOCUMENTS = None
EXPECTED_QUERIES = None
PROTOCOL_NOTE = ("Full-corpus retrieval over BEIR NFCorpus; judged dev queries used "
                 "for development; graded labels use linear gains; test split not evaluated.")

# Settings shared by all experiments (same values in every notebook)
SEED = 42
MODEL_NAME = "BAAI/bge-small-en-v1.5"
MODEL_REVISION = "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
MAX_SEQ_LENGTH = 512
BATCH_SIZE = 32
BM25_PARAMS = {"k1": 1.5, "b": 0.75, "epsilon": 0.25}
TOP_K = 100              # first retrieval depth and output depth
AGREEMENT_DEPTH = 20     # feedback candidates: top 20 of each list
FEEDBACK_LIMIT = 5       # at most five feedback documents
RRF_CONSTANT = 60        # orders the agreement documents
ALPHA = 0.7              # q' = normalize(0.7 q + 0.3 f)
NORM_EPS = 1e-12         # vector validity tolerance
BOOTSTRAP_SAMPLES = 10_000
SECOND_PASS_ROUNDS = 5
E2E_ROUNDS = 3
METRICS = ["nDCG@10", "MRR@10", "Recall@100"]

if not torch.cuda.is_available():
    raise RuntimeError("Select T4 GPU in Colab and rerun Setup 1/2.")
DEVICE = "cuda"

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if DEVICE == "cuda":
    torch.cuda.manual_seed_all(SEED)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
torch.use_deterministic_algorithms(True)

BASE_DIR.mkdir(parents=True, exist_ok=True)
checkpoint_dir = BASE_DIR / "checkpoints"
checkpoint_dir.mkdir(exist_ok=True)


def sync():
    """Wait for GPU work so timings are correct."""
    if DEVICE == "cuda":
        torch.cuda.synchronize()


def top_ids(scores, ids, k=TOP_K):
    """Top-k ids by score; stable sort keeps ties in id order."""
    order = np.argsort(-np.asarray(scores), kind="stable")[:k]
    return [ids[i] for i in order]


def safe_normalize(vector):
    """Unit vector, or None when the vector is not finite or too short."""
    if not torch.isfinite(vector).all().item():
        return None
    length = torch.linalg.vector_norm(vector)
    if not torch.isfinite(length).item() or length.item() < NORM_EPS:
        return None
    return vector / length


def write_json(path, content):
    Path(path).write_text(json.dumps(content, indent=2), encoding="utf-8")


print("Dataset:", DATASET_NAME, "| split:", EVAL_SPLIT, "| device:", DEVICE)
## Module 1 · Input
Components: **User query**, **Document corpus**. Relevance labels are read here only to choose judged queries; they are not kept and never reach retrieval.
# Module 1 · Input — components: User query, Document corpus
import subprocess
from tempfile import TemporaryDirectory
from zipfile import ZipFile

INPUT_FILES = [DATA_DIR / "corpus.jsonl", DATA_DIR / "queries.jsonl"] + [
    DATA_DIR / "qrels" / f"{split}.tsv" for split in QRELS_SPLITS
]
missing_files = [path for path in INPUT_FILES if not path.is_file() or not path.stat().st_size]

def fetch_file(url, target):
    """Download to a temporary sibling before publishing the completed file."""
    partial = target.with_name(target.name + ".part")
    try:
        subprocess.run([
            "curl", "--fail", "--location", "--silent", "--show-error",
            "--connect-timeout", "15", "--speed-time", "60", "--speed-limit", "1024",
            "--retry", "2", "--retry-delay", "2", "--output", str(partial), url,
        ], check=True)
        if partial.stat().st_size == 0:
            raise OSError(f"Empty download: {target.name}")
        partial.replace(target)
    finally:
        partial.unlink(missing_ok=True)


if missing_files:
    dataset = DATA_DIR.name
    hf_base = f"https://huggingface.co/datasets/BeIR/{dataset}"
    with TemporaryDirectory(dir=BASE_DIR) as temp:
        staging = Path(temp)
        try:
            print(f"Downloading {DATASET_NAME} from Hugging Face ...")
            for target in missing_files:
                if target.suffix == ".jsonl":
                    subset = target.stem
                    parquet = staging / f"{subset}.parquet"
                    fetch_file(
                        f"{hf_base}/resolve/main/{subset}/{subset}-00000-of-00001.parquet",
                        parquet,
                    )
                    frame = pd.read_parquet(parquet)
                    if frame.empty or not {"_id", "text"}.issubset(frame.columns):
                        raise ValueError(f"Unexpected {subset} schema")
                    frame.to_json(
                        staging / target.name, orient="records", lines=True, force_ascii=False
                    )
                else:
                    fetch_file(f"{hf_base}-qrels/resolve/main/{target.name}", staging / target.name)
        except (OSError, ValueError, ImportError, subprocess.CalledProcessError) as hf_error:
            print("Hugging Face download unavailable. Trying the BEIR ZIP mirror ...")
            try:
                archive_path = staging / f"{dataset}.zip"
                fetch_file(BEIR_URL, archive_path)
                with ZipFile(archive_path) as archive:
                    for target in missing_files:
                        member = (Path(dataset) / target.relative_to(DATA_DIR)).as_posix()
                        with archive.open(member) as source, (staging / target.name).open("wb") as dest:
                            shutil.copyfileobj(source, dest)
            except (OSError, KeyError, ValueError, subprocess.CalledProcessError) as mirror_error:
                raise RuntimeError(
                    f"Both dataset sources failed. Put the extracted BEIR files in {DATA_DIR} "
                    f"and rerun. Hugging Face: {hf_error}. BEIR ZIP: {mirror_error}"
                ) from mirror_error
        for target in missing_files:
            target.parent.mkdir(parents=True, exist_ok=True)
            (staging / target.name).replace(target)

def load_jsonl(path):
    records = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                record = json.loads(line)
                record_id = str(record["_id"])
                if record_id in records:
                    raise ValueError(f"Duplicate ID: {record_id}")
                records[record_id] = record
    return records


corpus_records = load_jsonl(DATA_DIR / "corpus.jsonl")
query_records = load_jsonl(DATA_DIR / "queries.jsonl")


def load_relevance_labels(split):
    """Read one qrels split. Used here only to pick judged queries; scoring uses it in Module 6."""
    labels = {}
    with (DATA_DIR / "qrels" / f"{split}.tsv").open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            qid, did, score = str(row["query-id"]), str(row["corpus-id"]), int(row["score"])
            if qid not in query_records or did not in corpus_records:
                raise ValueError(f"Unknown ID in qrels: {qid}, {did}")
            if did in labels.setdefault(qid, {}):
                raise ValueError(f"Duplicate judgment: {qid}, {did}")
            labels[qid][did] = score
    return labels


# Document corpus: title + abstract per document, sorted by ID.
document_ids = sorted(corpus_records)
document_texts = [
    (str(corpus_records[did].get("title") or "") + " "
     + str(corpus_records[did].get("text") or "")).strip()
    for did in document_ids
]
id_to_index = {did: position for position, did in enumerate(document_ids)}

# User queries: every query of the evaluated split with at least one relevant document.
judged = load_relevance_labels(EVAL_SPLIT)
query_ids = sorted(qid for qid, labels in judged.items()
                   if any(score > 0 for score in labels.values()))
del judged  # labels are not kept; retrieval never sees them
queries = {qid: query_records[qid]["text"] for qid in query_ids}

if EXPECTED_DOCUMENTS is not None:
    assert len(document_ids) == EXPECTED_DOCUMENTS, "Unexpected corpus size."
if EXPECTED_QUERIES is not None:
    assert len(query_ids) == EXPECTED_QUERIES, "Unexpected query count."
assert len(document_ids) >= TOP_K and len(query_ids) > 0

print(f"Documents: {len(document_ids):,} | {EVAL_SPLIT} queries: {len(query_ids):,}")
## Module 2 · Indexing (offline)
Components: **BM25 index**, **Document encoder** (frozen BGE-small), **Document embeddings**. Runs once, before any query.
# Module 2 · Indexing (offline) — component: BM25 index
if not globals().get("document_texts"):
    raise RuntimeError("Run Module 1 and check that the dataset loaded before building BM25.")

def tokenize(text):
    return re.findall(r"\b\w+\b", text.lower())

bm25_index = BM25Okapi(
    [tokenize(text) for text in document_texts],
    **BM25_PARAMS,
)

print("BM25 index built over", len(document_texts), "documents.")
# Module 2 · Indexing (offline) — component: Document encoder (frozen BGE-small)
encoder = SentenceTransformer(
    MODEL_NAME, revision=MODEL_REVISION, device=DEVICE,
    model_kwargs={"use_safetensors": True, "attn_implementation": "eager"},
)
encoder.max_seq_length = MAX_SEQ_LENGTH
encoder.float()
encoder.eval()

for parameter in encoder.parameters():
    parameter.requires_grad_(False)   # frozen: never trained

print("Encoder:", MODEL_NAME, "| device:", next(encoder.parameters()).device)
# Module 2 · Indexing (offline) — component: Document embeddings
with torch.inference_mode():
    document_embeddings = encoder.encode(
        document_texts,               # documents get no query instruction
        batch_size=BATCH_SIZE,
        normalize_embeddings=True,
        convert_to_tensor=True,
        device=DEVICE,
        show_progress_bar=True,
    ).float()

assert document_embeddings.shape == (len(document_ids), 384)
assert torch.isfinite(document_embeddings).all().item()
assert torch.allclose(
    torch.linalg.vector_norm(document_embeddings, dim=1),
    torch.ones(len(document_ids), device=document_embeddings.device),
    atol=1e-5,
), "Document embeddings are not normalized."

np.save(checkpoint_dir / "document_embeddings.npy", document_embeddings.cpu().numpy())
write_json(checkpoint_dir / "document_ids.json", document_ids)

print("Document embeddings:", tuple(document_embeddings.shape),
      "| device:", document_embeddings.device)
## Module 3 · Retrieval
Components: **Query encoder**, **BM25 retriever**, **Dense retriever**. Each retriever returns the top 100 documents. These two rankings are also the baselines sent straight to Evaluation.
# Module 3 · Retrieval — component: Query encoder (same frozen BGE-small)
def encode_queries(texts):
    with torch.inference_mode():
        return encoder.encode(
            [QUERY_PREFIX + text for text in texts],
            batch_size=BATCH_SIZE,
            normalize_embeddings=True,
            convert_to_tensor=True,
            device=DEVICE,
            show_progress_bar=len(texts) > 1,
        ).float()

query_embeddings = encode_queries([queries[qid] for qid in query_ids])

assert query_embeddings.shape == (len(query_ids), 384)
assert torch.isfinite(query_embeddings).all().item()

print("Query vectors:", tuple(query_embeddings.shape))
# Module 3 · Retrieval — component: BM25 retriever
def bm25_retrieve(query_text):
    """Top 100 documents by BM25 for the raw query text."""
    scores = bm25_index.get_scores(tokenize(query_text))
    return top_ids(scores, document_ids)

baseline_runs = {"BM25": {}, "Dense": {}}

for qid in tqdm(query_ids, desc="BM25 retriever"):
    baseline_runs["BM25"][qid] = bm25_retrieve(queries[qid])

print("BM25 rankings:", len(baseline_runs["BM25"]))
# Module 3 · Retrieval — component: Dense retriever
def dense_retrieve(query_vector):
    """Top 100 documents by cosine similarity (vectors are unit length)."""
    with torch.inference_mode():
        scores = (document_embeddings @ query_vector).cpu().numpy()
    return top_ids(scores, document_ids)

for position, qid in enumerate(tqdm(query_ids, desc="Dense retriever")):
    baseline_runs["Dense"][qid] = dense_retrieve(query_embeddings[position])

for run in baseline_runs.values():
    assert all(len(r) == len(set(r)) == TOP_K for r in run.values())

write_json(checkpoint_dir / "baseline_runs.json", baseline_runs)
print("Dense rankings:", len(baseline_runs["Dense"]))
## Module 4 · Feedback & Refinement
Components: **Candidate pool** (union of both top-100 lists), **Feedback selector** (documents in both top-20 lists, ordered by RRF, at most 5), **Query refiner** (q′ = normalize(0.7·q + 0.3·f), or q′ = q when feedback is invalid).
# Module 4 · Feedback & Refinement — component: Candidate pool
def build_candidate_pool(lexical, dense):
    """C0 = union of the BM25 and Dense top-100 lists (100 to 200 documents)."""
    return sorted(set(lexical) | set(dense))

candidate_pools = {}

for qid in query_ids:
    pool = build_candidate_pool(baseline_runs["BM25"][qid], baseline_runs["Dense"][qid])
    assert TOP_K <= len(pool) <= 2 * TOP_K
    candidate_pools[qid] = pool

write_json(checkpoint_dir / "candidate_pools.json", candidate_pools)
pool_sizes = [len(pool) for pool in candidate_pools.values()]
print("Candidate pool size min / max:", min(pool_sizes), "/", max(pool_sizes))
# Module 4 · Feedback & Refinement — component: Feedback selector
def select_feedback(lexical, dense):
    """Documents in both top-20 lists, ordered by RRF (k = 60), at most five."""
    agreement = set(lexical[:AGREEMENT_DEPTH]) & set(dense[:AGREEMENT_DEPTH])
    rrf_scores = defaultdict(float)
    for ranking in (lexical, dense):
        for rank, did in enumerate(ranking, start=1):
            rrf_scores[did] += 1.0 / (RRF_CONSTANT + rank)
    feedback = sorted(agreement, key=lambda did: (-rrf_scores[did], did))[:FEEDBACK_LIMIT]
    return feedback, len(agreement)

feedback_ids_by_query = {}
selection_records = []

for qid in query_ids:
    feedback, agreement_count = select_feedback(
        baseline_runs["BM25"][qid], baseline_runs["Dense"][qid]
    )
    feedback_ids_by_query[qid] = feedback
    selection_records.append({
        "query_id": qid,
        "candidate_pool_size": len(candidate_pools[qid]),
        "agreement_count": agreement_count,
        "feedback_count": len(feedback),
    })

selection_details = pd.DataFrame(selection_records)
write_json(checkpoint_dir / "feedback_ids.json", feedback_ids_by_query)

print("Queries with no feedback:", int((selection_details.feedback_count == 0).sum()))
print("No relevance labels were used to select feedback.")
# Module 4 · Feedback & Refinement — component: Query refiner
document_index_device = document_embeddings.device

def refine_query(query_vector, feedback_ids):
    """q' = normalize(0.7 q + 0.3 f); falls back to q' = q when feedback is invalid."""
    if not feedback_ids:
        return query_vector, "empty_feedback"
    indices = torch.tensor(
        [id_to_index[did] for did in feedback_ids],
        dtype=torch.long, device=document_index_device,
    )
    with torch.inference_mode():
        feedback_vector = safe_normalize(
            document_embeddings.index_select(0, indices).mean(dim=0)
        )
        if feedback_vector is None:
            return query_vector, "invalid_feedback_vector"
        refined = safe_normalize(ALPHA * query_vector + (1.0 - ALPHA) * feedback_vector)
    if refined is None:
        return query_vector, "invalid_refined_vector"
    return refined, "refined"

refined_query_embeddings = query_embeddings.clone()   # fallback default: q' = q
refinement_records = []

with torch.inference_mode():
    for position, qid in enumerate(tqdm(query_ids, desc="Query refiner")):
        original = query_embeddings[position]
        refined, status = refine_query(original, feedback_ids_by_query[qid])
        refined_query_embeddings[position] = refined
        refinement_records.append({
            "query_id": qid,
            "feedback_count": len(feedback_ids_by_query[qid]),
            "fallback": status != "refined",
            "status": status,
            "cos_q_qprime": float(torch.dot(original, refined).item()),
        })

refinement_details = pd.DataFrame(refinement_records)

assert torch.isfinite(refined_query_embeddings).all().item()
assert torch.allclose(
    torch.linalg.vector_norm(refined_query_embeddings, dim=1),
    torch.ones(len(query_ids), device=refined_query_embeddings.device),
    atol=1e-5,
)
fallback_rows = refinement_details.index[refinement_details.fallback].tolist()
if fallback_rows:
    assert torch.equal(refined_query_embeddings[fallback_rows], query_embeddings[fallback_rows])

np.save(checkpoint_dir / "refined_query_embeddings.npy", refined_query_embeddings.cpu().numpy())
print("Refined queries:", int((~refinement_details.fallback).sum()),
      "| fallback queries:", int(refinement_details.fallback.sum()))
## Module 5 · Search
Components: **Restricted search** (rerank the candidate pool with q′) and **Full-corpus search** (search all documents with q′). Both use the same q′.
# Module 5 · Search — component: Restricted search (within the candidate pool)
def restricted_search(refined_query, pool_ids):
    indices = torch.tensor(
        [id_to_index[did] for did in pool_ids],
        dtype=torch.long, device=document_index_device,
    )
    with torch.inference_mode():
        scores = (document_embeddings.index_select(0, indices) @ refined_query).cpu().numpy()
    assert np.isfinite(scores).all()
    return top_ids(scores, pool_ids)

restricted_runs = {}

for position, qid in enumerate(tqdm(query_ids, desc="Restricted search")):
    ranking = restricted_search(refined_query_embeddings[position], candidate_pools[qid])
    assert len(set(ranking)) == TOP_K and set(ranking) <= set(candidate_pools[qid])
    restricted_runs[qid] = ranking

print("Restricted rankings:", len(restricted_runs))
# Module 5 · Search — component: Full-corpus search (all documents)
def full_corpus_search(refined_query):
    with torch.inference_mode():
        scores = (document_embeddings @ refined_query).cpu().numpy()
    assert np.isfinite(scores).all()
    return top_ids(scores, document_ids)

full_corpus_runs = {}
search_records = []

for position, qid in enumerate(tqdm(query_ids, desc="Full-corpus search")):
    ranking = full_corpus_search(refined_query_embeddings[position])
    assert len(set(ranking)) == TOP_K
    full_corpus_runs[qid] = ranking
    search_records.append({
        "query_id": qid,
        "new_documents_outside_pool_at100": len(set(ranking) - set(candidate_pools[qid])),
    })

search_details = pd.DataFrame(search_records)
print("Full-corpus rankings:", len(full_corpus_runs))
print("Queries reaching documents outside the pool:",
      int((search_details.new_documents_outside_pool_at100 > 0).sum()))
## Module 6 · Evaluation
Components: **Relevance labels**, **Evaluator** (metrics, paired bootstrap, latency) and **Output** (results calculated and saved).
# Module 6 · Evaluation — component: Relevance labels (used only from here on)
relevance_labels = load_relevance_labels(EVAL_SPLIT)
relevance_labels = {qid: relevance_labels[qid] for qid in query_ids}

assert all(any(score > 0 for score in labels.values())
           for labels in relevance_labels.values())
print("Relevance labels loaded for", len(relevance_labels), "queries.")
# Module 6 · Evaluation — component: Evaluator (metrics for every method)
def evaluate_ranking(ranking, judgments):
    relevant = {did for did, score in judgments.items() if score > 0}
    gains = np.array([max(judgments.get(did, 0), 0) for did in ranking[:10]], dtype=float)
    ideal = np.array(sorted((s for s in judgments.values() if s > 0), reverse=True)[:10], dtype=float)
    dcg = np.sum(gains / np.log2(np.arange(2, len(gains) + 2)))
    idcg = np.sum(ideal / np.log2(np.arange(2, len(ideal) + 2)))
    mrr = next((1.0 / rank for rank, did in enumerate(ranking[:10], start=1)
                if did in relevant), 0.0)
    recall = len(set(ranking[:100]) & relevant) / len(relevant) if relevant else 0.0
    return {"nDCG@10": float(dcg / idcg) if idcg > 0 else 0.0,
            "MRR@10": mrr, "Recall@100": recall}

assert evaluate_ranking(["a"], {"a": 1}) == {"nDCG@10": 1.0, "MRR@10": 1.0, "Recall@100": 1.0}
assert evaluate_ranking(["b", "a"], {"a": 1})["MRR@10"] == 0.5

# Baseline rankings come straight from Retrieval; refined rankings come from Search.
all_runs = {
    "BM25": baseline_runs["BM25"],
    "Dense": baseline_runs["Dense"],
    "Restricted refined Dense": restricted_runs,
    "Full-corpus refined Dense": full_corpus_runs,
}

per_query_results = pd.DataFrame([
    {"query_id": qid, "Method": method, **evaluate_ranking(run[qid], relevance_labels[qid])}
    for method, run in all_runs.items() for qid in query_ids
])

summary_results = (
    per_query_results.groupby("Method", sort=False)
    .agg(Queries=("query_id", "size"), **{m: (m, "mean") for m in METRICS})
    .reset_index()
)

# Relevant documents that only the full-corpus search could reach.
discovery_records = []
for qid in query_ids:
    relevant = {did for did, s in relevance_labels[qid].items() if s > 0}
    pool = set(candidate_pools[qid])
    full = set(full_corpus_runs[qid])
    restricted = set(restricted_runs[qid])
    discovery_records.append({
        "query_id": qid,
        "new_documents_outside_pool": len(full - pool),
        "new_relevant_outside_pool": len((full - pool) & relevant),
        "relevant_lost_vs_restricted": len((restricted - full) & relevant),
    })
discovery_details = pd.DataFrame(discovery_records)

display(summary_results.round(5))
print("Queries with new relevant documents outside the pool:",
      int((discovery_details.new_relevant_outside_pool > 0).sum()))
print("Unjudged documents get zero gain; they are not necessarily irrelevant.")
# Module 6 · Evaluation — component: Evaluator (paired bootstrap, 10,000 resamples)
def paired_bootstrap(differences):
    values = np.asarray(differences, dtype=float)
    if len(values) == 0 or not np.isfinite(values).all():
        raise ValueError("Invalid paired differences.")
    rng = np.random.default_rng(SEED)
    means = np.empty(BOOTSTRAP_SAMPLES)
    for start in range(0, BOOTSTRAP_SAMPLES, 500):
        count = min(500, BOOTSTRAP_SAMPLES - start)
        indices = rng.integers(0, len(values), size=(count, len(values)))
        means[start:start + count] = values[indices].mean(axis=1)
    lower, upper = np.percentile(means, [2.5, 97.5])
    return {"Mean difference": float(values.mean()),
            "95% CI lower": float(lower), "95% CI upper": float(upper),
            "CI excludes zero": bool(lower > 0 or upper < 0)}

COMPARISONS = [
    ("Restricted refined Dense", "Dense"),
    ("Full-corpus refined Dense", "Dense"),
    ("Full-corpus refined Dense", "Restricted refined Dense"),
    ("Dense", "BM25"),
]

indexed = per_query_results.set_index(["Method", "query_id"])
bootstrap_results = pd.DataFrame([
    {"Comparison": f"{a} minus {b}", "Metric": metric, "Queries": len(query_ids),
     **paired_bootstrap(
         indexed.xs(a, level="Method").reindex(query_ids)[metric].to_numpy()
         - indexed.xs(b, level="Method").reindex(query_ids)[metric].to_numpy())}
    for a, b in COMPARISONS for metric in METRICS
])

display(bootstrap_results.round(6))
print("Paired query bootstrap, seed", SEED, "; exploratory, no multiple-comparison correction.")
# Module 6 · Evaluation — component: Evaluator (latency)
# (a) Search step only: restricted vs full-corpus with the same q'.
def second_pass(position, method):
    q = refined_query_embeddings[position]
    if method == "Restricted":
        return restricted_search(q, candidate_pools[query_ids[position]])
    return full_corpus_search(q)

# (b) End to end: every query-time module chained, from query text to top 100.
def online_pipeline(query_text, method):
    q = encode_queries([query_text])[0]                    # Retrieval: query encoder
    lexical = bm25_retrieve(query_text)                   # Retrieval: BM25 retriever
    dense = dense_retrieve(q)                             # Retrieval: dense retriever
    pool = build_candidate_pool(lexical, dense)           # Feedback: candidate pool
    feedback, _ = select_feedback(lexical, dense)         # Feedback: feedback selector
    refined, _ = refine_query(q, feedback)                # Feedback: query refiner
    if method == "Restricted":
        return restricted_search(refined, pool)           # Search: restricted
    return full_corpus_search(refined)                    # Search: full corpus

def time_ms(function, *args):
    sync()
    started = time.perf_counter()
    function(*args)
    sync()
    return (time.perf_counter() - started) * 1000

rng = np.random.default_rng(SEED)
for position in range(min(5, len(query_ids))):            # warm-up, not measured
    for method in ("Restricted", "Full-corpus"):
        second_pass(position, method)
        online_pipeline(queries[query_ids[position]], method)

latency_records = []
for kind, rounds, run in (("Search step", SECOND_PASS_ROUNDS, "second"),
                          ("End to end", E2E_ROUNDS, "online")):
    for round_number in range(1, rounds + 1):
        for position in tqdm(rng.permutation(len(query_ids)), desc=f"{kind} round {round_number}"):
            position = int(position)
            for method in rng.permutation(["Restricted", "Full-corpus"]):
                if run == "second":
                    elapsed = time_ms(second_pass, position, method)
                else:
                    elapsed = time_ms(online_pipeline, queries[query_ids[position]], method)
                latency_records.append({"Measurement": kind, "round": round_number,
                                        "query_id": query_ids[position],
                                        "Method": str(method), "latency_ms": elapsed})

latency_details = pd.DataFrame(latency_records)
latency_summary = (
    latency_details.groupby(["Measurement", "Method"], sort=False)["latency_ms"]
    .agg(Measurements="size", Median_ms="median",
         P95_ms=lambda values: values.quantile(0.95))
    .reset_index()
)
display(latency_summary.round(4))
print("End to end excludes downloads, document encoding and index building.")
# Module 6 · Evaluation — component: Output (results calculated and saved)
stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
export_dir = BASE_DIR / f"{EXPORT_PREFIX}_results_{stamp}"
export_dir.mkdir()

tables = {
    "summary.csv": summary_results,
    "per_query_metrics.csv": per_query_results,
    "bootstrap.csv": bootstrap_results,
    "discovery_details.csv": discovery_details,
    "feedback_selection.csv": selection_details,
    "refinement_details.csv": refinement_details,
    "search_details.csv": search_details,
    "latency_raw.csv": latency_details,
    "latency_summary.csv": latency_summary,
}
if "coverage" in globals():          # MS MARCO candidate-pool protocol report
    tables["candidate_coverage.csv"] = coverage
for filename, frame in tables.items():
    frame.to_csv(export_dir / filename, index=False)

write_json(export_dir / "rankings.json", all_runs)
write_json(export_dir / "candidate_pools.json", candidate_pools)
write_json(export_dir / "feedback_ids.json", feedback_ids_by_query)
shutil.copytree(checkpoint_dir, export_dir / "checkpoints")

def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()

def package_version(name):
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None

manifest = {
    "dataset": DATASET_NAME,
    "split": EVAL_SPLIT,
    "protocol": PROTOCOL_NOTE,
    "architecture": ["Input", "Indexing (offline)", "Retrieval",
                     "Feedback & Refinement", "Search", "Evaluation"],
    "methods": list(all_runs),
    "documents": len(document_ids),
    "evaluated_queries": len(query_ids),
    "model": MODEL_NAME, "model_revision": MODEL_REVISION,
    "query_instruction": QUERY_PREFIX, "max_sequence_length": MAX_SEQ_LENGTH,
    "bm25": BM25_PARAMS, "tokenization": r"lowercase \b\w+\b",
    "top_k": TOP_K, "agreement_depth": AGREEMENT_DEPTH,
    "feedback_limit": FEEDBACK_LIMIT, "rrf_constant": RRF_CONSTANT,
    "alpha": ALPHA, "norm_eps": NORM_EPS, "score_ties": "ascending document id",
    "seed": SEED, "bootstrap_samples": BOOTSTRAP_SAMPLES,
    "comparisons": [f"{a} minus {b}" for a, b in COMPARISONS],
    "latency_rounds": {"search_step": SECOND_PASS_ROUNDS, "end_to_end": E2E_ROUNDS},
    "device": DEVICE,
    "gpu": torch.cuda.get_device_name(0) if DEVICE == "cuda" else None,
    "python": platform.python_version(), "platform": platform.platform(),
    "packages": {name: package_version(name) for name in [
        "torch", "numpy", "pandas", "sentence-transformers",
        "transformers", "rank-bm25", "tokenizers"]},
    "input_sha256": {Path(path).name: file_sha256(path) for path in INPUT_FILES},
}
write_json(export_dir / "manifest.json", manifest)

checksums = {str(p.relative_to(export_dir)): file_sha256(p)
             for p in sorted(export_dir.rglob("*")) if p.is_file()}
write_json(export_dir / "checksums.json", checksums)

ax = summary_results.set_index("Method")[METRICS].plot(
    kind="bar", figsize=(10, 4.8), rot=0, ylim=(0, 1),
    color=["#1f4e79", "#5b9bd5", "#70ad47"])
ax.set_ylabel("Mean score")
ax.set_title(f"{DATASET_NAME}: four methods")
ax.legend(title="Metric", frameon=False)
ax.grid(axis="y", alpha=0.25)
plt.tight_layout()
plt.savefig(export_dir / "metrics.png", dpi=300, bbox_inches="tight")
plt.show()

archive = shutil.make_archive(str(export_dir), "zip", root_dir=export_dir)
print("Results calculated and saved:", archive)

try:
    from google.colab import files
    files.download(archive)
except ImportError:
    pass
