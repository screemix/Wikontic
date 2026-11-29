"""Thread-parallel variant of dataset_inference.py -- identical setup/config
handling, only swaps StructuredInferenceWithDB for
ParallelStructuredInferenceWithDB (structured_inference_with_db_doc_parallelized.py),
which the sequential driver never wires up. The sequential pipeline measured
~85s/paragraph on MINE (gpt-oss via AIRI) -- ~20 hours projected for the
full 105-essay/842-paragraph corpus -- because it refines every extracted
triplet's type/relation/entity-name one at a time even though that work is
independent across triplets within one document. This only changes which
inference class is constructed; every other config field/behavior
(ontology DB population, qdrant backend, dump_kg) is identical.

Usage: same as dataset_inference.py --
    python inference_and_eval/dataset_inference_parallel.py --config <path>
"""
import json
import os
import warnings
from pathlib import Path
from types import SimpleNamespace

import yaml
from dotenv import load_dotenv, find_dotenv
from tqdm import tqdm
import sys

_repo_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_repo_root / "src"))
sys.path.insert(0, str(_repo_root / "analysis"))
_ = load_dotenv(_repo_root / ".env")
_ = load_dotenv(find_dotenv())

from dump_kg import dump_kg_from_backend

from wikontic.utils.openai_utils import LLMTripletExtractor
from wikontic.utils.structured_aligner import Aligner as StructuredDBAligner
from wikontic.utils.structured_inference_with_db_doc_parallelized import ParallelStructuredInferenceWithDB
from wikontic.db.factory import create_backend
from wikontic.utils.language_config import (
    prompt_folder_for_language,
    default_embedding_model_for_language,
)
from wikontic.utils.embedding_model import EMBEDDING_DIMS

from wikontic.create_ontological_triplets_db import create_ontological_triplets_database
from wikontic.create_wikidata_ontology_db import create_wikidata_ontology_database

import argparse

from wikontic.logging_config import get_logger

parser = argparse.ArgumentParser(description="Parallel KG construction with optional config file.")
parser.add_argument("--config", type=str, default=None)

logger = get_logger("KGConstructionWithDBParallel")

warnings.filterwarnings("ignore")

CONFIG_DEFAULTS = {
    "qdrant_url": ":memory:",
    "qdrant_api_key": None,
    "ontology_db_name": "wikidata_ontology",
    "triplets_db_name": "triplets_db",
    "model_name": "gpt-4o-mini",
    "dataset_path": "datasets/musique_200_test_preprocessed.json",
    "sample_start_index": 0,
    "num_samples": 50,
    "language": "en",
    "dump_kg": False,
    "proxy_env_var": None,
    "base_url_env_var": "OPENROUTER_BASE_URL",
    "api_key_env_var": "KEY",
    "save_messages": False,
    "max_workers": 8,
}


def load_config(config_path=None):
    if config_path:
        path = Path(config_path)
    elif os.environ.get("KG_CONSTRUCTION_CONFIG"):
        path = Path(os.environ["KG_CONSTRUCTION_CONFIG"])
    else:
        raise FileNotFoundError("No --config given")
    if not path.is_file():
        raise FileNotFoundError(f"Config file not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    merged = dict(CONFIG_DEFAULTS)
    for key in CONFIG_DEFAULTS:
        if key in raw:
            merged[key] = raw[key] if raw[key] is not None else CONFIG_DEFAULTS[key]
    return SimpleNamespace(**merged)


def get_jsonl_dataset(dataset_path):
    ds = {}
    with open(dataset_path, "r") as f:
        for line in f.readlines():
            line = json.loads(line)
            name = list(line.keys())[0]
            ds[name] = line[name]
    return ds


if __name__ == "__main__":
    args = parser.parse_args()
    cfg = load_config(args.config)

    effective_embedding_model = default_embedding_model_for_language(cfg.language)
    effective_embedding_dims = EMBEDDING_DIMS[effective_embedding_model]
    logger.info("Embedding model: %s (%d dims)", effective_embedding_model, effective_embedding_dims)

    triplets_db_name = cfg.triplets_db_name + "_" + cfg.model_name.replace("/", "_").replace(".", "_") + "_onto"

    qdrant_backend = create_backend(backend_type="qdrant", qdrant_url=cfg.qdrant_url, qdrant_api_key=cfg.qdrant_api_key)

    ontology_db = qdrant_backend
    required = {"entity_types", "entity_type_aliases", "properties", "property_aliases"}
    if not required.issubset(set(ontology_db.list_collection_names())):
        ontology_db = create_wikidata_ontology_database(
            backend="qdrant", mongo_uri=None, qdrant_url=cfg.qdrant_url,
            qdrant_api_key=cfg.qdrant_api_key, database=cfg.ontology_db_name,
            language=cfg.language, storage_backend=qdrant_backend,
        )
        logger.info("Wikidata ontology collections created in Qdrant backend")
    triplets_db = ontology_db
    required_t = {"entity_aliases", "triplets", "initial_triplets", "filtered_triplets", "ontology_filtered_triplets"}
    if not required_t.issubset(set(triplets_db.list_collection_names())):
        triplets_db = create_ontological_triplets_database(
            backend="qdrant", mongo_uri=None, qdrant_url=cfg.qdrant_url,
            qdrant_api_key=cfg.qdrant_api_key, db_name=triplets_db_name,
            storage_backend=ontology_db, embedding_dimensions=effective_embedding_dims,
        )
        logger.info("Ontological triplets collections created successfully: %s", triplets_db_name)

    api_key = os.getenv(cfg.api_key_env_var)
    proxy_url = os.getenv(cfg.proxy_env_var) if cfg.proxy_env_var else None
    base_url = os.getenv(cfg.base_url_env_var)
    prompt_folder = str(prompt_folder_for_language(cfg.language))

    def _extractor_factory():
        return LLMTripletExtractor(
            model=cfg.model_name, api_key=api_key, proxy=proxy_url, base_url=base_url,
            prompt_folder_path=prompt_folder, save_messages=cfg.save_messages,
        )

    aligner = StructuredDBAligner(ontology_db=ontology_db, triplets_db=triplets_db, embedding_model=effective_embedding_model)
    inference_with_db = ParallelStructuredInferenceWithDB(
        extractor_factory=_extractor_factory, aligner=aligner, triplets_db=triplets_db,
        language=cfg.language, max_workers=cfg.max_workers,
    )

    ds = get_jsonl_dataset(cfg.dataset_path)
    sampled_ids = list(ds.keys())[cfg.sample_start_index: cfg.sample_start_index + cfg.num_samples]

    for sample_id in tqdm(sampled_ids, total=len(sampled_ids)):
        texts = ds[sample_id]
        for idx, text in tqdm(enumerate(texts), total=len(texts), leave=False):
            if (
                triplets_db.get_collection("triplets").count_documents({"sample_id": sample_id, "source_text_id": idx}) == 0
                and len(text.split()) != 0
            ):
                inference_with_db.extract_triplets_with_ontology_filtering_and_add_to_db(
                    text, sample_id=sample_id, source_text_id=idx
                )
        logger.info("Finished sample %s", sample_id)

    dump_dir = _repo_root / "kg_dump"
    dump_path = dump_kg_from_backend(
        triplets_db, triplets_db_name, output_dir=str(dump_dir), include_ontology_filtered=True,
    )
    resolved = Path(dump_path).resolve()
    print(f"KG dump written to {resolved}", flush=True)
    logger.info("KG dump written to %s", resolved)
