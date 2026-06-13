"""
Data downloading utilities for the nanochat pretraining dataset.

This module re-exports dataset constants and functions from
:mod:`nanochat.dataset` and provides a programmatic API for
downloading shards (previously only available via the CLI).

The pretraining dataset is a collection of parquet files hosted on
HuggingFace.  Files are downloaded on demand with retries and atomic
writes so that partial downloads never corrupt existing data.
"""

import os
from multiprocessing import Pool

# ---------------------------------------------------------------------------
# Re-export constants and helpers from the original dataset module
# ---------------------------------------------------------------------------
from nanochat.dataset import (
    BASE_URL,
    MAX_SHARD,
    DATA_DIR,
    index_to_filename,
    download_single_file,
    list_parquet_files,
)

# Re-export the batched parquet iterator under a slightly cleaner name.
# The original ``parquets_iter_batched`` (note the typo) is kept available
# as an alias so that existing code continues to work.
from nanochat.dataset import parquets_iter_batched as parquet_iter_batched
from nanochat.dataset import parquets_iter_batched  # legacy alias


def download_shards(n_shards: int = -1, num_workers: int = 4) -> None:
    """Download pretraining dataset shards using multiprocessing.

    This is the programmatic equivalent of running::

        python -m nanochat.dataset -n <n_shards> -w <num_workers>

    In addition to the requested training shards, the validation shard
    (pinned to the last index, ``MAX_SHARD``) is **always** downloaded.

    Args:
        n_shards: Number of training shards to download.  ``-1`` means
            download all available shards (up to ``MAX_SHARD``).
        num_workers: Number of parallel download workers.
    """
    # Prepare the output directory
    os.makedirs(DATA_DIR, exist_ok=True)

    # Determine which shard indices to download
    num_train_shards = MAX_SHARD if n_shards == -1 else min(n_shards, MAX_SHARD)
    ids_to_download = list(range(num_train_shards))
    ids_to_download.append(MAX_SHARD)  # always include the validation shard

    # Download in parallel
    print(f"Downloading {len(ids_to_download)} shards using {num_workers} workers...")
    print(f"Target directory: {DATA_DIR}")
    print()
    with Pool(processes=num_workers) as pool:
        results = pool.map(download_single_file, ids_to_download)

    # Report
    successful = sum(1 for success in results if success)
    print(f"Done! Downloaded: {successful}/{len(ids_to_download)} shards to {DATA_DIR}")
