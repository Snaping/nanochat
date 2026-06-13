"""
Distributed dataloader re-exports with extended documentation.

The two main entry points are:

* :func:`tokenizing_distributed_data_loader_bos_bestfit` — yields
  ``(inputs, targets)`` tuples.
* :func:`tokenizing_distributed_data_loader_with_state_bos_bestfit` —
  yields ``(inputs, targets, state_dict)`` triples, where
  *state_dict* can be passed back for checkpoint / resume.

Both are infinite generators that pack documents into fixed-length
rows using the **BOS-aligned Best-Fit Cropping** algorithm described
below.

Packing Algorithm — BOS-aligned Best-Fit Cropping
--------------------------------------------------
Every row in the output batch has exactly ``T + 1`` tokens (``T``
input tokens + 1 target token, shifted by one position).  The
algorithm fills each row as follows:

1. **Start with BOS.**  Every document begins with a Beginning of
   Sequence (BOS) token, so the model can always attend back to a
   known document boundary.

2. **Best-fit packing.**  A buffer of pre-tokenized documents is
   maintained (default size 1 000).  To fill the remaining space in
   a row:

   a. Search the buffer for the **largest** document that fits
      entirely in the remaining space.
   b. If such a document is found, pop it from the buffer and
      append it to the row.
   c. Repeat until no buffered document fits.

3. **Crop to fill.**  When no document fits, take the **shortest**
   document in the buffer and crop it to exactly fill the remaining
   space.  This guarantees 100 % utilization — there is never any
   padding.

4. Slide to the next row and repeat from step 2.

Key properties:

* **100 % utilization** — every token position carries real data
  (no padding).
* **~35 % of tokens are cropped** at typical sequence lengths
  (e.g. ``T = 2048``).  Cropped tokens are simply discarded; they
  are *not* wasted on padding.
* **DDP-aware** — each rank reads its own shard of row-groups so
  that no two ranks process the same data simultaneously.
* **Approximate resume** — a ``state_dict`` records the current
  parquet-file index, row-group index, and epoch, allowing training
  to resume close to (but not exactly at) the last seen position.
"""

# ---------------------------------------------------------------------------
# Re-exports from nanochat.dataloader
# ---------------------------------------------------------------------------
from nanochat.dataloader import (
    tokenizing_distributed_data_loader_bos_bestfit,
    tokenizing_distributed_data_loader_with_state_bos_bestfit,
)

__all__ = [
    "tokenizing_distributed_data_loader_bos_bestfit",
    "tokenizing_distributed_data_loader_with_state_bos_bestfit",
]
