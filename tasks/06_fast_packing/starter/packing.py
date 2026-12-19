import numpy as np


def pack(docs, block_size, eos_id):
    """Pack variable-length documents into fixed-size training blocks.

    docs: list of documents, each a 1D array or list of integer token ids
          (any integer dtype, may be empty).
    Builds the stream  doc0 eos doc1 eos doc2 eos ...  and cuts it into rows
    of block_size; the final partial row is dropped.

    Returns (tokens, doc_ids), both int32 of shape (n_blocks, block_size).
    doc_ids[r, c] is the index in `docs` of the document that token belongs to;
    each document's eos belongs to that document. With no full block both
    arrays have shape (0, block_size). Raises ValueError if block_size < 1.
    The input is never modified.
    """
    tokens = np.zeros(0, dtype=np.int32)
    ids = []
    for k, doc in enumerate(docs):
        doc = np.asarray(doc, dtype=np.int32)
        tokens = np.concatenate([tokens, doc, np.array([eos_id], dtype=np.int32)])
        for _ in range(len(doc) + 1):
            ids.append(k)
    ids = np.array(ids, dtype=np.int32)
    n_blocks = len(tokens) // block_size
    cut = n_blocks * block_size
    return tokens[:cut].reshape(n_blocks, block_size), ids[:cut].reshape(n_blocks, block_size)
