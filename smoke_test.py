# import math
# import numpy as np

# from intelligent_product_search.preprocessing.tokenizer import tokenize
# from intelligent_product_search.retrieval.inverted_index import InvertedIndex
# from intelligent_product_search.retrieval.bm25 import BM25


# index = InvertedIndex.build(
#     product_ids=[101, 205, 307, 412],
#     texts=[
#         "modern leather chair",
#         "leather office chair",
#         "wooden dining table",
#         "chair chair cushion",
#     ],
#     tokenizer=tokenize,
# )

# bm25 = BM25(index, tokenize)

# scores = bm25.score("leather chair")

# print(scores)

# import numpy as np

# from intelligent_product_search.retrieval.top_k import (
#     select_top_k,
# )

# product_ids = np.array([
#     412, 307, 101, 205, 503, 610, 702
# ])

# scores = np.array([
#     0.7, 0.7, 0.9, 0.7, 0.4, 0.2, 0.0
# ])

# doc_ids = select_top_k(scores, product_ids, k=3)

# np.testing.assert_array_equal(
#     product_ids[doc_ids],
#     [101, 205, 307],
# )

# # K exceeds number of positive scores
# doc_ids = select_top_k(scores, product_ids, k=100)

# np.testing.assert_array_equal(
#     product_ids[doc_ids],
#     [101, 205, 307, 412, 503, 610],
# )

# # All scores are equal
# doc_ids = select_top_k(
#     np.ones(7),
#     product_ids,
#     k=3,
# )

# np.testing.assert_array_equal(
#     product_ids[doc_ids],
#     [101, 205, 307],
# )

# # No matching documents
# doc_ids = select_top_k(
#     np.zeros(7),
#     product_ids,
#     k=3,
# )

# assert len(doc_ids) == 0

# # Single best document
# doc_ids = select_top_k(scores, product_ids, k=1)

# assert product_ids[doc_ids].tolist() == [101]

# print("Top-K smoke tests passed.")

# ids, scores = bm25.search(
#     "leather chair",
#     k=2,
# )

# assert ids.tolist() == [101, 205]

# ids, scores = bm25.search(
#     "leather chair",
#     k=500,
# )

# assert ids.tolist() == [101, 205, 412]

# assert np.all(scores > 0)

# ids, scores = bm25.search("unknown", k=50)

# assert len(ids) == 0
# assert len(scores) == 0

# print("BM25 search smoke tests passed.")


product_ids = [40, 10, 30, 20, 50]

texts = [
    "chair",
    "chair chair",
    "modern leather chair",
    "modern wooden dining table",
    "",
]

query = "modern chair"