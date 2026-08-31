"""RAG evaluation harness for FlashContext.

Measures answer faithfulness (and therefore hallucination rate), answer
relevancy, and context precision/recall over a fixed question set, with a
built-in A/B ablation for the cross-encoder reranker.
"""
