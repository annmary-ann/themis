"""Paragraph and query embeddings, behind a small interface (see ADR-0008).

``base`` holds the interface and the pure windowing logic, so they can be tested without
a model. ``local`` wraps the real model and is imported only when one is needed.
"""
