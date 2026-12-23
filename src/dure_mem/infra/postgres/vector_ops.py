"""Vectors and model names as pgvector and the embedding columns take them, shared by the embedding cache and the
search."""

from dure_mem.domain.vectors import vector_problem
from dure_mem.ports.embedder import EMBEDDING_DIM, Vector


def check_model(model: object) -> None:
    if not isinstance(model, str) or not model:
        raise ValueError("model must be a non-empty string")


def vector_literal(emb: Vector) -> str:
    """The text form pgvector parses, '[x,y,...]', for a vector vector_problem takes, the rule the embedder applies
    to each answer too. Each value is written with repr, which reads back exactly."""
    problem = vector_problem(emb, EMBEDDING_DIM)
    if problem is not None:
        raise ValueError(f"the vector {problem}")
    return "[" + ",".join(repr(float(value)) for value in emb) + "]"


def parse_vector(text: str) -> Vector:
    return tuple(float(value) for value in text.strip("[]").split(","))
