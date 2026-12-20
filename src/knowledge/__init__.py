"""知识管理模块（模块 M05）。"""

from src.knowledge.ingestion import KnowledgeIngestor
from src.knowledge.knowledge_manager import (
    KB_IDS,
    KB_NAMES,
    KnowledgeManager,
    RetrievedChunk,
)
from src.knowledge.rag_retriever import RAGRetriever

__all__ = [
    "KB_IDS",
    "KB_NAMES",
    "KnowledgeManager",
    "RetrievedChunk",
    "RAGRetriever",
    "KnowledgeIngestor",
]
