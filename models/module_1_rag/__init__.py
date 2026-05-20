"""
Module 1: Clinical RAG (The Anatomy Retriever)
==============================================

核心功能：
1. 形状特征编码 (Med3D ResNet)
2. 几何特征计算 (体积、球形度等)
3. 伪真值形变场生成 (仿射 + TPS)
4. 病例索引与检索 (Faiss)
"""

from .shape_encoder import ShapeEncoder
from .geometric_features import GeometricFeatureExtractor
from .pseudo_gt_generator import PseudoGTGenerator
from .landmark_extractor import LandmarkExtractor
from .case_card import CaseCard, CaseCardBuilder
from .indexer import RAGIndexer
from .retriever import RAGRetriever

__all__ = [
    'ShapeEncoder',
    'GeometricFeatureExtractor',
    'PseudoGTGenerator',
    'LandmarkExtractor',
    'CaseCard',
    'CaseCardBuilder',
    'RAGIndexer',
    'RAGRetriever'
]

__version__ = '1.0.0'
