"""
indexer.py
==========
Faiss 索引构建与管理
"""

import os
import sys
from pathlib import Path
from typing import List, Dict, Optional, Tuple

import numpy as np
import faiss

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from core.utils import setup_logger, save_json, load_json, ensure_dir

from .case_card import CaseCard

logger = setup_logger('RAGIndexer')


class RAGIndexer:
    """
    RAG 索引管理器

    功能:
    1. 构建 Faiss 向量索引
    2. 管理 ID 到 CaseCard 的映射
    3. 支持增量更新

    使用方法:
        indexer = RAGIndexer(index_dir='./data/processed_rag_db/embeddings')
        indexer.add_case(case_card)
        indexer.build_index()
        indexer.save()
    """

    def __init__(self,
                 index_dir: str,
                 feature_dim: int = 518,  # 512 shape + 6 geo
                 index_type: str = 'IVF',
                 nlist: int = 10):
        """
        Args:
            index_dir: 索引存储目录
            feature_dim: 特征向量维度
            index_type: 索引类型 ('Flat', 'IVF', 'HNSW')
            nlist: IVF 索引的聚类数
        """
        self.index_dir = ensure_dir(index_dir)
        self.feature_dim = feature_dim
        self.index_type = index_type
        self.nlist = nlist

        # 存储
        self.case_cards: Dict[str, CaseCard] = {}
        self.id_to_idx: Dict[str, int] = {}
        self.idx_to_id: Dict[int, str] = {}
        self.features: List[np.ndarray] = []

        # Faiss 索引
        self.index: Optional[faiss.Index] = None
        self.is_trained = False

        logger.info(f"✅ RAGIndexer 初始化: dim={feature_dim}, type={index_type}")

    def add_case(self, case_card: CaseCard):
        """
        添加一个病例到索引

        Args:
            case_card: 病例卡片
        """
        case_id = case_card.case_id

        if case_id in self.case_cards:
            logger.warning(f"⚠️ 病例 {case_id} 已存在，将覆盖")

        # 获取特征向量
        features = case_card.get_search_features()

        if len(features) != self.feature_dim:
            raise ValueError(f"特征维度不匹配: {len(features)} vs {self.feature_dim}")

        # 添加到存储
        idx = len(self.features)
        self.case_cards[case_id] = case_card
        self.id_to_idx[case_id] = idx
        self.idx_to_id[idx] = case_id
        self.features.append(features)

        logger.info(f"➕ 添加病例: {case_id} (idx={idx})")

    def add_cases(self, case_cards: List[CaseCard]):
        """批量添加病例"""
        for card in case_cards:
            self.add_case(card)
        logger.info(f"📊 共添加 {len(case_cards)} 个病例")

    def build_index(self):
        """构建 Faiss 索引"""
        if len(self.features) == 0:
            raise ValueError("没有可索引的特征")

        # 转换为矩阵
        feature_matrix = np.stack(self.features, axis=0).astype(np.float32)
        n_samples = len(feature_matrix)

        logger.info(f"🔨 构建索引: {n_samples} 样本, {self.feature_dim} 维")

        # 归一化（用于余弦相似度）
        faiss.normalize_L2(feature_matrix)

        # 创建索引
        if self.index_type == 'Flat':
            # 精确搜索
            self.index = faiss.IndexFlatIP(self.feature_dim)

        elif self.index_type == 'IVF':
            # IVF 倒排索引
            nlist = min(self.nlist, n_samples // 2)
            quantizer = faiss.IndexFlatIP(self.feature_dim)
            self.index = faiss.IndexIVFFlat(quantizer, self.feature_dim, nlist)

            # 训练
            logger.info(f"   训练 IVF 索引: nlist={nlist}")
            self.index.train(feature_matrix)
            self.is_trained = True

        elif self.index_type == 'HNSW':
            # HNSW 图索引
            M = 32
            self.index = faiss.IndexHNSWFlat(self.feature_dim, M)

        else:
            raise ValueError(f"未知索引类型: {self.index_type}")

        # 添加向量
        self.index.add(feature_matrix)

        logger.info(f"✅ 索引构建完成: {self.index.ntotal} 向量")

    def save(self):
        """保存索引和元数据"""
        # 保存 Faiss 索引
        index_path = self.index_dir / 'faiss.index'
        faiss.write_index(self.index, str(index_path))
        logger.info(f"💾 保存 Faiss 索引: {index_path}")

        # 保存特征矩阵
        features_path = self.index_dir / 'features.npy'
        np.save(features_path, np.stack(self.features, axis=0))

        # 保存 ID 映射
        mapping = {
            'id_to_idx': self.id_to_idx,
            'idx_to_id': {str(k): v for k, v in self.idx_to_id.items()},
            'feature_dim': self.feature_dim,
            'index_type': self.index_type,
            'n_cases': len(self.case_cards)
        }
        save_json(mapping, self.index_dir / 'mapping.json')

        # 保存病例卡片
        cards_dir = self.index_dir / 'case_cards'
        ensure_dir(cards_dir)
        for case_id, card in self.case_cards.items():
            card.save(str(cards_dir / f'{case_id}.json'))

        logger.info(f"✅ 索引保存完成: {len(self.case_cards)} 病例")

    def load(self):
        """加载索引和元数据"""
        # 加载 Faiss 索引
        index_path = self.index_dir / 'faiss.index'
        if not index_path.exists():
            raise FileNotFoundError(f"索引不存在: {index_path}")

        self.index = faiss.read_index(str(index_path))
        logger.info(f"📂 加载 Faiss 索引: {self.index.ntotal} 向量")

        # 加载特征矩阵
        features_path = self.index_dir / 'features.npy'
        self.features = list(np.load(features_path))

        # 加载 ID 映射
        mapping = load_json(self.index_dir / 'mapping.json')
        self.id_to_idx = mapping['id_to_idx']
        self.idx_to_id = {int(k): v for k, v in mapping['idx_to_id'].items()}
        self.feature_dim = mapping['feature_dim']
        self.index_type = mapping['index_type']

        # 加载病例卡片
        cards_dir = self.index_dir / 'case_cards'
        for json_file in cards_dir.glob('*.json'):
            card = CaseCard.load(str(json_file))
            self.case_cards[card.case_id] = card

        logger.info(f"✅ 索引加载完成: {len(self.case_cards)} 病例")

    def search(self, query_features: np.ndarray, k: int = 5) -> List[Tuple[str, float]]:
        """
        搜索最相似的病例

        Args:
            query_features: 查询特征向量
            k: 返回的结果数

        Returns:
            List of (case_id, similarity_score)
        """
        if self.index is None:
            raise ValueError("索引未构建或加载")

        # 归一化
        query = query_features.astype(np.float32).reshape(1, -1)
        faiss.normalize_L2(query)

        # ⚠️ 关键修复：对于 IVF 索引，增加 nprobe 以提高召回率
        # 默认 nprobe=1 对于小数据集会导致搜索不到结果
        if hasattr(self.index, 'nprobe'):
            # 对于小数据集，搜索所有聚类
            n_total = self.index.ntotal
            if n_total < 100:
                self.index.nprobe = self.nlist  # 搜索所有聚类
            else:
                self.index.nprobe = min(self.nlist, max(4, n_total // 20))
            logger.debug(f"IVF nprobe 设置为: {self.index.nprobe}")

        # 搜索
        distances, indices = self.index.search(query, k)

        # 转换结果
        results = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx >= 0:  # -1 表示无效结果
                case_id = self.idx_to_id[idx]
                results.append((case_id, float(dist)))

        return results

    def get_case(self, case_id: str) -> Optional[CaseCard]:
        """获取病例卡片"""
        return self.case_cards.get(case_id)

    def __len__(self):
        return len(self.case_cards)


# ============================================
# 测试代码
# ============================================
if __name__ == '__main__':
    import tempfile

    logger.info("🧪 开始测试 RAGIndexer...")

    with tempfile.TemporaryDirectory() as tmpdir:
        # 创建测试 CaseCards
        cards = []
        for i in range(10):
            card = CaseCard(
                case_id=f"TEST-{i:03d}",
                volume_mm3=50000 + i * 1000,
                sphericity=0.8 + i * 0.01,
                elongation=1.5 + i * 0.1,
                bbox_dims=[40 + i, 35 + i, 30 + i],
                shape_embedding=list(np.random.randn(512))
            )
            cards.append(card)

        # 构建索引
        indexer = RAGIndexer(
            index_dir=f"{tmpdir}/index",
            feature_dim=518,
            index_type='Flat'
        )
        indexer.add_cases(cards)
        indexer.build_index()
        indexer.save()

        # 重新加载
        indexer2 = RAGIndexer(index_dir=f"{tmpdir}/index", feature_dim=518)
        indexer2.load()

        # 测试搜索
        query = cards[0].get_search_features()
        results = indexer2.search(query, k=3)

        logger.info("📊 搜索结果:")
        for case_id, score in results:
            logger.info(f"   {case_id}: {score:.4f}")
