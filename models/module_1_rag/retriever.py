"""
retriever.py
============
混合检索器
"""

import sys
from pathlib import Path
from typing import List, Dict, Tuple, Optional, Union

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from core.utils import setup_logger, load_nifti

from .shape_encoder import ShapeEncoder
from .geometric_features import GeometricFeatureExtractor, GeometricFeatures
from .case_card import CaseCard
from .indexer import RAGIndexer

logger = setup_logger('RAGRetriever')


class RAGRetriever:
    """
    混合检索器

    组合多种检索策略:
    1. 形状相似度 (shape embedding)
    2. 几何特征匹配 (volume, sphericity, elongation)
    3. 规则筛选 (volume range)

    使用方法:
        retriever = RAGRetriever(index_dir='./data/processed_rag_db/embeddings')
        results = retriever.retrieve(query_mask_path, k=5)
    """

    def __init__(self,
                 index_dir: str,
                 shape_encoder: Optional[ShapeEncoder] = None,
                 feature_extractor: Optional[GeometricFeatureExtractor] = None,
                 volume_tolerance: float = 0.2,
                 weights: Dict[str, float] = None):
        """
        Args:
            index_dir: 索引目录
            shape_encoder: 形状编码器
            feature_extractor: 几何特征提取器
            volume_tolerance: 体积筛选容差 (0.2 = ±20%)
            weights: 特征权重 {'shape': 0.7, 'geo': 0.3}
        """
        self.index_dir = Path(index_dir)
        self.volume_tolerance = volume_tolerance
        self.weights = weights or {'shape': 0.7, 'geo': 0.3}

        # 初始化组件
        self.shape_encoder = shape_encoder or ShapeEncoder()
        self.feature_extractor = feature_extractor or GeometricFeatureExtractor()

        # 加载索引
        self.indexer = RAGIndexer(index_dir=index_dir)
        if (self.index_dir / 'faiss.index').exists():
            self.indexer.load()
            logger.info(f"✅ RAGRetriever 初始化: {len(self.indexer)} 病例")
        else:
            logger.warning("⚠️ 索引不存在，需要先构建")

    def retrieve(self,
                 query_mask_or_path: Union[str, Path, np.ndarray],
                 k: int = 5,
                 use_volume_filter: bool = True,
                 query_volume_mm3: Optional[float] = None) -> List[Dict]:
        """
        检索最相似的病例

        Args:
            query_mask_or_path: 查询 mask (NIfTI 路径或 numpy 数组)
            k: 返回结果数
            use_volume_filter: 是否启用体积预筛选
            query_volume_mm3: 查询体积 (mm³)，若提供则覆盖内部计算值。
                              适用于 NIfTI affine=eye(4) 场景（affine 不含真实
                              spacing 导致体积以体素数计，而非 mm³）。

        Returns:
            List of dicts: [{'case_id': ..., 'score': ..., 'case_card': ...}, ...]
        """
        logger.info("🔍 开始检索...")

        # 1. 提取查询特征
        logger.info("   提取形状特征...")
        shape_embedding = self.shape_encoder.encode(query_mask_or_path)

        logger.info("   提取几何特征...")
        geo_features = self.feature_extractor.extract(query_mask_or_path)
        # 若外部传入了正确的 mm³ 体积，优先使用（解决 affine=eye(4) 体积单位错误）
        query_volume = query_volume_mm3 if query_volume_mm3 is not None else geo_features.volume

        # 2. 体积预筛选（可选）
        candidate_ids = None
        if use_volume_filter:
            candidate_ids = self._filter_by_volume(query_volume)
            logger.info(f"   体积筛选后: {len(candidate_ids)} 候选")

        # 3. 向量检索
        # ⚠️ 关键修复：传入 geo_features 对象，而非 geo_features.to_vector()
        query_features = self._combine_features(shape_embedding, geo_features)

        # 调整 k 以获取足够的候选
        search_k = min(k * 3, len(self.indexer)) if candidate_ids else k
        raw_results = self.indexer.search(query_features, k=search_k)

        # 4. 后处理：应用筛选和重排序
        results = []
        for case_id, base_score in raw_results:
            # 体积筛选
            if candidate_ids is not None and case_id not in candidate_ids:
                continue

            # 获取病例卡片
            case_card = self.indexer.get_case(case_id)
            if case_card is None:
                continue

            # 计算综合分数
            final_score = self._compute_combined_score(
                base_score,
                geo_features,
                case_card
            )

            results.append({
                'case_id': case_id,
                'score': final_score,
                'vector_score': base_score,
                'case_card': case_card
            })

            if len(results) >= k:
                break

        # 按分数排序
        results.sort(key=lambda x: x['score'], reverse=True)

        logger.info(f"✅ 检索完成: 返回 {len(results)} 结果")
        return results[:k]

    def _filter_by_volume(self, query_volume: float) -> set:
        """体积预筛选"""
        min_vol = query_volume * (1 - self.volume_tolerance)
        max_vol = query_volume * (1 + self.volume_tolerance)

        candidates = set()
        for case_id, case_card in self.indexer.case_cards.items():
            if min_vol <= case_card.volume_mm3 <= max_vol:
                candidates.add(case_id)

        return candidates

    def _combine_features(self,
                          shape_emb: np.ndarray,
                          geo_features: GeometricFeatures) -> np.ndarray:
        """
        组合形状和几何特征

        ⚠️ 重要：必须与 CaseCard.get_search_features() 保持一致！
        当前配置：512 (shape) + 6 (geo) = 518 维

        CaseCard.get_search_features() 使用的是：
        - volume_mm3 / 100000
        - sphericity
        - elongation / 5
        - bbox_dims[0] / 100  (即 axis_lengths[0])
        - bbox_dims[1] / 100  (即 axis_lengths[1])
        - bbox_dims[2] / 100  (即 axis_lengths[2])
        """
        # 使用与 CaseCard.get_search_features() 完全相同的 6 维几何特征
        geo_vec = np.array([
            geo_features.volume / 100000,
            geo_features.sphericity,
            geo_features.elongation / 5,
            geo_features.axis_lengths[0] / 100 if len(geo_features.axis_lengths) > 0 else 0,
            geo_features.axis_lengths[1] / 100 if len(geo_features.axis_lengths) > 1 else 0,
            geo_features.axis_lengths[2] / 100 if len(geo_features.axis_lengths) > 2 else 0,
        ])
        return np.concatenate([shape_emb, geo_vec])

    def _compute_combined_score(self,
                                vector_score: float,
                                query_geo: GeometricFeatures,
                                target_card: CaseCard) -> float:
        """
        计算综合相似度分数

        结合:
        - 向量相似度 (来自 Faiss)
        - 几何特征相似度 (体积、球形度、伸长比)
        """
        # 几何特征相似度
        vol_diff = abs(query_geo.volume - target_card.volume_mm3) / max(query_geo.volume, 1)
        sph_diff = abs(query_geo.sphericity - target_card.sphericity)
        elo_diff = abs(query_geo.elongation - target_card.elongation) / max(query_geo.elongation, 1)

        geo_score = 1.0 - (vol_diff * 0.4 + sph_diff * 0.3 + elo_diff * 0.3)
        geo_score = max(0, geo_score)

        # 加权组合
        combined = (
            self.weights['shape'] * vector_score +
            self.weights['geo'] * geo_score
        )

        return combined

    def retrieve_with_context(self,
                              query_mask_path: str,
                              k: int = 5) -> Dict:
        """
        检索并返回完整的上下文信息

        返回包括:
        - 检索结果
        - 最佳匹配的仿射矩阵
        - 最佳匹配的 landmarks
        - 查询病例的几何特征
        """
        # 提取查询特征
        geo_features = self.feature_extractor.extract(query_mask_path)

        # 检索
        results = self.retrieve(query_mask_path, k=k)

        if not results:
            return {
                'results': [],
                'best_match': None,
                'query_features': geo_features.to_dict()
            }

        # 最佳匹配
        best = results[0]
        best_card = best['case_card']

        return {
            'results': results,
            'best_match': {
                'case_id': best['case_id'],
                'score': best['score'],
                'affine_matrix': np.array(best_card.affine_matrix),
                'landmarks_mri': best_card.landmarks_mri,
                'landmarks_trus': best_card.landmarks_trus
            },
            'query_features': geo_features.to_dict()
        }


# ============================================
# 测试代码
# ============================================
if __name__ == '__main__':
    import tempfile
    import nibabel as nib

    logger.info("🧪 开始测试 RAGRetriever...")

    with tempfile.TemporaryDirectory() as tmpdir:
        # 创建测试数据
        def create_ellipsoid(shape, center, radii):
            mask = np.zeros(shape, dtype=np.float32)
            for i in range(shape[0]):
                for j in range(shape[1]):
                    for k in range(shape[2]):
                        if ((i-center[0])/radii[0])**2 + \
                           ((j-center[1])/radii[1])**2 + \
                           ((k-center[2])/radii[2])**2 <= 1:
                            mask[i, j, k] = 1.0
            return mask

        # 创建多个病例
        index_dir = f"{tmpdir}/index"

        # 初始化编码器
        encoder = ShapeEncoder()
        extractor = GeometricFeatureExtractor()

        # 构建索引
        indexer = RAGIndexer(index_dir=index_dir, feature_dim=518)

        for i in range(5):
            # 创建不同大小的椭球
            mask = create_ellipsoid(
                (80, 80, 80),
                (40, 40, 40),
                (18 + i*2, 15 + i*2, 12 + i*2)
            )

            # 保存为 NIfTI
            mask_path = f"{tmpdir}/mask_{i}.nii.gz"
            affine = np.diag([0.5, 0.5, 0.5, 1.0])
            nib.save(nib.Nifti1Image(mask, affine), mask_path)

            # 提取特征
            shape_emb = encoder.encode(mask)
            geo_feat = extractor.extract(mask)

            # 创建 CaseCard
            card = CaseCard(
                case_id=f"TEST-{i:03d}",
                volume_mm3=geo_feat.volume,
                sphericity=geo_feat.sphericity,
                elongation=geo_feat.elongation,
                bbox_dims=list(geo_feat.axis_lengths),
                shape_embedding=shape_emb.tolist(),
                affine_matrix=np.eye(4).tolist(),
                landmarks_mri={'centroid': [40, 40, 40]},
                landmarks_trus={'centroid': [40, 40, 40]}
            )
            indexer.add_case(card)

        indexer.build_index()
        indexer.save()

        # 测试检索
        retriever = RAGRetriever(index_dir=index_dir)

        # 创建查询
        query_mask = create_ellipsoid((80, 80, 80), (40, 40, 40), (20, 17, 14))
        query_path = f"{tmpdir}/query.nii.gz"
        nib.save(nib.Nifti1Image(query_mask, affine), query_path)

        # 检索
        results = retriever.retrieve(query_path, k=3)

        logger.info("📊 检索结果:")
        for r in results:
            logger.info(f"   {r['case_id']}: score={r['score']:.4f}, "
                        f"volume={r['case_card'].volume_mm3:.0f} mm³")