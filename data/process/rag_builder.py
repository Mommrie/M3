"""
data/process/rag_builder.py
===========================
从 crop_img/ 构建 RAG 知识库（TCIA 641 cases）

目录结构（输入）：
    data/crop_img/TCIA/{train,val,test}/{case_id}/
        fixed.nii.gz      # TRUS
        moving.nii.gz     # MRI
        fixed_mask.nii.gz
        moving_mask.nii.gz
        meta.json         # 含 unified_spacing
        fixed_lesion.nii.gz  (可选)
        moving_lesion.nii.gz (可选)

用法
----
    python data/process/rag_builder.py --max_cases 5   # 快速测试
    python data/process/rag_builder.py                  # 全量构建 (train+val)
    python data/process/rag_builder.py --splits train   # 仅 train

输出
----
    data/processed_rag_db/
    ├── embeddings/
    │   ├── faiss.index
    │   ├── features.npy
    │   ├── mapping.json
    │   └── case_cards/
    ├── atlas_masks/
    └── build_report.json
"""

import argparse
import json
import shutil
import sys
import traceback
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from core.utils import setup_logger, save_json

logger = setup_logger('RAGBuilder')

# ── 路径配置 ──────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
CROP_ROOT    = PROJECT_ROOT / "data" / "crop_img"
RAG_DB_ROOT  = PROJECT_ROOT / "data" / "processed_rag_db"
DEFAULT_SPLITS = ["train", "val"]   # test 留作评估，不入库


# ── TCIA case 扫描 ────────────────────────────────────────────

def scan_tcia_cases(
    tcia_root: Optional[Path] = None,
    splits: Optional[List[str]] = None,
) -> List[Dict]:
    """
    扫描 crop_img/TCIA 中的所有病例。

    关键：从 meta.json 读取 unified_spacing，后续几何特征提取需要。

    Returns:
        List of dicts with keys:
            case_id, split, fixed_path, moving_path,
            fixed_mask_path, moving_mask_path,
            fixed_lesion_path (or None), moving_lesion_path (or None),
            has_lesion, spacing (list[float]), prostate_volume_mm3
    """
    tcia_root = tcia_root or (CROP_ROOT / "TCIA")
    splits = splits or DEFAULT_SPLITS
    cases = []

    for split in splits:
        split_dir = tcia_root / split
        if not split_dir.exists():
            logger.warning(f"Split 目录不存在: {split_dir}")
            continue

        for case_dir in sorted(split_dir.iterdir()):
            if not case_dir.is_dir():
                continue

            fixed_path       = case_dir / "fixed.nii.gz"
            moving_path      = case_dir / "moving.nii.gz"
            fixed_mask_path  = case_dir / "fixed_mask.nii.gz"
            moving_mask_path = case_dir / "moving_mask.nii.gz"
            meta_path        = case_dir / "meta.json"

            if not all(p.exists() for p in [
                fixed_path, moving_path, fixed_mask_path, moving_mask_path, meta_path
            ]):
                logger.warning(f"  跳过不完整: {case_dir.name}")
                continue

            with open(meta_path) as f:
                meta = json.load(f)

            # 从 meta.json 读取实际 spacing（NIfTI affine 是 eye(4)，不可信）
            spacing = meta.get("unified_spacing", [1.0, 1.0, 1.0])

            fixed_lesion_path  = case_dir / "fixed_lesion.nii.gz"
            moving_lesion_path = case_dir / "moving_lesion.nii.gz"
            has_lesion = fixed_lesion_path.exists() or moving_lesion_path.exists()

            cases.append({
                "case_id":            case_dir.name,
                "split":              split,
                "fixed_path":         str(fixed_path),
                "moving_path":        str(moving_path),
                "fixed_mask_path":    str(fixed_mask_path),
                "moving_mask_path":   str(moving_mask_path),
                "fixed_lesion_path":  str(fixed_lesion_path) if fixed_lesion_path.exists() else None,
                "moving_lesion_path": str(moving_lesion_path) if moving_lesion_path.exists() else None,
                "has_lesion":         has_lesion,
                "spacing":            spacing,
                "prostate_volume_mm3": meta.get("prostate_volume_mm3", 0.0),
            })

    logger.info(f"扫描完成: {len(cases)} 个 TCIA 病例 ({', '.join(splits)})")
    lesion_count = sum(1 for c in cases if c["has_lesion"])
    logger.info(f"  其中有病灶标注: {lesion_count} 个")
    return cases


# ── RAG 知识库构建器 ──────────────────────────────────────────

class RAGKnowledgeBaseBuilder:
    """从 TCIA crop_img 构建 RAG 知识库"""

    def __init__(self, output_dir: Optional[Path] = None):
        self.output_dir      = output_dir or RAG_DB_ROOT
        self.embeddings_dir  = self.output_dir / "embeddings"
        self.atlas_masks_dir = self.output_dir / "atlas_masks"

        for d in [self.embeddings_dir, self.atlas_masks_dir]:
            d.mkdir(parents=True, exist_ok=True)

        self._shape_encoder     = None
        self._feature_extractor = None
        self._indexer           = None

    @property
    def shape_encoder(self):
        if self._shape_encoder is None:
            from models.module_1_rag.shape_encoder import ShapeEncoder
            self._shape_encoder = ShapeEncoder(feature_dim=512, target_size=(64, 64, 64))
        return self._shape_encoder

    @property
    def feature_extractor(self):
        if self._feature_extractor is None:
            from models.module_1_rag.geometric_features import GeometricFeatureExtractor
            self._feature_extractor = GeometricFeatureExtractor()
        return self._feature_extractor

    @property
    def indexer(self):
        if self._indexer is None:
            from models.module_1_rag.indexer import RAGIndexer
            self._indexer = RAGIndexer(
                index_dir=str(self.embeddings_dir),
                feature_dim=518,    # 512 shape + 6 geo
                index_type="IVF",
                nlist=20,
            )
        return self._indexer

    def build(
        self,
        cases: List[Dict],
        max_cases: Optional[int] = None,
        skip_existing: bool = True,
    ) -> Dict:
        """
        构建 RAG 知识库。

        关键修复：
        - 从 meta.json 读取 spacing 并传给 GeometricFeatureExtractor
          确保体积以 mm³ 为单位（NIfTI affine=eye(4) 不可信）
        """
        import nibabel as nib
        from models.module_1_rag.case_card import CaseCard

        if max_cases:
            cases = cases[:max_cases]

        results = {
            "total": len(cases), "success": 0,
            "failed": 0, "skipped": 0, "failed_cases": []
        }
        cards_dir = self.embeddings_dir / "case_cards"
        cards_dir.mkdir(exist_ok=True)

        for i, case in enumerate(cases):
            cid = case["case_id"]
            logger.info(f"[{i+1}/{len(cases)}] {cid}")
            card_path = cards_dir / f"{cid}.json"

            if skip_existing and card_path.exists():
                logger.info(f"  已存在，跳过")
                results["skipped"] += 1
                try:
                    existing_card = CaseCard.load(str(card_path))
                    self.indexer.add_case(existing_card)
                except Exception as e:
                    logger.warning(f"  加载失败: {e}")
                continue

            try:
                spacing = tuple(case["spacing"])   # (H, W, D) mm/vx

                # 形状 embedding（MRI mask）
                shape_emb = self.shape_encoder.encode(case["moving_mask_path"])

                # 几何特征 — 必须传 spacing，否则体积单位为 voxels
                mask_arr = nib.load(case["moving_mask_path"]).get_fdata().astype(np.float32)
                geo = self.feature_extractor.extract(mask_arr, voxel_spacing=spacing)

                card = CaseCard(
                    case_id=cid,
                    organ_type="prostate",
                    dataset_source="TCIA",
                    mri_path=case["moving_path"],
                    trus_path=case["fixed_path"],
                    mri_mask_path=case["moving_mask_path"],
                    trus_mask_path=case["fixed_mask_path"],
                    volume_mm3=geo.volume,
                    sphericity=geo.sphericity,
                    elongation=geo.elongation,
                    bbox_dims=list(geo.axis_lengths),
                    shape_embedding=shape_emb.tolist(),
                    voxel_spacing_mri=list(spacing),
                    voxel_spacing_trus=list(spacing),
                    has_lesion=case["has_lesion"],
                    lesion_info={
                        "mri_lesion":  case.get("moving_lesion_path"),
                        "trus_lesion": case.get("fixed_lesion_path"),
                    } if case["has_lesion"] else {},
                )

                card.save(str(card_path))
                self.indexer.add_case(card)
                self._copy_atlas_mask(case)

                results["success"] += 1
                logger.info(f"  OK  vol={geo.volume/1000:.1f}cm³  sph={geo.sphericity:.3f}")

            except Exception as e:
                logger.error(f"  FAIL: {e}")
                logger.debug(traceback.format_exc())
                results["failed"] += 1
                results["failed_cases"].append({"case_id": cid, "error": str(e)})

        # 构建 Faiss 索引
        n_indexed = results["success"] + results["skipped"]
        if n_indexed > 0:
            logger.info(f"\n构建 Faiss 索引 ({n_indexed} 病例)...")
            self.indexer.build_index()
            self.indexer.save()
        else:
            logger.warning("无有效病例，跳过索引构建")

        save_json(results, self.output_dir / "build_report.json")
        logger.info(
            f"完成: 总={results['total']}, 成功={results['success']}, "
            f"跳过={results['skipped']}, 失败={results['failed']}"
        )
        return results

    def _copy_atlas_mask(self, case: Dict):
        dst = self.atlas_masks_dir / f"{case['case_id']}_mri_mask.nii.gz"
        if not dst.exists():
            shutil.copy2(case["moving_mask_path"], dst)


# ── 便捷函数 ──────────────────────────────────────────────────

def build_rag_from_tcia(
    max_cases: Optional[int] = None,
    splits: Optional[List[str]] = None,
) -> Dict:
    """一键构建 TCIA RAG 知识库"""
    cases = scan_tcia_cases(splits=splits)
    if not cases:
        logger.error("未找到任何 TCIA 病例，确认 data/crop_img/TCIA/ 已生成")
        return {"error": "No cases found"}
    return RAGKnowledgeBaseBuilder().build(cases, max_cases=max_cases)


# ── CLI ───────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="构建 TCIA RAG 知识库")
    parser.add_argument("--splits", nargs="+", default=["train", "val"],
                        choices=["train", "val", "test"])
    parser.add_argument("--max_cases", type=int, default=None,
                        help="调试用：最多处理多少个 case")
    parser.add_argument("--no_skip", action="store_true",
                        help="强制重新处理已存在病例")
    args = parser.parse_args()

    logger.info(f"输入: {CROP_ROOT / 'TCIA'}")
    logger.info(f"输出: {RAG_DB_ROOT}")

    cases = scan_tcia_cases(splits=args.splits)
    if not cases:
        logger.error("未找到任何 TCIA 病例")
        return

    RAGKnowledgeBaseBuilder().build(
        cases,
        max_cases=args.max_cases,
        skip_existing=not args.no_skip,
    )


if __name__ == "__main__":
    main()
