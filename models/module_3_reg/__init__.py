"""
models/module_3_reg
===================
Module 3：MRI-TRUS 形变配准（残差形变学习 + RAG 先验热启动）

主要组件：
    registration_net.py  - ResidualRegNet（MONAI RegUNet + 残差形变）
    warp.py              - DDF 组合 + 空间变换工具
    losses.py            - LocalNCC + LandmarkConstraint + BendingEnergy + Jacobian
    evaluator.py         - TRE/DSC/HD95/MSD/|J|<0% 评估
    dataset.py           - URegProModule3Dataset（μ-RegPro 65+8 cases）

快速使用：
    from models.module_3_reg import ResidualRegNet, build_reg_net, Module3Loss
    model  = build_reg_net()
    output = model(moving, fixed, prior_ddf)
    # output: {'ddf', 'delta_ddf', 'moved_image', 'pre_warped'}
"""

from .registration_net import ResidualRegNet, CascadeRegNet, build_reg_net
from .warp              import (compose_ddfs, ddf_to_grid, identity_ddf,
                                warp_image, warp_label, warp_points)
from .losses            import (LocalNCC, MIND_SSC, LandmarkConstraintLoss,
                                BendingEnergyLoss, JacobianRegLoss,
                                SoftDiceLoss, Module3Loss,
                                InverseConsistencyLoss)
from .evaluator         import (evaluate_single, RegistrationEvaluator,
                                compute_jacobian_det, UREGPRO_SPACING,
                                LANDMARK_NAMES)
from .dataset           import (URegProModule3Dataset, build_dataloaders,
                                LANDMARK_TYPES, N_LANDMARKS, SPACING)
from .instance_optimize import (InstanceOptimizer, build_instance_optimizer,
                                GradProjectionIO, build_grad_projection_optimizer,
                                MultiResolutionIO, build_multires_optimizer)

__version__ = '1.0.0'

__all__ = [
    # Network
    'ResidualRegNet', 'CascadeRegNet', 'build_reg_net',
    # Warp utilities
    'compose_ddfs', 'ddf_to_grid', 'identity_ddf',
    'warp_image', 'warp_label', 'warp_points',
    # Losses
    'LocalNCC', 'MIND_SSC', 'LandmarkConstraintLoss',
    'BendingEnergyLoss', 'JacobianRegLoss', 'SoftDiceLoss',
    'Module3Loss', 'InverseConsistencyLoss',
    # Evaluation
    'evaluate_single', 'RegistrationEvaluator',
    'compute_jacobian_det', 'UREGPRO_SPACING', 'LANDMARK_NAMES',
    # Dataset
    'URegProModule3Dataset', 'build_dataloaders',
    'LANDMARK_TYPES', 'N_LANDMARKS', 'SPACING',
    # Instance optimization
    'InstanceOptimizer', 'build_instance_optimizer',
    'GradProjectionIO', 'build_grad_projection_optimizer',
    'MultiResolutionIO', 'build_multires_optimizer',
]
