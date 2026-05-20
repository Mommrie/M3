from . import configlib
import importlib
from .config_utils import print_config
import sys
from types import SimpleNamespace
import ujson


project_list = [
    'Affine',
    'Longitudinal',
    'CrossMod',
    'ConditionalSeg',
    'Icn',
    'WeakSup',
    'CBCTUnetSeg',
    'mpmrireg'
]

def get_project():
    command_line = ' '.join(sys.argv)
    for pj in project_list:
        segment = f"--project {pj}"
        if segment in command_line:
            return pj
    raise NotImplementedError


importlib.import_module(f"config.{get_project()}_train_config")

parser = configlib.add_parser("General config")
# General global options
parser.add_argument('--project', default=None, type=str, help=f'the project name {project_list}')
parser.add_argument('--exp_name', default=None, type=str, help='the name of the experiment you want to add.')
parser.add_argument('--method', default='unsupervised', type=str, help='method type: unsupervised/mixed/joint/privileged/B0')
parser.add_argument('--data_name', default='Mureg', type=str, help='the name of the database: Mureg, Abdomen, CuRIOUS')
parser.add_argument('--data_path', default='/home/adminer/qilin/data/segmet_data', type=str, help='the path to the data')


# Dataloader options / augmentations
parser.add_argument('--input_shape', default=[128, 128, 128], nargs='+', type=int, help='the shape of the images')
parser.add_argument('--input_shape_2', default=[81, 118, 88], nargs='+', type=int, help='the shape of the images')
parser.add_argument('--input_shape_after', default=[128, 128, 128], nargs='+', type=int, help='the shape of the images')


parser.add_argument('--voxel_size', default=[1.0, 1.0, 1.0], nargs='+', type=float, help='the size of the voxel')
parser.add_argument('--affine_scale', default=0.2, type=float, help='affine transformation, scale 0 means not to add.')
parser.add_argument('--affine_seed', default=None, type=int, help='random seed for affine transformation')
parser.add_argument('--patched', default=0, type=float, help='take the cropped image patches as network input')
parser.add_argument('--patch_size', default=[64, 64, 64], nargs='+', type=int, help='patch size, only used when --patched is 1.')
parser.add_argument('--inf_patch_stride_factors', default=[4, 4, 4], nargs='+', type=int, help='stride for getting patch in inference, stride=patchsize//this_factor')
parser.add_argument('--mi_resample_count', default=5, type=int, help='affine resampling time')

# idea & log
parser.add_argument('--segmet_idea', default=1, type=int, help='input layer selection scheme  1: use only image patches  2: use only predicted masks  3: use both  4: image augmentation')
parser.add_argument('--loss_idea', default=0, type=int, help='loss calculation selection scheme  0: free  1: img (lcc)  2: pre-seg  3: img + pre-seg  4: true-seg  5: img + true-seg')
parser.add_argument('--segmet_ifCycle', default=0, type=int, help='whether to use bidirectional consistency (weighted)  =0: no  <0: global bidirectional  >0: distributed bidirectional')
parser.add_argument('--reg_direction', default=2, type=int, help='registration direction:  1: from us to mr  2: from mr to us')
parser.add_argument('--wandb_log', default=0, type=int, help='scheme selection  0: do not use wandb  1: use wandb to log data  2: use wandb to log data and images')


# General Training options
parser.add_argument('--lr', default=3e-5, type=float, help='Learning rate.')
parser.add_argument('--batch_size', default=1, type=int, help='The number of batch size.')
parser.add_argument('--gpu', default=0, type=int, help='id of gpu')
parser.add_argument('--num_epochs', default=2000, type=int, help='The number of iterations.')
parser.add_argument('--save_frequency', default=100, type=int, help='save frequency')
parser.add_argument('--continue_epoch', default='-1', type=str, help='continue training from a certain checkpoint')  # -1 or best

# Network options
parser.add_argument('--nc_initial', default=16, type=int, help='initial number of channels in the first layer of the network')
parser.add_argument('--ddf_levels', default=[0, 1, 2, 3, 4], nargs='+', type=int, help='ddf levels, numbers should be <= 4')
parser.add_argument('--inc', default=2, type=int, help='input channel number of the network')
parser.add_argument('--using_HPC', default=1, type=int, help='using UCL HPC')

# loss & weights
parser.add_argument('--w_ssd', default=0.00, type=float, help='the weight of the Root Mean Square Loss.')                # Root Mean Square Loss-0.60
parser.add_argument('--w_lcc', default=0.00, type=float, help='the weight of the Local Cross-Correlation Loss.')         # Local Cross-Correlation Loss-0.20
parser.add_argument('--w_ncc', default=0.00, type=float, help='the weight of the NCC Loss.')                             # -0.20
parser.add_argument('--w_dsc', default=0.00, type=float, help='the weight of the Dice Loss for labels.')                   # Dice Loss for labels-0.08
parser.add_argument('--w_gmi', default=0.00, type=float, help='the weight of the Global Mutual Information.')            # Global Mutual Information-0.15
parser.add_argument('--w_bde', default=0.00, type=float, help='the weight of the Maximum Mean Difference.')              # Maximum Mean Difference-
parser.add_argument('--w_tre', default=0.00, type=float, help='the weight of the distance from the center.')             # distance from the center-0.0022
parser.add_argument('--w_l2g', default=0.00, type=float, help='the weight of the L2 Gradient for the ddf.')              # L2 Gradient-1000
parser.add_argument('--w_bce', default=0.00, type=float, help='the weight of the Weighted Binary Cross-Entropy Loss.')   # Weighted Binary Cross-Entropy Loss (for imbalanced datasets)-
parser.add_argument('--w_neo', default=0.00, type=float, help='the weight of the neo_hookean_loss.')                     # neo_hookean_loss
parser.add_argument('--w_dsl', default=0.00, type=float, help='ddf similarity loss, only used when method is joint')     # ddf similarity loss (joint)-1.0
parser.add_argument('--w_hd', default=0.00, type=float, help='the weight of the Average Surface Maximum Distance.')      # Average Surface Maximum Distance-0.0018

# Alternative parameters
parser.add_argument('--para_1', default=None, type=float, help='alternative parameter 1')
parser.add_argument('--para_2', default=None, type=float, help='alternative parameter 2')
parser.add_argument('--para_3', default=None, type=float, help='alternative parameter 3')


config = SimpleNamespace(**configlib.parse())

assert config.exp_name is not None, "experiment name should be set"
assert config.data_path is not None, "data path is not provided"

print_config(config, parser)

# with open('./gen_config.json', 'w') as f:
#     ujson.dump(vars(config), f)