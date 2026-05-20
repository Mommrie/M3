# from src.model.networks.Segmet_cycle import SegmetModel_Cycle
from src.model.networks.Segmet import SegmetModel_Cycle
import time
from src.model.networks.local import LocalModel
from src.model import loss
from src.model.freeze_model import AutoEncoder, DataMerger
import src.model.functions as smfunctions
from src.model.archs.baseArch import BaseArch
from src.data import IXI_preprocess, dataload_new, dataload
import torch, os
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
from glob import glob
import csv
from src import wandb_log
import wandb
import matplotlib
matplotlib.use('Agg')

class mpmrireg(BaseArch):
    def __init__(self, config):
        super(mpmrireg, self).__init__(config)
        self.config = config
        self.check_methods()
        self.loss_weight_set()
        self.set_dataloader()
        self.set_networks_and_optim()
        self.best_metric = 0
        self.start_time = 0
        # torch.autograd.set_detect_anomaly(True)


    def check_methods(self):
        assert self.config.method in ['voxelmorph', 'localnet', 'segmet', 'transmorph', 'MIDIR', 'CoTr',
                                      'nnFormer', 'PVTVNet', 'ViTVNet', 'mamba', 'CorrMLP'], \
            f"method {self.config.method} can not be recongnised."

    def loss_weight_set(self):
        # Reset loss function weights
        if hasattr(self.config, 'loss_idea') and self.config.loss_idea:
            attributes = vars(self.config)
            for attr_name in attributes:
                if attr_name.startswith('w_'):  # Check if the attribute name starts with 'w_'
                    setattr(self.config, attr_name, 0)

            if self.config.loss_idea == 1:
                self.config.w_lcc = 0.2
            elif self.config.loss_idea == 2 or self.config.loss_idea == 4:
                self.config.w_dsc = 0.2
                self.config.w_tre = 0.02
            elif self.config.loss_idea == 3 or self.config.loss_idea == 5:
                self.config.w_lcc = 0.2
                self.config.w_dsc = 0.2
            self.config.w_l2g = 1000

    def set_networks_and_optim(self):
        if self.config.method == "segmet":
            self.net = SegmetModel_Cycle(self.config).cuda()
            if self.config.segmet_idea == 4:
                self.auto_encoder = AutoEncoder(self.config.input_shape)
                self.merger = DataMerger(self.auto_encoder.encoder, num_classes=128)
            if self.config.segmet_ifCycle <= 0:
                self.optimizer = optim.Adam(self.net.parameters(), lr=self.config.lr)
            else:
                self.optimizer_forward = optim.Adam(self.net.downsample_blocks.parameters(), lr=self.config.lr)
                self.optimizer_forward.add_param_group({'params': self.net.conv_block.parameters()})
                self.optimizer_forward.add_param_group({'params': self.net.upsample_blocks.parameters()})
                self.optimizer_forward.add_param_group({'params': self.net.ddf_fuse_layers.parameters()})

                self.optimizer_reverse = optim.Adam(self.net.downsample_blocks_rev.parameters(), lr=self.config.lr)
                self.optimizer_reverse.add_param_group({'params': self.net.conv_block_rev.parameters()})
                self.optimizer_reverse.add_param_group({'params': self.net.upsample_blocks_rev.parameters()})
                self.optimizer_reverse.add_param_group({'params': self.net.ddf_fuse_layers_rev.parameters()})
        elif self.config.method == "voxelmorph":
            from src.model.networks.voxelmorph import VxmDense_1, VxmDense_2, VxmDense_huge
            self.net = VxmDense_2(self.config.input_shape_after)
            self.net.cuda()
            self.optimizer = optim.Adam(self.net.parameters(), lr=self.config.lr, weight_decay=0, amsgrad=True)
        elif self.config.method == "transmorph":
            from src.model.networks.TransMorph import TransMorph
            from src.model.networks.TransMorph import CONFIGS as CONFIGS_TM
            tm_config = CONFIGS_TM['TransMorph']
            # Override for actual input shape
            tm_config.img_size = tuple(self.config.input_shape)
            # Window sizes must divide img_size/patch_size
            # For (128,128,128)/4=(32,32,32): use (4,4,4)
            # For (128,128,64)/4=(32,32,16): use (4,4,4) or (8,8,4)
            reduced = tuple(s // tm_config.patch_size for s in self.config.input_shape)
            ws = []
            for s in reduced:
                if s % 8 == 0:
                    ws.append(8)
                elif s % 4 == 0:
                    ws.append(4)
                else:
                    ws.append(2)
            tm_config.window_size = tuple(ws)
            self.net = TransMorph(tm_config)
            self.net.cuda()
            self.optimizer = optim.Adam(self.net.parameters(), lr=self.config.lr, weight_decay=0, amsgrad=True)
        elif self.config.method == "MIDIR":
            from src.model.networks.MIDIR import CubicBSplineNet
            self.net = CubicBSplineNet(ndim=3)
            self.net.cuda()
            self.optimizer = optim.Adam(self.net.parameters(), lr=self.config.lr, weight_decay=0, amsgrad=True)
        elif self.config.method == "localnet":
            self.net = LocalModel(self.config).cuda()
            self.optimizer = optim.Adam(self.net.parameters(), lr=self.config.lr)
        elif self.config.method == "CoTr":
            from src.model.networks.Baseline_Transformers.models.CoTr.network_architecture.ResTranUnet import ResTranUnet as CoTr
            self.net = CoTr().cuda()
            self.optimizer = optim.Adam(self.net.parameters(), lr=self.config.lr, weight_decay=0, amsgrad=True)
        elif self.config.method == "nnFormer":
            from src.model.networks.Baseline_Transformers.models.nnFormer.Swin_Unet_l_gelunorm import swintransformer as nnFormer
            self.net = nnFormer().cuda()
            self.optimizer = optim.Adam(self.net.parameters(), lr=self.config.lr, weight_decay=0, amsgrad=True)
        elif self.config.method == "PVTVNet":
            from src.model.networks.Baseline_Transformers.models.PVT import PVTVNetSkip
            from src.model.networks.Baseline_Transformers.models.PVT import CONFIGS as CONFIGS_pvt
            config_pvt = CONFIGS_pvt['PVT-Net']
            self.net = PVTVNetSkip(config_pvt).cuda()
            self.optimizer = optim.Adam(self.net.parameters(), lr=self.config.lr, weight_decay=0, amsgrad=True)
        elif self.config.method == "ViTVNet":
            from src.model.networks.Baseline_Transformers.models.ViTVNet import ViTVNet
            from src.model.networks.Baseline_Transformers.models.ViTVNet import CONFIGS as CONFIGS_ViT
            config_vit = CONFIGS_ViT['ViT-V-Net']
            self.net = ViTVNet(config_vit, img_size=self.config.input_shape).cuda()
            self.optimizer = optim.Adam(self.net.parameters(), lr=self.config.lr, weight_decay=0, amsgrad=True)
        elif self.config.method == "mamba":
            # from src.model.networks.Mamba_model.MambaFFUNet import MambaFFUNet
            # from src.model.networks.Mamba_model.config import args
            # prior = torch.tensor([1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]).cuda()
            # self.net = MambaFFUNet(args, prior).cuda()

            from src.model.networks.Mambamorph.TransMorph import CONFIGS as CONFIGS_TM
            from src.model.networks.Mambamorph import TransMorph
            config = CONFIGS_TM['MambaMorph']
            self.net = TransMorph.MambaMorph(config)
        elif self.config.method == "CorrMLP":
            from src.model.networks.CorrMLP.networks import CorrMLP
            model = CorrMLP()
            self.net = model.to('cuda')
            self.optimizer = torch.optim.Adam(self.net.parameters(), lr=1e-4)
        elif self.config.method == "DiffuseReg":
            from src.model.networks.DiffuseReg.model.diffusion_3D.CFG_diffusion import GaussianDiffusion
            model = GaussianDiffusion()
        else:
            print('No true net!')

    def set_dataloader(self):
        try:
            self.train_set = dataload.Data_load(config=self.config, phase='train')
            self.train_loader = DataLoader(self.train_set, batch_size=self.config.batch_size,
                                           shuffle=True, num_workers=4)
            print('>>> Train set ready.\n')
        except Exception as e:
            print(f"train set not successfully created: {e}")

        try:
            self.val_set = dataload.Data_load(config=self.config, phase='val')
            self.val_loader = DataLoader(self.val_set, batch_size=1, shuffle=False, num_workers=2, drop_last=False)
            print('>>> Validation set ready.\n')
        except Exception as e:
            print(f"validation set not successfully created: {e}")

        try:
            self.test_set = dataload.Data_load(config=self.config, phase='test')
            self.test_loader = DataLoader(self.test_set, batch_size=1, shuffle=False, num_workers=2, drop_last=False)
            print('>>> Holdout set ready.\n')
        except Exception as e:
            print(f"holdout set not successfully created: {e}")


    def get_input(self, input_dict, phase='train'):
        assert phase in ['train', 'val', 'test'], f"phase {phase} not correct for getting data"
        if self.config.method in ['localnet', 'voxelmorph', 'transmorph', 'MIDIR', 'CoTr',
                                    'nnFormer', 'PVTVNet', 'ViTVNet', 'CorrMLP']:
            data = self.get_input_localnet(input_dict, phase)
        elif self.config.method == 'segmet':
            data = self.get_input_segmet(input_dict, phase)
        return data


    def get_input_localnet(self, input_dict, phase):
        if self.config.reg_direction == 1:
            fx_img, mv_img, fx_ldmks, mv_ldmks = (input_dict['mr'].cuda(), input_dict['us'].cuda(),
                                                  input_dict['mr_ldmks'].cuda(), input_dict['us_ldmks'].cuda())
        elif self.config.reg_direction == 2:
            fx_img, mv_img, fx_ldmks, mv_ldmks = (input_dict['us'].cuda(), input_dict['mr'].cuda(),
                                                  input_dict['us_ldmks'].cuda(), input_dict['mr_ldmks'].cuda())

        if phase == 'train':
            affine_grid_fx = smfunctions.rand_affine_grid(fx_img, scale=self.config.affine_scale)
            affine_grid_mv = smfunctions.rand_affine_grid(mv_img, scale=self.config.affine_scale)
            mv_img = torch.nn.functional.grid_sample(mv_img, affine_grid_mv, mode='bilinear', align_corners=True)
            fx_img = torch.nn.functional.grid_sample(fx_img, affine_grid_fx, mode='bilinear', align_corners=True)

        return fx_img, mv_img, fx_ldmks, mv_ldmks

    def get_input_segmet(self, input_dict, phase):
        if self.config.reg_direction == 1:
            fx_img, mv_img, fx_ldmks, mv_ldmks = (input_dict['mr'].cuda(), input_dict['us'].cuda(),
                                                  input_dict['mr_ldmks'].cuda(), input_dict['us_ldmks'].cuda())
            fx_preSeg, mv_preSeg = input_dict['mr_preSeg'].cuda(), input_dict['us_preSeg'].cuda()
        elif self.config.reg_direction == 2:
            fx_img, mv_img, fx_ldmks, mv_ldmks = (input_dict['us'].cuda(), input_dict['mr'].cuda(),
                                                  input_dict['us_ldmks'].cuda(), input_dict['mr_ldmks'].cuda())
            fx_preSeg, mv_preSeg = input_dict['us_preSeg'].cuda(), input_dict['mr_preSeg'].cuda()
        if phase == 'train':
            affine_grid_fx = smfunctions.rand_affine_grid(fx_img, scale=self.config.affine_scale)
            affine_grid_mv = smfunctions.rand_affine_grid(mv_img, scale=self.config.affine_scale)
            mv_img = torch.nn.functional.grid_sample(mv_img, affine_grid_mv, mode='bilinear', align_corners=True)
            fx_img = torch.nn.functional.grid_sample(fx_img, affine_grid_fx, mode='bilinear', align_corners=True)

        return fx_img, mv_img, fx_ldmks, mv_ldmks, fx_preSeg, mv_preSeg


    def forward(self, input_data, input_seg = None):
        if self.config.method == "segmet":
            input_tensors = None
            if self.config.segmet_idea == 1:
                input_tensors = [input_data[0], input_data[1]]
            elif self.config.segmet_idea == 2:
                input_tensors = [input_data[2], input_data[3]]
            elif self.config.segmet_idea == 3:
                input_tensors = [input_data[0], input_data[1], input_data[2], input_data[3]]
            elif self.config.segmet_idea == 4:
                # only for test
                # p_k = 10.0
                # in_1 = input_data[0] + p_k * input_data[2]
                # in_2 = input_data[1] + p_k * input_data[3]

                # Free
                in_1 = self.merger(input_data[0], input_data[2])
                in_2 = self.merger(input_data[1], input_data[3])

                input_tensors = [in_1, in_2]
            ddf, ddf_rev = self.net(torch.cat(input_tensors, dim=1), input_seg)
            return ddf, ddf_rev
        elif self.config.method == "CorrMLP":
            _, ddf = self.net(input_data[0], input_data[1])
            return ddf
        else:
            _, ddf = self.net(torch.cat(input_data, dim=1))
            return ddf

    def get_warpped_images(self, input_data, ddfs):
        _, mv_img = input_data  # t2, dwi
        warpped_imgs = smfunctions.warp3d(mv_img, ddfs)
        return warpped_imgs

    def train(self):
        self.save_configure()
        if self.config.wandb_log:
            if self.config.continue_epoch != '-1' and self.config.continue_epoch != 'best':
                wandb_log.wandb_init(self.config, self.log_dir, resume=True)
            else:
                wandb_log.wandb_init(self.config, self.log_dir)
        loss_arr = []
        val_arr = []
        log_cache = []  # 缓存日志
        if self.config.continue_epoch != '-1' and self.config.continue_epoch != 'best':
            start_epoch = int(self.config.continue_epoch)
        else:
            start_epoch = 1

        for self.epoch in range(start_epoch, self.config.num_epochs + 1):
            self.net.train()
            print('-' * 10, 'training', '-' * 10)
            loss_now = []
            loss_muti_now = []

            '''
            Train
            '''
            for self.step, input_dict in enumerate(self.train_loader):

                input_data = self.get_input(input_dict)
                if self.config.method in ['localnet', 'voxelmorph', 'transmorph', 'MIDIR', 'CoTr',
                                          'nnFormer', 'PVTVNet', 'ViTVNet', 'CorrMLP', 'DiffuseReg']:
                    ddfs = self.forward([input_data[0], input_data[1]])
                    warpped_imgs = self.get_warpped_images([input_data[0], input_data[1]], ddfs)
                elif self.config.method == 'segmet':
                    input = [input_data[0], input_data[1], input_data[4], input_data[5]]  # image and preSeg
                    ddfs, ddfs_rev = self.forward(input, [input_data[4], input_data[5]])
                    warpped_imgs = self.get_warpped_images([input_data[0], input_data[1]], ddfs)
                    if self.config.segmet_ifCycle != 0:
                        warpped_imgs_rev = self.get_warpped_images([input_data[1], input_data[0]], ddfs_rev)
                else:
                    ddfs = self.forward(input_data)
                    warpped_imgs = self.get_warpped_images(input_data, ddfs)

                global_loss, L_all_name, L_all_num = self.loss_normal(input_data, ddfs, warpped_imgs)
                loss_cycle, global_loss_rev = 0, 0

                if self.config.method == 'segmet' and self.config.segmet_ifCycle < 0:
                    # Reverse registration loss
                    input_data_rev = [input_data[1], input_data[0], input_data[3], input_data[2]]
                    global_loss_rev, _, L_all_num_rev = self.loss_normal(input_data_rev, ddfs_rev, warpped_imgs_rev)
                    L_all_name.extend([name + "_rev" for name in L_all_name])
                    L_all_num.extend(L_all_num_rev)
                    # Cycle consistency loss
                    loss_cycle_1 = loss.ssd(input_data[1], smfunctions.warp3d(warpped_imgs, ddfs_rev))
                    loss_cycle_2 = loss.ssd(input_data[0], smfunctions.warp3d(warpped_imgs_rev, ddfs))
                    loss_cycle = (loss_cycle_1 + loss_cycle_2) / 20
                    L_all_name.append('cycle')
                    L_all_num.append(loss_cycle)
                    # Sum all losses
                    global_loss_all = global_loss + global_loss_rev - loss_cycle * self.config.segmet_ifCycle
                    self.optimizer.zero_grad()
                    global_loss_all.backward()
                    self.optimizer.step()

                elif self.config.method == 'segmet' and self.config.segmet_ifCycle > 0:
                    if self.step % 2 != 0:
                        # Optimize forward registration network
                        self.optimizer_forward.zero_grad()
                        global_loss.backward()
                        self.optimizer_forward.step()

                        # Reverse registration loss
                        input_data_rev = [input_data[1], input_data[0], input_data[3], input_data[2]]
                        global_loss_rev, _, L_all_num_rev = self.loss_normal(input_data_rev, ddfs_rev, warpped_imgs_rev)
                        L_all_name.extend([name + "_rev" for name in L_all_name])
                        L_all_num.extend(L_all_num_rev)

                        # Optimize reverse registration network
                        self.optimizer_reverse.zero_grad()
                        global_loss_rev.backward()
                        self.optimizer_reverse.step()
                    else:
                        # Cycle consistency loss
                        loss_cycle_1 = loss.ssd(input_data[1], smfunctions.warp3d(warpped_imgs, ddfs_rev))
                        loss_cycle_2 = loss.ssd(input_data[0], smfunctions.warp3d(warpped_imgs_rev, ddfs))
                        loss_cycle = (loss_cycle_1 + loss_cycle_2) / 20 * self.config.segmet_ifCycle
                        L_all_name.append('cycle')
                        L_all_num.append(loss_cycle)

                        # Optimize bidirectional registration network (consistency)
                        self.optimizer_forward.zero_grad()
                        self.optimizer_reverse.zero_grad()
                        loss_cycle.backward()
                        self.optimizer_forward.step()
                        self.optimizer_reverse.step()

                    global_loss_all = global_loss + global_loss_rev


                else:
                    global_loss_all = global_loss
                    self.optimizer.zero_grad()
                    global_loss.backward()
                    self.optimizer.step()

                loss_now.append(global_loss_all.item())
                loss_muti_now.append(L_all_num)


            '''
            Validation
            '''
            print('-'*10, 'validation', '-'*10)
            val_now = self.validation(dataloader=self.val_loader, epoch=self.epoch)

            '''
            Cal and save
            '''
            # Cal loss all
            loss_ = np.mean(loss_now)
            loss_arr.append(loss_)
            val_arr.append(val_now)
            indices = range(len(loss_arr))

            # Multi error classification
            if self.config.wandb_log == 1:
                # Data recording and caching
                loss_muti_now_np = [[t.detach().cpu().numpy() for t in sublist] for sublist in loss_muti_now]
                muti_loss_dict = {key: value for key, value in zip(L_all_name, np.mean(loss_muti_now_np, axis=0))}
                muti_loss_dict['all'] = loss_
                log_cache.append({
                    'epoch': self.epoch,
                    'loss': muti_loss_dict,
                    'val': {'Dice': val_now}
                })

                # Batch transfer to online websites
                if self.epoch % 10 == 0:
                    for log_data in log_cache:
                        if self.config.wandb_log == 1:
                            wandb.log({'loss': log_data['loss'], 'val': log_data['val']})
                    log_cache.clear()

            # Save model and line-chart
            if self.epoch % self.config.save_frequency == 0 and self.epoch > start_epoch:
                self.save()
                wandb_log.draw_picture(indices, loss_arr, val_arr, self.log_dir)
        if self.config.wandb_log:
            wandb.finish()

    def load_epoch_origin(self, num_epoch, method_path):
        if num_epoch != 'best':
            self.epoch = int(num_epoch)
            self.net = torch.load(os.path.join(method_path, 'checkpoints', f'epoch-{num_epoch}.pt'), weights_only=False)
            print(f'load from epoch {self.epoch}')
        else:
            best_ckpt = glob(os.path.join(method_path, 'checkpoints', 'best*'))
            assert(len(best_ckpt)) != 0, "no best ckpt found in this exp..."

            self.net = torch.load(best_ckpt[0], weights_only=False)

            self.epoch = int(best_ckpt[0].replace('.pt', '').split('-')[-1])
            print(f'load from best epoch {best_ckpt[0]}')

    def Loss_function(self, num_, fx_img, wp_mv_img, fx_ldmks, mv_ldmks, ddfs):
        loss_functions = {
            0: lambda: loss.ssd(fx_img, wp_mv_img),
            1: lambda: loss.LocalNormalizedCrossCorrelationLoss().forward(fx_img, wp_mv_img),
            2: lambda: loss.NCC(win=9).loss(fx_img, wp_mv_img),
            3: lambda: loss.calc_Dice_loss_multi(fx_ldmks, mv_ldmks, ddfs),
            4: lambda: loss.loss_mi(fx_img, wp_mv_img),
            5: lambda: loss.l2_gradient(ddfs),
            6: lambda: loss.bending_energy(ddfs),
            7: lambda: loss.compute_neo_hookean_loss(ddfs),
            8: lambda: loss.TRE_loss(fx_ldmks, mv_ldmks, ddfs)
        }
        return loss_functions.get(num_, lambda: 0)()

    def loss_normal(self, input_data, ddfs, warpped_imgs, prefix=''):
        # Image transformation
        if self.config.method == 'segmet' and self.config.loss_idea == 2 or self.config.loss_idea == 3:
            fx_img, mv_img, fx_ldmks, mv_ldmks = input_data[0], input_data[1], input_data[4], input_data[5]
        else:
            fx_img, mv_img, fx_ldmks, mv_ldmks = input_data[0], input_data[1], input_data[2], input_data[3]
        wp_mv_img = smfunctions.warp3d(mv_img, ddfs)

        # Calculate losses
        w_all_name = [
            'ssd',  # Sum of Squared Differences loss
            'lcc',  # Local Cross-Correlation loss
            'ncc',  # Normalized Cross-Correlation loss
            'dsc',  # Dice Similarity Coefficient loss
            'gmi',  # Global Mutual Information loss
            'l2g',  # L2 Gradient loss
            'bde',  # Bending Energy loss
            'neo',  # neo_hookean_loss
            'tre',  # Target Registration Error loss
            'bce',  # Weighted Binary Cross-Entropy loss
            'dsl',  # Deformation Similarity loss
            'hd',  # Hausdorff Distance loss
        ]

        w_all_num = [getattr(self.config, 'w_' + weight_name) for weight_name in w_all_name]
        L_all_name = [] # Loss name
        L_all_num = []  # Loss value
        L_sum = 0       # Loss value of all

        for k_num, w_now in enumerate(w_all_num):
            if w_now > 1e-5:
                L_all_name.append(w_all_name[k_num])
                L_now_num = w_all_num[k_num] * self.Loss_function(k_num, fx_img, wp_mv_img, fx_ldmks, mv_ldmks, ddfs)
                L_all_num.append(L_now_num)
                L_sum += L_now_num

        # Build a string containing all loss names and values
        loss_info = ', '.join([f'{loss_name}: {loss_val:.6f}' for loss_name, loss_val in zip(L_all_name, L_all_num)])
        end_time = time.time()
        elapsed_time = end_time - self.start_time
        self.start_time = time.time()

        Info = f'epoch {self.epoch}, step {self.step + 1:3d} L_All: {L_sum:.3f}, {loss_info}, time {elapsed_time:.3f}s'

        print(prefix, Info)
        return L_sum, L_all_name, L_all_num


    @torch.no_grad()
    def validation(self, dataloader, epoch=None):
        self.net.eval()
        res = []
        for idx, input_dict in enumerate(dataloader):
            input_data = self.get_input(input_dict, phase='val')
            if self.config.method in ['localnet', 'voxelmorph', 'transmorph', 'MIDIR', 'CoTr',
                                      'nnFormer', 'PVTVNet', 'ViTVNet', 'CorrMLP']:
                ddfs = self.forward([input_data[0], input_data[1]])
            elif self.config.method == 'segmet':
                input = [input_data[0], input_data[1], input_data[4], input_data[5]]  # image and preSeg
                ddfs, ddfs_rev = self.forward(input, [input_data[4], input_data[5]])
                if self.config.segmet_ifCycle:
                    ddfs = (ddfs - ddfs_rev) / 2.0

            else:
                ddfs = self.forward(input_data)


            fx_img, mv_img, fx_ldmks, mv_ldmks = input_data[0], input_data[1], input_data[2], input_data[3]
            # print(f'Get val ddfs!!')
            # Cal val
            if self.config.method == 'Mureg':
                res.append(-loss.calc_Dice_loss(fx_ldmks, mv_ldmks, ddfs))
            else:
                res.append(-loss.calc_Dice_loss_multi(fx_ldmks, mv_ldmks, ddfs))
        
        res = torch.tensor(res)
        mean, std = torch.mean(res), torch.std(res)
        if mean > self.best_metric:
            self.best_metric = mean
            self.save(type='best')
        print('Result:', mean, std)
        return mean

    def transform_array(arr):
        shape = np.shape(arr)
        brr = np.zeros(shape[1:], dtype=int)
        for i, subarr in enumerate(arr):
            indices = np.nonzero(subarr)
            brr[indices] = i + 1
        return brr

    def visualization(
        self, idx, 
        fx_img, mv_img, wp_mv_img, ddf,
        mr_ldmks, us_ldmks, warped_ldmks, save_suffix=''):
        # save images: t2, dwi, b0, wp_dwi, wp_b0 and ddfs 

        visualization_path = os.path.join(self.log_dir, f'vis-{self.epoch}{save_suffix}', idx)
        os.makedirs(visualization_path, exist_ok=True)

        print('-' * 20)
        self.save_img(fx_img, os.path.join(visualization_path, f'fx_img.nii'))  # t2
        self.save_img(mv_img, os.path.join(visualization_path, f'mv_img.nii'))  # dwi 
        self.save_img(wp_mv_img, os.path.join(visualization_path, f'wp_mv_img.nii'))  # wp_dwi

        self.save_img(ddf[0, 0, :, :, :], os.path.join(visualization_path, f'ddf-x.nii'))
        self.save_img(ddf[0, 1, :, :, :], os.path.join(visualization_path, f'ddf-y.nii'))
        self.save_img(ddf[0, 2, :, :, :], os.path.join(visualization_path, f'ddf-z.nii'))

        # self.save_img(self.transform_array(mr_ldmks), os.path.join(visualization_path, f'fx_label.nii'))
        # self.save_img(self.transform_array(us_ldmks), os.path.join(visualization_path, f'mv_label.nii'))
        # self.save_img(self.transform_array(warped_ldmks), os.path.join(visualization_path, f'wp_mv_label.nii'))
        for i in range(len(mr_ldmks)):
            self.save_img(mr_ldmks[i], os.path.join(visualization_path, f'fx_label_{i}.nii'))
            self.save_img(us_ldmks[i], os.path.join(visualization_path, f'mv_label_{i}.nii'))
            self.save_img(warped_ldmks[i], os.path.join(visualization_path, f'wp_label_{i}.nii'))



    # @torch.no_grad()
    def evaluation(self, input_data):
        ddfs = self.forward([input_data[0], input_data[1]])
        wp_mv_img = smfunctions.warp3d(input_data[1], ddfs)
        return wp_mv_img, ddfs

    # @torch.no_grad()
    def evaluation_segmet(self, input_data):
        input = [input_data[0], input_data[1], input_data[4], input_data[5]]  # image and preSeg
        if hasattr(self.config, 'segmet_ifCycle') and self.config.segmet_ifCycle:
                ddfs, ddfs_rev = self.forward(input, [input_data[4], input_data[5]])
                ddf_all = (ddfs - ddfs_rev) / 2.0
        else:
            ddf_all, _ = self.forward(input, [input_data[4], input_data[5]])

        wp_mv_img = smfunctions.warp3d(input_data[1], ddf_all)
        return wp_mv_img, ddf_all

    def inference(self):
        print('-------CIA results-------')
        self.sub_inference(dataloader=self.test_loader, save_suffix='_cia')
        
    # @torch.no_grad()
    def sub_inference(self, dataloader, save_suffix=''):

        self.net.eval()

        results = {
            'ssd': [], 'ssd-wo-reg': [],
            'dsc': [], 'dsc-wo-reg': [],
            'rdsc': [], 'rdsc-wo-reg': [],
            'mi': [], 'mi-wo-reg': [],
            'tre': [], 'tre-wo-reg': [],
            'rtre': [], 'rtre-wo-reg': [],
            'rts': [], 'rts-wo-reg': [],
            'hd95': [], 'hd95-wo-reg': [],
            'asd': [], 'asd-wo-reg': []
        }
        maes_arr = []
        maes_wo_reg_arr = []

        for idx, input_dict in enumerate(dataloader):
            # self.optimizer.zero_grad()
            print(f'--------self.config.reg_direction: {self.config.reg_direction}-------------')
            fx_img, mv_img = input_dict['mr'].cuda(), input_dict['us'].cuda()
            mr_ldmks, us_ldmks = input_dict['mr_ldmks'].cuda(), input_dict['us_ldmks'].cuda()
            mr_ldmk_path, us_ldmk_path = input_dict['mr_label_path'], input_dict['us_label_path']
            if self.config.reg_direction == 2:
                fx_img, mv_img = input_dict['us'].cuda(), input_dict['mr'].cuda()
                mr_ldmks, us_ldmks = input_dict['us_ldmks'].cuda(), input_dict['mr_ldmks'].cuda()
                mr_ldmk_path, us_ldmk_path = input_dict['us_label_path'], input_dict['mr_label_path']

            # get ddfs, get warpped images 
            if self.config.method in ['voxelmorph', 'localnet', 'transmorph', 'MIDIR', 'CoTr',
                                      'nnFormer', 'PVTVNet', 'ViTVNet', 'CorrMLP']:
                input_data = self.get_input(input_dict = input_dict, phase='test')
                wp_mv_img, ddf = self.evaluation(input_data)
            elif self.config.method == 'segmet':
                input_data = self.get_input(input_dict = input_dict, phase='test')
                wp_mv_img, ddf = self.evaluation_segmet(input_data)
            else:
                print("can not recognise method")
                raise NotImplementedError

            # calculate TREs and MIs
            tmp_data, fx_ldmks, mv_ldmks, warped_ldmks, mae_arr, mae_wo_reg_arr = (
                loss.calc_labels_mureg(self.config.data_name, mr_ldmks, mr_ldmk_path, us_ldmks, us_ldmk_path, ddf))
            for key, value in tmp_data.items():
                results[key].extend(value)


            # Calculate centroid distance array：2 dimension（35 cases + 6 labels）
            maes_arr.append(mae_arr)
            maes_wo_reg_arr.append(mae_wo_reg_arr)

            results['ssd'].append(loss.ssd(fx_img, wp_mv_img).detach().cpu().numpy())
            results['ssd-wo-reg'].append(loss.ssd(fx_img, mv_img).detach().cpu().numpy())
            results['mi'].append(loss.global_mutual_information(fx_img, wp_mv_img).detach().cpu().numpy())
            results['mi-wo-reg'].append(loss.global_mutual_information(fx_img, mv_img).detach().cpu().numpy())

            jc = loss.jacobian_determinant(ddf.detach())  # Use detach to reduce memory usage
            if (jc > 0).all():
                print('jaccobian all > 0')
            else:
                print('jaccobian <=0 exist.')

            # save images
            self.visualization(mr_ldmk_path[0].split('/')[-1], fx_img, mv_img, wp_mv_img, ddf,
                fx_ldmks, mv_ldmks, warped_ldmks, save_suffix)

            # Release memory
            del fx_img, mv_img, mr_ldmks, us_ldmks, wp_mv_img, ddf, tmp_data, fx_ldmks, mv_ldmks, warped_ldmks
            torch.cuda.empty_cache()


        results['rdsc'] = loss.RDSC(results['dsc'])
        results['rdsc-wo-reg'] = loss.RDSC(results['dsc-wo-reg'])

        results['tre'] = loss.TRE(maes_arr)
        results['tre-wo-reg'] = loss.TRE(maes_wo_reg_arr)
        results['rtre'] = loss.RTRE(maes_arr)
        results['rtre-wo-reg'] = loss.RTRE(maes_wo_reg_arr)
        results['rts'] = loss.RTs(maes_arr)
        results['rts-wo-reg'] = loss.RTs(maes_wo_reg_arr)

        print('\n----------------------------OUTPUT----------------------------\n')
        stats_list = []

        for k, v in results.items():
            mean_value = np.mean(v)
            std_value = np.std(v)
            median_value = np.median(v)
            max_value = np.max(v)
            min_value = np.min(v)
            stats_list.append([k, mean_value, std_value, median_value, max_value, min_value])

            print(
                "{:<15} Mean = {:>7.3f}, Std = {:>7.3f}, Median = {:>7.3f}, Max = {:>7.3f}, Min = {:>7.3f}".format(
                    k, mean_value, std_value, median_value, max_value, min_value))

        '''
        Data save
        '''
        mode_write = 2
        if mode_write == 1:
            headers = ["Metric", "Mean", "Std", "Median", "Max", "Min"]
            with open('stats.csv', mode='w', newline='') as file:
                writer = csv.writer(file)
                writer.writerow(headers)
                writer.writerows(stats_list)
        elif mode_write == 2:
            save_path_test = os.path.join(self.log_dir, 'results.csv')
            with open(save_path_test, mode='w', newline='') as file:
                writer = csv.writer(file)

                # Write the raw data into the results
                for k, v in results.items():
                    if isinstance(v, (list, tuple, np.ndarray)):
                        row = [k] + list(v)
                        writer.writerow(row)
                    else:
                        writer.writerow([k, v])

        print(f"\nData has been written to {self.log_dir}/results.csv")
