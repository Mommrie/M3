import torch.utils.data as data
import os
import torch
import random
import numpy as np
from glob import glob
import nibabel as nib
from skimage.transform import resize

torch.set_default_tensor_type('torch.FloatTensor')


class Data_load(data.Dataset):
    def __init__(self, config, phase, external=None):
        assert phase in ['train', 'val', 'test'], "phase incorrect..."
        # assert config.method in ['segmet'], "phase incorrect..."
        self.phase = phase
        self.config = config

        if hasattr(self.config, 'data_name'):
            if config.data_name == 'Mureg':
                self.data_path = '/home/adminer/qilin/data/mureg_data'
                self.config.input_shape = (120, 128, 128)
                self.config.input_shape_2 = (81, 118, 88)
                self.config.input_shape_after = (128, 128, 128)
                self.Mureg_init()
            elif config.data_name == 'Abdomen':
                self.config.input_shape = (192, 160, 192)
                self.config.input_shape_2 = (192, 160, 192)
                self.data_path = '/home/adminer/qilin/data/AbdomenMRCT'
                self.Abdomen_init()
            elif config.data_name == 'CuRIOUS':
                self.data_path = '/home/adminer/qilin/data/CuRIOUS'
                self.CuRIOUS_init()
            elif config.data_name == 'IXI':
                self.config.input_shape = (160, 192, 224)
                self.config.input_shape_2 = (160, 192, 224)
                self.config.input_shape_after = (160, 192, 224)
                self.data_path = '/home/adminer/qilin/data/IXI_data'
                self.IXI_init()
        else:
            self.data_path = '/home/adminer/qilin/data/mureg_data'
            self.config.input_shape = (120, 128, 128)
            self.config.input_shape_2 = (81, 118, 88)
            self.Mureg_init()

    def Mureg_init(self):
        self.us_images_path = glob(os.path.join(self.data_path, self.phase, 'us_images', '*'))
        self.mr_images_path = glob(os.path.join(self.data_path, self.phase, 'mr_images', '*'))
        self.us_labels_path = glob(os.path.join(self.data_path, self.phase, 'us_labels', '*'))
        self.mr_labels_path = glob(os.path.join(self.data_path, self.phase, 'mr_labels', '*'))
        self.us_images_path.sort()
        self.mr_images_path.sort()
        self.us_labels_path.sort()
        self.mr_labels_path.sort()
        if self.config.method == 'segmet':
            self.us_preSeg_paths = glob(os.path.join(self.data_path, 'SegData', 'us_labels', '*'))
            self.mr_preSeg_paths = glob(os.path.join(self.data_path, 'SegData', 'mr_labels', '*'))
            self.us_preSeg_paths.sort()
            self.mr_preSeg_paths.sort()

            if self.phase == 'train':
                self.us_images_path = self.us_images_path[7:]  # (the first 7 are used for segmentation model training)
                self.mr_images_path = self.mr_images_path[7:]
                self.us_labels_path = self.us_labels_path[7:]
                self.mr_labels_path = self.mr_labels_path[7:]
                self.us_preSeg_paths = self.us_preSeg_paths[:-24]
                self.mr_preSeg_paths = self.mr_preSeg_paths[:-24]
            elif self.phase == 'val':
                self.us_preSeg_paths = self.us_preSeg_paths[-24:-16]  # val（8）
                self.mr_preSeg_paths = self.mr_preSeg_paths[-24:-16]
            elif self.phase == 'test':
                self.us_preSeg_paths = self.us_preSeg_paths[-16:]  # last 16 for test
                self.mr_preSeg_paths = self.mr_preSeg_paths[-16:]
    def Abdomen_init(self):

            self.us_images_path = glob(os.path.join(self.data_path, 'imagesTr', 'AbdomenMRCT_*_0000*'))
            self.mr_images_path = glob(os.path.join(self.data_path, 'imagesTr', 'AbdomenMRCT_*_0001*'))
            self.us_labels_path = glob(os.path.join(self.data_path, 'labelsTr', 'AbdomenMRCT_*_0000*'))
            self.mr_labels_path = glob(os.path.join(self.data_path, 'labelsTr', 'AbdomenMRCT_*_0001*'))
            self.us_images_path.sort()
            self.mr_images_path.sort()
            self.us_labels_path.sort()
            self.mr_labels_path.sort()

            if self.phase == 'train':
                self.us_images_path = self.us_images_path[:6]
                self.mr_images_path = self.mr_images_path[:6]
                self.us_labels_path = self.us_labels_path[:6]
                self.mr_labels_path = self.mr_labels_path[:6]
            elif self.phase == 'val' or self.phase == 'test':
                self.us_images_path = self.us_images_path[6:8]
                self.mr_images_path = self.mr_images_path[6:8]
                self.us_labels_path = self.us_labels_path[6:8]
                self.mr_labels_path = self.mr_labels_path[6:8]


    def CuRIOUS_init(self):
        self.us_images_path = glob(os.path.join(self.data_path, self.phase, 'us_images', '*'))
        self.mr_images_path = glob(os.path.join(self.data_path, self.phase, 'mr_images', '*'))
        self.us_labels_path = glob(os.path.join(self.data_path, self.phase, 'us_labels', '*'))
        self.mr_labels_path = glob(os.path.join(self.data_path, self.phase, 'mr_labels', '*'))
        self.us_images_path.sort()
        self.mr_images_path.sort()
        self.us_labels_path.sort()
        self.mr_labels_path.sort()

    def IXI_init(self):
        # 403-58-115
        self.mr_images_path = glob(os.path.join(self.data_path, self.phase, 'mr_images', '*'))
        self.mr_labels_path = glob(os.path.join(self.data_path, self.phase, 'mr_labels', '*'))
        self.mr_images_path.sort()
        self.mr_labels_path.sort()
        if self.config.method == 'segmet':
            self.mr_preSeg_paths = glob(os.path.join(self.data_path, 'SegData', 'mr_labels', '*'))
            self.mr_preSeg_paths.sort()
            if self.phase == 'train':
                self.mr_images_path = self.mr_images_path[43:]
                self.mr_labels_path = self.mr_labels_path[43:]
                self.mr_preSeg_paths = self.mr_preSeg_paths[:-173]
            elif self.phase == 'val':
                self.mr_preSeg_paths = self.mr_preSeg_paths[-173:-115]
            elif self.phase == 'test':
                self.mr_preSeg_paths = self.mr_preSeg_paths[-115:]

    def __getitem__(self, index):
        data = {}

        self.mr_image_path = self.mr_images_path[index]
        self.mr_label_path = self.mr_labels_path[index]
        if self.config.data_name == 'IXI':
            self.us_image_path = os.path.join(self.data_path, 'atlas_img.nii.gz')
            self.us_label_path = os.path.join(self.data_path, 'atlas_seg.nii.gz')
        else:
            self.us_image_path = self.us_images_path[index]
            self.us_label_path = self.us_labels_path[index]

        if self.config.method == 'segmet':
            mr_preSeg_path = self.mr_preSeg_paths[index]
            if self.config.data_name == 'IXI':
                us_preSeg_path = os.path.join(self.data_path, 'atlas_pre.nii.gz')
            else:
                us_preSeg_path = self.us_preSeg_paths[index]

        # print(f'us_image_path, mr_image_path: {self.us_image_path}, {self.mr_image_path}')
        us_image = nib.load(self.us_image_path).get_fdata()
        mr_image = nib.load(self.mr_image_path).get_fdata()

        # print(f'us_image_last shape before resizing: {us_image_last.shape}')
        # print(f'mr_image_last shape before resizing: {mr_image_last.shape}')

        data['us'] = us_image[None, ...]
        data['mr'] = mr_image[None, ...]

        data.update(self.__get_landmarks__())
        if self.config.method == 'segmet':
            data.update(self.__get_preSeg__(us_preSeg_path, mr_preSeg_path))
        if hasattr(self.config, 'data_name'):
            if self.config.data_name == 'Mureg' and self.config.input_shape_2 == (81, 118, 88):
                data = self.__expansion__(data)  # pad of only us to (120, 128, 128)
                # data = self.__expansion_v2__(data)  # pad of mr,us to (128, 128, 128)
        else:
            data = self.__expansion__(data)
            # data = self.__expansion_v2__(data)

        data = self.__tensor_change__(data)

        data[f'us_path'], data[f'mr_path'] = self.us_image_path, self.mr_image_path
        data[f'us_label_path'], data[f'mr_label_path'] = self.us_label_path, self.mr_label_path
        return data

    def __get_landmarks__(self):

        us_ldmks_last = nib.load(self.us_label_path).get_fdata()
        mr_ldmks_last = nib.load(self.mr_label_path).get_fdata()
        seg_num = us_ldmks_last.shape[-1]
        # print(f'us_ldmks_last shape before resizing: {us_ldmks_last.shape}')
        # print(f'mr_ldmks_last shape before resizing: {mr_ldmks_last.shape}')

        if hasattr(self.config, 'data_name'):
            if self.config.data_name == 'Abdomen':
                us_ldmks_last = self.exchange_image(us_ldmks_last)
                mr_ldmks_last = self.exchange_image(mr_ldmks_last)

        mr_ldmks = np.stack(np.transpose(mr_ldmks_last, (3, 0, 1, 2)))  # mr_ldmks: (6, 81, 118, 88)
        us_ldmks = np.stack(np.transpose(us_ldmks_last, (3, 0, 1, 2)))  # us_ldmks: (6, 120, 128, 128)

        # print(f'us_ldmks: {us_ldmks.shape}')
        # print(f'mr_ldmks: {mr_ldmks.shape}')
        # print(f'us_ldmks: {us_ldmks}')
        # print(f'mr_ldmks: {mr_ldmks}')

        return {'mr_ldmks': mr_ldmks, 'us_ldmks': us_ldmks}

    def __get_preSeg__(self, us_label_path, mr_label_path):

        us_ldmks = nib.load(us_label_path).get_fdata()
        mr_ldmks = nib.load(mr_label_path).get_fdata()

        # print("mr_ldmks dimensions after resizing:", mr_ldmks.shape)  # (120, 128, 128, 6)
        mr_ldmks = mr_ldmks[:, :, :, 0:1]
        us_ldmks = us_ldmks[:, :, :, 0:1]
        # print("mr_ldmks dimensions after resizing:", mr_ldmks.shape)  # (120, 128, 128, 1)

        mr_ldmks = np.stack(np.transpose(mr_ldmks, (3, 0, 1, 2)))  # mr_ldmks: (1, 120, 128, 128)
        us_ldmks = np.stack(np.transpose(us_ldmks, (3, 0, 1, 2)))

        return {'mr_preSeg': mr_ldmks, 'us_preSeg': us_ldmks}

    def __expansion__(self, data):
        expand_k = ((0, 0), (19, 20), (5, 5), (20, 20))
        data[f'us'] = np.pad(data[f'us'], expand_k, mode='constant', constant_values=0)
        data[f'us_ldmks'] = np.pad(data[f'us_ldmks'], expand_k, mode='constant', constant_values=0)
        if self.config.method == 'segmet':
            data[f'us_preSeg'] = np.pad(data[f'us_preSeg'], expand_k, mode='constant', constant_values=0)
        # for i in data:
        #     print(f'{i}: {data[i].shape}')
        return data

    def __expansion_v2__(self, data):
        expand_1 = ((0, 0), (23, 24), (5, 5), (20, 20))
        expand_2 = ((0, 0), (4, 4), (0, 0), (0, 0))

        data[f'us'] = np.pad(data[f'us'], expand_1, mode='constant', constant_values=0)
        data[f'us_ldmks'] = np.pad(data[f'us_ldmks'], expand_1, mode='constant', constant_values=0)
        if self.config.method == 'segmet':
            data[f'us_preSeg'] = np.pad(data[f'us_preSeg'], expand_1, mode='constant', constant_values=0)
        data[f'mr'] = np.pad(data[f'mr'], expand_2, mode='constant', constant_values=0)
        data[f'mr_ldmks'] = np.pad(data[f'mr_ldmks'], expand_2, mode='constant', constant_values=0)
        if self.config.method == 'segmet':
            data[f'mr_preSeg'] = np.pad(data[f'mr_preSeg'], expand_2, mode='constant', constant_values=0)
        # for i in data:
        #     print(f'{i}: {data[i].shape}')
        return data



    def __tensor_change__(self, data):
        for i in data:
            # data[i] = self.normalize(data[i])  # Normalization processing
            data[i] = torch.FloatTensor(data[i])  # Convert to PyTorch tensor
        return data

    @staticmethod
    def normalize(arr):
        '''Normalize to 0-1'''
        return (arr - arr.min()) / (arr.max() - arr.min())

    @staticmethod
    def exchange_image(us_ldmks_last):
        unique_values = np.unique(us_ldmks_last)
        x = len(unique_values)
        # print(f'unique_values: {unique_values}, x: {x}')

        x = 5  # Force specification, unify dimensions
        new_array = np.zeros(us_ldmks_last.shape + (x,), dtype=np.uint8)
        for value in unique_values[1:]:
            new_array[us_ldmks_last == value, np.where(np.isin(unique_values, value))[0][0]] = 255
        # print(f'new_array: {new_array.shape}')

        return new_array

    @staticmethod
    def resize_3d_image(image, shape):
        resized_image = resize(image, output_shape=shape)
        return resized_image

    @staticmethod
    def resize_mutiseg_image(image, shape):
        data_new = []
        for j in range(image.shape[0]):
            data_new.append(resize(image[j], output_shape=shape))
        return data_new

    @staticmethod
    def rand_prob(p=0.5):
        assert 0 <= p <= 1, "p should be a number in [0, 1]"
        return random.random() < p

    def __len__(self):
        return len(self.mr_images_path)
