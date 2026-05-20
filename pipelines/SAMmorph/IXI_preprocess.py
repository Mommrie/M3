import os
import numpy as np
import pickle
import nibabel as nib
from glob import glob

'''
Part 0.
局部函数：维度互转
'''


# 0.1 ：多尺度二值化数据转化为单尺度多值化
def transform_array(arr):
    # 获取arr的维度
    shape = np.shape(arr)
    # 创建一个与arr[0]形状相同的空数组brr
    brr = np.zeros(shape[1:], dtype=int)

    # 遍历arr中的元素
    for i, subarr in enumerate(arr):
        # 找到非零元素的索引
        indices = np.nonzero(subarr)
        # 将brr中相应位置的值设置为i+1
        brr[indices] = i + 1

    return brr


# 0.2 ：单尺度多值化转化为多尺度二值化数据
def transform_array_Anti(brr):
    # 确定arr的行数，brr中的最大值加1
    num_rows = max(brr) + 1 if brr.any() else 0
    # 确定arr的列数，brr的长度
    num_cols = len(brr)

    # 初始化arr为全0数组
    arr = np.zeros((num_rows, num_cols), dtype=int)

    # 遍历brr，根据brr的值在arr中放置元素
    for i, value in enumerate(brr):
        if value != 0:
            arr[value - 1, i] = 1  # 索引从1变为0，所以减1

    return arr


'''
Part 1.
pkl to nii
'''

IXI_case = [2, 41, 3, 42, 14, 15, 4, 43, 16, 24] # 脑白质0/1, 脑皮层2/3，脑室（第三脑室4，第四脑室5，侧脑室6/7, 脑干8，脑脊液9
def load_pkl_and_save_nii(pkl_file_path, nii_file_path, label_file_path):
    with open(pkl_file_path, 'rb') as f:
        data = pickle.load(f)

    if not isinstance(data, tuple) or len(data) != 2:
        raise ValueError("Pickle文件中的数据不是一个包含两个元素的元组")

    image, seg = data
    seg = seg.astype(np.int32)

    # 将图像数据转换为NIfTI格式
    image_nii = nib.Nifti1Image(image, affine=np.eye(4))

    # 获取所有唯一的标签值
    unique_labels_in_seg = np.unique(seg)
    # print(f'np.unique(seg): {unique_labels_in_seg}')

    # 检查 seg 是否包含 IXI_case 中的所有标签
    missing_labels = [label for label in IXI_case if label not in unique_labels_in_seg]
    if missing_labels:
        raise ValueError(f"seg 中缺少以下 IXI_case 标签: {missing_labels}")

    # 使用向量化操作创建多通道分割数组
    seg_expanded = np.zeros(seg.shape + (len(IXI_case),), dtype=np.uint8)
    for idx, label in enumerate(IXI_case):
        seg_expanded[..., idx] = (seg == label).astype(np.uint8) * 255

    # print(f'seg_expanded shape: {seg_expanded.shape}')

    # 将新的多通道分割数组转换为NIfTI格式
    seg_nii = nib.Nifti1Image(seg_expanded, affine=np.eye(4))

    # 保存NIfTI图像和标签文件
    image_nii.to_filename(nii_file_path)
    seg_nii.to_filename(label_file_path)

    print(f"图像和标签文件已保存到: {nii_file_path} 和 {label_file_path}")

def main_1():
    stage = 'test'
    data_paths = f'/home/adminer/qilin/data/IXI_data/{stage}'
    pkl_file_paths = glob(os.path.join(data_paths, 'subject*'))
    print(f'pkl_file_paths: {len(pkl_file_paths)}')
    for i in range(len(pkl_file_paths)):
        pkl_file_path = pkl_file_paths[i]
        case_number = str(i).zfill(6)
        nii_file_path = f'/home/adminer/qilin/data/IXI_data/{stage}/mr_images/case{case_number}.nii.gz'
        label_file_path = f'/home/adminer/qilin/data/IXI_data/{stage}/mr_labels/case{case_number}.nii.gz'

        # 检查文件是否存在
        if not os.path.exists(pkl_file_path):
            print(f"文件 {pkl_file_path} 不存在。")
            continue

        load_pkl_and_save_nii(pkl_file_path, nii_file_path, label_file_path)

# def main_1():
#     data_paths = f'/home/adminer/qilin/data/IXI_data'
#     pkl_file_paths = glob(os.path.join(data_paths, 'atlas.pkl'))
#     print(f'pkl_file_paths: {len(pkl_file_paths)}')
#     for i in range(len(pkl_file_paths)):
#         pkl_file_path = pkl_file_paths[i]
#         case_number = str(i).zfill(6)
#         nii_file_path = f'/home/adminer/qilin/data/IXI_data/atlas_img.nii.gz'
#         label_file_path = f'/home/adminer/qilin/data/IXI_data/atlas_seg.nii.gz'
#
#         # 检查文件是否存在
#         if not os.path.exists(pkl_file_path):
#             print(f"文件 {pkl_file_path} 不存在。")
#             continue
#
#         load_pkl_and_save_nii(pkl_file_path, nii_file_path, label_file_path)



if __name__ == "__main__":
    main_1()