
import random
import math
# from monai.data import  Dataset
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.dataloader import default_collate
import numpy as np
import os
import torch
from scipy.ndimage import rotate, zoom
from monai.transforms import Transform
from monai.transforms import Compose
import copy
import nibabel as nib
import inflect


def id_collate(batch):
    new_batch = []
    ids = []
    for _batch in batch:
        new_batch.append(_batch[0])
        ids.append(_batch[1])
    return default_collate(new_batch), ids

class CenterSpatialCrop(Transform):
    def __init__(self, keys, roi_size):
        """
        Args:
            keys (list): List of keys to be cropped.
            roi_size (tuple): The size of the crop (height, width).
        """
        self.keys = keys
        self.roi_size = roi_size

    def __call__(self, data):
        """
        Args:
            data (dict): Dictionary containing the data to be cropped.
        
        Returns:
            dict: Dictionary with the cropped data.
        """
        for key in self.keys:
            img = data[key]
            if img is None:
                continue

            # Get image dimensions (excluding channel dimension)
            img_shape = img.shape[1:]  # Skip channel dimension

            # Initialize output with zeros
            output_shape = (img.shape[0],) + tuple(self.roi_size)
            output = np.zeros(output_shape, dtype=img.dtype)

            # Calculate crop or pad parameters for each dimension
            slices_input = []
            slices_output = []
            
            for i, (img_dim, roi_dim) in enumerate(zip(img_shape, self.roi_size)):
                if img_dim >= roi_dim:
                    # Need to crop
                    start_img = (img_dim - roi_dim) // 2
                    end_img = start_img + roi_dim
                    slices_input.append(slice(start_img, end_img))
                    slices_output.append(slice(0, roi_dim))
                else:
                    # Need to pad
                    start_out = (roi_dim - img_dim) // 2
                    end_out = start_out + img_dim
                    slices_input.append(slice(0, img_dim))
                    slices_output.append(slice(start_out, end_out))
            
            # Apply the slicing
            input_slices = (slice(None),) + tuple(slices_input)  # Include channel dimension
            output_slices = (slice(None),) + tuple(slices_output)  # Include channel dimension
            
            output[output_slices] = img[input_slices]
            data[key] = output
            
        return data
    
class RandGaussianNoise(Transform):
    def __init__(self, keys, prob=0.1, mean=0.0, std=0.1):
        """
        Args:
            keys (list): List of keys to be augmented.
            prob (float): Probability of applying the noise.
            mean (float): Mean of the Gaussian noise.
            std (float): Standard deviation of the Gaussian noise.
        """
        self.keys = keys
        self.prob = prob
        self.mean = mean
        self.std = std

    def __call__(self, data):
        """
        Args:
            data (dict): Dictionary containing the data to be augmented.
        
        Returns:
            dict: Dictionary with the augmented data.
        """
        for key in self.keys:
            if data[key] is None:
                continue
            if np.random.rand() < self.prob:
                img = data[key]
                noise = np.random.normal(self.mean, self.std, img.shape)
                data[key] = img + noise
        return data
    
class RandFlip(Transform):
    def __init__(self, keys, prob=0.1, spatial_axis=0):
        """
        Args:
            keys (list): List of keys to be augmented.
            prob (float): Probability of applying the flip.
            spatial_axis (int or tuple of int): Axis or axes along which to flip over.
        """
        self.keys = keys
        self.prob = prob
        self.spatial_axis = spatial_axis

    def __call__(self, data):
        """
        Args:
            data (dict): Dictionary containing the data to be augmented.
        
        Returns:
            dict: Dictionary with the augmented data.
        """
        if np.random.rand() < self.prob:
            for key in self.keys:
                if data[key] is None:   
                    continue
                
                img = data[key]
                data[key] = np.flip(img, axis=self.spatial_axis).copy()
        return data
    
class RandRotate(Transform):
    def __init__(self, keys, prob=0.1, range_x=(-10, 10), range_y=(-10, 10), range_z=(-10, 10)):
        """
        Args:
            keys (list): List of keys to be augmented.
            prob (float): Probability of applying the rotation.
            range_x (tuple): Range of angles for rotation around the x-axis.
            range_y (tuple): Range of angles for rotation around the y-axis.
            range_z (tuple): Range of angles for rotation around the z-axis.
            reshape (bool): Whether to reshape the output to fit the rotated image.
        """
        self.keys = keys
        self.prob = prob
        self.range_x = range_x
        self.range_y = range_y
        self.range_z = range_z
        self.reshape = False

    def __call__(self, data):
        """
        Args:
            data (dict): Dictionary containing the data to be augmented.
        
        Returns:
            dict: Dictionary with the augmented data.
        """

        if np.random.rand() < self.prob:
            angle_x = np.random.uniform(self.range_x[0], self.range_x[1])
            angle_y = np.random.uniform(self.range_y[0], self.range_y[1])
            angle_z = np.random.uniform(self.range_z[0], self.range_z[1])

            for key in self.keys:
                if data[key] is None:
                    continue
                img = data[key]
                img = rotate(img, angle_x, axes=(1, 2), reshape=self.reshape, mode='nearest')
                img = rotate(img, angle_y, axes=(0, 2), reshape=self.reshape, mode='nearest')
                img = rotate(img, angle_z, axes=(0, 1), reshape=self.reshape, mode='nearest')
                data[key] = img
        return data

class RandZoom(Transform):
    def __init__(self, keys, prob=0.1, min_zoom=0.9, max_zoom=1.1):
        """
        Args:
            keys (list): List of keys to be augmented.
            prob (float): Probability of applying the zoom.
            min_zoom (float): Minimum zoom factor.
            max_zoom (float): Maximum zoom factor.
        """
        self.keys = keys
        self.prob = prob
        self.min_zoom = min_zoom
        self.max_zoom = max_zoom

    def __call__(self, data):
        """
        Args:
            data (dict): Dictionary containing the data to be augmented.
        
        Returns:
            dict: Dictionary with the augmented data.
        """

        if np.random.rand() < self.prob:
            zoom_factor = np.random.uniform(self.min_zoom, self.max_zoom)
            
            for key in self.keys:
                if data[key] is None:
                    continue
                
                img = data[key]
                zoomed_img = zoom(img, zoom_factor, order=1)    
                # Crop or pad the zoomed image to match the original size
                original_shape = img.shape
                zoomed_shape = zoomed_img.shape
                crop_slices = tuple(slice((s - o) // 2, (s - o) // 2 + o) if s > o else slice(0, s) for s, o in zip(zoomed_shape, original_shape))
                padded_img = np.zeros(original_shape, dtype=img.dtype)
                insert_slices = tuple(slice((o - s) // 2, (o - s) // 2 + s) if s < o else slice(0, o) for s, o in zip(zoomed_shape, original_shape))
                padded_img[insert_slices] = zoomed_img[crop_slices]
                
                
                data[key] = padded_img
        return data
        
class ScaleIntensityRangePercentiles(Transform):
    def __init__(self, keys, lower=0.1, upper=99.99, b_min=0, b_max=1):
        self.keys = keys
        self.lower = lower
        self.upper = upper
        self.b_min = b_min
        self.b_max = b_max

    def __call__(self, data):
        for key in self.keys:
            if key in data.keys():
                img = data[key]
                if img is None:
                    continue
                # Normalization
                lower_percentile = np.percentile(img, self.lower)
                upper_percentile = np.percentile(img, self.upper) 
                img = np.clip(img, lower_percentile, upper_percentile)
                img = (img - lower_percentile) / (upper_percentile - lower_percentile)
                img = img * (self.b_max - self.b_min) + self.b_min
                data[key] = img
        return data
    
class ClipIntensity(Transform):
    def __init__(self, keys, lower=None, upper=None):
        self.keys = keys
        self.lower = lower
        self.upper = upper

    def __call__(self, data):
        for key in self.keys:
            img = data[key]
            if img is None:
                continue
            # Normalization
            img = np.clip(img, self.lower, self.upper)
            data[key] = img
        return data
    
class EnsureType(Transform):
    def __init__(self, keys, dtype=torch.float32):
        """
        Args:
            keys (list): List of keys to be processed.
            dtype (type): Desired data type for the arrays.
        """
        self.keys = keys
        self.dtype = dtype

    def __call__(self, data):
        """
        Args:
            data (dict): Dictionary containing the data to be processed.
        
        Returns:
            dict: Dictionary with the processed data.
        """
        for key in self.keys:
            if data[key] is not None:
                if key == 'seg':
                    data[key] = torch.tensor(data[key], dtype=torch.long)
                else:
                    data[key] = torch.tensor(data[key], dtype=self.dtype)
        return data
    
def ADNI_transform(opt):    
    modals_seg = opt.modals_used.copy()
    modals_seg.append('seg')
    if opt.aug:
        train_transform = Compose([
                CenterSpatialCrop(keys=modals_seg, roi_size=opt.img_size),
                ScaleIntensityRangePercentiles(keys=['T1w'], lower=0.0, upper=99.9, b_min=0.0, b_max=3.0),
                # Augment
                RandFlip(keys=modals_seg, prob=0.25, spatial_axis=1),
                RandZoom(keys=opt.modals_used, prob=0.25, min_zoom=0.9, max_zoom=1.1),
                ClipIntensity(keys=opt.modals_used, lower=0.0, upper=3.0),
                EnsureType(keys=modals_seg)
            ])
    else:
        train_transform = Compose([
                    CenterSpatialCrop(keys=modals_seg, roi_size=opt.img_size),
                    ScaleIntensityRangePercentiles(keys=['T1w'], lower=0.0, upper=99.9, b_min=0.0, b_max=3.0),
                    ClipIntensity(keys=opt.modals_used, lower=0.0, upper=3.0),
                    EnsureType(keys=modals_seg)
                ])
    test_transform = Compose([
                CenterSpatialCrop(keys=modals_seg, roi_size=opt.img_size),
                ScaleIntensityRangePercentiles(keys=['T1w'], lower=0.0, upper=99.9, b_min=0.0, b_max=3.0),
                ClipIntensity(keys=opt.modals_used, lower=0.0, upper=3.0),
                EnsureType(keys=modals_seg)
            ])
    return train_transform, test_transform

def get_ADNI_dataset(opt):
    print('----------------- Dataset -------------------')
    print('Loading ADNI.....')
    # load filenames and labels
    cross_dic_all = get_dataset_partition(opt.save_path)
    train_dataset = cross_dic_all[0]
    val_dataset = cross_dic_all[1]
    test_dataset = cross_dic_all[2]

    train_transforms, test_transforms = ADNI_transform(opt)

    if opt.longitudinal:
        test_dataset = ADNI_dataset_longitudinal(batch_size=1, dataset=test_dataset, transform=test_transforms, opt=opt, mode='test', is_testing=opt.is_testing)
        test_dataloader = DataLoader(test_dataset, batch_size=1, drop_last=True, shuffle=opt.shuffle, num_workers=8, pin_memory=True, collate_fn=id_collate, prefetch_factor=2)
    else:   
        test_dataset = ADNI_dataset(batch_size=opt.eval_batchsize, dataset=test_dataset, transform=test_transforms, opt=opt, mode='test', is_testing=opt.is_testing)
        test_dataloader = DataLoader(test_dataset, batch_size=opt.eval_batchsize, shuffle=True, num_workers=8, pin_memory=True, collate_fn=id_collate)
    
    train_dataset = ADNI_dataset(batch_size=opt.training_batchsize, dataset=train_dataset, transform=train_transforms, opt=opt, mode='train', is_testing=False)
    train_dataloader = DataLoader(train_dataset, batch_size=opt.training_batchsize, drop_last=True, shuffle=opt.shuffle, num_workers=8, pin_memory=True, collate_fn=id_collate, prefetch_factor=2)
    val_dataset = ADNI_dataset(batch_size=opt.eval_batchsize, dataset=val_dataset, transform=test_transforms, opt=opt, mode='test', is_testing=opt.is_testing)
    val_dataloader = DataLoader(val_dataset, batch_size=opt.eval_batchsize, drop_last=False, shuffle=False, num_workers=8, pin_memory=True, collate_fn=id_collate)

    return train_dataloader, val_dataloader, test_dataloader
    
def save_dataset_partition(ADNI_partitions, save_path):
    # Check if the directory exists
    if not os.path.exists(save_path):
        os.mkdir(save_path)
        
    np.save(f'{save_path}/training_set.npy', ADNI_partitions[0])
    np.save(f'{save_path}/validation_set.npy', ADNI_partitions[1])
    np.save(f'{save_path}/testing_set.npy', ADNI_partitions[2])

def get_dataset_partition(save_path):
    cross_dic = []
    cross_dic.append(np.load(f'{save_path}/training_set.npy', allow_pickle=True))
    cross_dic.append(np.load(f'{save_path}/validation_set.npy', allow_pickle=True))
    cross_dic.append(np.load(f'{save_path}/testing_set.npy', allow_pickle=True))

    return cross_dic

def load_baseline_images(data_dict, modals_used, opt):
    # Randomly select one session which has T1w and PET images
    sessions = data_dict['has_T1w_other']    
    first = random.randint(0, len(sessions) - 1)
    selected_session = sessions[first]
    data_dict_first = data_dict[selected_session]

    # Segmentation map
    seg_path = data_dict_first['T1w'].replace('T1w_nu.nii.gz', 'T1w_nu_seg_resampled.nii.gz')
    seg_img = nib.load(seg_path).get_fdata()

    images = {}
    for modality in modals_used:
        if modality == 'seg':
            images[modality] = seg_img
        else:
            if data_dict_first[modality] is None:
                images[modality] = None
            else:
                images[modality] = nib.load(data_dict_first[modality]).get_fdata()
    return images, data_dict_first

def load_longitudinal_images(data_dict, modals_used, opt):
    T1w_sessions = data_dict['has_T1w']
    sessions = data_dict['has_T1w_other']
    all_sessions = []   
    all_images = []
    for session in sessions:
        data_dict_selected = data_dict[session]
        images = {}
        for modality in modals_used:
            if modality == 'seg':
                seg_path = data_dict[T1w_sessions[0]]['T1w'].replace('T1w_nu.nii.gz', 'T1w_nu_seg_resampled.nii.gz')
                images[modality] = nib.load(seg_path).get_fdata()
            else:
                if data_dict_selected[modality] is None:
                    images[modality] = None
                else:
                    images[modality] = nib.load(data_dict_selected[modality]).get_fdata()
        all_sessions.append(data_dict[session])
        all_images.append(images)
        
    return all_images, all_sessions


def ensure_channel_first(data, modal_used):
    for key in modal_used:
        if data[key] is None:
            continue
        data[key] = np.expand_dims(data[key], axis=0)
    return data

def data_dict_process(data_dict):
    data_dict_final = {}
    ids = {}
    for key, value in data_dict.items():
        if key in ['T1w', 'FDG', 'AV45', 'AV1451', 'FBB']:
            continue
        if value is None:
            if key in ['a_stat', 'tau_stat', 'p_tau_stat', 'Sex', 'Abeta', 'Tau', 'PTau']:
                ids[key] = 'None'
            else:
                if key in ['MMSE', 'MOCA', 'Diagnosis', 'APOE4', 'psMCI']:
                    data_dict_final[key] = torch.tensor([-1], dtype=torch.long)
                else:
                    data_dict_final[key] = torch.tensor([-1.0], dtype=torch.float32)        
        else:
            if isinstance(value, str):
                ids[key] = value
            else:
                data_dict_final[key] = value 
    
    return data_dict_final, ids
    
class ADNI_dataset(Dataset):
    def __init__(self, batch_size, dataset, transform, opt, mode, is_testing=False):
        self.dataset = dataset
        self.num_imgs = len(self.dataset)
        self.transform = transform
        self.batchsize = batch_size
        self.opt = opt
        self.mode = mode
        self.is_testing = is_testing
        
        # Set normalization parameters for continuous variables (Age and CDR)
        self.age_min, self.age_max = 50.0, 100.0
        self.cdr_max = 18.0

    def __len__(self):
        return self.num_imgs

    def __getitem__(self, idx):
        data_dict_path = self.dataset[idx]
        data_dict = np.load(data_dict_path, allow_pickle=True).item()
        modals_seg = self.opt.modals_used.copy()
        modals_seg.append('seg')

        # 1. Randomly select one session, load images for all modals (including seg if needed)
        image_data, data_dict_selected = load_baseline_images(data_dict, modals_seg, self.opt)

        # 2. Data Transform
        image_data = ensure_channel_first(image_data, modals_seg)
        transformed_data = self.transform(image_data)
    
        # 3. Stack all modals into a single tensor for easier indexing later
        all_images = []
        modal_existence_mask = []
        for index, key in enumerate(self.opt.modals_used):
            if transformed_data[key] is None:
                # Missing modality -> Fill with zeros
                all_images.append(torch.zeros((1, *self.opt.img_size), dtype=torch.float32))
                modal_existence_mask.append(False)
            else:
                all_images.append(transformed_data[key])
                modal_existence_mask.append(True)
        
        # Stack: [4, H, W, D]
        all_images = torch.cat(all_images, dim=0)

        # 4. Metadata processing, normalization, and random drop for CFG training
        data_dict_final, ids = data_dict_process(data_dict_selected)

        # A. Age, normalize to [0, 1] ---
        raw_age = data_dict_final['Age'].item()
        norm_age = (min(max(raw_age, self.age_min), self.age_max) - self.age_min) / (self.age_max - self.age_min)
        data_dict_final['Age_raw'] = torch.tensor([raw_age], dtype=torch.float32)
        data_dict_final['Age'] = torch.tensor([norm_age], dtype=torch.float32)

        # B. CDR, normalize to [0, 1] based on Square Root Normalization, and apply random drop for CFG ---
        raw_cdr = data_dict_final['CDR'].item()
        # Square Root Normalization
        # CDR validity check: 0-18 are valid, -1 is missing, others are invalid
        is_cdr_valid = (raw_cdr >= 0)
        safe_cdr = max(raw_cdr, 0)
        norm_cdr = math.sqrt(safe_cdr) / math.sqrt(self.cdr_max) 
        
        # Randomly drop CDR for CFG training
        keep_cdr = is_cdr_valid
        if self.mode == 'train' and random.random() < self.opt.cdr_drop_prob:
            keep_cdr = False
        
        data_dict_final['CDR_raw'] = torch.tensor([raw_cdr], dtype=torch.float32)
        data_dict_final['CDR'] = torch.tensor([norm_cdr], dtype=torch.float32)
        # Mask: 1.0 = Keep, 0.0 = Drop/Null
        data_dict_final['CDR_mask'] = torch.tensor([1.0 if keep_cdr else 0.0], dtype=torch.float32)

        # C. Sex
        sex_map = {'F': 0, 'M': 1}
        sex_raw = ids['Sex']
        sex_idx = sex_map.get(sex_raw, -1) # -1 is unknown
        
        keep_sex = (sex_idx != -1)
        data_dict_final['Sex'] = torch.tensor([sex_idx], dtype=torch.long)
        data_dict_final['Sex_mask'] = torch.tensor([1.0 if keep_sex else 0.0], dtype=torch.float32)

        # D. APOE
        raw_apoe = data_dict_final['APOE4'].item()
        apoe_idx = int(raw_apoe) if raw_apoe != -1 else -1 # -1 is unknown
        
        keep_apoe = (apoe_idx != -1)
        if self.mode == 'train' and random.random() < self.opt.apoe_drop_prob:
            keep_apoe = False
            
        data_dict_final['APOE4'] = torch.tensor([apoe_idx], dtype=torch.long)
        data_dict_final['APOE_mask'] = torch.tensor([1.0 if keep_apoe else 0.0], dtype=torch.float32)

        # 5. Unpaired Training with Random Modality Selection for CFG
        
        # Find which modals are actually available for this sample
        available_indices = [i for i, exists in enumerate(modal_existence_mask) if exists]
        available_pet_indices = [i for i in available_indices if self.opt.modals_used[i] in ['FDG', 'AV45', 'AV1451']]
        
        # If no modals are available (which is unlikely but we handle it just in case), we can set a default target and mask
        if len(available_indices) == 0:
            target_idx = 0
            target_pet_idx = 0
        else:
            # Randomly select one available modal as the target for this sample
            target_idx = random.choice(available_indices)
            target_pet_idx = random.choice(available_pet_indices)

        # Get the selected image for the target modal
        selected_image = all_images[target_idx].unsqueeze(0)
        selected_pet_image = all_images[target_pet_idx].unsqueeze(0)

        # Fill in the final data dict for this sample
        data_dict_final['selected_image'] = selected_image
        data_dict_final['modality'] = torch.tensor([target_idx], dtype=torch.long)
        data_dict_final['selected_pet_image'] = selected_pet_image
        data_dict_final['modality_pet'] = torch.tensor([target_pet_idx], dtype=torch.long)
        data_dict_final['t1w_image'] = all_images[self.opt.modals_used.index('T1w')].unsqueeze(0)
        
        # Also include the indices of each modal for potential use in modality-specific processing or losses
        data_dict_final['modality_fdg'] = torch.tensor([self.opt.modals_used.index('FDG')], dtype=torch.long)
        data_dict_final['modality_av45'] = torch.tensor([self.opt.modals_used.index('AV45')], dtype=torch.long)
        data_dict_final['modality_av1451'] = torch.tensor([self.opt.modals_used.index('AV1451')], dtype=torch.long)
        data_dict_final['modality_t1w'] = torch.tensor([self.opt.modals_used.index('T1w')], dtype=torch.long)

        # For potential use in multi-modal fusion or auxiliary tasks, 
        # we can also include the full set of images and a mask indicating which modals are actually present
        data_dict_final['image'] = all_images 
        data_dict_final['modal_available'] = torch.tensor(modal_existence_mask, dtype=torch.bool)
        
        data_dict_final['seg'] = transformed_data['seg']

        return [data_dict_final, ids]
    
class ADNI_dataset_longitudinal(Dataset):
    """ADNI dataset for Longitudinal Evaluation."""

    def __init__(self, batch_size, dataset, transform, opt, mode, is_testing=False):
        self.dataset = dataset
        self.num_imgs = len(self.dataset)
        self.transform = transform
        self.batchsize = batch_size
        self.opt = opt
        self.mode = mode
        self.is_testing = is_testing
        
        # Set normalization parameters for continuous variables (Age and CDR)
        self.age_min, self.age_max = 50.0, 100.0
        self.cdr_max = 18.0

    def __len__(self):
        return self.num_imgs

    def __getitem__(self, idx):
        data_dict_path = self.dataset[idx]
        data_dict = np.load(data_dict_path, allow_pickle=True).item()
        modals_seg = self.opt.modals_used.copy()
        modals_seg.append('seg')
        
        # Load all available longitudinal images and corresponding data dicts for this subject
        longitudinal_images, longitudinal_data_dict = load_longitudinal_images(data_dict, modals_seg, self.opt)  
        
        longitudinal_ids = []
        for long_idx, (images, data_dict_selected) in enumerate(zip(longitudinal_images, longitudinal_data_dict)):
            
            # Preprocess images: ensure channel first and apply transforms
            images = ensure_channel_first(images, modals_seg)
            images = self.transform(images)
            longitudinal_images[long_idx] = images
        
            modal_available = [True if images[key] is not None else False for key in self.opt.modals_used]
            
            all_images = []
            for index, key in enumerate(self.opt.modals_used):
                if images[key] is None:
                    # Missing modality -> Fill with zeros
                    all_images.append(torch.zeros((1, *self.opt.img_size), dtype=torch.float32))
                else:
                    all_images.append(images[key])

            all_images = torch.cat(all_images, dim=0)

            data_dict_final, ids = data_dict_process(data_dict_selected)

            # Demographic and clinical variables processing with normalization and masking

            # 1. Age, Normalize to [0, 1] & Mask
            raw_age = data_dict_final['Age'].item()
            norm_age = (min(max(raw_age, self.age_min), self.age_max) - self.age_min) / (self.age_max - self.age_min)
            data_dict_final['Age_raw'] = torch.tensor([raw_age], dtype=torch.float32)  # Keep raw age for reference
            data_dict_final['Age'] = torch.tensor([norm_age], dtype=torch.float32)   

            # 2. CDR, Normalize to [0, 1] & Mask
            raw_cdr = data_dict_final['CDR'].item()
            if raw_cdr < 0: # Missing CDR, mask it out
                norm_cdr = 0.0
                cdr_mask = 0.0 # Drop
            else:
                norm_cdr = math.sqrt(raw_cdr) / math.sqrt(self.cdr_max) # Square Root Normalization
                cdr_mask = 1.0 # Keep
            
            data_dict_final['CDR_raw'] = torch.tensor([raw_cdr], dtype=torch.float32)  # Keep raw CDR for reference
            data_dict_final['CDR'] = torch.tensor([norm_cdr], dtype=torch.float32)
            data_dict_final['CDR_mask'] = torch.tensor([cdr_mask], dtype=torch.float32) 

            # 3. Sex: Index & Mask
            sex_mapping = {'F': 0, 'M': 1}
            sex_raw = ids['Sex']
            sex = sex_mapping.get(sex_raw, -1) # -1 for invalid/unrecognized entries
            
            # Only mask out if it's unknown, no random drop during evaluation
            sex_mask = 0.0 if sex == -1 else 1.0
            
            data_dict_final['Sex'] = torch.tensor([sex], dtype=torch.long)
            data_dict_final['Sex_mask'] = torch.tensor([sex_mask], dtype=torch.float32)

            # 4. APOE: Index & Mask
            raw_apoe = data_dict_final['APOE4'].item()
            apoe = int(raw_apoe) if raw_apoe != -1 else -1 # -1 for missing, 0/1/2 for valid APOE4 counts
            
            # Only mask out if it's unknown, no random drop during evaluation
            apoe_mask = 0.0 if apoe == -1 else 1.0
            
            data_dict_final['APOE4'] = torch.tensor([apoe], dtype=torch.long)
            data_dict_final['APOE_mask'] = torch.tensor([apoe_mask], dtype=torch.float32)

            # 5. Modality Flags
            data_dict_final['modality_fdg'] = torch.tensor([self.opt.modals_used.index('FDG')], dtype=torch.long)
            data_dict_final['modality_av45'] = torch.tensor([self.opt.modals_used.index('AV45')], dtype=torch.long)
            data_dict_final['modality_av1451'] = torch.tensor([self.opt.modals_used.index('AV1451')], dtype=torch.long)
            data_dict_final['modality_t1w'] = torch.tensor([self.opt.modals_used.index('T1w')], dtype=torch.long)
            
            # Mpdality Mask: 1.0 means this modal is present and should be focused on, 0.0 means missing
            data_dict_final['modality_mask'] = torch.tensor([1.0], dtype=torch.float32)
            
            data_dict_final['seg'] = images['seg']
            data_dict_final['image'] = all_images
            data_dict_final['modal_available'] = torch.tensor(modal_available, dtype=torch.bool)
            
            longitudinal_data_dict[long_idx] = data_dict_final
            longitudinal_ids.append(ids)        

        return (longitudinal_data_dict, longitudinal_ids)