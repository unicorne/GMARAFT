# loader/loader_hdf5_pairwise.py
import torch
import numpy as np
import torch.utils.data as data
from pytorch_dataset import PairedHDF5ContrastDataset        # ← your code
                             
class HDF5PairwiseGMARAFT(data.Dataset):
    """
    Bridges PairedHDF5ContrastDataset ↔ GMARAFT’s (ref, mov, context) interface.
    If you have only one contrast, just point template & moving to the same file.
    """
    def __init__(self,
                 template_h5, moving_h5,
                 template_filter, moving_filter,
                 template_tf=None, moving_tf=None,
                 replicate_mode="template"):        # "moving" | "template" | "both"
        self.base = PairedHDF5ContrastDataset(
            hdf5_path_template=template_h5,
            hdf5_path_moving=moving_h5,
            filter_template=template_filter,
            filter_moving=moving_filter,
            transform_template=template_tf,
            transform_moving=moving_tf,
            stage="fit",
            split=None,
        )
        self.replicate_mode = replicate_mode

    def __len__(self):
        return len(self.base)

    def _make_context(self, ref, mov):
        if self.replicate_mode == "moving":
            return mov.repeat(3, 1, 1)                # [3,H,W]
        if self.replicate_mode == "template":
            return ref.repeat(3, 1, 1)
        # "both": first channel = ref, last two = mov
        return torch.cat([ref, mov, mov], dim=0)       # [3,H,W]

    #def __getitem__(self, idx):
    #    sample      = self.base[idx]
    #    ref,  mov   = sample["image_template"], sample["image_moving"]   # [1,H,W]
    #    context     = self._make_context(ref, mov)                       # [3,H,W]
    #    # we don’t have undersampled/fully‑sampled pairs → return the same twice
    #    return (ref, mov, context), (ref, mov, context)

    def __getitem__(self, idx):
        sample      = self.base[idx]
        # images ----------------------------------------------------------------
        ref_img,  mov_img   = sample["image_template"], sample["image_moving"]   # [1,H,W]
        context             = self._make_context(ref_img, mov_img)               # [3,H,W]

        # label masks -----------------------------------------------------------
        ref_mask  = sample["mask_template"]      # int tensor  [1,H,W]  or [H,W]
        mov_mask  = sample["mask_moving"]

        # perprocessing
        ref_img   = img_peprocessing_torch(ref_img)
        mov_img   = img_peprocessing_torch(mov_img)
        context   = img_peprocessing_torch(context)
        ref_mask  = img_peprocessing_torch(ref_mask)
        mov_mask  = img_peprocessing_torch(mov_mask)

        # ▸ data_blob  →  what the network needs
        # ▸ target     →  everything the criterion needs (images **and** masks)
        return (ref_img, mov_img, context), (ref_img, mov_img, context,
                                            ref_mask, mov_mask)
    
def img_preprocessing(img):
    img = (img - np.min(img)) / (np.max(img) - np.min(img))
    return img

def img_peprocessing_torch(img):
    img = (img - img.min()) / (img.max() - img.min())
    return img
