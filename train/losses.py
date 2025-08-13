import torch
import torch.nn as nn
import numpy as np
import torch.nn.functional as F
import math
from .warp import warp_torch      # late import is fine – no circularity


class EAE(nn.Module):
    def __init__(self):
        super(EAE, self).__init__()

    def forward(self, inputs, targets):
        EAE_loss = torch.acos((1 + torch.sum(targets * inputs)) /
                              (torch.sqrt(1 + torch.sum(torch.pow(inputs, 2))) *
                               torch.sqrt(1 + torch.sum(torch.pow(targets, 2)))))

        return EAE_loss


class EPE(nn.Module):
    def __init__(self):
        super(EPE, self).__init__()

    def forward(self, inputs, targets):
        EPE_loss = torch.mean(torch.square(targets - inputs))
        return EPE_loss


def gradient(data):
    D_dy = data[:, :, 1:] - data[:, :, :-1]
    D_dx = data[:, :, :, 1:] - data[:, :, :, :-1]
    return D_dx, D_dy


def smooth_grad_1st(flow, image=None, boundary_awareness=False, alpha=None):
    dx, dy = gradient(flow)
    dx, dy = dx.abs(), dy.abs()
    if boundary_awareness:
        img_dx, img_dy = gradient(image)
        weights_x = torch.exp(-torch.mean(torch.abs(img_dx), 1, keepdim=True) * alpha)
        weights_y = torch.exp(-torch.mean(torch.abs(img_dy), 1, keepdim=True) * alpha)
        loss_x = weights_x * dx / 2.
        loss_y = weights_y * dy / 2.
    else:
        loss_x = dx
        loss_y = dy
    return loss_x.mean() / 2. + loss_y.mean() / 2.


def smooth_grad_2nd(flo, image=None, boundary_awareness=False, alpha=None):
    dx, dy = gradient(flo)
    dx2, dxdy = gradient(dx)
    dydx, dy2 = gradient(dy)
    eps = 1e-6
    dx2, dy2 = torch.sqrt(dx2 ** 2 + eps), torch.sqrt(dy2 ** 2 + eps)
    if boundary_awareness:
        img_dx, img_dy = gradient(image)
        weights_x = torch.exp(-torch.mean(torch.abs(img_dx), 1, keepdim=True) * alpha)
        weights_y = torch.exp(-torch.mean(torch.abs(img_dy), 1, keepdim=True) * alpha)
        loss_x = weights_x[:, :, :, 1:] * dx2
        loss_y = weights_y[:, :, 1:, :] * dy2
    else:
        loss_x = dx2
        loss_y = dy2
    return loss_x.mean() / 2. + loss_y.mean() / 2.


class Grad2D(nn.Module):
    def __init__(self, mode=1, boundary_awareness=False, alpha=10):
        super(Grad2D, self).__init__()
        self.boundary_awareness = boundary_awareness
        self.alpha = alpha
        assert mode in [1, 2]
        if mode == 2:
            self.func_smooth = smooth_grad_2nd
        elif mode == 1:
            self.func_smooth = smooth_grad_1st

    def forward(self, flow_vec, image):
        return self.func_smooth(flow_vec, image, self.boundary_awareness, self.alpha).mean()


class PhotometricLoss(torch.nn.Module):
    def __init__(self, mode='L1'):
        super(PhotometricLoss, self).__init__()
        assert mode in ('L1', 'L2')
        self.mode = mode
        if mode == 'L1':
            self.loss = torch.nn.L1Loss(reduction='mean')
        elif mode == 'L2':
            self.loss = torch.nn.MSELoss(reduction='mean')

    def forward(self, inputs, outputs):
        if self.mode == 'L1':
            return (inputs - outputs).abs().mean()

        return self.loss(inputs, outputs)
    
class LNCCLoss(nn.Module):
    def __init__(self, window_size=9, eps=1e-5):
        super(LNCCLoss, self).__init__()
        self.window_size = window_size
        self.eps = eps

    def forward(self, I, J):
        # assume I and J are [B, 1, H, W]
        ndims = len(I.shape) - 2
        sum_filter = torch.ones([1, 1] + [self.window_size] * ndims).to(I.device)

        padding = self.window_size // 2
        stride = 1

        I2 = I * I
        J2 = J * J
        IJ = I * J

        conv = F.conv2d if ndims == 2 else F.conv3d

        I_sum = conv(I, sum_filter, stride=stride, padding=padding)
        J_sum = conv(J, sum_filter, stride=stride, padding=padding)
        I2_sum = conv(I2, sum_filter, stride=stride, padding=padding)
        J2_sum = conv(J2, sum_filter, stride=stride, padding=padding)
        IJ_sum = conv(IJ, sum_filter, stride=stride, padding=padding)

        win_size = self.window_size ** ndims
        u_I = I_sum / win_size
        u_J = J_sum / win_size

        cross = IJ_sum - u_J * I_sum - u_I * J_sum + u_I * u_J * win_size
        I_var = I2_sum - 2 * u_I * I_sum + u_I * u_I * win_size
        J_var = J2_sum - 2 * u_J * J_sum + u_J * u_J * win_size

        cc = (cross * cross) / (I_var * J_var + self.eps)
        return 1 - torch.mean(cc)

# --------------------------------------------------------------------------- #
#   Contrast‑agnostic soft‑Dice loss used by SynthMorph                      #
# --------------------------------------------------------------------------- #

class DiceLossSynth(nn.Module):
    """
    Soft Dice computed on *label maps*  ➜  contrast‑invariant.
    Expects an *integer* mask for fixed & moving image.
    Moving mask is warped with the deformation field.

    Args
    ----
    num_classes : int   number of labels (incl. background).
    smooth      : float additive smoothing term.
    """
    def __init__(self, num_classes: int, smooth: float = 1e-6):
        super().__init__()
        self.C       = num_classes
        self.smooth  = smooth

    def _one_hot(self, mask: torch.Tensor) -> torch.Tensor:
        # mask:  [B,1,H,W]  or  [B,H,W]
        if mask.dim() == 4:           # [B,1,H,W]
            mask = mask.squeeze(1)
        oh = F.one_hot(mask.long(), self.C)          # [B,H,W,C]
        return oh.permute(0, 3, 1, 2).float()        # [B,C,H,W]

    def forward(self,
                flow:       torch.Tensor,
                mov_mask:   torch.Tensor,
                fix_mask:   torch.Tensor) -> torch.Tensor:

        mov_oh  = self._one_hot(mov_mask)
        fix_oh  = self._one_hot(fix_mask)

        # bilinear warping of every channel keeps gradients
        #mov_warp = warp_torch(mov_oh, flow, mode='bilinear')

        # Dice for every class, then mean over classes & batch
        inter = (mov_mask * fix_oh).sum(dim=(2, 3))            # [B,C]
        denom = (mov_mask + fix_oh).sum(dim=(2, 3))            # [B,C]
        dice  = (2.0 * inter + self.smooth) / (denom + self.smooth)

        # Return *negative* Dice ⇒ minimise ⇒ maximise overlap
        return -dice.mean()


