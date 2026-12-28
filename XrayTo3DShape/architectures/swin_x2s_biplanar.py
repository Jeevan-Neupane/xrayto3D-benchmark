"""Swin-X2S for the XrayTo3D benchmark.

Swin-X2S: Reconstructing 3D Shape from 2D Biplanar X-ray with Swin Transformers, https://arxiv.org/abs/2501.05961

Benchmark tensors are AP (B,1,I,R), LAT (B,1,P,I) and segmentation (B,1,P,I,R).
Swin-X2S expects coronal (B,1,L,S) and sagittal (B,1,P,S) images and predicts (B,2,L,P,S) once per view.
"""
import torch
from torch import nn

from .swin_x2s import SwinX2S

SWINX2S_VARIANTS = {
    "SwinX2S-Tiny": {"feature_size": 32, "depths": (2, 2, 6, 2), "num_heads": (1, 2, 4, 8)},
    "SwinX2S-Base": {"feature_size": 96, "depths": (2, 2, 18, 2), "num_heads": (3, 6, 12, 24)},
    # same network as SwinX2S-Base, its 2D encoder starts from ImageNet-22K Swin-S weights
    "SwinX2S-Base-IN22K": {"feature_size": 96, "depths": (2, 2, 18, 2), "num_heads": (3, 6, 12, 24)},
}
PRETRAINED_VARIANTS = ("SwinX2S-Base-IN22K",)


def get_swinx2s_config(model_name, image_size, dropout):
    """model parameters from the official code (models/get_model.py)"""
    return {
        "image_size": image_size,
        "in_channels": 1,
        "out_channels": 2,
        "fusion_depths": (1, 1, 1, 1, 1, 1),
        "window_size": (7, 7),
        "drop_rate": 0.1 if dropout else 0.0,
        "attn_drop_rate": 0.0,
        **SWINX2S_VARIANTS[model_name],
    }


class BiplanarSwinX2S(nn.Module):
    """Swin-X2S with the input and output orientation of the benchmark"""

    def __init__(self, image_size, **config):
        super().__init__()
        self.net = SwinX2S(img_size=[image_size] * 3, **config)

    @staticmethod
    def to_swinx2s(ap, lat):
        """AP (I,R) -> coronal (L,S), LAT (P,I) -> sagittal (P,S)"""
        return ap.transpose(2, 3).flip(2, 3), lat.flip(3)

    @staticmethod
    def to_benchmark(volume):
        """volume (L,P,S) -> (P,I,R)"""
        return volume.flip(2, 4).permute(0, 1, 3, 4, 2)

    def forward_views(self, ap, lat):
        """two-class logits (background, bone) of each view"""
        return [self.to_benchmark(out) for out in self.net(*self.to_swinx2s(ap, lat))]

    @staticmethod
    def bone_logit(two_class_logits):
        """single logit whose sigmoid equals the softmax probability of bone"""
        return two_class_logits[:, 1:] - two_class_logits[:, :1]

    def forward(self, ap, lat):
        """mean bone logit; its sign equals the official argmax over the summed outputs"""
        view_1, view_2 = self.forward_views(ap, lat)
        return (self.bone_logit(view_1) + self.bone_logit(view_2)) / 2

    def load_imagenet_encoder(self, checkpoint_path):
        """load the 2D encoder the way the official main.py does. Returns the number of loaded tensors"""
        weights = dict(torch.load(checkpoint_path, map_location="cpu", weights_only=True)["model"])
        key = "patch_embed.proj.weight"  # 4x4 patches, 3 channels -> 2x2 patches, 1 channel
        weights[key] = weights[key][:, :1, ::2, ::2]
        own = self.net.swinViT.state_dict()
        matched = {k: v for k, v in weights.items() if k in own and own[k].shape == v.shape}
        if not matched:
            raise ValueError(f"no matching encoder weights in {checkpoint_path}")
        self.net.swinViT.load_state_dict(matched, strict=False)
        return len(matched)
