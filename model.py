"""Inference-only modules required by the released VOC-LT checkpoint."""

import torch
from torch import nn
import torch.nn.functional as F


def _norm(x, eps=1e-6):
    return x / x.norm(dim=-1, keepdim=True).clamp_min(eps)


class CLIPTokenEncoder(nn.Module):
    def __init__(self, clip_model):
        super().__init__()
        self.clip_model = clip_model
        self.visual = clip_model.visual
        if not hasattr(self.visual, "class_embedding"):
            raise ValueError("The released checkpoint requires a ViT-based OpenAI CLIP model.")

    @torch.no_grad()
    def encode_text(self, tokens):
        return _norm(self.clip_model.encode_text(tokens).float())

    @torch.no_grad()
    def encode_image(self, images):
        v = self.visual
        x = v.conv1(images.type(v.conv1.weight.dtype))
        x = x.reshape(x.shape[0], x.shape[1], -1).permute(0, 2, 1)
        cls = v.class_embedding.to(dtype=x.dtype, device=x.device)
        cls = cls + torch.zeros(x.shape[0], 1, x.shape[-1], dtype=x.dtype, device=x.device)
        x = torch.cat((cls, x), dim=1)
        if v.positional_embedding.shape[0] != x.shape[1]:
            raise ValueError("The CLIP positional embedding does not match the input resolution.")
        x = v.ln_pre(x + v.positional_embedding.to(dtype=x.dtype, device=x.device))
        x = v.transformer(x.permute(1, 0, 2)).permute(1, 0, 2)
        x = v.ln_post(x)
        if v.proj is not None:
            x = x @ v.proj
        x = x.float()
        return _norm(x[:, 0]), _norm(x[:, 1:])


class HHMVInference(nn.Module):
    """Minimal forward graph matching the released model state."""

    def __init__(self, feature_dim=512, num_classes=20, topk=8):
        super().__init__()
        self.topk = int(topk)
        self.image_scale = 0.5
        self.hyp_weight = 0.2
        self.global_weight = 0.7

        self.img_cls_proj = nn.Linear(feature_dim, 512, bias=False)
        self.img_patch_proj = nn.Linear(feature_dim, 512, bias=False)
        self.text_proj = nn.Linear(feature_dim, 512, bias=False)
        self.class_delta = nn.Parameter(torch.zeros(num_classes, 512))
        self.class_delta_local = nn.Parameter(torch.zeros(num_classes, 512))
        self.log_tau = nn.Parameter(torch.zeros(()))
        self.logit_scale = nn.Parameter(torch.zeros(()))
        self.raw_curvature = nn.Parameter(torch.zeros(()))

    def _curvature(self):
        return F.softplus(self.raw_curvature) + 1e-6

    @staticmethod
    def _artanh(x):
        x = x.clamp(-1 + 1e-5, 1 - 1e-5)
        return 0.5 * (torch.log1p(x) - torch.log1p(-x))

    def _project(self, x):
        c = self._curvature().to(dtype=x.dtype, device=x.device)
        limit = (1.0 - 1e-3) / torch.sqrt(c)
        length = x.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        return torch.where(length > limit, x / length * limit, x)

    def _expmap(self, x):
        c = self._curvature().to(dtype=x.dtype, device=x.device)
        sqrt_c = torch.sqrt(c)
        length = x.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        return self._project(torch.tanh(sqrt_c * length) * x / (sqrt_c * length))

    def _mobius_add(self, x, y):
        c = self._curvature().to(dtype=x.dtype, device=x.device)
        x2 = (x * x).sum(dim=-1, keepdim=True)
        y2 = (y * y).sum(dim=-1, keepdim=True)
        xy = (x * y).sum(dim=-1, keepdim=True)
        numerator = (1 + 2 * c * xy + c * y2) * x + (1 - c * x2) * y
        denominator = 1 + 2 * c * xy + c.square() * x2 * y2
        return self._project(numerator / denominator.clamp_min(1e-6))

    def _distance(self, x, y):
        c = self._curvature().to(dtype=x.dtype, device=x.device)
        sqrt_c = torch.sqrt(c)
        delta = self._mobius_add(-x, y).norm(dim=-1).clamp_min(1e-6)
        return 2.0 / sqrt_c * self._artanh((sqrt_c * delta).clamp(max=1 - 1e-5))

    def _text(self, text_features, local=False):
        offset = self.class_delta_local if local else self.class_delta
        return self.image_scale * _norm(self.text_proj(text_features)) + offset

    def _cosine_global(self, image, text):
        return self.logit_scale.exp().clamp(max=100.0) * (_norm(image) @ _norm(text).t())

    def _cosine_local(self, patches, text):
        scores = self.logit_scale.exp().clamp(max=100.0) * torch.einsum(
            "bnd,cd->bnc", _norm(patches), _norm(text)
        )
        return scores.topk(min(self.topk, scores.shape[1]), dim=1).values.mean(dim=1)

    def _hyperbolic_global(self, image, text):
        distance = self._distance(self._expmap(image)[:, None], self._expmap(text)[None])
        return -self.log_tau.exp().clamp(max=100.0) * distance

    def _hyperbolic_local(self, patches, text):
        distance = self._distance(self._expmap(patches)[:, :, None], self._expmap(text)[None, None])
        scores = -self.log_tau.exp().clamp(max=100.0) * distance
        return scores.topk(min(self.topk, scores.shape[1]), dim=1).values.mean(dim=1)

    def forward(self, cls_feature, patch_features, text_features):
        cls = self.image_scale * _norm(self.img_cls_proj(cls_feature))
        patches = self.image_scale * _norm(self.img_patch_proj(patch_features))

        text_global = self._text(text_features, local=False)
        global_score = self._cosine_global(cls, text_global)
        global_score = global_score + self.hyp_weight * self._hyperbolic_global(cls, text_global)

        text_local = self._text(text_features, local=True)
        local_score = self._cosine_local(patches, text_local)
        local_score = local_score + self.hyp_weight * self._hyperbolic_local(patches, text_local)

        logits = self.global_weight * global_score + (1.0 - self.global_weight) * local_score
        return logits
