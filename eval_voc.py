#!/usr/bin/env python3
"""Evaluate the released HHMV checkpoint on the VOC-LT test split."""

import argparse
import json
import pickle
from pathlib import Path

import clip
import numpy as np
import torch
from PIL import Image
from sklearn.metrics import average_precision_score
from torch.utils.data import DataLoader, Dataset

from model import CLIPTokenEncoder, HHMVInference, _norm


class VOCLTTest(Dataset):
    def __init__(self, data_dir, transform):
        self.root = Path(data_dir) / "voc"
        self.transform = transform
        labels = [line.strip() for line in (self.root / "voc_labels.txt").read_text().splitlines() if line.strip()]
        self.class_names = [" ".join(line.split()[:-1]) for line in labels]
        self.samples = []
        for line in (self.root / "voc_lt_test.txt").read_text().splitlines():
            fields = line.strip().split()
            if not fields:
                continue
            target = torch.zeros(len(self.class_names), dtype=torch.float32)
            for field in fields[1:]:
                target[int(field)] = 1.0
            self.samples.append((self.root / fields[0], target))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, target = self.samples[index]
        image = self.transform(Image.open(path).convert("RGB"))
        return image, target


def grouped_map(probabilities, labels, frequency_file):
    ap = average_precision_score(labels, probabilities, average=None) * 100.0
    frequency = np.asarray(pickle.load(open(frequency_file, "rb"))["class_freq"])

    def mean(mask):
        return float(ap[mask].mean())

    return {
        "total_mAP": float(ap.mean()),
        "head": mean(frequency >= 100),
        "medium": mean((frequency >= 20) & (frequency < 100)),
        "tail": mean(frequency < 20),
    }


@torch.no_grad()
def evaluate(args):
    device = torch.device(args.device)
    clip_model, preprocess = clip.load(args.pretrained, device=device, jit=False)
    clip_model.eval()
    encoder = CLIPTokenEncoder(clip_model).to(device).eval()

    dataset = VOCLTTest(args.data_dir, preprocess)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
    )

    prompts = [f'a photo of a {name.replace("_", " ")}' for name in dataset.class_names]
    tokens = torch.cat([clip.tokenize(prompt) for prompt in prompts]).to(device)
    text_features = encoder.encode_text(tokens)

    model = HHMVInference(text_features.shape[1], len(dataset.class_names), topk=8).to(device)
    state = torch.load(args.checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(state, strict=True)
    model.eval()

    probabilities, labels = [], []
    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        cls_feature, patch_features = encoder.encode_image(images)
        logits = model(cls_feature, patch_features, text_features)
        learned_probability = torch.sigmoid(logits)
        zero_shot_logits = (_norm(cls_feature) @ _norm(text_features).t()) / 0.01
        probability = 0.7 * learned_probability + 0.3 * torch.softmax(zero_shot_logits, dim=-1)
        probabilities.append(probability.cpu().numpy())
        labels.append(targets.numpy())

    return grouped_map(
        np.concatenate(probabilities),
        np.concatenate(labels),
        Path(args.data_dir) / "voc" / "class_freq.pkl",
    )


def main():
    parser = argparse.ArgumentParser(description="VOC-LT evaluation")
    parser.add_argument("--data-dir", default="/root/autodl-tmp/data")
    parser.add_argument("--pretrained", default="/root/autodl-tmp/pretrained/ViT-B-16.pt")
    parser.add_argument("--checkpoint", default="checkpoints/voc_model.pt")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output-json", default="outputs/voc_metrics.json")
    args = parser.parse_args()

    result = evaluate(args)
    print(json.dumps(result, ensure_ascii=False))
    output = Path(args.output_json)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
