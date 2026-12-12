import numpy as np
from PIL import Image
from .objects import normalize_inverse_depth

class Encoder:
    def __init__(self, model_dir, mode, config):
        import torch
        from transformers import AutoModel, AutoModelForDepthEstimation

        torch.set_num_threads(config["threads"])
        self.mode = mode
        self.torch = torch
        self.device = config["device"]
        self.input_hw = config["input_hw"]
        if min(self.input_hw) < 14 or any(size % 14 for size in self.input_hw):
            raise ValueError("Encoder input dimensions must be positive multiples of 14")
        if self.device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA configuration requested but CUDA is unavailable")
        model_class = AutoModelForDepthEstimation if mode == "depth" else AutoModel
        self.model = model_class.from_pretrained(model_dir, local_files_only=True).eval().to(self.device)
        self.model.requires_grad_(False)
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=self.device)[None, :, None, None]
        self.std = torch.tensor([0.229, 0.224, 0.225], device=self.device)[None, :, None, None]

    def encode(self, rgb):
        torch = self.torch
        height, width = self.input_hw
        image = Image.fromarray(rgb).resize((width, height), Image.Resampling.BICUBIC)
        pixels = torch.from_numpy(np.array(image)).permute(2, 0, 1).to(self.device)[None].float() / 255
        with torch.inference_mode():
            pixels = (pixels - self.mean) / self.std
            if self.mode == "depth":
                prediction = self.model(pixels, output_hidden_states=True)
                features = prediction.hidden_states[-1][:, 1:]
                features = torch.nn.functional.layer_norm(features, (features.shape[-1],))
                original = torch.nn.functional.interpolate(
                    prediction.predicted_depth[:, None], size=rgb.shape[:2], mode="bilinear", align_corners=False
                )[0, 0].cpu().numpy()
                relative = normalize_inverse_depth(original)
                depth_grid = prediction.predicted_depth[0].cpu().numpy()
                global_vector = features.mean(dim=1)[0].cpu().numpy()
            else:
                prediction = self.model(pixels)
                features = prediction.last_hidden_state[:, 1:]
                global_vector = prediction.last_hidden_state[0, 0].cpu().numpy()
                relative, depth_grid = None, None
        patches = features[0].reshape(height // 14, width // 14, -1).cpu().numpy()
        return relative, patches, global_vector, depth_grid


def pool_masks(patches, masks):
    if not masks:
        return np.empty((0, patches.shape[-1]), dtype=np.float32)
    height, width = patches.shape[:2]
    pooled = []
    for mask in masks:
        # Pixel-area assignment in the same normalized coordinate system as the resize.
        y, x = np.nonzero(mask)
        y_patch = np.minimum((2 * y + 1) * height // (2 * mask.shape[0]), height - 1)
        x_patch = np.minimum((2 * x + 1) * width // (2 * mask.shape[1]), width - 1)
        weights = np.bincount(y_patch * width + x_patch, minlength=height * width)
        pooled.append(weights @ patches.reshape(height * width, -1) / weights.sum())
    return np.asarray(pooled, dtype=np.float32)
