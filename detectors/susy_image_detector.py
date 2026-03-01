from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import torch
from PIL import Image
from torchvision import transforms
from huggingface_hub import hf_hub_download


@dataclass
class SuSyResult:
    fake_probability: float
    real_probability: float
    verdict: str
    top_label: str
    scores: Dict[str, float]
    patches_used: int


class SuSyImageDetector:
    """
    SuSy TorchScript loader.

    - Downloads SuSy.pt from Hugging Face and loads via torch.jit.load()
    - Expects 224x224 patches in [0..1] range (PILToTensor / 255)
    - Returns averaged probability across selected patches
    """

    # Class order from official SuSy repo
    CLASSES = [
        "authentic",
        "dalle-3-images",
        "diffusiondb",
        "midjourney-images",
        "midjourney_tti",
        "realisticSDXL",
    ]

    def __init__(self, device: str | None = None, top_k_patches: int = 7):
        """
        top_k_patches: total patches used.
        - We always include 5 (center + 4 corners)
        - Remaining are chosen by contrast score
        """
        self.device = torch.device(device) if device else torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.top_k_patches = int(max(5, top_k_patches))  # must be >= 5

        model_path = hf_hub_download(
            repo_id="HPAI-BSC/SuSy",
            filename="SuSy.pt",
        )

        self.model = torch.jit.load(model_path, map_location=self.device)
        self.model.eval()

        self.to_tensor = transforms.PILToTensor()

    def _patch_contrast_score(self, patch: Image.Image) -> float:
        """Fast proxy for contrast: grayscale std."""
        g = patch.convert("L")
        arr = np.asarray(g, dtype=np.float32)
        return float(arr.std())

    def _center_crop_224(self, patch240: Image.Image) -> Image.Image:
        return patch240.crop((8, 8, 232, 232))

    def _extract_patches(self, image: Image.Image) -> List[Image.Image]:
        image = image.convert("RGB")
        w, h = image.size

        patch_size = 240
        if w < patch_size or h < patch_size:
            resized = image.resize((patch_size, patch_size))
            return [self._center_crop_224(resized)]

        def crop240(x: int, y: int) -> Image.Image:
            x = max(0, min(x, w - patch_size))
            y = max(0, min(y, h - patch_size))
            return image.crop((x, y, x + patch_size, y + patch_size))

        # 1) Always include center + 4 corners
        patches: List[Image.Image] = [
            crop240((w - patch_size) // 2, (h - patch_size) // 2),  # center
            crop240(0, 0),                                           # top-left
            crop240(w - patch_size, 0),                              # top-right
            crop240(0, h - patch_size),                              # bottom-left
            crop240(w - patch_size, h - patch_size),                 # bottom-right
        ]

        # 2) Add contrast-ranked patches from a coarse grid
        stride = patch_size
        candidates: List[Tuple[float, Image.Image]] = []

        for yy in range(0, h - patch_size + 1, stride):
            for xx in range(0, w - patch_size + 1, stride):
                p = image.crop((xx, yy, xx + patch_size, yy + patch_size))
                candidates.append((self._patch_contrast_score(p), p))

        candidates.sort(key=lambda t: t[0], reverse=True)

        # fill up to top_k_patches
        need = max(0, self.top_k_patches - len(patches))
        for _, p in candidates[:need]:
            patches.append(p)

        return [self._center_crop_224(p) for p in patches]

    @torch.inference_mode()
    def predict(self, image: Image.Image) -> SuSyResult:
        patches = self._extract_patches(image)
        n = len(patches)

        batch = torch.stack(
            [(self.to_tensor(p).float() / 255.0) for p in patches],
            dim=0
        ).to(self.device)

        preds = self.model(batch)  # [n, 6] probabilities
        preds = preds.detach().float().cpu().numpy()

        mean_probs = preds.mean(axis=0)
        mean_probs = np.clip(mean_probs, 0.0, 1.0)

        scores = {cls: float(mean_probs[i]) for i, cls in enumerate(self.CLASSES)}

        real_prob = float(scores.get("authentic", 0.0))
        fake_prob = float(sum(v for k, v in scores.items() if k != "authentic"))

        # strongest synthetic class
        top_syn = max((v for k, v in scores.items() if k != "authentic"), default=0.0)

        # top label = strongest synthetic label
        syn_items = [(k, v) for k, v in scores.items() if k != "authentic"]
        top_label = max(syn_items, key=lambda kv: kv[1])[0] if syn_items else "unknown"

        # ✅ Conservative verdict to reduce false positives
        if fake_prob >= 0.80 and top_syn >= 0.60:
            verdict = "Likely AI-generated"
        elif fake_prob <= 0.20:
            verdict = "Likely Real"
        else:
            verdict = "Uncertain / Mixed"

        return SuSyResult(
            fake_probability=round(fake_prob, 4),
            real_probability=round(real_prob, 4),
            verdict=verdict,
            top_label=top_label,
            scores={k: round(v, 6) for k, v in scores.items()},
            patches_used=n,
        )