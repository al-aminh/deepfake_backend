import os
import torch
import torch.nn.functional as F
import timm
from PIL import Image, ImageOps
from torchvision import transforms


class ImageDeepfakeDetector:
    def __init__(
        self,
        weights_path: str = "models/ffpp_c23.pth",
        model_name: str = "legacy_xception",
        use_face_crop: bool = False,
        temperature: float = 6.0,  # ✅ makes probabilities less extreme
    ):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.use_face_crop = use_face_crop
        self.temperature = float(temperature)

        # Model
        self.model = timm.create_model(model_name, pretrained=False, num_classes=2)

        # Preprocess (your original FF++ style)
        self.transform = transforms.Compose([
            transforms.Resize((299, 299)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
        ])

        # Load checkpoint
        if not os.path.exists(weights_path):
            raise FileNotFoundError(f"Checkpoint not found: {weights_path}")

        checkpoint = torch.load(weights_path, map_location=self.device)
        state_dict = checkpoint.get("state_dict", checkpoint)

        # Clean prefixes
        cleaned = {}
        for k, v in state_dict.items():
            if k.startswith("model."):
                k = k[len("model."):]
            if k.startswith("module."):
                k = k[len("module."):]
            cleaned[k] = v

        # ✅ Your checkpoint head keys (seen in your error):
        # last_linear.1.weight / last_linear.1.bias
        # Also support last_linear.0.* just in case
        if "last_linear.1.weight" in cleaned:
            cleaned["fc.weight"] = cleaned["last_linear.1.weight"]
        if "last_linear.1.bias" in cleaned:
            cleaned["fc.bias"] = cleaned["last_linear.1.bias"]

        if "fc.weight" not in cleaned and "last_linear.0.weight" in cleaned:
            cleaned["fc.weight"] = cleaned["last_linear.0.weight"]
        if "fc.bias" not in cleaned and "last_linear.0.bias" in cleaned:
            cleaned["fc.bias"] = cleaned["last_linear.0.bias"]

        missing, unexpected = self.model.load_state_dict(cleaned, strict=False)

        # Hard check: classifier head must load
        if "fc.weight" in missing or "fc.bias" in missing:
            raise RuntimeError(
                "Classifier head weights did not load -> results become meaningless.\n"
                f"Missing: {missing[:30]}\nUnexpected: {unexpected[:30]}"
            )

        self.model.to(self.device)
        self.model.eval()

    def _maybe_face_crop(self, pil_img: Image.Image) -> Image.Image:
        # Optional, off by default (you can implement later if you want)
        return pil_img

    @torch.inference_mode()
    def predict(self, image: Image.Image):
        image = ImageOps.exif_transpose(image).convert("RGB")
        image = self._maybe_face_crop(image)

        x = self.transform(image).unsqueeze(0).to(self.device)

        logits = self.model(x)[0]  # [2]

        # Raw probs (often very extreme)
        raw_probs = F.softmax(logits, dim=0)

        # ✅ Calibrated probs (temperature scaling)
        T = max(self.temperature, 1e-6)
        scaled_logits = logits / T

        # stable softmax (avoid overflow)
        scaled_logits = scaled_logits - scaled_logits.max()
        cal_probs = F.softmax(scaled_logits, dim=0)

        real_prob_raw = float(raw_probs[0].item())
        fake_prob_raw = float(raw_probs[1].item())

        real_prob_cal = float(cal_probs[0].item())
        fake_prob_cal = float(cal_probs[1].item())

        # Use calibrated probability for verdict
        fake_for_verdict = fake_prob_cal

        if fake_for_verdict >= 0.75:
            verdict = "Likely Deepfake"
        elif fake_for_verdict <= 0.25:
            verdict = "Likely Real"
        else:
            verdict = "Uncertain / Mixed"

        return {
            # ✅ keep raw (true model softmax)
            "fake_probability": round(fake_prob_raw, 6),
            "real_probability": round(real_prob_raw, 6),

            # ✅ calibrated (better display)
            "fake_probability_calibrated": round(fake_prob_cal, 6),
            "real_probability_calibrated": round(real_prob_cal, 6),

            "verdict": verdict,
            "temperature": round(T, 3),
            "logits": [float(logits[0].item()), float(logits[1].item())],
        }

    def predict_frame(self, frame_bgr):
        import cv2
        from PIL import Image

        image = Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        return self.predict(image)