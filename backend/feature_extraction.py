"""ArtBox feature extraction — final methods from ArtBoxModels_V3.ipynb.

Scores are against the OpenBrush reference labels:

| Feature | Method                                   | OpenBrush Macro-F1 |
|---------|------------------------------------------|--------------------|
| Medium  | Linear Probe on CLIP image embeddings    | 0.604 (5-fold CV)  |
| Color   | Linear Probe on CLIP image embeddings    | 0.677 (5-fold CV)  |
| Theme   | Linear Probe on CLIP image embeddings    | 0.838 (5-fold CV)  |
| Style   | Linear Probe on CLIP image embeddings    | 0.797 (5-fold CV)  |

CLIP zero-shot (V1 prompts) scored 0.485 for Medium and 0.571 for Color. The
Medium reference has only 17 Acrylic and 16 Pastel paintings, so those two
classes stay the least reliable.

Pastel rule (added in the web app, not in the notebook): when CLIP zero-shot is at
least PASTEL_MIN_CONFIDENCE sure that the medium is Pastel, Pastel replaces the
probe's medium. The 0.604 above was measured WITHOUT this rule.

EfficientNet-B0 is not used: it scored 0.98 on the Roboflow test set but only
0.44 accuracy on OpenBrush paintings.

The image embedding is computed exactly as in the notebook (one view,
visual_projection of the pooled vision output, L2-normalised), so the Linear
Probe weights exported from the notebook apply unchanged.

The probe weights live in backend/models/<feature>_probe.json, one file per
feature (exported by the last cell of the notebook).
If a file is missing, that feature falls back to CLIP zero-shot with the V1
prompts, and the API reports which source was used.
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageFile

ImageFile.LOAD_TRUNCATED_IMAGES = True

CLIP_NAME = "openai/clip-vit-large-patch14"
FEATURE_EXTRACTION_VERSION = "v3-pastel-rule"
PASTEL_MIN_CONFIDENCE = 0.90  # chosen from two pastel artworks; not tuned on the reference set
MODELS_DIR = Path(__file__).resolve().parent / "models"

# ---- V1 prompts, copied from the notebook. Used when a probe file is missing, and by the Pastel rule ----
MEDIUM_PROMPTS = {
    "Oil": ["an oil painting", "a painting made with oil paint on canvas, visible thick brushstrokes",
            "a classical oil on canvas artwork"],
    "Acrylic": ["an acrylic painting", "a painting made with acrylic paint, flat bright opaque colors",
                "a modern acrylic on canvas artwork"],
    "Watercolor": ["a watercolor painting", "a painting made with transparent watercolor washes on paper",
                   "a soft watercolour artwork with bleeding colors"],
    "Pastel": ["a pastel drawing", "an artwork made with soft pastels or chalk pastels on paper",
               "a chalky pastel artwork with visible paper texture"],
}
COLOR_PROMPTS = {
    "Warm": ["a painting dominated by warm colors like red, orange and yellow",
             "an artwork with a warm color palette of reds, oranges and golden tones",
             "a warm-toned painting"],
    "Cool": ["a painting dominated by cool colors like blue, green and purple",
             "an artwork with a cool color palette of blues, greens and violets",
             "a cool-toned painting"],
    "Neutral": ["a painting with a neutral color palette of grey, beige, brown, black and white",
                "a muted, desaturated or monochrome artwork",
                "a neutral-toned painting in earth tones and greys"],
}
THEME_PROMPTS = {
    "Heritage": ["a painting of a historical, religious or mythological scene",
                 "an artwork depicting cultural heritage, ancient traditions, saints, gods or historical events",
                 "a classical history painting of a biblical, mythological or battle scene"],
    "Nature": ["a landscape painting of nature with trees, mountains, fields, sea or sky",
               "a painting of flowers, plants or animals in nature",
               "a seascape or countryside scene without buildings"],
    "People": ["a portrait painting of a person",
               "a painting focused on the face and figure of a man or a woman",
               "a portrait or figure study of one or more people"],
    "Architecture": ["a painting of buildings and architecture",
                     "a cityscape with streets, houses, towers and bridges",
                     "a painting of a church, a palace or a city view"],
    "Daily Life": ["a painting of everyday life, ordinary people working, eating or relaxing",
                   "a still life painting of everyday objects, fruit or flowers in a vase on a table",
                   "a genre painting of a domestic, market or street scene"],
}
STYLE_PROMPTS = {
    "Realism": ["a realistic painting with accurate, detailed, lifelike representation",
                "a classical academic painting with precise drawing, smooth shading and perspective",
                "a representational old master style painting"],
    "Abstract": ["an abstract painting with non-representational shapes and colors",
                 "an abstract artwork made of geometric forms, color fields or gestural marks",
                 "a cubist or minimalist abstract composition"],
    "Impressionism": ["an impressionist painting with loose visible brushstrokes and natural light",
                      "a painting in the style of impressionism or post-impressionism with short dabs of color",
                      "a pointillist or impressionist artwork capturing light and atmosphere outdoors"],
    "Expressionism": ["an expressionist painting with distorted forms and intense emotional colors",
                      "a painting in the style of expressionism or fauvism with bold, unnatural colors",
                      "a stylized, exaggerated, emotional artwork with simplified figures"],
}
PROMPT_SETS = {"medium": MEDIUM_PROMPTS, "theme": THEME_PROMPTS, "color": COLOR_PROMPTS, "style": STYLE_PROMPTS}
FEATURES = ["medium", "theme", "color", "style"]


def hsv_color_diagnostic(path: str | Path) -> tuple[str, float]:
    """The notebook's HSV baseline. Shown as a cross-check only; the probe's color is used for grouping."""
    with Image.open(path) as source:
        im = source.convert("RGB")
        im.thumbnail((256, 256))
        hsv = np.asarray(im.convert("HSV"), dtype=np.float32) / 255.0
    h, s, v = hsv[..., 0] * 360.0, hsv[..., 1], hsv[..., 2]
    chromatic = (s > 0.40) & (v > 0.20)
    fraction = float(chromatic.mean())
    if fraction < 0.30:
        return "Neutral", fraction
    w = s * v
    warm = chromatic & ((h < 70.0) | (h >= 330.0))
    cool = chromatic & (h >= 90.0) & (h < 300.0)
    return ("Warm" if float((w * warm).sum()) >= float((w * cool).sum()) else "Cool"), fraction


class LinearProbe:
    """Logistic Regression exported from scikit-learn as JSON; prediction needs numpy only."""

    def __init__(self, path: Path):
        data = json.loads(path.read_text(encoding="utf-8"))
        self.classes = list(data["classes"])
        self.coef = np.asarray(data["coef"], dtype=np.float32)            # (n_classes, 768)
        self.intercept = np.asarray(data["intercept"], dtype=np.float32)  # (n_classes,)
        self.embedding_dim = int(data.get("embedding_dim", self.coef.shape[1]))

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        z = X @ self.coef.T + self.intercept
        z -= z.max(axis=1, keepdims=True)
        e = np.exp(z)
        return e / e.sum(axis=1, keepdims=True)


def apply_pastel_rule(item: dict, zero_shot: dict[str, float]) -> None:
    """Switch the medium to Pastel when zero-shot is very sure; the probe's label becomes the alternative."""
    score = zero_shot["Pastel"]
    if item["medium"] == "Pastel" or score < PASTEL_MIN_CONFIDENCE:
        return
    item["medium_alternative"] = item["medium"]
    item["medium_alternative_confidence"] = item["medium_confidence"]
    item["medium"] = "Pastel"
    item["medium_confidence"] = round(float(score), 4)


def _as_tensor(output):
    if torch.is_tensor(output):
        return output
    for key in ("image_embeds", "text_embeds", "pooler_output"):
        value = getattr(output, key, None)
        if value is not None:
            return value
    raise TypeError(type(output))


class CLIPFeatureExtractor:
    def __init__(self, model_name: str = CLIP_NAME):
        try:
            from transformers import CLIPModel, CLIPProcessor
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError("The transformers package is missing. Run run_windows.bat or install backend/requirements.txt.") from exc

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.model = CLIPModel.from_pretrained(model_name, torch_dtype=dtype).to(self.device).eval()
        self.processor = CLIPProcessor.from_pretrained(model_name)

        self.probes: dict[str, LinearProbe] = {}
        for feature in FEATURES:
            path = MODELS_DIR / f"{feature}_probe.json"
            if path.exists():
                probe = LinearProbe(path)
                if probe.embedding_dim == self.model.config.projection_dim:
                    self.probes[feature] = probe
        self.sources = {
            f: "Linear Probe" if f in self.probes else "CLIP zero-shot (V1 prompts, probe file missing)"
            for f in FEATURES
        }
        self.text_features = {k: self._encode_prompt_set(v) for k, v in PROMPT_SETS.items()}

    @torch.inference_mode()
    def _encode_prompt_set(self, prompt_dict: dict[str, list[str]]) -> torch.Tensor:
        vectors = []
        for prompts in prompt_dict.values():
            tokens = self.processor(text=prompts, return_tensors="pt", padding=True).to(self.device)
            out = self.model.text_model(input_ids=tokens["input_ids"], attention_mask=tokens["attention_mask"])
            e = self.model.text_projection(_as_tensor(out)).float()
            e = F.normalize(e, dim=-1).mean(dim=0)
            vectors.append(F.normalize(e, dim=0).cpu())
        return torch.stack(vectors)

    @torch.inference_mode()
    def _embed(self, images: list[Image.Image]) -> torch.Tensor:
        x = self.processor(images=images, return_tensors="pt")["pixel_values"].to(self.device, self.model.dtype)
        e = self.model.visual_projection(_as_tensor(self.model.vision_model(pixel_values=x))).float()
        return F.normalize(e, dim=-1).cpu()

    def _zero_shot(self, feature: str, emb_row: torch.Tensor) -> np.ndarray:
        return (100.0 * emb_row @ self.text_features[feature].T).softmax(dim=1)[0].numpy()

    def predict_paths(self, paths: Iterable[str | Path], batch_size: int = 16) -> list[dict]:
        paths = [Path(p) for p in paths]
        output: list[dict] = []
        for start in range(0, len(paths), batch_size):
            batch = paths[start:start + batch_size]
            images = []
            for p in batch:
                with Image.open(p) as src:
                    images.append(src.convert("RGB"))
            emb = self._embed(images)
            for im in images:
                im.close()
            X = emb.numpy()
            for row_idx, path in enumerate(batch):
                item: dict = {}
                for feature in FEATURES:
                    if feature in self.probes:
                        probe = self.probes[feature]
                        probs = probe.predict_proba(X[row_idx:row_idx + 1])[0]
                        labels = probe.classes
                    else:
                        probs = self._zero_shot(feature, emb[row_idx:row_idx + 1])
                        labels = list(PROMPT_SETS[feature].keys())
                    order = np.argsort(-probs)
                    item[feature] = labels[int(order[0])]
                    item[f"{feature}_confidence"] = round(float(probs[order[0]]), 4)
                    item[f"{feature}_alternative"] = labels[int(order[1])]
                    item[f"{feature}_alternative_confidence"] = round(float(probs[order[1]]), 4)
                if "medium" in self.probes:
                    scores = self._zero_shot("medium", emb[row_idx:row_idx + 1])
                    apply_pastel_rule(item, dict(zip(MEDIUM_PROMPTS, scores)))
                hsv_label, fraction = hsv_color_diagnostic(path)
                item["color_hsv_diagnostic"] = hsv_label
                item["color_hsv_chromatic_fraction"] = round(fraction, 4)
                item["color_methods_agree"] = bool(item["color"] == hsv_label)
                item["feature_extraction_version"] = FEATURE_EXTRACTION_VERSION
                output.append(item)
        return output


@lru_cache(maxsize=1)
def get_extractor() -> CLIPFeatureExtractor:
    """Load CLIP and the probes once per server process."""
    return CLIPFeatureExtractor()


def probe_files_status() -> dict[str, bool]:
    return {f: (MODELS_DIR / f"{f}_probe.json").exists() for f in FEATURES}
