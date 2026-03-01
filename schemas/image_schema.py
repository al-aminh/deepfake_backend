from pydantic import BaseModel
from typing import Dict

class ImageDetectionResponse(BaseModel):
    fake_probability: float
    real_probability: float
    verdict: str
    top_label: str
    scores: Dict[str, float]
    patches_used: int