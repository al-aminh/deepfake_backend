from pydantic import BaseModel

class ImageDetectionResponse(BaseModel):
    fake_probability: float
    real_probability: float
    verdict: str
    # model: str = "XceptionNet (FaceForensics++)"
