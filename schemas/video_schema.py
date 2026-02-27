from pydantic import BaseModel

class VideoDetectionResponse(BaseModel):
    fake_probability: float
    verdict: str
    frames_analyzed: int
