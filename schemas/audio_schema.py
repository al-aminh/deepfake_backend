from pydantic import BaseModel

class AudioDetectionResponse(BaseModel):
    fake_probability: float
    verdict: str