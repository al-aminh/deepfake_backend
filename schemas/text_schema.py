from pydantic import BaseModel

class TextDetectionRequest(BaseModel):
    text: str

class TextDetectionResponse(BaseModel):
    ai_probability: float
    human_probability: float
    verdict: str
