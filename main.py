import os
from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
import io

# Text detection imports
from detectors.text_detector import TextAIDetector
from schemas.text_schema import TextDetectionRequest, TextDetectionResponse

# Image detection imports
from detectors.image_detector import ImageDeepfakeDetector
from schemas.image_schema import ImageDetectionResponse

# Video detection imports
from detectors.video_detector import VideoDeepfakeDetector
from schemas.video_schema import VideoDetectionResponse
import tempfile
import shutil

# Audio detection imports (if needed in the future)
from detectors.audio_detector import AudioDeepfakeDetector
from schemas.audio_schema import AudioDetectionResponse


app = FastAPI(
    title="AI Deepfake Detection API",
    description="Text, Image, Audio, Video Deepfake Detection System",
    version="1.0"
)

# -------------------- CORS --------------------
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3005",
        "http://127.0.0.1:3005",
        "http://localhost:8000",
        "http://127.0.0.1:8000",
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:8080",
        "http://127.0.0.1:8080",
        "*"
    ],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# -------------------- LOAD MODELS ONCE --------------------
text_detector = TextAIDetector()
image_detector = ImageDeepfakeDetector()
video_detector = VideoDeepfakeDetector()
audio_detector = AudioDeepfakeDetector()


# -------------------- TEXT DETECTION --------------------
@app.post("/detect/text", response_model=TextDetectionResponse)
def detect_ai_text(request: TextDetectionRequest):
    if len(request.text.strip()) < 20:
        raise HTTPException(
            status_code=400,
            detail="Text too short for reliable detection"
        )

    result = text_detector.predict(request.text)
    return result

# -------------------- IMAGE DETECTION --------------------
@app.post("/detect/image", response_model=ImageDetectionResponse)
async def detect_image(file: UploadFile = File(...)):
    if not file.content_type.startswith("image/"):
        raise HTTPException(
            status_code=400,
            detail="Invalid file type. Please upload an image."
        )

    try:
        contents = await file.read()
        image = Image.open(io.BytesIO(contents))
    except Exception:
        raise HTTPException(
            status_code=400,
            detail="Could not read image file"
        )

    result = image_detector.predict(image)
    return result

# -------------------- VIDEO DETECTION --------------------
@app.post("/detect/video", response_model=VideoDetectionResponse)
async def detect_video(file: UploadFile = File(...)):
    if not file.content_type.startswith("video/"):
        raise HTTPException(status_code=400, detail="Invalid video file")

    temp_dir = tempfile.mkdtemp()
    video_path = os.path.join(temp_dir, file.filename)

    with open(video_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    try:
        result = video_detector.predict(video_path)
    finally:
        shutil.rmtree(temp_dir)

    return result


@app.post("/detect/audio", response_model=AudioDetectionResponse)
async def detect_audio(file: UploadFile = File(...)):

    # Just check filename exists
    if not file.filename:
        raise HTTPException(status_code=400, detail="No file uploaded")

    temp_dir = tempfile.mkdtemp()
    audio_path = os.path.join(temp_dir, file.filename)

    try:
        # Save uploaded file
        with open(audio_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        # Try loading with librosa (supports mp3, wav, flac, etc.)
        result = audio_detector.predict(audio_path)

    except Exception as e:
        shutil.rmtree(temp_dir)
        raise HTTPException(status_code=400, detail="Invalid or corrupted audio file")

    finally:
        if os.path.exists(temp_dir):
            shutil.rmtree(temp_dir)

    return result


# -------------------- ROOT CHECK --------------------
@app.get("/")
def root():
    return {
        "message": "AI Deepfake Detection API is running",
        "status": "OK"
    }