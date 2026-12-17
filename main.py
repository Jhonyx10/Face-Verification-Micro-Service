from fastapi import FastAPI, File, Form, UploadFile, HTTPException, Header
import face_recognition
import numpy as np
from PIL import Image, ImageOps
import io
import logging
import math
import os

app = FastAPI()
logging.basicConfig(level=logging.INFO)
log = logging.getLogger("face")

# Set FACE_API_KEY in the container environment, or paste the key here.
API_KEY = os.environ.get("FACE_API_KEY", "")

# QUALITY_ENFORCE=0 -> only log the metrics (use this first, to calibrate)
# QUALITY_ENFORCE=1 -> reject bad photos, but only when the request has strict=true
QUALITY_ENFORCE = os.environ.get("QUALITY_ENFORCE", "0") == "1"

# Starting values, not tested on your photos. Tune them from the logged metrics.
MIN_FACE_RATIO = 0.25    # face width / image width
MIN_BRIGHTNESS = 70      # mean gray level of the face (0-255)
MAX_BRIGHTNESS = 210
MIN_FACE_TO_BG = 0.60    # face brightness / whole-image brightness; lower = backlit
MIN_SHARPNESS = 60.0     # Laplacian variance of a 160x160 face crop
MAX_ROLL_DEG = 15        # head tilt
MAX_YAW = 0.30           # nose offset from eye midpoint / eye distance


def sharpness(gray_crop: np.ndarray) -> float:
    img = Image.fromarray(gray_crop.astype(np.uint8)).resize((160, 160))
    a = np.asarray(img, dtype=np.float32)
    lap = (-4 * a[1:-1, 1:-1] + a[:-2, 1:-1] + a[2:, 1:-1]
           + a[1:-1, :-2] + a[1:-1, 2:])
    return float(lap.var())


def measure_quality(image_np, loc):
    """Return (metrics dict, first problem message or None)."""
    top, right, bottom, left = loc
    h, w = image_np.shape[:2]
    gray = np.asarray(Image.fromarray(image_np).convert("L"), dtype=np.float32)
    crop = gray[max(top, 0):min(bottom, h), max(left, 0):min(right, w)]

    face_ratio = (right - left) / w
    face_mean = float(crop.mean())
    bg_ratio = face_mean / max(float(gray.mean()), 1.0)
    sharp = sharpness(crop)

    roll = yaw = pitch_ratio = None
    landmarks = face_recognition.face_landmarks(image_np, [loc])
    if landmarks:
        lm = landmarks[0]
        le = np.mean(lm["left_eye"], axis=0)
        re = np.mean(lm["right_eye"], axis=0)
        a, b = sorted([le, re], key=lambda p: p[0])
        eye_dist = max(float(np.linalg.norm(b - a)), 1.0)
        roll = abs(math.degrees(math.atan2(b[1] - a[1], b[0] - a[0])))
        nose = np.mean(lm["nose_tip"], axis=0)
        mid = (a + b) / 2
        yaw = abs(float(nose[0] - mid[0])) / eye_dist
        pitch_ratio = float(nose[1] - mid[1]) / eye_dist  # logged only, not enforced

    metrics = dict(
        face_ratio=round(face_ratio, 3),
        brightness=round(face_mean, 1),
        face_to_bg=round(bg_ratio, 2),
        sharpness=round(sharp, 1),
        roll=None if roll is None else round(roll, 1),
        yaw=None if yaw is None else round(yaw, 2),
        pitch_ratio=None if pitch_ratio is None else round(pitch_ratio, 2),
    )

    problem = None
    if face_ratio < MIN_FACE_RATIO:
        problem = "Your face is too small in the photo. Move closer so your face fills the frame."
    elif face_mean < MIN_BRIGHTNESS:
        problem = "The photo is too dark. Face a light source and try again."
    elif face_mean > MAX_BRIGHTNESS:
        problem = "The photo is too bright or washed out. Avoid direct light on your face."
    elif bg_ratio < MIN_FACE_TO_BG:
        problem = "Strong light is behind you. Face the light instead of a window or the sun."
    elif sharp < MIN_SHARPNESS:
        problem = "The photo is blurry. Hold the phone steady and try again."
    elif (roll is not None and roll > MAX_ROLL_DEG) or (yaw is not None and yaw > MAX_YAW):
        problem = "Look straight at the camera with your head level."

    return metrics, problem


@app.post("/extract-embedding/")
async def extract_embedding(
    image: UploadFile = File(...),
    strict: bool = Form(False),
    x_api_key: str = Header(None),
):
    if not API_KEY:
        raise HTTPException(status_code=500, detail="Server API key is not configured.")
    if x_api_key != API_KEY:
        raise HTTPException(status_code=401, detail="Unauthorized")

    try:
        contents = await image.read()

        # exif_transpose applies the phone's rotation flag, so the face isn't sideways
        pil_image = ImageOps.exif_transpose(Image.open(io.BytesIO(contents))).convert("RGB")

        # Mobile phones take 4K photos; HOG detection on those is very slow.
        pil_image.thumbnail((800, 800))
        image_np = np.array(pil_image)

        face_locations = face_recognition.face_locations(image_np)

        if len(face_locations) == 0:
            raise HTTPException(status_code=400, detail="No face detected in the image.")
        if len(face_locations) > 1:
            raise HTTPException(status_code=400, detail="Multiple faces detected.")

        metrics, problem = measure_quality(image_np, face_locations[0])
        log.info("face quality strict=%s problem=%s metrics=%s", strict, problem, metrics)

        if problem and strict and QUALITY_ENFORCE:
            raise HTTPException(status_code=400, detail=problem)

        encoding = face_recognition.face_encodings(
            image_np, face_locations, num_jitters=5
        )[0]
        return {"embedding": encoding.tolist(), "quality": metrics}

    except HTTPException:
        raise
    except Exception as e:
        log.exception("embedding failed")
        raise HTTPException(status_code=500, detail=str(e))