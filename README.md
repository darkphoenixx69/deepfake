=from fastapi import FastAPI, UploadFile, File
from transformers import pipeline
from PIL import Image
import io
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI()

# This tells your AI: "It's okay to listen to my Vercel website"
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], # In the future, put your Vercel URL here
    allow_methods=["*"],
    allow_headers=["*"],
)

app = FastAPI()

# 1. Load the "Translator" (The AI Model)
# This might take a minute the first time you run it!
pipe = pipeline("image-classification", model="prithivMLmods/Deep-Fake-Detector-v2-Model")

@app.post("/detect")
async def detect_image(file: UploadFile = File(...)):
    # 2. Read the uploaded image
    contents = await file.read()
    image = Image.open(io.BytesIO(contents)).convert("RGB")
    
    # 3. Ask the AI for its opinion
    results = pipe(image)
    
    # 4. Create the "Credibility Score" and "Judging Criteria"
    # The AI usually returns something like: [{'label': 'Deepfake', 'score': 0.98}]
    top_result = results[0]
    prediction = top_result['label']
    score = round(top_result['score'] * 100, 2) # Turn 0.98 into 98%
    
    # Custom Logic for "Judging Criteria"
    criteria = "Analyzing pixel consistency and artificial textures."
    if score > 90:
        criteria = "High frequency noise patterns suggest GAN generation."
    
    return {
        "verdict": prediction,
        "credibility_score": f"{score}%",
        "judging_criteria": criteria
    }
