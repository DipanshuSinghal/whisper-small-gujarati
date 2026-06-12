import codecs
from fastapi import FastAPI, UploadFile, File, HTTPException
import librosa
import shutil
import os
import torch
from transformers import WhisperForConditionalGeneration, WhisperProcessor

app = FastAPI(title="Gujarati ASR System API")

# 1. FIXED: Load via explicit Model and Processor classes instead of pipeline
MODEL_PATH = "./checkpoint-1000"  

print("Loading fine-tuned model weights and processor blueprint...")
model = WhisperForConditionalGeneration.from_pretrained(MODEL_PATH)
processor = WhisperProcessor.from_pretrained("openai/whisper-small")

# Move model to GPU if available
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)
print(f"Backend Engine successfully loaded on: {device}")

@app.post("/transcribe")
async def transcribe_audio(file: UploadFile = File(...)):
    # Validate file extension
    file_extension = os.path.splitext(file.filename)[1].lower()
    if file_extension not in [".mp3", ".wav", ".raw", ".ogg", ".m4a"]:
        raise HTTPException(status_code=400, detail="Unsupported audio format")

    # Save the uploaded file temporarily
    temp_file = f"temp_{file.filename}"
    with open(temp_file, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    try:
        # Audio Normalization Block (Crucial Engineering Step)
        audio_array, sampling_rate = librosa.load(temp_file, sr=16000, mono=True)

        # Generate structural features from raw audio array
        input_features = processor(audio_array, sampling_rate=16000, return_tensors="pt").input_features.to(device)

        # Run model generation with language tokens forced to Gujarati
        with torch.no_grad():
            predicted_ids = model.generate(
                input_features, 
                language="gujarati", 
                task="transcribe"
            )
        
        # Decode token matrices back into text strings
        transcription = processor.batch_decode(predicted_ids, skip_special_tokens=True)[0]
        
        return {"filename": file.filename, "transcription": transcription}

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Processing error: {str(e)}")
    
    finally:
        # Clean up the server file system
        if os.path.exists(temp_file):
            os.remove(temp_file)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)