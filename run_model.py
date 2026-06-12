import os
import torch
import librosa
import evaluate
from datasets import load_dataset
from transformers import WhisperForConditionalGeneration, WhisperProcessor

# 1. Define the local path pointing to your extracted weights
MODEL_PATH =  "./checkpoint-1000"

print("Loading local fine-tuned Whisper model... (This may take a moment)")
device = "cuda" if torch.cuda.is_available() else "cpu"
# Keep loading your custom fine-tuned weights locally
model = WhisperForConditionalGeneration.from_pretrained(MODEL_PATH).to(device)

# Load the matching processor configuration directly from the official repository
processor = WhisperProcessor.from_pretrained("openai/whisper-small")
print(f"Model successfully loaded on target hardware: {device.upper()}\n")


def calculate_test_wer():
    """Downloads the evaluation split and computes the system's overall Word Error Rate."""
    print("Loading Gujarati FLEURS test split...")
    test_dataset = load_dataset("google/fleurs", "gu_in", split="test")
    wer_metric = evaluate.load("wer")
    
    predictions = []
    references = []
    
    print("Computing Word Error Rate on 20 test samples...")
    # Using a small slice (20) for rapid local CPU execution
    for sample in test_dataset.select(range(20)):
        audio_array = sample["audio"]["array"]
        input_features = processor(audio_array, sampling_rate=16000, return_tensors="pt").input_features.to(device)
        
        with torch.no_grad():
            predicted_ids = model.generate(input_features, generate_kwargs={"language": "gujarati", "task": "transcribe"})
        
        transcription = processor.batch_decode(predicted_ids, skip_special_tokens=True)[0]
        predictions.append(transcription)
        references.append(sample["transcription"])
        
    final_wer = wer_metric.compute(predictions=predictions, references=references)
    print(f"\n======== ENGINEERING METRICS ========")
    print(f"System Test Word Error Rate (WER): {final_wer * 100:.2f}%")
    print(f"=====================================\n")


def transcribe_custom_audio(audio_file_path):
    """Processes any custom user voice message file and prints its text output."""
    if not os.path.exists(audio_file_path):
        print(f"Error: Target audio file '{audio_file_path}' not found.")
        return

    print(f"Processing and resampling '{audio_file_path}' via Librosa...")
    # Standardize audio matrix down to 16kHz mono format for Whisper compatibility
    audio_array, sampling_rate = librosa.load(audio_file_path, sr=16000, mono=True)
    
    input_features = processor(audio_array, sampling_rate=16000, return_tensors="pt").input_features.to(device)
    
    print("Decoding audio features into Gujarati text...")
    with torch.no_grad():
        predicted_ids = model.generate(input_features, generate_kwargs={"language": "gujarati", "task": "transcribe"})
        
    transcription = processor.batch_decode(predicted_ids, skip_special_tokens=True)[0]
    print("\n------- Live System Transcription Output -------")
    print(transcription)
    print("------------------------------------------------\n")


if __name__ == "__main__":
    # Task A: Calculate the evaluation metric for your report
    calculate_test_wer()
    
    # Task B: Transcribe a custom local file
    # Drag and drop an audio file into your project folder and change the name below to test it!
    # transcribe_custom_audio("my_gujarati_voice_note.mp3")