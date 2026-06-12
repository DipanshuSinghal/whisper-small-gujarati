import gradio as gr
import requests
import os

# Define the local FastAPI server URL match your app.py configuration
BACKEND_URL = "http://127.0.0.1:8000/transcribe"

def transcribe_audio_via_api(audio_path):
    """
    Takes a local file path from the UI layout, sends it as an HTTP POST 
    request to the FastAPI server, and returns the Gujarati translation text.
    """
    if not audio_path:
        return "⚠️ Error: No audio file detected. Please record or upload a clip."

    # Open the file in binary mode to send across the network
    try:
        with open(audio_path, "rb") as audio_file:
            # Match the key name "file" required by FastAPI's UploadFile
            files = {"file": (os.path.basename(audio_path), audio_file, "audio/wav")}
            
            # Send the request to your local server
            response = requests.post(BACKEND_URL, files=files)
            
        # Parse the server response
        if response.status_code == 200:
            result_json = response.json()
            return result_json.get("transcription", "No text generated.")
        else:
            error_detail = response.json().get("detail", "Unknown server error.")
            return f"❌ Server Error ({response.status_code}): {error_detail}"
            
    except requests.exceptions.ConnectionError:
        return "❌ Network Error: Could not connect to the FastAPI backend server. Ensure app.py is running on port 8000!"
    except Exception as e:
        return f"❌ System Error: {str(e)}"

# Define a polished, user-friendly interface theme
with gr.Blocks(theme=gr.themes.Soft()) as demo:
    gr.Markdown(
        """
        # 🎙️ Native Gujarati Speech-to-Text Engine
        ### Fine-Tuned Whisper-Small ASR Pipeline
        Instructions: Record a voice sample via your microphone or upload an audio file (`.mp3`, `.wav`, `.m4a`), then click **Transcribe** to view the model's prediction.
        """
    )
    
    with gr.Row():
        with gr.Column():
            # Dual-input layout supporting both live mic recordings and static files
            audio_input = gr.Audio(
                label="Audio Input Source", 
                type="filepath", 
                sources=["microphone", "upload"]
            )
            submit_btn = gr.Button("Transcribe Audio", variant="primary")
            
        with gr.Column():
            # Output text area displaying the translated native Gujarati script
            output_text = gr.Textbox(
                label="Model Transcription (Gujarati Script)", 
                interactive=False,
                placeholder="The transcribed text will appear here..."
            )

    # Link the click event button to our API processing function
    submit_btn.click(
        fn=transcribe_audio_via_api,
        inputs=audio_input,
        outputs=output_text
    )

if __name__ == "__main__":
    # Launch the Gradio application server locally
    demo.launch(server_name="127.0.0.1", server_port=7860)