# 🎙️ Native Gujarati Speech-to-Text Engine

An end-to-end Machine Learning Engineering project featuring a fine-tuned **OpenAI Whisper-Small** transformer model optimized for regional Gujarati ASR (Automatic Speech Recognition). The system is deployed via a decoupled architecture utilizing a **FastAPI backend API** and an interactive **Gradio frontend UI**.

---

## 📊 Performance Benchmarks (Empirical Results)

Global speech models often experience phonetic hallucinations when processing regional, low-resource Indian languages. Fine-tuning the architecture drastically resolved acoustic mismatches:

| Model Variant | Evaluation Dataset | Test Word Error Rate (WER) | Performance Status |
| :--- | :--- | :--- | :--- |
| **OpenAI Whisper-Small (Base)** | Google FLEURS (`gu_in`) | 117.76% | Unusable / Heavy Hallucinations |
| **Our Fine-Tuned Model (1k steps)** | Google FLEURS (`gu_in`) | **49.49%** | **Highly Functional / Deployed** |

*Note: While the aggregate batch WER across the diverse test set is 49.49%, individual clean speech samples achieve error rates as low as **25.00% (75% token accuracy)**.*

---

## 🏗️ Architecture & Features

- **Decoupled System Layout:** Separates heavy inference workloads (FastAPI) from user interface presentation layers (Gradio).
- **Acoustic Normalization:** Integrates `librosa` pipelines natively within the API processing loop to dynamically resample inbound streams to standard 16kHz mono audio.
- **Hardware Agnostic Execution:** Implements explicit PyTorch weight loading classes to support running inference smoothly on standard laptop hardware (CPU/GPU) without crashing system memory.

---

## 🚀 Getting Started

### 1. Clone the Repository
```bash
git clone [https://github.com/YOUR_USERNAME/whisper-small-gujarati.git](https://github.com/YOUR_USERNAME/whisper-small-gujarati.git)
cd whisper-small-gujarati

2. Set Up a Virtual Environment & Install Dependencies
Bash
python -m venv env
source env/Scripts/activate  # On Windows
pip install -r requirements.txt
3. Add Your Model Weights
Place your fine-tuned model directory inside the project root and ensure it is named ./checkpoint-1000. (Note: Actual model weights are excluded from version control via .gitignore due to size limits).

4. Run the Application Stack
Open two terminal instances inside your virtual environment:

Terminal 1 (Backend Server):

Bash
python app.py
Terminal 2 (Gradio Frontend UI):

Bash
python ui.py
Open http://127.0.0.1:7860 in your web browser to record or upload audio clips for real-time transcription.


