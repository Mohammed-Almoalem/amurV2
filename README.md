# 🎙️ AmurV2 — Mehri Automatic Speech Recognition (ASR)

![Model](https://img.shields.io/badge/Base%20Model-OpenAI%20Whisper%20Small-blue)
![Technique](https://img.shields.io/badge/Fine--Tuning-LoRA%20(PEFT)-orange)
![Language](https://img.shields.io/badge/Language-Mehri%20(Low--Resource)-green)
![Best WER](https://img.shields.io/badge/Best%20WER-13.80%25-brightgreen)
![Status](https://img.shields.io/badge/Status-Research%20%26%20Demo-lightgrey)

**AmurV2** is a parameter-efficient, fine-tuned speech-to-text model designed specifically for the **Mehri language**—one of the world's endangered and low-resource Modern South Arabian languages. Built as an evolution of an undergraduate graduation project at **Mahrah University**, AmurV2 aims to move language preservation beyond academic papers into usable, real-world AI tools.

---

## 🌟 Project Highlights

* **Language Preservation:** Addresses a critical gap in speech technology for Mehri, leveraging script overlap with Arabic to adapt OpenAI's `whisper-small` model.
* **Dramatic Accuracy Gains:** Reduced Word Error Rate (WER) from **42.14%** to **13.80%** (best checkpoint at step 500) on an **unseen speaker** validation split.
* **Lightweight & Efficient:** Trained using **LoRA (Low-Rank Adaptation)**, updating only **2.84%** of the model's parameters (`7.08M` out of `248.8M`).
* **Real-World Validation:** Deployed as a public web demo on a tight compute budget, garnering dozens of user trials on its launch day.

---

## 📊 Training Results & Performance

The model was evaluated every 100 steps on a held-out **unseen speaker (Speaker 3)** split to ensure it generalizes well to new voices. Early stopping (`patience=3`) and `load_best_model_at_end=True` were used to capture the optimal checkpoint.

| Step | Training Loss | Validation Loss | Word Error Rate (WER) | Status |
| :---: | :---: | :---: | :---: | :--- |
| **100** | — | 1.150385 | 42.14% | Initial baseline |
| **200** | — | 0.209502 | 25.22% | Major drop |
| **300** | — | 0.163862 | 19.29% | Steady improvement |
| **400** | — | 0.144315 | 16.02% | Refining predictions |
| **500** | 2.444486 | **0.136205** | **13.80%** | 🏆 **Best Model Saved** |
| **600** | 2.444486 | 0.131182 | 14.54% | Final step |

* **Total Parameters:** `248,812,800`
* **Trainable Parameters (LoRA):** `7,077,888` (`2.8447%`)
* **Total Training Time:** ~32 minutes (600 steps) on Google Colab GPU

---

## 🛠️ Methodology & Pipeline

### 1. Dataset & Speaker Split
* **Data Size:** 600+ multi-speaker Mehri audio recordings (`.wav`, resampled to `16kHz`) paired with aligned UTF-8 transcripts.
* **Unseen Speaker Evaluation:** The dataset is split so that Speaker 3 is completely held out for validation/testing, preventing data leakage and ensuring real-world robustness.

### 2. "Triple-Threat" Audio Augmentation
To overcome limited low-resource data and improve generalization across different vocal tones and recording environments, each training sample is expanded into **4 versions** (1 original + 3 augmented):
1. **Pitch Shifting:** Shifted by `+2` semitones using `librosa.effects.pitch_shift`.
2. **Time Stretching:** Sped up by `1.1x` using `librosa.effects.time_stretch`.
3. **White Noise Injection:** Added Gaussian noise (`std=0.004`) to simulate real-world microphone noise.

### 3. Model & LoRA Configuration
Because Mehri shares most characters with Arabic, the model initializes `WhisperProcessor` and `generation_config` with `language="arabic"` and `task="transcribe"`.

```python
lora_config = LoraConfig(
    r=32,
    lora_alpha=64,
    target_modules=["q_proj", "v_proj", "k_proj", "out_proj"],
    lora_dropout=0.1,
    bias="none"
)
```

### 4. Training Hyperparameters
* **Batch Size:** `8` per device (`gradient_accumulation_steps=2`, effective batch size `16`)
* **Learning Rate:** `5e-5` with `50` warmup steps
* **Precision:** Mixed precision (`fp16=True`)
* **Metric for Best Model:** `wer` (`greater_is_better=False`)

---

## 🚀 Getting Started

### Prerequisites
Install the required dependencies:
```bash
pip install torch transformers datasets evaluate peft librosa soundfile jiwer accelerate
```

### Expected Directory Structure (Google Drive / Local)
```text
res/
├── audio/                  # .wav audio recordings (sorted)
├── labels-V2/
│   └── labels-V2.txt       # Line-aligned UTF-8 transcripts
└── best_model/
    └── amurV2/             # Exported LoRA model & processor
```

### Running Inference on a New Audio File
```python
import torch
import librosa
from transformers import WhisperProcessor, WhisperForConditionalGeneration

model_path = "path/to/best_model/amurV2"
processor = WhisperProcessor.from_pretrained(model_path)
model = WhisperForConditionalGeneration.from_pretrained(model_path).to("cuda")

# Load and preprocess audio (16kHz)
audio, _ = librosa.load("sample.wav", sr=16000)
input_features = processor(audio, sampling_rate=16000, return_tensors="pt").input_features.to("cuda")

# Generate transcription
with torch.no_grad():
    predicted_ids = model.generate(input_features)

transcription = processor.batch_decode(predicted_ids, skip_special_tokens=True)[0]
print("Transcription:", transcription)
```

---

## 🗺️ Future Roadmap
- Expand the dataset with more female and regional Mehri speakers.
- Improve handling of Mehri-specific phonetic characters not standard in Arabic.
- Quantize the model for faster, lower-cost CPU inference and mobile deployment.
- Build a continuous community-driven collection portal to grow the open corpus.

---

## 👤 Author & Acknowledgements
**Mohammed Al-Mualm**  
*B.Sc. in Applied Sciences in Computer Science (First in Class with Honors), Mahrah University*

Special thanks to the **Mehri Language Center** and project reviewers for their encouragement, feedback, and support in preserving the Mehri language through technology.

---

## 📄 License
This project is shared for research and language preservation purposes. Please check repository settings or contact the author before commercial use.
