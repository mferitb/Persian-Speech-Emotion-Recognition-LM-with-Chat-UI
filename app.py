import json
import torch
import torch.nn as nn
import numpy as np
import librosa
import gradio as gr
from transformers import WhisperModel, WhisperFeatureExtractor

# ── Model Architecture ────────────────────────────────────────────────────────

class AttentionPooling(nn.Module):
    def __init__(self, hidden_size: int, num_heads: int = 4):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.query = nn.Parameter(torch.randn(num_heads, self.head_dim))
        self.key = nn.Linear(hidden_size, hidden_size)
        self.value = nn.Linear(hidden_size, hidden_size)
        self.out = nn.Linear(hidden_size, hidden_size)

    def forward(self, x):
        B, T, H = x.shape
        K = self.key(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        V = self.value(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        q = self.query.unsqueeze(0).unsqueeze(2)
        scores = (q * K).sum(-1) / (self.head_dim ** 0.5)
        weights = scores.softmax(-1)
        pooled = (weights.unsqueeze(-1) * V).sum(2).view(B, H)
        return self.out(pooled)


class ClassifierHead(nn.Sequential):
    def __init__(self, hidden_size: int, num_classes: int):
        super().__init__(
            nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_size // 2, num_classes),
        )


class WhisperSER(nn.Module):
    def __init__(self, num_classes: int):
        super().__init__()
        self.encoder = WhisperModel.from_pretrained("openai/whisper-small").encoder
        hidden_size = self.encoder.config.d_model
        self.pooling = AttentionPooling(hidden_size)
        self.classifier = ClassifierHead(hidden_size, num_classes)

    def forward(self, input_features):
        enc_out = self.encoder(input_features).last_hidden_state
        pooled = self.pooling(enc_out)
        return self.classifier(pooled)


# ── Load Model ────────────────────────────────────────────────────────────────

MODEL_DIR = "whisper-shemo-v3/best"

with open(f"{MODEL_DIR}/label_map.json") as f:
    label_map = json.load(f)

id2label = {int(k): v for k, v in label_map["id2label"].items()}
num_classes = len(id2label)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = WhisperSER(num_classes=num_classes).to(device)

checkpoint = torch.load(f"{MODEL_DIR}/ser_head.pt", map_location=device)
model.pooling.load_state_dict(checkpoint["pooling_state_dict"])
model.classifier.load_state_dict(checkpoint["classifier_state_dict"])
model.eval()

feature_extractor = WhisperFeatureExtractor.from_pretrained(MODEL_DIR)


# ── Inference ─────────────────────────────────────────────────────────────────

def predict(audio):
    if audio is None:
        return {}
    sr, waveform = audio
    waveform = waveform.astype(np.float32)
    if waveform.ndim > 1:
        waveform = waveform.mean(axis=1)
    waveform /= max(np.abs(waveform).max(), 1e-8)

    target_sr = 16000
    if sr != target_sr:
        waveform = librosa.resample(waveform, orig_sr=sr, target_sr=target_sr)

    inputs = feature_extractor(
        waveform, sampling_rate=target_sr, return_tensors="pt",
        padding="max_length", truncation=True,
    )
    input_features = inputs.input_features.to(device)

    with torch.no_grad():
        logits = model(input_features)
        probs = torch.softmax(logits, dim=-1).squeeze().cpu().numpy()

    return {id2label[i]: float(probs[i]) for i in range(num_classes)}


# ── Gradio UI ─────────────────────────────────────────────────────────────────

EMOTION_EMOJI = {
    "anger":     "😡",
    "fear":      "😨",
    "happiness": "😄",
    "neutral":   "😐",
    "sadness":   "😢",
    "surprise":  "😲",
}

css = """
#app-container { max-width: 820px; margin: 0 auto; }

#header {
    text-align: center;
    padding: 2rem 1rem 1rem;
}
#header h1 {
    font-size: 2rem;
    font-weight: 700;
    background: linear-gradient(90deg, #6366f1, #8b5cf6, #ec4899);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 0.4rem;
}
#header p {
    color: #6b7280;
    font-size: 0.95rem;
}

#audio-col, #result-col {
    background: #ffffff;
    border: 1px solid #e5e7eb;
    border-radius: 16px;
    padding: 1.4rem;
    box-shadow: 0 2px 8px rgba(0,0,0,0.06);
}

#analyze-btn {
    background: linear-gradient(90deg, #6366f1, #8b5cf6) !important;
    color: white !important;
    border: none !important;
    border-radius: 10px !important;
    font-weight: 600 !important;
    font-size: 1rem !important;
    padding: 0.7rem 0 !important;
    margin-top: 0.8rem;
    transition: opacity 0.2s;
}
#analyze-btn:hover { opacity: 0.88; }

#result-col .label-output { font-size: 0.9rem; }

#footer {
    text-align: center;
    padding: 1.2rem 0 0.5rem;
    color: #9ca3af;
    font-size: 0.8rem;
}
"""

with gr.Blocks(theme=gr.themes.Soft(), css=css, title="ShEMO Duygu Tanıma") as demo:
    with gr.Column(elem_id="app-container"):

        gr.HTML("""
        <div id="header">
            <h1>🎙️ ShEMO Duygu Tanıma Modeli</h1>
            <p>Whisper tabanlı konuşma duygu analizi · 6 duygu sınıfı · Farsça konuşma korpusu</p>
        </div>
        """)

        with gr.Row(equal_height=True):
            with gr.Column(elem_id="audio-col"):
                gr.Markdown("### 🎤 Ses Girişi")
                audio_input = gr.Audio(
                    sources=["microphone", "upload"],
                    label="Mikrofon veya dosya yükle",
                    show_label=False,
                )
                analyze_btn = gr.Button("✨ Duyguyu Analiz Et", elem_id="analyze-btn")

            with gr.Column(elem_id="result-col"):
                gr.Markdown("### 📊 Tahmin Sonuçları")
                label_output = gr.Label(
                    num_top_classes=num_classes,
                    label="Duygu Olasılıkları",
                    show_label=False,
                    elem_classes=["label-output"],
                )

        gr.HTML(f"""
        <div id="footer">
            Desteklenen duygular: {"  ".join(f"{EMOTION_EMOJI.get(l, '')} {l}" for l in id2label.values())}
        </div>
        """)

    analyze_btn.click(fn=predict, inputs=audio_input, outputs=label_output)

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860, share=False)
