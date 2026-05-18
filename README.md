# 🎙️ ShEMO Speech Emotion Recognition

Whisper tabanlı konuşma duygu tanıma (SER) modeli için Gradio demo uygulaması.  
Model, [ShEMO](https://github.com/mansourehk/ShEMO) Farsça konuşma duygu korpusu üzerinde eğitilmiştir.

---

## Mimari

```
openai/whisper-small (encoder, frozen)
        ↓
Multi-Head Attention Pooling  (4 head, 768 dim)
        ↓
Classifier Head
  LayerNorm(768) → Linear(768→384) → ReLU → Dropout(0.3) → Linear(384→6)
        ↓
6 duygu sınıfı
```

**Checkpoint:** Sadece Attention Pooling ve Classifier ağırlıkları `ser_head.pt` dosyasında saklanır. Whisper encoder ağırlıkları çalışma zamanında HuggingFace'den yüklenir.

---

## Desteklenen Duygular

| Etiket | Duygu |
|--------|-------|
| 😡 | anger (öfke) |
| 😨 | fear (korku) |
| 😄 | happiness (mutluluk) |
| 😐 | neutral (nötr) |
| 😢 | sadness (üzüntü) |
| 😲 | surprise (şaşkınlık) |

---

## Kurulum

```bash
pip install gradio transformers torch librosa
```

Model ağırlığını (`ser_head.pt`) indirip `whisper-shemo-v3/best/` klasörüne koy:

```bash
pip install kaggle
kaggle kernels output tahayusufe/shemo-notebook -p .
```

---

## Çalıştırma

```bash
python app.py
```

Uygulama `http://localhost:7860` adresinde açılır.

---

## Kullanım

1. **Mikrofon** ile ses kaydet veya **dosya yükle** (WAV, MP3, vb.)
2. **"Duyguyu Analiz Et"** butonuna tıkla
3. Her duygu için olasılık skorlarını gör

Uygulama gelen sesi otomatik olarak 16 kHz'e dönüştürür ve Whisper'ın beklediği mel-spektrogram formatına (30 sn, 3000 frame) pad'ler.

---

## Proje Yapısı

```
shemo-demo/
├── app.py                          # Gradio demo uygulaması
├── whisper-shemo-v3/
│   └── best/
│       ├── ser_head.pt             # Model ağırlıkları (git'e dahil değil)
│       ├── label_map.json          # Duygu etiket haritası
│       └── preprocessor_config.json
├── fig_*.png                       # Eğitim grafikleri
├── comparison.csv                  # Model karşılaştırma sonuçları
└── .gitignore
```

---

## Eğitim

Model Kaggle'da eğitilmiştir:  
🔗 [tahayusufe/shemo-notebook](https://www.kaggle.com/code/tahayusufe/shemo-notebook)
