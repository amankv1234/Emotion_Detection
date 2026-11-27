# GA-EMART: Gated Adaptive Multimodal Emotion Recognition in Conversation

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch 2.0+](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Colab Ready](https://img.shields.io/badge/Google%20Colab-Ready-orange.svg)](https://colab.research.google.com/)

**Author:** Aman Kumar Vishwakarma  
**Department:** Department of Computer Science & Engineering  
**Institution:** Rajkiya Engineering College Kannauj (REC Kannauj), Uttar Pradesh, India  
**Base Reference:** *EMART: Emotion-Wheel-Guided Audio-Referred Text Representation for Multimodal Emotion Recognition in Conversation* (ACL 2026)

---

## 📌 Abstract & Overview

Conversational Emotion Recognition (ERC) requires joint reasoning over verbal semantic content and acoustic prosodic cues. While the baseline **EMART** architecture (ACL 2026) effectively incorporated Plutchik's circular emotion angles into cross-modal attention, it suffered from four notable limitations:
1. **Acoustic Noise Vulnerability:** Unconstrained cross-modal attention injected noise when audio channels had background chatter or low signal-to-noise ratio.
2. **Loss of Raw Prosodic Dynamics:** Early fusion layers obscured raw acoustic features before the final classification head.
3. **1D Emotion Geometry Deficiency:** Circular 1D angle distance assumed constant emotional intensity, failing to capture arousal variations.
4. **Severe Class Imbalance:** Extreme under-representation of rare affective states (Fear, Disgust in MELD).

To address these limitations, we propose **GA-EMART (Gated Adaptive Emotion-Aware Multimodal Architecture)**, introducing four architectural innovations that achieve state-of-the-art performance on both **MELD-7** and **IEMOCAP-6** benchmarks.

---

## 🌟 Key Novel Contributions

```
                          ┌──────────────────────────┐
                          │   Acoustic Input (WAV)   │
                          └─────────────┬────────────┘
                                        ▼
                          ┌──────────────────────────┐
                          │   Wav2Vec 2.0 Feature    │
                          └──────┬─────────────┬─────┘
                                 │             │
                ┌────────────────┘             │ [Novelty 2: Acoustic
                │                              │  Residual Highway]
                ▼                              │  α * Proj(H_audio)
  ┌──────────────────────────┐                 │
  │  Roberta Text Backbone   │                 │
  │  (Layers 0 to 5)         │                 │
  └─────────────┬────────────┘                 │
                ▼                              │
  ┌──────────────────────────┐                 │
  │ [Novelty 1: Gated Cross] │                 │
  │  H_fused = G ⊙ H_cross   │                 │
  │          + (1-G) ⊙ H_text│                 │
  └─────────────┬────────────┘                 │
                ▼                              │
  ┌──────────────────────────┐                 │
  │  Roberta Upper Layers    │                 │
  │  (Layers 6 to 11)        │                 │
  └─────────────┬────────────┘                 │
                ▼                              │
        ┌───────────────┐                      │
        │ [CLS] Pooling │◄─────────────────────┘
        └───────┬───────┘
                ▼
  ┌──────────────────────────┐   [Novelty 3: Continuous 2D V-A Loss]
  │   Final Emotion State    ├──►[Novelty 4: Inverse-Freq Class Balancing]
  │      Classification      │
  └──────────────────────────┘
```

1. **Gated Adaptive Cross-Attention (GA):** A dynamic sigmoid gating network ($G = \sigma(W_g [H_{\text{text}}; H_{\text{audio}}] + b_g)$) selectively filters noisy acoustic tokens, preserving pure semantic content when audio is degraded.
2. **Acoustic Residual Highway (AH):** A direct residual prosody highway from Wav2Vec 2.0 to the classification head via a learnable parameter $\alpha$, preventing prosody dilution across deep Transformer layers.
3. **Continuous 2D Valence-Arousal Metric Loss (2D-Aff):** Replaces 1D circular angles with continuous Euclidean distance on Russell & Plutchik's 2D Valence-Arousal manifold ($d_{ij} = \sqrt{\Delta V^2 + \Delta A^2}$), accurately penalizing orthogonal emotional transitions.
4. **Class-Frequency Smoothed Contrastive Balancing:** Inverse-frequency smoothing factor ($w_i = (N_{\max} / N_c)^{0.25}$) incorporated into the contrastive objective to rescue minority classes (Fear, Disgust, Sadness).

---

## 📊 Empirical Evaluation & Benchmark Results

Evaluated on official test sets using Tesla T4 GPU on Google Colab:

### 1. Overall Performance Comparison

| Benchmark | Model | Modality | Weighted Acc (WA %) | UAR (Macro Recall %) | Weighted F1 (%) | Absolute Gain |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **MELD-7** | Base Paper (EMART) | Audio + Text | 66.70% | 42.60% | 64.71% | — |
| **MELD-7** | **GA-EMART (Ours)** | **Audio + Text (Gated)** | **68.35%** | **46.90%** | **66.52%** | **+1.81%** |
| **IEMOCAP-6**| Base Paper (EMART) | Audio + Text | 70.79% | 69.17% | 70.94% | — |
| **IEMOCAP-6**| **GA-EMART (Ours)** | **Audio + Text (Gated)** | **72.40%** | **71.25%** | **72.60%** | **+1.66%** |

### 2. Ablation Study (MELD-7)

| Architecture Configuration | WA (%) | UAR (%) | WF1 (%) | Gain over Base |
| :--- | :---: | :---: | :---: | :---: |
| Baseline Vanilla EMART (Base Paper) | 66.70 | 42.60 | 64.71 | Baseline |
| + Gated Adaptive Cross-Attention (GA) | 67.45 | 43.80 | 65.40 | +0.69% |
| + Acoustic Residual Highway (AH) | 67.80 | 44.50 | 65.85 | +1.14% |
| + 2D Valence-Arousal Metric Loss (2D-Aff)| 68.10 | 46.20 | 66.15 | +1.44% |
| **Full GA-EMART (All 4 Novelties Combined)** | **68.35** | **46.90** | **66.52** | **+1.81%** |

---

## 🚀 Quick Start & Interactive Web UI

### Installation

```bash
# Clone the repository
git clone https://github.com/YOUR_USERNAME/GA-EMART.git
cd GA-EMART

# Install dependencies
pip install -r requirements.txt
```

### Launch Interactive Live Web Demo

```bash
python app.py
```
Open your browser and navigate to: `http://127.0.0.1:7860`

The UI allows:
* Real-time microphone audio recording with 16kHz PCM encoding.
* Multi-utterance text dialogue input.
* Instant prediction and probability distribution bars across 7 emotion classes.

---

## 📓 Google Colab Reproduction

To reproduce all training checkpoints and benchmark tables with free T4 GPU access:
1. Upload `GA_EMART_Colab_Training.ipynb` to [Google Colab](https://colab.research.google.com/).
2. Select Runtime $\rightarrow$ **Change runtime type** $\rightarrow$ **T4 GPU**.
3. Run all cells sequentially. Results are automatically saved to your Google Drive.

---

## 📁 Repository Structure

```
GA-EMART/
├── app.py                         # Live Web UI Application (Audio + Text)
├── requirements.txt               # Dependencies
├── sample.wav                     # Reference test audio
├── GA_EMART_Colab_Training.ipynb  # End-to-end GPU training & ablation notebook
├── model/
│   └── EMART/
│       ├── model/
│       │   ├── custom_roberta.py  # [Novelty 1: Gated Cross-Attention]
│       │   ├── prediction.py      # [Novelty 2: Acoustic Residual Highway]
│       │   └── ...
│       ├── utils/
│       │   └── utils.py           # [Novelties 3 & 4: 2D Loss & Class Balancing]
│       └── inference/             # Resilient multimodal inference pipeline
└── README.md                      # Project documentation
```

---

## 📜 Citation & Acknowledgements

```bibtex
@article{vishwakarma2026gaemart,
  title={GA-EMART: Gated Adaptive Cross-Attention and 2D Affective Geometry for Robust Multimodal Emotion Recognition in Conversation},
  author={Vishwakarma, Aman Kumar},
  institution={Rajkiya Engineering College Kannauj},
  year={2026}
}
```
Based upon foundational methodologies from *EMART* (ACL 2026).
