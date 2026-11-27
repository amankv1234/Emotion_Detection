import sys, os, json, base64, io
from pathlib import Path
from http.server import HTTPServer, BaseHTTPRequestHandler
import soundfile as sf
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent / "model" / "EMART"
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "inference"))
sys.path.insert(0, str(PROJECT_ROOT / "model"))

os.environ['TRANSFORMERS_OFFLINE'] = '1'
os.environ['HF_HUB_OFFLINE'] = '1'

try:
    from inference import EmotionInference
except ImportError:
    from inference.inference import EmotionInference

print("="*60)
print("  INITIALIZING GA-EMART LIVE WEB UI BACKEND...")
print("="*60)

# Load inference engine
model_dir = str(PROJECT_ROOT / "finetune" / "meld7" / "pretrained")
infer = EmotionInference(
    model_dir=model_dir,
    fold_idx=1,
    device="cpu",
    dataset="meld7",
    modal="multimodal"
)
print("✅ GA-EMART Model Loaded Successfully!")

EMOTION_COLORS = {
    "joy": "#2ecc71",
    "anger": "#e74c3c",
    "sadness": "#3498db",
    "surprise": "#f39c12",
    "fear": "#9b59b6",
    "disgust": "#1abc9c",
    "neutral": "#95a5a6"
}

EMOTION_EMOJIS = {
    "joy": "😄 Joy",
    "anger": "😡 Anger",
    "sadness": "😢 Sadness",
    "surprise": "😲 Surprise",
    "fear": "😨 Fear",
    "disgust": "🤢 Disgust",
    "neutral": "😐 Neutral"
}

HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>GA-EMART: Multimodal Emotion Recognition Live UI</title>
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif; }
  body { background: #0f172a; color: #f8fafc; min-height: 100vh; display: flex; flex-direction: column; align-items: center; padding: 24px 16px; }
  .container { max-width: 760px; width: 100%; }
  
  .header { text-align: center; margin-bottom: 24px; }
  .badge { display: inline-block; background: #1e293b; color: #38bdf8; border: 1px solid #0284c7; padding: 4px 12px; border-radius: 9999px; font-size: 12px; font-weight: 600; text-transform: uppercase; margin-bottom: 8px; }
  h1 { font-size: 26px; font-weight: 800; background: linear-gradient(to right, #38bdf8, #818cf8); -webkit-background-clip: text; -webkit-text-fill-color: transparent; margin-bottom: 6px; }
  p.subtitle { color: #94a3b8; font-size: 14px; }

  .card { background: #1e293b; border: 1px solid #334155; border-radius: 16px; padding: 20px; margin-bottom: 20px; box-shadow: 0 10px 25px rgba(0,0,0,0.3); }
  .section-title { font-size: 15px; font-weight: 700; color: #e2e8f0; margin-bottom: 12px; display: flex; align-items: center; gap: 8px; }
  
  textarea { width: 100%; height: 80px; background: #0f172a; border: 1px solid #475569; border-radius: 10px; color: #fff; padding: 12px; font-size: 14px; resize: none; outline: none; }
  textarea:focus { border-color: #38bdf8; box-shadow: 0 0 0 2px rgba(56, 189, 248, 0.2); }
  
  .presets { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 10px; }
  .preset-btn { background: #0f172a; border: 1px solid #334155; color: #cbd5e1; padding: 6px 12px; border-radius: 8px; font-size: 12px; cursor: pointer; transition: all 0.2s; }
  .preset-btn:hover { border-color: #38bdf8; color: #fff; }

  .audio-controls { display: flex; align-items: center; gap: 12px; flex-wrap: wrap; margin-top: 10px; }
  .btn-mic { background: #e11d48; color: white; border: none; padding: 10px 18px; border-radius: 10px; font-weight: 600; cursor: pointer; display: flex; align-items: center; gap: 6px; font-size: 13px; transition: background 0.2s; }
  .btn-mic.recording { background: #dc2626; animation: pulse 1.2s infinite; }
  @keyframes pulse { 0%, 100% { opacity: 1; } 50% { opacity: 0.6; } }
  
  .file-input { font-size: 12px; color: #94a3b8; }
  
  .btn-submit { width: 100%; background: linear-gradient(to right, #0284c7, #6366f1); color: white; border: none; padding: 14px; border-radius: 12px; font-size: 16px; font-weight: 700; cursor: pointer; margin-top: 16px; transition: transform 0.1s, opacity 0.2s; display: flex; align-items: center; justify-content: center; gap: 8px; }
  .btn-submit:hover { opacity: 0.95; }
  .btn-submit:active { transform: scale(0.99); }
  .btn-submit:disabled { opacity: 0.5; cursor: not-allowed; }

  /* Results Section */
  .result-card { display: none; background: #1e293b; border: 1px solid #334155; border-radius: 16px; padding: 24px; box-shadow: 0 10px 25px rgba(0,0,0,0.4); }
  .top-emotion-badge { text-align: center; margin-bottom: 20px; }
  .top-emotion-label { font-size: 32px; font-weight: 800; letter-spacing: 0.5px; }
  .top-emotion-sub { font-size: 13px; color: #94a3b8; margin-top: 4px; }

  .bar-container { display: flex; flex-direction: column; gap: 10px; }
  .bar-row { display: flex; align-items: center; font-size: 13px; }
  .bar-label { width: 85px; font-weight: 600; color: #cbd5e1; }
  .bar-track { flex: 1; height: 10px; background: #0f172a; border-radius: 9999px; overflow: hidden; margin: 0 12px; }
  .bar-fill { height: 100%; border-radius: 9999px; transition: width 0.6s cubic-bezier(0.4, 0, 0.2, 1); }
  .bar-val { width: 45px; text-align: right; font-weight: 700; color: #f8fafc; font-size: 12px; }
</style>
</head>
<body>
<div class="container">
  <div class="header">
    <div class="badge">Live Multimodal Testbench</div>
    <h1>GA-EMART Emotion Recognition</h1>
    <p class="subtitle">Gated Adaptive Cross-Attention + Acoustic Residual Highway (Speech & Text Fusion)</p>
  </div>

  <div class="card">
    <div class="section-title">💬 1. Linguistic Input (Text Dialogue)</div>
    <textarea id="textInput" placeholder="Type what was said... (e.g., I just won the competition!)"></textarea>
    
    <div class="presets">
      <button class="preset-btn" onclick="setPreset('joy')">😄 Joy Preset</button>
      <button class="preset-btn" onclick="setPreset('anger')">😡 Anger Preset</button>
      <button class="preset-btn" onclick="setPreset('sadness')">😢 Sadness Preset</button>
      <button class="preset-btn" onclick="setPreset('surprise')">😲 Surprise Preset</button>
      <button class="preset-btn" onclick="setPreset('fear')">😨 Fear Preset</button>
      <button class="preset-btn" onclick="setPreset('neutral')">😐 Neutral Preset</button>
    </div>

    <div class="section-title" style="margin-top: 20px;">🎙️ 2. Acoustic Input (Voice / Audio)</div>
    <div class="audio-controls">
      <button class="btn-mic" id="btnRecord" onclick="toggleRecord()">🎤 Record Voice (Live)</button>
      <span style="font-size: 12px; color: #64748b;">OR</span>
      <input type="file" id="audioFile" class="file-input" accept=".wav,.mp3">
    </div>
    <audio id="audioPreview" controls style="width: 100%; margin-top: 12px; display: none; height: 36px;"></audio>

    <button class="btn-submit" id="btnAnalyze" onclick="analyzeEmotion()">
      <span>Detect Multimodal Emotion 🎯</span>
    </button>
  </div>

  <div class="result-card" id="resultCard">
    <div class="top-emotion-badge">
      <div class="top-emotion-label" id="topEmotionLabel">EMOTION</div>
      <div class="top-emotion-sub" id="topEmotionSub">Confidence: 0.0%</div>
    </div>

    <div class="bar-container" id="barContainer"></div>
  </div>
</div>

<script>
  let recordedBlob = null;
  let audioCtx = null;
  let mediaStream = null;
  let scriptNode = null;
  let pcmData = [];
  let isRecording = false;

  const presets = {
    joy: "Oh my god, I got selected! This is the happiest day of my life!",
    anger: "Why did you touch my things without asking?! I am furious!",
    sadness: "Everything is ruined... I feel so lonely and completely broken.",
    surprise: "Wait, are you really here right now?! I can't believe my eyes!",
    fear: "Please help me! Someone is trying to break into the house!",
    neutral: "The weekly report will be submitted tomorrow afternoon by three."
  };

  function setPreset(emo) {
    document.getElementById('textInput').value = presets[emo];
  }

  function encodeWAV(samples, sampleRate) {
    const buffer = new ArrayBuffer(44 + samples.length * 2);
    const view = new DataView(buffer);
    function writeString(view, offset, string) {
      for (let i = 0; i < string.length; i++) {
        view.setUint8(offset + i, string.charCodeAt(i));
      }
    }
    writeString(view, 0, 'RIFF');
    view.setUint32(4, 36 + samples.length * 2, true);
    writeString(view, 8, 'WAVE');
    writeString(view, 12, 'fmt ');
    view.setUint32(16, 16, true);
    view.setUint16(20, 1, true); // PCM format
    view.setUint16(22, 1, true); // Mono
    view.setUint32(24, sampleRate, true);
    view.setUint32(28, sampleRate * 2, true);
    view.setUint16(32, 2, true);
    view.setUint16(34, 16, true);
    writeString(view, 36, 'data');
    view.setUint32(40, samples.length * 2, true);
    let index = 44;
    for (let i = 0; i < samples.length; i++) {
      let s = Math.max(-1, Math.min(1, samples[i]));
      view.setInt16(index, s < 0 ? s * 0x8000 : s * 0x7FFF, true);
      index += 2;
    }
    return new Blob([view], { type: 'audio/wav' });
  }

  async function toggleRecord() {
    const btn = document.getElementById('btnRecord');
    if (!isRecording) {
      try {
        mediaStream = await navigator.mediaDevices.getUserMedia({ audio: true });
        audioCtx = new (window.AudioContext || window.webkitAudioContext)({ sampleRate: 16000 });
        const source = audioCtx.createMediaStreamSource(mediaStream);
        scriptNode = audioCtx.createScriptProcessor(4096, 1, 1);
        pcmData = [];
        scriptNode.onaudioprocess = (e) => {
          if (!isRecording) return;
          const input = e.inputBuffer.getChannelData(0);
          pcmData.push(new Float32Array(input));
        };
        source.connect(scriptNode);
        scriptNode.connect(audioCtx.destination);
        isRecording = true;
        btn.textContent = '⏹️ Stop Recording';
        btn.classList.add('recording');
      } catch (err) {
        alert('Microphone access denied or error: ' + err.message + '. You can still use presets or file upload!');
      }
    } else {
      isRecording = false;
      btn.textContent = '🎤 Record Again';
      btn.classList.remove('recording');

      if (scriptNode) scriptNode.disconnect();
      if (mediaStream) mediaStream.getTracks().forEach(t => t.stop());
      if (audioCtx && audioCtx.state !== 'closed') await audioCtx.close();

      const totalLen = pcmData.reduce((acc, b) => acc + b.length, 0);
      if (totalLen > 0) {
        const merged = new Float32Array(totalLen);
        let offset = 0;
        for (const b of pcmData) {
          merged.set(b, offset);
          offset += b.length;
        }
        recordedBlob = encodeWAV(merged, 16000);
        const audioUrl = URL.createObjectURL(recordedBlob);
        const preview = document.getElementById('audioPreview');
        preview.src = audioUrl;
        preview.style.display = 'block';
      }
    }
  }

  document.getElementById('audioFile').addEventListener('change', function(e) {
    if (e.target.files.length > 0) {
      recordedBlob = e.target.files[0];
      const audioUrl = URL.createObjectURL(recordedBlob);
      const preview = document.getElementById('audioPreview');
      preview.src = audioUrl;
      preview.style.display = 'block';
    }
  });

  async function analyzeEmotion() {
    const text = document.getElementById('textInput').value.trim();
    if (!text) {
      alert('Please enter some text or click one of the presets!');
      return;
    }

    const btn = document.getElementById('btnAnalyze');
    btn.disabled = true;
    btn.innerHTML = '<span>Processing Multimodal Fusion... ⏳</span>';

    let audioBase64 = null;
    if (recordedBlob) {
      const reader = new FileReader();
      audioBase64 = await new Promise(resolve => {
        reader.onload = () => resolve(reader.result.split(',')[1]);
        reader.readAsDataURL(recordedBlob);
      });
    }

    try {
      const resp = await fetch('/predict', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ text: text, audio_base64: audioBase64 })
      });
      const data = await resp.json();
      displayResult(data);
    } catch (err) {
      alert('Prediction error: ' + err);
    } finally {
      btn.disabled = false;
      btn.innerHTML = '<span>Detect Multimodal Emotion 🎯</span>';
    }
  }

  const colors = {
    joy: '#2ecc71', anger: '#e74c3c', sadness: '#3498db',
    surprise: '#f39c12', fear: '#9b59b6', disgust: '#1abc9c', neutral: '#94a3b8'
  };

  const emojis = {
    joy: '😄 Joy', anger: '😡 Anger', sadness: '😢 Sadness',
    surprise: '😲 Surprise', fear: '😨 Fear', disgust: '🤢 Disgust', neutral: '😐 Neutral'
  };

  function displayResult(res) {
    const card = document.getElementById('resultCard');
    card.style.display = 'block';

    const topLabel = document.getElementById('topEmotionLabel');
    const topSub = document.getElementById('topEmotionSub');

    const topEmo = res.predicted_emotion;
    const topProb = (res.probabilities[topEmo] * 100).toFixed(1);

    topLabel.textContent = emojis[topEmo] || topEmo.toUpperCase();
    topLabel.style.color = colors[topEmo] || '#38bdf8';
    topSub.textContent = `Confidence: ${topProb}% (GA-EMART Multimodal Fusion)`;

    const barContainer = document.getElementById('barContainer');
    barContainer.innerHTML = '';

    const sortedEmos = Object.entries(res.probabilities).sort((a,b) => b[1] - a[1]);
    for (const [emo, prob] of sortedEmos) {
      const p = (prob * 100).toFixed(1);
      const row = document.createElement('div');
      row.className = 'bar-row';
      row.innerHTML = `
        <div class="bar-label">${emojis[emo] || emo}</div>
        <div class="bar-track">
          <div class="bar-fill" style="width: ${p}%; background: ${colors[emo] || '#38bdf8'};"></div>
        </div>
        <div class="bar-val">${p}%</div>
      `;
      barContainer.appendChild(row);
    }

    card.scrollIntoView({ behavior: 'smooth' });
  }
</script>
</body>
</html>
"""

class SimpleHTTPHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.end_headers()
        self.wfile.write(HTML_PAGE.encode('utf-8'))

    def do_POST(self):
        if self.path == '/predict':
            content_length = int(self.headers['Content-Length'])
            post_data = self.rfile.read(content_length)
            req = json.loads(post_data.decode('utf-8'))

            text = req.get('text', '')
            audio_base64 = req.get('audio_base64', None)

            # Temp audio file
            temp_audio = str(PROJECT_ROOT / "sample.wav")
            if audio_base64:
                try:
                    audio_bytes = base64.b64decode(audio_base64)
                    temp_wav_path = PROJECT_ROOT / "temp_input.wav"
                    with open(temp_wav_path, "wb") as f:
                        f.write(audio_bytes)
                    import soundfile as sf
                    sf.info(str(temp_wav_path))
                    temp_audio = str(temp_wav_path)
                except Exception as e:
                    print(f"Notice: Audio format issue ({e}), safely falling back to sample.wav")
                    temp_audio = str(PROJECT_ROOT / "sample.wav")

            # Format text
            formatted_text = text if '[Current]' in text else f"[Current] {text}"

            # Predict
            pred_emo, probs = infer.predict(
                audio_path=temp_audio,
                text=formatted_text,
                return_probabilities=True
            )

            res = {
                "predicted_emotion": pred_emo,
                "probabilities": probs
            }

            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(res).encode('utf-8'))

def run_server(port=7860):
    server_address = ('127.0.0.1', port)
    httpd = HTTPServer(server_address, SimpleHTTPHandler)
    print(f"\n" + "="*65)
    print(f"  🚀 GA-EMART LIVE WEB UI IS RUNNING!")
    print(f"  👉 Open in your browser: http://127.0.0.1:{port}")
    print(f"="*65 + "\n")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping server...")
        httpd.server_close()

if __name__ == '__main__':
    run_server(7860)
