import sys
import os
from pathlib import Path
import argparse
import soundfile as sf
import numpy as np

# Add project root and subdirectories to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "model"))
sys.path.insert(0, str(PROJECT_ROOT / "dataloader"))
sys.path.insert(0, str(PROJECT_ROOT / "inference"))

from inference import EmotionInference

def ensure_sample_audio(path="sample.wav"):
    if not os.path.exists(path):
        # Create a 2-second 16kHz audio sample
        sr = 16000
        duration = 2.0
        t = np.linspace(0, duration, int(sr * duration), endpoint=False)
        audio = 0.1 * np.sin(2 * np.pi * 440 * t)
        sf.write(path, audio, sr)
        print(f"Created default sample audio at: {path}")
    return path

def main():
    parser = argparse.ArgumentParser(description="Run EMART Pretrained Emotion Recognition")
    parser.add_argument("--dataset", type=str, default="meld7", choices=["meld7", "iemocap6"], help="Dataset model to use")
    parser.add_argument("--model_dir", type=str, default="", help="Path to pretrained model directory")
    parser.add_argument("--audio", type=str, default="sample.wav", help="Path to .wav audio file")
    parser.add_argument("--text", type=str, default="I am so happy and excited today!", help="Text utterance to classify")
    parser.add_argument("--device", type=str, default="cpu", choices=["cpu", "cuda"], help="Device to use")
    args = parser.parse_args()

    # Determine default model_dir if not specified
    if not args.model_dir:
        if args.dataset == "meld7":
            args.model_dir = str(PROJECT_ROOT / "finetune" / "meld7" / "pretrained")
        else:
            args.model_dir = str(PROJECT_ROOT / "finetune" / "iemocap6" / "multimodal" / "pretrained")

    print("\n" + "="*60)
    print("  EMART - Multimodal Emotion Recognition (Inference Mode)")
    print("="*60)
    print(f"Dataset      : {args.dataset}")
    print(f"Model Dir    : {args.model_dir}")
    print(f"Device       : {args.device}")
    # Ensure [Current] token is prepended for EMART's current_span_pool
    formatted_text = args.text
    if '[Current]' not in formatted_text:
        formatted_text = f"[Current] {formatted_text}"
    print(f"Input Text   : \"{formatted_text}\"")
    print(f"Input Audio  : {args.audio}")
    print("="*60)

    # Ensure audio exists
    audio_path = ensure_sample_audio(args.audio)

    print("\n[1/2] Loading Pretrained Weights (.pt files)...")
    infer = EmotionInference(
        model_dir=args.model_dir,
        fold_idx=1,
        device=args.device,
        dataset=args.dataset,
        modal="multimodal"
    )

    print("\n[2/2] Running Prediction...")
    predicted_emotion, probs = infer.predict(
        audio_path=audio_path,
        text=formatted_text,
        return_probabilities=True
    )

    print("\n" + "#"*60)
    print(f"  PREDICTED EMOTION :  >>> {predicted_emotion.upper()} <<<")
    print("#"*60)
    print("\nClass Probabilities:")
    for emo, p in sorted(probs.items(), key=lambda x: x[1], reverse=True):
        bar = "#" * int(p * 30)
        print(f"  {emo:10s} : {p*100:5.1f}%  | {bar}")
    print("\nDone!\n")

if __name__ == "__main__":
    main()
