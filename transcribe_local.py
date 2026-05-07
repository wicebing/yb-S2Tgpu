import argparse
import os
import glob
from pathlib import Path
import traceback

def main():
    parser = argparse.ArgumentParser(description="Local STT for Medical Meetings (Traditional Chinese + English)")
    parser.add_argument("--input_dir", type=str, required=True, help="Directory containing audio files")
    parser.add_argument("--output_dir", type=str, required=True, help="Directory to save transcription text files")
    parser.add_argument("--model", type=str, default="large-v3", help="Whisper model size (default: large-v3 for best multilingual/medical accuracy)")
    args = parser.parse_args()

    input_dir = args.input_dir
    output_dir = args.output_dir

    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    # Find audio files
    extensions = ("*.mp3", "*.wav", "*.m4a", "*.flac", "*.mp4", "*.mkv")
    audio_files = []
    for ext in extensions:
        audio_files.extend(glob.glob(os.path.join(input_dir, ext)))
    
    if not audio_files:
        print(f"No audio files found in {input_dir}. Please put your audio files there.")
        return

    print(f"Found {len(audio_files)} audio files. Loading STT model...")

    try:
        from faster_whisper import WhisperModel
    except ImportError:
        print("Error: faster-whisper is not installed. Please run 'install_env_gpu.bat' or use: pip install faster-whisper")
        return

    # Check for GPU (CUDA) availability
    device = "cpu"
    compute_type = "int8"
    try:
        import torch
        if torch.cuda.is_available():
            device = "cuda"
            compute_type = "float16" # use float16 for GPU to save memory and speed up
            print(f"GPU detected: {torch.cuda.get_device_name(0)}")
        else:
            print("CUDA not available in PyTorch. Falling back to CPU.")
    except ImportError:
        print("PyTorch not installed, relying on faster-whisper internal device detection.")

    print(f"Initializing Whisper model '{args.model}' on {device.upper()} with compute type '{compute_type}'...")
    try:
        model = WhisperModel(args.model, device=device, compute_type=compute_type)
        print("Model loaded successfully!")
    except Exception as e:
        print(f"Failed to load model on {device.upper()}: {e}")
        if device == "cuda":
            print("Falling back to CPU (this will be slower)...")
            device = "cpu"
            compute_type = "int8"
            model = WhisperModel(args.model, device=device, compute_type=compute_type)
            print("CPU Model loaded successfully!")
        else:
            return

    # The prompt helps keep the model in Traditional Chinese and guides it on medical English vocabulary.
    initial_prompt = "這是一段繁體中文的醫學會議記錄，包含英文醫學專有名詞。"

    for file_path in audio_files:
        filename = os.path.basename(file_path)
        base_name = os.path.splitext(filename)[0]
        output_file = os.path.join(output_dir, f"{base_name}.txt")

        if os.path.exists(output_file):
            print(f"Skipping {filename}, output already exists: {output_file}")
            continue

        print(f"\n========================================")
        print(f"Processing: {filename}")
        try:
            # vad_filter=True avoids hallucinations and repeats during long silence
            # condition_on_previous_text=False prevents the model from looping/repeating context
            segments, info = model.transcribe(
                file_path, 
                language="zh",
                initial_prompt=initial_prompt,
                vad_filter=True,
                vad_parameters=dict(min_silence_duration_ms=500),
                condition_on_previous_text=False,
                word_timestamps=False
            )

            print(f"Detected language '{info.language}' with probability {info.language_probability:.2f}")

            with open(output_file, "w", encoding="utf-8") as f:
                for segment in segments:
                    # Clean up the text format
                    text = segment.text.strip()
                    if text:
                        line = f"[{segment.start:.2f}s -> {segment.end:.2f}s] {text}\n"
                        print(line, end="")
                        f.write(text + "\n") # Writing only the text line by line to the file, without timestamps, for a cleaner reading experience (you can change this if you want timestamps in the file)

            print(f"\nFinished processing {filename}. Saved to {output_file}")

        except Exception as e:
            print(f"Error processing {filename}: {e}")
            traceback.print_exc()

if __name__ == "__main__":
    main()
