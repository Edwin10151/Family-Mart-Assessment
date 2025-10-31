"""
Audio Transcription using OpenAI Whisper
Transcribes audio files without requiring ffmpeg.
"""

import os
import time
import argparse
from typing import Dict
import warnings
warnings.filterwarnings('ignore')


class AudioTranscriber:
    """Transcribes audio using Whisper model."""
    
    def __init__(self, model_size: str = "medium"):
        """
        Initialize transcriber.
        
        Args:
            model_size: Whisper model size (tiny, base, small, medium, large)
        """
        self.model_size = model_size
        
        print(f"Loading Whisper {model_size} model...")
        
        try:
            import whisper
            import librosa
            
            self.whisper = whisper
            self.librosa = librosa
            self.model = whisper.load_model(model_size)
            
            print("Model loaded successfully")
        except ImportError as e:
            print(f"Missing dependencies: {e}")
            print("Installing required packages...")
            import subprocess
            subprocess.run(['pip', 'install', 'openai-whisper', 'librosa', 'soundfile'])
            raise ImportError("Please run the script again after installation")
    
    def download_audio(self, url: str, output_path: str = "input_audio.mp3") -> str:
        """
        Download audio file from URL.
        Handles Google Drive links and tinyurl redirects.
        
        Args:
            url: Audio file URL
            output_path: Path to save downloaded file
            
        Returns:
            Path to downloaded file
        """
        print(f"\nDownloading audio from: {url}")
        
        try:
            import requests
            import re
            
            session = requests.Session()
            response = session.get(url, allow_redirects=True, timeout=30)
            final_url = response.url
            
            print(f"Final URL: {final_url}")
            
            # Check if it's a Google Drive link
            if 'drive.google.com' in final_url:
                print("Detected Google Drive link, extracting file ID...")
                
                # Extract file ID from URL
                file_id_match = re.search(r'/d/([a-zA-Z0-9_-]+)', final_url)
                if file_id_match:
                    file_id = file_id_match.group(1)
                    print(f"File ID: {file_id}")
                    
                    # Use direct download endpoint
                    download_url = f"https://drive.google.com/uc?export=download&id={file_id}"
                    response = session.get(download_url, stream=True, timeout=60)
                    
                    # Handle download confirmation for large files
                    for key, value in response.cookies.items():
                        if key.startswith('download_warning'):
                            download_url = f"https://drive.google.com/uc?export=download&id={file_id}&confirm={value}"
                            response = session.get(download_url, stream=True, timeout=60)
                            break
                    
                    # Check if still HTML
                    content_type = response.headers.get('Content-Type', '')
                    if 'text/html' in content_type:
                        raise Exception("Could not download from Google Drive. File may not be publicly accessible.")
                    
                    # Download in chunks
                    total_size = 0
                    with open(output_path, 'wb') as f:
                        for chunk in response.iter_content(chunk_size=32768):
                            if chunk:
                                f.write(chunk)
                                total_size += len(chunk)
                    
                    if total_size < 1000:
                        raise Exception(f"File too small ({total_size} bytes). Download may have failed.")
                    
                    print(f"Audio downloaded: {output_path} ({total_size:,} bytes)")
                    return output_path
            
            # Regular download for non-Google Drive URLs
            content_type = response.headers.get('Content-Type', '')
            
            if 'audio' not in content_type.lower() and 'octet-stream' not in content_type.lower():
                print(f"Warning: Content-Type is '{content_type}'")
                
                # Check if HTML
                if response.content[:10].decode('latin-1', errors='ignore').startswith('<!DOCTYPE'):
                    raise Exception("Downloaded file is HTML, not audio. URL may be invalid or requires Google Drive handling.")
            
            # Save file
            with open(output_path, 'wb') as f:
                f.write(response.content)
            
            file_size = len(response.content)
            if file_size < 1000:
                raise Exception(f"File too small ({file_size} bytes). Likely not valid audio.")
            
            print(f"Audio downloaded: {output_path} ({file_size:,} bytes)")
            return output_path
            
        except ImportError:
            print("Installing requests library...")
            import subprocess
            subprocess.run(['pip', 'install', 'requests'])
            raise ImportError("Please run the script again after installing requests")
            
        except Exception as e:
            print(f"Download error: {e}")
            print("\nAlternatives:")
            print("1. Download audio manually from the URL")
            print("2. Place it in this directory as 'input_audio.mp3'")
            raise
    
    def detect_language_segments(self, segments: list) -> Dict:
        """
        Analyze segments to detect language mixing.
        Useful for Singlish/multilingual content.
        
        Args:
            segments: List of transcribed segments
            
        Returns:
            Language statistics
        """
        stats = {
            'chinese_only': 0,
            'english_only': 0,
            'mixed': 0,
            'other': 0
        }
        
        for seg in segments:
            text = seg['text'].strip()
            
            # Simple heuristic for language detection
            has_chinese = any('\u4e00' <= char <= '\u9fff' for char in text)
            has_english = any(char.isalpha() and ord(char) < 128 for char in text)
            
            if has_chinese and has_english:
                stats['mixed'] += 1
                seg['language_tag'] = 'MIX'
            elif has_chinese:
                stats['chinese_only'] += 1
                seg['language_tag'] = 'ZH'
            elif has_english:
                stats['english_only'] += 1
                seg['language_tag'] = 'EN'
            else:
                stats['other'] += 1
                seg['language_tag'] = 'OTHER'
        
        return stats
    
    def transcribe_audio(self, audio_path: str, language: str = None) -> Dict:
        """
        Transcribe audio file.
        
        Args:
            audio_path: Path to audio file
            language: Language code (e.g., 'zh' for Chinese, None for auto-detect)
            
        Returns:
            Transcription results
        """
        print(f"\nTranscribing audio: {audio_path}")
        
        if not os.path.exists(audio_path):
            raise FileNotFoundError(f"Audio file not found: {audio_path}")
        
        start_time = time.time()
        
        try:
            # Load audio using librosa (no ffmpeg required)
            print("Loading audio file...")
            audio, sr = self.librosa.load(audio_path, sr=16000, mono=True)
            audio_duration = len(audio) / sr
            print(f"Audio loaded: {audio_duration:.1f} seconds, {sr}Hz")
            
            # Transcribe
            print("Transcribing (this may take several minutes)...")
            result = self.model.transcribe(
                audio,
                language=language,
                task="transcribe",
                verbose=False,
                fp16=False
            )
            
            elapsed_time = time.time() - start_time
            
            # Prepare output
            segments = result.get('segments', [])
            lang_stats = self.detect_language_segments(segments)
            
            output = {
                'text': result['text'].strip(),
                'language': result['language'],
                'segments': segments,
                'processing_time': elapsed_time,
                'audio_duration': audio_duration,
                'language_stats': lang_stats
            }
            
            return output
            
        except Exception as e:
            print(f"Transcription error: {e}")
            raise
    
    def save_transcription(self, result: Dict, output_path: str = "transcription_output.txt"):
        """Save transcription to text file."""
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write("="*70 + "\n")
            f.write("AUDIO TRANSCRIPTION RESULTS\n")
            f.write("FamilyMart Technical Assessment - Task 2\n")
            f.write("="*70 + "\n\n")
            
            f.write(f"Language Detected: {result['language'].upper()}\n")
            f.write(f"Audio Duration: {result['audio_duration']:.2f} seconds\n")
            f.write(f"Processing Time: {result['processing_time']:.2f} seconds\n")
            f.write(f"Model: Whisper {self.model_size}\n")
            
            # Language mixing analysis
            if result.get('language_stats'):
                stats = result['language_stats']
                f.write(f"Mode: MULTILINGUAL (optimized for code-switching)\n")
                f.write(f"\nLanguage Distribution:\n")
                f.write(f"  - Chinese only: {stats['chinese_only']} segments\n")
                f.write(f"  - English only: {stats['english_only']} segments\n")
                f.write(f"  - Mixed Chinese/English: {stats['mixed']} segments\n")
                f.write(f"  - Other: {stats['other']} segments\n")
            
            f.write("\n" + "="*70 + "\n")
            f.write("FULL TRANSCRIPTION\n")
            f.write("="*70 + "\n\n")
            
            f.write(result['text'] + "\n")
            
            # Timestamped segments
            if result['segments']:
                f.write("\n" + "="*70 + "\n")
                f.write("TRANSCRIPTION WITH TIMESTAMPS\n")
                if result.get('language_stats'):
                    f.write("(Language tags: [ZH]=Chinese, [EN]=English, [MIX]=Mixed)\n")
                f.write("="*70 + "\n\n")
                
                for seg in result['segments']:
                    start = self._format_time(seg['start'])
                    end = self._format_time(seg['end'])
                    
                    # Add language tag if available
                    tag = seg.get('language_tag', '')
                    tag_str = f"[{tag}] " if tag else ""
                    
                    f.write(f"{tag_str}[{start} --> {end}]\n")
                    f.write(f"{seg['text'].strip()}\n\n")
        
        print(f"\nTranscription saved to: {output_path}")
    
    def _format_time(self, seconds: float) -> str:
        """Format timestamp as HH:MM:SS.mmm"""
        h = int(seconds // 3600)
        m = int((seconds % 3600) // 60)
        s = seconds % 60
        return f"{h:02d}:{m:02d}:{s:06.3f}"
    
    def print_results(self, result: Dict):
        """Print transcription summary to console."""
        print("\n" + "="*70)
        print("Transcription complete")
        print("="*70)
        print(f"Language: {result['language'].upper()}")
        print(f"Processing time: {result['processing_time']:.2f}s")
        print(f"Audio duration: {result['audio_duration']:.2f}s")
        print(f"Speed: {result['audio_duration']/result['processing_time']:.2f}x real-time")
        
        if result.get('language_stats'):
            stats = result['language_stats']
            print(f"\nLanguage mixing detected:")
            print(f"  Chinese only: {stats['chinese_only']}")
            print(f"  English only: {stats['english_only']}")
            print(f"  Mixed: {stats['mixed']}")
        
        print("="*70)
        print("\nTranscription preview:")
        print("-"*70)
        preview = result['text'][:300] + "..." if len(result['text']) > 300 else result['text']
        print(preview)
        print("-"*70)


def main():
    """Main execution function."""
    
    parser = argparse.ArgumentParser(description="Audio Transcription")
    parser.add_argument(
        '--model', 
        type=str, 
        default='medium',
        choices=['tiny', 'base', 'small', 'medium', 'large'],
        help='Whisper model size (default: medium)'
    )
    parser.add_argument(
        '--language',
        type=str,
        default=None,
        help='Language code (e.g., zh, en). Leave empty for auto-detection.'
    )
    args = parser.parse_args()
    
    print("="*70)
    print("Audio Transcription - FamilyMart Assessment")
    print("="*70)
    
    AUDIO_URL = "https://tinyurl.com/mr34383a"
    
    try:
        transcriber = AudioTranscriber(model_size=args.model)
        
        # Download audio
        audio_path = transcriber.download_audio(AUDIO_URL)
        
        # Transcribe
        result = transcriber.transcribe_audio(audio_path, language=args.language)
        
        # Display and save
        transcriber.print_results(result)
        transcriber.save_transcription(result)
        
        print("\n" + "="*70)
        print("All done. Check transcription_output.txt for full results.")
        print("="*70)
        
    except Exception as e:
        print(f"\nError: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()