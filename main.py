import argparse
import json
import os
import sys
import time
import pysrt
import tiktoken
from modules.llm_provider import get_provider

def load_config(srt_file_path: str) -> dict:
    # First check alongside the subtitle file
    dir_name = os.path.dirname(os.path.abspath(srt_file_path))
    config_path = os.path.join(dir_name, "config.json")
    
    # If not found, check alongside the script itself
    if not os.path.exists(config_path):
        script_dir = os.path.dirname(os.path.abspath(__file__))
        config_path = os.path.join(script_dir, "config.json")
        
        if not os.path.exists(config_path):
            raise FileNotFoundError("config.json not found in subtitle directory or script directory.")
    
    with open(config_path, "r", encoding="utf-8") as f:
        return json.load(f)

def count_tokens(text: str) -> int:
    # Use cl100k_base as a fast generic estimator
    enc = tiktoken.get_encoding("cl100k_base")
    return len(enc.encode(text))

def main():
    parser = argparse.ArgumentParser(description="Translate SRT subtitles using LLMs.")
    parser.add_argument("srt_file", help="Path to the SRT file to translate.")
    args = parser.parse_args()

    srt_path = args.srt_file
    if not os.path.exists(srt_path):
        print(f"Error: Subtitle file '{srt_path}' not found.")
        return

    try:
        config = load_config(srt_path)
    except Exception as e:
        print(f"Error loading config: {e}")
        return
    
    engine = config.get("engine", "gemini")
    model = config.get("model", "gemini-2.5-flash")
    api_key = config.get("api_key")
    api_url = config.get("api_url")
    source_lang = config.get("source_language", "English")
    target_lang = config.get("target_language", "Spanish")
    max_tokens = config.get("max_tokens", 1000)
    wait_time = config.get("wait_time_seconds", 2)
    custom_instructions = config.get("custom_instructions", "")

    if engine.lower() not in ["llamacpp", "local"]:
        if not api_key or api_key == "YOUR_API_KEY":
            print("Error: Please provide a valid API key in config.json")
            return

    # Use 80% of max_tokens as a safety margin
    safe_max_tokens = int(max_tokens * 0.8)
    
    try:
        provider = get_provider(engine, model, api_key, api_url)
    except Exception as e:
        print(f"Error initializing LLM provider: {e}")
        return

    # Load SRT
    try:
        subs = pysrt.open(srt_path)
    except Exception as e:
        print(f"Error reading SRT file: {e}")
        return
    
    # Setup output file
    base_name, ext = os.path.splitext(srt_path)
    output_path = f"{base_name}_{target_lang}{ext}"
    
    # We will accumulate translated subtitles into a new SubRipFile and save iteratively
    translated_subs = pysrt.SubRipFile()
    
    current_batch = []
    current_tokens = 0
    
    total_blocks = len(subs)
    print(f"Loaded {total_blocks} subtitles. Starting translation from {source_lang} to {target_lang}...")
    
    def process_batch(batch):
        if not batch:
            return
            
        # Join texts with double newline
        text_to_translate = "\n\n".join([sub.text for sub in batch])
        print(f"Translating batch of {len(batch)} subtitles (approx {count_tokens(text_to_translate)} tokens)...")
        
        try:
            translated_text = provider.translate(text_to_translate, source_lang, target_lang, custom_instructions)
            # Sometimes LLMs might use \r\n instead of \n\n, so normalize first
            translated_text = translated_text.replace("\r\n", "\n")
            translated_blocks = translated_text.split("\n\n")
            
            # Remove any empty blocks that might have resulted from trailing newlines
            translated_blocks = [b.strip() for b in translated_blocks if b.strip()]
            
            if len(translated_blocks) != len(batch):
                print(f"Warning: Batch size mismatch. Expected {len(batch)} blocks, got {len(translated_blocks)}.")
            
            for i, (orig_sub, trans_text) in enumerate(zip(batch, translated_blocks)):
                # Create a new SubRipItem with the translated text
                new_sub = pysrt.SubRipItem(
                    index=orig_sub.index,
                    start=orig_sub.start,
                    end=orig_sub.end,
                    text=trans_text
                )
                translated_subs.append(new_sub)
                
            # Save partial progress
            translated_subs.save(output_path, encoding='utf-8')
            
        except Exception as e:
            print(f"Error during translation batch: {e}")
            print("Aborting script due to translation error.")
            sys.exit(1)
    
    for i, sub in enumerate(subs):
        sub_text = sub.text
        tokens = count_tokens(sub_text)
        
        # If adding this subtitle exceeds the margin, process the current batch first
        if current_batch and current_tokens + tokens > safe_max_tokens:
            process_batch(current_batch)
            current_batch = []
            current_tokens = 0
            print(f"Waiting {wait_time} seconds before next request...")
            time.sleep(wait_time)
            
        current_batch.append(sub)
        current_tokens += tokens + count_tokens("\n\n")
        
    # Process the final batch
    if current_batch:
        process_batch(current_batch)

    print(f"Translation complete. Output saved to {output_path}")

if __name__ == "__main__":
    main()
