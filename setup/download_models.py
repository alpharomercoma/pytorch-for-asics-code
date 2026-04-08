"""Download Gemma3 4B, Qwen3 4B, and Ministral3 3B into separate folders."""

from huggingface_hub import snapshot_download
from dotenv import load_dotenv
import os

load_dotenv()
TOKEN = os.environ.get("HF_TOKEN")
DATA_ROOT = os.environ.get("DATA_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

MODELS = {
    "google/gemma-3-4b-it": os.path.join(DATA_ROOT, "models/google/gemma-3-4b-it"),
    "Qwen/Qwen3-4B-Instruct-2507": os.path.join(DATA_ROOT, "models/Qwen/Qwen3-4B-Instruct-2507"),
    "mistralai/Ministral-3-3B-Instruct-2512": os.path.join(DATA_ROOT, "models/ministral/Ministral-3b-instruct"),
}

def main():
    for repo_id, local_dir in MODELS.items():
        os.makedirs(local_dir, exist_ok=True)
        print(f"Downloading {repo_id} -> {local_dir}")
        snapshot_download(
            repo_id=repo_id,
            local_dir=local_dir,
            token=TOKEN,
        )
        print(f"Done: {repo_id}\n")

if __name__ == "__main__":
    main()
