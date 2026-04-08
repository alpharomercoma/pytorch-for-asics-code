"""Download datasets for fine-tuning: ultrachat_200k and DPO pairs."""

from huggingface_hub import snapshot_download
from dotenv import load_dotenv
import os

load_dotenv()
TOKEN = os.environ.get("HF_TOKEN")
DATA_ROOT = os.environ.get("DATA_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

DATASETS = {
    "HuggingFaceH4/ultrachat_200k": os.path.join(DATA_ROOT, "datasets/HuggingFaceH4/ultrachat_200k"),
    "argilla/distilabel-intel-orca-dpo-pairs": os.path.join(DATA_ROOT, "datasets/argilla/distilabel-intel-orca-dpo-pairs"),
}

def main():
    for repo_id, local_dir in DATASETS.items():
        os.makedirs(local_dir, exist_ok=True)
        print(f"Downloading {repo_id} -> {local_dir}")
        snapshot_download(
            repo_id=repo_id,
            repo_type="dataset",
            local_dir=local_dir,
            token=TOKEN,
        )
        print(f"Done: {repo_id}\n")

if __name__ == "__main__":
    main()
