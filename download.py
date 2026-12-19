"""Download the BGL log (Loghub 2.0 mirror on Hugging Face) and the GGUF model."""
from pathlib import Path

from huggingface_hub import hf_hub_download

ROOT = Path(__file__).parent
# The original Loghub release is linked from https://github.com/logpai/loghub.
hf_hub_download("bolu61/loghub_2", "data/bgl.txt", repo_type="dataset", local_dir=ROOT)
hf_hub_download("Qwen/Qwen2.5-3B-Instruct-GGUF", "qwen2.5-3b-instruct-q4_k_m.gguf", local_dir=ROOT / "models")
