"""R2 offline ClinicalBERT model and GPU preflight."""

import hashlib
import json
import os
import platform
import time
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import torch
import transformers
from transformers import AutoTokenizer, AutoModel

start = time.time()

out = Path("outputs/v214b")
out.mkdir(parents=True, exist_ok=True)

cache = (
    Path.home()
    / ".cache/huggingface/hub"
    / "models--emilyalsentzer--Bio_ClinicalBERT"
)

provenance = json.loads(
    (out / "clinicalbert_model_provenance.json").read_text()
)

assert provenance["passed"]

revision = provenance["configuration_revision"]
snapshot = Path("models/Bio_ClinicalBERT_R2").resolve()

assert snapshot.is_dir()
assert torch.cuda.is_available()

files = {}

for path in sorted(snapshot.rglob("*")):
    if path.is_file():
        with path.open("rb") as f:
            digest = hashlib.file_digest(
                f, "sha256"
            ).hexdigest()

        files[str(path.relative_to(snapshot))] = {
            "sha256": digest,
            "bytes": path.stat().st_size
        }

tokenizer = AutoTokenizer.from_pretrained(
    str(snapshot),
    local_files_only=True
)

model, loading_info = AutoModel.from_pretrained(
    str(snapshot),
    local_files_only=True,
    use_safetensors=True,
    output_loading_info=True
)

print("Model loading information:", loading_info)

assert not loading_info.get("missing_keys"), loading_info
assert not loading_info.get("mismatched_keys"), loading_info
assert not loading_info.get("error_msgs"), loading_info

model = model.to("cuda")

model.eval()

texts = [
    "Patient presents with dental pain.",
    "Routine dental follow-up examination.",
    "Clinical assessment documented as [MASK]."
]

encoded = tokenizer(
    texts,
    padding=True,
    truncation=True,
    max_length=256,
    return_tensors="pt"
)

encoded = {
    key: value.to("cuda")
    for key, value in encoded.items()
}

with torch.inference_mode():
    result = model(**encoded).last_hidden_state

assert torch.isfinite(result).all().item()

bf16_supported = torch.cuda.is_bf16_supported()
bf16_passed = False

if bf16_supported:
    with torch.inference_mode():
        with torch.autocast(
            device_type="cuda",
            dtype=torch.bfloat16
        ):
            bf16_result = model(
                **encoded
            ).last_hidden_state

    bf16_passed = bool(
        torch.isfinite(bf16_result).all().item()
    )

    assert bf16_passed

mask_tokens = tokenizer.tokenize("[MASK]")

audit = {
    "milestone": "v2.14B.3",
    "model": "emilyalsentzer/Bio_ClinicalBERT",
    "model_revision": revision,
    "configuration_revision": provenance["configuration_revision"],
    "weights_revision": provenance["weights_revision"],
    "single_repository_revision": False,
    "model_directory": "models/Bio_ClinicalBERT_R2",
    "model_files": files,
    "python": platform.python_version(),
    "torch": torch.__version__,
    "transformers": transformers.__version__,
    "torch_cuda": torch.version.cuda,
    "gpu": torch.cuda.get_device_name(0),
    "cuda_available": True,
    "bf16_supported": bf16_supported,
    "bf16_forward_passed": bf16_passed,
    "offline_model_load": True,
    "model_hidden_size": model.config.hidden_size,
    "model_parameters": sum(
        p.numel() for p in model.parameters()
    ),
    "tokenizer_vocab_size": len(tokenizer),
    "mask_token": tokenizer.mask_token,
    "mask_token_id": tokenizer.mask_token_id,
    "mask_tokenization": mask_tokens,
    "output_shape": list(result.shape),
    "model_loading_info": loading_info,
    "finite_model_output": True,
    "elapsed_seconds": round(
        time.time() - start, 3
    ),
    "passed": True
}

path = out / "clinicalbert_model_preflight.json"

path.write_text(
    json.dumps(audit, indent=2) + "\n"
)

print(json.dumps(audit, indent=2))
