import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

assert torch.backends.mps.is_available(), "MPS not available"
device = torch.device("mps")

model_path = "./llama-3.2-3b-hf"

# ---- Tokenizer ----
tokenizer = AutoTokenizer.from_pretrained(
    model_path, fix_mistral_regex=True, local_files_only=True
)

# ---- Model (NO output_hidden_states here) ----
model = AutoModelForCausalLM.from_pretrained(
    model_path, dtype=torch.float16, local_files_only=True
)

model.to(device)
model.eval()


def clean_token(tok: str) -> str:
    return tok.replace("Ġ", " ")


# ---- Warm-up (CRITICAL for MPS) ----
warmup = tokenizer("warm up", return_tensors="pt")
warmup = {k: v.to(device) for k, v in warmup.items()}

with torch.no_grad():
    _ = model(**warmup)

print("Warm-up done")

# ---- Real input ----
text = "The quick brown fox jumped over the lazy dog."
inputs = tokenizer(text, return_tensors="pt")
inputs = {k: v.to(device) for k, v in inputs.items()}

# ---- Forward pass with hidden states ----
with torch.no_grad():
    outputs = model(**inputs, output_hidden_states=True)

hidden_states = outputs.hidden_states

# Get token IDs
input_ids = inputs["input_ids"][0]  # shape: [seq_len]

# Convert to token strings
tokens = tokenizer.convert_ids_to_tokens(input_ids)

# Use last layer embeddings
last_layer = hidden_states[-1][0]  # [seq_len, hidden_dim]

for tok, vec in zip(tokens, last_layer):
    print(f"{clean_token(tok):>12}  ->  {vec.shape}")
