from llama_cpp import Llama

# Initialize the model
llm = Llama(
    model_path="./llama-3.1-8b-Q5_K_M.gguf",
    embedding=True,
    n_gpu_layers=-1,  # Offload to GPU
    verbose=False,
)

text = "The bank of the river is muddy, but the financial bank is closed."

# 1. Tokenize so we can map vectors back to words
tokens = llm.tokenize(text.encode("utf-8"))

# 2. Get embeddings using the 'embed' method
# This returns a list of lists (one vector per token)
# Each vector is 4096 dimensions for Llama 3.1 8B
all_embeddings = llm.embed(text)

print(f"{'Token':<15} | {'Contextual Embedding Snippet'}")
print("-" * 50)

# 3. Print out each token paired with its vector
for i, token_id in enumerate(tokens):
    # Decode token ID to text (e.g., 1234 -> "bank")
    token_str = llm.detokenize([token_id]).decode("utf-8")

    # Get the embedding for this specific token position
    # Llama 3.1 vectors are 4096-dimensional
    vector = all_embeddings[i]

    # Display the first few numbers of the 4096-d vector
    vector_snippet = [round(float(x), 4) for x in vector[:10]]
    print(f"{token_str:<15} | {vector_snippet} ...")

llm.reset()
