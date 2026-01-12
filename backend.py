from flask import Flask, request, jsonify
from flask_cors import CORS
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import numpy as np
from sklearn.decomposition import PCA
import json

app = Flask(__name__)
CORS(app)  # Enable CORS for frontend communication

# Check MPS availability and set device
assert torch.backends.mps.is_available(), "MPS not available"
device = torch.device("mps")

model_path = "./llama-3.2-3b-hf"

# Initialize tokenizer
tokenizer = AutoTokenizer.from_pretrained(
    model_path, fix_mistral_regex=True, local_files_only=True
)

# Initialize model
model = AutoModelForCausalLM.from_pretrained(
    model_path, dtype=torch.float16, local_files_only=True
)
model.to(device)
model.eval()

# Helper function to clean tokens
def clean_token(tok: str) -> str:
    return tok.replace("Ġ", " ")

# Warm-up (CRITICAL for MPS)
print("Warming up model...")
warmup = tokenizer("warm up", return_tensors="pt")
warmup = {k: v.to(device) for k, v in warmup.items()}
with torch.no_grad():
    _ = model(**warmup)
print("Warm-up done")

# Store embeddings for PCA
embedding_store = {}  # {label: embedding_vector}


@app.route('/api/tokenize', methods=['POST'])
def tokenize():
    """Tokenize input text and return tokens with their indices"""
    data = request.json
    text = data.get('text', '')
    
    if not text:
        return jsonify({'error': 'No text provided'}), 400
    
    # Tokenize the text
    inputs = tokenizer(text, return_tensors="pt")
    token_ids = inputs["input_ids"][0].tolist()
    
    # Convert token IDs to strings
    tokens = []
    token_strs = tokenizer.convert_ids_to_tokens(token_ids)
    for i, (token_id, token_str) in enumerate(zip(token_ids, token_strs)):
        tokens.append({
            'index': i,
            'id': int(token_id),
            'text': clean_token(token_str)
        })
    
    return jsonify({'tokens': tokens})


@app.route('/api/embed', methods=['POST'])
def embed():
    """Get embeddings for text and calculate PCA"""
    data = request.json
    text = data.get('text', '')
    selected_indices = data.get('selected_indices', [])
    label = data.get('label', 'Unlabeled')
    
    if not text:
        return jsonify({'error': 'No text provided'}), 400
    
    # Tokenize and get hidden states
    inputs = tokenizer(text, return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}
    
    with torch.no_grad():
        outputs = model(**inputs, output_hidden_states=True)
    
    # Get last layer hidden states (contextualized embeddings)
    hidden_states = outputs.hidden_states
    last_layer = hidden_states[-1][0]  # [seq_len, hidden_dim]
    
    # Convert to numpy
    all_embeddings = last_layer.cpu().numpy()
    
    # Mean pooling on selected tokens
    if selected_indices:
        selected_embeddings = [all_embeddings[i] for i in selected_indices if i < len(all_embeddings)]
        if selected_embeddings:
            mean_embedding = np.mean(selected_embeddings, axis=0)
        else:
            return jsonify({'error': 'Invalid token indices'}), 400
    else:
        # If no specific tokens selected, use mean of all
        mean_embedding = np.mean(all_embeddings, axis=0)
    
    # Store the embedding with its label
    embedding_store[label] = mean_embedding.tolist()
    
    # Perform PCA on all stored embeddings
    if len(embedding_store) >= 1:
        labels = list(embedding_store.keys())
        embeddings_matrix = np.array([embedding_store[l] for l in labels])
        
        # Handle single point case
        if len(labels) == 1:
            points = [{'label': labels[0], 'x': 0.0, 'y': 0.0}]
            variance_explained = []
        else:
            # PCA to 2D
            n_components = min(2, embeddings_matrix.shape[0], embeddings_matrix.shape[1])
            pca = PCA(n_components=n_components)
            pca_result = pca.fit_transform(embeddings_matrix)
            
            # Prepare result
            points = []
            for i, label_name in enumerate(labels):
                point = {
                    'label': label_name,
                    'x': float(pca_result[i][0]) if n_components > 0 else 0.0,
                    'y': float(pca_result[i][1]) if n_components > 1 else 0.0
                }
                points.append(point)
            
            variance_explained = pca.explained_variance_ratio_.tolist() if n_components > 0 else []
        
        return jsonify({
            'points': points,
            'variance_explained': variance_explained
        })
    else:
        return jsonify({'points': [], 'variance_explained': []})


@app.route('/api/points', methods=['GET'])
def get_points():
    """Get all current points with their PCA coordinates"""
    if len(embedding_store) >= 1:
        labels = list(embedding_store.keys())
        embeddings_matrix = np.array([embedding_store[l] for l in labels])
        
        # Handle single point case
        if len(labels) == 1:
            points = [{'label': labels[0], 'x': 0.0, 'y': 0.0}]
        else:
            # PCA to 2D
            n_components = min(2, embeddings_matrix.shape[0], embeddings_matrix.shape[1])
            pca = PCA(n_components=n_components)
            pca_result = pca.fit_transform(embeddings_matrix)
            
            # Prepare result
            points = []
            for i, label_name in enumerate(labels):
                point = {
                    'label': label_name,
                    'x': float(pca_result[i][0]) if n_components > 0 else 0.0,
                    'y': float(pca_result[i][1]) if n_components > 1 else 0.0
                }
                points.append(point)
        
        return jsonify({'points': points})
    else:
        return jsonify({'points': []})


@app.route('/api/clear', methods=['POST'])
def clear():
    """Clear all stored embeddings"""
    global embedding_store
    embedding_store = {}
    return jsonify({'status': 'cleared'})


@app.route('/api/remove', methods=['POST'])
def remove():
    """Remove a specific embedding by label"""
    data = request.json
    label = data.get('label', '')
    
    if label in embedding_store:
        del embedding_store[label]
        
        # Recalculate PCA with remaining embeddings
        if len(embedding_store) >= 1:
            labels = list(embedding_store.keys())
            embeddings_matrix = np.array([embedding_store[l] for l in labels])
            
            # Handle single point case
            if len(labels) == 1:
                points = [{'label': labels[0], 'x': 0.0, 'y': 0.0}]
            else:
                n_components = min(2, embeddings_matrix.shape[0], embeddings_matrix.shape[1])
                pca = PCA(n_components=n_components)
                pca_result = pca.fit_transform(embeddings_matrix)
                
                points = []
                for i, label_name in enumerate(labels):
                    point = {
                        'label': label_name,
                        'x': float(pca_result[i][0]) if n_components > 0 else 0.0,
                        'y': float(pca_result[i][1]) if n_components > 1 else 0.0
                    }
                    points.append(point)
            
            return jsonify({'points': points})
        else:
            return jsonify({'points': []})
    
    return jsonify({'error': 'Label not found'}), 404


if __name__ == '__main__':
    app.run(debug=True, port=5000)
