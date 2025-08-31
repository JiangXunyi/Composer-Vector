# extract activations from ASAP dataset
import pandas as pd
import torch
import os
import glob
from pathlib import Path
import time
from typing import Dict, Any, List, Tuple
from collections import defaultdict
from contextlib import contextmanager

from composerito.models.notagen_config import *
from composerito.models.notagen import NotaGenLMHeadModel, Patchilizer
from transformers import GPT2Config

# M3 model imports
from composerito.models.M3Config import *
from composerito.models.M3 import *
from transformers import BertConfig

# Load dataset metadata
meta_data = pd.read_csv("/deepfreeze/user_shares/xunyijiang/music/datasets/asap-dataset/metadata.csv")

if torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")

# Initialize models based on choice
def load_notagen_model():
    """Load NotaGen model"""
    patchilizer = Patchilizer()

    # Model configuration
    patch_config = GPT2Config(num_hidden_layers=PATCH_NUM_LAYERS,
                              max_length=PATCH_LENGTH,
                              max_position_embeddings=PATCH_LENGTH,
                              n_embd=HIDDEN_SIZE,
                              num_attention_heads=HIDDEN_SIZE // 64,
                              vocab_size=1)

    byte_config = GPT2Config(num_hidden_layers=CHAR_NUM_LAYERS,
                             max_length=PATCH_SIZE + 1,
                             max_position_embeddings=PATCH_SIZE + 1,
                             hidden_size=HIDDEN_SIZE,
                             num_attention_heads=HIDDEN_SIZE // 64,
                             vocab_size=128)

    model = NotaGenLMHeadModel(encoder_config=patch_config, decoder_config=byte_config)
    checkpoint = torch.load(INFERENCE_WEIGHTS_PATH, map_location=torch.device(device))
    model.load_state_dict(checkpoint['model'])
    model = model.to(device)
    model.eval()
    
    return model, patchilizer


def load_m3_model():
    """Load M3 model"""
    patchilizer = M3Patchilizer()
    
    encoder_config = BertConfig(
        vocab_size=1,
        hidden_size=M3_HIDDEN_SIZE,
        num_hidden_layers=PATCH_NUM_LAYERS,
        num_attention_heads=M3_HIDDEN_SIZE // 64,
        intermediate_size=M3_HIDDEN_SIZE * 4,
        max_position_embeddings=PATCH_LENGTH,
    )
    decoder_config = GPT2Config(
        vocab_size=128,
        n_positions=PATCH_SIZE,
        n_embd=M3_HIDDEN_SIZE,
        n_layer=TOKEN_NUM_LAYERS,
        n_head=M3_HIDDEN_SIZE // 64,
        n_inner=M3_HIDDEN_SIZE * 4,
    )
    
    model = M3Model(encoder_config, decoder_config).to(device)
    
    if not os.path.exists(M3_WEIGHTS_PATH):
        raise FileNotFoundError(f"M3 weights not found at {M3_WEIGHTS_PATH}")
    
    checkpoint = torch.load(M3_WEIGHTS_PATH, map_location='cpu')
    if isinstance(checkpoint, dict) and 'model' in checkpoint:
        state_dict = checkpoint['model']
    else:
        state_dict = checkpoint
    
    model.load_state_dict(state_dict, strict=False)
    model.eval()
    
    return model, patchilizer


# Global variables - models will be loaded conditionally
model = None
patchilizer = None

# Output directory
OUTPUT_DIR = "/deepfreeze/xunyijiang/projects/composerito/embedding_composer/asap-dataset"
os.makedirs(OUTPUT_DIR, exist_ok=True)

@contextmanager
def activation_hooks(model, layer_activations: Dict[str, torch.Tensor]):
    """Context manager to register hooks and collect layer activations."""
    handles = []
    
    def create_hook(layer_name: str):
        def hook_fn(module, input, output):
            with torch.no_grad():
                if isinstance(output, dict) and 'last_hidden_state' in output:
                    activation = output['last_hidden_state']
                elif isinstance(output, tuple):
                    activation = output[0]
                else:
                    activation = output
                
                # Pool over sequence dimension: [batch, seq, hidden] -> [batch, hidden]
                if activation.dim() == 3:
                    # Mean pooling over sequence dimension
                    pooled = activation.mean(dim=1)  # [batch, hidden]
                elif activation.dim() == 2:
                    pooled = activation.mean(dim=0, keepdim=True)  # [1, hidden]
                else:
                    pooled = activation.flatten().unsqueeze(0)
                    
                layer_activations[layer_name] = pooled[0].cpu().float()  # [hidden]
        return hook_fn
    
    try:
        # Register hooks on each encoder layer
        if hasattr(model, 'patch_level_decoder'):
            patch_decoder = model.patch_level_decoder
            if hasattr(patch_decoder, 'base') and hasattr(patch_decoder.base, 'h'):
                blocks = patch_decoder.base.h
                for i, block in enumerate(blocks):
                    layer_name = f"layer{i}"
                    handle = block.register_forward_hook(create_hook(layer_name))
                    handles.append(handle)
        
        yield layer_activations
        
    finally:
        # Clean up hooks
        for handle in handles:
            handle.remove()


def extract_composer_prompt_embedding(composer_name: str) -> torch.Tensor:
    """Extract embedding for composer prompt string."""
    prompt = f"%{composer_name}"
    print(f"    Extracting embedding for prompt: '{prompt}'")
    
    # Convert prompt to patches
    prompt_patches = patchilizer.encode_generate(prompt)
    prompt_patches = [item for sublist in prompt_patches for item in sublist]
    
    # Pad to patch size if needed
    remainder = len(prompt_patches) % PATCH_SIZE
    if remainder != 0:
        padding_needed = PATCH_SIZE - remainder
        pad_token = getattr(patchilizer, 'special_token_id', 0)
        prompt_patches.extend([pad_token] * padding_needed)
    
    prompt_tensor = torch.tensor([prompt_patches], device=device)
    prompt_tensor = prompt_tensor.reshape(1, -1, PATCH_SIZE)
    
    # Extract layer-wise activations
    layer_activations = {}
    with activation_hooks(model, layer_activations):
        with torch.no_grad():
            _ = model.patch_level_decoder(prompt_tensor)
    
    return layer_activations


def extract_piece_embeddings(abc_content: str) -> Dict[str, torch.Tensor]:
    """Extract layer-wise embeddings for an ABC piece."""
    print(f"    Converting ABC content (length: {len(abc_content)})")
    
    try:
        # Convert ABC to patches
        abc_patches = patchilizer.encode_generate(abc_content)
        abc_patches = [item for sublist in abc_patches for item in sublist]
        print(f"    ABC patches length: {len(abc_patches)}")
        
        if not abc_patches:
            print(f"    Error: No patches generated from ABC content")
            return {}
        
        # Check token range validity
        min_token = min(abc_patches)
        max_token = max(abc_patches)
        print(f"    Token range: [{min_token}, {max_token}]")
        
        # Validate tokens are in expected range (0-127 for ASCII, plus special tokens)
        invalid_tokens = [t for t in abc_patches if t < 0 or t > 127]
        if invalid_tokens:
            print(f"    Warning: Found {len(invalid_tokens)} invalid tokens")
            print(f"    Sample invalid tokens: {invalid_tokens[:10]}")
            # Filter out invalid tokens
            abc_patches = [t for t in abc_patches if 0 <= t <= 127]
            print(f"    Filtered ABC patches length: {len(abc_patches)}")
        
        if not abc_patches:
            print(f"    Error: No valid tokens after filtering")
            return {}
        
        # Pad to patch size if needed
        remainder = len(abc_patches) % PATCH_SIZE
        if remainder != 0:
            padding_needed = PATCH_SIZE - remainder
            pad_token = getattr(patchilizer, 'special_token_id', 0)
            print(f"    Padding with {padding_needed} tokens (pad_token={pad_token})")
            abc_patches.extend([pad_token] * padding_needed)
        
        abc_tensor = torch.tensor([abc_patches], device=device)
        abc_tensor = abc_tensor.reshape(1, -1, PATCH_SIZE)
        print(f"    ABC tensor shape: {abc_tensor.shape}")
        
        # Extract layer-wise activations
        layer_activations = {}
        with activation_hooks(model, layer_activations):
            with torch.no_grad():
                _ = model.patch_level_decoder(abc_tensor)
        
        print(f"    Extracted {len(layer_activations)} layer activations")
        return layer_activations
        
    except Exception as e:
        print(f"    Error in piece embedding: {e}")
        import traceback
        traceback.print_exc()
        return {}


def extract_m3_composer_prompt_embedding(composer_name: str, m3_model, m3_patchilizer) -> torch.Tensor:
    """Extract M3 embedding for composer prompt string."""
    prompt = f"%{composer_name}"
    print(f"    Extracting M3 embedding for prompt: '{prompt}'")
    
    try:
        # Encode text to tokens
        if hasattr(m3_patchilizer, "encode_generate"):
            raw = m3_patchilizer.encode_generate(prompt)
            if isinstance(raw, (list, tuple)) and len(raw) > 0:
                if isinstance(raw[0], (list, tuple)):
                    tokens = [t for seg in raw for t in seg]
                else:
                    tokens = list(raw)
            else:
                return {}
        else:
            raw_tokens = m3_patchilizer.encode(prompt, add_special_patches=True)
            if isinstance(raw_tokens, (list, tuple)) and len(raw_tokens) > 0:
                if isinstance(raw_tokens[0], (list, tuple)):
                    tokens = [t for seg in raw_tokens for t in seg]
                else:
                    tokens = list(raw_tokens)
            else:
                return {}
        
        if not tokens:
            return {}
        
        # Pad to PATCH_SIZE multiple and reshape
        rem = len(tokens) % PATCH_SIZE
        if rem != 0:
            pad_id = getattr(m3_patchilizer, "special_token_id", 0)
            tokens += [pad_id] * (PATCH_SIZE - rem)
        
        # Limit sequence length
        max_tokens = PATCH_LENGTH * PATCH_SIZE
        if len(tokens) > max_tokens:
            tokens = tokens[:max_tokens]
        
        # Create tensors
        patches = torch.tensor(tokens, dtype=torch.long, device=device).view(1, -1, PATCH_SIZE)
        masks = torch.ones(patches.shape[:2], dtype=torch.long, device=device)
        
        # Forward pass - get last layer only
        with torch.no_grad():
            out = m3_model.encoder(patches, masks)
            if isinstance(out, dict) and "last_hidden_state" in out:
                hidden_states = out["last_hidden_state"]  # (1, N, H)
            else:
                hidden_states = out
            
            # Pool over sequence dimension
            if hidden_states.dim() == 3:
                embedding = hidden_states.mean(dim=1)[0]  # (H,)
            else:
                embedding = hidden_states[0]
        
        # Return in the same format as NotaGen (single layer)
        return {"layer11": embedding.cpu().float()}  # Use layer11 as the last layer
        
    except Exception as e:
        print(f"    Error in M3 composer prompt embedding: {e}")
        return {}


def extract_m3_piece_embeddings(abc_content: str, m3_model, m3_patchilizer) -> Dict[str, torch.Tensor]:
    """Extract M3 embeddings for an ABC piece (last layer only)."""
    print(f"    Converting ABC content with M3 (length: {len(abc_content)})")
    
    try:
        # Encode text to tokens
        if hasattr(m3_patchilizer, "encode_generate"):
            raw = m3_patchilizer.encode_generate(abc_content)
            if isinstance(raw, (list, tuple)) and len(raw) > 0:
                if isinstance(raw[0], (list, tuple)):
                    tokens = [t for seg in raw for t in seg]
                else:
                    tokens = list(raw)
            else:
                return {}
        else:
            raw_tokens = m3_patchilizer.encode(abc_content, add_special_patches=True)
            if isinstance(raw_tokens, (list, tuple)) and len(raw_tokens) > 0:
                if isinstance(raw_tokens[0], (list, tuple)):
                    tokens = [t for seg in raw_tokens for t in seg]
                else:
                    tokens = list(raw_tokens)
            else:
                return {}
        
        if not tokens:
            return {}
        
        print(f"    M3 tokens length: {len(tokens)}")
        
        # Pad to PATCH_SIZE multiple and reshape
        rem = len(tokens) % PATCH_SIZE
        if rem != 0:
            pad_id = getattr(m3_patchilizer, "special_token_id", 0)
            tokens += [pad_id] * (PATCH_SIZE - rem)
        
        # Limit sequence length
        max_tokens = PATCH_LENGTH * PATCH_SIZE
        if len(tokens) > max_tokens:
            tokens = tokens[:max_tokens]
        
        # Create tensors
        patches = torch.tensor(tokens, dtype=torch.long, device=device).view(1, -1, PATCH_SIZE)
        masks = torch.ones(patches.shape[:2], dtype=torch.long, device=device)
        
        print(f"    M3 tensor shape: {patches.shape}")
        
        # Forward pass - get last layer only
        with torch.no_grad():
            out = m3_model.encoder(patches, masks)
            if isinstance(out, dict) and "last_hidden_state" in out:
                hidden_states = out["last_hidden_state"]  # (1, N, H)
            else:
                hidden_states = out
            
            # Pool over sequence dimension
            if hidden_states.dim() == 3:
                embedding = hidden_states.mean(dim=1)[0]  # (H,)
            else:
                embedding = hidden_states[0]
        
        # Return in the same format as NotaGen (single layer)
        result = {"layer11": embedding.cpu().float()}  # Use layer11 as the last layer
        print(f"    Extracted M3 embedding shape: {embedding.shape}")
        return result
        
    except Exception as e:
        print(f"    Error in M3 piece embedding: {e}")
        import traceback
        traceback.print_exc()
        return {}


def find_abc_files() -> List[Tuple[str, str, str]]:
    """Find all ABC files in the ASAP dataset."""
    base_path = "/deepfreeze/user_shares/xunyijiang/music/datasets/asap-dataset"
    abc_files = []
    
    # Load metadata to get additional information
    meta_data = pd.read_csv("/deepfreeze/user_shares/xunyijiang/music/datasets/asap-dataset/metadata.csv")
    
    # Search for xml_score.abc files
    pattern = os.path.join(base_path, "**", "xml_score.abc", "xml_score.abc")
    for file_path in glob.glob(pattern, recursive=True):
        # Extract composer and piece info from path
        path_parts = Path(file_path).parts
        
        # Find the part that contains the composer info
        # Path structure: .../asap-dataset/Composer/Genre/piece_folder/xml_score.abc/xml_score.abc
        for i, part in enumerate(path_parts):
            if part == "asap-dataset" and i + 1 < len(path_parts):
                composer = path_parts[i + 1]  # The folder right after asap-dataset
                
                # Generate piece_id from the full path structure
                if i + 3 < len(path_parts):
                    genre = path_parts[i + 2]
                    piece_folder = path_parts[i + 3]
                    piece_id = f"{composer}_{genre}_{piece_folder}"
                else:
                    piece_id = composer
                
                abc_files.append((composer, piece_id, file_path))
                break
    
    return abc_files


def main():
    """Main extraction function."""
    global model, patchilizer
    
    print("=== ASAP Dataset Activation Extraction ===")
    print(f"Output directory: {OUTPUT_DIR}")
    
    # Load NotaGen model
    if model is None:
        print("Loading NotaGen model...")
        model, patchilizer = load_notagen_model()
        print(f"Model loaded with {sum(p.numel() for p in model.parameters() if p.requires_grad):,} parameters")
    
    # Find all ABC files
    abc_files = find_abc_files()
    print(f"Found {len(abc_files)} ABC files")
    
    if not abc_files:
        print("No ABC files found. Please check the dataset path.")
        return
    
    # Initialize result structure
    result = {
        "meta": {
            "model_checkpoint": INFERENCE_WEIGHTS_PATH,
            "hidden_size": HIDDEN_SIZE,
            "patch_len": PATCH_LENGTH,
            "char_len": PATCH_SIZE + 1,
            "encoder_layers": PATCH_NUM_LAYERS,
            "decoder_layers": CHAR_NUM_LAYERS,
            "created_utc": int(time.time()),
        },
        "composer_prompt": {},
        "layers": {f"layer{i}": defaultdict(dict) for i in range(PATCH_NUM_LAYERS)}
    }
    
    # Group files by composer
    composer_files = defaultdict(list)
    for composer, piece_id, file_path in abc_files:
        composer_files[composer].append((piece_id, file_path))
    
    print(f"Found composers: {list(composer_files.keys())}")
    
    # Process each composer
    for composer, pieces in composer_files.items():
        print(f"\n--- Processing composer: {composer} ({len(pieces)} pieces) ---")
        
        # Extract composer prompt embedding
        try:
            composer_embedding = extract_composer_prompt_embedding(composer)
            result["composer_prompt"][composer] = composer_embedding
        except Exception as e:
            print(f"✗ Failed to extract composer prompt for {composer}: {e}")
            continue
        
        # Process each piece
        for piece_id, file_path in pieces:
            print(f"  Processing piece: {piece_id}")
            
            try:
                # Read ABC content
                with open(file_path, 'r', encoding='utf-8') as f:
                    abc_content = f.read()
                
                if not abc_content.strip():
                    print(f"    ⚠ Empty ABC file: {file_path}")
                    continue
                
                # Extract piece embeddings
                piece_embeddings = extract_piece_embeddings(abc_content)
                
                # Store in result structure
                for layer_name, embedding in piece_embeddings.items():
                    if layer_name in result["layers"]:
                        result["layers"][layer_name][composer][piece_id] = embedding
                
                print(f"    ✓ Extracted {len(piece_embeddings)} layer embeddings")
                
                # Clean up GPU memory periodically
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                
            except Exception as e:
                print(f"    ✗ Failed to process {piece_id}: {e}")
                continue
    
    # Save results
    output_file = os.path.join(OUTPUT_DIR, "asap_embeddings.pth")
    torch.save(result, output_file)
    print(f"\n✓ Results saved to: {output_file}")
    
    # Print summary
    print("\n=== Summary ===")
    print(f"Composers processed: {len(result['composer_prompt'])}")
    total_pieces = sum(len(composer_data) for layer_data in result['layers'].values() 
                      for composer_data in layer_data.values())
    print(f"Total piece embeddings: {total_pieces}")
    print(f"Layers: {len(result['layers'])}")
    print(f"Hidden size: {HIDDEN_SIZE}")


def test_one_per_composer():
    """Test function to process one piece per composer for verification."""
    global model, patchilizer
    
    print("=== ASAP Dataset Test - One Per Composer ===")
    print(f"Output directory: {OUTPUT_DIR}")
    
    # Load NotaGen model
    if model is None:
        print("Loading NotaGen model...")
        model, patchilizer = load_notagen_model()
        print(f"Model loaded with {sum(p.numel() for p in model.parameters() if p.requires_grad):,} parameters")
    
    # Find all ABC files without loading model
    abc_files = find_abc_files()
    print(f"Found {len(abc_files)} ABC files")
    
    if not abc_files:
        print("No ABC files found. Please check the dataset path.")
        return
    
    # Group files by composer
    composer_files = defaultdict(list)
    for composer, piece_id, file_path in abc_files:
        composer_files[composer].append((piece_id, file_path))
    
    print(f"Found composers: {list(composer_files.keys())}")
    print(f"Composers count: {[(c, len(pieces)) for c, pieces in composer_files.items()]}")
    
    # Initialize result structure
    result = {
        "meta": {
            "model_checkpoint": INFERENCE_WEIGHTS_PATH,
            "hidden_size": HIDDEN_SIZE,
            "patch_len": PATCH_LENGTH,
            "char_len": PATCH_SIZE + 1,
            "encoder_layers": PATCH_NUM_LAYERS,
            "decoder_layers": CHAR_NUM_LAYERS,
            "created_utc": int(time.time()),
        },
        "composer_prompt": {},
        "layers": {f"layer{i}": defaultdict(dict) for i in range(PATCH_NUM_LAYERS)}
    }
    
    # Process just one piece per composer
    for composer, pieces in composer_files.items():
        print(f"\n--- Testing composer: {composer} (1/{len(pieces)} pieces) ---")
        
        # Extract composer prompt embedding
        try:
            composer_embedding = extract_composer_prompt_embedding(composer)
            result["composer_prompt"][composer] = composer_embedding
            
            # Check the structure of composer embedding
            if isinstance(composer_embedding, dict):
                layer_shapes = {k: v.shape for k, v in composer_embedding.items()}
                print(f"✓ Composer prompt embeddings: {layer_shapes}")
            else:
                print(f"✓ Composer prompt embedding shape: {composer_embedding.shape}")
        except Exception as e:
            print(f"✗ Failed to extract composer prompt for {composer}: {e}")
            import traceback
            traceback.print_exc()
            continue
        
        # Process just the first piece
        piece_id, file_path = pieces[0]
        print(f"  Testing piece: {piece_id}")
        
        try:
            # Read ABC content
            with open(file_path, 'r', encoding='utf-8') as f:
                abc_content = f.read()
            
            if not abc_content.strip():
                print(f"    ⚠ Empty ABC file: {file_path}")
                continue
            
            print(f"    ABC content length: {len(abc_content)} chars")
            print(f"    ABC preview: {abc_content[:100]}...")
            
            # Extract piece embeddings
            piece_embeddings = extract_piece_embeddings(abc_content)
            
            # Store in result structure and show shapes
            layer_shapes = {}
            for layer_name, embedding in piece_embeddings.items():
                if layer_name in result["layers"]:
                    result["layers"][layer_name][composer][piece_id] = embedding
                    layer_shapes[layer_name] = embedding.shape
            
            print(f"    ✓ Extracted {len(piece_embeddings)} layer embeddings")
            print(f"    Layer shapes: {layer_shapes}")
            
            # Clean up GPU memory
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            
        except Exception as e:
            print(f"    ✗ Failed to process {piece_id}: {e}")
            import traceback
            traceback.print_exc()
            continue
    
    # Save test results
    output_file = os.path.join(OUTPUT_DIR, "asap_embeddings_test.pth")
    torch.save(result, output_file)
    print(f"\n✓ Test results saved to: {output_file}")
    
    # Print summary
    print("\n=== Test Summary ===")
    print(f"Composers processed: {len(result['composer_prompt'])}")
    
    for layer_name, layer_data in result['layers'].items():
        total_pieces = sum(len(composer_data) for composer_data in layer_data.values())
        print(f"{layer_name}: {total_pieces} pieces across {len(layer_data)} composers")
    
    print(f"Hidden size: {HIDDEN_SIZE}")
    
    # Show structure details
    print("\n=== Structure Verification ===")
    for composer in result['composer_prompt']:
        print(f"Composer {composer}:")
        composer_emb = result['composer_prompt'][composer]
        if isinstance(composer_emb, dict):
            for layer, tensor in composer_emb.items():
                print(f"  Prompt {layer}: {tensor.shape}")
        
        # Show first layer piece embeddings
        first_layer = f"layer0"
        if first_layer in result['layers'] and composer in result['layers'][first_layer]:
            pieces = result['layers'][first_layer][composer]
            for piece_id, tensor in pieces.items():
                print(f"  Piece {piece_id} {first_layer}: {tensor.shape}")
                break  # Just show one piece


def main_m3():
    """Main extraction function using M3 model."""
    print("=== ASAP Dataset Activation Extraction (M3 Model) ===")
    print(f"Output directory: {OUTPUT_DIR}")
    
    # Load M3 model
    print("Loading M3 model...")
    m3_model, m3_patchilizer = load_m3_model()
    print(f"M3 model loaded with {sum(p.numel() for p in m3_model.parameters()):,} parameters")
    
    # Find all ABC files
    abc_files = find_abc_files()
    print(f"Found {len(abc_files)} ABC files")
    
    if not abc_files:
        print("No ABC files found. Please check the dataset path.")
        return
    
    # Initialize result structure (same format as NotaGen)
    result = {
        "meta": {
            "model_checkpoint": M3_WEIGHTS_PATH,
            "hidden_size": M3_HIDDEN_SIZE,
            "patch_len": PATCH_LENGTH,
            "char_len": PATCH_SIZE + 1,
            "encoder_layers": 1,  # Only last layer
            "decoder_layers": TOKEN_NUM_LAYERS,
            "created_utc": int(time.time()),
            "model_type": "M3",
        },
        "composer_prompt": {},
        "layers": {"layer11": defaultdict(dict)}  # Only last layer
    }
    
    # Group files by composer
    composer_files = defaultdict(list)
    for composer, piece_id, file_path in abc_files:
        composer_files[composer].append((piece_id, file_path))
    
    print(f"Found composers: {list(composer_files.keys())}")
    
    # Process each composer
    for composer, pieces in composer_files.items():
        print(f"\n--- Processing composer: {composer} ({len(pieces)} pieces) ---")
        
        # Extract composer prompt embedding
        try:
            composer_embedding = extract_m3_composer_prompt_embedding(composer, m3_model, m3_patchilizer)
            result["composer_prompt"][composer] = composer_embedding
        except Exception as e:
            print(f"✗ Failed to extract M3 composer prompt for {composer}: {e}")
            continue
        
        # Process each piece
        for piece_id, file_path in pieces:
            print(f"  Processing piece: {piece_id}")
            
            try:
                # Read ABC content
                with open(file_path, 'r', encoding='utf-8') as f:
                    abc_content = f.read()
                
                if not abc_content.strip():
                    print(f"    ⚠ Empty ABC file: {file_path}")
                    continue
                
                # Extract piece embeddings
                piece_embeddings = extract_m3_piece_embeddings(abc_content, m3_model, m3_patchilizer)
                
                # Store in result structure
                for layer_name, embedding in piece_embeddings.items():
                    if layer_name in result["layers"]:
                        result["layers"][layer_name][composer][piece_id] = embedding
                
                print(f"    ✓ Extracted M3 embedding")
                
                # Clean up GPU memory periodically
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                
            except Exception as e:
                print(f"    ✗ Failed to process {piece_id}: {e}")
                continue
    
    # Save results
    output_file = os.path.join(OUTPUT_DIR, "asap_embeddings_m3.pth")
    torch.save(result, output_file)
    print(f"\n✓ M3 results saved to: {output_file}")
    
    # Print summary
    print("\n=== M3 Summary ===")
    print(f"Composers processed: {len(result['composer_prompt'])}")
    total_pieces = sum(len(composer_data) for layer_data in result['layers'].values() 
                      for composer_data in layer_data.values())
    print(f"Total piece embeddings: {total_pieces}")
    print(f"Hidden size: {M3_HIDDEN_SIZE}")


def test_one_per_composer_m3():
    """Test function using M3 model to process one piece per composer for verification."""
    print("=== ASAP Dataset Test - One Per Composer (M3 Model) ===")
    print(f"Output directory: {OUTPUT_DIR}")
    
    # Load M3 model
    print("Loading M3 model...")
    m3_model, m3_patchilizer = load_m3_model()
    print(f"M3 model loaded with {sum(p.numel() for p in m3_model.parameters()):,} parameters")
    
    # Find all ABC files
    abc_files = find_abc_files()
    print(f"Found {len(abc_files)} ABC files")
    
    if not abc_files:
        print("No ABC files found. Please check the dataset path.")
        return
    
    # Group files by composer
    composer_files = defaultdict(list)
    for composer, piece_id, file_path in abc_files:
        composer_files[composer].append((piece_id, file_path))
    
    print(f"Found composers: {list(composer_files.keys())}")
    
    # Initialize result structure
    result = {
        "meta": {
            "model_checkpoint": M3_WEIGHTS_PATH,
            "hidden_size": M3_HIDDEN_SIZE,
            "patch_len": PATCH_LENGTH,
            "char_len": PATCH_SIZE + 1,
            "encoder_layers": 1,  # Only last layer
            "decoder_layers": TOKEN_NUM_LAYERS,
            "created_utc": int(time.time()),
            "model_type": "M3",
        },
        "composer_prompt": {},
        "layers": {"layer11": defaultdict(dict)}  # Only last layer
    }
    
    # Process just one piece per composer
    for composer, pieces in composer_files.items():
        print(f"\n--- Testing M3 composer: {composer} (1/{len(pieces)} pieces) ---")
        
        # Extract composer prompt embedding
        try:
            composer_embedding = extract_m3_composer_prompt_embedding(composer, m3_model, m3_patchilizer)
            result["composer_prompt"][composer] = composer_embedding
            
            if isinstance(composer_embedding, dict):
                layer_shapes = {k: v.shape for k, v in composer_embedding.items()}
                print(f"✓ M3 Composer prompt embeddings: {layer_shapes}")
        except Exception as e:
            print(f"✗ Failed to extract M3 composer prompt for {composer}: {e}")
            continue
        
        # Process just the first piece
        piece_id, file_path = pieces[0]
        print(f"  Testing M3 piece: {piece_id}")
        
        try:
            # Read ABC content
            with open(file_path, 'r', encoding='utf-8') as f:
                abc_content = f.read()
            
            if not abc_content.strip():
                print(f"    ⚠ Empty ABC file: {file_path}")
                continue
            
            # Extract piece embeddings
            piece_embeddings = extract_m3_piece_embeddings(abc_content, m3_model, m3_patchilizer)
            
            # Store in result structure and show shapes
            layer_shapes = {}
            for layer_name, embedding in piece_embeddings.items():
                if layer_name in result["layers"]:
                    result["layers"][layer_name][composer][piece_id] = embedding
                    layer_shapes[layer_name] = embedding.shape
            
            print(f"    ✓ Extracted M3 embedding")
            print(f"    Layer shapes: {layer_shapes}")
            
            # Clean up GPU memory
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            
        except Exception as e:
            print(f"    ✗ Failed to process M3 {piece_id}: {e}")
            continue
    
    # Save test results
    output_file = os.path.join(OUTPUT_DIR, "asap_embeddings_test_m3.pth")
    torch.save(result, output_file)
    print(f"\n✓ M3 Test results saved to: {output_file}")
    
    # Print summary
    print("\n=== M3 Test Summary ===")
    print(f"Composers processed: {len(result['composer_prompt'])}")
    
    for layer_name, layer_data in result['layers'].items():
        total_pieces = sum(len(composer_data) for composer_data in layer_data.values())
        print(f"{layer_name}: {total_pieces} pieces across {len(layer_data)} composers")
    
    print(f"Hidden size: {M3_HIDDEN_SIZE}")


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        if sys.argv[1] == "--test":
            test_one_per_composer()
        elif sys.argv[1] == "--m3":
            main_m3()
        elif sys.argv[1] == "--test-m3":
            test_one_per_composer_m3()
        else:
            print("Usage:")
            print("  python extract_activations_asap.py           # NotaGen model (all pieces)")
            print("  python extract_activations_asap.py --test    # NotaGen model (test - one per composer)")
            print("  python extract_activations_asap.py --m3      # M3 model (all pieces)")
            print("  python extract_activations_asap.py --test-m3 # M3 model (test - one per composer)")
    else:
        main()
    
    