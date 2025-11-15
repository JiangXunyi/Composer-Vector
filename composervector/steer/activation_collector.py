"""
Activation collector consumer that safely registers hooks and extracts last-patch activations.
"""
import torch
import torch.nn as nn
import numpy as np
from typing import Dict, List, Any, Optional, Tuple
from contextlib import contextmanager
from composervector.steer.generation import Consumer, GenerationChunk
from composervector.utils.paths import ensure_composer_dir, layer_file
import json
import os


class ActivationCollector:
    """Consumer that collects last-patch activations per layer using forward hooks."""
    
    def __init__(self, 
                 model: nn.Module, 
                 run_ts: str, 
                 composer: str,
                 target_layers: Optional[List[str]] = None,
                 enabled: bool = True):
        """
        Initialize activation collector.
        
        Args:
            model: The NotaGen model
            run_ts: Run timestamp
            composer: Composer name
            target_layers: List of layer names to target (if None, auto-detect)
            enabled: Whether collection is enabled
        """
        self.model = model
        self.run_ts = run_ts
        self.composer = composer
        self.enabled = enabled
        
        # Storage for activations: {layer_name: activation_tensor}
        self.activations: Dict[str, torch.Tensor] = {}
        
        # Hook handles for cleanup
        self.hook_handles: List[torch.utils.hooks.RemovableHandle] = []
        
        # Determine target layers
        self.target_layers = target_layers or self._detect_layers()
        
    def _detect_layers(self) -> List[str]:
        """Auto-detect layers in PatchLevelDecoder for hook registration."""
        layers = []
        
        if hasattr(self.model, 'patch_level_decoder'):
            patch_decoder = self.model.patch_level_decoder
            
            # Access the base GPT2Model
            if hasattr(patch_decoder, 'base') and hasattr(patch_decoder.base, 'h'):
                blocks = patch_decoder.base.h
                
                for i, block in enumerate(blocks):
                    layer_prefix = f"L{i:02d}"
                    
                    # Add block-level activation
                    layers.append(f"{layer_prefix}_Block")
                    
                    # Add attention and MLP if available
                    if hasattr(block, 'attn'):
                        layers.append(f"{layer_prefix}_Attn")
                    if hasattr(block, 'mlp'):
                        layers.append(f"{layer_prefix}_MLP")
                        
        return layers
        
    def _create_hook(self, layer_name: str):
        """Create a forward hook for a specific layer."""
        def hook_fn(module, input, output):
            if not self.enabled:
                return
                
            with torch.no_grad():
                # Handle different output types
                if isinstance(output, tuple):
                    # Take first element for attention layers that return (output, attention_weights)
                    activation = output[0]
                else:
                    activation = output
                    
                # Extract last patch (time dimension = -2, batch = 0)
                if activation.dim() >= 3:  # [batch, seq_len, hidden_size]
                    last_patch_activation = activation[0, -1, :]  # Last patch of first batch
                elif activation.dim() == 2:  # [seq_len, hidden_size]
                    last_patch_activation = activation[-1, :]    # Last patch
                else:
                    # Fallback: flatten whatever we got
                    last_patch_activation = activation.flatten()
                    
                # Move to CPU and flatten to 1D float32
                self.activations[layer_name] = last_patch_activation.cpu().float().flatten()
                
        return hook_fn
        
    def _register_hooks(self):
        """Register forward hooks on target layers."""
        if not self.enabled:
            return
            
        patch_decoder = getattr(self.model, 'patch_level_decoder', None)
        if not patch_decoder:
            print("Warning: patch_level_decoder not found in model")
            return
            
        # Clear any existing hooks
        self._remove_hooks()
        
        if hasattr(patch_decoder, 'base') and hasattr(patch_decoder.base, 'h'):
            blocks = patch_decoder.base.h
            
            for i, block in enumerate(blocks):
                layer_prefix = f"L{i:02d}"
                
                # Register hook on full block
                if f"{layer_prefix}_Block" in self.target_layers:
                    handle = block.register_forward_hook(self._create_hook(f"{layer_prefix}_Block"))
                    self.hook_handles.append(handle)
                    
                # Register hook on attention
                if hasattr(block, 'attn') and f"{layer_prefix}_Attn" in self.target_layers:
                    handle = block.attn.register_forward_hook(self._create_hook(f"{layer_prefix}_Attn"))
                    self.hook_handles.append(handle)
                    
                # Register hook on MLP
                if hasattr(block, 'mlp') and f"{layer_prefix}_MLP" in self.target_layers:
                    handle = block.mlp.register_forward_hook(self._create_hook(f"{layer_prefix}_MLP"))
                    self.hook_handles.append(handle)
        
        print(f"Registered {len(self.hook_handles)} hooks on layers: {self.target_layers}")
        
    def _remove_hooks(self):
        """Remove all registered hooks."""
        for handle in self.hook_handles:
            handle.remove()
        self.hook_handles.clear()
        
    def _save_activations(self):
        """Save collected activations to .npy files."""
        if not self.enabled or not self.activations:
            return
            
        ensure_composer_dir(self.composer, self.run_ts)
        
        saved_files = []
        for layer_name, activation in self.activations.items():
            file_path = layer_file(self.composer, layer_name, self.run_ts)
            
            # Convert to numpy float32 and save
            activation_np = activation.detach().cpu().numpy().astype(np.float32)
            np.save(file_path, activation_np)
            saved_files.append((layer_name, file_path, activation_np.shape))
            
        print(f"Saved {len(saved_files)} activation files:")
        for layer_name, path, shape in saved_files:
            print(f"  {layer_name}: {shape} -> {os.path.basename(path)}")
            
    # Consumer Protocol Implementation
    def on_start(self, metadata: Dict[str, Any]) -> None:
        """Called before generation starts."""
        if self.enabled:
            print(f"Activation collector starting for {self.composer}")
            self.activations.clear()  # Clear any previous activations
            self._register_hooks()
            
    def on_chunk(self, chunk: GenerationChunk) -> None:
        """Called for each generation chunk."""
        # Activations are collected automatically via hooks during forward pass
        # We could update activations here if needed, but hooks handle it
        pass
        
    def on_end(self) -> None:
        """Called after generation ends."""
        if self.enabled:
            try:
                self._save_activations()
            finally:
                self._remove_hooks()  # Always clean up hooks
                print(f"Activation collector cleanup complete")


@contextmanager
def activation_hooks(model: nn.Module, 
                    layer_targets: List[str], 
                    activations_dict: Dict[str, torch.Tensor]):
    """
    Context manager for safe hook registration and cleanup.
    
    Usage:
        activations = {}
        with activation_hooks(model, ['L00_Block', 'L01_Attn'], activations):
            # Forward pass here - activations will be collected
            output = model(input)
        # Hooks are automatically removed
    """
    handles = []
    
    def create_hook(layer_name: str):
        def hook_fn(module, input, output):
            with torch.no_grad():
                if isinstance(output, tuple):
                    activation = output[0]
                else:
                    activation = output
                    
                if activation.dim() >= 3:
                    last_patch = activation[0, -1, :].cpu().float().flatten()
                elif activation.dim() == 2:
                    last_patch = activation[-1, :].cpu().float().flatten()
                else:
                    last_patch = activation.cpu().float().flatten()
                    
                activations_dict[layer_name] = last_patch
        return hook_fn
    
    try:
        # Register hooks
        patch_decoder = getattr(model, 'patch_level_decoder', None)
        if patch_decoder and hasattr(patch_decoder, 'base') and hasattr(patch_decoder.base, 'h'):
            blocks = patch_decoder.base.h
            
            for i, block in enumerate(blocks):
                layer_prefix = f"L{i:02d}"
                
                if f"{layer_prefix}_Block" in layer_targets:
                    handle = block.register_forward_hook(create_hook(f"{layer_prefix}_Block"))
                    handles.append(handle)
                    
                if hasattr(block, 'attn') and f"{layer_prefix}_Attn" in layer_targets:
                    handle = block.attn.register_forward_hook(create_hook(f"{layer_prefix}_Attn"))
                    handles.append(handle)
                    
                if hasattr(block, 'mlp') and f"{layer_prefix}_MLP" in layer_targets:
                    handle = block.mlp.register_forward_hook(create_hook(f"{layer_prefix}_MLP"))
                    handles.append(handle)
        
        yield activations_dict
        
    finally:
        # Clean up hooks
        for handle in handles:
            handle.remove()
