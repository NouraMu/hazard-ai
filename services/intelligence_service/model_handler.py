"""PyTorch model inference for sinkhole detection"""
import json
import torch
import torch.nn.functional as F
import numpy as np
from pathlib import Path
from typing import Tuple, Optional, Dict

try:
    import segmentation_models_pytorch as smp
    HAS_SMP = True
except ImportError:
    HAS_SMP = False

from .config import MODEL_IN


class SinkholeModelHandler:
    """Handles model loading and inference"""
    
    def __init__(self, checkpoint_path: Path, norm_stats_path: Path):
        self.checkpoint_path = checkpoint_path
        self.norm_stats_path = norm_stats_path
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model: Optional[torch.nn.Module] = None
        self.norm_stats: Optional[Dict] = None
        self.model_input_size = MODEL_IN
        
    def load(self) -> Tuple[bool, Optional[str]]:
        """Load model and normalization stats"""
        try:
            # Check if segmentation_models_pytorch is available
            if not HAS_SMP:
                return False, "segmentation_models_pytorch not installed. Run: pip install segmentation-models-pytorch"
            
            # Load checkpoint
            if not self.checkpoint_path.exists():
                return False, f"Model checkpoint not found: {self.checkpoint_path}"
            
            print(f"Loading checkpoint from {self.checkpoint_path}")
            checkpoint = torch.load(self.checkpoint_path, map_location=self.device)
            
            # Extract metadata from checkpoint
            if not isinstance(checkpoint, dict):
                return False, "Invalid checkpoint format: expected dictionary"
            
            encoder_name = checkpoint.get('encoder_name')
            in_channels = int(checkpoint.get('in_channels', 5))
            num_classes = int(checkpoint.get('classes', 1))
            model_input_size = int(checkpoint.get('model_input_size', MODEL_IN))
            
            if not encoder_name:
                return False, "Checkpoint missing 'encoder_name' field"
            
            # Extract state_dict
            if 'state_dict' not in checkpoint:
                return False, "Checkpoint missing 'state_dict' field"
            
            state_dict = checkpoint['state_dict']
            
            # Load normalization stats
            if 'norm_stats' in checkpoint:
                # Use embedded norm_stats
                self.norm_stats = checkpoint['norm_stats']
                print("Using normalization stats from checkpoint")
            else:
                # Load from separate file
                if not self.norm_stats_path.exists():
                    return False, f"Normalization stats not found: {self.norm_stats_path}"
                
                with open(self.norm_stats_path, 'r') as f:
                    self.norm_stats = json.load(f)
                print(f"Loaded normalization stats from {self.norm_stats_path}")
            
            # Update model input size
            self.model_input_size = model_input_size
            
            print(f"Creating model: encoder={encoder_name}, in_channels={in_channels}, classes={num_classes}")
            
            # Create model using segmentation_models_pytorch
            self.model = smp.Unet(
                encoder_name=encoder_name,
                encoder_weights=None,  # We're loading pretrained weights
                in_channels=in_channels,
                classes=num_classes,
                activation=None,  # We'll apply sigmoid manually
            )
            
            # Load state dict
            missing_keys, unexpected_keys = self.model.load_state_dict(state_dict, strict=False)
            
            if missing_keys:
                print(f"Warning: Missing keys in state_dict: {len(missing_keys)} keys")
            if unexpected_keys:
                print(f"Warning: Unexpected keys in state_dict: {len(unexpected_keys)} keys")
            
            self.model.to(self.device)
            self.model.eval()
            
            print(f"✓ Model loaded successfully on {self.device}")
            print(f"✓ Model input size: {self.model_input_size}x{self.model_input_size}")
            
            return True, None
            
        except Exception as e:
            import traceback
            error_msg = f"Model loading failed: {str(e)}\n{traceback.format_exc()}"
            return False, error_msg
    
    def normalize_patch(self, patch: np.ndarray) -> np.ndarray:
        """
        Normalize 5-band patch using training statistics
        
        Args:
            patch: (5, H, W) numpy array
        
        Returns:
            Normalized patch (5, H, W)
        """
        if self.norm_stats is None:
            raise RuntimeError("Normalization stats not loaded")
        
        # Handle different norm_stats formats
        if 'means' in self.norm_stats and 'stds' in self.norm_stats:
            # Format 1: {"means": {"elevation": 123, ...}, "stds": {"elevation": 45, ...}}
            bands = ["elevation", "twi", "horiz_curv", "vert_curv", "sar_vv"]
            means = [self.norm_stats['means'][b] for b in bands]
            stds = [self.norm_stats['stds'][b] for b in bands]
        elif 'mean' in self.norm_stats and 'std' in self.norm_stats:
            # Format 2: {"mean": [123, 456, ...], "std": [45, 67, ...]}
            means = self.norm_stats['mean']
            stds = self.norm_stats['std']
        else:
            raise RuntimeError(f"Unknown norm_stats format. Keys: {list(self.norm_stats.keys())}")
        
        # Convert to numpy arrays
        means = np.array(means, dtype=np.float32).reshape(-1, 1, 1)
        stds = np.array(stds, dtype=np.float32).reshape(-1, 1, 1)
        
        # Replace NaN/Inf with 0
        patch = np.nan_to_num(patch, nan=0.0, posinf=0.0, neginf=0.0)
        
        # Normalize
        normalized = (patch - means) / (stds + 1e-6)
        
        # Clip extreme values
        normalized = np.clip(normalized, -8.0, 8.0)
        
        return normalized.astype(np.float32)
    
    def predict(self, patch: np.ndarray, threshold: float = 0.5) -> Tuple[np.ndarray, float]:
        """
        Run inference on a patch
        
        Args:
            patch: (5, H, W) raw geophysical data
            threshold: Detection threshold [0-1]
        
        Returns:
            - probability_map: (H, W) continuous probability [0-1]
            - confidence: Maximum probability score
        """
        if self.model is None:
            raise RuntimeError("Model not loaded. Call load() first.")
        
        # Store original size
        _, h, w = patch.shape
        
        # Normalize
        norm_patch = self.normalize_patch(patch)
        
        # Convert to tensor
        x = torch.from_numpy(norm_patch).unsqueeze(0).to(self.device)
        
        # Resize to model input size if needed
        if h != self.model_input_size or w != self.model_input_size:
            x = F.interpolate(
                x,
                size=(self.model_input_size, self.model_input_size),
                mode='bilinear',
                align_corners=False
            )
        
        # Inference
        with torch.no_grad():
            logits = self.model(x)  # (1, 1, H, W)
            probs = torch.sigmoid(logits)  # (1, 1, H, W)
            prob_map = probs[0, 0]  # (H, W)
        
        # Resize back to original size
        if prob_map.shape != (h, w):
            prob_tensor = prob_map.unsqueeze(0).unsqueeze(0)
            prob_tensor = F.interpolate(
                prob_tensor,
                size=(h, w),
                mode='bilinear',
                align_corners=False
            )
            prob_map = prob_tensor.squeeze()
        
        # Convert to numpy
        prob_array = prob_map.cpu().numpy()
        
        # Calculate confidence (max probability)
        confidence = float(prob_array.max())
        
        return prob_array, confidence
    
    def is_loaded(self) -> bool:
        """Check if model is ready"""
        return self.model is not None and self.norm_stats is not None
