"""
Base model interface for image colorization.
"""

from abc import ABC, abstractmethod
import numpy as np
from typing import Optional, Dict, Any
import cv2


class BaseColorizer(ABC):
    """Base class for all colorization models."""
    
    def __init__(self, name: str = "BaseColorizer"):
        self.name = name
        self.is_trained = False
        self.model_params = {}
    
    @abstractmethod
    def preprocess(self, image: np.ndarray) -> np.ndarray:
        """Preprocess input image for colorization."""
        pass
    
    @abstractmethod
    def colorize(self, image: np.ndarray) -> np.ndarray:
        """Colorize the input image."""
        pass
    
    @abstractmethod
    def postprocess(self, image: np.ndarray) -> np.ndarray:
        """Postprocess the colorized image."""
        pass
    
    def process(self, image: np.ndarray) -> np.ndarray:
        """Complete processing pipeline."""
        preprocessed = self.preprocess(image)
        colorized = self.colorize(preprocessed)
        return self.postprocess(colorized)
    
    def set_parameters(self, params: Dict[str, Any]) -> None:
        """Set model parameters."""
        self.model_params.update(params)
    
    def get_parameters(self) -> Dict[str, Any]:
        """Get current model parameters."""
        return self.model_params.copy()
    
    def validate_input(self, image: np.ndarray) -> bool:
        """Validate input image format."""
        if image is None:
            return False
        
        if len(image.shape) not in [2, 3]:
            return False
        
        if len(image.shape) == 3 and image.shape[2] not in [1, 3]:
            return False
        
        return True
    
    def get_supported_formats(self) -> list:
        """Get supported input image formats."""
        return ['grayscale', 'rgb']
    
    def get_domain_info(self) -> Dict[str, Any]:
        """Get information about the domain this model handles."""
        return {
            'name': self.name,
            'description': f"Colorizer for {self.name} domain",
            'supported_formats': self.get_supported_formats(),
            'is_trained': self.is_trained
        }


class ModelRegistry:
    """Registry for managing different colorization models."""
    
    def __init__(self):
        self.models = {}
    
    def register(self, name: str, model: BaseColorizer) -> None:
        """Register a colorization model."""
        self.models[name] = model
    
    def get_model(self, name: str) -> Optional[BaseColorizer]:
        """Get a registered model by name."""
        return self.models.get(name)
    
    def list_models(self) -> list:
        """List all registered models."""
        return list(self.models.keys())
    
    def get_model_info(self, name: str) -> Optional[Dict[str, Any]]:
        """Get information about a specific model."""
        model = self.get_model(name)
        if model:
            return model.get_domain_info()
        return None
    
    def get_all_model_info(self) -> Dict[str, Dict[str, Any]]:
        """Get information about all registered models."""
        return {name: model.get_domain_info() for name, model in self.models.items()}



