"""
Method Adapter API

Standardized interface for plugging in reconstruction methods.
All methods must inherit from BaseReconstructor and implement:
  - reconstruct(ktc_data) -> np.ndarray

The adapter ensures uniform input/output regardless of the method internals.
"""

import logging
from abc import ABC, abstractmethod
from typing import Any, Dict, Optional

import numpy as np

from data_loader import KTCData

logger = logging.getLogger(__name__)


class BaseReconstructor(ABC):
    """
    Abstract base class for all EIT reconstruction methods.
    
    Subclasses must implement:
        reconstruct(data: KTCData) -> np.ndarray
    
    The output must be a 256×256 array with pixel labels {0, 1, 2}:
        0 = water (background)
        1 = resistive inclusions
        2 = conductive inclusions
    """
    
    def __init__(self, name: str, config: Optional[Dict[str, Any]] = None):
        self.name = name
        self.config = config or {}
        self.metadata: Dict[str, Any] = {}  # Store runtime info, parameters, etc.
        self.is_trained: bool = False
        
    @abstractmethod
    def reconstruct(self, data: KTCData) -> np.ndarray:
        """
        Reconstruct a 256×256 segmented EIT image from measurement data.
        
        Args:
            data: KTCData object containing currents, voltages, electrode info
            
        Returns:
            256×256 numpy array with values in {0, 1, 2}
        """
        pass
    
    def train(self, training_data: Dict[str, KTCData]) -> None:
        """
        Optional training method using training phantoms.
        Default does nothing (for model-based methods).
        Override for learning-based methods.
        """
        logger.info("[%s] No training required or default train() called.", self.name)
        self.is_trained = True
    
    def preprocess(self, data: KTCData) -> KTCData:
        """
        Optional preprocessing of input data.
        Default returns data unchanged.
        """
        return data
    
    def postprocess(self, reconstruction: np.ndarray) -> np.ndarray:
        """
        Optional postprocessing of reconstruction output.
        Ensures output is properly shaped and labeled.
        """
        # Ensure 256x256
        if reconstruction.shape != (256, 256):
            # Simple resize or crop/pad would go here
            logger.warning(
                "[%s] Output shape %s != (256, 256). Resizing needed.",
                self.name,
                reconstruction.shape,
            )
            # Placeholder: just pad/crop to 256x256
            result = np.zeros((256, 256), dtype=reconstruction.dtype)
            h, w = min(256, reconstruction.shape[0]), min(256, reconstruction.shape[1])
            result[:h, :w] = reconstruction[:h, :w]
            reconstruction = result
        
        # Ensure discrete labels 0, 1, 2
        if reconstruction.dtype != np.uint8 or not np.isin(reconstruction, [0, 1, 2]).all():
            logger.warning("[%s] Discretizing output to labels {0, 1, 2}", self.name)
            # Simple thresholding for 3-class segmentation
            flat = reconstruction.flatten()
            # Use percentiles to map to 3 classes if continuous
            p33, p66 = np.percentile(flat, [33, 66])
            discrete = np.zeros_like(reconstruction, dtype=np.uint8)
            discrete[reconstruction > p33] = 1
            discrete[reconstruction > p66] = 2
            reconstruction = discrete
        
        return reconstruction
    
    def run(self, data: KTCData) -> np.ndarray:
        """
        Full pipeline: preprocess → reconstruct → postprocess.
        Returns validated 256×256 segmentation.
        """
        logger.info("[%s] Running reconstruction for %s", self.name, data.phantom_id)
        
        preprocessed = self.preprocess(data)
        raw_output = self.reconstruct(preprocessed)
        final_output = self.postprocess(raw_output)
        
        return final_output
    
    def get_info(self) -> Dict[str, Any]:
        """Return method metadata for reporting."""
        return {
            "name": self.name,
            "type": self.__class__.__name__,
            "config": self.config,
            "metadata": self.metadata,
            "is_trained": self.is_trained,
        }


class MethodRegistry:
    """Registry for managing available reconstruction methods."""
    
    _methods: Dict[str, type] = {}
    
    @classmethod
    def register(cls, name: str, method_class: type) -> None:
        """Register a method class."""
        if not issubclass(method_class, BaseReconstructor):
            raise ValueError(f"Method must inherit from BaseReconstructor")
        cls._methods[name] = method_class
        logger.info("Registered method: %s", name)
    
    @classmethod
    def get(cls, name: str) -> type:
        """Get method class by name."""
        if name not in cls._methods:
            raise KeyError(f"Method '{name}' not found. Available: {list(cls._methods.keys())}")
        return cls._methods[name]
    
    @classmethod
    def list_methods(cls) -> list:
        """List all registered method names."""
        return list(cls._methods.keys())
    
    @classmethod
    def create(cls, name: str, config: Optional[Dict] = None) -> BaseReconstructor:
        """Instantiate a method by name."""
        method_class = cls.get(name)
        return method_class(name=name, config=config)


def register_method(name: str):
    """Decorator to register a method class."""
    def decorator(cls):
        MethodRegistry.register(name, cls)
        return cls
    return decorator
