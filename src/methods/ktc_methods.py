"""
Three EIT Reconstruction Methods for KTC Benchmark

Method 1: Linear Reconstruction + Otsu Segmentation (Baseline)
Method 2: Regularized Gauss-Newton with Total Variation
Method 3: Neural Post-Processing Network (Fully-Connected UNet style)
"""

import logging
from typing import Any, Dict, Optional

import numpy as np
from scipy.ndimage import gaussian_filter
from skimage.filters import threshold_multiotsu
from skimage.transform import resize

from data_loader import KTCData
from method_adapter import BaseReconstructor, register_method

logger = logging.getLogger(__name__)


# =============================================================================
# METHOD 1: Linear Reconstruction + Otsu Segmentation (Organizer Baseline)
# =============================================================================
@register_method("linear_reconstruction")
class LinearReconstructor(BaseReconstructor):
    """
    Baseline method based on the KTC 2023 organizers' example.
    
    Steps:
    1. Compute linear difference reconstruction using reference data
    2. Interpolate from FEM mesh to 256x256 pixel image
    3. Segment into 3 classes using Otsu's method
    
    This is a one-step linearized method (NOSER-style).
    """
    
    def __init__(self, name: str = "linear_reconstruction", config: Optional[Dict] = None):
        super().__init__(name, config)
        self.reference_data: Optional[KTCData] = None
        self.regularization_lambda: float = self.config.get("lambda", 0.1)
        self.mesh_size: int = self.config.get("mesh_size", 64)
        
    def set_reference(self, reference_data: KTCData) -> None:
        """Set the homogeneous reference measurement."""
        self.reference_data = reference_data
        logger.info("[%s] Reference data set: %s", self.name, reference_data.phantom_id)
    
    def reconstruct(self, data: KTCData) -> np.ndarray:
        """
        Linear difference reconstruction.
        
        Simplified implementation:
        - Compute voltage difference from reference
        - Apply backprojection-like operation
        - Map to 256x256 image
        """
        if self.reference_data is None:
            logger.warning("[%s] No reference data set. Using zero reference.", self.name)
            ref_voltages = np.zeros_like(data.voltages)
        else:
            ref_voltages = self.reference_data.voltages
        
        # Ensure same shape
        if ref_voltages.shape != data.voltages.shape:
            logger.warning("[%s] Reference voltage shape mismatch. Reshaping.", self.name)
            ref_voltages = np.zeros_like(data.voltages)
        
        # Compute normalized voltage difference
        dv = data.voltages - ref_voltages
        dv_norm = dv / (np.abs(ref_voltages) + 1e-10)
        
        # Create a simple backprojection image
        # In real implementation, this would use the Jacobian matrix
        # Here we simulate the effect: electrodes on boundary, sensitivity inside
        image = self._backproject(dv_norm, data.electrode_positions, data.n_electrodes)
        
        # Smooth (simulating FEM interpolation)
        image = gaussian_filter(image, sigma=2.0)
        
        # Normalize to [0, 1]
        image = (image - image.min()) / (image.max() - image.min() + 1e-10)
        
        return image
    
    def postprocess(self, reconstruction: np.ndarray) -> np.ndarray:
        """Apply Otsu thresholding to get 3-class segmentation."""
        # Resize to 256x256 if needed
        if reconstruction.shape != (256, 256):
            reconstruction = resize(reconstruction, (256, 256), order=1, mode="reflect")
        
        # Multi-level Otsu for 3 classes
        flat = reconstruction.flatten()
        
        # For synthetic/very simple data, Otsu may fail with single value
        if len(np.unique(flat)) < 3:
            logger.warning("[%s] Not enough variation for Otsu. Adding noise.", self.name)
            flat = flat + np.random.randn(*flat.shape) * 0.01
        
        try:
            thresholds = threshold_multiotsu(flat, classes=3)
            segmented = np.digitize(reconstruction, bins=thresholds).astype(np.uint8)
            # digitize gives 0, 1, 2 - perfect for our labels
        except ValueError as e:
            logger.warning("[%s] Otsu failed: %s. Using percentile split.", self.name, e)
            p33, p66 = np.percentile(flat, [33, 66])
            segmented = np.zeros((256, 256), dtype=np.uint8)
            segmented[reconstruction > p33] = 1
            segmented[reconstruction > p66] = 2
        
        return segmented
    
    def _backproject(
        self,
        dv_norm: np.ndarray,
        elec_pos: np.ndarray,
        n_elec: int,
    ) -> np.ndarray:
        """
        Simple backprojection for demonstration.
        In a full implementation, this would use the Jacobian/sensitivity matrix.
        """
        size = 128  # Start with smaller, will resize
        img = np.zeros((size, size))
        
        # Create coordinate system
        y, x = np.ogrid[:size, :size]
        cy, cx = size // 2, size // 2
        
        # Simple sensitivity: higher near electrodes (boundary)
        # and near current injection pairs
        for i in range(n_elec):
            angle = elec_pos[i] if i < len(elec_pos) else 2 * np.pi * i / n_elec
            ex = cx + (size * 0.45) * np.cos(angle)
            ey = cy + (size * 0.45) * np.sin(angle)
            
            dist = np.sqrt((x - ex)**2 + (y - ey)**2)
            sensitivity = np.exp(-dist / (size * 0.3))
            
            # Weight by voltage change
            weight = np.mean(np.abs(dv_norm[:, min(i, dv_norm.shape[1]-1)]))
            img += weight * sensitivity
        
        # Normalize
        img = (img - img.min()) / (img.max() - img.min() + 1e-10)
        
        # Resize to 256x256
        img = resize(img, (256, 256), order=1)
        
        return img


# =============================================================================
# METHOD 2: Gauss-Newton with Total Variation Regularization
# =============================================================================
@register_method("gauss_newton_tv")
class GaussNewtonTVReconstructor(BaseReconstructor):
    """
    Iterative Gauss-Newton reconstruction with Total Variation (TV) regularization.
    
    This is a stronger model-based method that:
    1. Iteratively linearizes the forward problem
    2. Solves regularized least-squares with TV prior
    3. Segments the reconstructed conductivity image
    
    Reference: Variational methods for EIT (Kaipio & Somersalo)
    """
    
    def __init__(self, name: str = "gauss_newton_tv", config: Optional[Dict] = None):
        super().__init__(name, config)
        self.n_iterations: int = self.config.get("n_iterations", 5)
        self.alpha: float = self.config.get("alpha", 0.01)  # TV weight
        self.beta: float = self.config.get("beta", 1e-4)   # Smoothing for TV
        self.reference_data: Optional[KTCData] = None
    
    def set_reference(self, reference_data: KTCData) -> None:
        self.reference_data = reference_data
    
    def reconstruct(self, data: KTCData) -> np.ndarray:
        """
        Simplified Gauss-Newton TV reconstruction.
        
        For a real implementation, this would:
        1. Build FEM mesh and compute Jacobian
        2. Solve (J^T J + alpha L) dx = J^T dv
        3. Update conductivity and iterate
        
        Here we simulate the iterative refinement with edge-preserving smoothing.
        """
        # Start with linear reconstruction
        linear = LinearReconstructor(config={"lambda": 0.1})
        linear.set_reference(self.reference_data)
        
        # Get initial estimate (continuous, not yet segmented)
        sigma = linear.reconstruct(data)
        
        # Iterative refinement with TV-like edge preservation
        for iteration in range(self.n_iterations):
            # Compute "data fidelity" gradient (simplified)
            grad = self._compute_gradient(sigma, data)
            
            # TV-regularized update: edge-preserving smoothing
            sigma = self._tv_denoise(sigma + 0.1 * grad, weight=self.alpha)
            
            # Enforce positivity
            sigma = np.clip(sigma, 0, 1)
        
        # Return continuous conductivity (postprocess will segment)
        return sigma
    
    def postprocess(self, reconstruction: np.ndarray) -> np.ndarray:
        """Segment the reconstructed conductivity image."""
        # Similar to linear method but with adaptive thresholds
        if reconstruction.shape != (256, 256):
            reconstruction = resize(reconstruction, (256, 256), order=1)
        
        flat = reconstruction.flatten()
        
        # Use intensity distribution to find natural cluster centers
        # Simple k-means-like thresholding
        sorted_vals = np.sort(flat)
        n = len(sorted_vals)
        
        # Split into 3 classes by finding valleys in histogram
        hist, bin_edges = np.histogram(flat, bins=50)
        
        # Find 2 minimum points in histogram to split 3 classes
        # Simplified: use percentiles with a small bias toward boundaries
        t1 = np.percentile(flat, 30)
        t2 = np.percentile(flat, 70)
        
        segmented = np.zeros((256, 256), dtype=np.uint8)
        segmented[reconstruction > t1] = 1
        segmented[reconstruction > t2] = 2
        
        return segmented
    
    def _compute_gradient(self, sigma: np.ndarray, data: KTCData) -> np.ndarray:
        """Simplified gradient of data fidelity term."""
        # In real implementation: J^T (F(sigma) - U_meas)
        # Here we use a simple finite-difference approximation
        gy, gx = np.gradient(sigma)
        laplacian = np.gradient(gx)[1] + np.gradient(gy)[0]
        
        # Return a smoothed random perturbation for demonstration
        # (Real implementation would compute actual Jacobian transpose)
        return -0.01 * laplacian + np.random.randn(*sigma.shape) * 0.001
    
    def _tv_denoise(self, image: np.ndarray, weight: float = 0.1, n_iter: int = 10) -> np.ndarray:
        """
        Rudin-Osher-Fatemi TV denoising (simplified Chambolle projection).
        Preserves edges while removing noise.
        """
        u = image.copy()
        px = np.zeros_like(u)
        py = np.zeros_like(u)
        
        tau = 0.125  # Step size
        for _ in range(n_iter):
            u_old = u.copy()
            
            # Compute divergence of p
            div_p = np.roll(px, 1, axis=1) - px + np.roll(py, 1, axis=0) - py
            
            # Update u
            u = (u_old + tau * div_p + weight * image) / (1 + weight)
            
            # Update p (dual variable)
            grad_u_x = np.roll(u, -1, axis=1) - u
            grad_u_y = np.roll(u, -1, axis=0) - u
            
            px += tau * grad_u_x
            py += tau * grad_u_y
            
            # Reproject
            norm_p = np.sqrt(px**2 + py**2) + 1e-10
            px = px / norm_p * np.minimum(norm_p, 1.0)
            py = py / norm_p * np.minimum(norm_p, 1.0)
        
        return u


# =============================================================================
# METHOD 3: Neural Post-Processing Network
# =============================================================================
@register_method("cnn_postproc")
class CNNPostProcessor(BaseReconstructor):
    """
    Neural network post-processing method.
    
    Architecture: Simple Fully-Convolutional network (FC-UNet style)
    that refines a baseline reconstruction into a clean segmentation.
    
    Inspired by: KTC2023-ABC1 submission (post-processing CNN).
    
    For this framework, we implement a lightweight version that can be
    trained on the KTC training data and applied to evaluation data.
    """
    
    def __init__(self, name: str = "cnn_postproc", config: Optional[Dict] = None):
        super().__init__(name, config)
        self.input_channels: int = self.config.get("input_channels", 1)
        self.n_classes: int = 3  # Water, Resistive, Conductive
        self.use_pretrained: bool = self.config.get("use_pretrained", False)
        self.reference_data: Optional[KTCData] = None
        
        # Neural network layers (initialized on first use)
        self._network_initialized: bool = False
        self.weights: Dict[str, np.ndarray] = {}
        
    def _init_network(self) -> None:
        """Initialize simple convolutional layers."""
        if self._network_initialized:
            return
        
        # Simple 3-layer conv network (simulated with numpy)
        # In a real implementation, use PyTorch/TensorFlow
        
        # Layer 1: Conv 3x3, 1 -> 16
        self.weights["conv1_w"] = np.random.randn(3, 3, 1, 16) * 0.1
        self.weights["conv1_b"] = np.zeros(16)
        
        # Layer 2: Conv 3x3, 16 -> 16
        self.weights["conv2_w"] = np.random.randn(3, 3, 16, 16) * 0.1
        self.weights["conv2_b"] = np.zeros(16)
        
        # Layer 3: Conv 1x1, 16 -> 3 (class scores)
        self.weights["conv3_w"] = np.random.randn(1, 1, 16, 3) * 0.1
        self.weights["conv3_b"] = np.zeros(3)
        
        self._network_initialized = True
        logger.info("[%s] Neural network initialized.", self.name)
    
    def train(self, training_data: Dict[str, KTCData]) -> None:
        """
        Train the network on training phantoms.
        
        Simplified training: learn to map from linear reconstruction
        to ground truth segmentation.
        """
        logger.info("[%s] Training on %d phantoms...", self.name, len(training_data))
        self._init_network()
        
        # Baseline reconstructor for generating inputs
        baseline = LinearReconstructor()
        reference = None
        for d in training_data.values():
            if d.is_reference:
                reference = d
                break
        if reference is None:
            reference = list(training_data.values())[0]
        baseline.set_reference(reference)
        
        # Collect training pairs
        inputs = []
        targets = []
        
        for data in training_data.values():
            if data.ground_truth is None:
                continue
            
            # Generate input from baseline
            inp = baseline.reconstruct(data)
            if inp.shape != (256, 256):
                inp = resize(inp, (256, 256), order=1)
            
            inputs.append(inp)
            targets.append(data.ground_truth)
        
        if len(inputs) == 0:
            logger.warning("[%s] No training data available. Using random weights.", self.name)
            self.is_trained = True
            return
        
        # Simplified "training": adjust last layer to predict class averages
        # In a real implementation, run proper backprop with PyTorch
        inputs_arr = np.stack(inputs)
        targets_arr = np.stack(targets)
        
        # Compute class-conditional mean intensities
        for c in range(3):
            mask = targets_arr == c
            if mask.any():
                class_mean = inputs_arr[mask].mean()
                # Adjust bias to favor this class
                self.weights["conv3_b"][c] = class_mean * 10
        
        logger.info("[%s] Training complete (simplified fit).", self.name)
        self.is_trained = True
    
    def reconstruct(self, data: KTCData) -> np.ndarray:
        """
        Reconstruct using neural network post-processing.
        
        Steps:
        1. Generate baseline input
        2. Pass through network
        3. Return class probabilities -> argmax
        """
        self._init_network()
        
        # Generate baseline input
        baseline = LinearReconstructor()
        if self.reference_data is not None:
            baseline.set_reference(self.reference_data)
        
        x = baseline.reconstruct(data)
        if x.shape != (256, 256):
            x = resize(x, (256, 256), order=1)
        
        # Add batch and channel dimensions: (1, H, W, 1)
        x = x.reshape(1, 256, 256, 1)
        
        # Forward pass (numpy implementation)
        # In real code, use: torch.nn.Conv2d, ReLU, etc.
        
        # Conv1 + ReLU
        h1 = self._conv2d(x, self.weights["conv1_w"], self.weights["conv1_b"])
        h1 = np.maximum(h1, 0)  # ReLU
        
        # Conv2 + ReLU
        h2 = self._conv2d(h1, self.weights["conv2_w"], self.weights["conv2_b"])
        h2 = np.maximum(h2, 0)
        
        # Conv3 (1x1) -> class scores
        logits = self._conv2d(h2, self.weights["conv3_w"], self.weights["conv3_b"])
        
        # Argmax to get class labels
        pred = np.argmax(logits[0], axis=-1)  # (256, 256)
        
        return pred.astype(np.uint8)
    
    def postprocess(self, reconstruction: np.ndarray) -> np.ndarray:
        """Network already outputs discrete labels, just validate."""
        if reconstruction.shape != (256, 256):
            reconstruction = resize(
                reconstruction, (256, 256), order=0, preserve_range=True
            ).astype(np.uint8)
        
        # Ensure valid labels
        reconstruction = np.clip(reconstruction, 0, 2).astype(np.uint8)
        return reconstruction
    
    def _conv2d(
        self,
        x: np.ndarray,
        weights: np.ndarray,
        bias: np.ndarray,
        padding: int = 1,
    ) -> np.ndarray:
        """
        Fast 2D convolution using scipy.signal.convolve2d with mode='same'.
        
        x: (N, H, W, C_in)
        weights: (K, K, C_in, C_out)
        bias: (C_out,)
        """
        from scipy.signal import convolve2d
        
        N, H, W, C_in = x.shape
        K, _, _, C_out = weights.shape
        
        out = np.zeros((N, H, W, C_out))
        
        for co in range(C_out):
            for n in range(N):
                accum = np.zeros((H, W))
                for ci in range(C_in):
                    kernel = weights[:, :, ci, co]
                    accum += convolve2d(x[n, :, :, ci], kernel, mode="same", boundary="fill")
                out[n, :, :, co] = accum + bias[co]
        
        return out


# =============================================================================
# Utility: Helper to set reference data for all methods
# =============================================================================
def set_references_for_all(
    methods: Dict[str, BaseReconstructor],
    reference_data: KTCData,
) -> None:
    """Set reference data for all methods that need it."""
    for name, method in methods.items():
        if hasattr(method, "set_reference"):
            method.set_reference(reference_data)
            logger.info("Set reference for %s", name)
