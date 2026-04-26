"""
KTC Data Loader

Handles loading of KTC 2023 training and evaluation data.
The dataset contains:
- Training: 5 phantoms (1 homogeneous reference + 4 with inclusions)
- Evaluation: 21 phantoms = 7 levels × 3 samples (A, B, C)

Each phantom includes:
- Measurement data: current patterns and boundary voltages
- Ground truth: 256×256 segmentation (0=water, 1=resistive, 2=conductive)
- Electrode configuration per difficulty level
"""

import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import scipy.io as sio

logger = logging.getLogger(__name__)


@dataclass
class KTCData:
    """Container for a single KTC phantom's data."""
    phantom_id: str           # e.g., "Level1_A", "Training_1"
    level: Optional[int]      # 1-7 for evaluation, None for training
    sample: Optional[str]     # "A", "B", "C" for evaluation
    
    # Electrical measurements
    currents: np.ndarray      # Injection current patterns [n_patterns, n_electrodes]
    voltages: np.ndarray      # Measured voltages [n_patterns, n_electrodes]
    
    # Geometry
    electrode_positions: np.ndarray  # Angular positions of electrodes [n_electrodes]
    n_electrodes: int
    
    # Reconstruction target
    ground_truth: Optional[np.ndarray] = None  # 256×256 segmentation (0,1,2)
    
    # Metadata
    is_training: bool = False
    is_reference: bool = False  # True for homogeneous water phantom
    
    def get_segmentation_mask(self, class_id: int) -> np.ndarray:
        """Extract binary mask for a given class."""
        if self.ground_truth is None:
            raise ValueError("No ground truth available")
        return (self.ground_truth == class_id).astype(np.uint8)


class KTCDatasetLoader:
    """
    Loader for KTC 2023 dataset.
    
    Expected directory structure:
        data_dir/
        ├── Training/
        │   ├── ktc2023_training_data.mat
        │   ├── ktc2023_training_ref.mat
        │   └── ...
        └── Evaluation/
            ├── Level1/
            │   ├── A.mat
            │   ├── B.mat
            │   └── C.mat
            ├── Level2/
            ...
            └── Level7/
    """
    
    # Level → number of active electrodes mapping
    LEVEL_ELECTRODES = {
        1: 32,  # Full data
        2: 30,
        3: 28,
        4: 24,  # From paper
        5: 20,
        6: 24,  # Adjust based on actual data
        7: 16,  # From paper: 27 measurements mentioned but likely 16 electrodes
    }
    
    # Level → measurement count mapping (approximate)
    LEVEL_MEASUREMENTS = {
        1: 2356,
        2: 1920,
        3: 1540,
        4: 1200,
        5: 900,
        6: 700,
        7: 513,
    }
    
    def __init__(self, data_dir: Union[str, Path]):
        self.data_dir = Path(data_dir)
        self.training_dir = self.data_dir / "Training"
        self.evaluation_dir = self.data_dir / "Evaluation"
        
        # Cache
        self._training_data: Dict[str, KTCData] = {}
        self._evaluation_data: Dict[str, KTCData] = {}
        
        logger.info("KTCDatasetLoader initialized: %s", self.data_dir)
    
    def load_training_data(self, reload: bool = False) -> Dict[str, KTCData]:
        """Load all training phantoms."""
        if self._training_data and not reload:
            return self._training_data
        
        logger.info("Loading training data from: %s", self.training_dir)
        
        if not self.training_dir.exists():
            logger.warning("Training directory not found: %s", self.training_dir)
            return {}
        
        # Look for .mat files
        mat_files = list(self.training_dir.glob("*.mat"))
        
        for mat_file in mat_files:
            try:
                data = sio.loadmat(mat_file)
                phantom_id = mat_file.stem
                
                # Parse structure - adjust field names based on actual data format
                ktc_data = self._parse_mat_data(data, phantom_id, is_training=True)
                self._training_data[phantom_id] = ktc_data
                logger.debug("Loaded training phantom: %s", phantom_id)
                
            except Exception as e:
                logger.error("Failed to load %s: %s", mat_file, e)
        
        logger.info("Loaded %d training phantoms", len(self._training_data))
        return self._training_data
    
    def load_evaluation_data(
        self,
        levels: Optional[List[int]] = None,
        samples: Optional[List[str]] = None,
        reload: bool = False,
    ) -> Dict[str, KTCData]:
        """
        Load evaluation phantoms for specified levels and samples.
        
        Args:
            levels: List of difficulty levels (1-7). If None, load all.
            samples: List of samples ("A", "B", "C"). If None, load all.
        """
        if not reload and self._evaluation_data:
            # Filter cached data
            result = {}
            for key, data in self._evaluation_data.items():
                if levels and data.level not in levels:
                    continue
                if samples and data.sample not in samples:
                    continue
                result[key] = data
            return result
        
        levels = levels or list(range(1, 8))
        samples = samples or ["A", "B", "C"]
        
        logger.info("Loading evaluation data: levels=%s, samples=%s", levels, samples)
        
        if not self.evaluation_dir.exists():
            logger.warning("Evaluation directory not found: %s", self.evaluation_dir)
            return {}
        
        for level in levels:
            level_dir = self.evaluation_dir / f"Level{level}"
            if not level_dir.exists():
                logger.warning("Level directory not found: %s", level_dir)
                continue
            
            for sample in samples:
                mat_file = level_dir / f"{sample}.mat"
                if not mat_file.exists():
                    # Try alternative naming
                    alt_files = list(level_dir.glob(f"*{sample}*.mat"))
                    if alt_files:
                        mat_file = alt_files[0]
                    else:
                        logger.warning("Sample file not found: %s", mat_file)
                        continue
                
                try:
                    data = sio.loadmat(mat_file)
                    phantom_id = f"Level{level}_{sample}"
                    
                    ktc_data = self._parse_mat_data(
                        data, phantom_id, level=level, sample=sample
                    )
                    self._evaluation_data[phantom_id] = ktc_data
                    logger.debug("Loaded evaluation phantom: %s", phantom_id)
                    
                except Exception as e:
                    logger.error("Failed to load %s: %s", mat_file, e)
        
        logger.info("Loaded %d evaluation phantoms", len(self._evaluation_data))
        return self._evaluation_data
    
    def get_reference_data(self) -> Optional[KTCData]:
        """Get the homogeneous water reference phantom."""
        training = self.load_training_data()
        
        # Try to find reference/homogeneous phantom
        for key, data in training.items():
            if "ref" in key.lower() or "homogeneous" in key.lower() or data.is_reference:
                return data
        
        # If no explicit reference, return first training phantom
        if training:
            return next(iter(training.values()))
        return None
    
    def _parse_mat_data(
        self,
        mat_data: dict,
        phantom_id: str,
        is_training: bool = False,
        level: Optional[int] = None,
        sample: Optional[str] = None,
    ) -> KTCData:
        """
        Parse MATLAB .mat structure into KTCData.
        
        Note: Field names may vary. Common possibilities:
        - 'U' or 'voltages' for voltage measurements
        - 'I' or 'currents' for current patterns
        - 'ground_truth', 'segmentation', 'target' for labels
        - 'elec_pos', 'electrode_positions' for geometry
        """
        # Try common field names for currents
        currents = self._extract_field(mat_data, ["I", "currents", "Currents", "current_patterns"])
        
        # Try common field names for voltages
        voltages = self._extract_field(mat_data, ["U", "voltages", "Voltages", "measurements"])
        
        # Try common field names for ground truth
        ground_truth = self._extract_field(
            mat_data, 
            ["ground_truth", "segmentation", "target", "label", "seg", "GroundTruth"],
            optional=True
        )
        
        # Try common field names for electrode positions
        elec_pos = self._extract_field(
            mat_data,
            ["elec_pos", "electrode_positions", "angles", "ElectrodePositions"],
            optional=True
        )
        
        # Determine electrode count
        if currents is not None:
            n_electrodes = currents.shape[-1]
        elif voltages is not None:
            n_electrodes = voltages.shape[-1]
        else:
            n_electrodes = self.LEVEL_ELECTRODES.get(level, 32)
        
        # Generate default electrode positions if not provided
        if elec_pos is None:
            elec_pos = np.linspace(0, 2 * np.pi, n_electrodes, endpoint=False)
        
        # Check if reference phantom (homogeneous water)
        is_reference = False
        if ground_truth is not None and is_training:
            # If only one unique value (all water = 0), it's reference
            if len(np.unique(ground_truth)) == 1:
                is_reference = True
        
        return KTCData(
            phantom_id=phantom_id,
            level=level,
            sample=sample,
            currents=currents,
            voltages=voltages,
            electrode_positions=elec_pos,
            n_electrodes=n_electrodes,
            ground_truth=ground_truth,
            is_training=is_training,
            is_reference=is_reference,
        )
    
    def _extract_field(
        self, 
        mat_data: dict, 
        field_names: List[str],
        optional: bool = False
    ) -> Optional[np.ndarray]:
        """Extract a field from MATLAB data trying multiple possible names."""
        for name in field_names:
            if name in mat_data:
                val = mat_data[name]
                # Handle MATLAB struct arrays
                if isinstance(val, np.ndarray) and val.dtype == object:
                    val = val.item()
                return np.array(val)
        
        if not optional:
            logger.warning(
                "Could not find any of fields %s in data. Available: %s",
                field_names,
                list(mat_data.keys())[:20],  # Show first 20 keys
            )
        return None
    
    def get_data_info(self) -> dict:
        """Get summary information about loaded data."""
        training = self.load_training_data()
        evaluation = self.load_evaluation_data()
        
        info = {
            "training_count": len(training),
            "evaluation_count": len(evaluation),
            "levels_available": sorted(set(
                d.level for d in evaluation.values() if d.level is not None
            )),
            "electrode_counts": {},
            "shapes": {},
        }
        
        for name, data in {**training, **evaluation}.items():
            key = f"L{data.level}" if data.level else "Train"
            info["shapes"][name] = {
                "currents": data.currents.shape if data.currents is not None else None,
                "voltages": data.voltages.shape if data.voltages is not None else None,
                "ground_truth": data.ground_truth.shape if data.ground_truth is not None else None,
            }
        
        return info


def create_synthetic_ktc_data(
    level: int = 1,
    sample: str = "A",
    shape: Tuple[int, int] = (256, 256),
    seed: int = 42,
) -> KTCData:
    """
    Create synthetic KTC data for testing when real data is not available.
    
    This generates a simple circular phantom with a few inclusions.
    """
    rng = np.random.RandomState(seed)
    
    n_electrodes = KTCDatasetLoader.LEVEL_ELECTRODES.get(level, 32)
    n_measurements = KTCDatasetLoader.LEVEL_MEASUREMENTS.get(level, 2356)
    
    # Generate electrode positions
    elec_pos = np.linspace(0, 2 * np.pi, n_electrodes, endpoint=False)
    
    # Create synthetic current patterns (adjacent injection)
    n_patterns = min(n_electrodes, 16)
    currents = np.zeros((n_patterns, n_electrodes))
    for i in range(n_patterns):
        currents[i, i] = 1.0
        currents[i, (i + 1) % n_electrodes] = -1.0
    
    # Generate synthetic voltages with some noise
    voltages = rng.randn(n_patterns, n_electrodes) * 0.1
    
    # Create synthetic ground truth segmentation
    h, w = shape
    y, x = np.ogrid[:h, :w]
    cy, cx = h // 2, w // 2
    radius = min(h, w) * 0.4
    
    # Circular tank mask
    dist_from_center = np.sqrt((x - cx)**2 + (y - cy)**2)
    
    # Base: water (0)
    gt = np.zeros(shape, dtype=np.uint8)
    
    # Tank boundary
    mask_tank = dist_from_center < radius
    gt[~mask_tank] = 0  # Outside tank
    
    # Add inclusions based on level and sample
    n_inclusions = min(level, 4)
    
    for i in range(n_inclusions):
        # Random inclusion position
        angle = rng.uniform(0, 2 * np.pi)
        dist = rng.uniform(0, radius * 0.6)
        ix = int(cx + dist * np.cos(angle))
        iy = int(cy + dist * np.sin(angle))
        ir = rng.uniform(radius * 0.1, radius * 0.25)
        
        inclusion_mask = np.sqrt((x - ix)**2 + (y - iy)**2) < ir
        
        # Alternate between resistive (1) and conductive (2)
        inclusion_class = 1 if i % 2 == 0 else 2
        gt[inclusion_mask & mask_tank] = inclusion_class
    
    # Ensure background inside tank is water
    gt[(gt == 0) & mask_tank] = 0
    
    return KTCData(
        phantom_id=f"Level{level}_{sample}",
        level=level,
        sample=sample,
        currents=currents,
        voltages=voltages,
        electrode_positions=elec_pos,
        n_electrodes=n_electrodes,
        ground_truth=gt,
        is_training=False,
        is_reference=False,
    )


if __name__ == "__main__":
    # Test the loader
    logging.basicConfig(level=logging.INFO)
    
    # Try loading real data
    loader = KTCDatasetLoader("data/ktc2023")
    info = loader.get_data_info()
    print("Data info:", info)
    
    # Create synthetic data if no real data
    if info["training_count"] == 0:
        print("\nNo real data found. Creating synthetic data for testing...")
        synth = create_synthetic_ktc_data(level=1, sample="A")
        print(f"Synthetic data: {synth}")
        print(f"Currents shape: {synth.currents.shape}")
        print(f"Voltages shape: {synth.voltages.shape}")
        print(f"Ground truth shape: {synth.ground_truth.shape}")
        print(f"Classes: {np.unique(synth.ground_truth)}")
