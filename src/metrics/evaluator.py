"""
Evaluation Metrics for KTC Benchmark

Implements:
1. Official KTC scoring: SSIM-based measure with failure detection
2. Complementary metrics: Dice, IoU, Runtime, Classification accuracy
"""

import logging
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from skimage.metrics import structural_similarity as ssim

logger = logging.getLogger(__name__)


class KTCMetricEvaluator:
    """
    Evaluates reconstructions using official + complementary metrics.
    """
    
    # Class definitions
    CLASS_NAMES = {0: "Water", 1: "Resistive", 2: "Conductive"}
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or {}
        self.ssim_window_size: int = self.config.get("ssim_window_size", 7)
        self.failure_threshold: float = self.config.get("failure_threshold", 0.1)
    
    def evaluate(
        self,
        prediction: np.ndarray,
        ground_truth: np.ndarray,
        runtime: Optional[float] = None,
    ) -> Dict[str, float]:
        """
        Compute all metrics for a single reconstruction.
        
        Args:
            prediction: 256x256 predicted segmentation {0, 1, 2}
            ground_truth: 256x256 ground truth segmentation {0, 1, 2}
            runtime: Reconstruction time in seconds
            
        Returns:
            Dictionary of metric_name -> value
        """
        metrics = {}
        
        # Official KTC metrics
        metrics["official_score"] = self.official_ktc_score(prediction, ground_truth)
        metrics["ssim_conductive"] = self.ssim_conductive(prediction, ground_truth)
        metrics["ssim_resistive"] = self.ssim_resistive(prediction, ground_truth)
        
        # Class-wise metrics
        for class_id in [0, 1, 2]:
            prefix = f"class_{class_id}"
            metrics[f"{prefix}_dice"] = self.dice_score(prediction, ground_truth, class_id)
            metrics[f"{prefix}_iou"] = self.iou_score(prediction, ground_truth, class_id)
            metrics[f"{prefix}_precision"] = self.precision(prediction, ground_truth, class_id)
            metrics[f"{prefix}_recall"] = self.recall(prediction, ground_truth, class_id)
        
        # Overall segmentation quality
        metrics["mean_dice"] = np.mean([
            metrics[f"class_{c}_dice"] for c in [0, 1, 2]
        ])
        metrics["macro_iou"] = np.mean([
            metrics[f"class_{c}_iou"] for c in [0, 1, 2]
        ])
        metrics["pixel_accuracy"] = self.pixel_accuracy(prediction, ground_truth)
        
        # Runtime
        if runtime is not None:
            metrics["runtime_seconds"] = runtime
        
        # Failure detection (from official scoring)
        metrics["is_failure"] = self.is_failure(prediction, ground_truth)
        
        return metrics
    
    def official_ktc_score(
        self,
        prediction: np.ndarray,
        ground_truth: np.ndarray,
    ) -> float:
        """
        Official KTC scoring: SSIM-based with failure detection.
        
        Based on paper:
        - Compute SSIM separately for conductive and non-conductive inclusions
        - Detect failures (clearly wrong reconstructions get 0)
        - Sum across samples and levels
        """
        # Check for complete failure
        if self.is_failure(prediction, ground_truth):
            return 0.0
        
        # SSIM for conductive (class 2)
        ssim_c = self._ssim_for_class(prediction, ground_truth, class_id=2)
        
        # SSIM for non-conductive = resistive (class 1) + water (class 0)
        # Paper says "non-conductive" which includes water
        ssim_nc = self._ssim_for_class(prediction, ground_truth, class_id=1)
        
        # Combined score
        score = ssim_c + ssim_nc
        
        return float(score)
    
    def ssim_conductive(
        self,
        prediction: np.ndarray,
        ground_truth: np.ndarray,
    ) -> float:
        """SSIM for conductive inclusions (class 2)."""
        return self._ssim_for_class(prediction, ground_truth, class_id=2)
    
    def ssim_resistive(
        self,
        prediction: np.ndarray,
        ground_truth: np.ndarray,
    ) -> float:
        """SSIM for resistive inclusions (class 1)."""
        return self._ssim_for_class(prediction, ground_truth, class_id=1)
    
    def _ssim_for_class(
        self,
        prediction: np.ndarray,
        ground_truth: np.ndarray,
        class_id: int,
    ) -> float:
        """
        Compute SSIM for a specific class.
        Creates binary masks and applies SSIM.
        """
        pred_mask = (prediction == class_id).astype(np.float32)
        gt_mask = (ground_truth == class_id).astype(np.float32)
        
        # If ground truth doesn't contain this class, return 1 if prediction also doesn't, else 0
        if gt_mask.sum() == 0:
            return 1.0 if pred_mask.sum() == 0 else 0.0
        
        # Ensure window size works
        min_dim = min(pred_mask.shape)
        win_size = min(self.ssim_window_size, min_dim)
        if win_size % 2 == 0:
            win_size -= 1
        if win_size < 3:
            # Fallback: simple correlation
            return self._simple_overlap(pred_mask, gt_mask)
        
        try:
            return ssim(
                pred_mask,
                gt_mask,
                win_size=win_size,
                data_range=1.0,
            )
        except ValueError:
            return self._simple_overlap(pred_mask, gt_mask)
    
    def _simple_overlap(self, pred: np.ndarray, gt: np.ndarray) -> float:
        """Fallback similarity when SSIM fails."""
        intersection = (pred * gt).sum()
        union = pred.sum() + gt.sum() - intersection
        if union == 0:
            return 1.0
        return float(intersection / union)
    
    def is_failure(
        self,
        prediction: np.ndarray,
        ground_truth: np.ndarray,
    ) -> bool:
        """
        Detect complete failures.
        
        A reconstruction is considered failed if:
        - It contains no inclusions at all (all water)
        - OR the conductive/resistive areas are unreasonably large (>90%)
        """
        pred_classes, counts = np.unique(prediction, return_counts=True)
        total_pixels = prediction.size
        
        # All water
        if len(pred_classes) == 1 and pred_classes[0] == 0:
            return True
        
        # Any class dominates (>95%)
        if np.any(counts > 0.95 * total_pixels):
            return True
        
        # Very low overlap with any inclusion class
        for c in [1, 2]:
            pred_mask = prediction == c
            gt_mask = ground_truth == c
            if gt_mask.sum() > 0:
                overlap = (pred_mask & gt_mask).sum() / gt_mask.sum()
                if overlap < 0.01:  # Less than 1% overlap
                    return True
        
        return False
    
    def dice_score(
        self,
        prediction: np.ndarray,
        ground_truth: np.ndarray,
        class_id: int,
    ) -> float:
        """Dice coefficient for a specific class."""
        pred_mask = prediction == class_id
        gt_mask = ground_truth == class_id
        
        intersection = (pred_mask & gt_mask).sum()
        total = pred_mask.sum() + gt_mask.sum()
        
        if total == 0:
            return 1.0  # Both empty
        return float(2 * intersection / total)
    
    def iou_score(
        self,
        prediction: np.ndarray,
        ground_truth: np.ndarray,
        class_id: int,
    ) -> float:
        """Intersection over Union (Jaccard) for a specific class."""
        pred_mask = prediction == class_id
        gt_mask = ground_truth == class_id
        
        intersection = (pred_mask & gt_mask).sum()
        union = (pred_mask | gt_mask).sum()
        
        if union == 0:
            return 1.0
        return float(intersection / union)
    
    def precision(
        self,
        prediction: np.ndarray,
        ground_truth: np.ndarray,
        class_id: int,
    ) -> float:
        """Precision for a class."""
        pred_mask = prediction == class_id
        gt_mask = ground_truth == class_id
        
        tp = (pred_mask & gt_mask).sum()
        fp = (pred_mask & ~gt_mask).sum()
        
        if tp + fp == 0:
            return 0.0
        return float(tp / (tp + fp))
    
    def recall(
        self,
        prediction: np.ndarray,
        ground_truth: np.ndarray,
        class_id: int,
    ) -> float:
        """Recall (sensitivity) for a class."""
        pred_mask = prediction == class_id
        gt_mask = ground_truth == class_id
        
        tp = (pred_mask & gt_mask).sum()
        fn = (~pred_mask & gt_mask).sum()
        
        if tp + fn == 0:
            return 1.0
        return float(tp / (tp + fn))
    
    def pixel_accuracy(
        self,
        prediction: np.ndarray,
        ground_truth: np.ndarray,
    ) -> float:
        """Overall pixel classification accuracy."""
        correct = (prediction == ground_truth).sum()
        total = prediction.size
        return float(correct / total)
    
    def compute_level_summary(
        self,
        results: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """
        Aggregate metrics across samples for a single level.
        
        Args:
            results: List of metric dicts for each sample in a level
            
        Returns:
            Summary statistics (mean, std, min, max)
        """
        if not results:
            return {}
        
        # Collect all metric names
        metric_names = list(results[0].keys())
        
        summary = {}
        for metric_name in metric_names:
            values = [r[metric_name] for r in results if metric_name in r]
            if not values:
                continue
            
            arr = np.array(values)
            summary[metric_name] = {
                "mean": float(np.mean(arr)),
                "std": float(np.std(arr)),
                "min": float(np.min(arr)),
                "max": float(np.max(arr)),
                "median": float(np.median(arr)),
            }
        
        return summary
    
    def compute_leaderboard(
        self,
        all_results: Dict[str, Dict[str, Any]],
    ) -> Dict[str, Any]:
        """
        Generate leaderboard across methods.
        
        Args:
            all_results: {method_name: {phantom_id: metrics}}
            
        Returns:
            Leaderboard with rankings per metric
        """
        methods = list(all_results.keys())
        
        # Compute average scores per method
        method_scores = {}
        for method in methods:
            scores = []
            for phantom_metrics in all_results[method].values():
                scores.append(phantom_metrics.get("official_score", 0))
            method_scores[method] = {
                "mean_official_score": float(np.mean(scores)),
                "total_official_score": float(np.sum(scores)),
                "n_samples": len(scores),
            }
        
        # Rank by mean official score
        ranked = sorted(
            method_scores.items(),
            key=lambda x: x[1]["mean_official_score"],
            reverse=True,
        )
        
        return {
            "rankings": [
                {"rank": i+1, "method": m, **scores}
                for i, (m, scores) in enumerate(ranked)
            ],
            "method_scores": method_scores,
        }


def timed_reconstruction(method, data):
    """Run reconstruction and measure runtime."""
    start = time.perf_counter()
    result = method.run(data)
    elapsed = time.perf_counter() - start
    return result, elapsed
