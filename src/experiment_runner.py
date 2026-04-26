"""
Experiment Runner

Orchestrates the full benchmark pipeline:
1. Load data
2. Train methods (if needed)
3. Run reconstruction on all phantoms
4. Compute metrics
5. Generate visualizations and reports
"""

import json
import logging
import pickle
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from data_loader import KTCDatasetLoader, create_synthetic_ktc_data, KTCData
from method_adapter import MethodRegistry
from metrics.evaluator import KTCMetricEvaluator, timed_reconstruction
from visualization.dashboard import KTCVisualizer

logger = logging.getLogger(__name__)


class ExperimentRunner:
    """Main experiment orchestrator."""
    
    def __init__(
        self,
        data_dir: str,
        output_dir: str,
        methods: List[str],
        levels: List[int],
        samples: List[str],
        config: Optional[Dict[str, Any]] = None,
    ):
        self.data_dir = data_dir
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self.method_names = methods
        self.levels = levels
        self.samples = samples
        self.config = config or {}
        
        # Components
        self.loader = KTCDatasetLoader(data_dir)
        self.evaluator = KTCMetricEvaluator(self.config.get("metrics", {}))
        self.visualizer = KTCVisualizer(str(self.output_dir / "figures"))
        
        # State
        self.methods: Dict[str, Any] = {}
        self.results: Dict[str, Dict[str, Any]] = {}  # method -> phantom -> metrics
        
    def _initialize_methods(self) -> None:
        """Instantiate all reconstruction methods."""
        logger.info("Initializing %d methods...", len(self.method_names))
        
        for name in self.method_names:
            try:
                method_config = self.config.get("method_configs", {}).get(name, {})
                method = MethodRegistry.create(name, method_config)
                self.methods[name] = method
                logger.info("Initialized method: %s", name)
            except Exception as e:
                logger.error("Failed to initialize method %s: %s", name, e)
                raise
    
    def _train_methods(self) -> None:
        """Train methods that require training."""
        logger.info("Training methods on training data...")
        
        training_data = self.loader.load_training_data()
        
        # If no training data, create synthetic
        if not training_data:
            logger.warning("No training data found. Creating synthetic training set...")
            training_data = {}
            for i in range(5):
                d = create_synthetic_ktc_data(level=1, sample=chr(65 + i), seed=i)
                d.is_training = True
                if i == 0:
                    d.is_reference = True
                    d.ground_truth[:] = 0  # Homogeneous
                training_data[f"Training_{i+1}"] = d
        
        # Set reference for all methods
        reference = None
        for d in training_data.values():
            if d.is_reference:
                reference = d
                break
        if reference is None:
            reference = list(training_data.values())[0]
        
        for method in self.methods.values():
            if hasattr(method, "set_reference"):
                method.set_reference(reference)
        
        # Train each method
        for name, method in self.methods.items():
            try:
                method.train(training_data)
                logger.info("Trained method: %s", name)
            except Exception as e:
                logger.warning("Training failed for %s: %s", name, e)
    
    def _load_evaluation_data(self) -> Dict[str, KTCData]:
        """Load evaluation phantoms."""
        eval_data = self.loader.load_evaluation_data(self.levels, self.samples)
        
        # Create synthetic if no real data
        if not eval_data:
            logger.warning("No evaluation data found. Creating synthetic evaluation set...")
            eval_data = {}
            for level in self.levels:
                for sample in self.samples:
                    d = create_synthetic_ktc_data(level=level, sample=sample)
                    eval_data[d.phantom_id] = d
        
        return eval_data
    
    def run_all(self) -> Dict[str, Any]:
        """
        Run full benchmark pipeline.
        
        Returns:
            Results dictionary with all metrics and metadata.
        """
        logger.info("=" * 60)
        logger.info("Starting benchmark run")
        logger.info("=" * 60)
        
        # Step 1: Initialize methods
        self._initialize_methods()
        
        # Step 2: Train
        self._train_methods()
        
        # Step 3: Load evaluation data
        eval_data = self._load_evaluation_data()
        logger.info("Loaded %d evaluation phantoms", len(eval_data))
        
        # Step 4: Run reconstructions and evaluate
        all_predictions: Dict[str, Dict[str, np.ndarray]] = {m: {} for m in self.methods}
        
        for phantom_id, data in eval_data.items():
            logger.info("Processing phantom: %s", phantom_id)
            
            for method_name, method in self.methods.items():
                try:
                    # Run reconstruction with timing
                    pred, runtime = timed_reconstruction(method, data)
                    
                    # Evaluate if ground truth available
                    if data.ground_truth is not None:
                        metrics = self.evaluator.evaluate(
                            pred,
                            data.ground_truth,
                            runtime=runtime,
                        )
                        
                        # Store results
                        if method_name not in self.results:
                            self.results[method_name] = {}
                        self.results[method_name][phantom_id] = metrics
                        
                        logger.info(
                            "[%s] %s | Score: %.3f | Time: %.3fs",
                            method_name,
                            phantom_id,
                            metrics["official_score"],
                            runtime,
                        )
                    else:
                        logger.info("[%s] %s | No ground truth (runtime: %.3fs)", method_name, phantom_id, runtime)
                    
                    all_predictions[method_name][phantom_id] = pred
                    
                except Exception as e:
                    logger.error("[%s] Failed on %s: %s", method_name, phantom_id, e, exc_info=True)
        
        # Compile final results
        final_results = {
            "methods": list(self.methods.keys()),
            "levels": self.levels,
            "samples": self.samples,
            "phantom_ids": list(eval_data.keys()),
            "metrics": self.results,
            "predictions": all_predictions,
            "ground_truths": {pid: d.ground_truth for pid, d in eval_data.items() if d.ground_truth is not None},
        }
        
        # Compute leaderboard
        if self.results:
            leaderboard = self.evaluator.compute_leaderboard(self.results)
            final_results["leaderboard"] = leaderboard
        
        # Save results to disk
        self._save_results(final_results)
        
        return final_results
    
    def _save_results(self, results: Dict[str, Any]) -> None:
        """Save results to JSON and pickle."""
        # JSON (metrics only, no arrays)
        json_results = {
            "methods": results["methods"],
            "levels": results["levels"],
            "samples": results["samples"],
            "phantom_ids": results["phantom_ids"],
            "metrics": results["metrics"],
        }
        if "leaderboard" in results:
            json_results["leaderboard"] = results["leaderboard"]
        
        json_path = self.output_dir / "results.json"
        with open(json_path, "w") as f:
            json.dump(json_results, f, indent=2)
        logger.info("Results saved to: %s", json_path)
        
        # Pickle (full results with arrays)
        pkl_path = self.output_dir / "results.pkl"
        with open(pkl_path, "wb") as f:
            pickle.dump(results, f)
        logger.info("Full results saved to: %s", pkl_path)
    
    def generate_visualizations(self, results: Dict[str, Any]) -> None:
        """Generate all visualization outputs."""
        logger.info("Generating visualizations...")
        
        predictions = results.get("predictions", {})
        ground_truths = results.get("ground_truths", {})
        metrics = results.get("metrics", {})
        
        if not predictions or not ground_truths:
            logger.warning("No data available for visualization")
            return
        
        # Per-phantom comparisons
        for phantom_id in ground_truths.keys():
            preds = {m: predictions[m][phantom_id] for m in predictions if phantom_id in predictions[m]}
            mets = {m: metrics[m][phantom_id] for m in metrics if phantom_id in metrics[m]}
            
            self.visualizer.save_comparison_figure(phantom_id, ground_truths[phantom_id], preds, mets)
            self.visualizer.save_overlay_figure(phantom_id, ground_truths[phantom_id], preds)
            
            # Confusion matrices
            for method_name in preds:
                self.visualizer.save_confusion_matrix(
                    phantom_id, ground_truths[phantom_id], preds[method_name], method_name
                )
        
        # Per-level summaries
        for level in self.levels:
            level_phantoms = [pid for pid in ground_truths.keys() if f"Level{level}" in pid]
            if not level_phantoms:
                continue
            
            gts = [ground_truths[pid] for pid in level_phantoms]
            preds_by_method = {
                m: [predictions[m].get(pid) for pid in level_phantoms]
                for m in predictions
            }
            mets_by_method = {
                m: [metrics[m].get(pid, {}) for pid in level_phantoms]
                for m in metrics
            }
            
            self.visualizer.save_level_summary(level, level_phantoms, gts, preds_by_method, mets_by_method)
        
        # Metric bar charts
        for metric_name in ["official_score", "mean_dice", "pixel_accuracy", "runtime_seconds"]:
            # Per-level charts
            for level in self.levels:
                level_results = {}
                for method_name in self.methods:
                    values = []
                    for pid in ground_truths:
                        if f"Level{level}" in pid and pid in metrics.get(method_name, {}):
                            values.append(metrics[method_name][pid].get(metric_name, 0))
                    if values:
                        level_results[method_name] = values
                
                if level_results:
                    self.visualizer.save_metric_barchart(metric_name, level_results, level=level)
            
            # Across-level line chart
            by_level = {}
            for level in self.levels:
                level_data = {}
                for method_name in self.methods:
                    values = []
                    for pid in ground_truths:
                        if f"Level{level}" in pid and pid in metrics.get(method_name, {}):
                            values.append(metrics[method_name][pid].get(metric_name, 0))
                    if values:
                        level_data[method_name] = values
                if level_data:
                    by_level[level] = level_data
            
            if by_level:
                self.visualizer.save_level_comparison_chart(metric_name, by_level)
        
        logger.info("Visualizations complete")
    
    def generate_report(self, results: Dict[str, Any]) -> None:
        """Generate HTML dashboard report."""
        logger.info("Generating HTML report...")
        
        report_data = {
            "leaderboard": results.get("leaderboard", {}),
            "methods": results["methods"],
            "levels": results["levels"],
        }
        
        dashboard_path = self.visualizer.generate_html_dashboard(report_data)
        logger.info("Report saved to: %s", dashboard_path)
