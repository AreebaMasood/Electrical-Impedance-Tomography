"""
Visualization Module

Generates:
- Per-sample reconstruction vs ground truth comparisons
- Overlay visualizations
- Per-level summary grids
- Bar charts and box plots for metrics
- HTML dashboard
"""

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.gridspec import GridSpec
from matplotlib.colors import ListedColormap

logger = logging.getLogger(__name__)

# KTC colormap for 3 classes
KTC_COLORS = ["#3498db", "#e74c3c", "#2ecc71"]  # Blue=Water, Red=Resistive, Green=Conductive
KTC_CMAP = ListedColormap(KTC_COLORS)
KTC_CLASS_NAMES = ["Water", "Resistive", "Conductive"]


class KTCVisualizer:
    """Visualization engine for KTC benchmark results."""
    
    def __init__(self, output_dir: str = "outputs"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self.fig_dpi: int = 150
        self.fig_format: str = "png"

    def _normalize_image(self, image: np.ndarray) -> np.ndarray:
        """Convert prediction arrays to a numeric 2D array for plotting."""
        if image is None:
            return np.zeros((256, 256), dtype=np.uint8)

        arr = np.asarray(image)
        if arr.dtype == object:
            arr = arr.astype(np.uint8)
        if arr.ndim != 2:
            arr = np.squeeze(arr)
        return arr
    
    def save_comparison_figure(
        self,
        phantom_id: str,
        ground_truth: np.ndarray,
        predictions: Dict[str, np.ndarray],
        metrics: Optional[Dict[str, Dict[str, float]]] = None,
    ) -> Path:
        """
        Save a side-by-side comparison figure for one phantom.
        
        Args:
            phantom_id: Identifier string
            ground_truth: 256x256 ground truth
            predictions: {method_name: 256x256 prediction}
            metrics: {method_name: metric_dict} for annotation
        """
        n_methods = len(predictions)
        fig, axes = plt.subplots(1, n_methods + 1, figsize=(4 * (n_methods + 1), 4))
        
        if n_methods == 0:
            return None
        
        if n_methods == 1:
            axes = [axes]
        
        # Ground truth
        axes[0].imshow(ground_truth, cmap=KTC_CMAP, vmin=0, vmax=2)
        axes[0].set_title("Ground Truth", fontsize=12, fontweight="bold")
        axes[0].axis("off")
        
        # Each method
        for idx, (method_name, pred) in enumerate(predictions.items(), start=1):
            if pred is None:
                axes[idx].text(0.5, 0.5, "Missing", ha="center", va="center", fontsize=12)
            else:
                pred_img = self._normalize_image(pred)
                axes[idx].imshow(pred_img, cmap=KTC_CMAP, vmin=0, vmax=2)
            
            title = method_name.replace("_", " ").title()
            if metrics and method_name in metrics:
                score = metrics[method_name].get("official_score", 0)
                title += f"\nScore: {score:.3f}"
            
            axes[idx].set_title(title, fontsize=11)
            axes[idx].axis("off")
        
        plt.suptitle(f"Phantom: {phantom_id}", fontsize=14, fontweight="bold", y=1.02)
        plt.tight_layout()
        
        save_path = self.output_dir / "comparisons" / f"{phantom_id}.{self.fig_format}"
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=self.fig_dpi, bbox_inches="tight")
        plt.close(fig)
        
        return save_path
    
    def save_overlay_figure(
        self,
        phantom_id: str,
        ground_truth: np.ndarray,
        predictions: Dict[str, np.ndarray],
    ) -> Path:
        """
        Save overlay visualization showing errors.
        
        Colors:
        - Green: Correct
        - Red: False positive
        - Blue: False negative
        """
        n_methods = len(predictions)
        fig, axes = plt.subplots(1, n_methods + 1, figsize=(4 * (n_methods + 1), 4))
        
        if n_methods == 0:
            return None
        
        if n_methods == 1:
            axes = [axes]
        
        # Ground truth
        axes[0].imshow(ground_truth, cmap=KTC_CMAP, vmin=0, vmax=2)
        axes[0].set_title("Ground Truth", fontsize=12, fontweight="bold")
        axes[0].axis("off")
        
        # Overlays
        for idx, (method_name, pred) in enumerate(predictions.items(), start=1):
            if pred is None:
                overlay = np.zeros((*ground_truth.shape, 3), dtype=float)
                title = f"{method_name.replace('_', ' ').title()}\nMissing"
            else:
                pred_img = self._normalize_image(pred)
                overlay = self._create_error_overlay(ground_truth, pred_img)
                acc = (pred_img == ground_truth).mean()
                title = f"{method_name.replace('_', ' ').title()}\nAcc: {acc:.1%}"

            axes[idx].imshow(overlay)
            axes[idx].set_title(title, fontsize=11)
            axes[idx].axis("off")
            title = f"{method_name.replace('_', ' ').title()}\nAcc: {acc:.1%}"
            axes[idx].set_title(title, fontsize=11)
            axes[idx].axis("off")
        
        plt.suptitle(f"Error Overlay: {phantom_id}", fontsize=14, fontweight="bold", y=1.02)
        plt.tight_layout()
        
        save_path = self.output_dir / "overlays" / f"{phantom_id}.{self.fig_format}"
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=self.fig_dpi, bbox_inches="tight")
        plt.close(fig)
        
        return save_path
    
    def _create_error_overlay(
        self,
        ground_truth: np.ndarray,
        prediction: np.ndarray,
    ) -> np.ndarray:
        """
        Create RGB error overlay.
        
        Green: correct pixels
        Red: false positives
        Blue: false negatives
        """
        h, w = ground_truth.shape
        overlay = np.zeros((h, w, 3))
        
        prediction = self._normalize_image(prediction)
        for class_id in range(3):
            gt_mask = ground_truth == class_id
            pred_mask = prediction == class_id
            
            # True positives (correct)
            tp = gt_mask & pred_mask
            # False positives (predicted but not in GT)
            fp = pred_mask & ~gt_mask
            # False negatives (in GT but not predicted)
            fn = gt_mask & ~pred_mask
            
            # Color true positives green
            overlay[tp, 1] = 1.0
            # Color false positives red
            overlay[fp, 0] = 1.0
            # Color false negatives blue
            overlay[fn, 2] = 1.0
        
        return overlay
    
    def save_level_summary(
        self,
        level: int,
        phantom_ids: List[str],
        ground_truths: List[np.ndarray],
        predictions_by_method: Dict[str, List[np.ndarray]],
        metrics_by_method: Dict[str, List[Dict[str, float]]],
    ) -> Path:
        """
        Save a grid figure summarizing all samples for one difficulty level.
        """
        n_samples = len(phantom_ids)
        n_methods = len(predictions_by_method)
        
        # Grid: (n_samples) rows × (1 + n_methods) columns
        fig, axes = plt.subplots(
            n_samples,
            n_methods + 1,
            figsize=(3.5 * (n_methods + 1), 3.5 * n_samples),
        )
        
        if n_samples == 1:
            axes = axes.reshape(1, -1)
        
        for row, phantom_id in enumerate(phantom_ids):
            # Ground truth
            axes[row, 0].imshow(ground_truths[row], cmap=KTC_CMAP, vmin=0, vmax=2)
            if row == 0:
                axes[row, 0].set_title("Ground Truth", fontsize=11, fontweight="bold")
            axes[row, 0].set_ylabel(phantom_id, fontsize=10)
            axes[row, 0].axis("off")
            
            # Methods
            for col, (method_name, preds) in enumerate(predictions_by_method.items(), start=1):
                pred = preds[row]
                if pred is None:
                    axes[row, col].text(0.5, 0.5, "Missing", ha="center", va="center", fontsize=10)
                else:
                    pred_img = self._normalize_image(pred)
                    axes[row, col].imshow(pred_img, cmap=KTC_CMAP, vmin=0, vmax=2)
                
                if row == 0:
                    axes[row, col].set_title(
                        method_name.replace("_", " ").title(),
                        fontsize=11,
                    )
                
                # Annotate with score
                if metrics_by_method and method_name in metrics_by_method:
                    score = metrics_by_method[method_name][row].get("official_score", 0)
                    acc = metrics_by_method[method_name][row].get("pixel_accuracy", 0)
                    axes[row, col].text(
                        0.5, -0.05,
                        f"Score: {score:.2f}\nAcc: {acc:.1%}",
                        transform=axes[row, col].transAxes,
                        ha="center",
                        fontsize=8,
                    )
                
                axes[row, col].axis("off")
        
        plt.suptitle(
            f"Level {level}: All Samples ({n_methods} Methods)",
            fontsize=14,
            fontweight="bold",
        )
        plt.tight_layout()
        
        save_path = self.output_dir / "level_summaries" / f"level_{level}.{self.fig_format}"
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=self.fig_dpi, bbox_inches="tight")
        plt.close(fig)
        
        return save_path
    
    def save_metric_barchart(
        self,
        metric_name: str,
        results_by_method: Dict[str, List[float]],
        level: Optional[int] = None,
    ) -> Path:
        """
        Save bar chart comparing a metric across methods.
        """
        methods = list(results_by_method.keys())
        values = [results_by_method[m] for m in methods]
        
        means = [np.mean(v) for v in values]
        stds = [np.std(v) for v in values]
        
        fig, ax = plt.subplots(figsize=(8, 5))
        
        x = np.arange(len(methods))
        bars = ax.bar(x, means, yerr=stds, capsize=5, color="steelblue", alpha=0.8)
        
        ax.set_xticks(x)
        ax.set_xticklabels([m.replace("_", " ").title() for m in methods], rotation=15)
        ax.set_ylabel(metric_name.replace("_", " ").title())
        
        title = metric_name.replace("_", " ").title()
        if level:
            title += f" (Level {level})"
        ax.set_title(title, fontsize=13, fontweight="bold")
        
        ax.grid(axis="y", alpha=0.3)
        
        # Add value labels on bars
        for bar, mean in zip(bars, means):
            height = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                height,
                f"{mean:.3f}",
                ha="center",
                va="bottom",
                fontsize=9,
            )
        
        plt.tight_layout()
        
        suffix = f"_level{level}" if level else ""
        save_path = self.output_dir / "charts" / f"{metric_name}{suffix}.{self.fig_format}"
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=self.fig_dpi, bbox_inches="tight")
        plt.close(fig)
        
        return save_path
    
    def save_level_comparison_chart(
        self,
        metric_name: str,
        results_by_level_method: Dict[int, Dict[str, List[float]]],
    ) -> Path:
        """
        Save line chart showing metric across difficulty levels.
        """
        levels = sorted(results_by_level_method.keys())
        methods = sorted({method for level_data in results_by_level_method.values() for method in level_data})
        
        fig, ax = plt.subplots(figsize=(10, 6))
        
        for method in methods:
            means = []
            stds = []
            for level in levels:
                values = results_by_level_method[level].get(method, [])
                if values:
                    means.append(np.mean(values))
                    stds.append(np.std(values))
                else:
                    means.append(np.nan)
                    stds.append(np.nan)
            
            ax.plot(levels, means, marker="o", label=method.replace("_", " ").title(), linewidth=2)
            ax.fill_between(levels, np.array(means) - np.array(stds), np.array(means) + np.array(stds), alpha=0.2)
        
        ax.set_xlabel("Difficulty Level", fontsize=12)
        ax.set_ylabel(metric_name.replace("_", " ").title(), fontsize=12)
        ax.set_title(
            f"{metric_name.replace('_', ' ').title()} Across Difficulty Levels",
            fontsize=13,
            fontweight="bold",
        )
        ax.set_xticks(levels)
        ax.legend(loc="best", fontsize=10)
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        save_path = self.output_dir / "charts" / f"{metric_name}_by_level.{self.fig_format}"
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=self.fig_dpi, bbox_inches="tight")
        plt.close(fig)
        
        return save_path
    
    def save_confusion_matrix(
        self,
        phantom_id: str,
        ground_truth: np.ndarray,
        prediction: np.ndarray,
        method_name: str,
    ) -> Path:
        """Save confusion matrix visualization."""
        from sklearn.metrics import confusion_matrix
        
        cm = confusion_matrix(ground_truth.flatten(), prediction.flatten(), labels=[0, 1, 2])
        
        fig, ax = plt.subplots(figsize=(6, 5))
        im = ax.imshow(cm, cmap="Blues")
        
        ax.set_xticks([0, 1, 2])
        ax.set_yticks([0, 1, 2])
        ax.set_xticklabels(KTC_CLASS_NAMES)
        ax.set_yticklabels(KTC_CLASS_NAMES)
        ax.set_xlabel("Predicted", fontsize=11)
        ax.set_ylabel("Ground Truth", fontsize=11)
        ax.set_title(
            f"Confusion Matrix\n{method_name.replace('_', ' ').title()} | {phantom_id}",
            fontsize=12,
            fontweight="bold",
        )
        
        # Add text annotations
        for i in range(3):
            for j in range(3):
                text = ax.text(j, i, cm[i, j], ha="center", va="center", color="black", fontsize=12)
        
        fig.colorbar(im, ax=ax)
        plt.tight_layout()
        
        save_path = self.output_dir / "confusion" / f"{method_name}_{phantom_id}.{self.fig_format}"
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=self.fig_dpi, bbox_inches="tight")
        plt.close(fig)
        
        return save_path
    
    def generate_html_dashboard(
        self,
        all_results: Dict[str, Any],
        output_path: Optional[Path] = None,
    ) -> Path:
        """
        Generate a simple HTML dashboard with all visualizations.
        """
        if output_path is None:
            output_path = self.output_dir / "dashboard.html"
        
        # Gather all images
        comparison_images = sorted((self.output_dir / "comparisons").glob("*.png"))
        level_images = sorted((self.output_dir / "level_summaries").glob("*.png"))
        chart_images = sorted((self.output_dir / "charts").glob("*.png"))
        
        html_parts = [
            "<!DOCTYPE html>",
            "<html><head>",
            "<meta charset='utf-8'>",
            "<title>KTC 2023 Benchmark Results</title>",
            "<style>",
            "body { font-family: Arial, sans-serif; margin: 40px; background: #f5f5f5; }",
            "h1, h2 { color: #2c3e50; }",
            ".section { background: white; padding: 20px; margin: 20px 0; border-radius: 8px; box-shadow: 0 2px 4px rgba(0,0,0,0.1); }",
            ".image-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(400px, 1fr)); gap: 15px; }",
            ".image-card { text-align: center; }",
            ".image-card img { max-width: 100%; border: 1px solid #ddd; border-radius: 4px; }",
            ".metric-table { width: 100%; border-collapse: collapse; }",
            ".metric-table th, .metric-table td { padding: 10px; border: 1px solid #ddd; text-align: center; }",
            ".metric-table th { background: #34495e; color: white; }",
            ".metric-table tr:nth-child(even) { background: #f9f9f9; }",
            ".leaderboard-1 { background: gold !important; }",
            ".leaderboard-2 { background: silver !important; }",
            ".leaderboard-3 { background: #cd7f32 !important; }",
            "</style>",
            "</head><body>",
            "<h1>KTC 2023 Reconstruction Benchmark</h1>",
            "<p>Automated evaluation report comparing EIT reconstruction methods.</p>",
        ]
        
        # Leaderboard section
        if "leaderboard" in all_results:
            html_parts.append("<div class='section'>")
            html_parts.append("<h2>Leaderboard</h2>")
            html_parts.append("<table class='metric-table'>")
            html_parts.append("<tr><th>Rank</th><th>Method</th><th>Mean Score</th><th>Total Score</th></tr>")
            
            for entry in all_results["leaderboard"].get("rankings", []):
                rank = entry["rank"]
                css_class = f"leaderboard-{rank}" if rank <= 3 else ""
                html_parts.append(
                    f"<tr class='{css_class}'>"
                    f"<td>{rank}</td>"
                    f"<td>{entry['method']}</td>"
                    f"<td>{entry['mean_official_score']:.4f}</td>"
                    f"<td>{entry['total_official_score']:.2f}</td>"
                    f"</tr>"
                )
            
            html_parts.append("</table></div>")
        
        # Level summaries
        if level_images:
            html_parts.append("<div class='section'>")
            html_parts.append("<h2>Per-Level Summaries</h2>")
            html_parts.append("<div class='image-grid'>")
            for img_path in level_images:
                rel_path = img_path.relative_to(self.output_dir)
                html_parts.append(f"<div class='image-card'><img src='{rel_path}' /><p>{img_path.stem}</p></div>")
            html_parts.append("</div></div>")
        
        # Charts
        if chart_images:
            html_parts.append("<div class='section'>")
            html_parts.append("<h2>Metric Charts</h2>")
            html_parts.append("<div class='image-grid'>")
            for img_path in chart_images:
                rel_path = img_path.relative_to(self.output_dir)
                html_parts.append(f"<div class='image-card'><img src='{rel_path}' /><p>{img_path.stem}</p></div>")
            html_parts.append("</div></div>")
        
        # Comparisons
        if comparison_images:
            html_parts.append("<div class='section'>")
            html_parts.append("<h2>Per-Sample Comparisons</h2>")
            html_parts.append("<div class='image-grid'>")
            for img_path in comparison_images[:30]:  # Limit to first 30
                rel_path = img_path.relative_to(self.output_dir)
                html_parts.append(f"<div class='image-card'><img src='{rel_path}' /><p>{img_path.stem}</p></div>")
            html_parts.append("</div></div>")
        
        html_parts.extend(["</body></html>"])
        
        html_content = "\n".join(html_parts)
        output_path.write_text(html_content, encoding="utf-8")
        
        logger.info("Dashboard saved to: %s", output_path)
        return output_path
