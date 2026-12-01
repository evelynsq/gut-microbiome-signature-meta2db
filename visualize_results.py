"""
Helper functions for visualizing results of autoencoder classification workflow.
"""

import matplotlib.pyplot as plt
import numpy as np
import shap
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, RocCurveDisplay, PrecisionRecallDisplay


def plot_confusion(ytest, predY, display_labels: list, outfile = None) -> None:
    """Plot and optionally save confusion matrix to file."""
    cm = confusion_matrix(ytest, predY)
    ConfusionMatrixDisplay(cm, display_labels=display_labels).plot(cmap='Blues')
    plt.title("Confusion Matrix of Test Set Predictions")
    if outfile:
        plt.savefig(outfile, dpi=300)
    plt.close()


def plot_roc_curve(ytest, probs, outfile = None) -> None:
    """Plot and optionally save an ROC curve to file."""
    RocCurveDisplay.from_predictions(ytest, probs)
    plt.plot([0, 1], [0, 1], linestyle="--", label="Random Classifier", alpha=0.5, color='gray')
    plt.title("ROC AUC Curve of Test Set Predictions")
    plt.legend()
    if outfile:
        plt.savefig(outfile, dpi=300)
    plt.close()


def plot_precision_recall(ytest, probs, outfile = None) -> None:
    """Plot and optionally save a precision-recall curve to file."""
    PrecisionRecallDisplay.from_predictions(ytest, probs)
    plt.title("Precision-Recall Curve of Test Set Predictions")
    if outfile:
        plt.savefig(outfile, dpi=300)
    plt.close()

# Reference for making SHAP plots: 
# https://medium.com/@naveed88375/deep-learning-model-interpretability-with-shap-63598b7aeff8
def plot_shap_summary_bar(shap_values, XTrain, num_features, outfile=None) -> None:
    """Plot and optionally save SHAP summary bar plot."""
    shap.summary_plot(shap_values[:,:,1], feature_names = XTrain.columns,
                       max_display=num_features, plot_type='bar', show=False,
                       rng=np.random.default_rng(0))
    plt.title("Top Microbiome Genus-Level Features Driving Disease State Prediction")
    plt.xlabel("mean(|SHAP value|) for Diseased Class")
    if outfile:
        plt.savefig(outfile, dpi=300, bbox_inches='tight')
    plt.close()


def plot_shap_summary_beeswarm(shap_values, XTrain, XSTest, num_features, outfile=None) -> None:
    """Plot and optionally save SHAP summary beeswarm plot."""
    shap.summary_plot(shap_values[:,:,1], XSTest, feature_names = XTrain.columns,
                       max_display=num_features, show=False,
                       rng=np.random.default_rng(0))
    plt.title("Top Microbiome Genus-Level Features Driving Disease State Prediction")
    plt.xlabel("SHAP Value (Impact on Diseased-Class Output)")
    if outfile:
        plt.savefig(outfile, dpi=300, bbox_inches='tight')
    plt.close()


def plot_shap_waterfall(explainer, shap_values, XTrain, sample_idx, num_features, 
                        outfile = None) -> None:
    """Plot and optionally save SHAP waterfall plot for one sample showing 
    each feature's impact on its 'diseased' prediction decisions."""
    shap.plots._waterfall.waterfall_legacy(float(explainer.expected_value[1]), 
                                           shap_values[sample_idx,:,1], max_display=num_features,
                                           feature_names = XTrain.columns, show=False)
    plt.title(f"Top Microbiome Features' Impacts on Driving Disease Prediction\n(Test Sample {sample_idx})")
    if outfile:
        plt.savefig(outfile, dpi=300, bbox_inches='tight')
    plt.close()


def plot_shap_force(explainer, shap_values, XTrain, XSTest, outfile) -> None:
    """Plot and save SHAP force plot as HTML file, 
    showing cumulative impact of all features on model predictions."""
    plot = shap.plots.force(float(explainer.expected_value[1]), shap_values[:,:,1], 
                            features = XSTest, feature_names = XTrain.columns)
    shap.save_html(outfile, plot)
    
