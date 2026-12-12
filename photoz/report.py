import numpy as np
from sklearn.metrics import accuracy_score, f1_score

from lib.metrics.classification import balanced_accuracy
from lib.report.task import REGRESSION, Floats, Metric, ReportTask
from photoz.metrics import bias, nmad, normalized_residual, outlier_percent


def guides(truth: Floats) -> dict[str, Floats]:
    margin = 0.15 * (1 + truth)
    return {
        "Диагональ": truth,
        "Порог (+)": truth + margin,
        "Порог (−)": truth - margin,
    }


PHOTOZ = ReportTask(
    name="photoz",
    primary="sigma_nmad",
    metrics={
        **REGRESSION.metrics,
        "sigma_nmad": Metric("NMAD", "min", nmad),
        "bias": Metric("Median bias", "zero", bias),
        "f_outlier_percent": Metric("Outliers", "min", outlier_percent, "%"),
    },
    target_label="Эталонное z",
    prediction_label="Предсказанное z",
    residual_label="Δz / (1 + z)",
    residual=normalized_residual,
    valid_target=lambda t: np.isfinite(t) & (t > -1),
    guides=guides,
)


OBJECT_CLASSIFICATION = ReportTask(
    name="object_classification",
    primary="balanced_accuracy",
    metrics={
        "accuracy": Metric("Accuracy", "max", accuracy_score),
        "balanced_accuracy": Metric("Balanced accuracy", "max", balanced_accuracy),
        "macro_f1": Metric(
            "Macro-F1", "max", lambda truth, pred: f1_score(truth, pred, average="macro")
        ),
    },
    target_label="Эталонный класс",
    prediction_label="Предсказанный класс",
    residual_label="Ошибка классификации",
    residual=lambda truth, pred: (truth != pred).astype(np.float64),
    valid_target=lambda target: np.isfinite(target) & (target >= 0),
)
