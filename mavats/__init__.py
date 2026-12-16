"""Scientific Python library for matrix- and tensor-valued time series.

Arrays are time-first with shape ``(T, m, n)`` for matrices or
``(T, d_1, ..., d_K)`` for tensors. Tucker factor models return orthonormal
loadings; additive dynamic factors and legacy wrappers use their documented
normalizations.

See ``docs/choosing-a-method.md`` for a decision guide, ``docs/methods.md`` for
model equations and assumptions, and ``docs/gallery/index.md`` for real-data
walkthroughs. Use ``list_methods()`` and ``describe_method()`` (or the
``mavats`` CLI) for machine-readable method discovery.
"""

from .autoregression import (
    MARRankSelection,
    MARResult,
    fit_mar,
    nearest_kronecker_product,
    select_mar_rank,
)
from .baselines import NaiveResult, VARResult, fit_naive, fit_var
from .calibration import MonitorCalibration, calibrate_monitor
from .cointegration import (
    CMARI1Diagnostics,
    CMAROptimizationRun,
    CMARResult,
    cmar_i1_diagnostics,
    fit_cmar,
)
from .constrained import (
    MultiTermConstrainedFactorResult,
    PartialConstrainedFactorResult,
    fit_constrained_factor,
    fit_multiterm_constrained_factor,
    fit_partial_constrained_factor,
)
from .cp import CPIdentificationError, CPResult, fit_cp_factor
from .decorrelation import MatrixDecorrelationResult, fit_matrix_decorrelation
from .dynamic import TwoWayDynamicResult, fit_two_way_dynamic
from .envelope import (
    EnvelopeMARResult,
    EnvelopeSelectionResult,
    fit_envelope_mar,
    select_envelope_dims,
)
from .factors import (
    FactorResult,
    eigenvalue_ratio,
    fit_alpha_pca,
    fit_lagged_factor,
    fit_projected_pca,
)
from .huber import HuberFactorResult, fit_huber_factor
from .ihr import (
    IHRFactorResult,
    IHRRankResult,
    IHRRegressionDiagnostics,
    fit_ihr_factor,
    select_ihr_ranks,
)
from .inference import (
    MARInferenceResult,
    MARSpecificationResult,
    mar_inference,
    mar_specification_test,
)
from .marma import (
    MARMADiagnostics,
    MARMAFilterResult,
    MARMAOptimizationRun,
    MARMAParameters,
    MARMAResult,
    MARMASimulation,
    filter_marma,
    fit_marma,
    marma_diagnostics,
    simulate_marma,
)
from .model_selection import (
    ForecastEvaluation,
    MAROrderSelectionResult,
    rolling_forecast,
    select_mar_order,
)
from .monitoring import MatrixFactorMonitor, MonitorStep
from .rank_selection import (
    RankSelectionStep,
    TensorRankSelectionResult,
    select_tensor_rank,
)
from .rank_stability import (
    RankStabilityCell,
    RankStabilityChoice,
    RankStabilityInterval,
    TensorRankStabilityResult,
    tensor_rank_stability,
)
from .registry import MethodSpec, describe_method, list_methods
from .robust import fit_matrix_kendall, matrix_kendall
from .serialization import (
    MaVaTSResult,
    _attach_result_interface,
    result_to_dict,
    result_to_json,
    summarize_result,
)
from .simulation import FactorSimulation
from .sparse import SparseMARResult, fit_sparse_mar
from .tensor import fit_tensor_factor
from .tensor_autoregression import (
    TensorARProjection,
    TensorARResult,
    TensorARRun,
    fit_tensor_ar,
)
from .threshold import ThresholdFactorResult, fit_threshold_factors
from .uncertainty import (
    BootstrapForecastResult,
    ConformalIntervalResult,
    bootstrap_mar_forecast,
    conformal_forecast_intervals,
)
from .volatility import (
    MatrixGARCHFilterResult,
    MatrixGARCHForecast,
    MatrixGARCHOptimizationRun,
    MatrixGARCHParameters,
    MatrixGARCHResult,
    MatrixGARCHSimulation,
    MatrixGARCHState,
    filter_matrix_garch,
    fit_matrix_garch,
    simulate_matrix_garch,
)

__version__ = "0.2.0a3"

_attach_result_interface(
    (
        MARResult,
        MARRankSelection,
        VARResult,
        NaiveResult,
        EnvelopeMARResult,
        EnvelopeSelectionResult,
        SparseMARResult,
        MARMAParameters,
        MARMADiagnostics,
        MARMAFilterResult,
        MARMAOptimizationRun,
        MARMAResult,
        MARMASimulation,
        CMAROptimizationRun,
        CMARI1Diagnostics,
        CMARResult,
        TensorARProjection,
        TensorARRun,
        TensorARResult,
        FactorResult,
        HuberFactorResult,
        IHRRegressionDiagnostics,
        IHRFactorResult,
        IHRRankResult,
        PartialConstrainedFactorResult,
        MultiTermConstrainedFactorResult,
        CPResult,
        TwoWayDynamicResult,
        ThresholdFactorResult,
        MatrixDecorrelationResult,
        MatrixGARCHParameters,
        MatrixGARCHState,
        MatrixGARCHForecast,
        MatrixGARCHFilterResult,
        MatrixGARCHSimulation,
        MatrixGARCHOptimizationRun,
        MatrixGARCHResult,
        MARInferenceResult,
        MARSpecificationResult,
        MonitorStep,
        MonitorCalibration,
        ForecastEvaluation,
        MAROrderSelectionResult,
        RankSelectionStep,
        TensorRankSelectionResult,
        RankStabilityCell,
        RankStabilityInterval,
        RankStabilityChoice,
        TensorRankStabilityResult,
        ConformalIntervalResult,
        BootstrapForecastResult,
        FactorSimulation,
    )
)

__all__ = [
    # --- Autoregression & Forecasting ---
    "MARResult",
    "MARRankSelection",
    "fit_mar",
    "select_mar_rank",
    "nearest_kronecker_product",
    "EnvelopeMARResult",
    "EnvelopeSelectionResult",
    "fit_envelope_mar",
    "select_envelope_dims",
    "SparseMARResult",
    "fit_sparse_mar",
    "MARMAParameters",
    "MARMADiagnostics",
    "MARMAFilterResult",
    "MARMAOptimizationRun",
    "MARMAResult",
    "MARMASimulation",
    "fit_marma",
    "filter_marma",
    "marma_diagnostics",
    "simulate_marma",
    "CMARI1Diagnostics",
    "CMARResult",
    "fit_cmar",
    "cmar_i1_diagnostics",
    "TensorARResult",
    "fit_tensor_ar",
    "VARResult",
    "fit_var",
    "fit_naive",
    # --- Factor Models & Dimension Reduction ---
    "FactorResult",
    "fit_alpha_pca",
    "fit_projected_pca",
    "fit_lagged_factor",
    "fit_tensor_factor",
    "eigenvalue_ratio",
    "fit_matrix_kendall",
    "matrix_kendall",
    "HuberFactorResult",
    "fit_huber_factor",
    "IHRFactorResult",
    "IHRRankResult",
    "fit_ihr_factor",
    "select_ihr_ranks",
    "PartialConstrainedFactorResult",
    "MultiTermConstrainedFactorResult",
    "fit_constrained_factor",
    "fit_partial_constrained_factor",
    "fit_multiterm_constrained_factor",
    "CPIdentificationError",
    "CPResult",
    "fit_cp_factor",
    "TwoWayDynamicResult",
    "fit_two_way_dynamic",
    "ThresholdFactorResult",
    "fit_threshold_factors",
    "MatrixDecorrelationResult",
    "fit_matrix_decorrelation",
    # --- Volatility ---
    "MatrixGARCHParameters",
    "MatrixGARCHState",
    "MatrixGARCHForecast",
    "MatrixGARCHFilterResult",
    "MatrixGARCHResult",
    "MatrixGARCHSimulation",
    "fit_matrix_garch",
    "filter_matrix_garch",
    "simulate_matrix_garch",
    # --- Inference & Online Monitoring ---
    "MARInferenceResult",
    "MARSpecificationResult",
    "mar_inference",
    "mar_specification_test",
    "MatrixFactorMonitor",
    "MonitorStep",
    "MonitorCalibration",
    "calibrate_monitor",
    # --- Model Selection, Rank Stability & Uncertainty ---
    "ForecastEvaluation",
    "MAROrderSelectionResult",
    "rolling_forecast",
    "select_mar_order",
    "RankSelectionStep",
    "TensorRankSelectionResult",
    "select_tensor_rank",
    "RankStabilityCell",
    "RankStabilityChoice",
    "RankStabilityInterval",
    "TensorRankStabilityResult",
    "tensor_rank_stability",
    "BootstrapForecastResult",
    "ConformalIntervalResult",
    "bootstrap_mar_forecast",
    "conformal_forecast_intervals",
    # --- Discovery & Serialization ---
    "MethodSpec",
    "MaVaTSResult",
    "list_methods",
    "describe_method",
    "result_to_dict",
    "result_to_json",
    "summarize_result",
]
