"""CHB-MIT manifest, split, window, and lazy EDF APIs."""

from .channels import (
    EXPLICITLY_EXCLUDED_RECORDS,
    STANDARD_18_BIPOLAR_CHANNELS,
    ChannelSelection,
    normalize_channel_label,
    select_standard_channels,
)
from .dataset import (
    CHBMITWindowDataset,
    build_loso_datasets,
    build_patient_datasets,
    build_target_adaptive_datasets,
    patient_window_references,
)
from .edf import EDFHeader, EDFWindow, read_edf_header, read_edf_window
from .manifest import (
    MANIFEST_SCHEMA_VERSION,
    build_chbmit_manifest,
    iter_seizures,
    load_manifest,
    parse_summary,
    records_by_case,
    save_manifest,
    subject_id_for_case,
)
from .loso import (
    LOSO_FOLDS_SCHEMA_VERSION,
    build_loso_folds,
    load_loso_folds,
    save_loso_folds,
    validate_loso_folds,
)
from .target_adaptive import (
    TARGET_ADAPTIVE_FOLDS_SCHEMA_VERSION,
    build_target_adaptive_folds,
    load_target_adaptive_folds,
    save_target_adaptive_folds,
    validate_target_adaptive_folds,
)
from .preprocessing import (
    DEFAULT_BANDPASS_CONFIG,
    BandpassConfig,
    bandpass_filter_window,
    read_preprocessed_edf_window,
)
from .splits import PredictionProtocol, assign_patient_splits
from .windows import (
    LOSO_WINDOW_INDEX_SCHEMA_VERSION,
    WINDOW_INDEX_SCHEMA_VERSION,
    WindowReference,
    annotate_manifest_training_eligibility,
    audit_patient_split_class_coverage,
    build_loso_window_index,
    build_window_index,
    load_window_index,
    save_window_index,
)
from .wfdb_annotations import (
    WFDBAnnotationResult,
    WFDBSeizureAnnotation,
    compare_summary_and_sidecar,
    parse_seizure_sidecar,
)

__all__ = [
    "BandpassConfig",
    "CHBMITWindowDataset",
    "ChannelSelection",
    "DEFAULT_BANDPASS_CONFIG",
    "EDFHeader",
    "EDFWindow",
    "EXPLICITLY_EXCLUDED_RECORDS",
    "MANIFEST_SCHEMA_VERSION",
    "LOSO_FOLDS_SCHEMA_VERSION",
    "LOSO_WINDOW_INDEX_SCHEMA_VERSION",
    "TARGET_ADAPTIVE_FOLDS_SCHEMA_VERSION",
    "PredictionProtocol",
    "STANDARD_18_BIPOLAR_CHANNELS",
    "WINDOW_INDEX_SCHEMA_VERSION",
    "WFDBAnnotationResult",
    "WFDBSeizureAnnotation",
    "WindowReference",
    "assign_patient_splits",
    "annotate_manifest_training_eligibility",
    "audit_patient_split_class_coverage",
    "bandpass_filter_window",
    "build_chbmit_manifest",
    "build_loso_folds",
    "build_loso_datasets",
    "build_loso_window_index",
    "build_patient_datasets",
    "build_target_adaptive_datasets",
    "build_target_adaptive_folds",
    "build_window_index",
    "compare_summary_and_sidecar",
    "iter_seizures",
    "load_manifest",
    "load_loso_folds",
    "load_target_adaptive_folds",
    "load_window_index",
    "normalize_channel_label",
    "parse_summary",
    "parse_seizure_sidecar",
    "patient_window_references",
    "read_edf_header",
    "read_edf_window",
    "read_preprocessed_edf_window",
    "records_by_case",
    "save_manifest",
    "subject_id_for_case",
    "save_loso_folds",
    "save_target_adaptive_folds",
    "save_window_index",
    "select_standard_channels",
    "validate_loso_folds",
    "validate_target_adaptive_folds",
]
