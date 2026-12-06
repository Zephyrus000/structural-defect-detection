"""Run the cache yolo teacher workflow."""

from structural_defect_detection.workflows.cache_yolo_teacher import cache_rois as cache_rois
from structural_defect_detection.workflows.cache_yolo_teacher import main as main
from structural_defect_detection.workflows.cache_yolo_teacher import (
    predict_scores as predict_scores,
)

if __name__ == "__main__":
    main()
