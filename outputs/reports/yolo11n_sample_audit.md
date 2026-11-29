# YOLO11n sample run (prediction-only)

- Source: all 12 MP4 clips in `full_git_repo/video/`.
- Sampling: one frame every 5 seconds, starting at 0 seconds (102 frames total).
- Detector settings: YOLO11n, confidence threshold 0.45, image size 640.
- Frames with at least one allowed-class prediction: 18/102 (17.6%).
- Predicted boxes by class: train 16, person 4, truck 2, bus 1 (23 boxes total).

This is a prediction activity summary, **not an accuracy score**. No ground-truth labels were available to determine which predictions were correct or which objects were missed. It also does not measure ByteTrack, corridor classification, distance/TTC, risk decisions, or braking. The five-second sampling can miss brief events. See `yolo11n_sample_predictions.csv` for each sampled frame and raw model predictions.
