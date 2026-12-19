# IRIS – Technical Architecture

## Android Architecture
- Kotlin and Jetpack Compose for application development.
- CameraX for real-time camera frame acquisition.
- LiteRT for on-device machine learning inference.

## Machine Learning Models
- YOLO11n INT8: Real-time object detection.
- MiDaS Small: Relative depth estimation.
- DeepLabV3: Semantic surface segmentation.
- MediaPipe Hands: Finger tracking.
- ML Kit OCR: Text recognition.

## Processing Pipeline
CameraX → Preprocessing → ML Inference → Tracking → Risk Analysis → Audio and Haptic Feedback

## Navigation
- OpenStreetMap for geographical data.
- OSRM for route calculation.
- Nominatim for place search.
- Campus hazard reporting is a proposed extension.

## Safety Limitations
IRIS supplements existing mobility aids and does not replace them.
