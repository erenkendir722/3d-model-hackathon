"""Yüz noktaları: MediaPipe Face Landmarker (478 nokta + blendshape + baş pozu). Sahip: Ayhan.

Plan:
    detect(image_rgb) -> FaceObservation | None
        landmarks_px (478, 2), landmarks_3d (478, 3), blendshapes (dict),
        yaw / pitch / roll (derece; yaw + = kamera kişinin sağında), face_bbox, face_count
Model dosyası: assets/mediapipe/face_landmarker.task (make models).
"""
