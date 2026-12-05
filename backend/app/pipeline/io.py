"""Girdi okuma ve hazırlama. Sahip: Eren.

Plan:
    load_image(path) -> np.ndarray (RGB, uint8)
        EXIF yönünü uygular, HEIC'i (pillow-heif) açar, uzun kenarı ~1600 px'e küçültür,
        EXIF'ten 35 mm eşdeğer odak uzaklığını okur (yoksa None).
    extract_video_frames(path, max_frames=12) -> list[np.ndarray]
        PyAV ile ~720p çözer; yaw'a göre -80..+80° aralığından net (Laplacian varyansı yüksek) kareleri seçer.
"""
