import cv2
import matplotlib.pyplot as plt
import numpy as np

from ambient_light import config


def initVideoCard():
    cap = cv2.VideoCapture(config.VIDEO_CARD_PORT, cv2.CAP_V4L2) # V4LP - Video4Linux2

    if not cap.isOpened():
        raise RuntimeError(f"Cannot open {config.VIDEO_CARD_PORT}")

    # FOURCC - Four Character Code
    # *"MJPG" - "M", "J", "P", "G" - Motion JPG
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter.fourcc(*"MJPG"))

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.REQUESTED_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.REQUESTED_HEIGHT)
    cap.set(cv2.CAP_PROP_FPS, 60)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if (config.REQUESTED_HEIGHT != height or config.REQUESTED_WIDTH != width):
            print(f"Invalid resolution! Auto adjusting: "
                  f"{config.REQUESTED_WIDTH}x{config.REQUESTED_HEIGHT} -> {width}x{height}")

    print("Video card successfully initialized. "
          f"Port: {config.VIDEO_CARD_PORT} | Resolution: {width}x{height}")

def main():
   initVideoCard();


if __name__ == "__main__":
    main()
