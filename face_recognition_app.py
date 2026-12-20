"""
Simple Face Recognition Project (webcam)

SETUP
-----
1. pip install opencv-python face_recognition numpy
   (face_recognition needs dlib. On Windows: install CMake + Visual Studio
    Build Tools first. On Linux/Mac: pip install cmake, then the above.)

2. Create a folder called  known_faces  next to this file and put ONE clear
   photo of each person in it. The file name is the person's name:
       known_faces/Rahul.jpg
       known_faces/Priya.png

3. Run:  python face_recognition_app.py
   Press  q  to quit.
"""

import os
import cv2
import numpy as np
import face_recognition

KNOWN_DIR = "known_faces"
TOLERANCE = 0.5          # lower = stricter matching (0.4 - 0.6 is typical)
SCALE = 0.25             # shrink frames for speed


def load_known_faces(folder):
    encodings, names = [], []
    if not os.path.isdir(folder):
        os.makedirs(folder)
        print(f"Created '{folder}/'. Add photos (e.g. Rahul.jpg) and run again.")
        return encodings, names

    for file in os.listdir(folder):
        if not file.lower().endswith((".jpg", ".jpeg", ".png")):
            continue
        image = face_recognition.load_image_file(os.path.join(folder, file))
        faces = face_recognition.face_encodings(image)
        if not faces:
            print(f"No face found in {file}, skipping.")
            continue
        encodings.append(faces[0])
        names.append(os.path.splitext(file)[0])
        print(f"Loaded: {names[-1]}")
    return encodings, names


def main():
    known_encodings, known_names = load_known_faces(KNOWN_DIR)

    cam = cv2.VideoCapture(0)
    if not cam.isOpened():
        print("Cannot open webcam.")
        return

    while True:
        ok, frame = cam.read()
        if not ok:
            break

        small = cv2.resize(frame, (0, 0), fx=SCALE, fy=SCALE)
        rgb_small = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)

        locations = face_recognition.face_locations(rgb_small)
        encodings = face_recognition.face_encodings(rgb_small, locations)

        for (top, right, bottom, left), enc in zip(locations, encodings):
            name = "Unknown"
            if known_encodings:
                distances = face_recognition.face_distance(known_encodings, enc)
                best = int(np.argmin(distances))
                if distances[best] <= TOLERANCE:
                    name = known_names[best]

            # scale coordinates back to the full-size frame
            top, right, bottom, left = [int(v / SCALE) for v in (top, right, bottom, left)]
            color = (0, 200, 0) if name != "Unknown" else (0, 0, 255)
            cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
            cv2.rectangle(frame, (left, bottom - 30), (right, bottom), color, cv2.FILLED)
            cv2.putText(frame, name, (left + 6, bottom - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        cv2.imshow("Face Recognition  (press q to quit)", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cam.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
