import urllib.request
import cv2
import numpy as np
import matplotlib.pyplot as plt

url = "https://raw.githubusercontent.com/opencv/opencv/master/samples/data/lena.jpg"

resp = urllib.request.urlopen(url)
img_array = np.asarray(bytearray(resp.read()), dtype=np.uint8)
img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)

# RGB
img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

# preprocessing
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# modele
face = cv2.CascadeClassifier(
    cv2.data.haarcascades +
    "haarcascade_frontalface_default.xml"
)

smile = cv2.CascadeClassifier(
    cv2.data.haarcascades +
    "haarcascade_smile.xml"
)

eye = cv2.CascadeClassifier(
    cv2.data.haarcascades +
    "haarcascade_eye.xml"
)

# wykrywanie twarzy
faces = face.detectMultiScale(gray, 1.1, 5)

# pętla po twarzach
for (x, y, w, h) in faces:

    # twarz
    cv2.rectangle(img_rgb, (x, y), (x+w, y+h), (255, 0, 0), 2)

    # obszar twarzy
    face_gray = gray[y:y+h, x:x+w]
    face_color = img_rgb[y:y+h, x:x+w]

    # wykrywanie uśmiechu
    smiles = smile.detectMultiScale(face_gray, 1.7, 20)

    for (sx, sy, sw, sh) in smiles:
        cv2.rectangle(
            face_color,
            (sx, sy),
            (sx+sw, sy+sh),
            (0, 255, 0),
            2
        )

    # wykrywanie oczu / okularów
    eyes = eye.detectMultiScale(face_gray)

    for (ex, ey, ew, eh) in eyes:
        cv2.rectangle(
            face_color,
            (ex, ey),
            (ex+ew, ey+eh),
            (255, 255, 0),
            2
        )

# wynik
plt.imshow(img_rgb)
plt.title("Twarz, uśmiech i oczy")
plt.axis("off")
plt.show()

# informacje
print("Wykryto twarzy:", len(faces))
print("Wykryto usmiech:", len(smiles))
print("Wykryto oczy:", len(eyes))
