import cv2
from ultralytics import YOLO

MODEL_PATH = r"runs\detect\train-5\weights\best.pt"

model = YOLO(MODEL_PATH)

cap = cv2.VideoCapture(1, cv2.CAP_DSHOW)

if not cap.isOpened():
    print("カメラを開けません")
    exit()

while True:

    ret, frame = cap.read()

    if not ret:
        print("フレーム取得失敗")
        continue

    # 推論
    results = model(frame, conf=0.5, verbose=False)

    result = results[0]

    # 検出物を確認
    for box in result.boxes:

        cls = int(box.cls[0])
        conf = float(box.conf[0])

        name = model.names[cls]

        print(f"{name}: {conf:.2f}")

    # 結果描画
    frame = result.plot()

    cv2.imshow("YOLO11 Camera", frame)

    key = cv2.waitKey(1) & 0xFF

    if key == ord("q") or key == 27:
        break

cap.release()
cv2.destroyAllWindows()