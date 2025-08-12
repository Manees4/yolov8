from flask import Flask, request, render_template, Response
from ultralytics import YOLO
import cv2

app = Flask(__name__)
model = YOLO('yolov8m.pt') 
video_path = 'static/sample.mp4'  

def gen_frames():
    global video_path
    cap = cv2.VideoCapture(video_path)
    print("Video path used:", video_path)

    frame_count = 0

    while True:
        success, frame = cap.read()
        if not success:
            break

       
        frame_count += 1
        if frame_count % 2 != 0:
            continue

        height, width = frame.shape[:2]
        mid_x = width // 4  

        left_region = (0, 0, mid_x, height)
        right_region = (mid_x, 0, width, height)

       
        results = model.predict(frame, conf=0.4, verbose=False)[0]

        for det in results.boxes:
            cls_id = int(det.cls[0])
            label = model.names[cls_id]
            x1, y1, x2, y2 = map(int, det.xyxy[0])
            conf_score = float(det.conf[0])
            cx = (x1 + x2) // 2

           
            if cx <= mid_x and label == "person":
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(frame, f"Person {conf_score:.2f}", (x1, y1 - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

          
            elif cx > mid_x and label in ["car", "motorcycle", "bus", "truck", "train","bicycle"]:
                cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)
                cv2.putText(frame, f"{label.capitalize()} {conf_score:.2f}", (x1, y1 - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)

      
        cv2.rectangle(frame, left_region[:2], left_region[2:], (0, 255, 0), 2)
        cv2.putText(frame, "Left Zone - Person", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        cv2.rectangle(frame, right_region[:2], right_region[2:], (255, 0, 0), 2)
        cv2.putText(frame, "Right Zone - Vehicle", (mid_x + 10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 0), 2)

        
        _, buffer = cv2.imencode('.jpg', frame)
        frame = buffer.tobytes()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

    cap.release()

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/set_params', methods=['POST'])
def set_params():
    global video_path
    data = request.json
    video_path = data['video_path']
    print(f"Received video path: {video_path}")
    return {"status": "Video path updated successfully"}

@app.route('/video_feed')
def video_feed():
    return Response(gen_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

if __name__ == '__main__':
    app.run(debug=True)





