from flask import Flask, Response, render_template_string
import cv2
import numpy as np
import mediapipe as mp
import base64

app = Flask(__name__)

# Inisialisasi MediaPipe
mp_holistic = mp.solutions.holistic
mp_drawing = mp.solutions.drawing_utils
mp_face_mesh = mp.solutions.face_mesh

# Konfigurasi deteksi
holistic = mp_holistic.Holistic(
    static_image_mode=False,
    model_complexity=1,
    enable_segmentation=True,
    refine_face_landmarks=True
)

face_mesh = mp_face_mesh.FaceMesh(
    static_image_mode=False,
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

def detect_body_parts(frame):
    # Konversi BGR ke RGB
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    
    # Deteksi dengan MediaPipe Holistic
    results = holistic.process(rgb_frame)
    
    # Salin frame untuk menggambar
    annotated_frame = frame.copy()
    detected_parts = []
    
    # Deteksi wajah dan fitur
    if results.face_landmarks:
        detected_parts.extend(['Wajah', 'Kulit Wajah'])
        
        # Deteksi mata, alis, hidung, mulut
        landmarks = results.face_landmarks.landmark
        
        # Deteksi mata kiri
        if landmarks[33].visibility > 0.5 and landmarks[133].visibility > 0.5:
            detected_parts.append('Mata Kiri')
            detected_parts.append('Bulu Mata Kiri')
        
        # Deteksi mata kanan
        if landmarks[362].visibility > 0.5 and landmarks[263].visibility > 0.5:
            detected_parts.append('Mata Kanan')
            detected_parts.append('Bulu Mata Kanan')
        
        # Deteksi alis
        if landmarks[70].visibility > 0.5 and landmarks[300].visibility > 0.5:
            detected_parts.append('Alis')
        
        # Deteksi hidung
        if landmarks[1].visibility > 0.5:
            detected_parts.append('Hidung')
        
        # Deteksi mulut
        if landmarks[13].visibility > 0.5 and landmarks[14].visibility > 0.5:
            detected_parts.append('Mulut')
            detected_parts.append('Bibir')
    
    # Deteksi tangan
    if results.left_hand_landmarks:
        detected_parts.append('Tangan Kiri')
        detected_parts.append('Jari Tangan Kiri')
        mp_drawing.draw_landmarks(
            annotated_frame, 
            results.left_hand_landmarks, 
            mp_holistic.HAND_CONNECTIONS
        )
    
    if results.right_hand_landmarks:
        detected_parts.append('Tangan Kanan')
        detected_parts.append('Jari Tangan Kanan')
        mp_drawing.draw_landmarks(
            annotated_frame, 
            results.right_hand_landmarks, 
            mp_holistic.HAND_CONNECTIONS
        )
    
    # Deteksi pose (tubuh)
    if results.pose_landmarks:
        detected_parts.extend(['Tubuh', 'Badan', 'Pundak', 'Dada', 'Pinggang'])
        mp_drawing.draw_landmarks(
            annotated_frame, 
            results.pose_landmarks, 
            mp_holistic.POSE_CONNECTIONS
        )
    
    # Hapus duplikat
    detected_parts = list(set(detected_parts))
    
    return annotated_frame, detected_parts

def generate_frames():
    # Akses kamera (0 untuk kamera utama)
    cap = cv2.VideoCapture(0)
    
    # Set resolusi kamera
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    
    while True:
        success, frame = cap.read()
        if not success:
            break
        
        # Deteksi bagian tubuh
        annotated_frame, detected_parts = detect_body_parts(frame)
        
        # Tambahkan teks deteksi
        y_offset = 30
        for part in detected_parts:
            cv2.putText(annotated_frame, f'Terdeteksi: {part}', 
                       (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 
                       0.6, (0, 255, 0), 2)
            y_offset += 25
        
        # Encode frame ke JPEG
        ret, buffer = cv2.imencode('.jpg', annotated_frame)
        frame_bytes = buffer.tobytes()
        
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
    
    cap.release()

@app.route('/')
def index():
    return render_template_string('''
    <!DOCTYPE html>
    <html>
    <head>
        <title>Body Structure Detection</title>
        <style>
            body { 
                margin: 0; 
                padding: 20px; 
                background: #000; 
                color: white;
                font-family: Arial, sans-serif;
            }
            .container { 
                max-width: 100%; 
                text-align: center;
            }
            h1 { 
                color: #4CAF50; 
                margin-bottom: 20px;
            }
            #videoFeed { 
                width: 100%; 
                max-width: 640px; 
                border: 2px solid #4CAF50;
                border-radius: 10px;
            }
            .detection-info {
                background: #1a1a1a;
                padding: 15px;
                border-radius: 10px;
                margin: 20px auto;
                max-width: 640px;
                text-align: left;
            }
        </style>
    </head>
    <body>
        <div class="container">
            <h1>Body Structure Detection</h1>
            <div class="detection-info">
                <h3>Fitur yang dapat dideteksi:</h3>
                <ul>
                    <li>Wajah dan Kulit</li>
                    <li>Mata (Kiri & Kanan)</li>
                    <li>Bulu Mata</li>
                    <li>Alis</li>
                    <li>Hidung</li>
                    <li>Mulut dan Bibir</li>
                    <li>Tangan dan Jari</li>
                    <li>Struktur Tubuh</li>
                </ul>
            </div>
            <img id="videoFeed" src="{{ url_for('video_feed') }}">
        </div>
        
        <script>
            // Request akses kamera
            if(navigator.mediaDevices && navigator.mediaDevices.getUserMedia) {
                navigator.mediaDevices.getUserMedia({ video: true })
                    .then(function(stream) {
                        console.log("Kamera diizinkan");
                    })
                    .catch(function(error) {
                        alert("Akses kamera ditolak. Silakan izinkan akses kamera.");
                    });
            }
        </script>
    </body>
    </html>
    ''')

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(),
                   mimetype='multipart/x-mixed-replace; boundary=frame')

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)
