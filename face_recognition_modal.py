import cv2
import numpy as np
import os
import urllib.request
import csv
from datetime import datetime

class AccessControlFaceSystem:
    def __init__(self, face_size=(100, 100)):
        self.face_size = face_size
        self.labels = []
        self.label_names = {}
        self.attendance_log = {} 
        
        try:
            self.recognizer = cv2.face.LBPHFaceRecognizer_create(radius=1, neighbors=8, grid_x=8, grid_y=8)
        except AttributeError:
            print("Error: 'opencv-contrib-python' is required for LBPH.")
            exit()
            
        self.script_dir = os.path.dirname(os.path.abspath(__file__))
        
        self.pbtxt_path = os.path.join(self.script_dir, 'opencv_face_detector.pbtxt')
        self.pb_path = os.path.join(self.script_dir, 'opencv_face_detector_uint8.pb')
        
        if not os.path.exists(self.pbtxt_path):
            print("Downloading DNN Config (1/2)...")
            url_pbtxt = "https://raw.githubusercontent.com/opencv/opencv/master/samples/dnn/face_detector/opencv_face_detector.pbtxt"
            urllib.request.urlretrieve(url_pbtxt, self.pbtxt_path)
            
        if not os.path.exists(self.pb_path):
            print("Downloading DNN TensorFlow Model (2/2) [This is ~2MB, please wait]...")
            url_pb = "https://raw.githubusercontent.com/opencv/opencv_3rdparty/dnn_samples_face_detector_20180220_uint8/opencv_face_detector_uint8.pb"
            urllib.request.urlretrieve(url_pb, self.pb_path)
            
        print("Loading Deep Neural Network into memory...")
        self.net = cv2.dnn.readNet(self.pb_path, self.pbtxt_path)
        
        self.dataset_dir = os.path.join(self.script_dir, "face_dataset")
        if not os.path.exists(self.dataset_dir):
            os.makedirs(self.dataset_dir)

    def extract_faces_dnn(self, image, conf_threshold=0.6):
        h, w = image.shape[:2]
        blob = cv2.dnn.blobFromImage(cv2.resize(image, (300, 300)), 1.0, (300, 300), (104.0, 177.0, 123.0))
        
        self.net.setInput(blob)
        detections = self.net.forward()
        faces = []
        
        for i in range(0, detections.shape[2]):
            confidence = detections[0, 0, i, 2]
            
            if confidence > conf_threshold:
                box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
                (startX, startY, endX, endY) = box.astype("int")
                
                startX, startY = max(0, startX), max(0, startY)
                endX, endY = min(w-1, endX), min(h-1, endY)
                
                if startX < endX and startY < endY:
                    faces.append((startX, startY, endX - startX, endY - startY))
                    
        return faces

    def preprocess_face(self, gray_face_image):
        blurred_face = cv2.GaussianBlur(gray_face_image, (5, 5), 0)
        equalized_face = cv2.equalizeHist(blurred_face)
        return equalized_face

    def bulk_upload_from_csv(self, csv_path):
        if not os.path.exists(csv_path):
            print(f"Error: Could not find spreadsheet at '{csv_path}'")
            return False
            
        print(f"\nReading dataset from {csv_path}...")
        success_count = 0
        
        with open(csv_path, mode='r', encoding='utf-8-sig') as file:
            reader = csv.reader(file)
            first_row = next(reader, None)
            if first_row and not ("name" in str(first_row[0]).lower() or "path" in str(first_row).lower()):
                if len(first_row) >= 2:
                    name = str(first_row[0]).strip().replace('"', '').replace("'", "")
                    path = str(first_row[1]).strip().replace('"', '').replace("'", "")
                    self.upload_face_from_file(name, path)
                    success_count += 1
            
            for row in reader:
                if len(row) < 2: continue
                name = str(row[0]).strip().replace('"', '').replace("'", "")
                image_path = str(row[1]).strip().replace('"', '').replace("'", "")
                
                if not name or not image_path: continue
                if self.upload_face_from_file(name, image_path):
                    success_count += 1
                    
        print(f"\nDataset batch upload complete! Processed {success_count} entries.")
        return True

    def export_access_logs(self):
        print("\n=== Access Control Database ===")
        if not os.path.exists(self.dataset_dir) or not os.listdir(self.dataset_dir):
            print("No users registered.")
            return

        excel_file = os.path.join(self.script_dir, "access_database.csv")
        try:
            with open(excel_file, mode='w', newline='') as file:
                writer = csv.writer(file)
                writer.writerow(["ID Number", "Authorized User", "Total Images", "Last Updated"])
                
                for index, person_name in enumerate(os.listdir(self.dataset_dir), start=1):
                    person_dir = os.path.join(self.dataset_dir, person_name)
                    if os.path.isdir(person_dir):
                        image_count = len(os.listdir(person_dir))
                        print(f"{index}. User: {person_name} | Images: {image_count}")
                        writer.writerow([index, person_name, image_count, datetime.now().strftime("%Y-%m-%d %H:%M:%S")])
            print(f"Success! Exported to: {excel_file}\n")
        except PermissionError:
            print("\nError: Cannot export. 'access_database.csv' is open in Excel.")

    def log_access(self, name, status):
        current_time = datetime.now()
        if name in self.attendance_log:
            time_diff = (current_time - self.attendance_log[name]).total_seconds()
            if time_diff < 60: return 
                
        self.attendance_log[name] = current_time
        excel_file = os.path.join(self.script_dir, "live_access_log.csv")
        file_exists = os.path.exists(excel_file)
        
        try:
            with open(excel_file, mode='a', newline='') as file:
                writer = csv.writer(file)
                if not file_exists:
                    writer.writerow(["Name", "Status", "Date", "Time"])
                writer.writerow([name, status, current_time.strftime("%Y-%m-%d"), current_time.strftime("%H:%M:%S")])
        except PermissionError:
            pass 

    def capture_new_person(self, name):
        person_dir = os.path.join(self.dataset_dir, name)
        if not os.path.exists(person_dir): os.makedirs(person_dir)
            
        cap = cv2.VideoCapture(0)
        count = 0
        existing_files = len(os.listdir(person_dir))
        print(f"Capturing authorized face data for {name}...")
        
        while count < 50:
            ret, frame = cap.read()
            if not ret: continue
            
            faces = self.extract_faces_dnn(frame)
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            
            for (x, y, w, h) in faces:
                face_crop = gray[y:y+h, x:x+w]
                face_resized = cv2.resize(face_crop, self.face_size)
                
                file_num = existing_files + count + 1
                cv2.imwrite(os.path.join(person_dir, f"{name}_{file_num}.jpg"), face_resized)
                count += 1
                
                cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 165, 0), 2)
                cv2.putText(frame, f"Capturing: {count}/50", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 165, 0), 2)
                
            cv2.imshow("Security Registration", frame)
            
            key = cv2.waitKey(30) & 0xFF
            if key == ord('q') or key == 27: 
                break
                
        cap.release()
        cv2.destroyAllWindows()

    def upload_face_from_file(self, name, image_path):
        if not os.path.exists(image_path): return False
            
        img = cv2.imread(image_path)
        if img is None: return False
            
        faces = self.extract_faces_dnn(img)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        if len(faces) == 0: return False
            
        person_dir = os.path.join(self.dataset_dir, name)
        if not os.path.exists(person_dir): os.makedirs(person_dir)
            
        existing_files = len(os.listdir(person_dir))
        
        for i, (x, y, w, h) in enumerate(faces):
            face_crop = gray[y:y+h, x:x+w]
            face_resized = cv2.resize(face_crop, self.face_size)
            file_name = f"{name}_{existing_files + i + 1}.jpg"
            cv2.imwrite(os.path.join(person_dir, file_name), face_resized)
            
        return True

    def train_math_model(self):
        print("\nApplying Preprocessing and Training Access Control Model...")
        faces_data = []
        labels_list = []
        self.label_names = {}
        
        label_id = 0
        for person_name in os.listdir(self.dataset_dir):
            person_dir = os.path.join(self.dataset_dir, person_name)
            if not os.path.isdir(person_dir): continue
                
            self.label_names[label_id] = person_name
            
            for img_name in os.listdir(person_dir):
                img_path = os.path.join(person_dir, img_name)
                img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
                if img is not None:
                    processed_img = self.preprocess_face(img)
                    faces_data.append(processed_img)
                    labels_list.append(label_id)
            label_id += 1
            
        if not faces_data:
            print("No training data found. Add authorized users first.")
            return False
            
        self.recognizer.train(faces_data, np.array(labels_list))
        self.recognizer.write(os.path.join(self.script_dir, "access_model.yml"))
        print("Model Trained Successfully! Ready for Access Control.\n")
        return True

    def recognize(self, test_face_img):
        test_processed = self.preprocess_face(test_face_img)
        test_resized = cv2.resize(test_processed, self.face_size)
        
        try:
            label_id, distance = self.recognizer.predict(test_resized)
            # UPGRADED MATH: Smoothly maps the LBPH raw distance into a realistic 0-100% confidence score.
            confidence = max(0, min(100, round(125 - distance)))
            person_name = self.label_names.get(label_id, "UNKNOWN")
            return person_name, confidence
        except Exception:
            return "UNKNOWN", 0

    def run_live_camera(self, threshold_percentage=45):
        model_path = os.path.join(self.script_dir, "access_model.yml")
        if os.path.exists(model_path):
            self.recognizer.read(model_path)
            label_id = 0
            for p_name in os.listdir(self.dataset_dir):
                if os.path.isdir(os.path.join(self.dataset_dir, p_name)):
                    self.label_names[label_id] = p_name
                    label_id += 1
        else:
            print("Error: Train the model (Option 5) before running Access Control.")
            return

        print("Starting Security Camera. Press 'q' or 'ESC' to quit.")
        cap = cv2.VideoCapture(0)
        
        while True:
            ret, frame = cap.read()
            if not ret: break
            
            faces = self.extract_faces_dnn(frame)
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            
            if len(faces) == 0:
                cv2.putText(frame, "SYSTEM ARMED: Scanning for faces...", (20, 40), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            for (x, y, w, h) in faces:
                face_crop = gray[y:y+h, x:x+w]
                name, confidence = self.recognize(face_crop)
                
                if confidence < threshold_percentage or name == "UNKNOWN":
                    access_text = "ACCESS DENIED"
                    display_name = f"UNKNOWN ENTRY ATTEMPT"
                    color = (0, 0, 255) 
                    self.log_access("Unauthorized Face", "DENIED")
                else:
                    access_text = "ACCESS GRANTED"
                    display_name = f"{name} ({confidence}%)"
                    color = (0, 255, 0) 
                    self.log_access(name, "GRANTED")
                    
                cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
                cv2.putText(frame, access_text, (x, y-35), cv2.FONT_HERSHEY_DUPLEX, 0.7, color, 2)
                cv2.putText(frame, display_name, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 1)
                            
            cv2.imshow("Real-Time Access Control System", frame)
            
            key = cv2.waitKey(30) & 0xFF
            if key == ord('q') or key == 27: 
                break
                
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    system = AccessControlFaceSystem()
    
    while True:
        print("\n=== HIGH ACCURACY ACCESS CONTROL SYSTEM ===")
        print("1. Register Authorized User via Webcam")
        print("2. Upload Single User Photo")
        print("3. Batch Upload Dataset from CSV")
        print("4. Export Access Database to Excel")
        print("5. Train System (Applies Preprocessing)")
        print("6. Launch Live Security Camera")
        print("7. Exit")
        
        choice = input("Enter choice (1-7): ")
        
        if choice == '1':
            name = input("Enter user's name: ")
            system.capture_new_person(name)
        elif choice == '2':
            name = input("Enter user's name: ")
            image_path = input("Enter image path: ").strip().replace('"', '').replace("'", "")
            system.upload_face_from_file(name, image_path)
        elif choice == '3':
            csv_path = input("Enter Dataset CSV path: ").strip().replace('"', '').replace("'", "")
            system.bulk_upload_from_csv(csv_path)
        elif choice == '4':
            system.export_access_logs()
        elif choice == '5':
            system.train_math_model()
        elif choice == '6':
            # You can lower this to 40 if it still denies you, or raise it to 50 for strict security
            system.run_live_camera(threshold_percentage=45) 
        elif choice == '7':
            break