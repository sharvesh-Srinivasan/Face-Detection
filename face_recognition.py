import os
import cv2
import pickle
import numpy as np
from datetime import datetime
from sklearn.metrics.pairwise import cosine_similarity
from deepface import DeepFace
from utils import EMBEDDING_DIR, assure_path_exists, load_student_details
import pyttsx3
import threading

ATTENDANCE_DIR = "Attendance"

class FaceRecognition:
    def __init__(self, treeview, video_label):
        self.tree = treeview
        self.video_label = video_label
        self.running = False
        self.cap = None
        self.embeddings = {}  # {"Name_ID": [embedding1, ...]}
        self.student_map = load_student_details()
        self.daily_recognized = set()  # Track faces recognized today
        self.last_recognition_time = {}  # Track last recognition time to avoid spam
        self.recognition_cooldown = 3  # seconds between showing "already marked" message
        
        # Performance optimization settings
        self.frame_skip = 3  # Process every 3rd frame for face recognition
        self.frame_count = 0
        self.last_processed_frame = None
        self.recognition_thread = None
        self.processing = False
        
        # Initialize text-to-speech engine
        try:
            self.tts_engine = pyttsx3.init()
            self.tts_engine.setProperty('rate', 150)  # Speaking speed
            self.tts_engine.setProperty('volume', 0.8)  # Volume level
            self.tts_enabled = True
            print("🔊 Text-to-speech engine initialized")
        except Exception as e:
            print(f"⚠️ Could not initialize text-to-speech: {e}")
            self.tts_enabled = False
            
        self.load_embeddings()
        self.load_todays_attendance()

    def speak(self, text):
        """Use text-to-speech to announce messages"""
        if self.tts_enabled:
            try:
                # Queue-based approach to prevent threading conflicts
                def tts_worker():
                    try:
                        # Use the shared engine but in a thread-safe way
                        import time
                        time.sleep(0.1)  # Small delay to prevent conflicts
                        
                        # Create fresh engine for this thread
                        temp_engine = pyttsx3.init()
                        temp_engine.setProperty('rate', 150)
                        temp_engine.setProperty('volume', 0.8)
                        temp_engine.say(text)
                        temp_engine.runAndWait()
                        
                        # Properly cleanup
                        del temp_engine
                    except Exception as e:
                        # Silently fail to avoid spam
                        pass
                
                # Use daemon thread
                tts_thread = threading.Thread(target=tts_worker, daemon=True)
                tts_thread.start()
            except Exception as e:
                pass  # Silently handle errors

    def load_embeddings(self):
        assure_path_exists(EMBEDDING_DIR)
        for file in os.listdir(EMBEDDING_DIR):
            if file.endswith(".pkl"):
                name_id = file.replace(".pkl", "")
                with open(os.path.join(EMBEDDING_DIR, file), "rb") as f:
                    self.embeddings[name_id] = pickle.load(f)
        print(f"✅ Loaded {len(self.embeddings)} face embeddings")
        if self.embeddings:
            self.speak(f"Loaded {len(self.embeddings)} student faces")

    def load_todays_attendance(self):
        """Load today's attendance to prevent duplicate recognition"""
        today = datetime.now().strftime("%Y-%m-%d")
        attendance_file = os.path.join(ATTENDANCE_DIR, f"Attendance_{today}.csv")
        
        # Clear the set first
        self.daily_recognized.clear()
        
        if os.path.exists(attendance_file):
            try:
                with open(attendance_file, "r") as f:
                    lines = f.readlines()[1:]  # Skip header
                    for line in lines:
                        if line.strip():
                            parts = line.strip().split(",")
                            if len(parts) >= 1:
                                name_id = parts[0]
                                # Only add to set once per student (avoid duplicates)
                                if name_id not in self.daily_recognized:
                                    self.daily_recognized.add(name_id)
                                    print(f"Loaded existing attendance for: {name_id}")
            except Exception as e:
                print(f"Error loading today's attendance: {e}")
        
        print(f"Total unique students already present today: {len(self.daily_recognized)}")
        if self.daily_recognized:
            self.speak(f"{len(self.daily_recognized)} students already marked present today")

    def is_already_recognized_today(self, name_id):
        """Check if this person has already been recognized today"""
        return name_id in self.daily_recognized

    def can_show_already_marked_message(self, name_id):
        """Check if we can show the 'already marked' message (to avoid spam)"""
        current_time = datetime.now()
        last_time = self.last_recognition_time.get(name_id)
        
        if last_time is None:
            return True
        
        time_diff = (current_time - last_time).total_seconds()
        return time_diff >= self.recognition_cooldown

    def start(self):
        if self.running:
            return
        self.running = True
        self.cap = cv2.VideoCapture(0)
        
        # Optimize camera settings for better performance
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self.cap.set(cv2.CAP_PROP_FPS, 30)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # Reduce buffer to minimize lag
        
        # Load today's attendance when starting
        self.load_todays_attendance()
        print(f"Starting attendance system. Already recognized today: {len(self.daily_recognized)} students")
        print("🚀 Performance mode: Processing every 3rd frame for optimal speed")
        self.speak("Face recognition system started")
        self.recognize_loop()

    def stop(self):
        self.running = False
        if self.cap:
            self.cap.release()
        self.video_label.configure(image=None)
        self.speak("Face recognition stopped")

    def process_frame_for_recognition(self, frame):
        """Process frame in separate thread to avoid blocking UI"""
        if self.processing:
            return  # Skip if already processing
        
        self.processing = True
        
        def recognize_worker():
            try:
                temp_path = "temp_frame.jpg"
                cv2.imwrite(temp_path, frame)
                
                # Generate embedding
                emb_obj = DeepFace.represent(img_path=temp_path, model_name="ArcFace", enforce_detection=True)
                live_emb = emb_obj[0]["embedding"]
                
                # Find best match using vectorized numpy operations for faster computation
                recognized_name = None
                highest_score = 0.0
                
                for name_id, emb_list in self.embeddings.items():
                    # Convert to numpy array for vectorized operations
                    emb_array = np.array(emb_list)
                    live_array = np.array([live_emb])
                    
                    # Calculate all similarities at once
                    scores = cosine_similarity(live_array, emb_array)[0]
                    max_score = np.max(scores)
                    
                    if max_score > highest_score:
                        highest_score = max_score
                        recognized_name = name_id
                
                # Handle recognition result
                if highest_score > 0.6:
                    self.handle_recognition(recognized_name, frame)
                    
            except Exception as e:
                pass  # Silently skip failed detections
            finally:
                self.processing = False
        
        # Start recognition in background thread
        thread = threading.Thread(target=recognize_worker, daemon=True)
        thread.start()

    def recognize_loop(self):
        if not self.running:
            return

        ret, frame = self.cap.read()
        if ret:
            from PIL import Image, ImageTk
            
            # Always update display for smooth video (but don't always process for recognition)
            small_frame = cv2.resize(frame, (320, 240))
            
            # Display current frame
            cv2image = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGBA)
            img = Image.fromarray(cv2image)
            imgtk = ImageTk.PhotoImage(image=img)
            self.video_label.imgtk = imgtk
            self.video_label.configure(image=imgtk)
            
            # Frame skipping for face recognition (process every 3rd frame)
            self.frame_count += 1
            if self.frame_count >= self.frame_skip:
                self.frame_count = 0
                # Process this frame for face recognition in background
                self.process_frame_for_recognition(small_frame.copy())
        
        # Faster refresh rate for smoother video (reduced from 200ms to 30ms)
        self.video_label.after(30, self.recognize_loop)
    
    def handle_recognition(self, recognized_name, frame):
        """Handle recognized face and update attendance"""
        from PIL import Image, ImageTk
        
        # Check if already recognized today
        if self.is_already_recognized_today(recognized_name):
            # Show "attendance already marked" message with cooldown
            if self.can_show_already_marked_message(recognized_name):
                display_name = self.student_map.get(recognized_name, recognized_name)
                print(f"⚠️ {display_name} - Attendance already marked today!")
                self.speak(f"{display_name}, attendance already marked today")
                
                # Add overlay text to video feed
                frame_with_text = frame.copy()
                cv2.putText(frame_with_text, f"{display_name}: Already Marked", 
                           (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)
                cv2.putText(frame_with_text, "Attendance already taken!", 
                           (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 2)
                
                # Update video display with overlay
                cv2image = cv2.cvtColor(frame_with_text, cv2.COLOR_BGR2RGBA)
                img = Image.fromarray(cv2image)
                imgtk = ImageTk.PhotoImage(image=img)
                self.video_label.imgtk = imgtk
                self.video_label.configure(image=imgtk)
                
                # Update last recognition time to prevent spam
                self.last_recognition_time[recognized_name] = datetime.now()
        else:
            
            # New recognition for today - record attendance
            now = datetime.now()
            date_str = now.strftime("%Y-%m-%d")
            time_str = now.strftime("%H:%M:%S")
            assure_path_exists(ATTENDANCE_DIR)
            attendance_file = os.path.join(ATTENDANCE_DIR, f"Attendance_{date_str}.csv")
            if not os.path.exists(attendance_file):
                with open(attendance_file, "w") as f:
                    f.write("Name,Date,Time\n")
            with open(attendance_file, "a") as f:
                f.write(f"{recognized_name},{date_str},{time_str}\n")

            # Add to daily recognized set
            self.daily_recognized.add(recognized_name)
            
            display_name = self.student_map.get(recognized_name, recognized_name)
            
            # Add to treeview (check if not already in GUI)
            if not any(self.tree.item(child)["values"][0] == display_name for child in self.tree.get_children()):
                self.tree.insert("", "end", values=(display_name, date_str, time_str))
            
            print(f"✅ {display_name} marked present at {time_str}")
            self.speak(f"Welcome {display_name}, attendance marked")
            
            # Add success overlay text to video feed
            frame_with_text = frame.copy()
            cv2.putText(frame_with_text, f"{display_name}: Present!", 
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
            cv2.putText(frame_with_text, f"Marked at {time_str}", 
                       (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 2)
            
            # Update video display with success overlay
            cv2image = cv2.cvtColor(frame_with_text, cv2.COLOR_BGR2RGBA)
            img = Image.fromarray(cv2image)
            imgtk = ImageTk.PhotoImage(image=img)
            self.video_label.imgtk = imgtk
            self.video_label.configure(image=imgtk)
