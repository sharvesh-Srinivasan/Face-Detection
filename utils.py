import os
import pickle
import csv
from deepface import DeepFace
from sklearn.metrics.pairwise import cosine_similarity
import cv2
import numpy as np

# ------------------- Directories -------------------
EMBEDDING_MODEL = "ArcFace"
EMBEDDING_DIR = "Embeddings"
TRAINING_DIR = "TrainingImage"
STUDENT_CSV = "studentDetails.csv"

def assure_path_exists(path):
    if not os.path.exists(path):
        os.makedirs(path)

# ----------------- Save student to CSV -----------------
def save_student(Id, name, update_mode=False):
    """
    Save or update student in CSV
    Args:
        Id: Student ID
        name: Student name
        update_mode: If True, update existing student; if False, append new student
    """
    assure_path_exists(".")
    
    if update_mode and os.path.exists(STUDENT_CSV):
        # Update mode: read all rows, update matching ID, write back
        rows = []
        with open(STUDENT_CSV, "r", newline='') as f:
            reader = csv.DictReader(f)
            for row in reader:
                if row['ID'] == Id:
                    rows.append({'ID': Id, 'Name': name})
                else:
                    rows.append(row)
        
        # Write updated data
        with open(STUDENT_CSV, "w", newline='') as f:
            writer = csv.DictWriter(f, fieldnames=['ID', 'Name'])
            writer.writeheader()
            writer.writerows(rows)
    else:
        # Append mode: add new student
        file_exists = os.path.exists(STUDENT_CSV)
        with open(STUDENT_CSV, "a", newline='') as f:
            writer = csv.writer(f)
            if not file_exists:
                writer.writerow(["ID", "Name"])
            writer.writerow([Id, name])

# ----------------- Load student details -----------------
def load_student_details():
    student_map = {}
    if os.path.exists(STUDENT_CSV):
        with open(STUDENT_CSV, "r") as f:
            reader = csv.DictReader(f)
            for row in reader:
                student_map[f"{row['Name']}_{row['ID']}"] = row['Name']
    return student_map

# ----------------- Check if student exists -----------------
def check_student_exists(student_id=None, student_name=None):
    """Check if a student already exists by ID or name"""
    if not os.path.exists(STUDENT_CSV):
        return False, None
    
    with open(STUDENT_CSV, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if student_id and row['ID'] == student_id:
                return True, f"Student ID '{student_id}' already exists (Name: {row['Name']})"
            if student_name and row['Name'].lower() == student_name.lower():
                return True, f"Student name '{student_name}' already exists (ID: {row['ID']})"
    return False, None

def get_all_students():
    """Get list of all registered students"""
    students = []
    if os.path.exists(STUDENT_CSV):
        with open(STUDENT_CSV, "r") as f:
            reader = csv.DictReader(f)
            for row in reader:
                students.append({"id": row['ID'], "name": row['Name']})
    return students

def check_face_exists_in_database(image_path, similarity_threshold=0.6):
    """
    Check if a face in the given image already exists in the embeddings database
    Returns: (exists: bool, matched_student: str, similarity_score: float)
    """
    if not os.path.exists(EMBEDDING_DIR):
        return False, None, 0.0
    
    try:
        # Generate embedding for the new image
        emb_obj = DeepFace.represent(img_path=image_path, model_name=EMBEDDING_MODEL, enforce_detection=True)
        new_embedding = emb_obj[0]["embedding"]
    except Exception as e:
        print(f"Could not generate embedding for image: {e}")
        return False, None, 0.0
    
    # Check against all existing embeddings
    highest_similarity = 0.0
    best_match = None
    
    for embedding_file in os.listdir(EMBEDDING_DIR):
        if embedding_file.endswith(".pkl"):
            student_name_id = embedding_file.replace(".pkl", "")
            embedding_path = os.path.join(EMBEDDING_DIR, embedding_file)
            
            try:
                with open(embedding_path, "rb") as f:
                    existing_embeddings = pickle.load(f)
                
                # Compare with all embeddings for this student
                for existing_embedding in existing_embeddings:
                    similarity = cosine_similarity([new_embedding], [existing_embedding])[0][0]
                    if similarity > highest_similarity:
                        highest_similarity = similarity
                        best_match = student_name_id
                        
            except Exception as e:
                print(f"Error loading embeddings for {student_name_id}: {e}")
                continue
    
    # Check if similarity exceeds threshold
    if highest_similarity > similarity_threshold:
        return True, best_match, highest_similarity
    else:
        return False, None, highest_similarity

def capture_face_sample_for_verification(student_name, student_id):
    """
    Capture a quick face sample for verification during registration
    Returns path to the captured image
    """
    import tempfile
    
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise Exception("Could not open camera for face verification")
    
    print(f"📷 Capturing face sample for verification...")
    print("👤 Please look at the camera for face verification...")
    
    # Capture a few frames to let camera adjust
    for _ in range(10):
        ret, frame = cap.read()
        if not ret:
            continue
    
    # Capture the verification image
    ret, frame = cap.read()
    cap.release()
    
    if not ret:
        raise Exception("Could not capture image from camera")
    
    # Save to temporary file
    temp_dir = tempfile.gettempdir()
    temp_image_path = os.path.join(temp_dir, f"face_verification_{student_name}_{student_id}.jpg")
    cv2.imwrite(temp_image_path, frame)
    
    return temp_image_path

# ----------------- Generate embeddings -----------------
def generate_embeddings_for_user(name, Id):
    assure_path_exists(EMBEDDING_DIR)
    user_dir = os.path.join(TRAINING_DIR, f"{name}_{Id}")
    embeddings = []

    if not os.path.exists(user_dir):
        raise Exception(f"No training images found for {name}_{Id}")

    for img_file in os.listdir(user_dir):
        img_path = os.path.join(user_dir, img_file)
        try:
            emb_obj = DeepFace.represent(img_path=img_path, model_name=EMBEDDING_MODEL, enforce_detection=True)
            if emb_obj:
                embeddings.append(emb_obj[0]["embedding"])
        except Exception as e:
            print(f"Skipping {img_file}: {e}")

    if embeddings:
        emb_path = os.path.join(EMBEDDING_DIR, f"{name}_{Id}.pkl")
        with open(emb_path, "wb") as f:
            pickle.dump(embeddings, f)
    else:
        raise Exception("No embeddings generated. Check if faces are clear in the images.")
